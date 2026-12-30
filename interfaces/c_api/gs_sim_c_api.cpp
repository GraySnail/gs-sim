#include "interfaces/c_api/gs_sim_c_api.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "app/ipc_protocol.hpp"
#include "interfaces/client/sim_client_sdk.hpp"
#include "interfaces/network/wire_protocol.hpp"
#include "interfaces/server/sim_server_io.hpp"
#include "interfaces/shared_memory/buffer_lease_pool.hpp"

namespace {

struct RemoteSubEntry {
    uint64_t local_sub_id = 0;
    uint64_t server_sub_id = 0;
    uint32_t stream_id = 0;
    uint32_t generation = 1;
    std::string sensor_id;
    bool is_wildcard = false;
    bool is_stream_sub = false;
    gs_sim_sample_callback_fn cb = nullptr;
    gs_sim_sample_callback_ex_fn cb_ex = nullptr;
    void* user_data = nullptr;
};

}  // namespace

struct gs_sim_server_t {
    std::unique_ptr<gs::SimServerIo> impl;
};

struct gs_sim_client_t {
    gs::ClientSdkConfig cfg{};
    std::unique_ptr<gs::SimClientSdk> impl;
    gs::SimServerIo* attached_server = nullptr;

    // Remote endpoint state (UDS/TCP + optional local POSIX SHM ring)
    std::unique_ptr<gs::SocketWireTransport> remote_transport;
    std::string endpoint;
    bool remote_connected = false;
    uint64_t remote_client_id = 0;
    gs::RunBatchId remote_run_id = 0;
    uint32_t remote_authority_gen = 0;
    gs::EntityId remote_ego_entity{};
    uint64_t remote_step_index = 0;
    uint64_t next_remote_req_id = 1;

    gs::ShmRingChannel remote_shm;
    bool remote_shm_active = false;

    uint64_t next_remote_local_sub_id = 1;
    std::unordered_map<uint64_t, RemoteSubEntry> remote_subs;
    std::unordered_map<uint32_t, std::vector<uint64_t>> remote_stream_to_subs;
    std::vector<uint64_t> remote_wildcard_subs;
    std::unordered_map<uint32_t, std::string> remote_stream_sensor_names;
};

namespace {

constexpr size_t kMinServerConfigSize =
    offsetof(gs_sim_server_config_t, buffer_slot_bytes) + sizeof(uint32_t);
constexpr size_t kMinClientConfigSize =
    offsetof(gs_sim_client_config_t, max_buffered_samples) + sizeof(uint32_t);
constexpr size_t kMinStreamDescSize =
    offsetof(gs_sim_stream_desc_t, reserved) + sizeof(uint8_t);
constexpr size_t kMinSubAckSize =
    offsetof(gs_sim_subscription_ack_t, status) + sizeof(uint32_t);
constexpr size_t kMinStepReqSize =
    offsetof(gs_sim_step_request_t, timeout_ms) + sizeof(uint64_t);
constexpr size_t kMinStepResSize =
    offsetof(gs_sim_step_result_t, total_expected_samples) + sizeof(uint32_t);
constexpr size_t kMinVehicleCmdSize =
    offsetof(gs_sim_vehicle_cmd_t, target_accel_mps2) + sizeof(float);
constexpr size_t kMinBufferLeaseSize =
    offsetof(gs_sim_buffer_lease_t, lease_id) + sizeof(uint64_t);

template <typename T>
bool ReadInputStruct(const T* in, size_t min_v1_size, T* out_copy) {
    if (!in || !out_copy || in->struct_size < min_v1_size ||
        in->abi_version != GS_SIM_C_ABI_VERSION) {
        return false;
    }
    std::memset(out_copy, 0, sizeof(T));
    const size_t copy_bytes = std::min<size_t>(in->struct_size, sizeof(T));
    std::memcpy(out_copy, in, copy_bytes);
    return true;
}

template <typename T>
bool ValidateOutputStruct(const T* out, size_t min_v1_size) {
    return out != nullptr && out->struct_size >= min_v1_size &&
           out->abi_version == GS_SIM_C_ABI_VERSION;
}

template <typename T>
void WriteOutputStruct(T* out, const T& src) {
    const uint32_t caller_size = out->struct_size;
    const size_t copy_bytes = std::min<size_t>(caller_size, sizeof(T));
    T tmp = src;
    tmp.struct_size = static_cast<uint32_t>(copy_bytes);
    tmp.abi_version = GS_SIM_C_ABI_VERSION;
    std::memcpy(out, &tmp, copy_bytes);
    if (caller_size > sizeof(T)) {
        std::memset(reinterpret_cast<uint8_t*>(out) + sizeof(T), 0, caller_size - sizeof(T));
    }
}

uint32_t ToCError(gs::SimErrorCode code) {
    return static_cast<uint32_t>(code);
}

gs_sim_sample_view_t MakeSampleView(const gs::DeliveredSample& sample) {
    gs_sim_sample_view_t view{};
    view.struct_size = static_cast<uint32_t>(sizeof(gs_sim_sample_view_t));
    view.abi_version = GS_SIM_C_ABI_VERSION;
    view.run_id = sample.header.run_batch;
    view.stream_id = sample.header.stream_id;
    view.sample_id = sample.header.sample_id;
    view.sequence = sample.header.sequence;
    view.frame_group_id = sample.header.frame_group_id;
    view.subscription_id = sample.subscription_id;
    view.subscription_generation = sample.subscription_generation;
    view.sample_time_start.num = sample.header.sample_time_start.num;
    view.sample_time_start.den = sample.header.sample_time_start.den;
    view.sample_time_end.num = sample.header.sample_time_end.num;
    view.sample_time_end.den = sample.header.sample_time_end.den;
    view.sensor_id = sample.header.sensor_id.c_str();
    view.data = sample.payload.empty() ? nullptr : sample.payload.data();
    view.data_size = static_cast<uint32_t>(sample.payload.size());
    view.valid = sample.header.valid ? 1u : 0u;
    return view;
}

gs::SampleCallback WrapCallback(gs_sim_sample_callback_fn cb, void* user_data) {
    if (!cb) return {};
    return [cb, user_data](const gs::DeliveredSample& sample) {
        gs_sim_sample_view_t view = MakeSampleView(sample);
        cb(&view, user_data);
    };
}

gs::SampleCallback WrapCallbackEx(gs_sim_sample_callback_ex_fn cb, void* user_data) {
    if (!cb) return {};
    return [cb, user_data](const gs::DeliveredSample& sample) {
        gs_sim_sample_view_t view = MakeSampleView(sample);
        uint32_t rc = cb(&view, user_data);
        if (rc != GS_SIM_OK) {
            throw std::runtime_error("C ABI sensor callback reported failure");
        }
    };
}

void FillSubAck(const gs::SubscriptionAck& in, gs_sim_subscription_ack_t* out) {
    gs_sim_subscription_ack_t local{};
    local.run_id = in.run_id;
    local.stream_id = in.stream_id;
    local.subscription_id = in.subscription_id;
    local.generation = in.generation;
    local.effective_from.num = in.effective_from.num;
    local.effective_from.den = in.effective_from.den;
    local.first_expected_sequence = in.first_expected_sequence;
    local.first_delivery_time.num = in.first_delivery_time.num;
    local.first_delivery_time.den = in.first_delivery_time.den;
    local.status = ToCError(in.error);
    WriteOutputStruct(out, local);
}

bool ParseTcpEndpoint(const std::string& body, std::string* host_out, uint16_t* port_out) {
    if (body.empty() || !host_out || !port_out) return false;
    std::string host;
    std::string port_str;
    if (body.front() == '[') {
        size_t close_br = body.find(']');
        if (close_br == std::string::npos || close_br + 2 >= body.size() ||
            body[close_br + 1] != ':') {
            return false;
        }
        host = body.substr(1, close_br - 1);
        port_str = body.substr(close_br + 2);
    } else {
        size_t colon = body.rfind(':');
        if (colon == std::string::npos || colon + 1 >= body.size()) {
            return false;
        }
        host = body.substr(0, colon);
        port_str = body.substr(colon + 1);
    }
    if (port_str.empty()) return false;
    char* endp = nullptr;
    unsigned long port = std::strtoul(port_str.c_str(), &endp, 10);
    if (!endp || *endp != '\0' || port == 0 || port > 65535ul) {
        return false;
    }
    *host_out = host.empty() ? "127.0.0.1" : host;
    *port_out = static_cast<uint16_t>(port);
    return true;
}

bool IsRemoteActive(const gs_sim_client_t* client) {
    return client && client->remote_connected && client->remote_transport &&
           client->remote_transport->IsOpen();
}

void CloseRemoteState(gs_sim_client_t* client) {
    if (!client) return;
    if (client->remote_shm_active) {
        client->remote_shm.Close();
        client->remote_shm_active = false;
    }
    if (client->remote_transport) {
        client->remote_transport->Close();
        client->remote_transport.reset();
    }
    client->remote_connected = false;
    client->remote_client_id = 0;
    client->remote_run_id = 0;
    client->remote_authority_gen = 0;
    client->remote_ego_entity = gs::EntityId{};
    client->remote_step_index = 0;
    client->endpoint.clear();
    client->remote_subs.clear();
    client->remote_stream_to_subs.clear();
    client->remote_wildcard_subs.clear();
    client->remote_stream_sensor_names.clear();
}

uint32_t SendRemoteLifecycleOp(gs_sim_client_t* client,
                               gs::ipc::ControlOp req_op,
                               gs::ipc::ControlOp expected_resp_op,
                               gs::ipc::LifecycleResp* resp_out = nullptr) {
    if (!IsRemoteActive(client)) {
        return GS_SIM_ERR_INVALID_STATE;
    }
    const uint64_t req_id = client->next_remote_req_id++;
    gs::SimErrorCode src = client->remote_transport->SendFrame(
        gs::ipc::MakeControlFrame(req_op, {}, req_id, client->remote_run_id));
    if (src != gs::SimErrorCode::kOk) {
        return ToCError(src);
    }

    gs::WireFrame frame{};
    gs::SimErrorCode rrc = client->remote_transport->RecvFrame(&frame, 5000);
    if (rrc != gs::SimErrorCode::kOk) {
        return ToCError(rrc);
    }
    gs::ipc::ControlOp op = gs::ipc::ControlOp::kInvalid;
    std::vector<uint8_t> body;
    gs::ipc::LifecycleResp lresp{};
    if (!gs::ipc::ParseControlFrame(frame, &op, &body) || op != expected_resp_op ||
        !gs::ipc::DecodeLifecycleResp(body, &lresp)) {
        return GS_SIM_ERR_INVALID_STATE;
    }
    if (lresp.status == gs::SimErrorCode::kOk && lresp.run_id != 0) {
        client->remote_run_id = lresp.run_id;
        if (lresp.ego_entity.IsValid()) {
            client->remote_ego_entity = lresp.ego_entity;
        }
    }
    if (resp_out) *resp_out = lresp;
    return ToCError(lresp.status);
}

void RebuildRemoteSubIndices(gs_sim_client_t* client) {
    client->remote_stream_to_subs.clear();
    client->remote_wildcard_subs.clear();
    for (const auto& kv : client->remote_subs) {
        const RemoteSubEntry& e = kv.second;
        if (e.is_wildcard) {
            client->remote_wildcard_subs.push_back(e.local_sub_id);
        } else if (e.stream_id != 0) {
            client->remote_stream_to_subs[e.stream_id].push_back(e.local_sub_id);
        }
    }
}

uint32_t DispatchRemoteSample(gs_sim_client_t* client,
                              const gs::WireFrame& frame,
                              uint32_t* callback_error_out) {
    gs::ipc::SensorSampleMsg sm{};
    if (!gs::ipc::DecodeStandardSample(frame.payload, &sm)) {
        return GS_SIM_ERR_INVALID_ARGUMENT;
    }

    gs::ShmSpan shm_span{};
    bool has_shm_span = false;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_size = 0;

    if (sm.payload_in_shm && client->remote_shm_active) {
        gs::SimErrorCode prc = client->remote_shm.Peek(&shm_span);
        if (prc != gs::SimErrorCode::kOk) {
            return ToCError(prc);
        }
        has_shm_span = true;
        data_ptr = shm_span.data;
        data_size = shm_span.size;
    } else if (!sm.inline_payload.empty()) {
        data_ptr = sm.inline_payload.data();
        data_size = static_cast<uint32_t>(sm.inline_payload.size());
    }

    // Resolve sensor_id string (fallback to cached stream map if empty).
    const char* sensor_cstr = sm.header.sensor_id.c_str();
    if (sm.header.sensor_id.empty()) {
        auto nit = client->remote_stream_sensor_names.find(sm.header.stream_id);
        if (nit != client->remote_stream_sensor_names.end()) {
            sensor_cstr = nit->second.c_str();
        }
    }

    // Gather matching subscriptions (stream-specific + wildcards) without duplicating invocations.
    std::vector<uint64_t> target_subs;
    auto sit = client->remote_stream_to_subs.find(sm.header.stream_id);
    if (sit != client->remote_stream_to_subs.end()) {
        target_subs.insert(target_subs.end(), sit->second.begin(), sit->second.end());
    }
    for (uint64_t wsub : client->remote_wildcard_subs) {
        if (std::find(target_subs.begin(), target_subs.end(), wsub) == target_subs.end()) {
            target_subs.push_back(wsub);
        }
    }

    for (uint64_t lsid : target_subs) {
        auto eit = client->remote_subs.find(lsid);
        if (eit == client->remote_subs.end()) continue;
        const RemoteSubEntry& entry = eit->second;

        gs_sim_sample_view_t view{};
        view.struct_size = static_cast<uint32_t>(sizeof(gs_sim_sample_view_t));
        view.abi_version = GS_SIM_C_ABI_VERSION;
        view.run_id = sm.header.run_batch;
        view.stream_id = sm.header.stream_id;
        view.sample_id = sm.header.sample_id;
        view.sequence = sm.header.sequence;
        view.frame_group_id = sm.header.frame_group_id;
        view.subscription_id = entry.local_sub_id;
        view.subscription_generation = entry.generation;
        view.sample_time_start.num = sm.header.sample_time_start.num;
        view.sample_time_start.den = sm.header.sample_time_start.den;
        view.sample_time_end.num = sm.header.sample_time_end.num;
        view.sample_time_end.den = sm.header.sample_time_end.den;
        view.sensor_id = sensor_cstr;
        view.data = data_ptr;
        view.data_size = data_size;
        view.valid = sm.header.valid ? 1u : 0u;

        if (entry.cb) {
            entry.cb(&view, entry.user_data);
        } else if (entry.cb_ex) {
            uint32_t cb_rc = entry.cb_ex(&view, entry.user_data);
            if (cb_rc != GS_SIM_OK && callback_error_out && *callback_error_out == GS_SIM_OK) {
                *callback_error_out = cb_rc;
            }
        }
    }

    // Zero-copy release of SHM ring slot immediately after callbacks return.
    if (has_shm_span) {
        client->remote_shm.Release(shm_span);
    }

    // Release server-tracked lease promptly so active_leases stays bounded.
    if (sm.header.lease.IsValid() && client->remote_transport &&
        client->remote_transport->IsOpen()) {
        client->remote_transport->SendFrame(gs::ipc::MakeFrame(
            gs::WireMessageType::kReleaseLease,
            gs::ipc::EncodeReleaseLease(sm.header.lease),
            client->next_remote_req_id++,
            sm.header.run_batch));
    }

    return GS_SIM_OK;
}

uint32_t RemoteSubscribeCommon(gs_sim_client_t* client,
                               const char* sensor_id,
                               uint32_t explicit_stream_id,
                               bool is_stream_sub,
                               gs_sim_sample_callback_fn cb,
                               gs_sim_sample_callback_ex_fn cb_ex,
                               void* user_data,
                               gs_sim_subscription_ack_t* out_ack) {
    if (!IsRemoteActive(client)) {
        return GS_SIM_ERR_INVALID_STATE;
    }

    const bool include_gt =
        gs::HasRole(client->cfg.roles_mask, gs::ClientRole::kExternalEvaluator);
    std::string req_sensor = sensor_id ? std::string(sensor_id) : std::string();
    if (!is_stream_sub && req_sensor == "ground_truth" && !include_gt) {
        gs_sim_subscription_ack_t denied{};
        denied.run_id = client->remote_run_id;
        denied.status = GS_SIM_ERR_UNAUTHORIZED;
        WriteOutputStruct(out_ack, denied);
        return GS_SIM_ERR_UNAUTHORIZED;
    }

    // Build union of all selectors (existing + newly requested).
    gs::ipc::SubscribeReq sreq{};
    sreq.hil_mode = false;
    sreq.include_ground_truth = include_gt;

    bool send_wildcard = is_stream_sub || (req_sensor == "*");
    std::unordered_set<std::string> selectors;
    for (const auto& kv : client->remote_subs) {
        if (kv.second.is_wildcard || kv.second.is_stream_sub) {
            send_wildcard = true;
        } else if (!kv.second.sensor_id.empty()) {
            selectors.insert(kv.second.sensor_id);
        }
    }
    if (send_wildcard) {
        sreq.sensor_ids.push_back("*");
    } else {
        if (!req_sensor.empty()) selectors.insert(req_sensor);
        for (const auto& s : selectors) {
            sreq.sensor_ids.push_back(s);
        }
    }

    const uint64_t req_id = client->next_remote_req_id++;
    gs::SimErrorCode src = client->remote_transport->SendFrame(gs::ipc::MakeFrame(
        gs::WireMessageType::kSubscribe,
        gs::ipc::EncodeSubscribeReq(sreq),
        req_id,
        client->remote_run_id));
    if (src != gs::SimErrorCode::kOk) {
        return ToCError(src);
    }

    gs::WireFrame resp{};
    gs::SimErrorCode rrc = client->remote_transport->RecvFrame(&resp, 5000);
    if (rrc != gs::SimErrorCode::kOk) {
        return ToCError(rrc);
    }
    gs::ipc::SubscribeAckMsg sack{};
    if (resp.header.msg_type != gs::WireMessageType::kSubscribeAck ||
        !gs::ipc::DecodeSubscribeAck(resp.payload, &sack)) {
        return GS_SIM_ERR_INVALID_STATE;
    }
    if (sack.status != gs::SimErrorCode::kOk) {
        gs_sim_subscription_ack_t err_ack{};
        err_ack.run_id = sack.run_id;
        err_ack.status = ToCError(sack.status);
        WriteOutputStruct(out_ack, err_ack);
        return ToCError(sack.status);
    }

    if (sack.run_id != 0) {
        client->remote_run_id = sack.run_id;
    }

    // Refresh stream_id -> sensor_id cache and update existing server_sub_ids.
    for (const auto& info : sack.streams) {
        client->remote_stream_sensor_names[info.stream_id] = info.sensor_id;
        for (auto& kv : client->remote_subs) {
            if (!kv.second.is_wildcard &&
                (kv.second.stream_id == info.stream_id ||
                 (!kv.second.sensor_id.empty() && kv.second.sensor_id == info.sensor_id))) {
                kv.second.server_sub_id = info.subscription_id;
                kv.second.stream_id = info.stream_id;
            }
        }
    }

    const gs::ipc::SubscribedStreamInfo* matched = nullptr;
    if (!is_stream_sub && req_sensor == "*") {
        if (!sack.streams.empty()) {
            matched = &sack.streams.front();
        }
    } else if (is_stream_sub) {
        for (const auto& info : sack.streams) {
            if (info.stream_id == explicit_stream_id) {
                matched = &info;
                break;
            }
        }
    } else {
        for (const auto& info : sack.streams) {
            if (info.sensor_id == req_sensor || info.stream_name == req_sensor) {
                matched = &info;
                break;
            }
        }
    }

    if (!matched) {
        gs_sim_subscription_ack_t nf_ack{};
        nf_ack.run_id = client->remote_run_id;
        nf_ack.status = GS_SIM_ERR_NOT_FOUND;
        WriteOutputStruct(out_ack, nf_ack);
        return GS_SIM_ERR_NOT_FOUND;
    }

    RemoteSubEntry entry{};
    entry.local_sub_id = client->next_remote_local_sub_id++;
    entry.server_sub_id = matched->subscription_id;
    entry.stream_id = matched->stream_id;
    entry.generation = matched->generation > 0 ? matched->generation : 1u;
    entry.sensor_id = (!is_stream_sub && req_sensor == "*") ? "*" : matched->sensor_id;
    entry.is_wildcard = (!is_stream_sub && req_sensor == "*");
    entry.is_stream_sub = is_stream_sub;
    entry.cb = cb;
    entry.cb_ex = cb_ex;
    entry.user_data = user_data;

    client->remote_subs[entry.local_sub_id] = entry;
    RebuildRemoteSubIndices(client);

    gs_sim_subscription_ack_t local_ack{};
    local_ack.run_id = client->remote_run_id;
    local_ack.stream_id = entry.stream_id;
    local_ack.subscription_id = entry.local_sub_id;
    local_ack.generation = entry.generation;
    local_ack.effective_from.num = 0;
    local_ack.effective_from.den = 1;
    local_ack.first_expected_sequence = 1;
    local_ack.first_delivery_time.num = 0;
    local_ack.first_delivery_time.den = 1;
    local_ack.status = GS_SIM_OK;
    WriteOutputStruct(out_ack, local_ack);
    return GS_SIM_OK;
}

}  // namespace

extern "C" {

uint32_t gs_sim_get_abi_version(void) {
    return GS_SIM_C_ABI_VERSION;
}

const char* gs_sim_error_to_string(uint32_t error_code) {
    return gs::SimErrorCodeToString(static_cast<gs::SimErrorCode>(error_code));
}

void gs_sim_free_buffer(void* ptr) {
    std::free(ptr);
}

uint32_t gs_sim_server_create(const gs_sim_server_config_t* config, gs_sim_server_t** out_server) {
    if (!out_server) return GS_SIM_ERR_INVALID_ARGUMENT;
    *out_server = nullptr;
    try {
        gs::ServerConfig cfg;
        if (config) {
            gs_sim_server_config_t local{};
            if (!ReadInputStruct(config, kMinServerConfigSize, &local)) {
                return GS_SIM_ERR_UNSUPPORTED_VERSION;
            }
            if (local.step_period.den <= 0 || local.step_period.num <= 0) {
                return GS_SIM_ERR_INVALID_ARGUMENT;
            }
            cfg.stepping_mode = static_cast<gs::SteppingMode>(local.stepping_mode);
            cfg.step_period = gs::RationalTime(local.step_period.num, local.step_period.den);
            cfg.default_completion_level =
                static_cast<gs::CompletionLevel>(local.default_completion_level);
            if (local.buffer_pool_slots > 0) cfg.buffer_pool_slots = local.buffer_pool_slots;
            if (local.buffer_slot_bytes > 0) cfg.buffer_slot_bytes = local.buffer_slot_bytes;
        }
        auto* handle = new gs_sim_server_t();
        handle->impl = std::make_unique<gs::SimServerIo>(cfg);
        *out_server = handle;
        return GS_SIM_OK;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

void gs_sim_server_destroy(gs_sim_server_t* server) {
    try {
        delete server;
    } catch (...) {
    }
}

uint32_t gs_sim_server_register_stream(gs_sim_server_t* server, const gs_sim_stream_desc_t* desc) {
    if (!server || !server->impl || !desc) return GS_SIM_ERR_INVALID_ARGUMENT;
    gs_sim_stream_desc_t local{};
    if (!ReadInputStruct(desc, kMinStreamDescSize, &local)) {
        return GS_SIM_ERR_UNSUPPORTED_VERSION;
    }
    if (!local.sensor_id) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        gs::IoStreamDescriptor d;
        d.stream_id = local.stream_id;
        d.sensor_id = local.sensor_id;
        d.rate_num = local.rate_num;
        d.rate_den = local.rate_den;
        d.phase = gs::RationalTime(local.phase.num, local.phase.den > 0 ? local.phase.den : 1);
        d.is_cross_step = (local.is_cross_step != 0u);
        d.is_event_driven = (local.is_event_driven != 0u);
        d.is_ground_truth = (local.is_ground_truth != 0u);
        return ToCError(server->impl->RegisterStream(d));
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_server_start(gs_sim_server_t* server) {
    if (!server || !server->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        return ToCError(server->impl->Start());
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_server_reset(gs_sim_server_t* server) {
    if (!server || !server->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        return ToCError(server->impl->Reset());
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_server_get_run_id(const gs_sim_server_t* server, uint64_t* out_run_id) {
    if (!server || !server->impl || !out_run_id) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        *out_run_id = server->impl->GetRunId();
        return GS_SIM_OK;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_server_get_time(const gs_sim_server_t* server, gs_sim_rational_time_t* out_time) {
    if (!server || !server->impl || !out_time) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        gs::RationalTime t = server->impl->GetTime();
        out_time->num = t.num;
        out_time->den = t.den;
        return GS_SIM_OK;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_create(const gs_sim_client_config_t* config, gs_sim_client_t** out_client) {
    if (!out_client) return GS_SIM_ERR_INVALID_ARGUMENT;
    *out_client = nullptr;
    try {
        gs::ClientSdkConfig cfg;
        if (config) {
            gs_sim_client_config_t local{};
            if (!ReadInputStruct(config, kMinClientConfigSize, &local)) {
                return GS_SIM_ERR_UNSUPPORTED_VERSION;
            }
            cfg.roles_mask = local.roles_mask;
            cfg.completion_level = static_cast<gs::CompletionLevel>(local.completion_level);
            cfg.explicit_participant = (local.explicit_participant != 0u);
            if (local.default_step_timeout_ms > 0) {
                cfg.default_step_timeout_ms = local.default_step_timeout_ms;
            }
            if (local.max_buffered_samples > 0) {
                cfg.max_buffered_samples_per_stream = local.max_buffered_samples;
            }
        }
        auto* handle = new gs_sim_client_t();
        handle->cfg = cfg;
        handle->impl = std::make_unique<gs::SimClientSdk>(cfg);
        *out_client = handle;
        return GS_SIM_OK;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

void gs_sim_client_destroy(gs_sim_client_t* client) {
    try {
        if (client) {
            CloseRemoteState(client);
        }
        delete client;
    } catch (...) {
    }
}

uint32_t gs_sim_client_connect_inproc(gs_sim_client_t* client,
                                      gs_sim_server_t* server,
                                      uint64_t* out_client_id,
                                      uint64_t* out_run_id) {
    if (!client || !client->impl || !server || !server->impl) {
        return GS_SIM_ERR_INVALID_ARGUMENT;
    }
    try {
        CloseRemoteState(client);
        gs::SessionInfo info = client->impl->Connect(server->impl.get());
        if (info.error == gs::SimErrorCode::kOk) {
            client->attached_server = server->impl.get();
        }
        if (out_client_id) *out_client_id = info.client_id;
        if (out_run_id) *out_run_id = info.run_id;
        return ToCError(info.error);
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_connect_endpoint(gs_sim_client_t* client,
                                        const char* endpoint,
                                        uint64_t* out_client_id,
                                        uint64_t* out_run_id) {
    if (!client || !client->impl || !endpoint || endpoint[0] == '\0') {
        return GS_SIM_ERR_INVALID_ARGUMENT;
    }
    try {
        std::string ep(endpoint);
        std::unique_ptr<gs::SocketWireTransport> transport;
        bool using_uds = false;
        if (ep.rfind("unix://", 0) == 0) {
            std::string path = ep.substr(7);
            if (path.empty()) return GS_SIM_ERR_INVALID_ARGUMENT;
            transport = gs::ConnectUnixDomainSocket(path);
            using_uds = true;
        } else if (ep.front() == '/') {
            transport = gs::ConnectUnixDomainSocket(ep);
            using_uds = true;
        } else if (ep.rfind("tcp://", 0) == 0) {
            std::string host;
            uint16_t port = 0;
            if (!ParseTcpEndpoint(ep.substr(6), &host, &port)) {
                return GS_SIM_ERR_INVALID_ARGUMENT;
            }
            transport = gs::ConnectTcp(host, port);
        } else {
            return GS_SIM_ERR_INVALID_ARGUMENT;
        }

        if (!transport || !transport->IsOpen()) {
            return GS_SIM_ERR_NOT_FOUND;
        }

        if (client->impl->IsConnected()) {
            (void)client->impl->Disconnect();
        }
        client->attached_server = nullptr;
        CloseRemoteState(client);

        // Perform real wire-protocol kConnect handshake and receive server-assigned client_id/run_id.
        gs::ipc::ConnectReq creq{};
        creq.client_name = "gs_sim_c_api";
        creq.protocol_version = gs::kWireProtocolVersion;
        creq.requested_roles = client->cfg.roles_mask != 0
                                   ? client->cfg.roles_mask
                                   : static_cast<uint32_t>(gs::ClientRole::kAdvancingClient);
        creq.prefer_shm = using_uds;
        creq.hil_mode = false;

        const uint64_t req_id = client->next_remote_req_id++;
        gs::SimErrorCode src = transport->SendFrame(gs::ipc::MakeFrame(
            gs::WireMessageType::kConnect,
            gs::ipc::EncodeConnectReq(creq),
            req_id,
            0));
        if (src != gs::SimErrorCode::kOk) {
            transport->Close();
            return ToCError(src);
        }

        gs::WireFrame ack_frame{};
        gs::SimErrorCode rrc = transport->RecvFrame(&ack_frame, 5000);
        if (rrc != gs::SimErrorCode::kOk) {
            transport->Close();
            return ToCError(rrc);
        }

        gs::ipc::ConnectAck cack{};
        if (ack_frame.header.msg_type != gs::WireMessageType::kConnectAck ||
            !gs::ipc::DecodeConnectAck(ack_frame.payload, &cack)) {
            transport->Close();
            return GS_SIM_ERR_INVALID_STATE;
        }
        if (cack.status != gs::SimErrorCode::kOk) {
            transport->Close();
            return ToCError(cack.status);
        }

        client->remote_transport = std::move(transport);
        client->endpoint = std::move(ep);
        client->remote_connected = true;
        client->remote_client_id = cack.client_id;
        client->remote_run_id = cack.run_id;
        client->remote_step_index = 0;

        // Attach POSIX SHM ring when advertised by local UDS server for zero-copy sample views.
        if (cack.supports_shm && !cack.shm_name.empty()) {
            if (client->remote_shm.Open(cack.shm_name) == gs::SimErrorCode::kOk) {
                client->remote_shm_active = true;
            }
        }

        if (out_client_id) *out_client_id = client->remote_client_id;
        if (out_run_id) *out_run_id = client->remote_run_id;
        return GS_SIM_OK;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_disconnect(gs_sim_client_t* client) {
    if (!client || !client->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        if (IsRemoteActive(client)) {
            (void)SendRemoteLifecycleOp(client,
                                        gs::ipc::ControlOp::kDisconnectReq,
                                        gs::ipc::ControlOp::kDisconnectResp);
            CloseRemoteState(client);
            return GS_SIM_OK;
        }
        client->attached_server = nullptr;
        CloseRemoteState(client);
        return ToCError(client->impl->Disconnect());
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_pause(gs_sim_client_t* client) {
    if (!client || !client->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        if (client->attached_server) {
            return ToCError(client->attached_server->Pause());
        }
        if (IsRemoteActive(client)) {
            return SendRemoteLifecycleOp(client,
                                         gs::ipc::ControlOp::kPauseReq,
                                         gs::ipc::ControlOp::kPauseResp);
        }
        return GS_SIM_ERR_INVALID_STATE;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_resume(gs_sim_client_t* client) {
    if (!client || !client->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        if (client->attached_server) {
            return ToCError(client->attached_server->Resume());
        }
        if (IsRemoteActive(client)) {
            return SendRemoteLifecycleOp(client,
                                         gs::ipc::ControlOp::kResumeReq,
                                         gs::ipc::ControlOp::kResumeResp);
        }
        return GS_SIM_ERR_INVALID_STATE;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_reset(gs_sim_client_t* client) {
    if (!client || !client->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        if (client->attached_server) {
            return ToCError(client->attached_server->Reset());
        }
        if (IsRemoteActive(client)) {
            gs::ipc::LifecycleResp lresp{};
            uint32_t rc = SendRemoteLifecycleOp(client,
                                                gs::ipc::ControlOp::kResetReq,
                                                gs::ipc::ControlOp::kResetResp,
                                                &lresp);
            if (rc == GS_SIM_OK) {
                client->remote_step_index = 0;
            }
            return rc;
        }
        return GS_SIM_ERR_INVALID_STATE;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_release_lease(gs_sim_client_t* client,
                                     const gs_sim_buffer_lease_t* lease) {
    if (!client || !client->impl || !lease) return GS_SIM_ERR_INVALID_ARGUMENT;
    gs_sim_buffer_lease_t local{};
    if (!ReadInputStruct(lease, kMinBufferLeaseSize, &local)) {
        return GS_SIM_ERR_UNSUPPORTED_VERSION;
    }
    try {
        gs::BufferLease bl;
        bl.run_batch = local.run_batch;
        bl.pool_id = local.pool_id;
        bl.slot_index = local.slot_index;
        bl.generation = local.generation;
        bl.lease_id = local.lease_id;
        if (!bl.IsValid()) return GS_SIM_ERR_INVALID_ARGUMENT;

        if (client->attached_server) {
            std::string holder;
            if (client->impl->ClientId() > 0) {
                holder = "client_" + std::to_string(client->impl->ClientId());
            }
            return ToCError(client->attached_server->ReleaseLease(bl, holder));
        }
        if (IsRemoteActive(client)) {
            return ToCError(client->remote_transport->SendFrame(gs::ipc::MakeFrame(
                gs::WireMessageType::kReleaseLease,
                gs::ipc::EncodeReleaseLease(bl),
                client->next_remote_req_id++,
                bl.run_batch != 0 ? bl.run_batch : client->remote_run_id)));
        }
        return GS_SIM_ERR_INVALID_STATE;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_subscribe_sensor(gs_sim_client_t* client,
                                        const char* sensor_id,
                                        gs_sim_sample_callback_fn callback,
                                        void* user_data,
                                        gs_sim_subscription_ack_t* out_ack) {
    if (!client || !client->impl || !sensor_id || !out_ack) {
        return GS_SIM_ERR_INVALID_ARGUMENT;
    }
    if (!ValidateOutputStruct(out_ack, kMinSubAckSize)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
    try {
        if (IsRemoteActive(client)) {
            return RemoteSubscribeCommon(client, sensor_id, 0u, false, callback, nullptr,
                                         user_data, out_ack);
        }
        gs::SubscriptionAck ack =
            client->impl->Subscribe(std::string(sensor_id), WrapCallback(callback, user_data));
        FillSubAck(ack, out_ack);
        return ToCError(ack.error);
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_subscribe_sensor_ex(gs_sim_client_t* client,
                                           const char* sensor_id,
                                           gs_sim_sample_callback_ex_fn callback,
                                           void* user_data,
                                           gs_sim_subscription_ack_t* out_ack) {
    if (!client || !client->impl || !sensor_id || !out_ack) {
        return GS_SIM_ERR_INVALID_ARGUMENT;
    }
    if (!ValidateOutputStruct(out_ack, kMinSubAckSize)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
    try {
        if (IsRemoteActive(client)) {
            return RemoteSubscribeCommon(client, sensor_id, 0u, false, nullptr, callback,
                                         user_data, out_ack);
        }
        gs::SubscriptionAck ack =
            client->impl->Subscribe(std::string(sensor_id), WrapCallbackEx(callback, user_data));
        FillSubAck(ack, out_ack);
        return ToCError(ack.error);
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_subscribe_stream(gs_sim_client_t* client,
                                        uint32_t stream_id,
                                        gs_sim_sample_callback_fn callback,
                                        void* user_data,
                                        gs_sim_subscription_ack_t* out_ack) {
    if (!client || !client->impl || !out_ack) return GS_SIM_ERR_INVALID_ARGUMENT;
    if (!ValidateOutputStruct(out_ack, kMinSubAckSize)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
    try {
        if (IsRemoteActive(client)) {
            return RemoteSubscribeCommon(client, nullptr, stream_id, true, callback, nullptr,
                                         user_data, out_ack);
        }
        gs::SubscriptionAck ack =
            client->impl->SubscribeStream(stream_id, WrapCallback(callback, user_data));
        FillSubAck(ack, out_ack);
        return ToCError(ack.error);
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_subscribe_stream_ex(gs_sim_client_t* client,
                                           uint32_t stream_id,
                                           gs_sim_sample_callback_ex_fn callback,
                                           void* user_data,
                                           gs_sim_subscription_ack_t* out_ack) {
    if (!client || !client->impl || !out_ack) return GS_SIM_ERR_INVALID_ARGUMENT;
    if (!ValidateOutputStruct(out_ack, kMinSubAckSize)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
    try {
        if (IsRemoteActive(client)) {
            return RemoteSubscribeCommon(client, nullptr, stream_id, true, nullptr, callback,
                                         user_data, out_ack);
        }
        gs::SubscriptionAck ack =
            client->impl->SubscribeStream(stream_id, WrapCallbackEx(callback, user_data));
        FillSubAck(ack, out_ack);
        return ToCError(ack.error);
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_unsubscribe(gs_sim_client_t* client, uint64_t subscription_id) {
    if (!client || !client->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        if (IsRemoteActive(client)) {
            auto it = client->remote_subs.find(subscription_id);
            if (it == client->remote_subs.end()) {
                return GS_SIM_ERR_NOT_FOUND;
            }
            const uint64_t server_sub_id = it->second.server_sub_id;
            client->remote_subs.erase(it);
            RebuildRemoteSubIndices(client);

            gs::ByteWriter w;
            w.WriteU64(server_sub_id);
            gs::SimErrorCode src = client->remote_transport->SendFrame(gs::ipc::MakeFrame(
                gs::WireMessageType::kUnsubscribe,
                w.TakeBuffer(),
                client->next_remote_req_id++,
                client->remote_run_id));
            if (src != gs::SimErrorCode::kOk) return ToCError(src);

            gs::WireFrame ack{};
            gs::SimErrorCode rrc = client->remote_transport->RecvFrame(&ack, 5000);
            if (rrc != gs::SimErrorCode::kOk) return ToCError(rrc);
            gs::ipc::SubscribeAckMsg sack{};
            if (ack.header.msg_type != gs::WireMessageType::kSubscribeAck ||
                !gs::ipc::DecodeSubscribeAck(ack.payload, &sack)) {
                return GS_SIM_ERR_INVALID_STATE;
            }
            return ToCError(sack.status);
        }
        return ToCError(client->impl->Unsubscribe(subscription_id));
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_step(gs_sim_client_t* client,
                            const gs_sim_step_request_t* req,
                            gs_sim_step_result_t* out_res) {
    if (!client || !client->impl || !out_res) return GS_SIM_ERR_INVALID_ARGUMENT;
    if (!ValidateOutputStruct(out_res, kMinStepResSize)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
    try {
        if (IsRemoteActive(client)) {
            gs_sim_step_request_t local_req{};
            if (req) {
                if (!ReadInputStruct(req, kMinStepReqSize, &local_req)) {
                    return GS_SIM_ERR_UNSUPPORTED_VERSION;
                }
            }
            const uint64_t req_id =
                local_req.request_id != 0 ? local_req.request_id : client->next_remote_req_id++;
            const gs::RunBatchId send_run =
                local_req.run_id != 0 ? local_req.run_id : client->remote_run_id;
            const uint64_t timeout_ms =
                local_req.timeout_ms > 0 ? local_req.timeout_ms : client->cfg.default_step_timeout_ms;

            gs::ipc::StepReqMsg wire_req{};
            wire_req.expected_step =
                local_req.expected_step != 0 ? local_req.expected_step : (client->remote_step_index + 1);
            wire_req.step_timeout_ms = timeout_ms;

            gs::SimErrorCode src = client->remote_transport->SendFrame(gs::ipc::MakeFrame(
                gs::WireMessageType::kStepRequest,
                gs::ipc::EncodeStepReq(wire_req),
                req_id,
                send_run));
            if (src != gs::SimErrorCode::kOk) {
                return ToCError(src);
            }

            uint32_t received_samples = 0;
            uint32_t manifest_expected = 0;
            uint32_t cb_error = GS_SIM_OK;
            gs::ipc::StepRespMsg sresp{};
            bool got_resp = false;
            const int recv_ms = static_cast<int>(std::min<uint64_t>(timeout_ms, 60000u));

            while (!got_resp) {
                gs::WireFrame frame{};
                gs::SimErrorCode rrc = client->remote_transport->RecvFrame(&frame, recv_ms);
                if (rrc != gs::SimErrorCode::kOk) {
                    return ToCError(rrc);
                }
                if (frame.header.msg_type == gs::WireMessageType::kSensorSample) {
                    uint32_t drc = DispatchRemoteSample(client, frame, &cb_error);
                    if (drc != GS_SIM_OK) {
                        return drc;
                    }
                    ++received_samples;
                } else if (frame.header.msg_type == gs::WireMessageType::kStepManifest) {
                    gs::ipc::StepManifestMsg man{};
                    if (gs::ipc::DecodeStepManifest(frame.payload, &man)) {
                        manifest_expected = man.total_expected_samples;
                    }
                } else if (frame.header.msg_type == gs::WireMessageType::kStepResponse) {
                    if (!gs::ipc::DecodeStepResp(frame.payload, &sresp)) {
                        return GS_SIM_ERR_INVALID_STATE;
                    }
                    got_resp = true;
                }
            }

            if (sresp.error == gs::SimErrorCode::kOk) {
                client->remote_step_index = sresp.step_index;
                if (sresp.run_id != 0) client->remote_run_id = sresp.run_id;

                gs::ipc::BarrierAckMsg back{};
                back.run_id = sresp.run_id;
                back.step_index = sresp.step_index;
                back.received_samples = received_samples;
                back.status = (cb_error == GS_SIM_OK) ? gs::SimErrorCode::kOk
                                                      : static_cast<gs::SimErrorCode>(cb_error);
                (void)client->remote_transport->SendFrame(gs::ipc::MakeFrame(
                    gs::WireMessageType::kBarrierAck,
                    gs::ipc::EncodeBarrierAck(back),
                    client->next_remote_req_id++,
                    sresp.run_id,
                    sresp.t_end));
            }

            uint32_t final_status =
                (sresp.error != gs::SimErrorCode::kOk) ? ToCError(sresp.error) : cb_error;

            gs_sim_step_result_t local_res{};
            local_res.run_id = sresp.run_id;
            local_res.request_id = sresp.request_id;
            local_res.step_index = sresp.step_index;
            local_res.t_start.num = sresp.t_start.num;
            local_res.t_start.den = sresp.t_start.den;
            local_res.t_end.num = sresp.t_end.num;
            local_res.t_end.den = sresp.t_end.den;
            local_res.status = final_status;
            local_res.total_expected_samples =
                manifest_expected > 0 ? manifest_expected : sresp.delivered_samples;
            WriteOutputStruct(out_res, local_res);
            return final_status;
        }

        gs::StepResponse resp;
        if (req) {
            gs_sim_step_request_t local_req{};
            if (!ReadInputStruct(req, kMinStepReqSize, &local_req)) {
                return GS_SIM_ERR_UNSUPPORTED_VERSION;
            }
            gs::StepRequest sreq;
            sreq.run_id = local_req.run_id;
            sreq.request_id = local_req.request_id;
            sreq.expected_step = local_req.expected_step;
            sreq.step_timeout_ms = local_req.timeout_ms > 0 ? local_req.timeout_ms : 5000;
            resp = client->impl->StepRaw(sreq);
        } else {
            resp = client->impl->Step();
        }
        gs_sim_step_result_t local_res{};
        local_res.run_id = resp.run_id;
        local_res.request_id = resp.request_id;
        local_res.step_index = resp.step_index;
        local_res.t_start.num = resp.t_start.num;
        local_res.t_start.den = resp.t_start.den;
        local_res.t_end.num = resp.t_end.num;
        local_res.t_end.den = resp.t_end.den;
        local_res.status = ToCError(resp.error);
        local_res.total_expected_samples = resp.total_expected_samples;
        WriteOutputStruct(out_res, local_res);
        return ToCError(resp.error);
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_acquire_control(gs_sim_client_t* client,
                                       uint32_t vehicle_id,
                                       uint32_t vehicle_generation,
                                       uint32_t domain_mask) {
    if (!client || !client->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        if (IsRemoteActive(client)) {
            gs::ipc::AcquireRoleReq areq{};
            areq.requested_roles = static_cast<uint32_t>(gs::ClientRole::kControlClient);
            areq.control_domain_mask = domain_mask != 0 ? domain_mask : 0x1Fu;
            areq.source_name = "gs_sim_c_api";

            gs::SimErrorCode src = client->remote_transport->SendFrame(gs::ipc::MakeFrame(
                gs::WireMessageType::kAcquireRole,
                gs::ipc::EncodeAcquireRoleReq(areq),
                client->next_remote_req_id++,
                client->remote_run_id));
            if (src != gs::SimErrorCode::kOk) return ToCError(src);

            gs::WireFrame resp{};
            gs::SimErrorCode rrc = client->remote_transport->RecvFrame(&resp, 5000);
            if (rrc != gs::SimErrorCode::kOk) return ToCError(rrc);

            gs::ipc::AcquireRoleAck aack{};
            if (resp.header.msg_type != gs::WireMessageType::kAcquireRoleAck ||
                !gs::ipc::DecodeAcquireRoleAck(resp.payload, &aack)) {
                return GS_SIM_ERR_INVALID_STATE;
            }
            if (aack.status == gs::SimErrorCode::kOk) {
                client->remote_authority_gen = aack.authority_generation;
                if (aack.ego_entity.IsValid()) {
                    client->remote_ego_entity = aack.ego_entity;
                } else if (vehicle_id != 0) {
                    client->remote_ego_entity = gs::EntityId{vehicle_id, vehicle_generation};
                }
            }
            return ToCError(aack.status);
        }

        gs::EntityId eid{vehicle_id, vehicle_generation};
        return ToCError(client->impl->AcquireControl(eid, domain_mask));
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_submit_control(gs_sim_client_t* client,
                                      const gs_sim_vehicle_cmd_t* cmd) {
    if (!client || !client->impl || !cmd) return GS_SIM_ERR_INVALID_ARGUMENT;
    gs_sim_vehicle_cmd_t local{};
    if (!ReadInputStruct(cmd, kMinVehicleCmdSize, &local)) {
        return GS_SIM_ERR_UNSUPPORTED_VERSION;
    }
    if (!local.source) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        gs::VehicleCommand vcmd;
        vcmd.run_batch = local.run_id;
        vcmd.vehicle_id = gs::EntityId{local.vehicle_id, local.vehicle_generation};
        vcmd.source = local.source;
        vcmd.seq = local.seq;
        vcmd.field_mask = local.field_mask;
        vcmd.lateral_mode = (local.field_mask & GS_SIM_CTRL_DOMAIN_LATERAL)
                                ? gs::LateralMode::kSteeringWheelAngleRad
                                : gs::LateralMode::kNone;
        vcmd.lateral_value = local.steering_angle_rad;
        vcmd.longitudinal_mode = (local.field_mask & GS_SIM_CTRL_DOMAIN_LONGITUDINAL)
                                     ? gs::LongitudinalMode::kTargetAccelMps2
                                     : gs::LongitudinalMode::kNone;
        vcmd.target_accel_mps2 = local.target_accel_mps2;

        if (IsRemoteActive(client)) {
            if (vcmd.run_batch == 0) vcmd.run_batch = client->remote_run_id;
            if (!vcmd.vehicle_id.IsValid()) vcmd.vehicle_id = client->remote_ego_entity;
            vcmd.authority_generation = client->remote_authority_gen;

            gs::SimErrorCode src = client->remote_transport->SendFrame(gs::ipc::MakeFrame(
                gs::WireMessageType::kVehicleCommand,
                gs::ipc::EncodeVehicleCommand(vcmd),
                client->next_remote_req_id++,
                vcmd.run_batch));
            if (src != gs::SimErrorCode::kOk) return ToCError(src);

            gs::WireFrame resp{};
            gs::SimErrorCode rrc = client->remote_transport->RecvFrame(&resp, 5000);
            if (rrc != gs::SimErrorCode::kOk) return ToCError(rrc);

            gs::ipc::CommandAckMsg cack{};
            if (resp.header.msg_type != gs::WireMessageType::kCommandAck ||
                !gs::ipc::DecodeCommandAck(resp.payload, &cack)) {
                return GS_SIM_ERR_INVALID_STATE;
            }
            return ToCError(cack.status);
        }

        return ToCError(client->impl->SubmitControl(vcmd));
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_poll_samples(gs_sim_client_t* client,
                                    uint32_t timeout_ms,
                                    uint32_t* out_sample_count) {
    if (!client || !client->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    if (out_sample_count) *out_sample_count = 0u;
    try {
        if (!IsRemoteActive(client)) {
            return client->impl->IsConnected() ? GS_SIM_OK : GS_SIM_ERR_INVALID_STATE;
        }

        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        uint32_t dispatched = 0;
        uint32_t cb_error = GS_SIM_OK;

        while (true) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline && dispatched > 0) break;
            const int rem_ms = now >= deadline
                                   ? 0
                                   : static_cast<int>(
                                         std::chrono::duration_cast<std::chrono::milliseconds>(
                                             deadline - now)
                                             .count());
            gs::WireFrame frame{};
            gs::SimErrorCode rrc = client->remote_transport->RecvFrame(&frame, rem_ms);
            if (rrc == gs::SimErrorCode::kDeliveryAckTimeout ||
                rrc == gs::SimErrorCode::kInputNotReady) {
                break;  // Timeout with no more samples ready.
            }
            if (rrc != gs::SimErrorCode::kOk) {
                if (out_sample_count) *out_sample_count = dispatched;
                return ToCError(rrc);
            }
            if (frame.header.msg_type == gs::WireMessageType::kSensorSample) {
                uint32_t drc = DispatchRemoteSample(client, frame, &cb_error);
                if (drc != GS_SIM_OK) {
                    if (out_sample_count) *out_sample_count = dispatched;
                    return drc;
                }
                ++dispatched;
            } else if (frame.header.msg_type == gs::WireMessageType::kStepResponse) {
                gs::ipc::StepRespMsg sresp{};
                if (gs::ipc::DecodeStepResp(frame.payload, &sresp)) {
                    client->remote_step_index = sresp.step_index;
                    if (sresp.run_id != 0) client->remote_run_id = sresp.run_id;
                    gs::ipc::BarrierAckMsg back{};
                    back.run_id = sresp.run_id;
                    back.step_index = sresp.step_index;
                    back.received_samples = dispatched;
                    back.status = (cb_error == GS_SIM_OK)
                                      ? gs::SimErrorCode::kOk
                                      : static_cast<gs::SimErrorCode>(cb_error);
                    (void)client->remote_transport->SendFrame(gs::ipc::MakeFrame(
                        gs::WireMessageType::kBarrierAck,
                        gs::ipc::EncodeBarrierAck(back),
                        client->next_remote_req_id++,
                        sresp.run_id,
                        sresp.t_end));
                }
                break;  // One complete step batch drained.
            }
        }

        if (out_sample_count) *out_sample_count = dispatched;
        return cb_error;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_checkpoint(gs_sim_client_t* client,
                                  uint8_t** out_data,
                                  uint32_t* out_size) {
    if (!client || !client->impl || !out_data || !out_size) {
        return GS_SIM_ERR_INVALID_ARGUMENT;
    }
    *out_data = nullptr;
    *out_size = 0u;
    try {
        if (!IsRemoteActive(client)) {
            return GS_SIM_ERR_INVALID_STATE;
        }
        gs::WireCheckpointReq creq{};
        creq.binary_format = true;
        gs::SimErrorCode src = client->remote_transport->SendFrame(gs::ipc::MakeFrame(
            gs::WireMessageType::kCheckpointRequest,
            gs::EncodeCheckpointReq(creq),
            client->next_remote_req_id++,
            client->remote_run_id));
        if (src != gs::SimErrorCode::kOk) return ToCError(src);

        gs::WireFrame resp{};
        gs::SimErrorCode rrc = client->remote_transport->RecvFrame(&resp, 10000);
        if (rrc != gs::SimErrorCode::kOk) return ToCError(rrc);

        gs::WireCheckpointResp cresp{};
        if (resp.header.msg_type != gs::WireMessageType::kCheckpointResponse ||
            !gs::DecodeCheckpointResp(resp.payload, &cresp)) {
            return GS_SIM_ERR_INVALID_STATE;
        }
        if (cresp.status != gs::SimErrorCode::kOk) {
            return ToCError(cresp.status);
        }
        if (!cresp.checkpoint_bytes.empty()) {
            void* mem = std::malloc(cresp.checkpoint_bytes.size());
            if (!mem) return GS_SIM_ERR_BUFFER_POOL_EXHAUSTED;
            std::memcpy(mem, cresp.checkpoint_bytes.data(), cresp.checkpoint_bytes.size());
            *out_data = static_cast<uint8_t*>(mem);
            *out_size = static_cast<uint32_t>(cresp.checkpoint_bytes.size());
        }
        return GS_SIM_OK;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_restore_checkpoint(gs_sim_client_t* client,
                                          const uint8_t* data,
                                          uint32_t size) {
    if (!client || !client->impl || !data || size == 0u) {
        return GS_SIM_ERR_INVALID_ARGUMENT;
    }
    try {
        if (!IsRemoteActive(client)) {
            return GS_SIM_ERR_INVALID_STATE;
        }
        gs::WireRestoreCheckpointReq rreq{};
        rreq.is_binary = true;
        rreq.checkpoint_bytes.assign(data, data + size);

        gs::SimErrorCode src = client->remote_transport->SendFrame(gs::ipc::MakeFrame(
            gs::WireMessageType::kRestoreCheckpointRequest,
            gs::EncodeRestoreCheckpointReq(rreq),
            client->next_remote_req_id++,
            client->remote_run_id));
        if (src != gs::SimErrorCode::kOk) return ToCError(src);

        gs::WireFrame resp{};
        gs::SimErrorCode rrc = client->remote_transport->RecvFrame(&resp, 10000);
        if (rrc != gs::SimErrorCode::kOk) return ToCError(rrc);

        gs::WireRestoreCheckpointResp rresp{};
        if (resp.header.msg_type != gs::WireMessageType::kRestoreCheckpointResponse ||
            !gs::DecodeRestoreCheckpointResp(resp.payload, &rresp)) {
            return GS_SIM_ERR_INVALID_STATE;
        }
        if (rresp.status == gs::SimErrorCode::kOk) {
            if (rresp.run_id != 0) client->remote_run_id = rresp.run_id;
            client->remote_step_index = rresp.step_index;
        }
        return ToCError(rresp.status);
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

}  // extern "C"
