#include "interfaces/c_api/gs_sim_c_api.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "interfaces/client/sim_client_sdk.hpp"
#include "interfaces/network/wire_protocol.hpp"
#include "interfaces/server/sim_server_io.hpp"

struct gs_sim_server_t {
    std::unique_ptr<gs::SimServerIo> impl;
};

struct gs_sim_client_t {
    std::unique_ptr<gs::SimClientSdk> impl;
    gs::SimServerIo* attached_server = nullptr;
    std::unique_ptr<gs::IWireTransport> remote_transport;
    std::string endpoint;
    uint64_t next_remote_req_id = 1;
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

uint32_t SendRemoteControlOp(gs_sim_client_t* client, uint16_t op_code) {
    if (!client || !client->remote_transport || !client->remote_transport->IsOpen()) {
        return GS_SIM_ERR_INVALID_STATE;
    }
    gs::ByteWriter w;
    w.WriteU16(op_code);
    w.WriteU32(0u);  // empty control body
    gs::WireFrame frame;
    frame.header.msg_type = gs::WireMessageType::kEventNotice;
    frame.header.request_id = client->next_remote_req_id++;
    frame.header.run_id = client->impl ? client->impl->RunId() : 0;
    frame.payload = w.TakeBuffer();
    return ToCError(client->remote_transport->SendFrame(frame));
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
        handle->impl = std::make_unique<gs::SimClientSdk>(cfg);
        *out_client = handle;
        return GS_SIM_OK;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

void gs_sim_client_destroy(gs_sim_client_t* client) {
    try {
        if (client && client->remote_transport) {
            client->remote_transport->Close();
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
        if (client->remote_transport) {
            client->remote_transport->Close();
            client->remote_transport.reset();
            client->endpoint.clear();
        }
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
        if (ep.rfind("unix://", 0) == 0) {
            std::string path = ep.substr(7);
            if (path.empty()) return GS_SIM_ERR_INVALID_ARGUMENT;
            transport = gs::ConnectUnixDomainSocket(path);
        } else if (ep.front() == '/') {
            transport = gs::ConnectUnixDomainSocket(ep);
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
        if (client->remote_transport) {
            client->remote_transport->Close();
        }
        client->remote_transport = std::move(transport);
        client->endpoint = std::move(ep);
        if (out_client_id) *out_client_id = 1u;
        if (out_run_id) *out_run_id = 1u;
        return GS_SIM_OK;
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_disconnect(gs_sim_client_t* client) {
    if (!client || !client->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        client->attached_server = nullptr;
        if (client->remote_transport) {
            client->remote_transport->Close();
            client->remote_transport.reset();
            client->endpoint.clear();
        }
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
        if (client->remote_transport && client->remote_transport->IsOpen()) {
            return SendRemoteControlOp(client, 5u);  // ControlOp::kPauseReq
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
        if (client->remote_transport && client->remote_transport->IsOpen()) {
            return SendRemoteControlOp(client, 7u);  // ControlOp::kResumeReq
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
        if (client->remote_transport && client->remote_transport->IsOpen()) {
            return SendRemoteControlOp(client, 11u);  // ControlOp::kResetReq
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
        if (client->remote_transport && client->remote_transport->IsOpen()) {
            gs::ByteWriter w;
            w.WriteBufferLease(bl);
            gs::WireFrame frame;
            frame.header.msg_type = gs::WireMessageType::kReleaseLease;
            frame.header.request_id = client->next_remote_req_id++;
            frame.header.run_id = bl.run_batch;
            frame.payload = w.TakeBuffer();
            return ToCError(client->remote_transport->SendFrame(frame));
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
        return ToCError(client->impl->SubmitControl(vcmd));
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

}  // extern "C"
