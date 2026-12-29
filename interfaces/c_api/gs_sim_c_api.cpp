#include "interfaces/c_api/gs_sim_c_api.h"

#include <cstdlib>
#include <cstring>
#include <memory>

#include "interfaces/client/sim_client_sdk.hpp"
#include "interfaces/server/sim_server_io.hpp"

struct gs_sim_server_t {
    std::unique_ptr<gs::SimServerIo> impl;
};

struct gs_sim_client_t {
    std::unique_ptr<gs::SimClientSdk> impl;
};

namespace {

template <typename T>
bool CheckStructHeader(const T* s) {
    return s != nullptr && s->struct_size == sizeof(T) && s->abi_version == GS_SIM_C_ABI_VERSION;
}

uint32_t ToCError(gs::SimErrorCode code) {
    return static_cast<uint32_t>(code);
}

gs::SampleCallback WrapCallback(gs_sim_sample_callback_fn cb, void* user_data) {
    if (!cb) return {};
    return [cb, user_data](const gs::DeliveredSample& sample) {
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
        cb(&view, user_data);
    };
}

void FillSubAck(const gs::SubscriptionAck& in, gs_sim_subscription_ack_t* out) {
    out->struct_size = static_cast<uint32_t>(sizeof(gs_sim_subscription_ack_t));
    out->abi_version = GS_SIM_C_ABI_VERSION;
    out->run_id = in.run_id;
    out->stream_id = in.stream_id;
    out->subscription_id = in.subscription_id;
    out->generation = in.generation;
    out->effective_from.num = in.effective_from.num;
    out->effective_from.den = in.effective_from.den;
    out->first_expected_sequence = in.first_expected_sequence;
    out->first_delivery_time.num = in.first_delivery_time.num;
    out->first_delivery_time.den = in.first_delivery_time.den;
    out->status = ToCError(in.error);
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
            if (!CheckStructHeader(config)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
            if (config->step_period.den <= 0 || config->step_period.num <= 0) {
                return GS_SIM_ERR_INVALID_ARGUMENT;
            }
            cfg.stepping_mode = static_cast<gs::SteppingMode>(config->stepping_mode);
            cfg.step_period = gs::RationalTime(config->step_period.num, config->step_period.den);
            cfg.default_completion_level =
                static_cast<gs::CompletionLevel>(config->default_completion_level);
            if (config->buffer_pool_slots > 0) cfg.buffer_pool_slots = config->buffer_pool_slots;
            if (config->buffer_slot_bytes > 0) cfg.buffer_slot_bytes = config->buffer_slot_bytes;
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
    if (!server || !server->impl || !desc || !desc->sensor_id) return GS_SIM_ERR_INVALID_ARGUMENT;
    if (!CheckStructHeader(desc)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
    try {
        gs::IoStreamDescriptor d;
        d.stream_id = desc->stream_id;
        d.sensor_id = desc->sensor_id;
        d.rate_num = desc->rate_num;
        d.rate_den = desc->rate_den;
        d.phase = gs::RationalTime(desc->phase.num, desc->phase.den > 0 ? desc->phase.den : 1);
        d.is_cross_step = (desc->is_cross_step != 0u);
        d.is_event_driven = (desc->is_event_driven != 0u);
        d.is_ground_truth = (desc->is_ground_truth != 0u);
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
            if (!CheckStructHeader(config)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
            cfg.roles_mask = config->roles_mask;
            cfg.completion_level = static_cast<gs::CompletionLevel>(config->completion_level);
            cfg.explicit_participant = (config->explicit_participant != 0u);
            if (config->default_step_timeout_ms > 0) {
                cfg.default_step_timeout_ms = config->default_step_timeout_ms;
            }
            if (config->max_buffered_samples > 0) {
                cfg.max_buffered_samples_per_stream = config->max_buffered_samples;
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
        gs::SessionInfo info = client->impl->Connect(server->impl.get());
        if (out_client_id) *out_client_id = info.client_id;
        if (out_run_id) *out_run_id = info.run_id;
        return ToCError(info.error);
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

uint32_t gs_sim_client_disconnect(gs_sim_client_t* client) {
    if (!client || !client->impl) return GS_SIM_ERR_INVALID_ARGUMENT;
    try {
        return ToCError(client->impl->Disconnect());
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
    if (!CheckStructHeader(out_ack)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
    try {
        gs::SubscriptionAck ack =
            client->impl->Subscribe(std::string(sensor_id), WrapCallback(callback, user_data));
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
    if (!CheckStructHeader(out_ack)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
    try {
        gs::SubscriptionAck ack =
            client->impl->SubscribeStream(stream_id, WrapCallback(callback, user_data));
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
    if (!CheckStructHeader(out_res)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
    try {
        gs::StepResponse resp;
        if (req) {
            if (!CheckStructHeader(req)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
            gs::StepRequest sreq;
            sreq.run_id = req->run_id;
            sreq.request_id = req->request_id;
            sreq.expected_step = req->expected_step;
            sreq.step_timeout_ms = req->timeout_ms > 0 ? req->timeout_ms : 5000;
            resp = client->impl->StepRaw(sreq);
        } else {
            resp = client->impl->Step();
        }
        out_res->struct_size = static_cast<uint32_t>(sizeof(gs_sim_step_result_t));
        out_res->abi_version = GS_SIM_C_ABI_VERSION;
        out_res->run_id = resp.run_id;
        out_res->request_id = resp.request_id;
        out_res->step_index = resp.step_index;
        out_res->t_start.num = resp.t_start.num;
        out_res->t_start.den = resp.t_start.den;
        out_res->t_end.num = resp.t_end.num;
        out_res->t_end.den = resp.t_end.den;
        out_res->status = ToCError(resp.error);
        out_res->total_expected_samples = resp.total_expected_samples;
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
    if (!client || !client->impl || !cmd || !cmd->source) return GS_SIM_ERR_INVALID_ARGUMENT;
    if (!CheckStructHeader(cmd)) return GS_SIM_ERR_UNSUPPORTED_VERSION;
    try {
        gs::VehicleCommand vcmd;
        vcmd.run_batch = cmd->run_id;
        vcmd.vehicle_id = gs::EntityId{cmd->vehicle_id, cmd->vehicle_generation};
        vcmd.source = cmd->source;
        vcmd.seq = cmd->seq;
        vcmd.field_mask = cmd->field_mask;
        vcmd.lateral_mode = (cmd->field_mask & GS_SIM_CTRL_DOMAIN_LATERAL)
                                ? gs::LateralMode::kSteeringWheelAngleRad
                                : gs::LateralMode::kNone;
        vcmd.lateral_value = cmd->steering_angle_rad;
        vcmd.longitudinal_mode = (cmd->field_mask & GS_SIM_CTRL_DOMAIN_LONGITUDINAL)
                                     ? gs::LongitudinalMode::kTargetAccelMps2
                                     : gs::LongitudinalMode::kNone;
        vcmd.target_accel_mps2 = cmd->target_accel_mps2;
        return ToCError(client->impl->SubmitControl(vcmd));
    } catch (...) {
        return GS_SIM_ERR_INVALID_STATE;
    }
}

}  // extern "C"
