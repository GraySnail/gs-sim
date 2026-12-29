#ifndef GS_SIM_CPP14_HPP_
#define GS_SIM_CPP14_HPP_

// Header-only C++14 compatible thin client wrapper around the stable C ABI.
// Strictly avoids C++17 features so legacy C++14 codebases can link sim_io cleanly.

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "interfaces/c_api/gs_sim_c_api.h"

namespace gs {
namespace cpp14 {

struct RationalTime {
    int64_t num;
    int64_t den;

    RationalTime(int64_t n = 0, int64_t d = 1) : num(n), den(d) {}
    double ToSeconds() const {
        return den != 0 ? (static_cast<double>(num) / static_cast<double>(den)) : 0.0;
    }
};

struct StreamDesc {
    uint32_t stream_id;
    std::string sensor_id;
    int64_t rate_num;
    int64_t rate_den;
    RationalTime phase;
    bool is_cross_step;
    bool is_event_driven;
    bool is_ground_truth;

    StreamDesc()
        : stream_id(0),
          rate_num(30),
          rate_den(1),
          phase(0, 1),
          is_cross_step(false),
          is_event_driven(false),
          is_ground_truth(false) {}
};

struct SubscriptionAck {
    uint64_t run_id;
    uint32_t stream_id;
    uint64_t subscription_id;
    uint32_t generation;
    RationalTime effective_from;
    uint64_t first_expected_sequence;
    RationalTime first_delivery_time;
    uint32_t status;

    SubscriptionAck()
        : run_id(0),
          stream_id(0),
          subscription_id(0),
          generation(0),
          first_expected_sequence(0),
          status(GS_SIM_OK) {}

    bool Ok() const { return status == GS_SIM_OK; }
};

struct Sample {
    uint64_t run_id;
    uint32_t stream_id;
    uint64_t sample_id;
    uint64_t sequence;
    uint64_t frame_group_id;
    uint64_t subscription_id;
    uint32_t subscription_generation;
    RationalTime sample_time_start;
    RationalTime sample_time_end;
    std::string sensor_id;
    std::vector<uint8_t> data;
    bool valid;

    Sample()
        : run_id(0),
          stream_id(0),
          sample_id(0),
          sequence(0),
          frame_group_id(0),
          subscription_id(0),
          subscription_generation(0),
          valid(false) {}
};

struct StepResult {
    uint64_t run_id;
    uint64_t request_id;
    uint64_t step_index;
    RationalTime t_start;
    RationalTime t_end;
    uint32_t status;
    uint32_t total_expected_samples;

    StepResult()
        : run_id(0),
          request_id(0),
          step_index(0),
          status(GS_SIM_OK),
          total_expected_samples(0) {}

    bool Ok() const { return status == GS_SIM_OK; }
};

struct VehicleCommand {
    uint64_t run_id;
    uint32_t vehicle_id;
    uint32_t vehicle_generation;
    std::string source;
    uint64_t seq;
    uint32_t field_mask;
    float steering_angle_rad;
    float target_accel_mps2;

    VehicleCommand()
        : run_id(0),
          vehicle_id(0),
          vehicle_generation(1),
          seq(0),
          field_mask(0),
          steering_angle_rad(0.0f),
          target_accel_mps2(0.0f) {}
};

struct BufferLease {
    uint64_t run_batch;
    uint32_t pool_id;
    uint32_t slot_index;
    uint32_t generation;
    uint64_t lease_id;

    BufferLease()
        : run_batch(0), pool_id(0), slot_index(0), generation(0), lease_id(0) {}
};

class Server {
public:
    explicit Server(RationalTime step_period = RationalTime(1, 30),
                    uint32_t stepping_mode = GS_SIM_STEP_MODE_SYNCHRONOUS,
                    uint32_t completion_level = GS_SIM_COMPLETION_CALLBACK_COMPLETED,
                    uint32_t pool_slots = 16,
                    uint32_t slot_bytes = 4096)
        : handle_(nullptr) {
        gs_sim_server_config_t cfg;
        std::memset(&cfg, 0, sizeof(cfg));
        cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
        cfg.abi_version = GS_SIM_C_ABI_VERSION;
        cfg.stepping_mode = stepping_mode;
        cfg.step_period.num = step_period.num;
        cfg.step_period.den = step_period.den;
        cfg.default_completion_level = completion_level;
        cfg.buffer_pool_slots = pool_slots;
        cfg.buffer_slot_bytes = slot_bytes;
        gs_sim_server_create(&cfg, &handle_);
    }

    ~Server() {
        if (handle_) {
            gs_sim_server_destroy(handle_);
            handle_ = nullptr;
        }
    }

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    bool IsValid() const { return handle_ != nullptr; }
    gs_sim_server_t* RawHandle() const { return handle_; }

    uint32_t RegisterStream(const StreamDesc& desc) {
        gs_sim_stream_desc_t cdesc;
        std::memset(&cdesc, 0, sizeof(cdesc));
        cdesc.struct_size = static_cast<uint32_t>(sizeof(cdesc));
        cdesc.abi_version = GS_SIM_C_ABI_VERSION;
        cdesc.stream_id = desc.stream_id;
        cdesc.sensor_id = desc.sensor_id.c_str();
        cdesc.rate_num = desc.rate_num;
        cdesc.rate_den = desc.rate_den;
        cdesc.phase.num = desc.phase.num;
        cdesc.phase.den = desc.phase.den;
        cdesc.is_cross_step = desc.is_cross_step ? 1u : 0u;
        cdesc.is_event_driven = desc.is_event_driven ? 1u : 0u;
        cdesc.is_ground_truth = desc.is_ground_truth ? 1u : 0u;
        return gs_sim_server_register_stream(handle_, &cdesc);
    }

    uint32_t Start() { return gs_sim_server_start(handle_); }
    uint32_t Reset() { return gs_sim_server_reset(handle_); }

    uint64_t GetRunId() const {
        uint64_t rid = 0;
        gs_sim_server_get_run_id(handle_, &rid);
        return rid;
    }

    RationalTime GetTime() const {
        gs_sim_rational_time_t t = {0, 1};
        gs_sim_server_get_time(handle_, &t);
        return RationalTime(t.num, t.den);
    }

private:
    gs_sim_server_t* handle_;
};

class Client {
public:
    typedef std::function<void(const Sample&)> SampleHandler;

    explicit Client(uint32_t roles_mask = GS_SIM_ROLE_ADVANCING_CLIENT,
                    uint32_t completion_level = GS_SIM_COMPLETION_CALLBACK_COMPLETED,
                    uint64_t step_timeout_ms = 5000,
                    uint32_t max_buffered = 64)
        : handle_(nullptr), client_id_(0), run_id_(0), callback_failures_(0) {
        gs_sim_client_config_t cfg;
        std::memset(&cfg, 0, sizeof(cfg));
        cfg.struct_size = static_cast<uint32_t>(sizeof(cfg));
        cfg.abi_version = GS_SIM_C_ABI_VERSION;
        cfg.roles_mask = roles_mask;
        cfg.completion_level = completion_level;
        cfg.explicit_participant = 0u;
        cfg.default_step_timeout_ms = step_timeout_ms;
        cfg.max_buffered_samples = max_buffered;
        gs_sim_client_create(&cfg, &handle_);
    }

    ~Client() {
        Disconnect();
        if (handle_) {
            gs_sim_client_destroy(handle_);
            handle_ = nullptr;
        }
    }

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    bool IsValid() const { return handle_ != nullptr; }
    uint64_t ClientId() const { return client_id_; }
    uint64_t RunId() const { return run_id_; }
    uint64_t CallbackFailureCount() const { return callback_failures_.load(); }
    size_t ActiveCallbackBoxCount() const {
        std::lock_guard<std::mutex> lock(boxes_mu_);
        return boxes_.size();
    }

    uint32_t Connect(Server& server) {
        return gs_sim_client_connect_inproc(handle_, server.RawHandle(), &client_id_, &run_id_);
    }

    uint32_t ConnectEndpoint(const std::string& endpoint) {
        return gs_sim_client_connect_endpoint(handle_, endpoint.c_str(), &client_id_, &run_id_);
    }

    uint32_t Disconnect() {
        if (!handle_) return GS_SIM_OK;
        uint32_t rc = gs_sim_client_disconnect(handle_);
        std::lock_guard<std::mutex> lock(boxes_mu_);
        boxes_.clear();
        retired_boxes_.clear();
        return rc;
    }

    uint32_t Pause() { return gs_sim_client_pause(handle_); }
    uint32_t Resume() { return gs_sim_client_resume(handle_); }
    uint32_t Reset() { return gs_sim_client_reset(handle_); }

    uint32_t ReleaseLease(const BufferLease& lease) {
        gs_sim_buffer_lease_t cl;
        std::memset(&cl, 0, sizeof(cl));
        cl.struct_size = static_cast<uint32_t>(sizeof(cl));
        cl.abi_version = GS_SIM_C_ABI_VERSION;
        cl.run_batch = lease.run_batch;
        cl.pool_id = lease.pool_id;
        cl.slot_index = lease.slot_index;
        cl.generation = lease.generation;
        cl.lease_id = lease.lease_id;
        return gs_sim_client_release_lease(handle_, &cl);
    }

    SubscriptionAck SubscribeSensor(const std::string& sensor_id, SampleHandler handler) {
        std::unique_ptr<CallbackBox> box(new CallbackBox());
        box->handler = handler;
        box->failure_counter = &callback_failures_;
        gs_sim_subscription_ack_t cack;
        std::memset(&cack, 0, sizeof(cack));
        cack.struct_size = static_cast<uint32_t>(sizeof(cack));
        cack.abi_version = GS_SIM_C_ABI_VERSION;
        gs_sim_client_subscribe_sensor_ex(handle_, sensor_id.c_str(), &TrampolineEx, box.get(),
                                          &cack);
        if (cack.status == GS_SIM_OK) {
            std::lock_guard<std::mutex> lock(boxes_mu_);
            boxes_[cack.subscription_id] = std::move(box);
        }
        return ConvertAck(cack);
    }

    SubscriptionAck SubscribeStream(uint32_t stream_id, SampleHandler handler) {
        std::unique_ptr<CallbackBox> box(new CallbackBox());
        box->handler = handler;
        box->failure_counter = &callback_failures_;
        gs_sim_subscription_ack_t cack;
        std::memset(&cack, 0, sizeof(cack));
        cack.struct_size = static_cast<uint32_t>(sizeof(cack));
        cack.abi_version = GS_SIM_C_ABI_VERSION;
        gs_sim_client_subscribe_stream_ex(handle_, stream_id, &TrampolineEx, box.get(), &cack);
        if (cack.status == GS_SIM_OK) {
            std::lock_guard<std::mutex> lock(boxes_mu_);
            boxes_[cack.subscription_id] = std::move(box);
        }
        return ConvertAck(cack);
    }

    uint32_t Unsubscribe(uint64_t subscription_id) {
        uint32_t rc = gs_sim_client_unsubscribe(handle_, subscription_id);
        if (rc == GS_SIM_OK) {
            std::lock_guard<std::mutex> lock(boxes_mu_);
            std::map<uint64_t, std::unique_ptr<CallbackBox> >::iterator it =
                boxes_.find(subscription_id);
            if (it != boxes_.end()) {
                retired_boxes_.push_back(std::move(it->second));
                boxes_.erase(it);
            }
        }
        return rc;
    }

    StepResult Step() {
        gs_sim_step_result_t cres;
        std::memset(&cres, 0, sizeof(cres));
        cres.struct_size = static_cast<uint32_t>(sizeof(cres));
        cres.abi_version = GS_SIM_C_ABI_VERSION;
        gs_sim_client_step(handle_, nullptr, &cres);
        return ConvertStepResult(cres);
    }

    StepResult StepExplicit(uint64_t run_id,
                            uint64_t request_id,
                            uint64_t expected_step,
                            uint64_t timeout_ms = 5000) {
        gs_sim_step_request_t creq;
        std::memset(&creq, 0, sizeof(creq));
        creq.struct_size = static_cast<uint32_t>(sizeof(creq));
        creq.abi_version = GS_SIM_C_ABI_VERSION;
        creq.run_id = run_id;
        creq.request_id = request_id;
        creq.expected_step = expected_step;
        creq.timeout_ms = timeout_ms;

        gs_sim_step_result_t cres;
        std::memset(&cres, 0, sizeof(cres));
        cres.struct_size = static_cast<uint32_t>(sizeof(cres));
        cres.abi_version = GS_SIM_C_ABI_VERSION;
        gs_sim_client_step(handle_, &creq, &cres);
        return ConvertStepResult(cres);
    }

    uint32_t AcquireControl(uint32_t vehicle_id, uint32_t vehicle_gen, uint32_t domain_mask) {
        return gs_sim_client_acquire_control(handle_, vehicle_id, vehicle_gen, domain_mask);
    }

    uint32_t SubmitControl(const VehicleCommand& cmd) {
        gs_sim_vehicle_cmd_t ccmd;
        std::memset(&ccmd, 0, sizeof(ccmd));
        ccmd.struct_size = static_cast<uint32_t>(sizeof(ccmd));
        ccmd.abi_version = GS_SIM_C_ABI_VERSION;
        ccmd.run_id = cmd.run_id;
        ccmd.vehicle_id = cmd.vehicle_id;
        ccmd.vehicle_generation = cmd.vehicle_generation;
        ccmd.source = cmd.source.c_str();
        ccmd.seq = cmd.seq;
        ccmd.field_mask = cmd.field_mask;
        ccmd.steering_angle_rad = cmd.steering_angle_rad;
        ccmd.target_accel_mps2 = cmd.target_accel_mps2;
        return gs_sim_client_submit_control(handle_, &ccmd);
    }

private:
    struct CallbackBox {
        SampleHandler handler;
        std::atomic<uint64_t>* failure_counter;
        CallbackBox() : failure_counter(nullptr) {}
    };

    static uint32_t TrampolineEx(const gs_sim_sample_view_t* view, void* user_data) {
        if (!view || !user_data) return GS_SIM_ERR_INVALID_ARGUMENT;
        CallbackBox* box = static_cast<CallbackBox*>(user_data);
        if (!box->handler) return GS_SIM_OK;
        Sample s;
        s.run_id = view->run_id;
        s.stream_id = view->stream_id;
        s.sample_id = view->sample_id;
        s.sequence = view->sequence;
        s.frame_group_id = view->frame_group_id;
        s.subscription_id = view->subscription_id;
        s.subscription_generation = view->subscription_generation;
        s.sample_time_start = RationalTime(view->sample_time_start.num, view->sample_time_start.den);
        s.sample_time_end = RationalTime(view->sample_time_end.num, view->sample_time_end.den);
        if (view->sensor_id) s.sensor_id = view->sensor_id;
        if (view->data && view->data_size > 0) {
            s.data.assign(view->data, view->data + view->data_size);
        }
        s.valid = (view->valid != 0u);
        try {
            box->handler(s);
            return GS_SIM_OK;
        } catch (...) {
            // Never propagate C++ exceptions across C ABI boundary; signal failure via status code.
            if (box->failure_counter) {
                box->failure_counter->fetch_add(1);
            }
            return GS_SIM_ERR_INVALID_STATE;
        }
    }

    static SubscriptionAck ConvertAck(const gs_sim_subscription_ack_t& c) {
        SubscriptionAck a;
        a.run_id = c.run_id;
        a.stream_id = c.stream_id;
        a.subscription_id = c.subscription_id;
        a.generation = c.generation;
        a.effective_from = RationalTime(c.effective_from.num, c.effective_from.den);
        a.first_expected_sequence = c.first_expected_sequence;
        a.first_delivery_time = RationalTime(c.first_delivery_time.num, c.first_delivery_time.den);
        a.status = c.status;
        return a;
    }

    static StepResult ConvertStepResult(const gs_sim_step_result_t& c) {
        StepResult r;
        r.run_id = c.run_id;
        r.request_id = c.request_id;
        r.step_index = c.step_index;
        r.t_start = RationalTime(c.t_start.num, c.t_start.den);
        r.t_end = RationalTime(c.t_end.num, c.t_end.den);
        r.status = c.status;
        r.total_expected_samples = c.total_expected_samples;
        return r;
    }

    gs_sim_client_t* handle_;
    uint64_t client_id_;
    uint64_t run_id_;
    std::atomic<uint64_t> callback_failures_;
    mutable std::mutex boxes_mu_;
    std::map<uint64_t, std::unique_ptr<CallbackBox> > boxes_;
    std::vector<std::unique_ptr<CallbackBox> > retired_boxes_;
};

}  // namespace cpp14
}  // namespace gs

#endif  // GS_SIM_CPP14_HPP_
