#ifndef GS_SIM_C_API_H_
#define GS_SIM_C_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GS_SIM_C_ABI_VERSION 1u

/* Role bitmask constants matching gs::ClientRole */
#define GS_SIM_ROLE_NONE               0u
#define GS_SIM_ROLE_ADVANCING_CLIENT   (1u << 0)
#define GS_SIM_ROLE_CONTROL_CLIENT     (1u << 1)
#define GS_SIM_ROLE_OBSERVER           (1u << 2)
#define GS_SIM_ROLE_EXTERNAL_EVALUATOR (1u << 3)

/* Completion levels matching gs::CompletionLevel */
#define GS_SIM_COMPLETION_SERVER_COMPLETED   0u
#define GS_SIM_COMPLETION_DATA_RECEIVED      1u
#define GS_SIM_COMPLETION_CALLBACK_COMPLETED 2u

/* Stepping modes matching gs::SteppingMode */
#define GS_SIM_STEP_MODE_SYNCHRONOUS 0u
#define GS_SIM_STEP_MODE_REAL_TIME   1u
#define GS_SIM_STEP_MODE_FAST        2u

/* Control domain bitmask */
#define GS_SIM_CTRL_DOMAIN_LATERAL       (1u << 0)
#define GS_SIM_CTRL_DOMAIN_LONGITUDINAL  (1u << 1)
#define GS_SIM_CTRL_DOMAIN_GEAR          (1u << 2)
#define GS_SIM_CTRL_DOMAIN_PARKING_BRAKE (1u << 3)
#define GS_SIM_CTRL_DOMAIN_LIGHTING      (1u << 4)

/* Error codes matching gs::SimErrorCode */
#define GS_SIM_OK                        0u
#define GS_SIM_ERR_INVALID_FREQUENCY     2u
#define GS_SIM_ERR_UNSUPPORTED_VERSION   6u
#define GS_SIM_ERR_MODE_MISMATCH         9u
#define GS_SIM_ERR_STEP_IN_PROGRESS      10u
#define GS_SIM_ERR_STEP_CANCELLED        11u
#define GS_SIM_ERR_INPUT_NOT_READY       12u
#define GS_SIM_ERR_INVALID_STATE         14u
#define GS_SIM_ERR_REALTIME_DEADLINE     15u
#define GS_SIM_ERR_DELIVERY_ACK_TIMEOUT  16u
#define GS_SIM_ERR_UNAUTHORIZED          17u
#define GS_SIM_ERR_ROLE_CONFLICT         18u
#define GS_SIM_ERR_INVALID_ARGUMENT      19u
#define GS_SIM_ERR_BUFFER_POOL_EXHAUSTED 20u
#define GS_SIM_ERR_NOT_FOUND             22u

/* Opaque handles */
typedef struct gs_sim_server_t gs_sim_server_t;
typedef struct gs_sim_client_t gs_sim_client_t;

typedef struct gs_sim_rational_time_t {
    int64_t num;
    int64_t den;
} gs_sim_rational_time_t;

typedef struct gs_sim_server_config_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t stepping_mode;
    gs_sim_rational_time_t step_period;
    uint32_t default_completion_level;
    uint32_t buffer_pool_slots;
    uint32_t buffer_slot_bytes;
    uint32_t reserved;
} gs_sim_server_config_t;

typedef struct gs_sim_client_config_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t roles_mask;
    uint32_t completion_level;
    uint8_t explicit_participant;
    uint8_t reserved[3];
    uint64_t default_step_timeout_ms;
    uint32_t max_buffered_samples;
    uint32_t reserved2;
} gs_sim_client_config_t;

typedef struct gs_sim_stream_desc_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t stream_id;
    const char* sensor_id;
    int64_t rate_num;
    int64_t rate_den;
    gs_sim_rational_time_t phase;
    uint8_t is_cross_step;
    uint8_t is_event_driven;
    uint8_t is_ground_truth;
    uint8_t reserved;
    uint32_t reserved2;
} gs_sim_stream_desc_t;

typedef struct gs_sim_subscription_ack_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t run_id;
    uint32_t stream_id;
    uint64_t subscription_id;
    uint32_t generation;
    gs_sim_rational_time_t effective_from;
    uint64_t first_expected_sequence;
    gs_sim_rational_time_t first_delivery_time;
    uint32_t status;
    uint32_t reserved;
} gs_sim_subscription_ack_t;

typedef struct gs_sim_sample_view_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t run_id;
    uint32_t stream_id;
    uint64_t sample_id;
    uint64_t sequence;
    uint64_t frame_group_id;
    uint64_t subscription_id;
    uint32_t subscription_generation;
    gs_sim_rational_time_t sample_time_start;
    gs_sim_rational_time_t sample_time_end;
    const char* sensor_id;
    const uint8_t* data;
    uint32_t data_size;
    uint8_t valid;
    uint8_t reserved[3];
} gs_sim_sample_view_t;

typedef struct gs_sim_step_request_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t run_id;
    uint64_t request_id;
    uint64_t expected_step;
    uint64_t timeout_ms;
} gs_sim_step_request_t;

typedef struct gs_sim_step_result_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t run_id;
    uint64_t request_id;
    uint64_t step_index;
    gs_sim_rational_time_t t_start;
    gs_sim_rational_time_t t_end;
    uint32_t status;
    uint32_t total_expected_samples;
} gs_sim_step_result_t;

typedef struct gs_sim_vehicle_cmd_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t run_id;
    uint32_t vehicle_id;
    uint32_t vehicle_generation;
    const char* source;
    uint64_t seq;
    uint32_t field_mask;
    float steering_angle_rad;
    float target_accel_mps2;
    uint32_t reserved;
} gs_sim_vehicle_cmd_t;

typedef struct gs_sim_buffer_lease_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t run_batch;
    uint32_t pool_id;
    uint32_t slot_index;
    uint32_t generation;
    uint32_t reserved;
    uint64_t lease_id;
} gs_sim_buffer_lease_t;

typedef void (*gs_sim_sample_callback_fn)(const gs_sim_sample_view_t* sample, void* user_data);
typedef uint32_t (*gs_sim_sample_callback_ex_fn)(const gs_sim_sample_view_t* sample, void* user_data);

#ifndef GS_SIM_API
#if defined(_WIN32) || defined(__CYGWIN__)
#ifdef GS_SIM_C_API_BUILD
#define GS_SIM_API __declspec(dllexport)
#else
#define GS_SIM_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define GS_SIM_API __attribute__((visibility("default")))
#else
#define GS_SIM_API
#endif
#endif

/* ABI version & error string helpers */
GS_SIM_API uint32_t gs_sim_get_abi_version(void);
GS_SIM_API const char* gs_sim_error_to_string(uint32_t error_code);
GS_SIM_API void gs_sim_free_buffer(void* ptr);

/* In-process server handle management */
GS_SIM_API uint32_t gs_sim_server_create(const gs_sim_server_config_t* config, gs_sim_server_t** out_server);
GS_SIM_API void gs_sim_server_destroy(gs_sim_server_t* server);
GS_SIM_API uint32_t gs_sim_server_register_stream(gs_sim_server_t* server, const gs_sim_stream_desc_t* desc);
GS_SIM_API uint32_t gs_sim_server_start(gs_sim_server_t* server);
GS_SIM_API uint32_t gs_sim_server_reset(gs_sim_server_t* server);
GS_SIM_API uint32_t gs_sim_server_get_run_id(const gs_sim_server_t* server, uint64_t* out_run_id);
GS_SIM_API uint32_t gs_sim_server_get_time(const gs_sim_server_t* server, gs_sim_rational_time_t* out_time);

/* Client handle management */
GS_SIM_API uint32_t gs_sim_client_create(const gs_sim_client_config_t* config, gs_sim_client_t** out_client);
GS_SIM_API void gs_sim_client_destroy(gs_sim_client_t* client);
GS_SIM_API uint32_t gs_sim_client_connect_inproc(gs_sim_client_t* client,
                                                 gs_sim_server_t* server,
                                                 uint64_t* out_client_id,
                                                 uint64_t* out_run_id);
GS_SIM_API uint32_t gs_sim_client_connect_endpoint(gs_sim_client_t* client,
                                                   const char* endpoint,
                                                   uint64_t* out_client_id,
                                                   uint64_t* out_run_id);
GS_SIM_API uint32_t gs_sim_client_disconnect(gs_sim_client_t* client);
GS_SIM_API uint32_t gs_sim_client_pause(gs_sim_client_t* client);
GS_SIM_API uint32_t gs_sim_client_resume(gs_sim_client_t* client);
GS_SIM_API uint32_t gs_sim_client_reset(gs_sim_client_t* client);
GS_SIM_API uint32_t gs_sim_client_release_lease(gs_sim_client_t* client,
                                                const gs_sim_buffer_lease_t* lease);

/* Subscriptions */
GS_SIM_API uint32_t gs_sim_client_subscribe_sensor(gs_sim_client_t* client,
                                                   const char* sensor_id,
                                                   gs_sim_sample_callback_fn callback,
                                                   void* user_data,
                                                   gs_sim_subscription_ack_t* out_ack);
GS_SIM_API uint32_t gs_sim_client_subscribe_sensor_ex(gs_sim_client_t* client,
                                                      const char* sensor_id,
                                                      gs_sim_sample_callback_ex_fn callback,
                                                      void* user_data,
                                                      gs_sim_subscription_ack_t* out_ack);
GS_SIM_API uint32_t gs_sim_client_subscribe_stream(gs_sim_client_t* client,
                                                   uint32_t stream_id,
                                                   gs_sim_sample_callback_fn callback,
                                                   void* user_data,
                                                   gs_sim_subscription_ack_t* out_ack);
GS_SIM_API uint32_t gs_sim_client_subscribe_stream_ex(gs_sim_client_t* client,
                                                      uint32_t stream_id,
                                                      gs_sim_sample_callback_ex_fn callback,
                                                      void* user_data,
                                                      gs_sim_subscription_ack_t* out_ack);
GS_SIM_API uint32_t gs_sim_client_unsubscribe(gs_sim_client_t* client, uint64_t subscription_id);

/* Stepping & control */
GS_SIM_API uint32_t gs_sim_client_step(gs_sim_client_t* client,
                                       const gs_sim_step_request_t* req,
                                       gs_sim_step_result_t* out_res);
GS_SIM_API uint32_t gs_sim_client_acquire_control(gs_sim_client_t* client,
                                                  uint32_t vehicle_id,
                                                  uint32_t vehicle_generation,
                                                  uint32_t domain_mask);
GS_SIM_API uint32_t gs_sim_client_submit_control(gs_sim_client_t* client,
                                                 const gs_sim_vehicle_cmd_t* cmd);

/* Asynchronous/observer sample polling & checkpoint RPC */
GS_SIM_API uint32_t gs_sim_client_poll_samples(gs_sim_client_t* client,
                                               uint32_t timeout_ms,
                                               uint32_t* out_sample_count);
GS_SIM_API uint32_t gs_sim_client_checkpoint(gs_sim_client_t* client,
                                             uint8_t** out_data,
                                             uint32_t* out_size);
GS_SIM_API uint32_t gs_sim_client_restore_checkpoint(gs_sim_client_t* client,
                                                     const uint8_t* data,
                                                     uint32_t size);

#ifdef __cplusplus
}
#endif

#endif /* GS_SIM_C_API_H_ */
