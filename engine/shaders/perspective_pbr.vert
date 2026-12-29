#version 450

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(set = 0, binding = 0, std140) uniform FrameViewUBO {
    mat4 view_proj;
    mat4 prev_view_proj;
    mat4 view_matrix;
    vec4 camera_pos_world;     // xyz = pos, w = prev_valid (1.0 or 0.0)
    vec4 sun_dir_intensity;    // xyz = unit dir to sun, w = irradiance
    vec4 sun_color_wetness;    // rgb = sun color, w = road wetness [0, 1]
    vec4 sky_color_fog;        // rgb = sky zenith, w = fog extinction (1/m)
    vec4 ground_color_rain;    // rgb = ground bounce, w = water film thickness (mm)
    vec4 viewport_size;        // x = width, y = height, z = znear, w = zfar
} ubo;

struct GpuInstanceData {
    mat4 model;
    mat4 prev_model;
    uvec4 ids;  // x = entity_id, y = material_index, z = material_id, w = semantic_class_id
};

layout(set = 0, binding = 1, std430) readonly buffer InstanceBuffer {
    GpuInstanceData instances[];
} instance_buf;

layout(location = 0) out vec3 out_world_pos;
layout(location = 1) out vec3 out_world_normal;
layout(location = 2) out vec2 out_uv;
layout(location = 3) out vec4 out_curr_clip;
layout(location = 4) out vec4 out_prev_clip;
layout(location = 5) out float out_linear_depth;
layout(location = 6) flat out uvec4 out_ids;

void main() {
    GpuInstanceData inst = instance_buf.instances[gl_InstanceIndex];

    vec4 world_pos = inst.model * vec4(in_pos, 1.0);
    vec4 prev_world_pos = inst.prev_model * vec4(in_pos, 1.0);

    vec4 curr_clip = ubo.view_proj * world_pos;
    vec4 prev_clip = ubo.prev_view_proj * prev_world_pos;

    // Camera optical frame: +z is optical axis forward depth in meters.
    vec4 cam_pos = ubo.view_matrix * world_pos;

    mat3 rot_mat = mat3(inst.model);
    vec3 world_normal = normalize(rot_mat * in_normal);

    out_world_pos = world_pos.xyz;
    out_world_normal = world_normal;
    out_uv = in_uv;
    out_curr_clip = curr_clip;
    out_prev_clip = prev_clip;
    out_linear_depth = cam_pos.z;
    out_ids = inst.ids;

    gl_Position = curr_clip;
}
