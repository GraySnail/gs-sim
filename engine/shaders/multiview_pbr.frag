#version 450

struct MultiviewCameraData {
    mat4 view_proj;
    mat4 view_matrix;
    vec4 camera_pos_world;
};

layout(set = 0, binding = 0, std140) uniform MultiviewUBO {
    MultiviewCameraData views[6];
    vec4 sun_dir_intensity;
    vec4 sun_color_ambient;
    vec4 sky_color;
    vec4 ground_color;
} ubo;

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec4 in_base_color_rough;
layout(location = 3) flat in uint in_entity_id;
layout(location = 4) flat in uint in_view_idx;

layout(location = 0) out vec4 out_color;
layout(location = 1) out uint out_instance_id;

void main() {
    vec3 N = normalize(in_world_normal);
    vec3 cam_pos = ubo.views[in_view_idx].camera_pos_world.xyz;
    vec3 V = normalize(cam_pos - in_world_pos);
    vec3 L = normalize(ubo.sun_dir_intensity.xyz);
    vec3 H = normalize(V + L);

    vec3 albedo = in_base_color_rough.rgb;
    float roughness = clamp(in_base_color_rough.w, 0.05, 1.0);

    float NdotL = max(dot(N, L), 0.0);
    float spec_exp = mix(96.0, 8.0, roughness);
    float spec = pow(max(dot(N, H), 0.0), spec_exp) * (1.0 - 0.6 * roughness) * 0.4;

    vec3 sun_rad = ubo.sun_color_ambient.rgb * ubo.sun_dir_intensity.w;
    vec3 direct = (albedo + vec3(spec)) * sun_rad * NdotL;
    vec3 ambient = albedo * mix(ubo.ground_color.rgb, ubo.sky_color.rgb, clamp(N.z * 0.5 + 0.5, 0.0, 1.0)) *
                   ubo.sun_color_ambient.w;

    out_color = vec4(max(direct + ambient, vec3(0.0)), 1.0);
    out_instance_id = in_entity_id;
}
