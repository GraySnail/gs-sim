#version 450
#extension GL_EXT_multiview : require

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

struct MultiviewCameraData {
    mat4 view_proj;
    mat4 view_matrix;
    vec4 camera_pos_world;
};

layout(set = 0, binding = 0, std140) uniform MultiviewUBO {
    MultiviewCameraData views[6];
    vec4 sun_dir_intensity;   // xyz = sun dir, w = irradiance
    vec4 sun_color_ambient;   // rgb = sun color, w = ambient strength
    vec4 sky_color;           // rgb = sky color
    vec4 ground_color;        // rgb = ground color
} ubo;

struct MultiviewInstanceData {
    mat4 model;
    vec4 base_color_roughness;  // rgb = albedo, w = roughness
    uvec4 ids;                  // x = entity_id, y = material_id, z = semantic_id, w = reserved
};

layout(set = 0, binding = 1, std430) readonly buffer MultiviewInstanceBuffer {
    MultiviewInstanceData instances[];
} inst_buf;

layout(push_constant) uniform ViewPushConst {
    int view_override;  // < 0 -> use gl_ViewIndex; >= 0 -> explicit per-view indirect mode
} pc;

layout(location = 0) out vec3 out_world_pos;
layout(location = 1) out vec3 out_world_normal;
layout(location = 2) out vec4 out_base_color_rough;
layout(location = 3) flat out uint out_entity_id;
layout(location = 4) flat out uint out_view_idx;

void main() {
    uint view_idx = (pc.view_override >= 0) ? uint(pc.view_override) : uint(gl_ViewIndex);
    view_idx = min(view_idx, 5u);

    MultiviewInstanceData inst = inst_buf.instances[gl_InstanceIndex];
    vec4 world_pos = inst.model * vec4(in_pos, 1.0);
    vec3 world_normal = normalize(mat3(inst.model) * in_normal);

    out_world_pos = world_pos.xyz;
    out_world_normal = world_normal;
    out_base_color_rough = inst.base_color_roughness;
    out_entity_id = inst.ids.x;
    out_view_idx = view_idx;

    gl_Position = ubo.views[view_idx].view_proj * world_pos;
}
