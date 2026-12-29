#version 450

const float kPi = 3.14159265358979323846;

layout(set = 0, binding = 0, std140) uniform FrameViewUBO {
    mat4 view_proj;
    mat4 prev_view_proj;
    mat4 view_matrix;
    vec4 camera_pos_world;     // xyz = pos, w = prev_valid
    vec4 sun_dir_intensity;    // xyz = unit dir to sun, w = irradiance
    vec4 sun_color_wetness;    // rgb = sun color, w = road wetness [0, 1]
    vec4 sky_color_fog;        // rgb = sky zenith, w = fog extinction (1/m)
    vec4 ground_color_rain;    // rgb = ground bounce, w = water film thickness (mm)
    vec4 viewport_size;        // x = width, y = height, z = znear, w = zfar
} ubo;

struct GpuMaterialData {
    vec4 base_color_metallic;   // rgb = base_color, a = metallic
    vec4 roughness_clearcoat;   // x = roughness, y = clearcoat, z = clearcoat_roughness, w = clearcoat_ior
    vec4 glass_params;          // x = ior, y = transmission, z = absorption_coeff_inv_m, w = thickness_m
    vec4 emissive_category;     // rgb = emissive, w = category (1 = road)
};

layout(set = 0, binding = 2, std430) readonly buffer MaterialBuffer {
    GpuMaterialData materials[];
} material_buf;

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec4 in_curr_clip;
layout(location = 4) in vec4 in_prev_clip;
layout(location = 5) in float in_linear_depth;
layout(location = 6) flat in uvec4 in_ids;

// MRT G-Buffer outputs:
// 0: HDR Color (R16G16B16A16_SFLOAT)
// 1: Linear optical-axis depth in meters (R32_SFLOAT)
// 2: Octahedral encoded world normal + roughness + clearcoat (R16G16B16A16_SFLOAT)
// 3: Instance ID & Material ID (R32G32_UINT, NO linear filtering)
// 4: Screen-space motion vector in pixels (R16G16_SFLOAT)
layout(location = 0) out vec4 out_hdr_color;
layout(location = 1) out float out_linear_depth;
layout(location = 2) out vec4 out_normal_roughness;
layout(location = 3) out uvec2 out_instance_material;
layout(location = 4) out vec2 out_motion_vector;

float DistributionGGX(float NdotH, float roughness) {
    float a = max(roughness * roughness, 0.002);
    float a2 = a * a;
    float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    return a2 / max(kPi * denom * denom, 1e-6);
}

float GeometrySchlickGGX(float NdotX, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotX / max(NdotX * (1.0 - k) + k, 1e-6);
}

float GeometrySmith(float NdotV, float NdotL, float roughness) {
    return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
}

vec3 FresnelSchlick(float cosTheta, vec3 F0) {
    float t = clamp(1.0 - cosTheta, 0.0, 1.0);
    float t2 = t * t;
    return F0 + (1.0 - F0) * (t2 * t2 * t);
}

float FresnelSchlickScalar(float cosTheta, float f0) {
    float t = clamp(1.0 - cosTheta, 0.0, 1.0);
    float t2 = t * t;
    return f0 + (1.0 - f0) * (t2 * t2 * t);
}

vec2 EncodeOctahedral(vec3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    vec2 p = n.xy / max(l1, 1e-6);
    if (n.z < 0.0) {
        vec2 sign_not_zero = vec2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p = (1.0 - abs(p.yx)) * sign_not_zero;
    }
    return p;
}

vec3 SampleSkyEnv(vec3 dir, float roughness, vec3 sky_color, vec3 ground_color, vec3 sun_dir, vec3 sun_color) {
    float up = clamp(dir.z * 0.5 + 0.5, 0.0, 1.0);
    vec3 hemi = mix(ground_color, sky_color, up);
    // Specular sun reflection lobe in environment for clearcoat / wet road sheen.
    float sun_align = max(dot(dir, sun_dir), 0.0);
    float spec_exp = mix(256.0, 4.0, clamp(roughness, 0.0, 1.0));
    float sun_lobe = pow(sun_align, spec_exp) * mix(1.5, 0.08, clamp(roughness, 0.0, 1.0));
    return hemi + sun_color * sun_lobe;
}

void main() {
    uint mat_index = in_ids.y;
    GpuMaterialData mat = material_buf.materials[mat_index];

    vec3 N = normalize(in_world_normal);
    vec3 V = normalize(ubo.camera_pos_world.xyz - in_world_pos);
    vec3 L = normalize(ubo.sun_dir_intensity.xyz);
    vec3 H = normalize(V + L);

    float NdotV = max(dot(N, V), 1e-4);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);

    vec3 base_color = mat.base_color_metallic.rgb;
    float metallic = clamp(mat.base_color_metallic.a, 0.0, 1.0);
    float roughness = clamp(mat.roughness_clearcoat.x, 0.04, 1.0);
    float clearcoat = clamp(mat.roughness_clearcoat.y, 0.0, 1.0);
    float clearcoat_roughness = clamp(mat.roughness_clearcoat.z, 0.02, 1.0);
    float clearcoat_ior = max(mat.roughness_clearcoat.w, 1.0);

    float ior = max(mat.glass_params.x, 1.0);
    float transmission = clamp(mat.glass_params.y, 0.0, 1.0);
    float absorption_coeff = max(mat.glass_params.z, 0.0);
    float thickness_m = max(mat.glass_params.w, 0.004);

    float wetness = clamp(ubo.sun_color_wetness.w, 0.0, 1.0);
    float category = mat.emissive_category.w;

    // Wet road specular roughness modulation and darkening (category == 1 is road).
    if (abs(category - 1.0) < 0.5 && wetness > 0.0) {
        base_color *= mix(1.0, 0.55, wetness);
        roughness = mix(roughness, 0.06, wetness);
        clearcoat = max(clearcoat, wetness * 0.65);
        clearcoat_roughness = min(clearcoat_roughness, 0.08);
        clearcoat_ior = 1.333;
    }

    vec3 sun_radiance = ubo.sun_color_wetness.rgb * ubo.sun_dir_intensity.w;
    vec3 sky_color = ubo.sky_color_fog.rgb;
    vec3 ground_color = ubo.ground_color_rain.rgb;

    // Basecoat PBR Cook-Torrance GGX.
    float f0_dielectric = pow((ior - 1.0) / (ior + 1.0), 2.0);
    vec3 F0 = mix(vec3(f0_dielectric), base_color, metallic);

    float D = DistributionGGX(NdotH, roughness);
    float G = GeometrySmith(NdotV, NdotL, roughness);
    vec3 F = FresnelSchlick(VdotH, F0);
    vec3 spec_base = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);

    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    vec3 diffuse_base = kD * base_color / kPi;
    vec3 base_direct = (diffuse_base + spec_base) * sun_radiance * NdotL;

    // Indirect sky/ground hemisphere diffuse + environment specular.
    vec3 R = reflect(-V, N);
    vec3 hemi_ambient = mix(ground_color, sky_color, clamp(N.z * 0.5 + 0.5, 0.0, 1.0));
    vec3 F_env = FresnelSchlick(NdotV, F0);
    vec3 env_spec_base = F_env * SampleSkyEnv(R, roughness, sky_color, ground_color, L, ubo.sun_color_wetness.rgb) * (1.0 - 0.5 * roughness);
    vec3 base_indirect = kD * base_color * hemi_ambient * 0.35 + env_spec_base * 0.35;
    vec3 radiance = base_direct + base_indirect;

    // 2-layer automotive clearcoat + basecoat:
    // Clearcoat transmittance attenuates basecoat, plus clearcoat Fresnel specular lobe.
    // When clearcoat == 0.0, attenuation == 1.0 and clearcoat specular == 0.0 (exact basecoat).
    if (clearcoat > 0.0) {
        float f0_cc = pow((clearcoat_ior - 1.0) / (clearcoat_ior + 1.0), 2.0);
        float Fc_v = FresnelSchlickScalar(NdotV, f0_cc);
        float Fc_l = FresnelSchlickScalar(NdotL, f0_cc);
        float Fc_h = FresnelSchlickScalar(VdotH, f0_cc);

        float D_cc = DistributionGGX(NdotH, clearcoat_roughness);
        float G_cc = GeometrySmith(NdotV, NdotL, clearcoat_roughness);
        float spec_cc = (D_cc * G_cc * Fc_h) / max(4.0 * NdotV * NdotL, 1e-4);

        float base_attenuation = 1.0 - clearcoat * max(Fc_v, Fc_l);
        vec3 env_cc = SampleSkyEnv(R, clearcoat_roughness, sky_color, ground_color, L, ubo.sun_color_wetness.rgb);
        radiance = radiance * base_attenuation
                 + vec3(clearcoat * spec_cc) * sun_radiance * NdotL
                 + vec3(clearcoat * Fc_v) * env_cc * 0.65;
    }

    // Glass Beer-Lambert transmission.
    if (transmission > 0.0) {
        float path_len = thickness_m / max(NdotV, 0.15);
        float beer_lambert = exp(-absorption_coeff * path_len);
        float f_glass = FresnelSchlickScalar(NdotV, f0_dielectric);
        vec3 refl_glass = SampleSkyEnv(R, roughness, sky_color, ground_color, L, ubo.sun_color_wetness.rgb);
        vec3 trans_env = SampleSkyEnv(-V, 0.05, sky_color, ground_color, L, ubo.sun_color_wetness.rgb);
        vec3 glass_radiance = f_glass * refl_glass + (1.0 - f_glass) * beer_lambert * base_color * trans_env;
        radiance = mix(radiance, glass_radiance, transmission);
    }

    // Emissive contribution.
    radiance += mat.emissive_category.rgb;

    // Single-application atmospheric fog extinction (never double-counted in material DB).
    float fog_ext = max(ubo.sky_color_fog.w, 0.0);
    if (fog_ext > 0.0 && in_linear_depth > 0.0) {
        float fog_trans = exp(-fog_ext * in_linear_depth);
        vec3 fog_color = mix(ground_color, sky_color, 0.65);
        radiance = mix(fog_color, radiance, fog_trans);
    }

    // Motion vector in pixel units (curr_px - prev_px).
    vec2 motion_px = vec2(0.0);
    if (ubo.camera_pos_world.w > 0.5 && in_curr_clip.w > 1e-5 && in_prev_clip.w > 1e-5) {
        vec2 curr_ndc = in_curr_clip.xy / in_curr_clip.w;
        vec2 prev_ndc = in_prev_clip.xy / in_prev_clip.w;
        motion_px = 0.5 * (curr_ndc - prev_ndc) * ubo.viewport_size.xy;
    }

    out_hdr_color = vec4(max(radiance, vec3(0.0)), 1.0);
    out_linear_depth = max(in_linear_depth, 0.0);
    out_normal_roughness = vec4(EncodeOctahedral(N), roughness, clearcoat);
    out_instance_material = uvec2(in_ids.x, (in_ids.z & 0xFFFFu) | ((in_ids.w & 0xFFFFu) << 16u));
    out_motion_vector = motion_px;
}
