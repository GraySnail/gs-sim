#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/core/math/math_types.hpp"
#include "tools/common/path_safety.hpp"

namespace gs::tools {

struct ToolVertex {
    Vec3f position{};
    Vec3f normal{0.0f, 0.0f, 1.0f};
    Vec2f uv{};
    float color[4] = {1.0f, 1.0f, 1.0f, 1.0f};
};

struct ToolPrimitiveMapping {
    uint32_t part_id = 0;
    uint32_t material_id = 0;
    uint32_t semantic_class_id = 0;
    int64_t source_road_id = 0;
    int32_t source_lane_id = 0;
    int32_t elevation_layer = 0;
};

struct ToolMaterial {
    std::string name;
    float base_color[4] = {0.5f, 0.5f, 0.5f, 1.0f};
    float metallic = 0.0f;
    float roughness = 0.85f;
    std::string pbr_preset;
    float uv_scale = 1.0f;
    std::string base_color_uri;
    std::string normal_uri;
    std::string orm_uri;
};

struct ToolMeshPrimitive {
    std::string name;
    int material_index = 0;
    std::vector<ToolVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<ToolPrimitiveMapping> primitive_mappings;  // One per triangle (indices.size() / 3)
    bool has_vertex_color = false;
};

struct ToolScene {
    std::string unit = "meters";
    std::string coord_frame = "enu";
    std::string asset_name;
    std::vector<ToolMaterial> materials;
    std::vector<ToolMeshPrimitive> primitives;
    nlohmann::json extra_metadata = nlohmann::json::object();
};

namespace detail {

inline void AppendBytes(std::vector<uint8_t>& dst, const void* src, size_t n) {
    const auto* p = reinterpret_cast<const uint8_t*>(src);
    dst.insert(dst.end(), p, p + n);
}

inline void PadTo4(std::vector<uint8_t>& buf, uint8_t pad_byte) {
    while (buf.size() % 4 != 0) {
        buf.push_back(pad_byte);
    }
}

inline Vec3f GltfYupToEnuZup(const Vec3f& v) {
    // glTF (+X right, +Y up, +Z toward viewer) -> ENU (+X east, +Y north, +Z up)
    return {v.x, -v.z, v.y};
}

}  // namespace detail

// Writes a valid glTF 2.0 Binary (.glb) file with embedded BIN buffer and
// per-primitive/per-triangle mapping extras so engine loaders and offline validators
// can inspect geometry, materials, and exact primitive-to-(part,material,semantic) tables.
inline bool WriteGlb(const ToolScene& scene, const std::string& out_path,
                     std::string* error_out = nullptr) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(out_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }

    nlohmann::json gltf;
    gltf["asset"] = {
        {"version", "2.0"},
        {"generator", "gs-sim-offline-tools-1.0"},
        {"extras", {
            {"unit", scene.unit},
            {"coord_frame", scene.coord_frame},
            {"asset_name", scene.asset_name},
        }},
    };
    if (scene.extra_metadata.is_object() && !scene.extra_metadata.empty()) {
        for (auto it = scene.extra_metadata.begin(); it != scene.extra_metadata.end(); ++it) {
            gltf["asset"]["extras"][it.key()] = it.value();
        }
    }

    gltf["scene"] = 0;
    gltf["scenes"] = nlohmann::json::array({{{"nodes", nlohmann::json::array({0})}}});

    nlohmann::json images_json = nlohmann::json::array();
    nlohmann::json textures_json = nlohmann::json::array();
    std::vector<std::string> image_uris;
    auto add_texture_uri = [&](const std::string& uri) -> int {
        for (size_t i = 0; i < image_uris.size(); ++i) {
            if (image_uris[i] == uri) {
                return static_cast<int>(i);
            }
        }
        int idx = static_cast<int>(image_uris.size());
        image_uris.push_back(uri);
        images_json.push_back({{"uri", uri}});
        textures_json.push_back({{"source", idx}});
        return idx;
    };

    nlohmann::json materials_json = nlohmann::json::array();
    if (scene.materials.empty()) {
        materials_json.push_back({
            {"name", "default"},
            {"pbrMetallicRoughness", {
                {"baseColorFactor", {0.5, 0.5, 0.5, 1.0}},
                {"metallicFactor", 0.0},
                {"roughnessFactor", 0.85},
            }},
        });
    } else {
        for (const auto& mat : scene.materials) {
            nlohmann::json pbr = {
                {"baseColorFactor", {mat.base_color[0], mat.base_color[1], mat.base_color[2], mat.base_color[3]}},
                {"metallicFactor", mat.metallic},
                {"roughnessFactor", mat.roughness},
            };
            if (!mat.base_color_uri.empty()) {
                pbr["baseColorTexture"] = {{"index", add_texture_uri(mat.base_color_uri)}};
            }
            if (!mat.orm_uri.empty()) {
                pbr["metallicRoughnessTexture"] = {{"index", add_texture_uri(mat.orm_uri)}};
            }
            nlohmann::json mat_j = {
                {"name", mat.name},
                {"pbrMetallicRoughness", std::move(pbr)},
            };
            if (!mat.normal_uri.empty()) {
                mat_j["normalTexture"] = {{"index", add_texture_uri(mat.normal_uri)}};
            }
            nlohmann::json mat_extras = nlohmann::json::object();
            if (!mat.pbr_preset.empty()) {
                mat_extras["gs_pbr_preset"] = mat.pbr_preset;
            }
            if (!mat.pbr_preset.empty() || std::abs(mat.uv_scale - 1.0f) > 1e-6f) {
                mat_extras["gs_uv_scale"] = mat.uv_scale;
            }
            if (!mat_extras.empty()) {
                mat_j["extras"] = std::move(mat_extras);
            }
            materials_json.push_back(std::move(mat_j));
        }
    }
    if (!images_json.empty()) {
        gltf["images"] = std::move(images_json);
        gltf["textures"] = std::move(textures_json);
    }
    gltf["materials"] = materials_json;

    std::vector<uint8_t> bin;
    nlohmann::json buffer_views = nlohmann::json::array();
    nlohmann::json accessors = nlohmann::json::array();
    nlohmann::json prims_json = nlohmann::json::array();

    for (const auto& prim : scene.primitives) {
        if (prim.vertices.empty() || prim.indices.empty()) continue;

        detail::PadTo4(bin, 0);
        size_t pos_offset = bin.size();
        float pmin[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
        float pmax[3] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest()};
        for (const auto& v : prim.vertices) {
            float pos[3] = {v.position.x, v.position.y, v.position.z};
            for (int k = 0; k < 3; ++k) {
                pmin[k] = std::min(pmin[k], pos[k]);
                pmax[k] = std::max(pmax[k], pos[k]);
            }
            detail::AppendBytes(bin, pos, sizeof(pos));
        }
        size_t pos_len = bin.size() - pos_offset;
        int pos_bv = static_cast<int>(buffer_views.size());
        buffer_views.push_back({{"buffer", 0}, {"byteOffset", pos_offset}, {"byteLength", pos_len}, {"target", 34962}});
        int pos_acc = static_cast<int>(accessors.size());
        accessors.push_back({
            {"bufferView", pos_bv},
            {"componentType", 5126},
            {"count", prim.vertices.size()},
            {"type", "VEC3"},
            {"min", {pmin[0], pmin[1], pmin[2]}},
            {"max", {pmax[0], pmax[1], pmax[2]}},
        });

        detail::PadTo4(bin, 0);
        size_t nrm_offset = bin.size();
        for (const auto& v : prim.vertices) {
            float nrm[3] = {v.normal.x, v.normal.y, v.normal.z};
            detail::AppendBytes(bin, nrm, sizeof(nrm));
        }
        size_t nrm_len = bin.size() - nrm_offset;
        int nrm_bv = static_cast<int>(buffer_views.size());
        buffer_views.push_back({{"buffer", 0}, {"byteOffset", nrm_offset}, {"byteLength", nrm_len}, {"target", 34962}});
        int nrm_acc = static_cast<int>(accessors.size());
        accessors.push_back({
            {"bufferView", nrm_bv},
            {"componentType", 5126},
            {"count", prim.vertices.size()},
            {"type", "VEC3"},
        });

        detail::PadTo4(bin, 0);
        size_t uv_offset = bin.size();
        for (const auto& v : prim.vertices) {
            float uv[2] = {v.uv.x, v.uv.y};
            detail::AppendBytes(bin, uv, sizeof(uv));
        }
        size_t uv_len = bin.size() - uv_offset;
        int uv_bv = static_cast<int>(buffer_views.size());
        buffer_views.push_back({{"buffer", 0}, {"byteOffset", uv_offset}, {"byteLength", uv_len}, {"target", 34962}});
        int uv_acc = static_cast<int>(accessors.size());
        accessors.push_back({
            {"bufferView", uv_bv},
            {"componentType", 5126},
            {"count", prim.vertices.size()},
            {"type", "VEC2"},
        });

        int col_acc = -1;
        if (prim.has_vertex_color) {
            detail::PadTo4(bin, 0);
            size_t col_offset = bin.size();
            for (const auto& v : prim.vertices) {
                detail::AppendBytes(bin, v.color, sizeof(v.color));
            }
            size_t col_len = bin.size() - col_offset;
            int col_bv = static_cast<int>(buffer_views.size());
            buffer_views.push_back({{"buffer", 0}, {"byteOffset", col_offset}, {"byteLength", col_len}, {"target", 34962}});
            col_acc = static_cast<int>(accessors.size());
            accessors.push_back({
                {"bufferView", col_bv},
                {"componentType", 5126},
                {"count", prim.vertices.size()},
                {"type", "VEC4"},
            });
        }

        detail::PadTo4(bin, 0);
        size_t idx_offset = bin.size();
        detail::AppendBytes(bin, prim.indices.data(), prim.indices.size() * sizeof(uint32_t));
        size_t idx_len = bin.size() - idx_offset;
        int idx_bv = static_cast<int>(buffer_views.size());
        buffer_views.push_back({{"buffer", 0}, {"byteOffset", idx_offset}, {"byteLength", idx_len}, {"target", 34963}});
        int idx_acc = static_cast<int>(accessors.size());
        accessors.push_back({
            {"bufferView", idx_bv},
            {"componentType", 5125},
            {"count", prim.indices.size()},
            {"type", "SCALAR"},
        });

        nlohmann::json attrs = {
            {"POSITION", pos_acc},
            {"NORMAL", nrm_acc},
            {"TEXCOORD_0", uv_acc},
        };
        if (col_acc >= 0) {
            attrs["COLOR_0"] = col_acc;
        }

        nlohmann::json prim_j = {
            {"attributes", std::move(attrs)},
            {"indices", idx_acc},
            {"material", std::clamp(prim.material_index, 0, static_cast<int>(materials_json.size()) - 1)},
            {"mode", 4},
        };

        nlohmann::json extras = nlohmann::json::object();
        extras["name"] = prim.name;
        if (!prim.primitive_mappings.empty()) {
            const auto& first = prim.primitive_mappings[0];
            bool all_same = true;
            for (const auto& pm : prim.primitive_mappings) {
                if (pm.part_id != first.part_id ||
                    pm.material_id != first.material_id ||
                    pm.semantic_class_id != first.semantic_class_id ||
                    pm.source_road_id != first.source_road_id ||
                    pm.source_lane_id != first.source_lane_id ||
                    pm.elevation_layer != first.elevation_layer) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                extras["uniform_mapping"] = {
                    {"part_id", first.part_id},
                    {"material_id", first.material_id},
                    {"semantic_class_id", first.semantic_class_id},
                    {"source_road_id", first.source_road_id},
                    {"source_lane_id", first.source_lane_id},
                    {"elevation_layer", first.elevation_layer},
                    {"triangle_count", prim.primitive_mappings.size()},
                };
            } else {
                nlohmann::json arr = nlohmann::json::array();
                for (const auto& pm : prim.primitive_mappings) {
                    arr.push_back({
                        {"part_id", pm.part_id},
                        {"material_id", pm.material_id},
                        {"semantic_class_id", pm.semantic_class_id},
                        {"source_road_id", pm.source_road_id},
                        {"source_lane_id", pm.source_lane_id},
                        {"elevation_layer", pm.elevation_layer},
                    });
                }
                extras["primitive_mappings"] = std::move(arr);
            }
        }
        prim_j["extras"] = std::move(extras);
        prims_json.push_back(std::move(prim_j));
    }

    detail::PadTo4(bin, 0);
    gltf["buffers"] = nlohmann::json::array({{{"byteLength", bin.size()}}});
    gltf["bufferViews"] = std::move(buffer_views);
    gltf["accessors"] = std::move(accessors);
    gltf["meshes"] = nlohmann::json::array({{
        {"name", scene.asset_name.empty() ? "gs_mesh" : scene.asset_name},
        {"primitives", std::move(prims_json)},
    }});
    gltf["nodes"] = nlohmann::json::array({{
        {"name", scene.asset_name.empty() ? "gs_root" : scene.asset_name},
        {"mesh", 0},
    }});

    std::string json_str = gltf.dump();
    std::vector<uint8_t> json_chunk(json_str.begin(), json_str.end());
    detail::PadTo4(json_chunk, 0x20);  // Space padding for JSON chunk per glTF 2.0 spec

    uint32_t total_len = 12U + 8U + static_cast<uint32_t>(json_chunk.size()) +
                         8U + static_cast<uint32_t>(bin.size());

    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs.is_open()) {
        if (error_out) *error_out = "Unable to open output GLB for writing: " + out_path;
        return false;
    }

    auto write_u32 = [&](uint32_t v) {
        ofs.write(reinterpret_cast<const char*>(&v), 4);
    };

    // GLB header: magic ("glTF" = 0x46546C67), version 2, total length
    write_u32(0x46546C67U);
    write_u32(2U);
    write_u32(total_len);

    // JSON chunk (type = 0x4E4F534A = "JSON")
    write_u32(static_cast<uint32_t>(json_chunk.size()));
    write_u32(0x4E4F534AU);
    ofs.write(reinterpret_cast<const char*>(json_chunk.data()),
              static_cast<std::streamsize>(json_chunk.size()));

    // BIN chunk (type = 0x004E4942 = "BIN\0")
    write_u32(static_cast<uint32_t>(bin.size()));
    write_u32(0x004E4942U);
    if (!bin.empty()) {
        ofs.write(reinterpret_cast<const char*>(bin.data()),
                  static_cast<std::streamsize>(bin.size()));
    }

    if (!ofs.good()) {
        if (error_out) *error_out = "Failed writing GLB file: " + out_path;
        return false;
    }
    return true;
}

struct GlbReadOptions {
    bool require_primitive_mappings = true;
    bool allow_yup_conversion = true;
};

// Reads a glTF 2.0 (.glb or .gltf) file, validates meter scale, ENU axes, non-negative node scales,
// safe relative buffer URIs, and loads per-triangle primitive mappings.
inline bool ReadGltfOrGlb(const std::string& file_path, ToolScene* scene_out,
                          const GlbReadOptions& opts = {},
                          std::string* error_out = nullptr) {
    namespace fs = std::filesystem;
    if (!scene_out) return false;
    *scene_out = ToolScene{};

    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Unable to open glTF/GLB file: " + file_path;
        return false;
    }
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    if (raw.size() < 4) {
        if (error_out) *error_out = "File too small to be valid glTF/GLB: " + file_path;
        return false;
    }

    nlohmann::json gltf;
    std::vector<uint8_t> glb_bin;
    uint32_t magic = 0;
    std::memcpy(&magic, raw.data(), 4);
    if (magic == 0x46546C67U) {
        if (raw.size() < 20) {
            if (error_out) *error_out = "Truncated GLB header";
            return false;
        }
        uint32_t version = 0, declared_len = 0;
        std::memcpy(&version, raw.data() + 4, 4);
        std::memcpy(&declared_len, raw.data() + 8, 4);
        if (version != 2 || declared_len > raw.size()) {
            if (error_out) *error_out = "Invalid GLB version or truncated payload";
            return false;
        }
        size_t offset = 12;
        bool has_json = false;
        while (offset + 8 <= declared_len) {
            uint32_t chunk_len = 0, chunk_type = 0;
            std::memcpy(&chunk_len, raw.data() + offset, 4);
            std::memcpy(&chunk_type, raw.data() + offset + 4, 4);
            offset += 8;
            if (offset + chunk_len > declared_len) {
                if (error_out) *error_out = "Truncated GLB chunk";
                return false;
            }
            if (chunk_type == 0x4E4F534AU) {
                try {
                    std::string js(reinterpret_cast<const char*>(raw.data() + offset), chunk_len);
                    gltf = nlohmann::json::parse(js);
                    has_json = true;
                } catch (const std::exception& e) {
                    if (error_out) *error_out = std::string("GLB JSON parse error: ") + e.what();
                    return false;
                }
            } else if (chunk_type == 0x004E4942U) {
                glb_bin.assign(raw.begin() + static_cast<std::ptrdiff_t>(offset),
                               raw.begin() + static_cast<std::ptrdiff_t>(offset + chunk_len));
            }
            offset += chunk_len;
        }
        if (!has_json) {
            if (error_out) *error_out = "GLB missing JSON chunk";
            return false;
        }
    } else {
        try {
            gltf = nlohmann::json::parse(raw.begin(), raw.end());
        } catch (const std::exception& e) {
            if (error_out) *error_out = std::string("glTF JSON parse error: ") + e.what();
            return false;
        }
    }

    bool convert_yup = opts.allow_yup_conversion;
    if (gltf.contains("asset") && gltf["asset"].is_object() && gltf["asset"].contains("extras") &&
        gltf["asset"]["extras"].is_object()) {
        const auto& ex = gltf["asset"]["extras"];
        scene_out->extra_metadata = ex;
        if (ex.contains("unit") && ex["unit"].is_string()) {
            scene_out->unit = ex["unit"].get<std::string>();
            if (scene_out->unit != "meters") {
                if (error_out) *error_out = "Asset unit must be 'meters', got '" + scene_out->unit + "'";
                return false;
            }
        }
        if (ex.contains("coord_frame") && ex["coord_frame"].is_string()) {
            scene_out->coord_frame = ex["coord_frame"].get<std::string>();
            if (scene_out->coord_frame == "enu") {
                convert_yup = false;
            } else if (scene_out->coord_frame != "gltf_yup" && scene_out->coord_frame != "yup") {
                if (error_out) {
                    *error_out = "Unsupported coord_frame '" + scene_out->coord_frame +
                                 "' (expected 'enu' or 'gltf_yup')";
                }
                return false;
            }
        }
        if (ex.contains("asset_name") && ex["asset_name"].is_string()) {
            scene_out->asset_name = ex["asset_name"].get<std::string>();
        }
    }

    if (gltf.contains("nodes") && gltf["nodes"].is_array()) {
        for (const auto& node : gltf["nodes"]) {
            if (scene_out->asset_name.empty() && node.contains("name") && node["name"].is_string()) {
                scene_out->asset_name = node["name"].get<std::string>();
            }
            if (node.contains("scale") && node["scale"].is_array() && node["scale"].size() == 3) {
                for (int k = 0; k < 3; ++k) {
                    float s = node["scale"][k].get<float>();
                    if (!std::isfinite(s) || s <= 0.0f) {
                        if (error_out) *error_out = "glTF node has negative, zero, or non-finite scale";
                        return false;
                    }
                }
            }
        }
    }

    // Load buffers safely.
    std::vector<std::vector<uint8_t>> buffers;
    fs::path parent_dir = fs::path(file_path).parent_path();
    if (parent_dir.empty()) parent_dir = ".";
    if (gltf.contains("buffers") && gltf["buffers"].is_array()) {
        for (size_t bi = 0; bi < gltf["buffers"].size(); ++bi) {
            const auto& b = gltf["buffers"][bi];
            if (!b.contains("uri")) {
                if (bi == 0 && !glb_bin.empty()) {
                    buffers.push_back(glb_bin);
                } else if (b.value("byteLength", 0u) == 0u) {
                    buffers.emplace_back();
                } else {
                    if (error_out) *error_out = "glTF buffer missing URI and no GLB BIN chunk";
                    return false;
                }
            } else {
                std::string uri = b["uri"].get<std::string>();
                std::string resolved, path_err;
                if (!IsRelativePathSafeWithinRoot(parent_dir.string(), uri, &resolved, &path_err)) {
                    if (error_out) *error_out = "Unsafe external glTF buffer URI: " + path_err;
                    return false;
                }
                std::ifstream bifs(resolved, std::ios::binary);
                if (!bifs.is_open()) {
                    if (error_out) *error_out = "Missing external glTF buffer: " + uri;
                    return false;
                }
                buffers.emplace_back((std::istreambuf_iterator<char>(bifs)),
                                     std::istreambuf_iterator<char>());
            }
        }
    }

    auto resolve_texture_uri = [&](int tex_idx) -> std::string {
        if (tex_idx < 0 || !gltf.contains("textures") || !gltf["textures"].is_array() ||
            static_cast<size_t>(tex_idx) >= gltf["textures"].size()) {
            return {};
        }
        int img_idx = gltf["textures"][tex_idx].value("source", -1);
        if (img_idx < 0 || !gltf.contains("images") || !gltf["images"].is_array() ||
            static_cast<size_t>(img_idx) >= gltf["images"].size()) {
            return {};
        }
        const auto& img = gltf["images"][img_idx];
        if (img.contains("uri") && img["uri"].is_string()) {
            return img["uri"].get<std::string>();
        }
        return {};
    };

    if (gltf.contains("materials") && gltf["materials"].is_array()) {
        for (const auto& m : gltf["materials"]) {
            ToolMaterial tm;
            tm.name = m.value("name", std::string("material"));
            if (m.contains("pbrMetallicRoughness") && m["pbrMetallicRoughness"].is_object()) {
                const auto& pbr = m["pbrMetallicRoughness"];
                if (pbr.contains("baseColorFactor") && pbr["baseColorFactor"].is_array() &&
                    pbr["baseColorFactor"].size() == 4) {
                    for (int k = 0; k < 4; ++k) {
                        tm.base_color[k] = pbr["baseColorFactor"][k].get<float>();
                    }
                }
                tm.metallic = pbr.value("metallicFactor", 0.0f);
                tm.roughness = pbr.value("roughnessFactor", 0.85f);
                if (pbr.contains("baseColorTexture") && pbr["baseColorTexture"].is_object()) {
                    tm.base_color_uri = resolve_texture_uri(pbr["baseColorTexture"].value("index", -1));
                }
                if (pbr.contains("metallicRoughnessTexture") && pbr["metallicRoughnessTexture"].is_object()) {
                    tm.orm_uri = resolve_texture_uri(pbr["metallicRoughnessTexture"].value("index", -1));
                }
            }
            if (m.contains("normalTexture") && m["normalTexture"].is_object()) {
                tm.normal_uri = resolve_texture_uri(m["normalTexture"].value("index", -1));
            }
            if (m.contains("extras") && m["extras"].is_object()) {
                const auto& mex = m["extras"];
                if (mex.contains("gs_pbr_preset") && mex["gs_pbr_preset"].is_string()) {
                    tm.pbr_preset = mex["gs_pbr_preset"].get<std::string>();
                }
                if (mex.contains("gs_uv_scale") && mex["gs_uv_scale"].is_number()) {
                    tm.uv_scale = mex["gs_uv_scale"].get<float>();
                }
            }
            scene_out->materials.push_back(std::move(tm));
        }
    }

    if (!gltf.contains("meshes") || !gltf["meshes"].is_array() ||
        !gltf.contains("accessors") || !gltf.contains("bufferViews")) {
        if (error_out) *error_out = "glTF missing meshes, accessors, or bufferViews";
        return false;
    }

    const auto& accessors = gltf["accessors"];
    const auto& buffer_views = gltf["bufferViews"];

    auto get_view = [&](int acc_idx, const uint8_t*& ptr, size_t& count,
                        int& comp_type, size_t& stride) -> bool {
        if (acc_idx < 0 || static_cast<size_t>(acc_idx) >= accessors.size()) return false;
        const auto& acc = accessors[acc_idx];
        int bv_idx = acc.value("bufferView", -1);
        if (bv_idx < 0 || static_cast<size_t>(bv_idx) >= buffer_views.size()) return false;
        const auto& bv = buffer_views[bv_idx];
        int buf_idx = bv.value("buffer", -1);
        if (buf_idx < 0 || static_cast<size_t>(buf_idx) >= buffers.size()) return false;

        size_t bv_off = bv.value("byteOffset", 0u);
        size_t acc_off = acc.value("byteOffset", 0u);
        count = acc.value("count", 0u);
        comp_type = acc.value("componentType", 0);
        size_t comp_size = (comp_type == 5126 || comp_type == 5125) ? 4 :
                           (comp_type == 5123 || comp_type == 5122) ? 2 : 1;
        std::string type_str = acc.value("type", "SCALAR");
        size_t num_comps = (type_str == "VEC3") ? 3 : (type_str == "VEC2") ? 2 :
                           (type_str == "VEC4") ? 4 : 1;
        stride = bv.value("byteStride", static_cast<uint32_t>(comp_size * num_comps));
        size_t start = bv_off + acc_off;
        if (count == 0 || start + (count - 1) * stride + comp_size * num_comps > buffers[buf_idx].size()) {
            return false;
        }
        ptr = buffers[buf_idx].data() + start;
        return true;
    };

    for (const auto& mesh : gltf["meshes"]) {
        if (scene_out->asset_name.empty() && mesh.contains("name") && mesh["name"].is_string()) {
            scene_out->asset_name = mesh["name"].get<std::string>();
        }
        if (!mesh.contains("primitives") || !mesh["primitives"].is_array()) continue;
        for (const auto& prim : mesh["primitives"]) {
            if (!prim.contains("attributes") || !prim["attributes"].contains("POSITION")) {
                if (error_out) *error_out = "glTF primitive missing POSITION attribute";
                return false;
            }
            const uint8_t* pos_ptr = nullptr;
            size_t pos_count = 0, pos_stride = 0;
            int pos_comp = 0;
            if (!get_view(prim["attributes"]["POSITION"].get<int>(), pos_ptr, pos_count, pos_comp, pos_stride) ||
                pos_comp != 5126) {
                if (error_out) *error_out = "Invalid glTF POSITION accessor";
                return false;
            }

            const uint8_t* nrm_ptr = nullptr;
            size_t nrm_count = 0, nrm_stride = 0;
            int nrm_comp = 0;
            bool has_nrm = prim["attributes"].contains("NORMAL") &&
                           get_view(prim["attributes"]["NORMAL"].get<int>(), nrm_ptr, nrm_count, nrm_comp, nrm_stride) &&
                           nrm_comp == 5126 && nrm_count == pos_count;

            const uint8_t* uv_ptr = nullptr;
            size_t uv_count = 0, uv_stride = 0;
            int uv_comp = 0;
            bool has_uv = prim["attributes"].contains("TEXCOORD_0") &&
                          get_view(prim["attributes"]["TEXCOORD_0"].get<int>(), uv_ptr, uv_count, uv_comp, uv_stride) &&
                          uv_comp == 5126 && uv_count == pos_count;

            const uint8_t* col_ptr = nullptr;
            size_t col_count = 0, col_stride = 0;
            int col_comp = 0;
            size_t col_num_comps = 4;
            bool has_col = false;
            if (prim["attributes"].contains("COLOR_0")) {
                int col_acc_idx = prim["attributes"]["COLOR_0"].get<int>();
                if (get_view(col_acc_idx, col_ptr, col_count, col_comp, col_stride) &&
                    col_count == pos_count &&
                    (col_comp == 5126 || col_comp == 5121 || col_comp == 5123)) {
                    std::string col_type = accessors[col_acc_idx].value("type", "VEC4");
                    if (col_type == "VEC4") {
                        col_num_comps = 4;
                        has_col = true;
                    } else if (col_type == "VEC3") {
                        col_num_comps = 3;
                        has_col = true;
                    }
                }
            }

            ToolMeshPrimitive out_prim;
            out_prim.material_index = prim.value("material", 0);
            out_prim.has_vertex_color = has_col;
            out_prim.vertices.reserve(pos_count);
            for (size_t i = 0; i < pos_count; ++i) {
                float p[3];
                std::memcpy(p, pos_ptr + i * pos_stride, 12);
                Vec3f pos{p[0], p[1], p[2]};
                if (convert_yup) pos = detail::GltfYupToEnuZup(pos);

                Vec3f nrm{0.0f, 0.0f, 1.0f};
                if (has_nrm) {
                    float n[3];
                    std::memcpy(n, nrm_ptr + i * nrm_stride, 12);
                    nrm = {n[0], n[1], n[2]};
                    if (convert_yup) nrm = detail::GltfYupToEnuZup(nrm);
                    nrm = nrm.Normalized();
                }

                Vec2f uv{0.0f, 0.0f};
                if (has_uv) {
                    float t[2];
                    std::memcpy(t, uv_ptr + i * uv_stride, 8);
                    uv = {t[0], t[1]};
                }

                ToolVertex tv;
                tv.position = pos;
                tv.normal = nrm;
                tv.uv = uv;
                if (has_col) {
                    const uint8_t* csrc = col_ptr + i * col_stride;
                    if (col_comp == 5126) {
                        std::memcpy(tv.color, csrc, col_num_comps * sizeof(float));
                    } else if (col_comp == 5121) {
                        for (size_t k = 0; k < col_num_comps; ++k) {
                            tv.color[k] = static_cast<float>(csrc[k]) / 255.0f;
                        }
                    } else if (col_comp == 5123) {
                        for (size_t k = 0; k < col_num_comps; ++k) {
                            uint16_t u16 = 0;
                            std::memcpy(&u16, csrc + k * 2, 2);
                            tv.color[k] = static_cast<float>(u16) / 65535.0f;
                        }
                    }
                    if (col_num_comps == 3) {
                        tv.color[3] = 1.0f;
                    }
                }
                out_prim.vertices.push_back(tv);
            }

            if (prim.contains("indices")) {
                const uint8_t* idx_ptr = nullptr;
                size_t idx_count = 0, idx_stride = 0;
                int idx_comp = 0;
                if (!get_view(prim["indices"].get<int>(), idx_ptr, idx_count, idx_comp, idx_stride)) {
                    if (error_out) *error_out = "Invalid glTF indices accessor";
                    return false;
                }
                out_prim.indices.reserve(idx_count);
                for (size_t i = 0; i < idx_count; ++i) {
                    uint32_t idx = 0;
                    if (idx_comp == 5125) {
                        std::memcpy(&idx, idx_ptr + i * idx_stride, 4);
                    } else if (idx_comp == 5123) {
                        uint16_t u16 = 0;
                        std::memcpy(&u16, idx_ptr + i * idx_stride, 2);
                        idx = u16;
                    } else if (idx_comp == 5121) {
                        idx = *(idx_ptr + i * idx_stride);
                    } else {
                        if (error_out) *error_out = "Unsupported glTF index component type";
                        return false;
                    }
                    if (idx >= pos_count) {
                        if (error_out) *error_out = "glTF index out of bounds";
                        return false;
                    }
                    out_prim.indices.push_back(idx);
                }
            } else {
                out_prim.indices.reserve(pos_count);
                for (uint32_t i = 0; i < static_cast<uint32_t>(pos_count); ++i) {
                    out_prim.indices.push_back(i);
                }
            }

            size_t tri_count = out_prim.indices.size() / 3;
            if (out_prim.indices.size() % 3 != 0) {
                if (error_out) *error_out = "glTF primitive index count is not a multiple of 3";
                return false;
            }

            if (prim.contains("extras") && prim["extras"].is_object()) {
                const auto& ex = prim["extras"];
                out_prim.name = ex.value("name", std::string(""));
                if (ex.contains("primitive_mappings") && ex["primitive_mappings"].is_array()) {
                    for (const auto& pm_j : ex["primitive_mappings"]) {
                        if (!pm_j.is_object() ||
                            !pm_j.contains("part_id") ||
                            !pm_j.contains("material_id") ||
                            !pm_j.contains("semantic_class_id")) {
                            if (error_out) {
                                *error_out = "Primitive mapping entry missing required (part_id, material_id, semantic_class_id)";
                            }
                            return false;
                        }
                        ToolPrimitiveMapping pm;
                        pm.part_id = pm_j["part_id"].get<uint32_t>();
                        pm.material_id = pm_j["material_id"].get<uint32_t>();
                        pm.semantic_class_id = pm_j["semantic_class_id"].get<uint32_t>();
                        pm.source_road_id = pm_j.value("source_road_id", int64_t{0});
                        pm.source_lane_id = pm_j.value("source_lane_id", int32_t{0});
                        pm.elevation_layer = pm_j.value("elevation_layer", int32_t{0});
                        out_prim.primitive_mappings.push_back(pm);
                    }
                } else if (ex.contains("uniform_mapping") && ex["uniform_mapping"].is_object()) {
                    const auto& um = ex["uniform_mapping"];
                    if (!um.contains("part_id") || !um.contains("material_id") ||
                        !um.contains("semantic_class_id")) {
                        if (error_out) {
                            *error_out = "Uniform primitive mapping missing required (part_id, material_id, semantic_class_id)";
                        }
                        return false;
                    }
                    size_t mapped_tris = um.value("triangle_count", tri_count);
                    ToolPrimitiveMapping pm;
                    pm.part_id = um["part_id"].get<uint32_t>();
                    pm.material_id = um["material_id"].get<uint32_t>();
                    pm.semantic_class_id = um["semantic_class_id"].get<uint32_t>();
                    pm.source_road_id = um.value("source_road_id", int64_t{0});
                    pm.source_lane_id = um.value("source_lane_id", int32_t{0});
                    pm.elevation_layer = um.value("elevation_layer", int32_t{0});
                    out_prim.primitive_mappings.assign(mapped_tris, pm);
                }
            }

            if (opts.require_primitive_mappings) {
                if (out_prim.primitive_mappings.size() != tri_count) {
                    if (error_out) {
                        *error_out = "Primitive mapping count mismatch: expected " +
                                     std::to_string(tri_count) + " mappings for triangles, got " +
                                     std::to_string(out_prim.primitive_mappings.size());
                    }
                    return false;
                }
                for (size_t ti = 0; ti < out_prim.primitive_mappings.size(); ++ti) {
                    const auto& pm = out_prim.primitive_mappings[ti];
                    if (pm.part_id == 0 || pm.material_id == 0 || pm.semantic_class_id == 0) {
                        if (error_out) {
                            *error_out = "Invalid zero ID in primitive mapping at triangle " +
                                         std::to_string(ti) +
                                         " (part_id=" + std::to_string(pm.part_id) +
                                         ", material_id=" + std::to_string(pm.material_id) +
                                         ", semantic_class_id=" + std::to_string(pm.semantic_class_id) + ")";
                        }
                        return false;
                    }
                }
            }

            scene_out->primitives.push_back(std::move(out_prim));
        }
    }

    if (convert_yup) {
        scene_out->coord_frame = "enu";
    }
    return true;
}

}  // namespace gs::tools
