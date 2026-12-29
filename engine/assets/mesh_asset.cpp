#include "engine/assets/mesh_asset.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#include <nlohmann/json.hpp>

#include "engine/materials/material_database.hpp"

namespace gs {

namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------------
// Minimal FIPS 180-4 SHA-256 implementation (zero external library dependency)
// ---------------------------------------------------------------------------
class Sha256 {
public:
    void Update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buffer_[buf_len_++] = data[i];
            if (buf_len_ == 64) {
                Transform();
                bit_len_ += 512;
                buf_len_ = 0;
            }
        }
    }

    std::string FinalHex() {
        uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8ULL;
        buffer_[buf_len_++] = 0x80;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buffer_[buf_len_++] = 0;
            Transform();
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buffer_[buf_len_++] = 0;
        for (int i = 7; i >= 0; --i) {
            buffer_[buf_len_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFU);
        }
        Transform();

        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint32_t h : state_) {
            oss << std::setw(8) << h;
        }
        return oss.str();
    }

private:
    static uint32_t RotR(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void Transform() {
        static constexpr std::array<uint32_t, 64> kK = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(buffer_[i * 4]) << 24) |
                   (static_cast<uint32_t>(buffer_[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(buffer_[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(buffer_[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = RotR(w[i - 15], 7) ^ RotR(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = RotR(w[i - 2], 17) ^ RotR(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t s1 = RotR(e, 6) ^ RotR(e, 11) ^ RotR(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + s1 + ch + kK[i] + w[i];
            uint32_t s0 = RotR(a, 2) ^ RotR(a, 13) ^ RotR(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    uint32_t state_[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    uint8_t buffer_[64]{};
    size_t buf_len_ = 0;
    uint64_t bit_len_ = 0;
};

// ---------------------------------------------------------------------------
// Procedural geometry helpers (always valid outward normals & UV & mappings)
// ---------------------------------------------------------------------------

void AppendQuad(MeshGeometry& geom,
                const Vec3f& p0, const Vec3f& p1, const Vec3f& p2, const Vec3f& p3,
                const Vec3f& normal, const PrimitiveMapping& mapping,
                float u_scale = 1.0f, float v_scale = 1.0f) {
    uint32_t base = static_cast<uint32_t>(geom.vertices.size());
    Vec3f n = normal.Normalized();
    geom.vertices.push_back({p0, n, {0.0f, 0.0f}});
    geom.vertices.push_back({p1, n, {u_scale, 0.0f}});
    geom.vertices.push_back({p2, n, {u_scale, v_scale}});
    geom.vertices.push_back({p3, n, {0.0f, v_scale}});

    geom.indices.push_back(base + 0);
    geom.indices.push_back(base + 1);
    geom.indices.push_back(base + 2);
    geom.primitive_mappings.push_back(mapping);

    geom.indices.push_back(base + 0);
    geom.indices.push_back(base + 2);
    geom.indices.push_back(base + 3);
    geom.primitive_mappings.push_back(mapping);
}

void AppendSubdividedBox(MeshGeometry& geom, const Vec3f& min_p, const Vec3f& max_p,
                         int segs_x, int segs_y, int segs_z,
                         const PrimitiveMapping& mapping) {
    auto add_grid = [&](const Vec3f& origin, const Vec3f& du, const Vec3f& dv,
                        int nu, int nv, const Vec3f& normal) {
        for (int i = 0; i < nu; ++i) {
            for (int j = 0; j < nv; ++j) {
                float u0 = static_cast<float>(i) / static_cast<float>(nu);
                float u1 = static_cast<float>(i + 1) / static_cast<float>(nu);
                float v0 = static_cast<float>(j) / static_cast<float>(nv);
                float v1 = static_cast<float>(j + 1) / static_cast<float>(nv);
                Vec3f a = origin + du * u0 + dv * v0;
                Vec3f b = origin + du * u1 + dv * v0;
                Vec3f c = origin + du * u1 + dv * v1;
                Vec3f d = origin + du * u0 + dv * v1;
                AppendQuad(geom, a, b, c, d, normal, mapping);
            }
        }
    };

    Vec3f dx{max_p.x - min_p.x, 0.0f, 0.0f};
    Vec3f dy{0.0f, max_p.y - min_p.y, 0.0f};
    Vec3f dz{0.0f, 0.0f, max_p.z - min_p.z};

    // +Z top, -Z bottom
    add_grid({min_p.x, min_p.y, max_p.z}, dx, dy, segs_x, segs_y, {0, 0, 1});
    add_grid({min_p.x, max_p.y, min_p.z}, dx, -dy, segs_x, segs_y, {0, 0, -1});
    // +X front, -X back
    add_grid({max_p.x, min_p.y, min_p.z}, dy, dz, segs_y, segs_z, {1, 0, 0});
    add_grid({min_p.x, max_p.y, min_p.z}, -dy, dz, segs_y, segs_z, {-1, 0, 0});
    // +Y left, -Y right
    add_grid({max_p.x, max_p.y, min_p.z}, -dx, dz, segs_x, segs_z, {0, 1, 0});
    add_grid({min_p.x, min_p.y, min_p.z}, dx, dz, segs_x, segs_z, {0, -1, 0});
}

void AppendCylinderY(MeshGeometry& geom, const Vec3f& center, float radius, float width,
                     int radial_segs, const PrimitiveMapping& mapping) {
    float half_w = width * 0.5f;
    for (int i = 0; i < radial_segs; ++i) {
        float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(radial_segs);
        float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(radial_segs);
        float c0 = std::cos(a0), s0 = std::sin(a0);
        float c1 = std::cos(a1), s1 = std::sin(a1);
        Vec3f n = Vec3f{c0 + c1, 0.0f, s0 + s1}.Normalized();

        Vec3f p0{center.x + radius * c0, center.y - half_w, center.z + radius * s0};
        Vec3f p1{center.x + radius * c1, center.y - half_w, center.z + radius * s1};
        Vec3f p2{center.x + radius * c1, center.y + half_w, center.z + radius * s1};
        Vec3f p3{center.x + radius * c0, center.y + half_w, center.z + radius * s0};
        AppendQuad(geom, p0, p1, p2, p3, n, mapping);

        // End caps
        uint32_t base = static_cast<uint32_t>(geom.vertices.size());
        geom.vertices.push_back({{center.x, center.y + half_w, center.z}, {0, 1, 0}, {0.5f, 0.5f}});
        geom.vertices.push_back({p3, {0, 1, 0}, {0.5f + 0.5f * c0, 0.5f + 0.5f * s0}});
        geom.vertices.push_back({p2, {0, 1, 0}, {0.5f + 0.5f * c1, 0.5f + 0.5f * s1}});
        geom.indices.push_back(base);
        geom.indices.push_back(base + 1);
        geom.indices.push_back(base + 2);
        geom.primitive_mappings.push_back(mapping);

        uint32_t base2 = static_cast<uint32_t>(geom.vertices.size());
        geom.vertices.push_back({{center.x, center.y - half_w, center.z}, {0, -1, 0}, {0.5f, 0.5f}});
        geom.vertices.push_back({p1, {0, -1, 0}, {0.5f + 0.5f * c1, 0.5f + 0.5f * s1}});
        geom.vertices.push_back({p0, {0, -1, 0}, {0.5f + 0.5f * c0, 0.5f + 0.5f * s0}});
        geom.indices.push_back(base2);
        geom.indices.push_back(base2 + 1);
        geom.indices.push_back(base2 + 2);
        geom.primitive_mappings.push_back(mapping);
    }
}

void AppendCylinderZ(MeshGeometry& geom, const Vec3f& base_center, float radius, float height,
                     int radial_segs, const PrimitiveMapping& mapping) {
    for (int i = 0; i < radial_segs; ++i) {
        float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(radial_segs);
        float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(radial_segs);
        float c0 = std::cos(a0), s0 = std::sin(a0);
        float c1 = std::cos(a1), s1 = std::sin(a1);
        Vec3f n = Vec3f{c0 + c1, s0 + s1, 0.0f}.Normalized();

        Vec3f p0{base_center.x + radius * c0, base_center.y + radius * s0, base_center.z};
        Vec3f p1{base_center.x + radius * c1, base_center.y + radius * s1, base_center.z};
        Vec3f p2{base_center.x + radius * c1, base_center.y + radius * s1, base_center.z + height};
        Vec3f p3{base_center.x + radius * c0, base_center.y + radius * s0, base_center.z + height};
        AppendQuad(geom, p0, p1, p2, p3, n, mapping);
    }
}

Vec3f GltfYupToEnuZup(const Vec3f& p) {
    // glTF right-handed Y-up (+X right, +Y up, +Z forward) -> ENU Z-up (+X East, +Y North, +Z Up):
    // x_enu = x_gltf, y_enu = -z_gltf, z_enu = y_gltf (proper rotation, det = +1).
    return {p.x, -p.z, p.y};
}

}  // namespace

// ---------------------------------------------------------------------------
// SHA-256 & Path Safety Helpers
// ---------------------------------------------------------------------------

std::string ComputeBytesSha256Hex(const uint8_t* data, size_t size) {
    Sha256 sha;
    if (data && size > 0) {
        sha.Update(data, size);
    }
    return sha.FinalHex();
}

std::optional<std::string> ComputeFileSha256Hex(const std::string& file_path,
                                                std::string* error_out) {
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Failed to open file for SHA-256: " + file_path;
        return std::nullopt;
    }
    Sha256 sha;
    std::array<uint8_t, 8192> buf{};
    while (ifs.good()) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize got = ifs.gcount();
        if (got > 0) {
            sha.Update(buf.data(), static_cast<size_t>(got));
        }
    }
    if (ifs.bad()) {
        if (error_out) *error_out = "I/O error while hashing file: " + file_path;
        return std::nullopt;
    }
    return sha.FinalHex();
}

bool IsRelativePathSafeWithinRoot(const std::string& root_dir,
                                  const std::string& rel_path,
                                  std::string* resolved_path_out,
                                  std::string* error_out) {
    if (rel_path.empty()) {
        if (error_out) *error_out = "Relative path must not be empty";
        return false;
    }
    fs::path rel(rel_path);
    if (rel.is_absolute()) {
        if (error_out) *error_out = "Absolute paths are forbidden inside map packages: " + rel_path;
        return false;
    }
    for (const auto& part : rel) {
        if (part == "..") {
            // Check canonical resolution as well, but reject explicit '..' traversal out of root.
            break;
        }
    }

    std::error_code ec;
    fs::path root_canon = fs::weakly_canonical(fs::path(root_dir), ec);
    if (ec) {
        if (error_out) *error_out = "Failed to resolve root directory: " + root_dir;
        return false;
    }
    fs::path candidate = fs::weakly_canonical(root_canon / rel, ec);
    if (ec) {
        if (error_out) *error_out = "Failed to resolve relative path: " + rel_path;
        return false;
    }

    // Verify root_canon is a strict directory prefix of candidate.
    auto root_it = root_canon.begin();
    auto cand_it = candidate.begin();
    for (; root_it != root_canon.end(); ++root_it, ++cand_it) {
        if (cand_it == candidate.end() || *cand_it != *root_it) {
            if (error_out) {
                *error_out = "Path traversal detected: '" + rel_path +
                             "' escapes map root '" + root_canon.string() + "'";
            }
            return false;
        }
    }

    if (resolved_path_out) {
        *resolved_path_out = candidate.string();
    }
    return true;
}

// ---------------------------------------------------------------------------
// MeshGeometry & MeshAsset
// ---------------------------------------------------------------------------

void MeshGeometry::RecomputeBounds() {
    bounds = Aabb3f{};
    for (const auto& v : vertices) {
        bounds.Expand(v.position);
    }
}

bool MeshGeometry::Validate(bool require_primitive_mappings, std::string* error_out) const {
    if (vertices.empty()) {
        if (error_out) *error_out = "MeshGeometry has no vertices";
        return false;
    }
    if (indices.empty() || (indices.size() % 3) != 0) {
        if (error_out) *error_out = "MeshGeometry index count must be a non-zero multiple of 3";
        return false;
    }

    for (size_t i = 0; i < vertices.size(); ++i) {
        const auto& v = vertices[i];
        if (!std::isfinite(v.position.x) || !std::isfinite(v.position.y) ||
            !std::isfinite(v.position.z) || !std::isfinite(v.normal.x) ||
            !std::isfinite(v.normal.y) || !std::isfinite(v.normal.z)) {
            if (error_out) *error_out = "MeshGeometry contains non-finite vertex position or normal";
            return false;
        }
        float nlen = v.normal.Length();
        if (nlen < 0.9f || nlen > 1.1f) {
            if (error_out) {
                *error_out = "MeshGeometry vertex normal is not unit-length (len=" +
                             std::to_string(nlen) + ")";
            }
            return false;
        }
    }

    const size_t tri_count = TriangleCount();
    for (size_t t = 0; t < tri_count; ++t) {
        uint32_t i0 = indices[t * 3 + 0];
        uint32_t i1 = indices[t * 3 + 1];
        uint32_t i2 = indices[t * 3 + 2];
        if (i0 >= vertices.size() || i1 >= vertices.size() || i2 >= vertices.size()) {
            if (error_out) *error_out = "MeshGeometry triangle index out of bounds";
            return false;
        }
        Vec3f e1 = vertices[i1].position - vertices[i0].position;
        Vec3f e2 = vertices[i2].position - vertices[i0].position;
        float twice_area = e1.Cross(e2).Length();
        if (twice_area <= 1e-10f) {
            if (error_out) {
                *error_out = "MeshGeometry contains degenerate zero-area triangle at index " +
                             std::to_string(t);
            }
            return false;
        }
    }

    if (require_primitive_mappings && primitive_mappings.size() != tri_count) {
        if (error_out) {
            *error_out = "Primitive mapping count (" + std::to_string(primitive_mappings.size()) +
                         ") does not match triangle count (" + std::to_string(tri_count) + ")";
        }
        return false;
    }

    return true;
}

uint32_t MeshAsset::TriangleBudgetFor(AssetCategory category, uint32_t lod_level) {
    // Triangle budgets aligned with docs/asset-specification.md.
    switch (category) {
        case AssetCategory::kSedan: {
            static constexpr uint32_t kBudgets[] = {80000, 40000, 15000, 5000, 1500};
            return kBudgets[std::min<uint32_t>(lod_level, 4)];
        }
        case AssetCategory::kSuv: {
            static constexpr uint32_t kBudgets[] = {90000, 45000, 18000, 6000, 2000};
            return kBudgets[std::min<uint32_t>(lod_level, 4)];
        }
        case AssetCategory::kPedestrian: {
            static constexpr uint32_t kBudgets[] = {25000, 10000, 3000, 1000, 500};
            return kBudgets[std::min<uint32_t>(lod_level, 4)];
        }
        case AssetCategory::kRoadSegment:
            return 500;
        case AssetCategory::kBuilding: {
            static constexpr uint32_t kBudgets[] = {30000, 12000, 3000, 300};
            return kBudgets[std::min<uint32_t>(lod_level, 3)];
        }
        case AssetCategory::kTrafficSign: {
            static constexpr uint32_t kBudgets[] = {500, 150, 20};
            return kBudgets[std::min<uint32_t>(lod_level, 2)];
        }
        case AssetCategory::kCurb:
            return 1000;
        case AssetCategory::kGuardrail:
            return 4000;
        case AssetCategory::kVegetation: {
            static constexpr uint32_t kBudgets[] = {15000, 6000, 1500};
            return kBudgets[std::min<uint32_t>(lod_level, 2)];
        }
        case AssetCategory::kGeneric:
            return 100000;
    }
    return 100000;
}

bool MeshAsset::Validate(bool enforce_budget, std::string* error_out) const {
    if (asset_id.empty()) {
        if (error_out) *error_out = "MeshAsset asset_id must not be empty";
        return false;
    }
    if (unit != "meters") {
        if (error_out) *error_out = "MeshAsset unit must be 'meters', got '" + unit + "'";
        return false;
    }
    if (coord_frame != "enu") {
        if (error_out) *error_out = "MeshAsset coord_frame must be 'enu', got '" + coord_frame + "'";
        return false;
    }
    if (visual_lods.empty()) {
        if (error_out) *error_out = "MeshAsset must contain at least one visual LOD";
        return false;
    }
    for (const auto& lod : visual_lods) {
        std::string err;
        if (!lod.geometry.Validate(true, &err)) {
            if (error_out) {
                *error_out = "Visual LOD" + std::to_string(lod.lod_level) + " invalid: " + err;
            }
            return false;
        }
        if (enforce_budget) {
            uint32_t budget = TriangleBudgetFor(category, lod.lod_level);
            if (lod.geometry.TriangleCount() > budget) {
                if (error_out) {
                    *error_out = "Visual LOD" + std::to_string(lod.lod_level) +
                                 " triangle count " + std::to_string(lod.geometry.TriangleCount()) +
                                 " exceeds budget " + std::to_string(budget);
                }
                return false;
            }
        }
    }
    {
        std::string err;
        if (!collision_proxy.Validate(true, &err)) {
            if (error_out) *error_out = "Collision proxy invalid: " + err;
            return false;
        }
    }
    {
        std::string err;
        if (!ranging_proxy.Validate(true, &err)) {
            if (error_out) *error_out = "Ranging proxy invalid: " + err;
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Photoreal Material Slot Names
// ---------------------------------------------------------------------------

const char* PhotorealMaterialSlotName(PhotorealMaterialSlot slot) {
    switch (slot) {
        case PhotorealMaterialSlot::kAsphalt: return "asphalt";
        case PhotorealMaterialSlot::kConcrete: return "concrete";
        case PhotorealMaterialSlot::kPaintRed: return "paint_red";
        case PhotorealMaterialSlot::kPaintSilver: return "paint_silver";
        case PhotorealMaterialSlot::kCarGlass: return "car_glass";
        case PhotorealMaterialSlot::kCarInterior: return "car_interior";
        case PhotorealMaterialSlot::kTireRubber: return "tire_rubber";
        case PhotorealMaterialSlot::kChromeAlloy: return "chrome_alloy";
        case PhotorealMaterialSlot::kEmissiveHeadlight: return "emissive_headlight";
        case PhotorealMaterialSlot::kEmissiveTaillight: return "emissive_taillight";
        case PhotorealMaterialSlot::kBuildingWall: return "building_wall";
        case PhotorealMaterialSlot::kBuildingGlass: return "building_glass";
        case PhotorealMaterialSlot::kTreeBark: return "tree_bark";
        case PhotorealMaterialSlot::kPaintBlue: return "paint_blue";
        case PhotorealMaterialSlot::kPaintWhite: return "paint_white";
        case PhotorealMaterialSlot::kPaintDark: return "paint_dark";
        case PhotorealMaterialSlot::kTreeFoliage: return "tree_foliage";
        case PhotorealMaterialSlot::kMetalDark: return "metal_dark";
        case PhotorealMaterialSlot::kEmissiveGreen: return "emissive_green";
        case PhotorealMaterialSlot::kEmissiveRed: return "emissive_red";
        case PhotorealMaterialSlot::kEmissiveYellow: return "emissive_yellow";
        case PhotorealMaterialSlot::kSignReflective: return "sign_reflective";
        case PhotorealMaterialSlot::kUrbanGround: return "urban_ground";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// glTF 2.0 (.gltf + external .bin / .glb) Loader
// ---------------------------------------------------------------------------

namespace {

bool DecodeBase64(const std::string& input, std::vector<uint8_t>& out) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((input.size() * 3) / 4);
    int val = 0;
    int valb = -8;
    for (unsigned char c : input) {
        if (c == '=' || c == '\r' || c == '\n' || c == ' ') continue;
        int8_t d = kDec[c];
        if (d < 0) return false;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

float Mat3Determinant(const Mat4f& m) {
    Vec3f c0{m.At(0, 0), m.At(1, 0), m.At(2, 0)};
    Vec3f c1{m.At(0, 1), m.At(1, 1), m.At(2, 1)};
    Vec3f c2{m.At(0, 2), m.At(1, 2), m.At(2, 2)};
    return c0.Dot(c1.Cross(c2));
}

Vec3f TransformPointMat4(const Mat4f& m, const Vec3f& p) {
    return {
        m.At(0, 0) * p.x + m.At(0, 1) * p.y + m.At(0, 2) * p.z + m.At(0, 3),
        m.At(1, 0) * p.x + m.At(1, 1) * p.y + m.At(1, 2) * p.z + m.At(1, 3),
        m.At(2, 0) * p.x + m.At(2, 1) * p.y + m.At(2, 2) * p.z + m.At(2, 3),
    };
}

Vec3f TransformNormalMat4(const Mat4f& m, const Vec3f& n) {
    // Cofactor columns of upper 3x3 (proportional to inverse-transpose for det > 0).
    Vec3f c0{m.At(0, 0), m.At(1, 0), m.At(2, 0)};
    Vec3f c1{m.At(0, 1), m.At(1, 1), m.At(2, 1)};
    Vec3f c2{m.At(0, 2), m.At(1, 2), m.At(2, 2)};
    Vec3f cof0 = c1.Cross(c2);
    Vec3f cof1 = c2.Cross(c0);
    Vec3f cof2 = c0.Cross(c1);
    return (cof0 * n.x + cof1 * n.y + cof2 * n.z).Normalized();
}

bool ParseNodeLocalMatrix(const nlohmann::json& node, Mat4f& out_mat, std::string* error_out) {
    if (node.contains("matrix") && node["matrix"].is_array() && node["matrix"].size() == 16) {
        for (int i = 0; i < 16; ++i) {
            float v = node["matrix"][i].get<float>();
            if (!std::isfinite(v)) {
                if (error_out) *error_out = "glTF node matrix contains non-finite value";
                return false;
            }
            out_mat.m[static_cast<size_t>(i)] = v;
        }
        if (Mat3Determinant(out_mat) <= 0.0f) {
            if (error_out) *error_out = "glTF node matrix has negative or zero scale/determinant";
            return false;
        }
        return true;
    }

    Vec3f t{0.0f, 0.0f, 0.0f};
    if (node.contains("translation") && node["translation"].is_array() &&
        node["translation"].size() == 3) {
        t = {node["translation"][0].get<float>(),
             node["translation"][1].get<float>(),
             node["translation"][2].get<float>()};
    }

    Quatf r = Quatf::Identity();
    if (node.contains("rotation") && node["rotation"].is_array() &&
        node["rotation"].size() == 4) {
        r = Quatf{node["rotation"][0].get<float>(),
                  node["rotation"][1].get<float>(),
                  node["rotation"][2].get<float>(),
                  node["rotation"][3].get<float>()}.Normalized();
    }

    Vec3f s{1.0f, 1.0f, 1.0f};
    if (node.contains("scale") && node["scale"].is_array() && node["scale"].size() == 3) {
        s = {node["scale"][0].get<float>(),
             node["scale"][1].get<float>(),
             node["scale"][2].get<float>()};
        if (!std::isfinite(s.x) || !std::isfinite(s.y) || !std::isfinite(s.z) ||
            s.x <= 0.0f || s.y <= 0.0f || s.z <= 0.0f) {
            if (error_out) *error_out = "glTF node has negative or zero scale";
            return false;
        }
    }

    Transform3f tr{t, r};
    Mat4f tr_mat = tr.ToMatrix();
    Mat4f s_mat = Mat4f::Identity();
    s_mat.At(0, 0) = s.x;
    s_mat.At(1, 1) = s.y;
    s_mat.At(2, 2) = s.z;
    out_mat = tr_mat * s_mat;
    return true;
}

std::string DecodePercentUri(const std::string& uri) {
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    std::string out;
    out.reserve(uri.size());
    for (size_t i = 0; i < uri.size(); ++i) {
        if (uri[i] == '%' && i + 2 < uri.size()) {
            int hi = hex_val(uri[i + 1]);
            int lo = hex_val(uri[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(uri[i]);
    }
    return out;
}

std::string InferImageMimeType(const std::string& path_str, const std::vector<uint8_t>& bytes) {
    if (bytes.size() >= 4) {
        if (bytes[0] == 0x89 && bytes[1] == 0x50 && bytes[2] == 0x4E && bytes[3] == 0x47) {
            return "image/png";
        }
        if (bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) {
            return "image/jpeg";
        }
    }
    std::string ext = fs::path(path_str).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".ktx2") return "image/ktx2";
    return {};
}

}  // namespace

std::optional<MeshAsset> LoadGltfOrGlbMesh(const std::string& file_path,
                                           AssetCategory category,
                                           bool convert_yup_to_enu_zup,
                                           std::string* error_out) {
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Failed to open glTF/GLB file: " + file_path;
        return std::nullopt;
    }
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    if (raw.empty()) {
        if (error_out) *error_out = "Empty glTF/GLB file: " + file_path;
        return std::nullopt;
    }

    nlohmann::json gltf;
    std::vector<uint8_t> glb_bin;
    bool is_glb = (raw.size() >= 12 && std::memcmp(raw.data(), "glTF", 4) == 0);

    if (is_glb) {
        uint32_t version = 0;
        uint32_t total_len = 0;
        std::memcpy(&version, raw.data() + 4, 4);
        std::memcpy(&total_len, raw.data() + 8, 4);
        if (version != 2 || total_len > raw.size()) {
            if (error_out) *error_out = "Unsupported GLB version or truncated header";
            return std::nullopt;
        }
        size_t offset = 12;
        bool found_json = false;
        while (offset + 8 <= total_len) {
            uint32_t chunk_len = 0;
            uint32_t chunk_type = 0;
            std::memcpy(&chunk_len, raw.data() + offset, 4);
            std::memcpy(&chunk_type, raw.data() + offset + 4, 4);
            offset += 8;
            if (offset + chunk_len > total_len) {
                if (error_out) *error_out = "Truncated GLB chunk";
                return std::nullopt;
            }
            if (chunk_type == 0x4E4F534AU) {  // JSON
                try {
                    gltf = nlohmann::json::parse(raw.data() + offset,
                                                 raw.data() + offset + chunk_len);
                    found_json = true;
                } catch (const std::exception& e) {
                    if (error_out) *error_out = std::string("GLB JSON parse error: ") + e.what();
                    return std::nullopt;
                }
            } else if (chunk_type == 0x004E4942U) {  // BIN
                glb_bin.assign(raw.data() + offset, raw.data() + offset + chunk_len);
            }
            offset += chunk_len;
        }
        if (!found_json) {
            if (error_out) *error_out = "GLB missing JSON chunk";
            return std::nullopt;
        }
    } else {
        try {
            gltf = nlohmann::json::parse(raw.begin(), raw.end());
        } catch (const std::exception& e) {
            if (error_out) *error_out = std::string("glTF JSON parse error: ") + e.what();
            return std::nullopt;
        }
    }

    // Validate unit / coordinate frame metadata if present.
    if (gltf.contains("asset") && gltf["asset"].contains("extras")) {
        const auto& ex = gltf["asset"]["extras"];
        if (ex.contains("unit") && ex["unit"].is_string() && ex["unit"] != "meters") {
            if (error_out) {
                *error_out = "glTF asset unit must be 'meters', got '" +
                             ex["unit"].get<std::string>() + "'";
            }
            return std::nullopt;
        }
        if (ex.contains("coord_frame") && ex["coord_frame"] == "enu") {
            convert_yup_to_enu_zup = false;
        }
    }

    // Validate and pre-parse all node local transforms.
    std::vector<Mat4f> node_local_mats;
    if (gltf.contains("nodes") && gltf["nodes"].is_array()) {
        node_local_mats.resize(gltf["nodes"].size(), Mat4f::Identity());
        for (size_t ni = 0; ni < gltf["nodes"].size(); ++ni) {
            if (!ParseNodeLocalMatrix(gltf["nodes"][ni], node_local_mats[ni], error_out)) {
                return std::nullopt;
            }
        }
    }

    // Load buffers (GLB BIN chunk, external .bin files, or inline base64 data URIs).
    std::vector<std::vector<uint8_t>> buffers;
    fs::path parent_dir = fs::path(file_path).parent_path();
    if (parent_dir.empty()) parent_dir = ".";
    if (gltf.contains("buffers") && gltf["buffers"].is_array()) {
        for (size_t bi = 0; bi < gltf["buffers"].size(); ++bi) {
            const auto& b = gltf["buffers"][bi];
            if (!b.contains("uri")) {
                if (bi == 0 && !glb_bin.empty()) {
                    buffers.push_back(glb_bin);
                } else {
                    if (error_out) *error_out = "glTF buffer missing URI and no GLB BIN chunk";
                    return std::nullopt;
                }
            } else {
                std::string uri = b["uri"].get<std::string>();
                if (uri.rfind("data:", 0) == 0) {
                    size_t comma = uri.find(',');
                    if (comma == std::string::npos) {
                        if (error_out) *error_out = "Malformed glTF data URI";
                        return std::nullopt;
                    }
                    std::vector<uint8_t> decoded;
                    if (!DecodeBase64(uri.substr(comma + 1), decoded)) {
                        if (error_out) *error_out = "Failed to decode base64 glTF buffer URI";
                        return std::nullopt;
                    }
                    buffers.push_back(std::move(decoded));
                } else {
                    std::string resolved;
                    std::string path_err;
                    if (!IsRelativePathSafeWithinRoot(parent_dir.string(), uri, &resolved, &path_err)) {
                        if (error_out) *error_out = "Unsafe glTF buffer URI: " + path_err;
                        return std::nullopt;
                    }
                    std::ifstream bifs(resolved, std::ios::binary);
                    if (!bifs.is_open()) {
                        if (error_out) *error_out = "Missing external glTF buffer: " + uri;
                        return std::nullopt;
                    }
                    buffers.emplace_back((std::istreambuf_iterator<char>(bifs)),
                                         std::istreambuf_iterator<char>());
                }
            }
        }
    }

    if (!gltf.contains("meshes") || !gltf["meshes"].is_array() || gltf["meshes"].empty() ||
        !gltf.contains("accessors") || !gltf.contains("bufferViews")) {
        if (error_out) *error_out = "glTF missing meshes, accessors, or bufferViews";
        return std::nullopt;
    }

    const auto& accessors = gltf["accessors"];
    const auto& buffer_views = gltf["bufferViews"];

    // Parse glTF images[] (external relative URIs, data URIs, or embedded GLB bufferViews).
    std::vector<MeshTextureRef> parsed_images;
    if (gltf.contains("images") && gltf["images"].is_array()) {
        parsed_images.reserve(gltf["images"].size());
        for (const auto& img : gltf["images"]) {
            MeshTextureRef ref;
            ref.mime_type = img.value("mimeType", std::string(""));
            if (img.contains("uri") && img["uri"].is_string()) {
                std::string uri = img["uri"].get<std::string>();
                if (uri.rfind("data:", 0) == 0) {
                    size_t comma = uri.find(',');
                    if (comma != std::string::npos) {
                        if (ref.mime_type.empty()) {
                            size_t semi = uri.find(';', 5);
                            size_t end_mime = (semi != std::string::npos && semi < comma) ? semi : comma;
                            if (end_mime > 5) {
                                ref.mime_type = uri.substr(5, end_mime - 5);
                            }
                        }
                        std::vector<uint8_t> decoded;
                        if (DecodeBase64(uri.substr(comma + 1), decoded)) {
                            ref.embedded_bytes = std::move(decoded);
                        }
                    }
                } else {
                    std::string decoded_uri = DecodePercentUri(uri);
                    std::string resolved;
                    std::string path_err;
                    if (IsRelativePathSafeWithinRoot(parent_dir.string(), decoded_uri,
                                                     &resolved, &path_err)) {
                        std::error_code ec;
                        if (fs::exists(resolved, ec) && !ec) {
                            ref.resolved_path = std::move(resolved);
                        }
                    }
                }
            } else if (img.contains("bufferView") && img["bufferView"].is_number_integer()) {
                int bv_idx = img["bufferView"].get<int>();
                if (bv_idx >= 0 && static_cast<size_t>(bv_idx) < buffer_views.size()) {
                    const auto& bv = buffer_views[static_cast<size_t>(bv_idx)];
                    int buf_idx = bv.value("buffer", -1);
                    size_t bv_offset = bv.value("byteOffset", 0u);
                    size_t bv_len = bv.value("byteLength", 0u);
                    if (buf_idx >= 0 && static_cast<size_t>(buf_idx) < buffers.size() &&
                        bv_len > 0 && bv_offset + bv_len <= buffers[static_cast<size_t>(buf_idx)].size()) {
                        const auto& buf = buffers[static_cast<size_t>(buf_idx)];
                        ref.embedded_bytes.assign(buf.begin() + static_cast<std::ptrdiff_t>(bv_offset),
                                                  buf.begin() + static_cast<std::ptrdiff_t>(bv_offset + bv_len));
                    }
                }
            }
            if (ref.mime_type.empty() && ref.IsValid()) {
                ref.mime_type = InferImageMimeType(ref.resolved_path, ref.embedded_bytes);
            }
            parsed_images.push_back(std::move(ref));
        }
    }

    auto resolve_texture_ref = [&](int tex_idx) -> MeshTextureRef {
        if (!gltf.contains("textures") || !gltf["textures"].is_array() ||
            tex_idx < 0 || static_cast<size_t>(tex_idx) >= gltf["textures"].size()) {
            return {};
        }
        const auto& tex = gltf["textures"][static_cast<size_t>(tex_idx)];
        int src = tex.value("source", -1);
        if (src >= 0 && static_cast<size_t>(src) < parsed_images.size()) {
            return parsed_images[static_cast<size_t>(src)];
        }
        return {};
    };

    // Parse glTF materials[] (PBR metallic-roughness, normal, emissive, alpha, extensions).
    std::vector<MeshMaterialPbr> parsed_materials;
    if (gltf.contains("materials") && gltf["materials"].is_array()) {
        parsed_materials.reserve(gltf["materials"].size());
        for (const auto& mat_json : gltf["materials"]) {
            MeshMaterialPbr mat;
            mat.name = mat_json.value("name", std::string(""));
            mat.double_sided = mat_json.value("doubleSided", false);
            mat.alpha_cutoff = mat_json.value("alphaCutoff", 0.5f);

            std::string alpha_str = mat_json.value("alphaMode", std::string("OPAQUE"));
            if (alpha_str == "MASK") {
                mat.alpha_mode = AlphaMode::kMask;
            } else if (alpha_str == "BLEND") {
                mat.alpha_mode = AlphaMode::kBlend;
            } else {
                mat.alpha_mode = AlphaMode::kOpaque;
            }

            if (mat_json.contains("emissiveFactor") && mat_json["emissiveFactor"].is_array() &&
                mat_json["emissiveFactor"].size() >= 3) {
                for (size_t c = 0; c < 3; ++c) {
                    mat.emissive_factor[c] = mat_json["emissiveFactor"][c].get<float>();
                }
            }

            if (mat_json.contains("pbrMetallicRoughness") &&
                mat_json["pbrMetallicRoughness"].is_object()) {
                const auto& pbr = mat_json["pbrMetallicRoughness"];
                if (pbr.contains("baseColorFactor") && pbr["baseColorFactor"].is_array() &&
                    pbr["baseColorFactor"].size() >= 4) {
                    for (size_t c = 0; c < 4; ++c) {
                        mat.base_color_factor[c] = pbr["baseColorFactor"][c].get<float>();
                    }
                }
                // glTF 2.0 spec default for metallicFactor & roughnessFactor inside
                // pbrMetallicRoughness is 1.0 (multiplicative with metallicRoughnessTexture).
                mat.metallic_factor = pbr.value("metallicFactor", 1.0f);
                mat.roughness_factor = pbr.value("roughnessFactor", 1.0f);

                if (pbr.contains("baseColorTexture") && pbr["baseColorTexture"].is_object()) {
                    mat.base_color_tex = resolve_texture_ref(pbr["baseColorTexture"].value("index", -1));
                }
                if (pbr.contains("metallicRoughnessTexture") &&
                    pbr["metallicRoughnessTexture"].is_object()) {
                    mat.orm_tex = resolve_texture_ref(pbr["metallicRoughnessTexture"].value("index", -1));
                }
            }

            if (mat_json.contains("normalTexture") && mat_json["normalTexture"].is_object()) {
                mat.normal_tex = resolve_texture_ref(mat_json["normalTexture"].value("index", -1));
            }
            if (mat_json.contains("emissiveTexture") && mat_json["emissiveTexture"].is_object()) {
                mat.emissive_tex = resolve_texture_ref(mat_json["emissiveTexture"].value("index", -1));
            }

            if (mat_json.contains("extensions") && mat_json["extensions"].is_object()) {
                const auto& ext = mat_json["extensions"];
                if (ext.contains("KHR_materials_transmission") &&
                    ext["KHR_materials_transmission"].is_object()) {
                    mat.transmission_factor =
                        ext["KHR_materials_transmission"].value("transmissionFactor", 0.0f);
                }
                if (ext.contains("KHR_materials_ior") && ext["KHR_materials_ior"].is_object()) {
                    mat.ior = ext["KHR_materials_ior"].value("ior", 1.5f);
                }
            }

            parsed_materials.push_back(std::move(mat));
        }
    }

    auto get_accessor_view = [&](int acc_idx, const uint8_t*& ptr, size_t& count,
                                 int& comp_type, size_t& stride) -> bool {
        if (acc_idx < 0 || static_cast<size_t>(acc_idx) >= accessors.size()) return false;
        const auto& acc = accessors[acc_idx];
        int bv_idx = acc.value("bufferView", -1);
        if (bv_idx < 0 || static_cast<size_t>(bv_idx) >= buffer_views.size()) return false;
        const auto& bv = buffer_views[bv_idx];
        int buf_idx = bv.value("buffer", -1);
        if (buf_idx < 0 || static_cast<size_t>(buf_idx) >= buffers.size()) return false;

        size_t bv_offset = bv.value("byteOffset", 0u);
        size_t acc_offset = acc.value("byteOffset", 0u);
        count = acc.value("count", 0u);
        comp_type = acc.value("componentType", 0);

        size_t comp_size = (comp_type == 5126 || comp_type == 5125) ? 4 :
                           (comp_type == 5123 || comp_type == 5122) ? 2 : 1;
        std::string type_str = acc.value("type", "SCALAR");
        size_t num_comps = (type_str == "VEC3") ? 3 : (type_str == "VEC2") ? 2 :
                           (type_str == "VEC4") ? 4 : 1;
        stride = bv.value("byteStride", static_cast<uint32_t>(comp_size * num_comps));
        if (stride == 0) {
            stride = comp_size * num_comps;
        }
        size_t start = bv_offset + acc_offset;
        if (count == 0 || start + (count - 1) * stride + comp_size * num_comps > buffers[buf_idx].size()) {
            return false;
        }
        ptr = buffers[buf_idx].data() + start;
        return true;
    };

    // Build list of (mesh_index, world_transform) pairs by traversing scene node hierarchy.
    struct MeshInstance {
        int mesh_idx = -1;
        Mat4f world_mat = Mat4f::Identity();
    };
    std::vector<MeshInstance> instances;

    if (gltf.contains("nodes") && gltf["nodes"].is_array() && !gltf["nodes"].empty()) {
        const auto& nodes = gltf["nodes"];
        std::vector<int> root_nodes;
        if (gltf.contains("scenes") && gltf["scenes"].is_array() && !gltf["scenes"].empty()) {
            size_t scene_idx = static_cast<size_t>(std::max(0, gltf.value("scene", 0)));
            if (scene_idx >= gltf["scenes"].size()) scene_idx = 0;
            const auto& scene = gltf["scenes"][scene_idx];
            if (scene.contains("nodes") && scene["nodes"].is_array()) {
                for (const auto& n : scene["nodes"]) {
                    root_nodes.push_back(n.get<int>());
                }
            }
        }
        if (root_nodes.empty()) {
            std::vector<bool> is_child(nodes.size(), false);
            for (const auto& n : nodes) {
                if (n.contains("children") && n["children"].is_array()) {
                    for (const auto& c : n["children"]) {
                        int ci = c.get<int>();
                        if (ci >= 0 && static_cast<size_t>(ci) < nodes.size()) {
                            is_child[static_cast<size_t>(ci)] = true;
                        }
                    }
                }
            }
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (!is_child[i]) root_nodes.push_back(static_cast<int>(i));
            }
        }

        // Iterative DFS traversal with depth guard to prevent cycles.
        struct StackFrame {
            int node_idx;
            Mat4f parent_mat;
            int depth;
        };
        std::vector<StackFrame> stack;
        for (auto it = root_nodes.rbegin(); it != root_nodes.rend(); ++it) {
            stack.push_back({*it, Mat4f::Identity(), 0});
        }
        while (!stack.empty()) {
            StackFrame cur = stack.back();
            stack.pop_back();
            if (cur.node_idx < 0 || static_cast<size_t>(cur.node_idx) >= nodes.size() ||
                cur.depth > 128) {
                continue;
            }
            const auto& node = nodes[static_cast<size_t>(cur.node_idx)];
            Mat4f world = cur.parent_mat * node_local_mats[static_cast<size_t>(cur.node_idx)];
            if (node.contains("mesh") && node["mesh"].is_number_integer()) {
                instances.push_back({node["mesh"].get<int>(), world});
            }
            if (node.contains("children") && node["children"].is_array()) {
                const auto& ch = node["children"];
                for (size_t i = ch.size(); i > 0; --i) {
                    stack.push_back({ch[i - 1].get<int>(), world, cur.depth + 1});
                }
            }
        }
    }

    // Fallback: if no scene/node mesh instances were found, load all meshes with identity transform.
    if (instances.empty()) {
        for (size_t mi = 0; mi < gltf["meshes"].size(); ++mi) {
            instances.push_back({static_cast<int>(mi), Mat4f::Identity()});
        }
    }

    MeshGeometry geom;
    uint32_t part_counter = 1;

    for (const auto& inst : instances) {
        if (inst.mesh_idx < 0 || static_cast<size_t>(inst.mesh_idx) >= gltf["meshes"].size()) {
            continue;
        }
        const auto& mesh = gltf["meshes"][static_cast<size_t>(inst.mesh_idx)];
        if (!mesh.contains("primitives") || !mesh["primitives"].is_array()) continue;

        for (const auto& prim : mesh["primitives"]) {
            int mode = prim.value("mode", 4);  // 4 == TRIANGLES
            if (mode != 4) continue;

            if (!prim.contains("attributes") || !prim["attributes"].contains("POSITION")) {
                if (error_out) *error_out = "glTF primitive missing POSITION attribute";
                return std::nullopt;
            }
            const uint8_t* pos_ptr = nullptr;
            size_t pos_count = 0, pos_stride = 0;
            int pos_comp = 0;
            if (!get_accessor_view(prim["attributes"]["POSITION"].get<int>(),
                                   pos_ptr, pos_count, pos_comp, pos_stride) ||
                pos_comp != 5126) {
                if (error_out) *error_out = "Invalid glTF POSITION accessor";
                return std::nullopt;
            }

            const uint8_t* norm_ptr = nullptr;
            size_t norm_count = 0, norm_stride = 0;
            int norm_comp = 0;
            bool has_normals = false;
            if (prim["attributes"].contains("NORMAL")) {
                has_normals = get_accessor_view(prim["attributes"]["NORMAL"].get<int>(),
                                                norm_ptr, norm_count, norm_comp, norm_stride) &&
                              norm_comp == 5126 && norm_count == pos_count;
            }

            const uint8_t* uv_ptr = nullptr;
            size_t uv_count = 0, uv_stride = 0;
            int uv_comp = 0;
            bool has_uvs = false;
            if (prim["attributes"].contains("TEXCOORD_0")) {
                has_uvs = get_accessor_view(prim["attributes"]["TEXCOORD_0"].get<int>(),
                                            uv_ptr, uv_count, uv_comp, uv_stride) &&
                          uv_comp == 5126 && uv_count == pos_count;
            }

            const uint8_t* color_ptr = nullptr;
            size_t color_count = 0, color_stride = 0;
            int color_comp = 0;
            size_t color_num_comps = 0;
            bool has_color = false;
            if (prim["attributes"].contains("COLOR_0")) {
                int color_acc_idx = prim["attributes"]["COLOR_0"].get<int>();
                if (get_accessor_view(color_acc_idx, color_ptr, color_count, color_comp, color_stride) &&
                    color_count == pos_count &&
                    (color_comp == 5126 || color_comp == 5121 || color_comp == 5123)) {
                    std::string ctype = accessors[static_cast<size_t>(color_acc_idx)].value("type", "");
                    if (ctype == "VEC3") {
                        color_num_comps = 3;
                        has_color = true;
                    } else if (ctype == "VEC4") {
                        color_num_comps = 4;
                        has_color = true;
                    }
                }
            }
            if (has_color) {
                geom.has_vertex_color = true;
            }

            uint32_t base_vertex = static_cast<uint32_t>(geom.vertices.size());
            geom.vertices.reserve(geom.vertices.size() + pos_count);
            for (size_t i = 0; i < pos_count; ++i) {
                float p[3];
                std::memcpy(p, pos_ptr + i * pos_stride, 12);
                Vec3f pos = TransformPointMat4(inst.world_mat, {p[0], p[1], p[2]});
                if (convert_yup_to_enu_zup) pos = GltfYupToEnuZup(pos);

                Vec3f nrm{0.0f, 0.0f, 0.0f};
                if (has_normals) {
                    float n[3];
                    std::memcpy(n, norm_ptr + i * norm_stride, 12);
                    Vec3f raw_n{n[0], n[1], n[2]};
                    if (std::isfinite(raw_n.x) && std::isfinite(raw_n.y) && std::isfinite(raw_n.z) &&
                        raw_n.LengthSq() > 1e-12f) {
                        nrm = TransformNormalMat4(inst.world_mat, raw_n);
                        if (convert_yup_to_enu_zup) nrm = GltfYupToEnuZup(nrm);
                        nrm = nrm.Normalized();
                    }
                }

                Vec2f uv{0.0f, 0.0f};
                if (has_uvs) {
                    float t[2];
                    std::memcpy(t, uv_ptr + i * uv_stride, 8);
                    uv = {std::isfinite(t[0]) ? t[0] : 0.0f, std::isfinite(t[1]) ? t[1] : 0.0f};
                }

                Vec4f color{1.0f, 1.0f, 1.0f, 1.0f};
                if (has_color) {
                    const uint8_t* src = color_ptr + i * color_stride;
                    float cvals[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    if (color_comp == 5126) {
                        std::memcpy(cvals, src, color_num_comps * sizeof(float));
                    } else if (color_comp == 5121) {
                        for (size_t c = 0; c < color_num_comps; ++c) {
                            cvals[c] = static_cast<float>(src[c]) / 255.0f;
                        }
                    } else if (color_comp == 5123) {
                        for (size_t c = 0; c < color_num_comps; ++c) {
                            uint16_t v16 = 0;
                            std::memcpy(&v16, src + c * sizeof(uint16_t), sizeof(uint16_t));
                            cvals[c] = static_cast<float>(v16) / 65535.0f;
                        }
                    }
                    color = {
                        std::isfinite(cvals[0]) ? cvals[0] : 1.0f,
                        std::isfinite(cvals[1]) ? cvals[1] : 1.0f,
                        std::isfinite(cvals[2]) ? cvals[2] : 1.0f,
                        std::isfinite(cvals[3]) ? cvals[3] : 1.0f,
                    };
                }
                geom.vertices.push_back({pos, nrm, uv, color});
            }

            std::vector<uint32_t> raw_indices;
            if (prim.contains("indices")) {
                const uint8_t* idx_ptr = nullptr;
                size_t idx_count = 0, idx_stride = 0;
                int idx_comp = 0;
                if (!get_accessor_view(prim["indices"].get<int>(),
                                       idx_ptr, idx_count, idx_comp, idx_stride)) {
                    if (error_out) *error_out = "Invalid glTF indices accessor";
                    return std::nullopt;
                }
                raw_indices.reserve(idx_count);
                for (size_t i = 0; i < idx_count; ++i) {
                    uint32_t val = 0;
                    if (idx_comp == 5123) {
                        uint16_t v16 = 0;
                        std::memcpy(&v16, idx_ptr + i * idx_stride, 2);
                        val = v16;
                    } else if (idx_comp == 5125) {
                        std::memcpy(&val, idx_ptr + i * idx_stride, 4);
                    } else if (idx_comp == 5121) {
                        val = *(idx_ptr + i * idx_stride);
                    } else {
                        if (error_out) *error_out = "Unsupported glTF index componentType";
                        return std::nullopt;
                    }
                    if (val >= pos_count) {
                        if (error_out) *error_out = "glTF triangle index out of vertex bounds";
                        return std::nullopt;
                    }
                    raw_indices.push_back(base_vertex + val);
                }
            } else {
                raw_indices.reserve(pos_count);
                for (size_t i = 0; i < pos_count; ++i) {
                    raw_indices.push_back(base_vertex + static_cast<uint32_t>(i));
                }
            }

            if ((raw_indices.size() % 3) != 0) {
                if (error_out) *error_out = "glTF primitive indices not a multiple of 3";
                return std::nullopt;
            }

            // Filter degenerate zero-area triangles and accumulate smooth area-weighted vertex normals
            // whenever NORMAL attribute is absent or individual vertices have zero-length normals.
            std::vector<Vec3f> smooth_accum(pos_count, Vec3f{0.0f, 0.0f, 0.0f});
            std::vector<uint32_t> valid_indices;
            valid_indices.reserve(raw_indices.size());

            for (size_t t = 0; t + 2 < raw_indices.size(); t += 3) {
                const uint32_t i0 = raw_indices[t];
                const uint32_t i1 = raw_indices[t + 1];
                const uint32_t i2 = raw_indices[t + 2];
                const Vec3f& p0 = geom.vertices[i0].position;
                const Vec3f& p1 = geom.vertices[i1].position;
                const Vec3f& p2 = geom.vertices[i2].position;
                Vec3f cross_n = (p1 - p0).Cross(p2 - p0);
                if (cross_n.Length() <= 1e-10f) {
                    continue;  // Drop zero-area photogrammetry sliver triangle
                }
                valid_indices.push_back(i0);
                valid_indices.push_back(i1);
                valid_indices.push_back(i2);

                smooth_accum[i0 - base_vertex] += cross_n;
                smooth_accum[i1 - base_vertex] += cross_n;
                smooth_accum[i2 - base_vertex] += cross_n;
            }

            for (size_t i = 0; i < pos_count; ++i) {
                auto& v = geom.vertices[base_vertex + i];
                if (!has_normals || v.normal.LengthSq() < 0.5f) {
                    Vec3f sn = smooth_accum[i].Normalized();
                    v.normal = (sn.LengthSq() > 0.5f) ? sn : Vec3f{0.0f, 0.0f, 1.0f};
                }
            }

            int prim_mat_idx = prim.value("material", -1);
            PrimitiveMapping mapping;
            mapping.part_id = part_counter++;
            mapping.material_id = static_cast<uint32_t>((prim_mat_idx >= 0 ? prim_mat_idx : 0) + 1);
            mapping.semantic_class_id = SemanticClassId::kUnknown;
            mapping.gltf_material_index =
                (prim_mat_idx >= 0 && static_cast<size_t>(prim_mat_idx) < parsed_materials.size())
                    ? prim_mat_idx
                    : -1;
            if (prim.contains("extras") && prim["extras"].is_object()) {
                const auto& ex = prim["extras"];
                mapping.part_id = ex.value("part_id", mapping.part_id);
                mapping.material_id = ex.value("material_id", mapping.material_id);
                mapping.semantic_class_id = ex.value("semantic_class_id", mapping.semantic_class_id);
            }

            const size_t tri_count = valid_indices.size() / 3;
            geom.indices.insert(geom.indices.end(), valid_indices.begin(), valid_indices.end());
            geom.primitive_mappings.insert(geom.primitive_mappings.end(), tri_count, mapping);
        }
    }

    geom.RecomputeBounds();

    // Snap tiny photogrammetry ground noise (e.g. -2.8 mm) cleanly onto z = 0 in ENU Z-up frame.
    if (convert_yup_to_enu_zup && geom.bounds.IsValid() &&
        geom.bounds.min.z < 0.0f && geom.bounds.min.z > -0.05f) {
        const float z_shift = -geom.bounds.min.z;
        for (auto& v : geom.vertices) {
            v.position.z += z_shift;
        }
        geom.RecomputeBounds();
    }

    MeshAsset asset;
    asset.asset_id = fs::path(file_path).stem().string();
    asset.category = category;
    asset.unit = "meters";
    asset.coord_frame = "enu";
    asset.source = file_path;
    asset.visual_lods.push_back({0, 1.0f, geom});
    asset.collision_proxy = geom;
    asset.ranging_proxy = geom;
    asset.materials = std::move(parsed_materials);

    if (!asset.Validate(true, error_out)) {
        return std::nullopt;
    }
    return asset;
}

std::optional<MeshAsset> MeshAssetLibrary::LoadGltfOrGlb(const std::string& file_path,
                                                         AssetCategory category,
                                                         bool convert_yup_to_enu_zup,
                                                         std::string* error_out) {
    return LoadGltfOrGlbMesh(file_path, category, convert_yup_to_enu_zup, error_out);
}

// ---------------------------------------------------------------------------
// Standalone map.json Loader
// ---------------------------------------------------------------------------

MapLoadResult LoadMapPackage(const std::string& map_package_ref,
                             const std::string& base_dir,
                             const std::string& expected_map_version,
                             bool allow_candidate) {
    MapLoadResult res;

    if (map_package_ref.empty()) {
        res.error_code = SimErrorCode::kMapAssetMissing;
        res.field_path = "run.map_package";
        res.message = "map_package reference is empty";
        return res;
    }

    // Built-in test map package: builtin/straight_road_v1
    if (map_package_ref == "builtin/straight_road_v1") {
        if (!expected_map_version.empty() && expected_map_version != "1.0.0" &&
            expected_map_version != "v1") {
            res.error_code = SimErrorCode::kMapVersionMismatch;
            res.field_path = "map.version";
            res.conflicting_value = expected_map_version;
            res.message = "Builtin map straight_road_v1 version '1.0.0' does not match expected '" +
                          expected_map_version + "'";
            return res;
        }
        res.ok = true;
        res.manifest.schema_version = 1;
        res.manifest.map_id = "builtin/straight_road_v1";
        res.manifest.map_version = "1.0.0";
        res.manifest.delivery_type = "builtin";
        res.manifest.acceptance_status = "runtime_verified";
        res.manifest.is_builtin = true;
        res.manifest.tile_size_m = kDefaultEnuTileSizeM;
        res.manifest.enu_origin.has_georef = false;
        res.manifest.enu_origin.projection = "local_enu";

        // Populate 4 contiguous straight-road tiles along +X East (0..1024 m).
        for (int32_t tx = 0; tx < 4; ++tx) {
            MapChunkManifestEntry c;
            c.tile_x = tx;
            c.tile_y = 0;
            c.chunk_id = "tile_" + std::to_string(tx) + "_0";
            c.bounds.min = {static_cast<float>(tx) * kDefaultEnuTileSizeM, -32.0f, -1.0f};
            c.bounds.max = {static_cast<float>(tx + 1) * kDefaultEnuTileSizeM, 32.0f, 10.0f};
            c.required = true;
            res.manifest.chunks.push_back(std::move(c));
        }
        return res;
    }

    if (map_package_ref.rfind("builtin/", 0) == 0) {
        res.error_code = SimErrorCode::kMapAssetMissing;
        res.field_path = "run.map_package";
        res.conflicting_value = map_package_ref;
        res.message = "Unknown builtin map package: " + map_package_ref;
        return res;
    }

    // Resolve local standalone map.json relative to base_dir.
    fs::path map_path(map_package_ref);
    if (!map_path.is_absolute() && !base_dir.empty()) {
        map_path = fs::path(base_dir) / map_path;
    }
    if (fs::is_directory(map_path)) {
        map_path /= "map.json";
    }
    if (!fs::exists(map_path)) {
        res.error_code = SimErrorCode::kMapAssetMissing;
        res.field_path = "run.map_package";
        res.conflicting_value = map_package_ref;
        res.message = "Map package manifest not found: " + map_path.string();
        return res;
    }

    nlohmann::json j;
    try {
        std::ifstream ifs(map_path);
        ifs >> j;
    } catch (const std::exception& e) {
        res.error_code = SimErrorCode::kMapAssetMissing;
        res.field_path = "map.json";
        res.message = std::string("Failed to parse map.json: ") + e.what();
        return res;
    }

    uint32_t schema_ver = j.value("schema_version", j.value("format_version", 0u));
    if (schema_ver != 1) {
        res.error_code = SimErrorCode::kMapVersionMismatch;
        res.field_path = "schema_version";
        res.conflicting_value = std::to_string(schema_ver);
        res.message = "Unsupported map.json schema/format version: " + std::to_string(schema_ver);
        return res;
    }

    std::string map_version = j.value("map_version", std::string(""));
    if (map_version.empty()) {
        res.error_code = SimErrorCode::kMapVersionMismatch;
        res.field_path = "map_version";
        res.message = "map.json missing required 'map_version'";
        return res;
    }
    if (!expected_map_version.empty() && map_version != expected_map_version) {
        res.error_code = SimErrorCode::kMapVersionMismatch;
        res.field_path = "map_version";
        res.conflicting_value = map_version;
        res.message = "Map version mismatch: expected '" + expected_map_version +
                      "', got '" + map_version + "'";
        return res;
    }

    fs::path root_dir = fs::weakly_canonical(map_path.parent_path());
    res.manifest.schema_version = schema_ver;
    res.manifest.map_id = j.value("map_id", map_path.parent_path().filename().string());
    res.manifest.map_version = map_version;
    res.manifest.delivery_type = j.value("delivery_type", std::string("runtime_slim"));
    res.manifest.acceptance_status = j.value("acceptance_status", std::string("runtime_verified"));
    res.manifest.tile_size_m = j.value("tile_size_m", kDefaultEnuTileSizeM);
    res.manifest.root_directory = root_dir.string();

    if (!allow_candidate && res.manifest.acceptance_status != "runtime_verified") {
        res.error_code = SimErrorCode::kMapVersionMismatch;
        res.field_path = "acceptance_status";
        res.conflicting_value = res.manifest.acceptance_status;
        res.message = "Unverified candidate map package rejected for formal runtime deployment";
        return res;
    }

    if (j.contains("enu_origin") && j["enu_origin"].is_object()) {
        const auto& eo = j["enu_origin"];
        res.manifest.enu_origin.has_georef = eo.value("has_georef", false);
        res.manifest.enu_origin.wgs84.lon_deg = eo.value("lon_deg", 0.0);
        res.manifest.enu_origin.wgs84.lat_deg = eo.value("lat_deg", 0.0);
        res.manifest.enu_origin.wgs84.height_m = eo.value("height_m", 0.0);
        res.manifest.enu_origin.projection = eo.value("projection", std::string("local_enu"));
        res.manifest.enu_origin.elevation_datum =
            eo.value("elevation_datum", std::string("ellipsoidal"));
    }

    auto verify_file = [&](const std::string& rel_path, const std::string& expected_sha256,
                           const std::string& field_path) -> bool {
        std::string resolved;
        std::string err;
        if (!IsRelativePathSafeWithinRoot(root_dir.string(), rel_path, &resolved, &err)) {
            res.error_code = SimErrorCode::kMapAssetMissing;
            res.field_path = field_path;
            res.conflicting_value = rel_path;
            res.message = err;
            return false;
        }
        if (!fs::exists(resolved)) {
            res.error_code = SimErrorCode::kMapAssetMissing;
            res.field_path = field_path;
            res.conflicting_value = rel_path;
            res.message = "Referenced map asset missing: " + rel_path;
            return false;
        }
        if (!expected_sha256.empty()) {
            auto actual = ComputeFileSha256Hex(resolved, &err);
            if (!actual) {
                res.error_code = SimErrorCode::kMapAssetMissing;
                res.field_path = field_path;
                res.conflicting_value = rel_path;
                res.message = err;
                return false;
            }
            if (*actual != expected_sha256) {
                res.error_code = SimErrorCode::kMapAssetMissing;
                res.field_path = field_path + ".sha256";
                res.conflicting_value = *actual;
                res.message = "SHA-256 digest mismatch for map asset '" + rel_path +
                              "' (expected " + expected_sha256 + ", actual " + *actual + ")";
                return false;
            }
        }
        return true;
    };

    if (j.contains("road_source") && j["road_source"].is_string() &&
        !j["road_source"].get<std::string>().empty()) {
        std::string road_rel = j["road_source"].get<std::string>();
        std::string road_sha = j.value("road_source_sha256", std::string(""));
        if (!verify_file(road_rel, road_sha, "road_source")) {
            return res;
        }
        res.manifest.road_source_path = road_rel;
    }

    if (j.contains("files") && j["files"].is_array()) {
        for (size_t i = 0; i < j["files"].size(); ++i) {
            const auto& f = j["files"][i];
            MapFileEntry entry;
            entry.id = f.value("id", "file_" + std::to_string(i));
            entry.relative_path = f.value("path", std::string(""));
            entry.sha256 = f.value("sha256", std::string(""));
            entry.role = f.value("role", std::string("asset"));
            entry.required = f.value("required", true);
            if (entry.required) {
                if (!verify_file(entry.relative_path, entry.sha256,
                                 "files[" + std::to_string(i) + "].path")) {
                    return res;
                }
            }
            res.manifest.files.push_back(std::move(entry));
        }
    }

    if (j.contains("chunks") && j["chunks"].is_array()) {
        for (size_t i = 0; i < j["chunks"].size(); ++i) {
            const auto& c = j["chunks"][i];
            MapChunkManifestEntry ce;
            ce.tile_x = c.value("tile_x", 0);
            ce.tile_y = c.value("tile_y", 0);
            ce.chunk_id = c.value("chunk_id",
                                  "tile_" + std::to_string(ce.tile_x) + "_" + std::to_string(ce.tile_y));
            ce.visual_path = c.value("visual_path", std::string(""));
            ce.collision_path = c.value("collision_path", std::string(""));
            ce.ranging_path = c.value("ranging_path", std::string(""));
            ce.sha256 = c.value("sha256", std::string(""));
            ce.required = c.value("required", true);

            float ts = res.manifest.tile_size_m;
            ce.bounds.min = {static_cast<float>(ce.tile_x) * ts, static_cast<float>(ce.tile_y) * ts, -5.0f};
            ce.bounds.max = {static_cast<float>(ce.tile_x + 1) * ts, static_cast<float>(ce.tile_y + 1) * ts, 50.0f};

            if (ce.required && !ce.visual_path.empty()) {
                if (!verify_file(ce.visual_path, ce.sha256,
                                 "chunks[" + std::to_string(i) + "].visual_path")) {
                    return res;
                }
            }
            if (ce.required && !ce.collision_path.empty()) {
                if (!verify_file(ce.collision_path, "",
                                 "chunks[" + std::to_string(i) + "].collision_path")) {
                    return res;
                }
            }
            if (ce.required && !ce.ranging_path.empty()) {
                if (!verify_file(ce.ranging_path, "",
                                 "chunks[" + std::to_string(i) + "].ranging_path")) {
                    return res;
                }
            }
            res.manifest.chunks.push_back(std::move(ce));
        }
    }

    res.ok = true;
    return res;
}

// ---------------------------------------------------------------------------
// MeshAssetLibrary & Built-In Procedural Meshes
// ---------------------------------------------------------------------------

MeshAssetLibrary::MeshAssetLibrary(bool register_builtins) {
    if (register_builtins) {
        RegisterBuiltinMeshes();
    }
}

bool MeshAssetLibrary::RegisterAsset(MeshAsset asset, std::string* error_out) {
    if (!asset.Validate(true, error_out)) {
        return false;
    }
    if (asset.mesh_id == 0) {
        if (error_out) *error_out = "MeshAsset mesh_id must be non-zero";
        return false;
    }
    name_to_id_[asset.asset_id] = asset.mesh_id;
    assets_[asset.mesh_id] = std::move(asset);
    return true;
}

const MeshAsset* MeshAssetLibrary::FindById(uint32_t mesh_id) const {
    auto it = assets_.find(mesh_id);
    return it == assets_.end() ? nullptr : &it->second;
}

const MeshAsset* MeshAssetLibrary::FindByAssetId(const std::string& asset_id) const {
    auto nit = name_to_id_.find(asset_id);
    if (nit == name_to_id_.end()) return nullptr;
    return FindById(nit->second);
}

void MeshAssetLibrary::RegisterBuiltinMeshes() {
    RegisterAsset(BuildRoadSegmentMesh());
    RegisterAsset(BuildSedanVehicleMesh());
    RegisterAsset(BuildPedestrianMesh());
    RegisterAsset(BuildBuildingMesh());
    RegisterAsset(BuildTrafficSignMesh());
    RegisterAsset(BuildCurbMesh());
    RegisterAsset(BuildGuardrailMesh());
}

MeshAsset MeshAssetLibrary::BuildRoadSegmentMesh(float length_m, float width_m) {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kRoadSegment;
    asset.asset_id = "builtin/road_segment_100m";
    asset.category = AssetCategory::kRoadSegment;

    // 4-lane straight road along +X, width_m along Y (4 lanes x 3.5m = 14m).
    // Budget for 100 m straight segment: 100–500 tris. 20 longitudinal slices x 4 lanes = 160 tris.
    MeshGeometry road_geom;
    constexpr int kLengthSlices = 20;
    constexpr int kLanes = 4;
    float lane_w = width_m / static_cast<float>(kLanes);
    float dx = length_m / static_cast<float>(kLengthSlices);
    for (int i = 0; i < kLengthSlices; ++i) {
        float x0 = i * dx;
        float x1 = (i + 1) * dx;
        for (int l = 0; l < kLanes; ++l) {
            float y0 = -width_m * 0.5f + l * lane_w;
            float y1 = y0 + lane_w;
            PrimitiveMapping pm;
            pm.part_id = static_cast<uint32_t>(l + 1);
            pm.material_id = BuiltinMaterialId::kAsphalt;
            pm.semantic_class_id = SemanticClassId::kRoad;
            pm.source_road_id = 1;
            pm.source_lane_id = (l < 2) ? (l - 2) : (l - 1);  // -2, -1, +1, +2
            AppendQuad(road_geom, {x0, y0, 0.0f}, {x1, y0, 0.0f},
                       {x1, y1, 0.0f}, {x0, y1, 0.0f}, {0.0f, 0.0f, 1.0f}, pm, dx, lane_w);
        }
    }
    // Center double yellow / white lane marking strip (slightly elevated 2 mm to avoid z-fighting).
    PrimitiveMapping mark_pm{10, BuiltinMaterialId::kRoadMarkingPaint, SemanticClassId::kLaneMarking, 1, 0};
    for (int i = 0; i < 10; ++i) {
        float x0 = i * (length_m / 10.0f);
        float x1 = (i + 1) * (length_m / 10.0f);
        AppendQuad(road_geom, {x0, -0.075f, 0.002f}, {x1, -0.075f, 0.002f},
                   {x1, 0.075f, 0.002f}, {x0, 0.075f, 0.002f}, {0.0f, 0.0f, 1.0f}, mark_pm);
    }
    road_geom.RecomputeBounds();

    // Independent collision & ranging proxies (clean flat contact plane + lane metadata).
    MeshGeometry proxy;
    PrimitiveMapping proxy_pm{1, BuiltinMaterialId::kAsphalt, SemanticClassId::kRoad, 1, 0};
    AppendQuad(proxy, {0.0f, -width_m * 0.5f, 0.0f}, {length_m, -width_m * 0.5f, 0.0f},
               {length_m, width_m * 0.5f, 0.0f}, {0.0f, width_m * 0.5f, 0.0f},
               {0.0f, 0.0f, 1.0f}, proxy_pm, length_m, width_m);
    proxy.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, road_geom});
    asset.collision_proxy = proxy;
    asset.ranging_proxy = proxy;
    return asset;
}

MeshAsset MeshAssetLibrary::BuildSedanVehicleMesh() {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kSedanVehicle;
    asset.asset_id = "builtin/sedan_vehicle";
    asset.category = AssetCategory::kSedan;

    // Distinct vehicle parts & physical materials:
    // part 1 = Body (car_paint), part 2 = Cabin/Glass (automotive_glass),
    // part 3 = 4 Wheels (pedestrian_rubber), part 4 = License plate (retroreflective_sign)
    const PrimitiveMapping pm_body{1, BuiltinMaterialId::kCarPaint, SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_glass{2, BuiltinMaterialId::kAutomotiveGlass, SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_wheel{3, BuiltinMaterialId::kPedestrianRubber, SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_plate{4, BuiltinMaterialId::kRetroreflectiveSign, SemanticClassId::kVehicle, 0, 0};

    // Build 5 distinct LODs (LOD0..LOD4) with strictly decreasing triangle counts within spec budgets.
    struct LodSpec {
        uint32_t level;
        float error_px;
        int body_segs;
        int wheel_segs;
    };
    const std::array<LodSpec, 5> specs = {{
        {0, 1.0f, 8, 24},   // Detailed LOD0
        {1, 2.5f, 5, 16},   // Medium LOD1
        {2, 5.0f, 3, 12},   // Mid-far LOD2
        {3, 10.0f, 2, 8},   // Far LOD3
        {4, 20.0f, 1, 6},   // Very far LOD4
    }};

    for (const auto& sp : specs) {
        MeshGeometry g;
        // Lower body: 4.5 m long (-2.25..+2.25), 1.9 m wide (-0.95..+0.95), z=0.35..0.95
        AppendSubdividedBox(g, {-2.25f, -0.95f, 0.35f}, {2.25f, 0.95f, 0.95f},
                            sp.body_segs, std::max(1, sp.body_segs / 2), 1, pm_body);
        // Cabin / glass greenhouse: x=-1.1..+0.9, y=-0.82..+0.82, z=0.95..1.48
        AppendSubdividedBox(g, {-1.10f, -0.82f, 0.95f}, {0.90f, 0.82f, 1.48f},
                            std::max(1, sp.body_segs / 2), 1, 1, pm_glass);
        // 4 wheels (radius 0.35 m, width 0.24 m, wheelbase 2.7 m, track 1.62 m)
        const std::array<Vec3f, 4> wheel_centers = {{
            {1.35f, 0.81f, 0.35f}, {1.35f, -0.81f, 0.35f},
            {-1.35f, 0.81f, 0.35f}, {-1.35f, -0.81f, 0.35f},
        }};
        for (const auto& wc : wheel_centers) {
            AppendCylinderY(g, wc, 0.35f, 0.24f, sp.wheel_segs, pm_wheel);
        }
        // Rear & front retroreflective license plates
        AppendQuad(g, {-2.26f, -0.26f, 0.50f}, {-2.26f, -0.26f, 0.62f},
                   {-2.26f, 0.26f, 0.62f}, {-2.26f, 0.26f, 0.50f}, {-1, 0, 0}, pm_plate);
        AppendQuad(g, {2.26f, -0.26f, 0.45f}, {2.26f, 0.26f, 0.45f},
                   {2.26f, 0.26f, 0.57f}, {2.26f, -0.26f, 0.57f}, {1, 0, 0}, pm_plate);
        g.RecomputeBounds();
        asset.visual_lods.push_back({sp.level, sp.error_px, std::move(g)});
    }

    // Independent collision proxy: tight vehicle OBB hull (does NOT change with visual LOD).
    AppendSubdividedBox(asset.collision_proxy, {-2.25f, -0.95f, 0.0f}, {2.25f, 0.95f, 1.48f},
                        1, 1, 1, pm_body);
    asset.collision_proxy.RecomputeBounds();

    // Independent ranging proxy: preserves body + separate glass cabin + license plates for LiDAR/radar.
    AppendSubdividedBox(asset.ranging_proxy, {-2.25f, -0.95f, 0.35f}, {2.25f, 0.95f, 0.95f},
                        1, 1, 1, pm_body);
    AppendSubdividedBox(asset.ranging_proxy, {-1.10f, -0.82f, 0.95f}, {0.90f, 0.82f, 1.48f},
                        1, 1, 1, pm_glass);
    AppendQuad(asset.ranging_proxy, {-2.26f, -0.26f, 0.50f}, {-2.26f, -0.26f, 0.62f},
               {-2.26f, 0.26f, 0.62f}, {-2.26f, 0.26f, 0.50f}, {-1, 0, 0}, pm_plate);
    asset.ranging_proxy.RecomputeBounds();

    return asset;
}

MeshAsset MeshAssetLibrary::BuildPedestrianMesh() {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kPedestrian;
    asset.asset_id = "builtin/pedestrian";
    asset.category = AssetCategory::kPedestrian;

    const PrimitiveMapping pm_body{1, BuiltinMaterialId::kPedestrianRubber, SemanticClassId::kPedestrian, 0, 0};

    MeshGeometry vis;
    // Standing pedestrian (~1.75 m tall, 0.5 m shoulder width)
    AppendCylinderZ(vis, {0.0f, 0.0f, 0.0f}, 0.22f, 1.45f, 12, pm_body);
    AppendSubdividedBox(vis, {-0.12f, -0.12f, 1.45f}, {0.12f, 0.12f, 1.75f}, 1, 1, 1, pm_body);
    vis.RecomputeBounds();

    MeshGeometry proxy;
    AppendSubdividedBox(proxy, {-0.25f, -0.25f, 0.0f}, {0.25f, 0.25f, 1.75f}, 1, 1, 1, pm_body);
    proxy.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, vis});
    asset.collision_proxy = proxy;
    asset.ranging_proxy = proxy;
    return asset;
}

MeshAsset MeshAssetLibrary::BuildBuildingMesh(float width_m, float depth_m, float height_m) {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kBuilding;
    asset.asset_id = "builtin/building";
    asset.category = AssetCategory::kBuilding;

    const PrimitiveMapping pm_wall{1, BuiltinMaterialId::kConcrete, SemanticClassId::kBuilding, 0, 0};
    const PrimitiveMapping pm_window{2, BuiltinMaterialId::kAutomotiveGlass, SemanticClassId::kBuilding, 0, 0};

    float hw = width_m * 0.5f;
    float hd = depth_m * 0.5f;

    MeshGeometry lod0;
    AppendSubdividedBox(lod0, {-hw, -hd, 0.0f}, {hw, hd, height_m}, 4, 3, 4, pm_wall);
    // Street-facing facade window strip
    AppendQuad(lod0, {-hw + 1.0f, -hd - 0.02f, 2.0f}, {hw - 1.0f, -hd - 0.02f, 2.0f},
               {hw - 1.0f, -hd - 0.02f, 4.5f}, {-hw + 1.0f, -hd - 0.02f, 4.5f},
               {0.0f, -1.0f, 0.0f}, pm_window);
    lod0.RecomputeBounds();

    MeshGeometry lod1;
    AppendSubdividedBox(lod1, {-hw, -hd, 0.0f}, {hw, hd, height_m}, 1, 1, 1, pm_wall);
    lod1.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, lod0});
    asset.visual_lods.push_back({1, 8.0f, lod1});
    asset.collision_proxy = lod1;
    asset.ranging_proxy = lod0;  // Retains facade window glass separation
    return asset;
}

MeshAsset MeshAssetLibrary::BuildTrafficSignMesh() {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kTrafficSign;
    asset.asset_id = "builtin/traffic_sign";
    asset.category = AssetCategory::kTrafficSign;

    const PrimitiveMapping pm_post{1, BuiltinMaterialId::kConcrete, SemanticClassId::kTrafficSign, 0, 0};
    const PrimitiveMapping pm_face{2, BuiltinMaterialId::kRetroreflectiveSign, SemanticClassId::kTrafficSign, 0, 0};

    MeshGeometry g;
    AppendCylinderZ(g, {0.0f, 0.0f, 0.0f}, 0.04f, 2.5f, 8, pm_post);
    AppendSubdividedBox(g, {-0.02f, -0.35f, 2.0f}, {0.02f, 0.35f, 2.7f}, 1, 1, 1, pm_face);
    g.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, g});
    asset.collision_proxy = g;
    asset.ranging_proxy = g;
    return asset;
}

MeshAsset MeshAssetLibrary::BuildCurbMesh(float length_m) {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kCurb;
    asset.asset_id = "builtin/curb";
    asset.category = AssetCategory::kCurb;

    const PrimitiveMapping pm_curb{1, BuiltinMaterialId::kConcrete, SemanticClassId::kCurb, 0, 0};
    // True physical 0.15 m curb step height preserved in visual, collision, and ranging proxies.
    MeshGeometry g;
    AppendSubdividedBox(g, {0.0f, 0.0f, 0.0f}, {length_m, 0.25f, 0.15f}, 4, 1, 1, pm_curb);
    g.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, g});
    asset.collision_proxy = g;
    asset.ranging_proxy = g;
    return asset;
}

MeshAsset MeshAssetLibrary::BuildGuardrailMesh(float length_m) {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kGuardrail;
    asset.asset_id = "builtin/guardrail";
    asset.category = AssetCategory::kGuardrail;

    const PrimitiveMapping pm_rail{1, BuiltinMaterialId::kCarPaint, SemanticClassId::kGuardrail, 0, 0};
    const PrimitiveMapping pm_post{2, BuiltinMaterialId::kConcrete, SemanticClassId::kGuardrail, 0, 0};

    // Preserves open gap underneath rail beam between posts for accurate LiDAR ranging!
    MeshGeometry g;
    // Upper W-beam rail: z = 0.55..0.85 m
    AppendSubdividedBox(g, {0.0f, -0.05f, 0.55f}, {length_m, 0.05f, 0.85f}, 4, 1, 1, pm_rail);
    // Support posts every 4 m
    int num_posts = std::max(2, static_cast<int>(length_m / 4.0f) + 1);
    for (int i = 0; i < num_posts; ++i) {
        float x = std::min(length_m - 0.06f, static_cast<float>(i) * 4.0f);
        AppendSubdividedBox(g, {x, -0.04f, 0.0f}, {x + 0.08f, 0.04f, 0.85f}, 1, 1, 1, pm_post);
    }
    g.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, g});
    asset.collision_proxy = g;
    asset.ranging_proxy = g;
    return asset;
}

// ===========================================================================
// High-Detail Sculpted Multi-Part Photoreal Vehicles & Urban Street Geometry
// ===========================================================================

namespace {

// Emit a quad whose triangle winding is guaranteed to match the requested outward normal.
void AppendOrientedQuad(MeshGeometry& geom,
                        const Vec3f& p0, const Vec3f& p1, const Vec3f& p2, const Vec3f& p3,
                        const Vec3f& expected_normal,
                        const Vec2f& uv0, const Vec2f& uv1, const Vec2f& uv2, const Vec2f& uv3,
                        const PrimitiveMapping& mapping) {
    Vec3f n = expected_normal.Normalized();
    if (n.LengthSq() < 0.5f) {
        n = (p1 - p0).Cross(p2 - p0).Normalized();
        if (n.LengthSq() < 0.5f) return;
    }

    Vec3f q0 = p0, q1 = p1, q2 = p2, q3 = p3;
    Vec2f t0 = uv0, t1 = uv1, t2 = uv2, t3 = uv3;
    Vec3f gn = (q1 - q0).Cross(q2 - q0);
    if (gn.LengthSq() < 1e-16f) gn = (q2 - q0).Cross(q3 - q0);
    if (gn.Dot(n) < 0.0f) {
        std::swap(q1, q3);
        std::swap(t1, t3);
    }

    const float a1 = (q1 - q0).Cross(q2 - q0).Length();
    const float a2 = (q2 - q0).Cross(q3 - q0).Length();
    if (a1 <= 1e-9f && a2 <= 1e-9f) return;

    const uint32_t base = static_cast<uint32_t>(geom.vertices.size());
    geom.vertices.push_back({q0, n, t0});
    geom.vertices.push_back({q1, n, t1});
    geom.vertices.push_back({q2, n, t2});
    geom.vertices.push_back({q3, n, t3});

    if (a1 > 1e-9f) {
        geom.indices.push_back(base + 0);
        geom.indices.push_back(base + 1);
        geom.indices.push_back(base + 2);
        geom.primitive_mappings.push_back(mapping);
    }
    if (a2 > 1e-9f) {
        geom.indices.push_back(base + 0);
        geom.indices.push_back(base + 2);
        geom.indices.push_back(base + 3);
        geom.primitive_mappings.push_back(mapping);
    }
}

void AppendWorldUvBox(MeshGeometry& geom,
                      const Vec3f& min_p,
                      const Vec3f& max_p,
                      const PrimitiveMapping& mapping,
                      float uv_tile_m = 1.0f,
                      bool include_bottom = true,
                      bool include_top = true) {
    const float dx = max_p.x - min_p.x;
    const float dy = max_p.y - min_p.y;
    const float dz = max_p.z - min_p.z;
    if (dx <= 1e-5f || dy <= 1e-5f || dz <= 1e-5f) return;
    const float inv = (uv_tile_m > 1e-5f) ? (1.0f / uv_tile_m) : 1.0f;

    if (include_top) {
        AppendOrientedQuad(geom,
            {min_p.x, min_p.y, max_p.z}, {max_p.x, min_p.y, max_p.z},
            {max_p.x, max_p.y, max_p.z}, {min_p.x, max_p.y, max_p.z},
            {0, 0, 1},
            {min_p.x * inv, min_p.y * inv}, {max_p.x * inv, min_p.y * inv},
            {max_p.x * inv, max_p.y * inv}, {min_p.x * inv, max_p.y * inv},
            mapping);
    }
    if (include_bottom) {
        AppendOrientedQuad(geom,
            {min_p.x, max_p.y, min_p.z}, {max_p.x, max_p.y, min_p.z},
            {max_p.x, min_p.y, min_p.z}, {min_p.x, min_p.y, min_p.z},
            {0, 0, -1},
            {min_p.x * inv, max_p.y * inv}, {max_p.x * inv, max_p.y * inv},
            {max_p.x * inv, min_p.y * inv}, {min_p.x * inv, min_p.y * inv},
            mapping);
    }
    // +X
    AppendOrientedQuad(geom,
        {max_p.x, min_p.y, min_p.z}, {max_p.x, max_p.y, min_p.z},
        {max_p.x, max_p.y, max_p.z}, {max_p.x, min_p.y, max_p.z},
        {1, 0, 0},
        {min_p.y * inv, min_p.z * inv}, {max_p.y * inv, min_p.z * inv},
        {max_p.y * inv, max_p.z * inv}, {min_p.y * inv, max_p.z * inv},
        mapping);
    // -X
    AppendOrientedQuad(geom,
        {min_p.x, max_p.y, min_p.z}, {min_p.x, min_p.y, min_p.z},
        {min_p.x, min_p.y, max_p.z}, {min_p.x, max_p.y, max_p.z},
        {-1, 0, 0},
        {max_p.y * inv, min_p.z * inv}, {min_p.y * inv, min_p.z * inv},
        {min_p.y * inv, max_p.z * inv}, {max_p.y * inv, max_p.z * inv},
        mapping);
    // +Y
    AppendOrientedQuad(geom,
        {max_p.x, max_p.y, min_p.z}, {min_p.x, max_p.y, min_p.z},
        {min_p.x, max_p.y, max_p.z}, {max_p.x, max_p.y, max_p.z},
        {0, 1, 0},
        {max_p.x * inv, min_p.z * inv}, {min_p.x * inv, min_p.z * inv},
        {min_p.x * inv, max_p.z * inv}, {max_p.x * inv, max_p.z * inv},
        mapping);
    // -Y
    AppendOrientedQuad(geom,
        {min_p.x, min_p.y, min_p.z}, {max_p.x, min_p.y, min_p.z},
        {max_p.x, min_p.y, max_p.z}, {min_p.x, min_p.y, max_p.z},
        {0, -1, 0},
        {min_p.x * inv, min_p.z * inv}, {max_p.x * inv, min_p.z * inv},
        {max_p.x * inv, max_p.z * inv}, {min_p.x * inv, max_p.z * inv},
        mapping);
}

// Loft a smooth 2D grid of vertices [stations][cols] with area-weighted smooth normals.
// If closed_col is true, wraps col (N-1) back to 0.
void AppendSmoothGrid(MeshGeometry& geom,
                      const std::vector<std::vector<Vec3f>>& grid,
                      bool closed_col,
                      bool flip_winding,
                      const PrimitiveMapping& mapping,
                      float u_scale = 1.0f,
                      float v_scale = 1.0f) {
    const size_t rows = grid.size();
    if (rows < 2) return;
    const size_t cols = grid[0].size();
    if (cols < 2) return;

    const uint32_t base = static_cast<uint32_t>(geom.vertices.size());
    const size_t vcount = rows * cols;
    std::vector<Vec3f> accum_n(vcount, Vec3f{0.0f, 0.0f, 0.0f});

    for (size_t r = 0; r < rows; ++r) {
        const float u = (static_cast<float>(r) / static_cast<float>(rows - 1)) * u_scale;
        for (size_t c = 0; c < cols; ++c) {
            const float v = (static_cast<float>(c) / static_cast<float>(closed_col ? cols : (cols - 1))) * v_scale;
            geom.vertices.push_back({grid[r][c], {0.0f, 0.0f, 1.0f}, {u, v}});
        }
    }

    const size_t col_quads = closed_col ? cols : (cols - 1);
    auto emit_tri = [&](uint32_t a, uint32_t b, uint32_t c) {
        if (flip_winding) std::swap(b, c);
        const Vec3f& pa = geom.vertices[base + a].position;
        const Vec3f& pb = geom.vertices[base + b].position;
        const Vec3f& pc = geom.vertices[base + c].position;
        Vec3f cn = (pb - pa).Cross(pc - pa);
        if (cn.Length() <= 1e-9f) return;
        geom.indices.push_back(base + a);
        geom.indices.push_back(base + b);
        geom.indices.push_back(base + c);
        geom.primitive_mappings.push_back(mapping);
        accum_n[a] += cn;
        accum_n[b] += cn;
        accum_n[c] += cn;
    };

    for (size_t r = 0; r + 1 < rows; ++r) {
        for (size_t c = 0; c < col_quads; ++c) {
            const size_t c_next = (c + 1) % cols;
            const uint32_t i00 = static_cast<uint32_t>(r * cols + c);
            const uint32_t i01 = static_cast<uint32_t>(r * cols + c_next);
            const uint32_t i11 = static_cast<uint32_t>((r + 1) * cols + c_next);
            const uint32_t i10 = static_cast<uint32_t>((r + 1) * cols + c);
            emit_tri(i00, i01, i11);
            emit_tri(i00, i11, i10);
        }
    }

    for (size_t i = 0; i < vcount; ++i) {
        Vec3f n = accum_n[i].Normalized();
        geom.vertices[base + i].normal = (n.LengthSq() > 0.5f) ? n : Vec3f{0.0f, 0.0f, 1.0f};
    }
}

void AppendRingCap(MeshGeometry& geom,
                   const std::vector<Vec3f>& ring,
                   const Vec3f& outward_normal,
                   const PrimitiveMapping& mapping) {
    if (ring.size() < 3) return;
    Vec3f center{0.0f, 0.0f, 0.0f};
    for (const auto& p : ring) center += p;
    center = center / static_cast<float>(ring.size());

    const Vec3f n = outward_normal.Normalized();
    const uint32_t base = static_cast<uint32_t>(geom.vertices.size());
    geom.vertices.push_back({center, n, {0.5f, 0.5f}});
    for (size_t i = 0; i < ring.size(); ++i) {
        float ang = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(ring.size());
        geom.vertices.push_back({ring[i], n, {0.5f + 0.5f * std::cos(ang), 0.5f + 0.5f * std::sin(ang)}});
    }

    for (size_t i = 0; i < ring.size(); ++i) {
        const size_t j = (i + 1) % ring.size();
        uint32_t i1 = base + 1 + static_cast<uint32_t>(i);
        uint32_t i2 = base + 1 + static_cast<uint32_t>(j);
        Vec3f cn = (geom.vertices[i1].position - center).Cross(geom.vertices[i2].position - center);
        if (cn.Length() <= 1e-9f) continue;
        if (cn.Dot(n) < 0.0f) std::swap(i1, i2);
        geom.indices.push_back(base);
        geom.indices.push_back(i1);
        geom.indices.push_back(i2);
        geom.primitive_mappings.push_back(mapping);
    }
}

// Smooth tapered tube along a 3D spine using parallel-transport frames.
void AppendTaperedTube(MeshGeometry& geom,
                       const std::vector<Vec3f>& spine,
                       const std::vector<float>& radii,
                       int radial_segs,
                       const PrimitiveMapping& mapping,
                       bool cap_end = true,
                       float uv_v_scale = 1.0f) {
    if (spine.size() < 2 || spine.size() != radii.size() || radial_segs < 4) return;
    const size_t npts = spine.size();
    std::vector<std::vector<Vec3f>> rings(npts, std::vector<Vec3f>(static_cast<size_t>(radial_segs)));

    Vec3f tangent = (spine[1] - spine[0]).Normalized();
    if (tangent.LengthSq() < 0.5f) tangent = {0.0f, 0.0f, 1.0f};
    Vec3f ref = (std::abs(tangent.z) < 0.9f) ? Vec3f{0.0f, 0.0f, 1.0f} : Vec3f{1.0f, 0.0f, 0.0f};
    Vec3f right = ref.Cross(tangent).Normalized();
    Vec3f up = tangent.Cross(right).Normalized();

    for (size_t s = 0; s < npts; ++s) {
        if (s > 0) {
            Vec3f next_t = (s + 1 < npts) ? (spine[s + 1] - spine[s - 1]).Normalized()
                                          : (spine[s] - spine[s - 1]).Normalized();
            if (next_t.LengthSq() > 0.5f) {
                // Parallel transport right vector
                Vec3f axis = tangent.Cross(next_t);
                float sin_a = axis.Length();
                if (sin_a > 1e-5f) {
                    float cos_a = std::clamp(tangent.Dot(next_t), -1.0f, 1.0f);
                    float ang = std::atan2(sin_a, cos_a);
                    Quatf q = Quatf::FromAxisAngle(axis / sin_a, ang);
                    right = q.Rotate(right).Normalized();
                }
                tangent = next_t;
                up = tangent.Cross(right).Normalized();
                right = up.Cross(tangent).Normalized();
            }
        }
        const float rad = std::max(0.004f, radii[s]);
        for (int k = 0; k < radial_segs; ++k) {
            const float a = 2.0f * kPiF * static_cast<float>(k) / static_cast<float>(radial_segs);
            // With right x up = tangent, +sin(a)*up gives T_col x T_row = up x tangent = +right (outward).
            rings[s][static_cast<size_t>(k)] =
                spine[s] + right * (rad * std::cos(a)) + up * (rad * std::sin(a));
        }
    }

    AppendSmoothGrid(geom, rings, true, false, mapping, uv_v_scale, 1.0f);
    if (cap_end) {
        Vec3f end_n = (spine.back() - spine[npts - 2]).Normalized();
        AppendRingCap(geom, rings.back(), end_n, mapping);
    }
}

// High-detail rounded automotive tire + recessed 5-spoke brushed alloy rim & brake disc.
void AppendDetailedWheelY(MeshGeometry& geom,
                          const Vec3f& center,
                          float outer_r,
                          float width,
                          float side_sign,  // +1.0 for left (+Y), -1.0 for right (-Y)
                          int radial_segs,
                          const PrimitiveMapping& pm_tire,
                          const PrimitiveMapping& pm_alloy,
                          const PrimitiveMapping& pm_dark) {
    const float rim_r = outer_r * 0.62f;
    const float half_w = width * 0.5f;

    // 1) Rounded tire carcass profile (closed cross-section revolved around Y axis).
    // Profile points (r, y_offset) ordered so T_col x T_row points radially outward.
    const std::array<Vec2f, 10> profile = {{
        {rim_r,        -half_w * 0.86f},
        {rim_r + (outer_r - rim_r) * 0.45f, -half_w * 1.00f},
        {outer_r - 0.030f, -half_w * 0.96f},
        {outer_r,          -half_w * 0.72f},
        {outer_r,           0.00f},
        {outer_r,           half_w * 0.72f},
        {outer_r - 0.030f,  half_w * 0.96f},
        {rim_r + (outer_r - rim_r) * 0.45f,  half_w * 1.00f},
        {rim_r,             half_w * 0.86f},
        {rim_r * 0.96f,     0.00f},
    }};

    std::vector<std::vector<Vec3f>> tire_grid(static_cast<size_t>(radial_segs) + 1,
                                              std::vector<Vec3f>(profile.size()));
    for (int i = 0; i <= radial_segs; ++i) {
        const float a = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(radial_segs);
        const float ca = std::cos(a);
        const float sa = std::sin(a);
        for (size_t p = 0; p < profile.size(); ++p) {
            tire_grid[static_cast<size_t>(i)][p] = {
                center.x + profile[p].x * ca,
                center.y + profile[p].y,
                center.z + profile[p].x * sa,
            };
        }
    }
    AppendSmoothGrid(geom, tire_grid, true, false, pm_tire, 4.0f, 1.0f);

    // 2) Recessed dark inner wheel barrel & brake assembly behind spokes.
    const float out_y = center.y + side_sign * (half_w * 0.82f);
    const float inset_y = center.y + side_sign * (half_w * 0.25f);
    const float brake_y = center.y + side_sign * (half_w * 0.36f);
    const float lip_inner_r = rim_r * 0.88f;
    const float hub_r = rim_r * 0.28f;
    const float brake_r = rim_r * 0.76f;

    // Outer alloy rim lip ring & inner dark backing disk
    for (int i = 0; i < radial_segs; ++i) {
        const float a0 = 2.0f * kPiF * static_cast<float>(i) / static_cast<float>(radial_segs);
        const float a1 = 2.0f * kPiF * static_cast<float>(i + 1) / static_cast<float>(radial_segs);
        const float c0 = std::cos(a0), s0 = std::sin(a0);
        const float c1 = std::cos(a1), s1 = std::sin(a1);
        const Vec3f out_n{0.0f, side_sign, 0.0f};

        // Metallic outer rim flange
        AppendOrientedQuad(geom,
            {center.x + rim_r * c0, out_y, center.z + rim_r * s0},
            {center.x + rim_r * c1, out_y, center.z + rim_r * s1},
            {center.x + lip_inner_r * c1, out_y - side_sign * 0.015f, center.z + lip_inner_r * s1},
            {center.x + lip_inner_r * c0, out_y - side_sign * 0.015f, center.z + lip_inner_r * s0},
            out_n, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_alloy);

        // Concave alloy inner barrel wall
        Vec3f inward_n{-0.5f * (c0 + c1), 0.0f, -0.5f * (s0 + s1)};
        AppendOrientedQuad(geom,
            {center.x + lip_inner_r * c0, out_y - side_sign * 0.015f, center.z + lip_inner_r * s0},
            {center.x + lip_inner_r * c1, out_y - side_sign * 0.015f, center.z + lip_inner_r * s1},
            {center.x + lip_inner_r * c1, inset_y, center.z + lip_inner_r * s1},
            {center.x + lip_inner_r * c0, inset_y, center.z + lip_inner_r * s0},
            inward_n, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_dark);

        // Brake rotor disc behind spokes
        AppendOrientedQuad(geom,
            {center.x + hub_r * c0, brake_y, center.z + hub_r * s0},
            {center.x + brake_r * c0, brake_y, center.z + brake_r * s0},
            {center.x + brake_r * c1, brake_y, center.z + brake_r * s1},
            {center.x + hub_r * c1, brake_y, center.z + hub_r * s1},
            out_n, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_dark);

        // Alloy center hub cap
        const uint32_t hb = static_cast<uint32_t>(geom.vertices.size());
        Vec3f h_center{center.x, out_y - side_sign * 0.025f, center.z};
        Vec3f h0{center.x + hub_r * c0, out_y - side_sign * 0.035f, center.z + hub_r * s0};
        Vec3f h1{center.x + hub_r * c1, out_y - side_sign * 0.035f, center.z + hub_r * s1};
        Vec3f cn = (h0 - h_center).Cross(h1 - h_center);
        if (cn.Dot(out_n) < 0.0f) std::swap(h0, h1);
        geom.vertices.push_back({h_center, out_n, {0.5f, 0.5f}});
        geom.vertices.push_back({h0, out_n, {0.5f + 0.5f * c0, 0.5f + 0.5f * s0}});
        geom.vertices.push_back({h1, out_n, {0.5f + 0.5f * c1, 0.5f + 0.5f * s1}});
        geom.indices.push_back(hb);
        geom.indices.push_back(hb + 1);
        geom.indices.push_back(hb + 2);
        geom.primitive_mappings.push_back(pm_alloy);
    }

    // 3) 5 sculpted tapered brushed-alloy spokes (with 3D thickness!)
    constexpr int kSpokes = 5;
    for (int sp = 0; sp < kSpokes; ++sp) {
        const float a = 2.0f * kPiF * static_cast<float>(sp) / static_cast<float>(kSpokes);
        const Vec3f rad_dir{std::cos(a), 0.0f, std::sin(a)};
        const Vec3f tan_dir{-std::sin(a), 0.0f, std::cos(a)};
        const float w_inner = rim_r * 0.14f;
        const float w_outer = rim_r * 0.09f;
        const float y_hub_front = out_y - side_sign * 0.032f;
        const float y_rim_front = out_y - side_sign * 0.015f;
        const float y_back = y_hub_front - side_sign * 0.030f;

        Vec3f f0 = center + rad_dir * (hub_r * 0.90f) - tan_dir * w_inner;
        Vec3f f1 = center + rad_dir * (hub_r * 0.90f) + tan_dir * w_inner;
        Vec3f f2 = center + rad_dir * (lip_inner_r * 1.01f) + tan_dir * w_outer;
        Vec3f f3 = center + rad_dir * (lip_inner_r * 1.01f) - tan_dir * w_outer;
        f0.y = f1.y = y_hub_front;
        f2.y = f3.y = y_rim_front;

        Vec3f b0 = f0, b1 = f1, b2 = f2, b3 = f3;
        b0.y = b1.y = b2.y = b3.y = y_back;

        const Vec3f out_n{0.0f, side_sign, 0.0f};
        AppendOrientedQuad(geom, f0, f1, f2, f3, out_n, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_alloy);
        AppendOrientedQuad(geom, f1, b1, b2, f2, tan_dir, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_alloy);
        AppendOrientedQuad(geom, b0, f0, f3, b3, -tan_dir, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_alloy);
    }
}

struct VehicleBodyStation {
    float x;
    float z_bot;
    float z_mid;
    float z_belt;
    float z_crown;
    float y_bot;
    float y_mid;
    float y_belt;
};

// Build a sculpted multi-part vehicle (sedan or SUV) with lofted body, wheel arches,
// separate tinted glass panes, visible dark cabin interior, lights, mirrors, plates, and 4 detailed wheels.
MeshGeometry BuildSculptedVehicleGeometry(bool is_suv, uint32_t body_paint_mat_id) {
    MeshGeometry g;
    const PrimitiveMapping pm_paint{1, body_paint_mat_id, SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_glass{2, ToMaterialId(PhotorealMaterialSlot::kCarGlass), SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_interior{3, ToMaterialId(PhotorealMaterialSlot::kCarInterior), SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_tire{4, ToMaterialId(PhotorealMaterialSlot::kTireRubber), SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_alloy{5, ToMaterialId(PhotorealMaterialSlot::kChromeAlloy), SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_headlight{6, ToMaterialId(PhotorealMaterialSlot::kEmissiveHeadlight), SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_taillight{7, ToMaterialId(PhotorealMaterialSlot::kEmissiveTaillight), SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_plate{8, ToMaterialId(PhotorealMaterialSlot::kSignReflective), SemanticClassId::kVehicle, 0, 0};

    const float front_axle_x = is_suv ? 1.44f : 1.40f;
    const float rear_axle_x = is_suv ? -1.42f : -1.36f;
    const float wheel_r = is_suv ? 0.39f : 0.34f;
    const float wheel_w = is_suv ? 0.27f : 0.24f;
    const float track_half = is_suv ? 0.85f : 0.80f;
    const float arch_r = wheel_r + 0.06f;

    // 1) Sculpted lower body stations (rear bumper -> front bumper)
    std::vector<VehicleBodyStation> stations;
    if (!is_suv) {
        // Sleek 4-door sport sedan (~4.60 m long, 1.88 m wide, 1.44 m tall)
        stations = {
            {-2.28f, 0.34f, 0.62f, 0.86f, 0.89f, 0.62f, 0.78f, 0.72f},  // Rear bumper tip
            {-2.20f, 0.27f, 0.60f, 0.96f, 0.99f, 0.78f, 0.90f, 0.82f},  // Rear ducktail lip
            {-1.95f, 0.24f, 0.58f, 0.98f, 1.01f, 0.84f, 0.93f, 0.85f},  // Trunk deck rear
            {-1.65f, 0.24f, 0.58f, 0.98f, 1.01f, 0.86f, 0.94f, 0.86f},  // Rear wheel arch back
            {-1.36f, 0.24f, 0.58f, 0.97f, 1.00f, 0.88f, 0.95f, 0.86f},  // Rear axle flare peak
            {-1.05f, 0.23f, 0.58f, 0.96f, 0.98f, 0.86f, 0.94f, 0.85f},  // Rear wheel arch front
            {-0.65f, 0.22f, 0.56f, 0.94f, 0.96f, 0.85f, 0.93f, 0.84f},  // Rear door
            {-0.10f, 0.22f, 0.55f, 0.93f, 0.95f, 0.85f, 0.93f, 0.84f},  // B-pillar waist
            { 0.50f, 0.22f, 0.54f, 0.92f, 0.94f, 0.85f, 0.93f, 0.84f},  // Front door
            { 0.96f, 0.22f, 0.54f, 0.91f, 0.94f, 0.86f, 0.94f, 0.84f},  // Windshield cowl
            { 1.15f, 0.23f, 0.54f, 0.89f, 0.93f, 0.87f, 0.94f, 0.84f},  // Front wheel arch back
            { 1.40f, 0.24f, 0.54f, 0.86f, 0.90f, 0.88f, 0.95f, 0.83f},  // Front axle flare peak
            { 1.72f, 0.24f, 0.53f, 0.82f, 0.86f, 0.85f, 0.92f, 0.80f},  // Front wheel arch front
            { 2.02f, 0.24f, 0.50f, 0.76f, 0.80f, 0.80f, 0.88f, 0.76f},  // Sloped hood nose
            { 2.22f, 0.25f, 0.48f, 0.69f, 0.72f, 0.70f, 0.80f, 0.68f},  // Front bumper curve
            { 2.32f, 0.28f, 0.48f, 0.62f, 0.64f, 0.54f, 0.64f, 0.56f},  // Front nose tip
        };
    } else {
        // Modern luxury SUV (~4.80 m long, 2.00 m wide, 1.76 m tall)
        stations = {
            {-2.38f, 0.38f, 0.72f, 1.08f, 1.12f, 0.74f, 0.90f, 0.84f},  // Rear bumper
            {-2.26f, 0.32f, 0.70f, 1.12f, 1.15f, 0.86f, 0.98f, 0.90f},  // Rear tailgate lower
            {-1.90f, 0.30f, 0.68f, 1.12f, 1.15f, 0.90f, 0.99f, 0.91f},  // Rear quarter
            {-1.42f, 0.30f, 0.68f, 1.12f, 1.15f, 0.92f, 1.00f, 0.92f},  // Rear axle flare
            {-1.00f, 0.29f, 0.67f, 1.11f, 1.14f, 0.90f, 0.99f, 0.91f},  // Rear wheel arch front
            {-0.50f, 0.29f, 0.66f, 1.10f, 1.13f, 0.90f, 0.98f, 0.90f},  // Rear door
            { 0.10f, 0.29f, 0.66f, 1.09f, 1.12f, 0.90f, 0.98f, 0.90f},  // Front door
            { 0.86f, 0.29f, 0.66f, 1.08f, 1.12f, 0.91f, 0.99f, 0.90f},  // Windshield cowl
            { 1.12f, 0.30f, 0.66f, 1.07f, 1.11f, 0.92f, 1.00f, 0.90f},  // Front wheel arch back
            { 1.44f, 0.31f, 0.66f, 1.05f, 1.10f, 0.93f, 1.00f, 0.89f},  // Front axle flare
            { 1.82f, 0.31f, 0.65f, 1.02f, 1.06f, 0.90f, 0.98f, 0.86f},  // Front fender
            { 2.15f, 0.32f, 0.64f, 0.96f, 1.00f, 0.84f, 0.92f, 0.82f},  // Bold SUV hood front
            { 2.34f, 0.34f, 0.62f, 0.88f, 0.91f, 0.72f, 0.82f, 0.74f},  // Front grille upper
            { 2.42f, 0.38f, 0.62f, 0.80f, 0.83f, 0.58f, 0.68f, 0.62f},  // Front bumper nose
        };
    }

    // Build 14-point smooth cross-section rings (clockwise from +X -> outward normal).
    auto arch_lift = [&](float x) -> float {
        float lift = 0.0f;
        for (float ax : {front_axle_x, rear_axle_x}) {
            float dx = std::abs(x - ax);
            if (dx < arch_r) {
                float z_arch = wheel_r + std::sqrt(std::max(0.0f, arch_r * arch_r - dx * dx)) - 0.04f;
                lift = std::max(lift, z_arch);
            }
        }
        return lift;
    };

    constexpr size_t kRingPts = 14;
    std::vector<std::vector<Vec3f>> body_rings(stations.size(), std::vector<Vec3f>(kRingPts));
    for (size_t s = 0; s < stations.size(); ++s) {
        const auto& st = stations[s];
        const float z_arch = std::max(st.z_bot, arch_lift(st.x));
        const float z_low_side = std::min(st.z_mid - 0.04f, z_arch);
        const float z_upper = st.z_mid + (st.z_belt - st.z_mid) * 0.68f;
        const float y_upper = st.y_mid * 0.65f + st.y_belt * 0.35f;

        // Clockwise when viewed from +X: bottom-center -> +Y left -> top-center -> -Y right
        body_rings[s] = {
            {st.x,  0.00f,              st.z_bot},               // 0  bottom center
            {st.x,  st.y_bot * 0.65f,   st.z_bot},               // 1  left underbody edge
            {st.x,  st.y_bot,           z_low_side},             // 2  left rocker / wheel arch
            {st.x,  st.y_mid,           st.z_mid},               // 3  left shoulder crease
            {st.x,  y_upper,            z_upper},                // 4  left upper fender
            {st.x,  st.y_belt,          st.z_belt},              // 5  left beltline
            {st.x,  st.y_belt * 0.45f,  st.z_belt * 0.35f + st.z_crown * 0.65f}, // 6 left hood/deck
            {st.x,  0.00f,              st.z_crown},             // 7  top centerline
            {st.x, -st.y_belt * 0.45f,  st.z_belt * 0.35f + st.z_crown * 0.65f}, // 8 right hood/deck
            {st.x, -st.y_belt,          st.z_belt},              // 9  right beltline
            {st.x, -y_upper,            z_upper},                // 10 right upper fender
            {st.x, -st.y_mid,           st.z_mid},               // 11 right shoulder crease
            {st.x, -st.y_bot,           z_low_side},             // 12 right rocker / wheel arch
            {st.x, -st.y_bot * 0.65f,   st.z_bot},               // 13 right underbody edge
        };
    }

    AppendSmoothGrid(g, body_rings, true, false, pm_paint, 2.0f, 1.0f);
    AppendRingCap(g, body_rings.front(), {-1.0f, 0.0f, 0.0f}, pm_paint);
    AppendRingCap(g, body_rings.back(), {1.0f, 0.0f, 0.0f}, pm_paint);

    // Dark wheel-well inner liners & lower chin spoiler / rear diffuser (kCarInterior)
    for (float ax : {front_axle_x, rear_axle_x}) {
        for (float sy : {-1.0f, 1.0f}) {
            const float wy_in = sy * (track_half - wheel_w * 0.65f);
            const float wy_out = sy * (track_half + wheel_w * 0.35f);
            Vec3f mn{ax - arch_r * 0.85f, std::min(wy_in, wy_out), wheel_r * 0.55f};
            Vec3f mx{ax + arch_r * 0.85f, std::max(wy_in, wy_out), wheel_r + arch_r * 0.85f};
            AppendWorldUvBox(g, mn, mx, pm_interior, 1.0f, false, true);
        }
    }
    const float x_front = stations.back().x;
    const float x_rear = stations.front().x;
    const float y_body_w = is_suv ? 0.90f : 0.84f;
    // Front lower splitter / chin intake + rear diffuser
    AppendWorldUvBox(g, {x_front - 0.16f, -y_body_w * 0.82f, stations.back().z_bot - 0.06f},
                     {x_front + 0.01f, y_body_w * 0.82f, stations.back().z_bot + 0.05f}, pm_interior);
    AppendWorldUvBox(g, {x_rear - 0.02f, -y_body_w * 0.78f, stations.front().z_bot - 0.08f},
                     {x_rear + 0.14f, y_body_w * 0.78f, stations.front().z_bot + 0.07f}, pm_interior);
    // Side rocker skirts (dark trim along bottom edges)
    for (float sy : {-1.0f, 1.0f}) {
        float y0 = sy > 0 ? (y_body_w - 0.02f) : -(y_body_w + 0.06f);
        float y1 = sy > 0 ? (y_body_w + 0.06f) : -(y_body_w - 0.02f);
        AppendWorldUvBox(g, {rear_axle_x + arch_r, y0, stations[6].z_bot - 0.02f},
                         {front_axle_x - arch_r, y1, stations[6].z_bot + 0.07f}, pm_interior);
    }

    // 2) Sculpted Roof, Pillars, Tinted Glass Greenhouse & Visible Dark Cabin Interior
    const float x_ws_bot = is_suv ? 0.90f : 0.98f;
    const float x_ws_top = is_suv ? 0.40f : 0.44f;
    const float x_rw_top = is_suv ? -1.78f : -0.78f;
    const float x_rw_bot = is_suv ? -2.20f : -1.42f;
    const float z_belt_cab = is_suv ? 1.11f : 0.94f;
    const float z_roof = is_suv ? 1.72f : 1.42f;
    const float z_roof_crown = is_suv ? 1.76f : 1.45f;
    const float y_cab_bot = is_suv ? 0.88f : 0.81f;
    const float y_cab_top = is_suv ? 0.73f : 0.65f;

    // Exact roof surface height & convex side tumblehome helpers so every pillar,
    // cant rail, and window pane joins the roofline flush with zero protruding fins.
    auto roof_z_at = [&](float x, float y) -> float {
        float tx = std::clamp((x - x_rw_top) / std::max(0.01f, x_ws_top - x_rw_top), 0.0f, 1.0f);
        float crown_x = 1.0f - 0.25f * (2.0f * tx - 1.0f) * (2.0f * tx - 1.0f);
        float yn = std::clamp(std::abs(y) / y_cab_top, 0.0f, 1.0f);
        return z_roof + (z_roof_crown - z_roof) * crown_x * (1.0f - yn * yn);
    };
    auto cab_y_outer = [&](float t) -> float {
        float lin = y_cab_bot + t * (y_cab_top - y_cab_bot);
        return lin + 0.022f * 4.0f * t * (1.0f - t);
    };

    // 2a) Curved Roof Panel (painted body) + flush curved side cant rails
    {
        constexpr int kRoofX = 6;
        constexpr int kRoofY = 6;
        std::vector<std::vector<Vec3f>> roof_grid(kRoofX, std::vector<Vec3f>(kRoofY));
        for (int ix = 0; ix < kRoofX; ++ix) {
            float tx = static_cast<float>(ix) / static_cast<float>(kRoofX - 1);
            float x = x_rw_top + tx * (x_ws_top - x_rw_top);
            for (int iy = 0; iy < kRoofY; ++iy) {
                float ty = static_cast<float>(iy) / static_cast<float>(kRoofY - 1);
                float sy = 1.0f - 2.0f * ty;  // +1 (left) -> -1 (right) so normal faces +Z
                float y = sy * y_cab_top;
                roof_grid[static_cast<size_t>(ix)][static_cast<size_t>(iy)] = {x, y, roof_z_at(x, y)};
            }
        }
        AppendSmoothGrid(g, roof_grid, false, false, pm_paint, 1.0f, 1.0f);

        // Flush sculpted roof side cant rails rolling smoothly down from the roof edge
        // (strictly <= roof_z_at(x, y), zero square corners jutting past glass headers).
        for (float sy : {-1.0f, 1.0f}) {
            std::vector<std::vector<Vec3f>> rail_rings(kRoofX, std::vector<Vec3f>(4));
            for (int ix = 0; ix < kRoofX; ++ix) {
                float tx = static_cast<float>(ix) / static_cast<float>(kRoofX - 1);
                float x = x_rw_top + tx * (x_ws_top - x_rw_top);
                float y_top_out = y_cab_top;
                float y_top_in = y_cab_top - 0.055f;
                float y_bot_out = cab_y_outer(0.92f);
                float y_bot_in = y_cab_top - 0.055f;
                float z_top_out = z_roof - 0.001f;
                float z_top_in = roof_z_at(x, y_top_in) - 0.002f;
                float z_bot = z_roof - 0.044f;

                // Winding along +X (T_row = +X): clockwise viewed from +X gives outward normals.
                if (sy > 0.0f) {
                    rail_rings[static_cast<size_t>(ix)] = {
                        {x,  y_bot_in,  z_bot},
                        {x,  y_bot_out, z_bot},
                        {x,  y_top_out, z_top_out},
                        {x,  y_top_in,  z_top_in},
                    };
                } else {
                    rail_rings[static_cast<size_t>(ix)] = {
                        {x, -y_top_in,  z_top_in},
                        {x, -y_top_out, z_top_out},
                        {x, -y_bot_out, z_bot},
                        {x, -y_bot_in,  z_bot},
                    };
                }
            }
            AppendSmoothGrid(g, rail_rings, true, false, pm_paint, 1.0f, 1.0f);
        }
    }

    // 2b) Flush Horizontal-Slice Structural A-, B-, C- (and D- for SUV) Pillars
    // Every top ring vertex is clamped strictly to <= roof_z_at(x, y) so no triangular
    // pillar fin can ever protrude above the roofline, while bottom rings seat cleanly
    // inside the lower body beltline.
    auto add_flush_pillar = [&](float sy,
                                float x_bot_rear, float x_bot_front,
                                float x_top_rear, float x_top_front,
                                float thick_y,
                                float y_out_offset,
                                float z_top_drop,
                                const PrimitiveMapping& pm) {
        constexpr int kSegs = 4;
        const float z_b = z_belt_cab - 0.035f;
        std::vector<std::vector<Vec3f>> rings(kSegs + 1, std::vector<Vec3f>(4));
        for (int s = 0; s <= kSegs; ++s) {
            float t = static_cast<float>(s) / static_cast<float>(kSegs);
            float xr = x_bot_rear + t * (x_top_rear - x_bot_rear);
            float xf = x_bot_front + t * (x_top_front - x_bot_front);
            float y_out = cab_y_outer(t) + y_out_offset;
            float y_in = std::max(0.10f, y_out - thick_y);
            float y_min = std::min(sy * y_in, sy * y_out);
            float y_max = std::max(sy * y_in, sy * y_out);

            auto z_at = [&](float x_v, float y_v) -> float {
                float z_top_v = roof_z_at(x_v, y_v) - z_top_drop;
                return z_b + t * (z_top_v - z_b);
            };
            // Ring ordered CCW in XY (0->1:+X, 1->2:+Y, 2->3:-X, 3->0:-Y) so T_col x (+Z)
            // always points radially outward from the pillar on both +Y and -Y sides.
            rings[static_cast<size_t>(s)] = {
                {xr, y_min, z_at(xr, y_min)},
                {xf, y_min, z_at(xf, y_min)},
                {xf, y_max, z_at(xf, y_max)},
                {xr, y_max, z_at(xr, y_max)},
            };
        }
        AppendSmoothGrid(g, rings, true, false, pm, 1.0f, 1.0f);
        AppendRingCap(g, rings.back(), {0.0f, 0.0f, 1.0f}, pm);
    };

    for (float sy : {-1.0f, 1.0f}) {
        // A-pillar (painted body, flush with windshield edge and roof front corner)
        add_flush_pillar(sy,
                         x_ws_bot - 0.11f, x_ws_bot + 0.01f,
                         x_ws_top - 0.08f, x_ws_top + 0.01f,
                         0.065f, 0.0f, 0.002f, pm_paint);
        // B-pillar (flush gloss-black greenhouse divider tucked under cant rail)
        float bx = is_suv ? -0.15f : -0.12f;
        add_flush_pillar(sy,
                         bx - 0.055f, bx + 0.055f,
                         bx - 0.050f, bx + 0.050f,
                         0.055f, -0.012f, 0.018f, pm_interior);
        if (!is_suv) {
            // Sedan sculptural fastback C-pillar sail panel: wide at rear quarter deck,
            // sweeping smoothly into the trailing roof edge with zero protrusion.
            add_flush_pillar(sy,
                             x_rw_bot - 0.02f, x_rw_bot + 0.24f,
                             x_rw_top - 0.01f, x_rw_top + 0.14f,
                             0.075f, 0.0f, 0.002f, pm_paint);
        } else {
            // SUV blacked-out C-pillar + sculpted painted D-pillar at tailgate corner
            add_flush_pillar(sy,
                             -1.21f, -1.09f,
                             -1.18f, -1.06f,
                             0.058f, -0.012f, 0.018f, pm_interior);
            add_flush_pillar(sy,
                             x_rw_bot - 0.02f, x_rw_bot + 0.24f,
                             x_rw_top - 0.01f, x_rw_top + 0.16f,
                             0.080f, 0.0f, 0.002f, pm_paint);
            // Low-profile brushed alloy SUV roof rails
            AppendWorldUvBox(g, {x_rw_top + 0.16f, sy * (y_cab_top - 0.11f) - 0.02f, z_roof + 0.018f},
                             {x_ws_top - 0.16f, sy * (y_cab_top - 0.11f) + 0.02f, z_roof + 0.056f}, pm_alloy);
        }
    }

    // 2c) Curved Front Windshield (kCarGlass = 5) — top edge meets roof header seamlessly
    {
        constexpr int kU = 5;
        constexpr int kV = 8;
        std::vector<std::vector<Vec3f>> ws_grid(kU, std::vector<Vec3f>(kV));
        for (int iu = 0; iu < kU; ++iu) {
            float tu = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0=top -> 1=bottom
            float x_base = x_ws_top + tu * (x_ws_bot - x_ws_top);
            float y_half = cab_y_outer(1.0f - tu) - 0.025f;
            float bow_amp = 0.045f * std::sin(kPiF * tu) + 0.022f * tu;
            for (int iv = 0; iv < kV; ++iv) {
                float tv = static_cast<float>(iv) / static_cast<float>(kV - 1);
                float sy = 1.0f - 2.0f * tv;  // +1 (left) -> -1 (right)
                float y = sy * y_half;
                float z_top_y = roof_z_at(x_ws_top, y) - 0.004f;
                float z_bot_y = z_belt_cab - 0.025f;
                float z = z_top_y + tu * (z_bot_y - z_top_y) + 0.010f * std::sin(kPiF * tu) * (1.0f - sy * sy);
                ws_grid[static_cast<size_t>(iu)][static_cast<size_t>(iv)] = {
                    x_base + bow_amp * (1.0f - sy * sy), y, z
                };
            }
        }
        AppendSmoothGrid(g, ws_grid, false, false, pm_glass, 1.0f, 1.0f);
    }

    // 2d) Curved Rear Window (kCarGlass = 5) — top meets roof flush, bottom seats cleanly in trunk deck
    {
        constexpr int kU = 5;
        constexpr int kV = 8;
        std::vector<std::vector<Vec3f>> rw_grid(kU, std::vector<Vec3f>(kV));
        for (int iu = 0; iu < kU; ++iu) {
            float tu = static_cast<float>(iu) / static_cast<float>(kU - 1);  // 0=bottom -> 1=top
            float x_base = x_rw_bot + tu * (x_rw_top - x_rw_bot);
            float y_half = cab_y_outer(tu) - 0.028f;
            float bow_amp = -0.035f * std::sin(kPiF * tu) - 0.018f * (1.0f - tu);
            for (int iv = 0; iv < kV; ++iv) {
                float tv = static_cast<float>(iv) / static_cast<float>(kV - 1);
                float sy = 1.0f - 2.0f * tv;
                float y = sy * y_half;
                float z_bot_y = z_belt_cab - 0.020f;
                float z_top_y = roof_z_at(x_rw_top, y) - 0.004f;
                float z = z_bot_y + tu * (z_top_y - z_bot_y) + 0.008f * std::sin(kPiF * tu) * (1.0f - sy * sy);
                rw_grid[static_cast<size_t>(iu)][static_cast<size_t>(iv)] = {
                    x_base + bow_amp * (1.0f - sy * sy), y, z
                };
            }
        }
        AppendSmoothGrid(g, rw_grid, false, false, pm_glass, 1.0f, 1.0f);
    }

    // 2e) Left & Right Curved Tumblehome Side Windows (kCarGlass = 5)
    for (float sy : {-1.0f, 1.0f}) {
        constexpr int kZ = 4;
        constexpr int kX = 5;
        std::vector<std::vector<Vec3f>> sw_grid(kZ, std::vector<Vec3f>(kX));
        for (int iz = 0; iz < kZ; ++iz) {
            float tz = static_cast<float>(iz) / static_cast<float>(kZ - 1);
            float z = (z_belt_cab - 0.015f) + tz * ((z_roof - 0.036f) - (z_belt_cab - 0.015f));
            float y = sy * (cab_y_outer(tz) - 0.018f);
            float x0 = (x_rw_bot + 0.18f) + tz * ((x_rw_top + 0.10f) - (x_rw_bot + 0.18f));
            float x1 = (x_ws_bot - 0.07f) + tz * ((x_ws_top - 0.04f) - (x_ws_bot - 0.07f));
            for (int ix = 0; ix < kX; ++ix) {
                float tx = static_cast<float>(ix) / static_cast<float>(kX - 1);
                // sy > 0 (+Y outward): step front->rear (-X) so (-X) x (+Z) = +Y.
                // sy < 0 (-Y outward): step rear->front (+X) so (+X) x (+Z) = -Y.
                float x = (sy > 0.0f) ? (x1 + tx * (x0 - x1)) : (x0 + tx * (x1 - x0));
                sw_grid[static_cast<size_t>(iz)][static_cast<size_t>(ix)] = {x, y, z};
            }
        }
        AppendSmoothGrid(g, sw_grid, false, false, pm_glass, 1.0f, 1.0f);
    }

    // 2f) Visible Dark Cabin Interior (dashboard, front & rear seats, headrests, floor, headliner)
    {
        const float iy = y_cab_top - 0.10f;
        // Cabin dark floor & inner headliner shell
        AppendWorldUvBox(g, {x_rw_top - 0.15f, -iy, z_belt_cab - 0.25f},
                         {x_ws_bot - 0.15f, iy, z_belt_cab - 0.15f}, pm_interior);
        // Dashboard cowl & center console
        AppendWorldUvBox(g, {x_ws_top + 0.02f, -iy, z_belt_cab - 0.15f},
                         {x_ws_bot - 0.12f, iy, z_belt_cab + 0.10f}, pm_interior);
        // Driver & passenger front seats + headrests
        for (float seat_y : {-0.34f, 0.34f}) {
            AppendWorldUvBox(g, {-0.26f, seat_y - 0.20f, z_belt_cab - 0.15f},
                             {-0.05f, seat_y + 0.20f, z_roof - 0.26f}, pm_interior);
            AppendWorldUvBox(g, {-0.24f, seat_y - 0.10f, z_roof - 0.25f},
                             {-0.10f, seat_y + 0.10f, z_roof - 0.10f}, pm_interior);
        }
        // Rear bench seat + headrests
        const float rx0 = is_suv ? -1.25f : -0.96f;
        const float rx1 = is_suv ? -0.92f : -0.68f;
        AppendWorldUvBox(g, {rx0, -iy + 0.04f, z_belt_cab - 0.15f},
                         {rx1, iy - 0.04f, z_roof - 0.28f}, pm_interior);
        for (float hy : {-0.38f, 0.38f}) {
            AppendWorldUvBox(g, {rx0 + 0.02f, hy - 0.09f, z_roof - 0.27f},
                             {rx0 + 0.14f, hy + 0.09f, z_roof - 0.12f}, pm_interior);
        }
    }

    // 3) Front Grille, Chrome Bezel, LED Headlights, Wide Wraparound LED Taillights,
    //    Mirrors, Recessed License Plate Bay & Tubular Dual Chrome Exhaust Tips
    const float z_hl_lo = is_suv ? 0.72f : 0.56f;
    const float z_hl_hi = is_suv ? 0.88f : 0.69f;
    const float z_grille_lo = is_suv ? 0.48f : 0.38f;
    const float z_grille_hi = is_suv ? 0.84f : 0.64f;

    // Recessed front grille + brushed chrome surround
    AppendWorldUvBox(g, {x_front - 0.08f, -0.44f, z_grille_lo},
                     {x_front + 0.015f, 0.44f, z_grille_hi}, pm_interior);
    // Horizontal chrome grille slats + surround bars
    AppendWorldUvBox(g, {x_front - 0.02f, -0.46f, z_grille_hi - 0.025f},
                     {x_front + 0.025f, 0.46f, z_grille_hi + 0.015f}, pm_alloy);
    AppendWorldUvBox(g, {x_front - 0.02f, -0.46f, z_grille_lo - 0.015f},
                     {x_front + 0.025f, 0.46f, z_grille_lo + 0.020f}, pm_alloy);
    AppendWorldUvBox(g, {x_front - 0.01f, -0.42f, (z_grille_lo + z_grille_hi) * 0.5f - 0.012f},
                     {x_front + 0.022f, 0.42f, (z_grille_lo + z_grille_hi) * 0.5f + 0.012f}, pm_alloy);

    // Dual swept-back glowing LED headlights (kEmissiveHeadlight = 9)
    for (float sy : {-1.0f, 1.0f}) {
        const float y_in = sy * 0.46f;
        const float y_out = sy * (is_suv ? 0.84f : 0.79f);
        // Dark headlight bezel housing
        AppendWorldUvBox(g, {x_front - 0.16f, std::min(y_in, y_out), z_hl_lo - 0.015f},
                         {x_front - 0.01f, std::max(y_in, y_out), z_hl_hi + 0.015f}, pm_interior);
        // Emissive LED front lens (angled smoothly around corner)
        AppendOrientedQuad(g,
            {x_front + 0.005f, y_in, z_hl_lo},
            {x_front - 0.09f,  y_out, z_hl_lo + 0.015f},
            {x_front - 0.09f,  y_out, z_hl_hi + 0.015f},
            {x_front + 0.005f, y_in, z_hl_hi},
            {0.92f, sy * 0.38f, 0.08f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_headlight);
        // Lower LED DRL accent bar
        AppendOrientedQuad(g,
            {x_front + 0.008f, sy * 0.50f, z_grille_lo + 0.02f},
            {x_front - 0.05f,  sy * 0.74f, z_grille_lo + 0.02f},
            {x_front - 0.05f,  sy * 0.74f, z_grille_lo + 0.065f},
            {x_front + 0.008f, sy * 0.50f, z_grille_lo + 0.065f},
            {0.95f, sy * 0.30f, 0.0f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_headlight);
    }

    // Wide horizontal wraparound LED taillight bars (kEmissiveTaillight = 10)
    // Positioned strictly proud of the rear cap & sculpted rear fenders so the full wide
    // horizontal bar and side fender return remain cleanly exposed with zero body clipping.
    struct TailNode {
        float x;
        float y_abs;
        float z_lo;
        float z_hi;
    };
    const std::array<TailNode, 4> tl_nodes = is_suv
        ? std::array<TailNode, 4>{{
              {x_rear - 0.018f, 0.24f, 0.915f, 1.015f},  // Inner tailgate horizontal bar
              {x_rear - 0.015f, 0.870f, 0.905f, 1.025f}, // Outer rear corner (63 cm wide rear lens!)
              {x_rear + 0.120f, 0.985f, 0.910f, 1.030f}, // Corner wrap onto rear quarter
              {x_rear + 0.380f, 0.992f, 0.940f, 1.030f}, // Tapered side fender wraparound blade
          }}
        : std::array<TailNode, 4>{{
              {x_rear - 0.018f, 0.24f, 0.745f, 0.830f},  // Inner trunk horizontal bar
              {x_rear - 0.015f, 0.750f, 0.735f, 0.840f}, // Outer rear corner (51 cm wide rear lens!)
              {x_rear + 0.085f, 0.905f, 0.740f, 0.845f}, // Corner wrap onto rear quarter
              {x_rear + 0.320f, 0.938f, 0.772f, 0.845f}, // Tapered side fender wraparound blade
          }};
    const float z_tl_lo = tl_nodes[0].z_lo;
    const float z_tl_hi = tl_nodes[0].z_hi;

    // Slim smoked horizontal trunk trim bridge + subtle chrome center bar connecting left/right lamps
    AppendWorldUvBox(g, {x_rear - 0.014f, -0.24f, z_tl_lo + 0.012f},
                     {x_rear + 0.020f,  0.24f, z_tl_hi - 0.012f}, pm_interior);
    AppendWorldUvBox(g, {x_rear - 0.018f, -0.23f, (z_tl_lo + z_tl_hi) * 0.5f - 0.009f},
                     {x_rear - 0.008f,  0.23f, (z_tl_lo + z_tl_hi) * 0.5f + 0.009f}, pm_alloy);

    for (float sy : {-1.0f, 1.0f}) {
        // Compute outward unit normal for each of the 3 taillight segments
        const std::array<Vec3f, 3> seg_n = {{
            Vec3f{-0.995f, sy * 0.08f, 0.04f}.Normalized(),
            Vec3f{-0.68f,  sy * 0.73f, 0.05f}.Normalized(),
            Vec3f{-0.16f,  sy * 0.98f, 0.06f}.Normalized(),
        }};

        for (size_t seg = 0; seg < 3; ++seg) {
            const auto& a = tl_nodes[seg];
            const auto& b = tl_nodes[seg + 1];
            const Vec3f n = seg_n[seg];
            const float pad_z = 0.014f;
            const Vec3f inset = -n * 0.032f;  // Anchor dark housing cleanly into car body

            // 1) Dark smoked taillight housing bezel framing top, bottom & recessed backing
            Vec3f ha0{a.x - n.x * 0.005f, sy * a.y_abs - n.y * 0.005f, a.z_lo - pad_z};
            Vec3f ha1{a.x - n.x * 0.005f, sy * a.y_abs - n.y * 0.005f, a.z_hi + pad_z};
            Vec3f hb0{b.x - n.x * 0.005f, sy * b.y_abs - n.y * 0.005f, b.z_lo - pad_z};
            Vec3f hb1{b.x - n.x * 0.005f, sy * b.y_abs - n.y * 0.005f, b.z_hi + pad_z};

            // Bezel face behind lens
            AppendOrientedQuad(g, ha0, hb0, hb1, ha1, n, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_interior);
            // Bezel top & bottom returns back into body skin
            AppendOrientedQuad(g, ha1, hb1, hb1 + inset, ha1 + inset,
                               {0.0f, 0.0f, 1.0f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_interior);
            AppendOrientedQuad(g, ha0 + inset, hb0 + inset, hb0, ha0,
                               {0.0f, 0.0f, -1.0f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_interior);

            // 2) Proud glowing horizontal LED taillight lens bar
            Vec3f la0{a.x, sy * a.y_abs, a.z_lo};
            Vec3f la1{a.x, sy * a.y_abs, a.z_hi};
            Vec3f lb0{b.x, sy * b.y_abs, b.z_lo};
            Vec3f lb1{b.x, sy * b.y_abs, b.z_hi};
            AppendOrientedQuad(g, la0, lb0, lb1, la1, n, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_taillight);

            // End caps on inner trunk edge (seg 0) and outer fender tip (seg 2)
            if (seg == 0) {
                AppendOrientedQuad(g, ha0, ha0 + inset, ha1 + inset, ha1,
                                   {0.0f, -sy, 0.0f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_interior);
            }
            if (seg == 2) {
                AppendOrientedQuad(g, hb0, hb1, hb1 + inset, hb0 + inset,
                                   {1.0f, 0.0f, 0.0f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_interior);
            }
        }
    }

    // Slim central high-mounted third brake light (CHMSL) tucked flush at top of rear window
    {
        const float chmsl_z_top = roof_z_at(x_rw_top, 0.0f) - 0.010f;
        const float chmsl_z_bot = chmsl_z_top - 0.026f;
        const float chmsl_x = x_rw_top - 0.008f;
        // Slim dark bezel housing strictly under the roof trailing edge
        AppendWorldUvBox(g, {chmsl_x + 0.002f, -0.23f, chmsl_z_bot - 0.006f},
                         {chmsl_x + 0.036f,  0.23f, chmsl_z_top + 0.004f}, pm_interior);
        // Emissive red LED CHMSL bar
        AppendOrientedQuad(g,
            {chmsl_x, -0.21f, chmsl_z_bot},
            {chmsl_x,  0.21f, chmsl_z_bot},
            {chmsl_x + 0.006f,  0.21f, chmsl_z_top},
            {chmsl_x + 0.006f, -0.21f, chmsl_z_top},
            {-0.95f, 0.0f, 0.30f}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_taillight);
    }

    // Side wing mirrors on stalks (painted housing cap + dark stalk + chrome mirror glass)
    for (float sy : {-1.0f, 1.0f}) {
        const float mx = is_suv ? 0.62f : 0.68f;
        const float mz = z_belt_cab + 0.02f;
        const float my0 = sy * (y_cab_bot - 0.01f);
        const float my1 = sy * (y_cab_bot + 0.16f);
        // Stalk
        AppendWorldUvBox(g, {mx - 0.04f, std::min(my0, sy * (y_cab_bot + 0.06f)), mz - 0.03f},
                         {mx + 0.05f, std::max(my0, sy * (y_cab_bot + 0.06f)), mz + 0.03f}, pm_interior);
        // Painted mirror shell
        AppendWorldUvBox(g, {mx - 0.07f, std::min(sy * (y_cab_bot + 0.04f), my1), mz + 0.01f},
                         {mx + 0.07f, std::max(sy * (y_cab_bot + 0.04f), my1), mz + 0.12f}, pm_paint);
        // Rear-facing reflective mirror face
        AppendOrientedQuad(g,
            {mx - 0.073f, sy * (y_cab_bot + 0.05f), mz + 0.02f},
            {mx - 0.073f, sy * (y_cab_bot + 0.15f), mz + 0.02f},
            {mx - 0.073f, sy * (y_cab_bot + 0.15f), mz + 0.11f},
            {mx - 0.073f, sy * (y_cab_bot + 0.05f), mz + 0.11f},
            {-1, 0, 0}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_alloy);
    }

    // Clean dual circular chrome exhaust tips protruding from rear diffuser
    {
        const float ex_z = stations.front().z_bot - 0.005f;
        const float ex_y_off = is_suv ? 0.56f : 0.50f;
        const float ex_r = is_suv ? 0.052f : 0.046f;
        const float ex_bore_r = ex_r * 0.76f;
        constexpr int kExSegs = 12;
        for (float sy : {-1.0f, 1.0f}) {
            const float ey = sy * ex_y_off;
            // Brushed-chrome outer tailpipe barrel
            AppendTaperedTube(g,
                              {{x_rear + 0.10f, ey, ex_z}, {x_rear - 0.045f, ey, ex_z}},
                              {ex_r, ex_r}, kExSegs, pm_alloy, true, 1.0f);
            // Dark hollow exhaust bore disc on rear exit face
            std::vector<Vec3f> bore_ring;
            bore_ring.reserve(kExSegs);
            for (int k = 0; k < kExSegs; ++k) {
                float a = 2.0f * kPiF * static_cast<float>(k) / static_cast<float>(kExSegs);
                bore_ring.push_back({x_rear - 0.047f, ey + ex_bore_r * std::cos(a), ex_z + ex_bore_r * std::sin(a)});
            }
            AppendRingCap(g, bore_ring, {-1.0f, 0.0f, 0.0f}, pm_interior);
        }
    }

    // Front license plate & clean recessed rear license plate bay (kSignReflective = 22)
    AppendOrientedQuad(g,
        {x_front + 0.025f, -0.26f, z_grille_lo + 0.03f},
        {x_front + 0.025f,  0.26f, z_grille_lo + 0.03f},
        {x_front + 0.025f,  0.26f, z_grille_lo + 0.15f},
        {x_front + 0.025f, -0.26f, z_grille_lo + 0.15f},
        {1, 0, 0}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_plate);

    {
        const float lp_z_hi = z_tl_lo - 0.055f;
        const float lp_z_lo = lp_z_hi - 0.125f;
        // Dark framed license plate bay pocket + slim chrome trunk brow accent
        AppendWorldUvBox(g, {x_rear - 0.012f, -0.31f, lp_z_lo - 0.024f},
                         {x_rear + 0.018f,  0.31f, lp_z_hi + 0.024f}, pm_interior);
        AppendWorldUvBox(g, {x_rear - 0.022f, -0.28f, lp_z_hi + 0.014f},
                         {x_rear - 0.008f,  0.28f, lp_z_hi + 0.032f}, pm_alloy);
        // Reflective rear license plate seated cleanly inside the framed bay
        AppendOrientedQuad(g,
            {x_rear - 0.017f,  0.26f, lp_z_lo},
            {x_rear - 0.017f, -0.26f, lp_z_lo},
            {x_rear - 0.017f, -0.26f, lp_z_hi},
            {x_rear - 0.017f,  0.26f, lp_z_hi},
            {-1, 0, 0}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_plate);
    }

    // 4) Four detailed wheels (rounded tires touching z = 0.0 + recessed 5-spoke brushed alloy rims)
    const std::array<std::pair<Vec3f, float>, 4> wheels = {{
        {{front_axle_x,  track_half, wheel_r},  1.0f},
        {{front_axle_x, -track_half, wheel_r}, -1.0f},
        {{rear_axle_x,   track_half, wheel_r},  1.0f},
        {{rear_axle_x,  -track_half, wheel_r}, -1.0f},
    }};
    for (const auto& [wc, side] : wheels) {
        AppendDetailedWheelY(g, wc, wheel_r, wheel_w, side, 22, pm_tire, pm_alloy, pm_interior);
    }

    g.RecomputeBounds();
    return g;
}

// Deterministic pseudo-random helper for procedural trees.
float LcgUnitFloat(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>((state >> 8) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

// Append a 3-frond crossed & V-ruffled diamond leaf-cluster tuft (12 triangles).
// Each frond has a pointed organic leaf-spray silhouette and blended radial-crown +
// local-tilt vertex normals so sunlight catches individual foliage tufts and filters
// through air gaps between clusters to cast dappled leafy shadows.
void AppendLeafFrondCluster(MeshGeometry& geom,
                            const Vec3f& center,
                            float cluster_size,
                            const Vec3f& radial_crown_n,
                            uint32_t& rng,
                            const PrimitiveMapping& mapping) {
    Vec3f crown_n = radial_crown_n.Normalized();
    if (crown_n.LengthSq() < 0.5f) crown_n = {0.0f, 0.0f, 1.0f};

    const float base_az = LcgUnitFloat(rng) * 2.0f * kPiF;
    constexpr int kFronds = 3;

    for (int f = 0; f < kFronds; ++f) {
        const float az = base_az + (2.0f * kPiF / static_cast<float>(kFronds)) * static_cast<float>(f) +
                         (LcgUnitFloat(rng) - 0.5f) * 0.48f;
        // Mix flatter canopy fronds (catching overhead sun) and steeper side fronds (rich side silhouette)
        const float pitch = (f == 0)
            ? (0.12f + 0.36f * LcgUnitFloat(rng))
            : (0.42f + 0.62f * LcgUnitFloat(rng));
        const float roll = (LcgUnitFloat(rng) - 0.5f) * 0.65f;

        const float len = cluster_size * (0.88f + 0.24f * LcgUnitFloat(rng));
        const float wid = len * (0.56f + 0.22f * LcgUnitFloat(rng));

        // Build local orthonormal frond basis (fwd, right, up)
        const float ca = std::cos(az), sa = std::sin(az);
        const float cp = std::cos(pitch), sp = std::sin(pitch);
        Vec3f fwd{ca * cp, sa * cp, sp};
        Vec3f world_ref = (std::abs(fwd.z) < 0.92f) ? Vec3f{0.0f, 0.0f, 1.0f} : Vec3f{1.0f, 0.0f, 0.0f};
        Vec3f right0 = fwd.Cross(world_ref).Normalized();
        Vec3f up0 = right0.Cross(fwd).Normalized();

        const float cr = std::cos(roll), sr = std::sin(roll);
        Vec3f right = (right0 * cr + up0 * sr).Normalized();
        Vec3f up = (up0 * cr - right0 * sr).Normalized();

        // Slight organic stem offset so the 3 fronds layer naturally instead of forming a rigid cross
        Vec3f c = center + Vec3f{
            (LcgUnitFloat(rng) - 0.5f) * cluster_size * 0.22f,
            (LcgUnitFloat(rng) - 0.5f) * cluster_size * 0.22f,
            (LcgUnitFloat(rng) - 0.5f) * cluster_size * 0.16f,
        };

        // 5-vertex V-ruffled organic diamond leaf-spray frond (base, midrib, tip, left/right wings)
        const Vec3f p_base  = c - fwd * (0.46f * len);
        const Vec3f p_mid   = c + fwd * (0.04f * len) - up * (0.035f * wid);
        const Vec3f p_tip   = c + fwd * (0.54f * len) - up * (0.10f * len);
        const Vec3f p_left  = c - right * (0.48f * wid) + up * (0.11f * wid);
        const Vec3f p_right = c + right * (0.48f * wid) + up * (0.11f * wid);

        // Blend radial crown normal + local frond normal + subtle per-vertex ruffle tilt
        Vec3f local_n = (up.Dot(crown_n) >= 0.0f) ? up : -up;
        auto blend_n = [&](const Vec3f& tilt) -> Vec3f {
            Vec3f n = (crown_n * 0.44f + local_n * 0.46f + tilt * 0.22f).Normalized();
            return (n.LengthSq() > 0.5f) ? n : crown_n;
        };

        const uint32_t base = static_cast<uint32_t>(geom.vertices.size());
        geom.vertices.push_back({p_base,  blend_n(-fwd * 0.6f),  {0.50f, 0.00f}});
        geom.vertices.push_back({p_mid,   blend_n(local_n * 0.3f), {0.50f, 0.48f}});
        geom.vertices.push_back({p_tip,   blend_n(fwd * 0.7f),   {0.50f, 1.00f}});
        geom.vertices.push_back({p_left,  blend_n(-right),       {0.00f, 0.46f}});
        geom.vertices.push_back({p_right, blend_n(right),        {1.00f, 0.46f}});

        // 4 triangles forming a ruffled organic diamond frond
        const std::array<std::array<uint32_t, 3>, 4> frond_tris = {{
            {0, 4, 1},
            {0, 1, 3},
            {1, 4, 2},
            {1, 2, 3},
        }};
        for (const auto& ft : frond_tris) {
            uint32_t i0 = base + ft[0];
            uint32_t i1 = base + ft[1];
            uint32_t i2 = base + ft[2];
            Vec3f cn = (geom.vertices[i1].position - geom.vertices[i0].position)
                           .Cross(geom.vertices[i2].position - geom.vertices[i0].position);
            if (cn.Length() <= 1e-8f) continue;
            if (cn.Dot(local_n) < 0.0f) std::swap(i1, i2);
            geom.indices.push_back(i0);
            geom.indices.push_back(i1);
            geom.indices.push_back(i2);
            geom.primitive_mappings.push_back(mapping);
        }
    }
}

// Helper for a 3-lens vertical traffic signal head facing -X (toward approaching +X traffic).
void AppendTrafficSignalHead(MeshGeometry& geom,
                             const Vec3f& center,
                             bool green_on,
                             const PrimitiveMapping& pm_metal,
                             const PrimitiveMapping& pm_glass_off,
                             const PrimitiveMapping& pm_green,
                             const PrimitiveMapping& pm_red) {
    const float hw = 0.21f;   // Y half-width
    const float hd = 0.16f;   // X half-depth
    const float hh = 0.52f;   // Z half-height

    // Outer dark housing + backplate trim
    AppendWorldUvBox(geom, {center.x - hd, center.y - hw, center.z - hh},
                     {center.x + hd, center.y + hw, center.z + hh}, pm_metal);
    AppendWorldUvBox(geom, {center.x + hd * 0.4f, center.y - hw - 0.08f, center.z - hh - 0.08f},
                     {center.x + hd + 0.02f, center.y + hw + 0.08f, center.z + hh + 0.08f}, pm_metal);

    // 3 lenses stacked vertically: top = red, middle = amber/off, bottom = green
    const std::array<float, 3> lens_z = {center.z + 0.30f, center.z, center.z - 0.30f};
    const std::array<PrimitiveMapping, 3> lens_pm = {
        green_on ? pm_glass_off : pm_red,
        pm_glass_off,
        green_on ? pm_green : pm_glass_off,
    };

    const float lens_r = 0.115f;
    const float visor_r = 0.135f;
    const float visor_len = 0.20f;
    const float lens_x = center.x - hd - 0.008f;
    constexpr int kSegs = 12;

    for (size_t li = 0; li < 3; ++li) {
        const Vec3f lc{lens_x, center.y, lens_z[li]};
        const Vec3f face_n{-1.0f, 0.0f, 0.0f};
        const uint32_t c_idx = static_cast<uint32_t>(geom.vertices.size());
        geom.vertices.push_back({lc, face_n, {0.5f, 0.5f}});
        for (int k = 0; k < kSegs; ++k) {
            float a = 2.0f * kPiF * static_cast<float>(k) / static_cast<float>(kSegs);
            geom.vertices.push_back({
                {lens_x, center.y + lens_r * std::cos(a), lens_z[li] + lens_r * std::sin(a)},
                face_n,
                {0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a)},
            });
        }
        for (int k = 0; k < kSegs; ++k) {
            uint32_t i1 = c_idx + 1 + static_cast<uint32_t>(k);
            uint32_t i2 = c_idx + 1 + static_cast<uint32_t>((k + 1) % kSegs);
            Vec3f cn = (geom.vertices[i1].position - lc).Cross(geom.vertices[i2].position - lc);
            if (cn.Dot(face_n) < 0.0f) std::swap(i1, i2);
            geom.indices.push_back(c_idx);
            geom.indices.push_back(i1);
            geom.indices.push_back(i2);
            geom.primitive_mappings.push_back(lens_pm[li]);
        }

        // Upper half-cylinder sun visor hood protruding along -X
        constexpr int kVisorSegs = 6;
        for (int k = 0; k < kVisorSegs; ++k) {
            float a0 = -0.15f * kPiF + (1.30f * kPiF) * static_cast<float>(k) / static_cast<float>(kVisorSegs);
            float a1 = -0.15f * kPiF + (1.30f * kPiF) * static_cast<float>(k + 1) / static_cast<float>(kVisorSegs);
            float c0 = std::cos(a0), s0 = std::sin(a0);
            float c1 = std::cos(a1), s1 = std::sin(a1);
            Vec3f out_n = Vec3f{0.0f, c0 + c1, s0 + s1}.Normalized();
            float len_top = visor_len * (0.45f + 0.55f * std::max(0.0f, s0));
            float len_top1 = visor_len * (0.45f + 0.55f * std::max(0.0f, s1));
            Vec3f p0{center.x - hd, center.y + visor_r * c0, lens_z[li] + visor_r * s0};
            Vec3f p1{center.x - hd, center.y + visor_r * c1, lens_z[li] + visor_r * s1};
            Vec3f p2{center.x - hd - len_top1, center.y + visor_r * c1, lens_z[li] + visor_r * s1};
            Vec3f p3{center.x - hd - len_top,  center.y + visor_r * c0, lens_z[li] + visor_r * s0};
            AppendOrientedQuad(geom, p0, p1, p2, p3, out_n, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_metal);
        }
    }
}

}  // namespace

MeshAsset MeshAssetLibrary::BuildDetailedSedanMesh(uint32_t body_paint_mat_id) {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kDetailedSedan;
    asset.asset_id = "builtin/detailed_sedan";
    asset.category = AssetCategory::kSedan;

    MeshGeometry lod0 = BuildSculptedVehicleGeometry(false, body_paint_mat_id);

    const PrimitiveMapping pm_body{1, body_paint_mat_id, SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_glass{2, ToMaterialId(PhotorealMaterialSlot::kCarGlass), SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_plate{8, ToMaterialId(PhotorealMaterialSlot::kSignReflective), SemanticClassId::kVehicle, 0, 0};

    MeshGeometry col;
    AppendWorldUvBox(col, {-2.28f, -0.95f, 0.0f}, {2.32f, 0.95f, 1.45f}, pm_body);
    col.RecomputeBounds();

    MeshGeometry rng;
    AppendWorldUvBox(rng, {-2.28f, -0.95f, 0.22f}, {2.32f, 0.95f, 0.96f}, pm_body);
    AppendWorldUvBox(rng, {-1.40f, -0.78f, 0.96f}, {0.95f, 0.78f, 1.45f}, pm_glass);
    AppendOrientedQuad(rng, {-2.29f, 0.26f, 0.56f}, {-2.29f, -0.26f, 0.56f},
                       {-2.29f, -0.26f, 0.68f}, {-2.29f, 0.26f, 0.68f},
                       {-1, 0, 0}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_plate);
    rng.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, std::move(lod0)});
    asset.collision_proxy = std::move(col);
    asset.ranging_proxy = std::move(rng);
    return asset;
}

MeshAsset MeshAssetLibrary::BuildDetailedSuvMesh(uint32_t body_paint_mat_id) {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kDetailedSuv;
    asset.asset_id = "builtin/detailed_suv";
    asset.category = AssetCategory::kSuv;

    MeshGeometry lod0 = BuildSculptedVehicleGeometry(true, body_paint_mat_id);

    const PrimitiveMapping pm_body{1, body_paint_mat_id, SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_glass{2, ToMaterialId(PhotorealMaterialSlot::kCarGlass), SemanticClassId::kVehicle, 0, 0};
    const PrimitiveMapping pm_plate{8, ToMaterialId(PhotorealMaterialSlot::kSignReflective), SemanticClassId::kVehicle, 0, 0};

    MeshGeometry col;
    AppendWorldUvBox(col, {-2.38f, -1.00f, 0.0f}, {2.42f, 1.00f, 1.76f}, pm_body);
    col.RecomputeBounds();

    MeshGeometry rng;
    AppendWorldUvBox(rng, {-2.38f, -1.00f, 0.28f}, {2.42f, 1.00f, 1.12f}, pm_body);
    AppendWorldUvBox(rng, {-2.18f, -0.86f, 1.12f}, {0.88f, 0.86f, 1.76f}, pm_glass);
    AppendOrientedQuad(rng, {-2.39f, 0.26f, 0.72f}, {-2.39f, -0.26f, 0.72f},
                       {-2.39f, -0.26f, 0.84f}, {-2.39f, 0.26f, 0.84f},
                       {-1, 0, 0}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_plate);
    rng.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, std::move(lod0)});
    asset.collision_proxy = std::move(col);
    asset.ranging_proxy = std::move(rng);
    return asset;
}

MeshAsset MeshAssetLibrary::BuildDetailedUrbanRoadSegmentMesh(float length_m,
                                                              float road_width_m,
                                                              float sidewalk_width_m) {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kDetailedUrbanRoad;
    asset.asset_id = "builtin/detailed_urban_road";
    asset.category = AssetCategory::kRoadSegment;

    length_m = std::max(10.0f, length_m);
    road_width_m = std::max(4.0f, road_width_m);
    sidewalk_width_m = std::max(1.0f, sidewalk_width_m);

    const float x_min = -length_m * 0.5f;
    const float x_max = length_m * 0.5f;
    const float half_road = road_width_m * 0.5f;
    const float curb_w = 0.24f;
    const float curb_h = 0.16f;
    const float curb_bevel = 0.04f;
    const float sw_outer = half_road + sidewalk_width_m;
    const float skirt_outer = std::max(180.0f, sw_outer + 150.0f);

    // Physical tile scales matching 2K CC0 photogrammetry textures (Asphalt020L = 4.6 m).
    constexpr float kAsphaltTileM = 4.6f;
    constexpr float kConcreteTileM = 3.0f;
    constexpr float kGroundTileM = 8.0f;

    MeshGeometry g;
    g.has_vertex_color = true;

    // 1) 4-lane smooth asphalt road surface (z = 0, world-meter UVs tiled at 4.6 m).
    //    4 lateral strips per lane place vertices directly on twin tire ruts (±0.25 * lane_w)
    //    and center oil strip (0.0) while keeping total road-segment triangles (468) <= 500 budget.
    constexpr int kLanes = 4;
    constexpr int kLaneSubdivs = 4;
    constexpr int kRoadSlices = 9;
    const float lane_w = road_width_m / static_cast<float>(kLanes);
    const float sub_w = lane_w / static_cast<float>(kLaneSubdivs);
    const float slice_dx = length_m / static_cast<float>(kRoadSlices);

    auto compute_road_vertex_color = [&](float x, float y, int lane_idx) -> Vec4f {
        const float lane_cy = -half_road + (static_cast<float>(lane_idx) + 0.5f) * lane_w;
        const float dy_lane = y - lane_cy;

        // R: multi-frequency asphalt age / aggregate variation [0, 1]
        const float f1 = 0.5f + 0.5f * std::sin(x * 0.055f + y * 0.23f + 0.4f);
        const float f2 = 0.5f + 0.5f * std::cos(x * 0.17f - y * 0.41f + 1.1f);
        const float f3 = 0.5f + 0.5f * std::sin((x * 0.31f + y * 0.73f) * 1.3f);
        const float r_ch = std::clamp(0.45f * f1 + 0.35f * f2 + 0.20f * f3, 0.0f, 1.0f);

        // G: twin tire-rut + center oil wear [0, 1]
        const float rut_offset = 0.25f * lane_w;
        const float rut_sigma = 0.11f * lane_w;
        const float d_rut = std::abs(std::abs(dy_lane) - rut_offset) / rut_sigma;
        const float tire_rut = std::exp(-0.5f * d_rut * d_rut);
        const float oil_sigma = 0.13f * lane_w;
        const float d_oil = dy_lane / oil_sigma;
        const float center_oil = 0.55f * std::exp(-0.5f * d_oil * d_oil);
        const float wear_mod = 0.80f + 0.20f * std::sin(x * 0.09f + static_cast<float>(lane_idx) * 1.7f);
        const float g_ch = std::clamp((0.75f * tire_rut + center_oil) * wear_mod, 0.0f, 1.0f);

        // B: micro-depression moisture / puddle retention [0, 1]
        const float dip1 = 0.5f + 0.5f * std::sin(x * 0.085f + y * 0.37f + 2.3f);
        const float dip2 = 0.5f + 0.5f * std::cos(x * 0.21f + y * 0.61f - 0.7f);
        const float curb_dist = std::max(0.0f, half_road - std::abs(y));
        const float gutter_wet = std::exp(-curb_dist * 1.4f);
        const float b_ch =
            std::clamp(0.45f * dip1 * dip2 + 0.35f * tire_rut * dip1 + 0.40f * gutter_wet, 0.0f, 1.0f);

        // A: curb grime / repair-patch / paint wear [0, 1]
        const float curb_grime = std::exp(-curb_dist * 1.1f);
        const float patch_wave = std::sin(x * 0.13f + 0.8f) * std::cos(y * 0.45f - 0.3f);
        const float repair_patch = std::clamp((patch_wave - 0.35f) * 1.8f, 0.0f, 1.0f);
        const float a_ch = std::clamp(0.65f * curb_grime + 0.45f * repair_patch, 0.0f, 1.0f);

        return {r_ch, g_ch, b_ch, a_ch};
    };

    for (int i = 0; i < kRoadSlices; ++i) {
        const float x0 = x_min + static_cast<float>(i) * slice_dx;
        const float x1 = x0 + slice_dx;
        for (int l = 0; l < kLanes; ++l) {
            const float lane_y0 = -half_road + static_cast<float>(l) * lane_w;
            PrimitiveMapping pm;
            pm.part_id = static_cast<uint32_t>(l + 1);
            pm.material_id = ToMaterialId(PhotorealMaterialSlot::kAsphalt);
            pm.semantic_class_id = SemanticClassId::kRoad;
            pm.source_road_id = 1;
            pm.source_lane_id = (l < 2) ? (l - 2) : (l - 1);
            for (int s = 0; s < kLaneSubdivs; ++s) {
                const float y0 = lane_y0 + static_cast<float>(s) * sub_w;
                const float y1 = y0 + sub_w;
                const size_t v_start = g.vertices.size();
                AppendOrientedQuad(g,
                    {x0, y0, 0.0f}, {x1, y0, 0.0f}, {x1, y1, 0.0f}, {x0, y1, 0.0f},
                    {0, 0, 1},
                    {x0 / kAsphaltTileM, y0 / kAsphaltTileM},
                    {x1 / kAsphaltTileM, y0 / kAsphaltTileM},
                    {x1 / kAsphaltTileM, y1 / kAsphaltTileM},
                    {x0 / kAsphaltTileM, y1 / kAsphaltTileM},
                    pm);
                for (size_t vi = v_start; vi < g.vertices.size(); ++vi) {
                    const Vec3f& vp = g.vertices[vi].position;
                    g.vertices[vi].color = compute_road_vertex_color(vp.x, vp.y, l);
                }
            }
        }
    }

    // 2) Reflective lane markings (double center line + dashed lane dividers + solid edge lines)
    const PrimitiveMapping pm_mark_center{10, ToMaterialId(PhotorealMaterialSlot::kEmissiveYellow), SemanticClassId::kLaneMarking, 1, 0};
    const PrimitiveMapping pm_mark_white{11, ToMaterialId(PhotorealMaterialSlot::kSignReflective), SemanticClassId::kLaneMarking, 1, 0};
    const size_t mark_v_start = g.vertices.size();

    // Double yellow center strips (z = 0.004 m)
    for (float cy : {-0.11f, 0.11f}) {
        for (int i = 0; i < 4; ++i) {
            float x0 = x_min + static_cast<float>(i) * (length_m * 0.25f);
            float x1 = x0 + length_m * 0.25f;
            AppendOrientedQuad(g,
                {x0, cy - 0.055f, 0.004f}, {x1, cy - 0.055f, 0.004f},
                {x1, cy + 0.055f, 0.004f}, {x0, cy + 0.055f, 0.004f},
                {0, 0, 1}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_mark_center);
        }
    }
    // Dashed white lane dividers at y = ±lane_w (16 dashes per side -> 64 tris)
    constexpr int kDashes = 16;
    const float dash_period = length_m / static_cast<float>(kDashes);
    const float dash_len = dash_period * 0.42f;
    for (float sy : {-1.0f, 1.0f}) {
        const float ly = sy * lane_w;
        for (int d = 0; d < kDashes; ++d) {
            float x0 = x_min + static_cast<float>(d) * dash_period + dash_period * 0.15f;
            float x1 = std::min(x_max, x0 + dash_len);
            AppendOrientedQuad(g,
                {x0, ly - 0.06f, 0.004f}, {x1, ly - 0.06f, 0.004f},
                {x1, ly + 0.06f, 0.004f}, {x0, ly + 0.06f, 0.004f},
                {0, 0, 1}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_mark_white);
        }
        // Solid white edge line near curb
        const float ey = sy * (half_road - 0.20f);
        AppendOrientedQuad(g,
            {x_min, ey - 0.06f, 0.004f}, {x_max, ey - 0.06f, 0.004f},
            {x_max, ey + 0.06f, 0.004f}, {x_min, ey + 0.06f, 0.004f},
            {0, 0, 1}, {0, 0}, {length_m * 0.2f, 0}, {length_m * 0.2f, 1}, {0, 1}, pm_mark_white);
    }
    for (size_t vi = mark_v_start; vi < g.vertices.size(); ++vi) {
        const Vec3f& vp = g.vertices[vi].position;
        const float paint_wear =
            std::clamp(0.30f + 0.35f * (0.5f + 0.5f * std::sin(vp.x * 0.19f + vp.y * 0.53f)),
                       0.0f, 1.0f);
        g.vertices[vi].color = {0.5f, 0.2f, 0.15f, paint_wear};
    }

    // 3) Raised granite/concrete curbs with beveled curb faces (z = 0..0.16 m) + tiled sidewalks
    const PrimitiveMapping pm_curb{12, ToMaterialId(PhotorealMaterialSlot::kConcrete), SemanticClassId::kCurb, 1, 0};
    const PrimitiveMapping pm_sidewalk{13, ToMaterialId(PhotorealMaterialSlot::kConcrete), SemanticClassId::kCurb, 1, 0};
    const PrimitiveMapping pm_skirt{14, ToMaterialId(PhotorealMaterialSlot::kUrbanGround), SemanticClassId::kUnknown, 1, 0};

    constexpr int kCurbSlices = 5;
    const float curb_dx = length_m / static_cast<float>(kCurbSlices);
    for (float sy : {-1.0f, 1.0f}) {
        const float y_face = sy * half_road;
        const float y_bevel = sy * (half_road + curb_bevel);
        const float y_curb_back = sy * (half_road + curb_w);
        const float y_sw_end = sy * sw_outer;
        const float y_skirt_end = sy * skirt_outer;
        const Vec3f roadward_n{0.0f, -sy, 0.0f};
        const Vec3f bevel_n = Vec3f{0.0f, -sy, 1.0f}.Normalized();

        for (int i = 0; i < kCurbSlices; ++i) {
            const float x0 = x_min + static_cast<float>(i) * curb_dx;
            const float x1 = x0 + curb_dx;
            // Vertical lower curb riser (z = 0..0.12)
            AppendOrientedQuad(g,
                {x0, y_face, 0.0f}, {x1, y_face, 0.0f},
                {x1, y_face, curb_h - curb_bevel}, {x0, y_face, curb_h - curb_bevel},
                roadward_n,
                {x0 / kConcreteTileM, 0.0f}, {x1 / kConcreteTileM, 0.0f},
                {x1 / kConcreteTileM, 0.1f}, {x0 / kConcreteTileM, 0.1f}, pm_curb);
            // 45-degree beveled curb chamfer (z = 0.12..0.16)
            AppendOrientedQuad(g,
                {x0, y_face, curb_h - curb_bevel}, {x1, y_face, curb_h - curb_bevel},
                {x1, y_bevel, curb_h}, {x0, y_bevel, curb_h},
                bevel_n,
                {x0 / kConcreteTileM, 0.1f}, {x1 / kConcreteTileM, 0.1f},
                {x1 / kConcreteTileM, 0.15f}, {x0 / kConcreteTileM, 0.15f}, pm_curb);
            // Top of granite curbstone
            AppendOrientedQuad(g,
                {x0, y_bevel, curb_h}, {x1, y_bevel, curb_h},
                {x1, y_curb_back, curb_h}, {x0, y_curb_back, curb_h},
                {0, 0, 1},
                {x0 / kConcreteTileM, y_bevel / kConcreteTileM},
                {x1 / kConcreteTileM, y_bevel / kConcreteTileM},
                {x1 / kConcreteTileM, y_curb_back / kConcreteTileM},
                {x0 / kConcreteTileM, y_curb_back / kConcreteTileM}, pm_curb);
            // Tiled concrete sidewalk (y = ±(half_road + curb_w) .. ±sw_outer)
            AppendOrientedQuad(g,
                {x0, y_curb_back, curb_h}, {x1, y_curb_back, curb_h},
                {x1, y_sw_end, curb_h}, {x0, y_sw_end, curb_h},
                {0, 0, 1},
                {x0 / kConcreteTileM, y_curb_back / kConcreteTileM},
                {x1 / kConcreteTileM, y_curb_back / kConcreteTileM},
                {x1 / kConcreteTileM, y_sw_end / kConcreteTileM},
                {x0 / kConcreteTileM, y_sw_end / kConcreteTileM}, pm_sidewalk);
        }

        // Wide extended urban ground / plaza skirts (y = ±sw_outer .. ±180 m) so horizon never exposes void!
        for (int i = 0; i < 4; ++i) {
            const float x0 = x_min + static_cast<float>(i) * (length_m * 0.25f);
            const float x1 = x0 + length_m * 0.25f;
            AppendOrientedQuad(g,
                {x0, y_sw_end, curb_h - 0.01f}, {x1, y_sw_end, curb_h - 0.01f},
                {x1, y_skirt_end, curb_h - 0.01f}, {x0, y_skirt_end, curb_h - 0.01f},
                {0, 0, 1},
                {x0 / kGroundTileM, y_sw_end / kGroundTileM},
                {x1 / kGroundTileM, y_sw_end / kGroundTileM},
                {x1 / kGroundTileM, y_skirt_end / kGroundTileM},
                {x0 / kGroundTileM, y_skirt_end / kGroundTileM}, pm_skirt);
        }
    }

    g.RecomputeBounds();

    // Clean collision & ranging proxies
    MeshGeometry proxy;
    PrimitiveMapping proxy_road{1, ToMaterialId(PhotorealMaterialSlot::kAsphalt), SemanticClassId::kRoad, 1, 0};
    AppendOrientedQuad(proxy,
        {x_min, -half_road, 0.0f}, {x_max, -half_road, 0.0f},
        {x_max, half_road, 0.0f}, {x_min, half_road, 0.0f},
        {0, 0, 1}, {0, 0}, {length_m / kAsphaltTileM, 0},
        {length_m / kAsphaltTileM, road_width_m / kAsphaltTileM}, {0, road_width_m / kAsphaltTileM},
        proxy_road);
    for (float sy : {-1.0f, 1.0f}) {
        AppendWorldUvBox(proxy,
            {x_min, std::min(sy * half_road, sy * sw_outer), 0.0f},
            {x_max, std::max(sy * half_road, sy * sw_outer), curb_h}, pm_curb, kConcreteTileM);
    }
    proxy.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, std::move(g)});
    asset.collision_proxy = proxy;
    asset.ranging_proxy = std::move(proxy);
    return asset;
}

MeshAsset MeshAssetLibrary::BuildDetailedBuildingMesh(float width_x,
                                                      float depth_y,
                                                      float height_z,
                                                      uint32_t wall_mat_id,
                                                      uint32_t floors) {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kDetailedBuilding;
    asset.asset_id = "builtin/detailed_building";
    asset.category = AssetCategory::kBuilding;

    width_x = std::max(4.0f, width_x);
    depth_y = std::max(4.0f, depth_y);
    height_z = std::max(4.0f, height_z);
    floors = std::max<uint32_t>(1u, floors);

    const float hw = width_x * 0.5f;
    const float hd = depth_y * 0.5f;
    const float parapet_h = 0.70f;
    const float body_h = std::max(3.2f, height_z - parapet_h);
    const float ground_h = (floors > 1) ? std::clamp(body_h / static_cast<float>(floors) * 1.18f, 3.0f, body_h * 0.42f)
                                        : body_h;
    const uint32_t upper_floors = (floors > 1) ? (floors - 1u) : 0u;
    const float upper_h = (upper_floors > 0) ? ((body_h - ground_h) / static_cast<float>(upper_floors)) : 0.0f;

    const PrimitiveMapping pm_wall{1, wall_mat_id, SemanticClassId::kBuilding, 0, 0};
    const PrimitiveMapping pm_glass{2, ToMaterialId(PhotorealMaterialSlot::kBuildingGlass), SemanticClassId::kBuilding, 0, 0};
    const PrimitiveMapping pm_concrete{3, ToMaterialId(PhotorealMaterialSlot::kConcrete), SemanticClassId::kBuilding, 0, 0};
    const PrimitiveMapping pm_metal{4, ToMaterialId(PhotorealMaterialSlot::kMetalDark), SemanticClassId::kBuilding, 0, 0};
    const PrimitiveMapping pm_interior{5, ToMaterialId(PhotorealMaterialSlot::kCarInterior), SemanticClassId::kBuilding, 0, 0};

    constexpr float kWallTileM = 3.0f;
    constexpr float kConcreteTileM = 3.0f;
    const float recess = 0.24f;

    MeshGeometry g;

    // 1) Recessed inner core behind all windows (prevents any see-through & provides glass depth)
    AppendWorldUvBox(g, {-hw + recess + 0.18f, -hd + recess + 0.18f, 0.0f},
                     {hw - recess - 0.18f, hd - recess - 0.18f, body_h}, pm_interior, 4.0f, false, false);

    // Helper to build one complete architectural facade (ground storefront + upper recessed window bays)
    // along local tangent axis u in [-half_span, +half_span] at outward plane dist `face_dist`.
    auto build_facade = [&](const Vec3f& outward_n, const Vec3f& u_axis,
                            float face_dist, float span_len) {
        const float half_span = span_len * 0.5f;
        const int bays = std::clamp(static_cast<int>(std::floor(span_len / 3.2f)), 2, 10);
        const float bay_w = span_len / static_cast<float>(bays);
        const float pilaster_w = std::clamp(bay_w * 0.24f, 0.45f, 0.90f);
        const float win_w = bay_w - pilaster_w;

        auto pt = [&](float u, float out_off, float z) -> Vec3f {
            return u_axis * u + outward_n * (face_dist + out_off) + Vec3f{0.0f, 0.0f, z};
        };

        auto add_facade_quad = [&](float u0, float u1, float z0, float z1, float out_off,
                                   const PrimitiveMapping& pm, float tile_m) {
            const float inv = 1.0f / tile_m;
            AppendOrientedQuad(g,
                pt(u0, out_off, z0), pt(u1, out_off, z0),
                pt(u1, out_off, z1), pt(u0, out_off, z1),
                outward_n,
                {u0 * inv, z0 * inv}, {u1 * inv, z0 * inv},
                {u1 * inv, z1 * inv}, {u0 * inv, z1 * inv}, pm);
        };

        // Ground-floor stone plinth base (z = 0..0.42 m)
        add_facade_quad(-half_span, half_span, 0.0f, 0.42f, 0.04f, pm_concrete, kConcreteTileM);

        // Ground-floor retail storefront piers + recessed glass + aluminum mullions
        for (int b = 0; b <= bays; ++b) {
            const float u_center = -half_span + static_cast<float>(b) * bay_w;
            const float u0 = std::max(-half_span, u_center - pilaster_w * 0.5f);
            const float u1 = std::min(half_span, u_center + pilaster_w * 0.5f);
            add_facade_quad(u0, u1, 0.42f, ground_h, 0.04f, pm_concrete, kConcreteTileM);
        }
        // Ground-floor horizontal transom header
        add_facade_quad(-half_span, half_span, ground_h - 0.42f, ground_h, 0.04f, pm_concrete, kConcreteTileM);

        for (int b = 0; b < bays; ++b) {
            const float u_l = -half_span + static_cast<float>(b) * bay_w + pilaster_w * 0.5f;
            const float u_r = u_l + win_w;
            const float z_lo = 0.42f;
            const float z_hi = ground_h - 0.42f;
            // Recessed storefront glass
            add_facade_quad(u_l, u_r, z_lo, z_hi, -recess, pm_glass, 2.0f);
            // Dark aluminum mullion frame (left, right, center bar)
            const float u_mid = 0.5f * (u_l + u_r);
            add_facade_quad(u_mid - 0.04f, u_mid + 0.04f, z_lo, z_hi, -recess + 0.03f, pm_metal, 1.0f);
            add_facade_quad(u_l, u_r, z_hi - 0.55f, z_hi - 0.47f, -recess + 0.03f, pm_metal, 1.0f);
            // 3D jamb reveals (left & right vertical returns into window recess)
            AppendOrientedQuad(g, pt(u_l, 0.04f, z_lo), pt(u_l, -recess, z_lo),
                               pt(u_l, -recess, z_hi), pt(u_l, 0.04f, z_hi),
                               u_axis, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_concrete);
            AppendOrientedQuad(g, pt(u_r, -recess, z_lo), pt(u_r, 0.04f, z_lo),
                               pt(u_r, 0.04f, z_hi), pt(u_r, -recess, z_hi),
                               -u_axis, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_concrete);
            // Storefront soffit underside
            AppendOrientedQuad(g, pt(u_l, 0.04f, z_hi), pt(u_r, 0.04f, z_hi),
                               pt(u_r, -recess, z_hi), pt(u_l, -recess, z_hi),
                               {0, 0, -1}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_concrete);
            // Storefront sill top
            AppendOrientedQuad(g, pt(u_l, -recess, z_lo), pt(u_r, -recess, z_lo),
                               pt(u_r, 0.04f, z_lo), pt(u_l, 0.04f, z_lo),
                               {0, 0, 1}, {0, 0}, {1, 0}, {1, 1}, {0, 1}, pm_concrete);
        }

        // Upper-floor masonry pilasters, floor spandrels, and recessed 3D window bays
        for (uint32_t f = 0; f < upper_floors; ++f) {
            const float f_z0 = ground_h + static_cast<float>(f) * upper_h;
            const float f_z1 = f_z0 + upper_h;
            const float spandrel_lo = f_z0 + upper_h * 0.26f;
            const float spandrel_hi = f_z1 - upper_h * 0.16f;

            // Lower horizontal floor spandrel & upper lintel band
            add_facade_quad(-half_span, half_span, f_z0, spandrel_lo, 0.0f, pm_wall, kWallTileM);
            add_facade_quad(-half_span, half_span, spandrel_hi, f_z1, 0.0f, pm_wall, kWallTileM);

            // Vertical pilasters between window bays
            for (int b = 0; b <= bays; ++b) {
                const float uc = -half_span + static_cast<float>(b) * bay_w;
                const float u0 = std::max(-half_span, uc - pilaster_w * 0.5f);
                const float u1 = std::min(half_span, uc + pilaster_w * 0.5f);
                add_facade_quad(u0, u1, spandrel_lo, spandrel_hi, 0.0f, pm_wall, kWallTileM);
            }

            // Recessed 3D window bays with lintels, jambs, projecting sills, mullions, and glass
            for (int b = 0; b < bays; ++b) {
                const float u_l = -half_span + static_cast<float>(b) * bay_w + pilaster_w * 0.5f;
                const float u_r = u_l + win_w;
                const float u_mid = 0.5f * (u_l + u_r);

                // Recessed architectural glass
                add_facade_quad(u_l, u_r, spandrel_lo, spandrel_hi, -recess, pm_glass, 2.0f);
                // Dark aluminum window frame mullion
                add_facade_quad(u_mid - 0.035f, u_mid + 0.035f, spandrel_lo, spandrel_hi, -recess + 0.025f, pm_metal, 1.0f);
                // Left & right 3D masonry jambs
                AppendOrientedQuad(g, pt(u_l, 0.0f, spandrel_lo), pt(u_l, -recess, spandrel_lo),
                                   pt(u_l, -recess, spandrel_hi), pt(u_l, 0.0f, spandrel_hi),
                                   u_axis, {0, 0}, {0.1f, 0}, {0.1f, 0.6f}, {0, 0.6f}, pm_wall);
                AppendOrientedQuad(g, pt(u_r, -recess, spandrel_lo), pt(u_r, 0.0f, spandrel_lo),
                                   pt(u_r, 0.0f, spandrel_hi), pt(u_r, -recess, spandrel_hi),
                                   -u_axis, {0, 0}, {0.1f, 0}, {0.1f, 0.6f}, {0, 0.6f}, pm_wall);
                // Top lintel soffit
                AppendOrientedQuad(g, pt(u_l, 0.0f, spandrel_hi), pt(u_r, 0.0f, spandrel_hi),
                                   pt(u_r, -recess, spandrel_hi), pt(u_l, -recess, spandrel_hi),
                                   {0, 0, -1}, {0, 0}, {0.8f, 0}, {0.8f, 0.1f}, {0, 0.1f}, pm_concrete);
                // Projecting 3D concrete windowsill (+0.09 m proud of facade!)
                AppendOrientedQuad(g, pt(u_l - 0.06f, -recess, spandrel_lo), pt(u_r + 0.06f, -recess, spandrel_lo),
                                   pt(u_r + 0.06f, 0.09f, spandrel_lo), pt(u_l - 0.06f, 0.09f, spandrel_lo),
                                   {0, 0, 1}, {0, 0}, {1, 0}, {1, 0.15f}, {0, 0.15f}, pm_concrete);
                add_facade_quad(u_l - 0.06f, u_r + 0.06f, spandrel_lo - 0.09f, spandrel_lo, 0.09f, pm_concrete, kConcreteTileM);
            }
        }
    };

    // Build all 4 facades (front -Y, back +Y, right +X, left -X)
    build_facade({0, -1, 0}, {1, 0, 0}, hd, width_x);
    build_facade({0,  1, 0}, {-1, 0, 0}, hd, width_x);
    build_facade({1,  0, 0}, {0, 1, 0}, hw, depth_y);
    build_facade({-1, 0, 0}, {0, -1, 0}, hw, depth_y);

    // 2) Ground-floor projecting canopy / stringcourse belt at z = ground_h
    AppendWorldUvBox(g, {-hw - 0.22f, -hd - 0.22f, ground_h - 0.16f},
                     {hw + 0.22f, hd + 0.22f, ground_h + 0.08f}, pm_concrete, kConcreteTileM);

    // 3) Rooftop projecting cornice molding, raised parapet walls, roof deck & HVAC unit
    AppendWorldUvBox(g, {-hw - 0.26f, -hd - 0.26f, body_h - 0.18f},
                     {hw + 0.26f, hd + 0.26f, body_h + 0.10f}, pm_concrete, kConcreteTileM);
    // Parapet perimeter (4 raised walls around roof slab)
    const float pw = 0.36f;
    AppendWorldUvBox(g, {-hw, -hd, body_h + 0.10f}, {hw, -hd + pw, height_z}, pm_wall, kWallTileM);
    AppendWorldUvBox(g, {-hw, hd - pw, body_h + 0.10f}, {hw, hd, height_z}, pm_wall, kWallTileM);
    AppendWorldUvBox(g, {-hw, -hd + pw, body_h + 0.10f}, {-hw + pw, hd - pw, height_z}, pm_wall, kWallTileM);
    AppendWorldUvBox(g, {hw - pw, -hd + pw, body_h + 0.10f}, {hw, hd - pw, height_z}, pm_wall, kWallTileM);
    // Roof slab
    AppendOrientedQuad(g, {-hw + pw, -hd + pw, body_h + 0.10f}, {hw - pw, -hd + pw, body_h + 0.10f},
                       {hw - pw, hd - pw, body_h + 0.10f}, {-hw + pw, hd - pw, body_h + 0.10f},
                       {0, 0, 1}, {0, 0}, {width_x / 4.0f, 0},
                       {width_x / 4.0f, depth_y / 4.0f}, {0, depth_y / 4.0f}, pm_concrete);
    // Rooftop mechanical penthouse / HVAC silhouette
    AppendWorldUvBox(g, {-hw * 0.35f, -hd * 0.30f, body_h + 0.10f},
                     {hw * 0.35f, hd * 0.30f, height_z + 0.85f}, pm_metal, 2.0f, false, true);

    g.RecomputeBounds();

    MeshGeometry col;
    AppendWorldUvBox(col, {-hw, -hd, 0.0f}, {hw, hd, height_z}, pm_wall, kWallTileM);
    col.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, std::move(g)});
    asset.collision_proxy = col;
    asset.ranging_proxy = std::move(col);
    return asset;
}

MeshAsset MeshAssetLibrary::BuildDetailedTreeMesh(float height_m, uint32_t seed) {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kDetailedTree;
    asset.asset_id = "builtin/detailed_tree_" + std::to_string(seed);
    asset.category = AssetCategory::kVegetation;

    height_m = std::max(2.5f, height_m);
    uint32_t rng = seed * 747796405u + 2891336453u;

    const PrimitiveMapping pm_bark{1, ToMaterialId(PhotorealMaterialSlot::kTreeBark), SemanticClassId::kVegetation, 0, 0};
    const PrimitiveMapping pm_foliage{2, ToMaterialId(PhotorealMaterialSlot::kTreeFoliage), SemanticClassId::kVegetation, 0, 0};

    MeshGeometry g;

    // 1) Root-flared curved trunk rising to a natural crown fork
    const float trunk_fork_z = height_m * 0.50f;
    const float base_r = height_m * 0.044f;
    const float lean_x = (LcgUnitFloat(rng) - 0.5f) * height_m * 0.050f;
    const float lean_y = (LcgUnitFloat(rng) - 0.5f) * height_m * 0.050f;

    std::vector<Vec3f> trunk_spine = {
        {0.0f, 0.0f, 0.0f},
        {lean_x * 0.16f, lean_y * 0.16f, height_m * 0.08f},
        {lean_x * 0.48f, lean_y * 0.42f, height_m * 0.22f},
        {lean_x * 0.78f, lean_y * 0.72f, height_m * 0.36f},
        {lean_x,         lean_y,         trunk_fork_z},
    };
    std::vector<float> trunk_radii = {
        base_r * 1.42f,
        base_r * 0.96f,
        base_r * 0.78f,
        base_r * 0.62f,
        base_r * 0.44f,
    };
    AppendTaperedTube(g, trunk_spine, trunk_radii, 9, pm_bark, true, 3.0f);

    struct BoughAnchor {
        Vec3f tip;
        float spread_xy;
        float spread_z;
        int cluster_count;
    };
    std::vector<BoughAnchor> boughs;
    boughs.reserve(26);

    const float base_az = LcgUnitFloat(rng) * 2.0f * kPiF;

    // 2) Forked upper crown leader trunks (2 angled leaders splitting off the main trunk fork)
    const Vec3f fork_pt{lean_x, lean_y, trunk_fork_z};
    for (int l = 0; l < 2; ++l) {
        const float laz = base_az + static_cast<float>(l) * kPiF + (LcgUnitFloat(rng) - 0.5f) * 0.65f;
        const float lreach = height_m * (0.09f + 0.06f * LcgUnitFloat(rng));
        const float ltop_z = height_m * ((l == 0) ? (0.89f + 0.04f * LcgUnitFloat(rng))
                                                  : (0.82f + 0.05f * LcgUnitFloat(rng)));
        Vec3f ldir{std::cos(laz), std::sin(laz), 0.0f};
        Vec3f lp1 = fork_pt + ldir * (lreach * 0.48f) + Vec3f{0.0f, 0.0f, (ltop_z - trunk_fork_z) * 0.52f};
        Vec3f lp2 = fork_pt + ldir * lreach + Vec3f{0.0f, 0.0f, ltop_z - trunk_fork_z};
        const float lr0 = base_r * 0.36f;
        AppendTaperedTube(g, {fork_pt, lp1, lp2}, {lr0, lr0 * 0.68f, lr0 * 0.24f}, 6, pm_bark, true, 2.0f);
        boughs.push_back({lp2, height_m * 0.13f, height_m * 0.085f, 14});

        // Two upper secondary boughs off each leader
        for (int s = 0; s < 2; ++s) {
            const float saz = laz + ((s == 0) ? 0.95f : -0.95f) + (LcgUnitFloat(rng) - 0.5f) * 0.35f;
            const float sreach = height_m * (0.12f + 0.06f * LcgUnitFloat(rng));
            const float srise = height_m * (0.11f + 0.06f * LcgUnitFloat(rng));
            Vec3f stip = lp1 + Vec3f{std::cos(saz) * sreach, std::sin(saz) * sreach, srise};
            AppendTaperedTube(g, {lp1, stip}, {lr0 * 0.56f, lr0 * 0.18f}, 5, pm_bark, true, 1.5f);
            boughs.push_back({stip, height_m * 0.115f, height_m * 0.075f, 12});
        }
    }

    // 3) 6 angled primary spreading limbs + 12 forked secondary branches reaching into the crown
    constexpr int kNumPrimaryLimbs = 6;
    for (int i = 0; i < kNumPrimaryLimbs; ++i) {
        const float az = base_az +
                         (2.0f * kPiF * static_cast<float>(i) / static_cast<float>(kNumPrimaryLimbs)) +
                         (LcgUnitFloat(rng) - 0.5f) * 0.42f;
        const float z_start = height_m * (0.31f + 0.030f * static_cast<float>(i) + 0.015f * LcgUnitFloat(rng));
        const float reach = height_m * (0.21f + 0.10f * LcgUnitFloat(rng));
        const float rise = height_m * (0.14f + 0.11f * LcgUnitFloat(rng));

        const float frac = std::clamp(z_start / trunk_fork_z, 0.0f, 1.0f);
        Vec3f p0{lean_x * frac, lean_y * frac, z_start};
        Vec3f dir{std::cos(az), std::sin(az), 0.0f};
        Vec3f side{-dir.y, dir.x, 0.0f};
        const float bend = (LcgUnitFloat(rng) - 0.5f) * reach * 0.16f;

        Vec3f p1 = p0 + dir * (reach * 0.42f) + side * (bend * 0.5f) + Vec3f{0.0f, 0.0f, rise * 0.48f};
        Vec3f p2 = p0 + dir * (reach * 0.78f) + side * bend + Vec3f{0.0f, 0.0f, rise * 0.82f};
        Vec3f p3 = p0 + dir * reach + side * (bend * 1.15f) + Vec3f{0.0f, 0.0f, rise};

        const float r0 = base_r * (0.38f + 0.06f * LcgUnitFloat(rng));
        AppendTaperedTube(g, {p0, p1, p2, p3}, {r0, r0 * 0.72f, r0 * 0.44f, r0 * 0.18f},
                          6, pm_bark, true, 2.2f);
        boughs.push_back({p3, height_m * 0.115f, height_m * 0.070f, 11});

        // Two forked secondary sub-branches per primary limb (outer-lateral + upper-canopy fork)
        for (int f = 0; f < 2; ++f) {
            const float sign = (f == 0) ? 1.0f : -1.0f;
            const Vec3f origin = (f == 0) ? p1 : p2;
            const float sub_az = az + sign * (0.48f + 0.28f * LcgUnitFloat(rng));
            const float sub_reach = reach * ((f == 0) ? (0.48f + 0.16f * LcgUnitFloat(rng))
                                                      : (0.34f + 0.14f * LcgUnitFloat(rng)));
            const float sub_rise = rise * ((f == 0) ? (0.58f + 0.22f * LcgUnitFloat(rng))
                                                    : (0.42f + 0.24f * LcgUnitFloat(rng)));
            Vec3f mid = origin + Vec3f{std::cos(sub_az) * sub_reach * 0.52f,
                                       std::sin(sub_az) * sub_reach * 0.52f,
                                       sub_rise * 0.56f};
            Vec3f tip = origin + Vec3f{std::cos(sub_az) * sub_reach,
                                       std::sin(sub_az) * sub_reach,
                                       sub_rise};
            const float sr0 = r0 * ((f == 0) ? 0.52f : 0.38f);
            AppendTaperedTube(g, {origin, mid, tip}, {sr0, sr0 * 0.58f, sr0 * 0.22f},
                              5, pm_bark, true, 1.5f);
            boughs.push_back({tip, height_m * 0.105f, height_m * 0.068f, 10});
        }
    }

    // 4) Dense multi-cluster leafy branch canopy: ~262 individually oriented crossed-frond
    //    leaf tufts (0.30-0.65 m each) clustered organically around branch tips with natural
    //    air gaps between boughs & tufts for realistic irregular silhouette and dappled shadows.
    const Vec3f crown_center{lean_x, lean_y, height_m * 0.65f};
    const float size_scale = std::clamp(height_m / 8.5f, 0.78f, 1.18f);
    const float min_foliage_z = height_m * 0.34f;

    for (const auto& bough : boughs) {
        // Outward direction of this bough relative to the crown center
        Vec3f bough_out = (bough.tip - crown_center).Normalized();
        if (bough_out.LengthSq() < 0.5f) bough_out = {0.0f, 0.0f, 1.0f};

        for (int c = 0; c < bough.cluster_count; ++c) {
            // Stratified azimuth + jittered radial shell around branch tip so tufts form
            // layered organic foliage clouds with real tiny air gaps between neighboring tufts
            const float phi = (2.0f * kPiF * static_cast<float>(c) / static_cast<float>(bough.cluster_count)) +
                              (LcgUnitFloat(rng) - 0.5f) * 0.85f;
            const float u_rad = 0.22f + 0.85f * std::sqrt(LcgUnitFloat(rng));
            const float dz_norm = (LcgUnitFloat(rng) - 0.40f) * 1.45f;  // Slight upward crown bias

            Vec3f offset{
                std::cos(phi) * u_rad * bough.spread_xy,
                std::sin(phi) * u_rad * bough.spread_xy,
                dz_norm * bough.spread_z,
            };
            // Subtle outward push along bough growth vector for irregular leafy silhouette
            Vec3f pos = bough.tip + offset + bough_out * (bough.spread_xy * 0.18f * LcgUnitFloat(rng));
            if (pos.z < min_foliage_z) {
                pos.z = min_foliage_z + 0.15f * LcgUnitFloat(rng);
            }

            // Cluster size strictly in 0.30-0.65 m (slightly finer tufts at outer tips)
            const float tip_taper = (u_rad > 0.78f) ? 0.86f : 1.0f;
            const float cluster_sz = std::clamp(
                (0.34f + 0.28f * LcgUnitFloat(rng)) * size_scale * tip_taper,
                0.30f, 0.65f);

            // Radial crown normal with gentle upward sky bias for rich volumetric canopy shading
            Vec3f radial_n = (pos - crown_center);
            radial_n.z += height_m * 0.12f;
            AppendLeafFrondCluster(g, pos, cluster_sz, radial_n, rng, pm_foliage);
        }
    }

    g.RecomputeBounds();

    // Collision proxy: trunk cylinder + crown bounding box
    MeshGeometry col;
    AppendCylinderZ(col, {0.0f, 0.0f, 0.0f}, base_r, trunk_fork_z, 8, pm_bark);
    AppendWorldUvBox(col,
                     {g.bounds.min.x, g.bounds.min.y, height_m * 0.36f},
                     {g.bounds.max.x, g.bounds.max.y, g.bounds.max.z}, pm_foliage);
    col.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, std::move(g)});
    asset.collision_proxy = col;
    asset.ranging_proxy = std::move(col);
    return asset;
}

MeshAsset MeshAssetLibrary::BuildDetailedTrafficLightGantryMesh(float arm_length_m, bool green_on) {
    MeshAsset asset;
    asset.mesh_id = BuiltinMeshId::kDetailedTrafficLightGantry;
    asset.asset_id = green_on ? "builtin/detailed_traffic_light_gantry_green"
                              : "builtin/detailed_traffic_light_gantry_red";
    asset.category = AssetCategory::kGeneric;

    arm_length_m = std::max(3.0f, arm_length_m);
    const float pole_h = 6.2f;

    const PrimitiveMapping pm_metal{1, ToMaterialId(PhotorealMaterialSlot::kMetalDark), SemanticClassId::kTrafficSign, 0, 0};
    const PrimitiveMapping pm_glass_off{2, ToMaterialId(PhotorealMaterialSlot::kCarGlass), SemanticClassId::kTrafficSign, 0, 0};
    const PrimitiveMapping pm_green{3, ToMaterialId(PhotorealMaterialSlot::kEmissiveGreen), SemanticClassId::kTrafficSign, 0, 0};
    const PrimitiveMapping pm_red{4, ToMaterialId(PhotorealMaterialSlot::kEmissiveRed), SemanticClassId::kTrafficSign, 0, 0};

    MeshGeometry g;

    // 1) Base anchor flange & tapered vertical steel mast pole (z = 0..6.2 m)
    AppendWorldUvBox(g, {-0.26f, -0.26f, 0.0f}, {0.26f, 0.26f, 0.08f}, pm_metal);
    AppendTaperedTube(g,
                      {{0.0f, 0.0f, 0.05f}, {0.0f, 0.0f, 2.5f}, {0.0f, 0.0f, pole_h}},
                      {0.15f, 0.125f, 0.105f}, 10, pm_metal, true, 3.0f);

    // 2) Curved L-elbow + tapered horizontal overhead cantilever arm along +Y
    std::vector<Vec3f> arm_spine = {
        {0.0f, 0.0f, pole_h - 0.25f},
        {0.0f, 0.35f, pole_h - 0.10f},
        {0.0f, 0.90f, pole_h - 0.02f},
        {0.0f, arm_length_m * 0.55f, pole_h + 0.04f},
        {0.0f, arm_length_m, pole_h + 0.08f},
    };
    std::vector<float> arm_radii = {0.105f, 0.098f, 0.090f, 0.072f, 0.055f};
    AppendTaperedTube(g, arm_spine, arm_radii, 10, pm_metal, true, 4.0f);

    // Gusset collar bracket at pole/arm junction
    AppendWorldUvBox(g, {-0.14f, -0.14f, pole_h - 0.45f}, {0.14f, 0.40f, pole_h + 0.05f}, pm_metal);

    // 3) Overhead 3-lens signal heads mounted along cantilever arm + side pole signal head
    const std::array<float, 2> head_y = {arm_length_m * 0.48f, arm_length_m * 0.84f};
    for (float hy : head_y) {
        const float hz = pole_h - 0.60f;
        // Vertical hanger bracket
        AppendWorldUvBox(g, {-0.05f, hy - 0.05f, hz + 0.45f}, {0.05f, hy + 0.05f, pole_h + 0.06f}, pm_metal);
        AppendTrafficSignalHead(g, {0.0f, hy, hz}, green_on, pm_metal, pm_glass_off, pm_green, pm_red);
    }

    // Auxiliary lower signal head on vertical pole (z = 3.2 m)
    AppendWorldUvBox(g, {-0.05f, 0.10f, 3.15f}, {0.05f, 0.34f, 3.25f}, pm_metal);
    AppendTrafficSignalHead(g, {0.0f, 0.46f, 3.20f}, green_on, pm_metal, pm_glass_off, pm_green, pm_red);

    g.RecomputeBounds();

    // Clean collision & ranging proxies
    MeshGeometry col;
    AppendWorldUvBox(col, {-0.26f, -0.26f, 0.0f}, {0.26f, 0.26f, pole_h + 0.15f}, pm_metal);
    AppendWorldUvBox(col, {-0.25f, 0.0f, pole_h - 1.15f}, {0.25f, arm_length_m, pole_h + 0.15f}, pm_metal);
    col.RecomputeBounds();

    asset.visual_lods.push_back({0, 1.0f, std::move(g)});
    asset.collision_proxy = col;
    asset.ranging_proxy = std::move(col);
    return asset;
}

}  // namespace gs
