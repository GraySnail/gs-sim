#include "tools/asset_compiler/map_packager.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/assets/bc_codec.hpp"
#include "engine/assets/texture_loader.hpp"
#include "tools/asset_compiler/mesh_compiler.hpp"
#include "tools/common/glb_io.hpp"
#include "tools/common/path_safety.hpp"
#include "tools/common/sha256.hpp"

namespace gs::tools {

namespace fs = std::filesystem;

namespace {

std::atomic<uint64_t> g_staging_counter{1};

fs::path MakeStagingDir(const fs::path& target_dir) {
    uint64_t id = g_staging_counter.fetch_add(1);
    fs::path abs_target = fs::absolute(target_dir);
    return abs_target.parent_path() / (abs_target.filename().string() + ".staging." + std::to_string(id));
}

bool AtomicPublishDirectory(const fs::path& staging_dir, const fs::path& target_dir,
                            std::string* error_out) {
    std::error_code ec;
    fs::path abs_target = fs::absolute(target_dir);
    if (abs_target.has_parent_path()) {
        fs::create_directories(abs_target.parent_path(), ec);
    }

    fs::path backup_dir;
    bool had_existing = fs::exists(abs_target, ec);
    if (had_existing) {
        backup_dir = abs_target.parent_path() / (abs_target.filename().string() + ".backup.tmp");
        fs::remove_all(backup_dir, ec);
        fs::rename(abs_target, backup_dir, ec);
        if (ec) {
            if (error_out) *error_out = "Failed to move existing target aside for atomic publish: " + ec.message();
            return false;
        }
    }

    fs::rename(staging_dir, abs_target, ec);
    if (ec) {
        if (had_existing) {
            std::error_code rollback_ec;
            fs::rename(backup_dir, abs_target, rollback_ec);
        }
        if (error_out) *error_out = "Failed atomic rename from staging to target: " + ec.message();
        return false;
    }

    if (had_existing) {
        fs::remove_all(backup_dir, ec);
    }
    return true;
}

bool CopyFileSafely(const fs::path& src_root, const std::string& rel_src,
                    const fs::path& dst_root, const std::string& rel_dst,
                    std::string* error_out) {
    std::string resolved_src;
    if (!IsRelativePathSafeWithinRoot(src_root.string(), rel_src, &resolved_src, error_out)) {
        return false;
    }
    std::string resolved_dst;
    if (!IsRelativePathSafeWithinRoot(dst_root.string(), rel_dst, &resolved_dst, error_out)) {
        return false;
    }
    std::error_code ec;
    fs::path dp(resolved_dst);
    if (dp.has_parent_path()) {
        fs::create_directories(dp.parent_path(), ec);
    }
    fs::copy_file(resolved_src, resolved_dst, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        if (error_out) *error_out = "Failed copying '" + rel_src + "': " + ec.message();
        return false;
    }
    return true;
}

bool CheckNoEscapingSymlinksInTree(const fs::path& root, std::string* error_out) {
    std::error_code ec;
    fs::path canon_root = fs::weakly_canonical(root, ec);
    if (ec) {
        if (error_out) *error_out = "Unable to canonicalize root: " + root.string();
        return false;
    }
    for (auto it = fs::recursive_directory_iterator(root, ec);
         it != fs::recursive_directory_iterator(); ++it) {
        if (it->is_symlink(ec)) {
            fs::path target = fs::weakly_canonical(it->path(), ec);
            if (ec || !IsPathWithinCanonicalRoot(canon_root, target)) {
                if (error_out) {
                    *error_out = "Symlink outside map root detected: " + it->path().string();
                }
                return false;
            }
        }
    }
    return true;
}

std::string InferFileRole(const std::string& rel) {
    if (rel.size() >= 6 && rel.substr(rel.size() - 6) == ".gstex") return "compressed_texture";
    if (rel.rfind("runtime/tiles/", 0) == 0) return "tile";
    if (rel.rfind("runtime/collision/", 0) == 0) return "collision";
    if (rel.rfind("runtime/sensor_proxies/", 0) == 0) return "sensor_proxy";
    if (rel.rfind("runtime/roads/", 0) == 0) return "road";
    if (rel.rfind("runtime/semantics/", 0) == 0) return "semantics";
    if (rel.rfind("runtime/textures/", 0) == 0) return "texture_descriptor";
    if (rel.rfind("editor/", 0) == 0) return "editor";
    if (rel.rfind("assets/", 0) == 0) return "asset";
    if (rel.rfind("reports/", 0) == 0) return "report";
    if (rel.rfind("notices/", 0) == 0) return "notice";
    if (rel.size() >= 5 && rel.substr(rel.size() - 5) == ".xodr") return "road_source";
    return "auxiliary";
}

const char* TextureSemanticRoleToString(TextureSemanticRole role) {
    switch (role) {
        case TextureSemanticRole::kBaseColor: return "base_color";
        case TextureSemanticRole::kEmissive: return "emissive";
        case TextureSemanticRole::kNormal: return "normal";
        case TextureSemanticRole::kRoughnessMetallicAo: return "occlusion_roughness_metallic";
    }
    return "base_color";
}

const char* TextureCompressionFormatToString(TextureCompressionFormat fmt) {
    switch (fmt) {
        case TextureCompressionFormat::kBC7_SRGB: return "BC7_SRGB";
        case TextureCompressionFormat::kBC7_UNORM: return "BC7_UNORM";
        case TextureCompressionFormat::kBC5_UNORM: return "BC5_UNORM";
    }
    return "BC7_SRGB";
}

gs::BcFormat ToGsBcFormat(TextureCompressionFormat fmt) {
    switch (fmt) {
        case TextureCompressionFormat::kBC7_SRGB: return gs::BcFormat::kBC7_SRGB;
        case TextureCompressionFormat::kBC7_UNORM: return gs::BcFormat::kBC7_UNORM;
        case TextureCompressionFormat::kBC5_UNORM: return gs::BcFormat::kBC5_UNORM;
    }
    return gs::BcFormat::kBC7_SRGB;
}

TextureSemanticRole InferTextureRoleFromPath(const std::string& path) {
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("normal") != std::string::npos || lower.find("_nrm") != std::string::npos ||
        lower.find("_norm") != std::string::npos) {
        return TextureSemanticRole::kNormal;
    }
    if (lower.find("emissive") != std::string::npos || lower.find("emit") != std::string::npos) {
        return TextureSemanticRole::kEmissive;
    }
    if (lower.find("rough") != std::string::npos || lower.find("metal") != std::string::npos ||
        lower.find("_orm") != std::string::npos || lower.find("_arm") != std::string::npos ||
        lower.find("ao") != std::string::npos) {
        return TextureSemanticRole::kRoughnessMetallicAo;
    }
    return TextureSemanticRole::kBaseColor;
}

bool HasTextureExtension(const std::string& path) {
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (const char* ext : {".png", ".jpg", ".jpeg", ".tga", ".ktx2", ".dds", ".exr"}) {
        std::string e(ext);
        if (lower.size() >= e.size() &&
            lower.compare(lower.size() - e.size(), e.size(), e) == 0) {
            return true;
        }
    }
    return false;
}

bool HasDecodableLdrExtension(const std::string& path) {
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (const char* ext : {".png", ".jpg", ".jpeg", ".tga", ".bmp"}) {
        std::string e(ext);
        if (lower.size() >= e.size() &&
            lower.compare(lower.size() - e.size(), e.size(), e) == 0) {
            return true;
        }
    }
    return false;
}

std::string SanitizeTextureFilename(const std::string& id) {
    std::string out;
    out.reserve(id.size());
    for (unsigned char c : id) {
        if (std::isalnum(c) || c == '_' || c == '-') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "texture";
    return out;
}

uint64_t DeterministicHash64(const std::string& s) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    return h;
}

float DeterministicValueNoise2D(uint32_t x, uint32_t y, uint32_t period, uint64_t seed) {
    uint64_t k = (static_cast<uint64_t>(x % period) * 73856093ull) ^
                 (static_cast<uint64_t>(y % period) * 19349663ull) ^ seed;
    k ^= (k >> 33u);
    k *= 0xff51afd7ed558ccdull;
    k ^= (k >> 33u);
    k *= 0xc4ceb9fe1a85ec53ull;
    k ^= (k >> 33u);
    return static_cast<float>(k & 0xFFFFFFu) / static_cast<float>(0x1000000u);
}

// Synthesize a deterministic, seamlessly tileable procedural PBR RGBA8 tile
// (default 128x128) when packaging procedural maps without external PNGs.
std::vector<uint8_t> SynthesizeDeterministicPbrTile(const std::string& texture_id,
                                                    TextureSemanticRole role,
                                                    uint32_t width,
                                                    uint32_t height) {
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u, 255u);
    const uint64_t seed = DeterministicHash64(texture_id);

    std::string lower = texture_id;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    // Choose physically plausible base palette from material name.
    float base_r = 68.0f, base_g = 70.0f, base_b = 74.0f;  // Asphalt default
    float base_rough = 0.80f;
    float base_metal = 0.0f;
    if (lower.find("marking") != std::string::npos || lower.find("white") != std::string::npos) {
        base_r = 228.0f; base_g = 228.0f; base_b = 220.0f;
        base_rough = 0.58f;
    } else if (lower.find("yellow") != std::string::npos) {
        base_r = 224.0f; base_g = 178.0f; base_b = 38.0f;
        base_rough = 0.56f;
    } else if (lower.find("concrete") != std::string::npos || lower.find("curb") != std::string::npos ||
               lower.find("sidewalk") != std::string::npos) {
        base_r = 152.0f; base_g = 150.0f; base_b = 144.0f;
        base_rough = 0.78f;
    } else if (lower.find("grass") != std::string::npos || lower.find("verge") != std::string::npos ||
               lower.find("foliage") != std::string::npos) {
        base_r = 72.0f; base_g = 104.0f; base_b = 56.0f;
        base_rough = 0.88f;
    } else if (lower.find("metal") != std::string::npos || lower.find("guardrail") != std::string::npos) {
        base_r = 162.0f; base_g = 166.0f; base_b = 172.0f;
        base_rough = 0.35f;
        base_metal = 0.88f;
    }

    auto height_at = [&](uint32_t x, uint32_t y) -> float {
        const float u = static_cast<float>(x % width) / static_cast<float>(width);
        const float v = static_cast<float>(y % height) / static_cast<float>(height);
        constexpr float kTwoPi = 6.28318530718f;
        const float wave = 0.5f * std::sin(kTwoPi * (2.0f * u + 1.0f * v)) +
                           0.3f * std::cos(kTwoPi * (3.0f * v - 1.0f * u));
        const float grain = DeterministicValueNoise2D(x, y, width, seed) - 0.5f;
        return 0.14f * wave + 0.08f * grain;
    };

    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t* px = rgba.data() + (static_cast<size_t>(y) * width + x) * 4u;
            const float n0 = DeterministicValueNoise2D(x, y, width, seed);
            const float n1 = DeterministicValueNoise2D(x / 2u, y / 2u, std::max(1u, width / 2u), seed ^ 0x9e3779b97f4a7c15ull);
            const float micro = (n0 * 0.55f + n1 * 0.45f) - 0.5f;

            if (role == TextureSemanticRole::kBaseColor) {
                const float delta = micro * 26.0f;
                px[0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(base_r + delta)), 0, 255));
                px[1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(base_g + delta)), 0, 255));
                px[2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(base_b + delta)), 0, 255));
                px[3] = 255u;
            } else if (role == TextureSemanticRole::kEmissive) {
                const float glow = 0.65f + 0.35f * (0.5f + micro);
                px[0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(230.0f * glow)), 0, 255));
                px[1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(196.0f * glow)), 0, 255));
                px[2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(128.0f * glow)), 0, 255));
                px[3] = 255u;
            } else if (role == TextureSemanticRole::kNormal) {
                const float hx0 = height_at((x + width - 1u) % width, y);
                const float hx1 = height_at((x + 1u) % width, y);
                const float hy0 = height_at(x, (y + height - 1u) % height);
                const float hy1 = height_at(x, (y + 1u) % height);
                float nx = -(hx1 - hx0) * 1.2f;
                float ny = -(hy1 - hy0) * 1.2f;
                float nz = 1.0f;
                const float inv_len = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
                nx *= inv_len;
                ny *= inv_len;
                nz *= inv_len;
                px[0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((nx * 0.5f + 0.5f) * 255.0f)), 0, 255));
                px[1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((ny * 0.5f + 0.5f) * 255.0f)), 0, 255));
                px[2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround((nz * 0.5f + 0.5f) * 255.0f)), 0, 255));
                px[3] = 255u;
            } else {
                // glTF 2.0 ORM: R = Occlusion (AO), G = Roughness, B = Metallic
                const float ao = std::clamp(0.88f + micro * 0.16f, 0.4f, 1.0f);
                const float rough = std::clamp(base_rough + micro * 0.14f, 0.08f, 0.98f);
                const float metal = std::clamp(base_metal, 0.0f, 1.0f);
                px[0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(ao * 255.0f)), 0, 255));
                px[1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(rough * 255.0f)), 0, 255));
                px[2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(metal * 255.0f)), 0, 255));
                px[3] = 255u;
            }
        }
    }
    return rgba;
}

std::string ToLowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

fs::path DiscoverAssetLibraryDir(const std::string& explicit_dir, const fs::path& in_root) {
    std::error_code ec;
    if (!explicit_dir.empty()) {
        fs::path p(explicit_dir);
        return fs::is_directory(p, ec) ? p : fs::path{};
    }
    if (const char* env_lib = std::getenv("GS_ASSET_LIBRARY_DIR"); env_lib && env_lib[0] != '\0') {
        fs::path p(env_lib);
        if (fs::is_directory(p, ec)) return p;
    }

    auto probe_up = [&](fs::path start) -> fs::path {
        if (start.empty()) return {};
        fs::path cur = fs::weakly_canonical(start, ec);
        if (ec) cur = start;
        for (int depth = 0; depth < 5; ++depth) {
            fs::path cand = cur / "asset_library";
            if (fs::is_directory(cand / "materials", ec)) {
                return cand;
            }
            if (!cur.has_parent_path() || cur.parent_path() == cur) break;
            cur = cur.parent_path();
        }
        return {};
    };

    if (auto found = probe_up(in_root); !found.empty()) return found;
    if (auto found = probe_up(fs::current_path(ec)); !found.empty()) return found;
    return {};
}

fs::path FindChannelFileInDir(const fs::path& dir, const std::vector<std::string>& stem_prefixes) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return {};
    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec) && HasDecodableLdrExtension(entry.path().string())) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    for (const auto& prefix : stem_prefixes) {
        const std::string p_low = ToLowerCopy(prefix);
        for (const auto& f : files) {
            const std::string stem_low = ToLowerCopy(f.stem().string());
            if (stem_low == p_low || stem_low.rfind(p_low, 0) == 0 ||
                stem_low.find("_" + p_low) != std::string::npos) {
                return f;
            }
        }
    }
    return {};
}

struct ResolvedAssetLibTexture {
    bool found = false;
    std::string cache_key;
    std::string logical_source_path;
    std::string source_sha256;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba8;
};

struct AssetLibTexturePlan {
    bool found = false;
    TextureSemanticRole role = TextureSemanticRole::kBaseColor;
    std::string cache_key;
    std::string logical_source_path;
    fs::path primary_file;
    fs::path aux_file_a;   // AO (for unpacked ORM)
    fs::path aux_file_b;   // Metallic (for unpacked ORM)
    bool pack_orm_channels = false;
};

// Finds the best revision directory under <asset_lib>/materials/<category>/ containing real LDR images.
fs::path SelectMaterialRevisionDir(const fs::path& asset_lib,
                                   const std::string& category,
                                   const std::vector<std::string>& preferred_assets) {
    std::error_code ec;
    fs::path cat_dir = asset_lib / "materials" / category;
    if (!fs::is_directory(cat_dir, ec)) return {};

    auto dir_has_images = [&](const fs::path& d) -> bool {
        if (!fs::is_directory(d, ec)) return false;
        for (const auto& e : fs::directory_iterator(d, ec)) {
            if (e.is_regular_file(ec) && HasDecodableLdrExtension(e.path().string())) {
                return true;
            }
        }
        return false;
    };

    // Collect all candidate revision directories (either <cat>/<asset>/<rev> or <cat>/<asset> or <cat>).
    std::vector<fs::path> rev_dirs;
    if (dir_has_images(cat_dir)) {
        rev_dirs.push_back(cat_dir);
    }
    std::vector<fs::path> subdirs;
    for (const auto& e : fs::directory_iterator(cat_dir, ec)) {
        if (e.is_directory(ec)) subdirs.push_back(e.path());
    }
    std::sort(subdirs.begin(), subdirs.end());
    for (const auto& adir : subdirs) {
        if (dir_has_images(adir)) {
            rev_dirs.push_back(adir);
        }
        std::vector<fs::path> revs;
        for (const auto& re : fs::directory_iterator(adir, ec)) {
            if (re.is_directory(ec) && dir_has_images(re.path())) {
                revs.push_back(re.path());
            }
        }
        std::sort(revs.begin(), revs.end());
        if (!revs.empty()) {
            rev_dirs.push_back(revs.back());  // Latest revision (e.g. r1, r2)
        }
    }
    if (rev_dirs.empty()) return {};

    for (const auto& pref : preferred_assets) {
        const std::string p_low = ToLowerCopy(pref);
        for (const auto& rd : rev_dirs) {
            if (ToLowerCopy(rd.string()).find(p_low) != std::string::npos) {
                return rd;
            }
        }
    }
    return rev_dirs.front();
}

// Pure-filesystem lookup (zero image decoding) to determine the source file(s) and cache key.
AssetLibTexturePlan PlanRealPbrTextureFromAssetLibrary(const fs::path& asset_lib,
                                                       const std::string& mat_name,
                                                       TextureSemanticRole role,
                                                       uint32_t max_dim) {
    AssetLibTexturePlan plan;
    plan.role = role;
    if (asset_lib.empty()) return plan;

    const std::string low = ToLowerCopy(mat_name);
    std::string category;
    std::vector<std::string> prefs;
    if (low.find("asphalt") != std::string::npos || low.find("road") != std::string::npos ||
        low.find("crack") != std::string::npos) {
        category = "asphalt";
        if (low.find("patch") != std::string::npos || low.find("crack") != std::string::npos) {
            prefs = {"asphalt033", "ph_asphalt", "asphalt020"};
        } else {
            prefs = {"asphalt020", "ph_asphalt", "asphalt033"};
        }
    } else if (low.find("sidewalk") != std::string::npos || low.find("pavement") != std::string::npos) {
        category = "concrete";
        prefs = {"ph_concrete_pavement", "concrete040"};
    } else if (low.find("curb") != std::string::npos || low.find("concrete") != std::string::npos ||
               low.find("bridge") != std::string::npos || low.find("barrier") != std::string::npos) {
        category = "concrete";
        prefs = {"concrete040", "ph_concrete_pavement"};
    } else if (low.find("brick") != std::string::npos || low.find("wall") != std::string::npos) {
        category = "concrete";
        prefs = {"bricks075", "ph_plastered_wall", "concrete040"};
    } else if (low.find("marking") != std::string::npos || low.find("white") != std::string::npos ||
               low.find("yellow") != std::string::npos) {
        category = "road_marking";
    } else if (low.find("grass") != std::string::npos || low.find("verge") != std::string::npos ||
               low.find("vegetation") != std::string::npos || low.find("foliage") != std::string::npos) {
        category = "vegetation";
    } else if (low.find("metal") != std::string::npos || low.find("guardrail") != std::string::npos ||
               low.find("manhole") != std::string::npos || low.find("drain") != std::string::npos) {
        category = "metal";
    } else if (low.find("glass") != std::string::npos) {
        category = "glass";
    } else {
        return plan;
    }

    fs::path rev_dir = SelectMaterialRevisionDir(asset_lib, category, prefs);
    if (rev_dir.empty()) return plan;

    std::error_code ec;
    auto rel_from_lib = [&](const fs::path& p) -> std::string {
        fs::path rel = fs::relative(p, asset_lib, ec);
        return ec ? p.filename().string() : ("asset_library/" + NormalizeRelativePath(rel.generic_string()));
    };

    if (role == TextureSemanticRole::kBaseColor) {
        fs::path f = FindChannelFileInDir(rev_dir, {"BaseColor", "albedo", "diffuse", "color"});
        if (f.empty()) return plan;
        plan.found = true;
        plan.primary_file = f;
        plan.logical_source_path = rel_from_lib(f);
        plan.cache_key = "BC|" + f.string() + "|" + std::to_string(max_dim);
        return plan;
    }
    if (role == TextureSemanticRole::kNormal) {
        fs::path f = FindChannelFileInDir(rev_dir, {"Normal", "norm", "nrm"});
        if (f.empty()) return plan;
        plan.found = true;
        plan.primary_file = f;
        plan.logical_source_path = rel_from_lib(f);
        plan.cache_key = "NRM|" + f.string() + "|" + std::to_string(max_dim);
        return plan;
    }
    if (role == TextureSemanticRole::kRoughnessMetallicAo) {
        fs::path arm_f = FindChannelFileInDir(rev_dir, {"ARM", "ORM"});
        if (!arm_f.empty()) {
            plan.found = true;
            plan.primary_file = arm_f;
            plan.logical_source_path = rel_from_lib(arm_f);
            plan.cache_key = "ORM|" + arm_f.string() + "|" + std::to_string(max_dim);
            return plan;
        }
        fs::path rough_f = FindChannelFileInDir(rev_dir, {"Roughness", "rough"});
        fs::path ao_f = FindChannelFileInDir(rev_dir, {"AO", "Occlusion", "AmbientOcclusion"});
        fs::path metal_f = FindChannelFileInDir(rev_dir, {"Metallic", "Metalness", "metal"});
        if (rough_f.empty() && ao_f.empty()) return plan;
        plan.found = true;
        plan.pack_orm_channels = true;
        plan.primary_file = rough_f;
        plan.aux_file_a = ao_f;
        plan.aux_file_b = metal_f;
        plan.logical_source_path = rel_from_lib(!rough_f.empty() ? rough_f : ao_f);
        plan.cache_key = "ORM_PACK|" + rough_f.string() + "|" + ao_f.string() + "|" + metal_f.string() +
                         "|" + std::to_string(max_dim);
        return plan;
    }
    return plan;
}

ResolvedAssetLibTexture LoadAssetLibTexturePlan(const AssetLibTexturePlan& plan, uint32_t max_dim) {
    ResolvedAssetLibTexture out;
    if (!plan.found) return out;
    out.cache_key = plan.cache_key;
    out.logical_source_path = plan.logical_source_path;

    if (!plan.pack_orm_channels) {
        const bool is_srgb = (plan.role == TextureSemanticRole::kBaseColor);
        auto loaded = gs::LoadLdrTexture(plan.primary_file.string(), is_srgb, max_dim, nullptr);
        if (!loaded || !loaded->IsValid()) return out;
        auto sha = ComputeFileSha256Hex(plan.primary_file.string(), nullptr);
        out.found = true;
        out.source_sha256 = sha ? *sha : "";
        out.width = loaded->width;
        out.height = loaded->height;
        out.rgba8 = std::move(loaded->rgba8);
        return out;
    }

    std::optional<gs::TextureImage> rough_img;
    std::optional<gs::TextureImage> ao_img;
    std::optional<gs::TextureImage> metal_img;
    if (!plan.primary_file.empty()) {
        rough_img = gs::LoadLdrTexture(plan.primary_file.string(), false, max_dim, nullptr);
    }
    if (!plan.aux_file_a.empty()) {
        ao_img = gs::LoadLdrTexture(plan.aux_file_a.string(), false, max_dim, nullptr);
    }
    if (!plan.aux_file_b.empty()) {
        metal_img = gs::LoadLdrTexture(plan.aux_file_b.string(), false, max_dim, nullptr);
    }
    const gs::TextureImage* primary =
        (rough_img && rough_img->IsValid()) ? &(*rough_img)
                                            : ((ao_img && ao_img->IsValid()) ? &(*ao_img) : nullptr);
    if (!primary) return out;

    const uint32_t w = primary->width;
    const uint32_t h = primary->height;
    std::vector<uint8_t> orm(static_cast<size_t>(w) * h * 4u, 255u);
    auto sample_ch = [&](const std::optional<gs::TextureImage>& img, uint32_t x, uint32_t y, uint8_t def) -> uint8_t {
        if (!img || !img->IsValid()) return def;
        uint32_t sx = (img->width == w) ? x : std::min(img->width - 1u, (x * img->width) / w);
        uint32_t sy = (img->height == h) ? y : std::min(img->height - 1u, (y * img->height) / h);
        return img->rgba8[(static_cast<size_t>(sy) * img->width + sx) * 4u];
    };
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            uint8_t* dst = orm.data() + (static_cast<size_t>(y) * w + x) * 4u;
            dst[0] = sample_ch(ao_img, x, y, 255u);
            dst[1] = sample_ch(rough_img, x, y, 204u);
            dst[2] = sample_ch(metal_img, x, y, 0u);
            dst[3] = 255u;
        }
    }
    const fs::path& primary_path = !plan.primary_file.empty() ? plan.primary_file : plan.aux_file_a;
    auto sha = ComputeFileSha256Hex(primary_path.string(), nullptr);
    out.found = true;
    out.source_sha256 = sha ? *sha : "";
    out.width = w;
    out.height = h;
    out.rgba8 = std::move(orm);
    return out;
}

nlohmann::json SerializePackedTextureDescriptor(const PackedTextureDescriptor& d) {
    nlohmann::json mips_j = nlohmann::json::array();
    for (const auto& m : d.mips) {
        mips_j.push_back({
            {"level", m.level},
            {"width", m.width},
            {"height", m.height},
            {"block_width", m.block_width},
            {"block_height", m.block_height},
            {"byte_offset", m.byte_offset},
            {"byte_size", m.byte_size},
        });
    }
    return {
        {"texture_id", d.texture_id},
        {"source_path", d.source_path},
        {"source_sha256", d.source_sha256},
        {"texture_source", d.texture_source},
        {"gstex_path", d.gstex_path},
        {"gstex_sha256", d.gstex_sha256},
        {"semantic_role", TextureSemanticRoleToString(d.semantic_role)},
        {"compression_format", TextureCompressionFormatToString(d.format)},
        {"color_space", d.color_space},
        {"channel_layout", d.channel_layout},
        {"block_footprint", "4x4"},
        {"bytes_per_block", 16},
        {"base_width", d.base_width},
        {"base_height", d.base_height},
        {"mip_count", d.mip_count},
        {"total_compressed_bytes", d.total_compressed_bytes},
        {"uncompressed_rgba8_bytes", d.uncompressed_rgba8_bytes},
        {"compression_ratio", d.compression_ratio},
        {"gstex_width", d.gstex_width},
        {"gstex_height", d.gstex_height},
        {"gstex_mip_levels", d.gstex_mip_levels},
        {"compressed_bytes", d.compressed_bytes},
        {"uncompressed_bytes", d.uncompressed_bytes},
        {"gstex_compression_ratio", d.gstex_compression_ratio},
        {"mips", std::move(mips_j)},
    };
}

bool AllNonEmptyPrimitivesMissingMappings(const ToolScene& scene) {
    bool saw_non_empty = false;
    for (const auto& p : scene.primitives) {
        if (p.indices.size() < 3) continue;
        saw_non_empty = true;
        if (!p.primitive_mappings.empty()) {
            return false;
        }
    }
    return saw_non_empty;
}

bool ParseMappingEntry(const nlohmann::json& m, ToolPrimitiveMapping& out) {
    if (!m.is_object()) return false;
    out.part_id = m.value("part_id", 0u);
    out.material_id = m.value("material_id", 0u);
    out.semantic_class_id = m.value("semantic_class_id", 0u);
    out.source_road_id = m.value("source_road_id", int64_t{0});
    out.source_lane_id = m.value("source_lane_id", int32_t{0});
    out.elevation_layer = m.value("elevation_layer", int32_t{0});
    return true;
}

// Populate stripped primitive mappings from a sidecar <tile>.primitive_mappings.json
// (for example after Blender glTF round-trip export strips custom primitive extras).
bool ApplyPrimitiveMappingsSidecar(ToolScene& scene, const fs::path& sidecar_path,
                                   std::string* error_out) {
    nlohmann::json sj;
    try {
        std::ifstream ifs(sidecar_path);
        if (!ifs.is_open()) {
            if (error_out) *error_out = "Unable to open sidecar: " + sidecar_path.string();
            return false;
        }
        ifs >> sj;
    } catch (const std::exception& e) {
        if (error_out) {
            *error_out = "Failed parsing primitive_mappings sidecar '" + sidecar_path.string() +
                         "': " + e.what();
        }
        return false;
    }

    if (!sj.is_object() || !sj.contains("primitives") || !sj["primitives"].is_array()) {
        if (error_out) *error_out = "Invalid sidecar schema: missing 'primitives' array";
        return false;
    }

    const auto& sprims = sj["primitives"];
    for (size_t pi = 0; pi < scene.primitives.size(); ++pi) {
        auto& prim = scene.primitives[pi];
        const size_t tri_count = prim.indices.size() / 3;
        if (tri_count == 0) continue;

        std::string mat_name;
        if (prim.material_index >= 0 &&
            static_cast<size_t>(prim.material_index) < scene.materials.size()) {
            mat_name = scene.materials[static_cast<size_t>(prim.material_index)].name;
        }

        const nlohmann::json* matched = nullptr;
        // 1. Prefer exact material/name + triangle_count match.
        for (const auto& sp : sprims) {
            if (!sp.is_object()) continue;
            std::string smat = sp.value("material_name", sp.value("name", std::string("")));
            size_t stri = sp.value(
                "triangle_count",
                (sp.contains("primitive_mappings") && sp["primitive_mappings"].is_array())
                    ? sp["primitive_mappings"].size()
                    : size_t{0});
            if (!mat_name.empty() && smat == mat_name && stri == tri_count) {
                matched = &sp;
                break;
            }
        }
        // 2. Material_name match with uniform_mapping (e.g., after Blender re-ordering / re-triangulation).
        if (!matched && !mat_name.empty()) {
            for (const auto& sp : sprims) {
                if (!sp.is_object()) continue;
                std::string smat = sp.value("material_name", sp.value("name", std::string("")));
                if (smat == mat_name && sp.contains("uniform_mapping") &&
                    sp["uniform_mapping"].is_object()) {
                    matched = &sp;
                    break;
                }
            }
        }
        // 3. Fallback to exact primitive_index match only when material_name is compatible/empty
        //    and triangle_count matches exactly (so reordered/re-triangulated primitives never
        //    inherit wrong semantics from another material).
        if (!matched && pi < sprims.size() && sprims[pi].is_object()) {
            const auto& sp = sprims[pi];
            std::string smat = sp.value("material_name", sp.value("name", std::string("")));
            const bool mat_compatible = mat_name.empty() || smat.empty() || smat == mat_name;
            const bool has_exact_per_tri =
                sp.contains("primitive_mappings") && sp["primitive_mappings"].is_array() &&
                sp["primitive_mappings"].size() == tri_count;
            const bool has_exact_tri_count =
                sp.contains("triangle_count") && sp["triangle_count"].is_number_unsigned() &&
                sp["triangle_count"].get<size_t>() == tri_count;
            if (mat_compatible &&
                (has_exact_per_tri ||
                 (has_exact_tri_count && sp.contains("uniform_mapping") &&
                  sp["uniform_mapping"].is_object()))) {
                matched = &sp;
            }
        }

        if (!matched) continue;

        if (matched->contains("primitive_mappings") && (*matched)["primitive_mappings"].is_array() &&
            (*matched)["primitive_mappings"].size() == tri_count) {
            prim.primitive_mappings.clear();
            prim.primitive_mappings.reserve(tri_count);
            for (const auto& me : (*matched)["primitive_mappings"]) {
                ToolPrimitiveMapping pm{};
                if (!ParseMappingEntry(me, pm)) {
                    if (error_out) *error_out = "Malformed primitive_mapping entry in sidecar";
                    return false;
                }
                prim.primitive_mappings.push_back(pm);
            }
        } else if (matched->contains("uniform_mapping") && (*matched)["uniform_mapping"].is_object()) {
            ToolPrimitiveMapping um{};
            if (!ParseMappingEntry((*matched)["uniform_mapping"], um)) {
                if (error_out) *error_out = "Malformed uniform_mapping entry in sidecar";
                return false;
            }
            prim.primitive_mappings.assign(tri_count, um);
        }
    }
    return true;
}

std::string BuildThirdPartyNoticesText(const fs::path& in_root,
                                       const std::string& map_id,
                                       const std::string& revision) {
    struct AssetNoticeRecord {
        std::string asset_id;
        std::string asset_revision;
        std::string license_name;
        std::string license_version;
        std::string terms_url;
        std::string platform;
        std::string author;
        std::string detail_url;
        std::vector<std::string> obligations;
        std::vector<std::string> restrictions;
    };

    std::vector<AssetNoticeRecord> records;
    std::set<std::string> unique_obligations;
    std::set<std::pair<std::string, std::string>> seen_assets;

    std::error_code ec;
    fs::path assets_dir = in_root / "assets";
    if (fs::is_directory(assets_dir, ec)) {
        std::vector<fs::path> manifest_paths;
        for (const auto& entry : fs::recursive_directory_iterator(assets_dir, ec)) {
            if (entry.is_regular_file(ec) && entry.path().filename() == "asset.json") {
                manifest_paths.push_back(entry.path());
            }
        }
        std::sort(manifest_paths.begin(), manifest_paths.end());

        for (const auto& mp : manifest_paths) {
            try {
                nlohmann::json mj;
                std::ifstream ifs(mp);
                ifs >> mj;
                if (!mj.is_object()) continue;

                AssetNoticeRecord rec;
                if (mj.contains("identity") && mj["identity"].is_object()) {
                    rec.asset_id = mj["identity"].value("asset_id", std::string(""));
                    rec.asset_revision = mj["identity"].value("revision", std::string(""));
                }
                if (rec.asset_id.empty()) {
                    rec.asset_id = mp.parent_path().filename().string();
                }
                if (!seen_assets.insert({rec.asset_id, rec.asset_revision}).second) {
                    continue;
                }
                if (mj.contains("source") && mj["source"].is_object()) {
                    const auto& src = mj["source"];
                    rec.platform = src.value("platform", std::string(""));
                    rec.author = src.value("author", std::string(""));
                    rec.detail_url = src.value("detail_url", std::string(""));
                }
                if (mj.contains("rights") && mj["rights"].is_object()) {
                    const auto& rights = mj["rights"];
                    rec.license_name = rights.value("license_name", std::string("unspecified"));
                    rec.license_version = rights.value("license_version", std::string(""));
                    rec.terms_url = rights.value("terms_url", std::string(""));
                    if (rights.contains("obligations") && rights["obligations"].is_array()) {
                        for (const auto& ob : rights["obligations"]) {
                            if (ob.is_string() && !ob.get<std::string>().empty()) {
                                rec.obligations.push_back(ob.get<std::string>());
                                unique_obligations.insert(ob.get<std::string>());
                            }
                        }
                    }
                    if (rights.contains("restrictions") && rights["restrictions"].is_array()) {
                        for (const auto& rs : rights["restrictions"]) {
                            if (rs.is_string() && !rs.get<std::string>().empty()) {
                                rec.restrictions.push_back(rs.get<std::string>());
                            }
                        }
                    }
                }
                records.push_back(std::move(rec));
            } catch (const std::exception&) {
                // Skip unreadable manifest without crashing packaging.
            }
        }
    }

    std::sort(records.begin(), records.end(),
              [](const AssetNoticeRecord& a, const AssetNoticeRecord& b) {
                  if (a.asset_id != b.asset_id) return a.asset_id < b.asset_id;
                  return a.asset_revision < b.asset_revision;
              });

    std::ostringstream oss;
    oss << "Map ID: " << map_id << "\n"
        << "Revision: " << revision << "\n"
        << "Generated by gs-sim offline asset_compiler 1.1.0 (with meshoptimizer)\n"
        << "All bundled assets verified for relative self-containment and SHA-256 integrity.\n\n"
        << "=== Bundled Third-Party Asset Licenses & Attribution Obligations ===\n";

    if (records.empty()) {
        oss << "No external third-party asset manifests bundled in this map package.\n";
    } else {
        for (const auto& r : records) {
            oss << "- Asset: " << r.asset_id;
            if (!r.asset_revision.empty()) oss << "@" << r.asset_revision;
            oss << "\n";
            oss << "  License: " << r.license_name;
            if (!r.license_version.empty()) oss << " " << r.license_version;
            if (!r.terms_url.empty()) oss << " (" << r.terms_url << ")";
            oss << "\n";
            if (!r.platform.empty() || !r.author.empty() || !r.detail_url.empty()) {
                oss << "  Source: " << r.platform;
                if (!r.author.empty()) oss << " / " << r.author;
                if (!r.detail_url.empty()) oss << " (" << r.detail_url << ")";
                oss << "\n";
            }
            for (const auto& ob : r.obligations) {
                oss << "  Obligation: " << ob << "\n";
            }
            for (const auto& rs : r.restrictions) {
                oss << "  Restriction: " << rs << "\n";
            }
        }
        if (!unique_obligations.empty()) {
            oss << "\n=== Aggregated Attribution Obligations ===\n";
            for (const auto& ob : unique_obligations) {
                oss << "* " << ob << "\n";
            }
        }
    }
    return oss.str();
}

bool CollectBundledFiles(const fs::path& root, nlohmann::json& files_out,
                         std::string* error_out) {
    files_out = nlohmann::json::array();
    std::vector<std::string> rels;
    std::error_code ec;
    for (const auto& entry : fs::recursive_directory_iterator(root, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        std::string rel = NormalizeRelativePath(fs::relative(entry.path(), root, ec).generic_string());
        if (rel == "map.json") continue;
        rels.push_back(rel);
    }
    if (ec) {
        if (error_out) *error_out = "Error scanning staged map directory: " + ec.message();
        return false;
    }
    std::sort(rels.begin(), rels.end());

    for (size_t i = 0; i < rels.size(); ++i) {
        const auto& rel = rels[i];
        std::string resolved;
        if (!IsRelativePathSafeWithinRoot(root.string(), rel, &resolved, error_out)) {
            return false;
        }
        auto sha = ComputeFileSha256Hex(resolved, error_out);
        if (!sha) return false;
        uint64_t sz = fs::file_size(resolved, ec);
        files_out.push_back({
            {"id", "file_" + std::to_string(i)},
            {"path", rel},
            {"sha256", *sha},
            {"size_bytes", sz},
            {"role", InferFileRole(rel)},
            {"required", true},
        });
    }
    return true;
}

}  // namespace

PackedTextureDescriptor BuildTextureCompressionDescriptor(const std::string& texture_id,
                                                          const std::string& source_path,
                                                          const std::string& source_sha256,
                                                          TextureSemanticRole role,
                                                          uint32_t base_width,
                                                          uint32_t base_height) {
    PackedTextureDescriptor desc;
    desc.texture_id = texture_id;
    desc.source_path = source_path;
    desc.source_sha256 = source_sha256;
    desc.semantic_role = role;
    desc.base_width = std::max<uint32_t>(1u, base_width);
    desc.base_height = std::max<uint32_t>(1u, base_height);

    // Per docs/asset-specification.md:
    // - BaseColor / Emissive: sRGB color space, BC7_SRGB (16 bytes per 4x4 block)
    // - Normal: linear color space, BC5_UNORM (two-channel RG normal compression, 16 bytes per 4x4 block)
    // - ORM (Occlusion/Roughness/Metallic): linear color space, BC7_UNORM (16 bytes per 4x4 block)
    switch (role) {
        case TextureSemanticRole::kBaseColor:
        case TextureSemanticRole::kEmissive:
            desc.format = TextureCompressionFormat::kBC7_SRGB;
            desc.color_space = "sRGB";
            desc.channel_layout = "R=red,G=green,B=blue,A=alpha";
            break;
        case TextureSemanticRole::kNormal:
            desc.format = TextureCompressionFormat::kBC5_UNORM;
            desc.color_space = "linear";
            desc.channel_layout = "R=normal_x,G=normal_y";
            break;
        case TextureSemanticRole::kRoughnessMetallicAo:
            desc.format = TextureCompressionFormat::kBC7_UNORM;
            desc.color_space = "linear";
            desc.channel_layout = "R=occlusion,G=roughness,B=metallic";
            break;
    }

    constexpr uint64_t kBytesPerBlock = 16;  // BC7 and BC5 both use 128-bit (16-byte) 4x4 blocks.
    uint32_t w = desc.base_width;
    uint32_t h = desc.base_height;
    uint32_t level = 0;
    uint64_t offset = 0;
    uint64_t uncompressed_total = 0;

    while (true) {
        uint32_t bw = (w + 3u) / 4u;
        uint32_t bh = (h + 3u) / 4u;
        uint64_t byte_size = static_cast<uint64_t>(bw) * static_cast<uint64_t>(bh) * kBytesPerBlock;

        MipLevelDescriptor mip;
        mip.level = level;
        mip.width = w;
        mip.height = h;
        mip.block_width = bw;
        mip.block_height = bh;
        mip.byte_offset = offset;
        mip.byte_size = byte_size;
        desc.mips.push_back(mip);

        offset += byte_size;
        uncompressed_total += static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 4u;

        if (w == 1u && h == 1u) break;
        w = std::max<uint32_t>(1u, w >> 1u);
        h = std::max<uint32_t>(1u, h >> 1u);
        ++level;
    }

    desc.mip_count = static_cast<uint32_t>(desc.mips.size());
    desc.total_compressed_bytes = offset;
    desc.uncompressed_rgba8_bytes = uncompressed_total;
    desc.compression_ratio =
        offset > 0 ? static_cast<double>(uncompressed_total) / static_cast<double>(offset) : 1.0;
    return desc;
}

MapPackageResult PackageStandaloneMap(const std::string& input_dir,
                                      const std::string& output_dir,
                                      const MapPackageOptions& options) {
    MapPackageResult res;
    std::error_code ec;
    fs::path in_root(input_dir);
    if (!fs::is_directory(in_root, ec)) {
        res.error = "Input map directory does not exist: " + input_dir;
        return res;
    }

    if (!CheckNoEscapingSymlinksInTree(in_root, &res.error)) {
        return res;
    }

    // Read editor/scene.json and roads/road_network.json
    fs::path scene_path = in_root / "editor" / "scene.json";
    if (!fs::exists(scene_path)) {
        res.error = "Missing required editor/scene.json in " + input_dir;
        return res;
    }
    nlohmann::json scene_j;
    try {
        std::ifstream ifs(scene_path);
        ifs >> scene_j;
    } catch (const std::exception& e) {
        res.error = std::string("Failed parsing editor/scene.json: ") + e.what();
        return res;
    }

    std::string map_id = options.map_id.empty()
                             ? scene_j.value("map_id", in_root.filename().string())
                             : options.map_id;
    float tile_size_m = scene_j.value("tile_size_m", 256.0f);

    nlohmann::json road_net_j;
    fs::path road_net_src = in_root / "roads" / "road_network.json";
    if (!fs::exists(road_net_src)) {
        road_net_src = in_root / "runtime" / "roads" / "road_network.json";
    }
    if (!fs::exists(road_net_src)) {
        res.error = "Missing road_network.json in input map directory";
        return res;
    }
    try {
        std::ifstream ifs(road_net_src);
        ifs >> road_net_j;
    } catch (const std::exception& e) {
        res.error = std::string("Failed parsing road_network.json: ") + e.what();
        return res;
    }

    // Create isolated atomic staging directory
    fs::path staging = MakeStagingDir(output_dir);
    fs::remove_all(staging, ec);
    fs::create_directories(staging / "editor", ec);
    fs::create_directories(staging / "assets", ec);
    fs::create_directories(staging / "runtime" / "tiles", ec);
    fs::create_directories(staging / "runtime" / "roads", ec);
    fs::create_directories(staging / "runtime" / "collision", ec);
    fs::create_directories(staging / "runtime" / "sensor_proxies", ec);
    fs::create_directories(staging / "runtime" / "semantics", ec);
    fs::create_directories(staging / "runtime" / "textures", ec);
    fs::create_directories(staging / "reports", ec);
    fs::create_directories(staging / "notices", ec);

    auto cleanup_staging = [&]() {
        std::error_code cec;
        fs::remove_all(staging, cec);
    };

    // Copy road_network.json into runtime/roads/
    fs::copy_file(road_net_src, staging / "runtime" / "roads" / "road_network.json",
                  fs::copy_options::overwrite_existing, ec);

    // Copy source .xodr if present and compute source_map_digest
    std::string road_source_rel;
    std::string source_map_digest;
    std::string xodr_hint = scene_j.value("source_xodr", std::string(""));
    if (!xodr_hint.empty()) {
        std::string resolved_xodr;
        if (!IsRelativePathSafeWithinRoot(in_root.string(), xodr_hint, &resolved_xodr, &res.error)) {
            cleanup_staging();
            return res;
        }
        if (fs::exists(resolved_xodr)) {
            road_source_rel = NormalizeRelativePath(fs::path(xodr_hint).filename().string());
            fs::copy_file(resolved_xodr, staging / road_source_rel,
                          fs::copy_options::overwrite_existing, ec);
            auto dig = ComputeFileSha256Hex((staging / road_source_rel).string(), &res.error);
            if (!dig) {
                cleanup_staging();
                return res;
            }
            source_map_digest = *dig;
        }
    }
    if (source_map_digest.empty()) {
        auto dig = ComputeFileSha256Hex((staging / "runtime" / "roads" / "road_network.json").string(),
                                        &res.error);
        if (!dig) {
            cleanup_staging();
            return res;
        }
        source_map_digest = *dig;
    }

    // Copy editor files (whitebox, anchors, exclusions, generation.yaml) with path-safety check
    for (const auto& entry : fs::directory_iterator(in_root / "editor", ec)) {
        if (!entry.is_regular_file(ec)) continue;
        std::string fname = entry.path().filename().string();
        if (fname == "scene.json") continue;  // Written after path-rewriting below
        std::string rel = "editor/" + fname;
        if (!CopyFileSafely(in_root, rel, staging, rel, &res.error)) {
            cleanup_staging();
            return res;
        }
    }

    // Copy reports if present
    if (fs::is_directory(in_root / "reports")) {
        for (const auto& entry : fs::directory_iterator(in_root / "reports", ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string rel = "reports/" + entry.path().filename().string();
            if (!CopyFileSafely(in_root, rel, staging, rel, &res.error)) {
                cleanup_staging();
                return res;
            }
        }
    }

    // Intra-map asset deduplication (if input has assets/ directory)
    std::map<std::string, std::string> sha_to_canonical_asset;
    std::map<std::string, std::string> orig_to_canonical_asset;
    nlohmann::json dedup_assets_json = nlohmann::json::array();
    if (fs::is_directory(in_root / "assets")) {
        std::vector<fs::path> asset_files;
        for (const auto& entry : fs::recursive_directory_iterator(in_root / "assets", ec)) {
            if (entry.is_regular_file(ec)) asset_files.push_back(entry.path());
        }
        std::sort(asset_files.begin(), asset_files.end());
        for (const auto& af : asset_files) {
            std::string rel = NormalizeRelativePath(fs::relative(af, in_root, ec).generic_string());
            std::string resolved;
            if (!IsRelativePathSafeWithinRoot(in_root.string(), rel, &resolved, &res.error)) {
                cleanup_staging();
                return res;
            }
            auto sha = ComputeFileSha256Hex(resolved, &res.error);
            if (!sha) {
                cleanup_staging();
                return res;
            }
            auto it = sha_to_canonical_asset.find(*sha);
            if (it == sha_to_canonical_asset.end()) {
                if (!CopyFileSafely(in_root, rel, staging, rel, &res.error)) {
                    cleanup_staging();
                    return res;
                }
                sha_to_canonical_asset[*sha] = rel;
                orig_to_canonical_asset[rel] = rel;
                dedup_assets_json.push_back({
                    {"canonical_path", rel},
                    {"sha256", *sha},
                    {"reference_count", 1},
                });
            } else {
                orig_to_canonical_asset[rel] = it->second;
                for (auto& da : dedup_assets_json) {
                    if (da["sha256"] == *sha) {
                        da["reference_count"] = da["reference_count"].get<int>() + 1;
                    }
                }
            }
        }
    }

    // Compile each tile: validate GLB & primitive mappings, emit LOD0/LOD1/collision/ranging proxies
    if (!scene_j.contains("tiles") || !scene_j["tiles"].is_array() || scene_j["tiles"].empty()) {
        res.error = "editor/scene.json contains no tiles";
        cleanup_staging();
        return res;
    }

    nlohmann::json chunks_json = nlohmann::json::array();
    nlohmann::json semantics_summary = {
        {"schema_version", 1},
        {"map_id", map_id},
        {"chunks", nlohmann::json::array()},
    };

    nlohmann::json rewritten_scene = scene_j;
    rewritten_scene["tiles"] = nlohmann::json::array();
    if (rewritten_scene.contains("instances") && rewritten_scene["instances"].is_array()) {
        for (auto& inst : rewritten_scene["instances"]) {
            if (inst.contains("asset_path") && inst["asset_path"].is_string()) {
                std::string ap = NormalizeRelativePath(inst["asset_path"].get<std::string>());
                std::string dummy;
                if (!IsRelativePathSafeWithinRoot(in_root.string(), ap, &dummy, &res.error)) {
                    cleanup_staging();
                    return res;
                }
                auto dit = orig_to_canonical_asset.find(ap);
                inst["asset_path"] = (dit != orig_to_canonical_asset.end()) ? dit->second : ap;
            }
        }
    }

    size_t total_tris = 0;
    std::set<std::string> discovered_material_names;
    for (const auto& t : scene_j["tiles"]) {
        int32_t tx = t.value("tile_x", 0);
        int32_t ty = t.value("tile_y", 0);
        std::string chunk_id = t.value("chunk_id",
                                       "tile_" + std::to_string(tx) + "_" + std::to_string(ty));
        std::string src_glb_rel = t.value("glb_path", std::string(""));
        std::string resolved_glb;
        if (!IsRelativePathSafeWithinRoot(in_root.string(), src_glb_rel, &resolved_glb, &res.error)) {
            cleanup_staging();
            return res;
        }

        // Strict validation: MUST reject missing or incomplete primitive mappings before publishing!
        // First load & validate GLB structure without requiring embedded mappings; ONLY if ALL
        // non-empty primitives had their mappings stripped (e.g. Blender glTF export round-trip),
        // load a companion <tile>.primitive_mappings.json sidecar before strict mapping validation.
        AssetValidationOptions vopts;
        vopts.category_key = "road";
        vopts.lod_level = 0;
        vopts.enforce_naming = false;
        vopts.enforce_budget = false;
        vopts.require_primitive_mappings = true;

        AssetValidationOptions load_opts = vopts;
        load_opts.require_primitive_mappings = false;

        ToolScene tile_scene;
        auto vr = ValidateAssetFile(resolved_glb, load_opts, &tile_scene);
        if (!vr.ok) {
            res.error = "Tile '" + chunk_id + "' failed validation: " + vr.error;
            cleanup_staging();
            return res;
        }

        if (AllNonEmptyPrimitivesMissingMappings(tile_scene)) {
            fs::path sidecar_path;
            std::string explicit_sidecar = t.value("primitive_mappings_path", std::string(""));
            if (!explicit_sidecar.empty()) {
                std::string resolved_sidecar;
                if (!IsRelativePathSafeWithinRoot(in_root.string(), explicit_sidecar,
                                                  &resolved_sidecar, &res.error)) {
                    cleanup_staging();
                    return res;
                }
                if (fs::is_regular_file(resolved_sidecar)) {
                    sidecar_path = resolved_sidecar;
                }
            }
            if (sidecar_path.empty()) {
                fs::path glb_p(resolved_glb);
                fs::path cand = glb_p.parent_path() / (glb_p.stem().string() + ".primitive_mappings.json");
                if (fs::is_regular_file(cand)) {
                    sidecar_path = cand;
                }
            }
            if (!sidecar_path.empty()) {
                std::string sidecar_err;
                if (!ApplyPrimitiveMappingsSidecar(tile_scene, sidecar_path, &sidecar_err)) {
                    res.error = "Tile '" + chunk_id + "' sidecar primitive_mappings failed: " + sidecar_err;
                    cleanup_staging();
                    return res;
                }
            }
        }

        auto strict_vr = ValidateToolScene(tile_scene, vopts);
        if (!strict_vr.ok) {
            res.error = "Tile '" + chunk_id + "' failed validation: " + strict_vr.error;
            cleanup_staging();
            return res;
        }

        bool added_referenced_mat = false;
        for (const auto& prim : tile_scene.primitives) {
            if (prim.indices.size() < 3) continue;
            if (prim.material_index >= 0 &&
                static_cast<size_t>(prim.material_index) < tile_scene.materials.size()) {
                const auto& mname = tile_scene.materials[static_cast<size_t>(prim.material_index)].name;
                if (!mname.empty()) {
                    discovered_material_names.insert(mname);
                    added_referenced_mat = true;
                }
            }
        }
        if (!added_referenced_mat) {
            for (const auto& mat : tile_scene.materials) {
                if (!mat.name.empty()) {
                    discovered_material_names.insert(mat.name);
                }
            }
        }

        auto compiled = CompileMeshHierarchy(tile_scene, true);
        if (!compiled.ok) {
            res.error = "Tile '" + chunk_id + "' failed compilation: " + compiled.error;
            cleanup_staging();
            return res;
        }

        std::string vis_lod0_rel = "runtime/tiles/" + chunk_id + ".glb";
        std::string vis_lod1_rel = "runtime/tiles/" + chunk_id + "_lod1.glb";
        std::string vis_lod2_rel = "runtime/tiles/" + chunk_id + "_lod2.glb";
        std::string col_rel = "runtime/collision/" + chunk_id + "_collision.glb";
        std::string rng_rel = "runtime/sensor_proxies/" + chunk_id + "_ranging.glb";

        if (!WriteGlb(compiled.lod0, (staging / vis_lod0_rel).string(), &res.error) ||
            !WriteGlb(compiled.lod1, (staging / vis_lod1_rel).string(), &res.error) ||
            !WriteGlb(compiled.lod2, (staging / vis_lod2_rel).string(), &res.error) ||
            !WriteGlb(compiled.collision_proxy, (staging / col_rel).string(), &res.error) ||
            !WriteGlb(compiled.ranging_proxy, (staging / rng_rel).string(), &res.error)) {
            cleanup_staging();
            return res;
        }

        // Copy tile meta if present
        std::string meta_rel = t.value("meta_path", std::string(""));
        if (!meta_rel.empty()) {
            std::string dst_meta_rel = "runtime/tiles/" + chunk_id + ".meta.json";
            if (!CopyFileSafely(in_root, meta_rel, staging, dst_meta_rel, &res.error)) {
                cleanup_staging();
                return res;
            }
        }

        auto vis_sha = ComputeFileSha256Hex((staging / vis_lod0_rel).string(), &res.error);
        auto col_sha = ComputeFileSha256Hex((staging / col_rel).string(), &res.error);
        auto rng_sha = ComputeFileSha256Hex((staging / rng_rel).string(), &res.error);
        if (!vis_sha || !col_sha || !rng_sha) {
            cleanup_staging();
            return res;
        }

        chunks_json.push_back({
            {"tile_x", tx},
            {"tile_y", ty},
            {"chunk_id", chunk_id},
            {"visual_path", vis_lod0_rel},
            {"visual_lod1_path", vis_lod1_rel},
            {"visual_lod2_path", vis_lod2_rel},
            {"collision_path", col_rel},
            {"ranging_path", rng_rel},
            {"sha256", *vis_sha},
            {"collision_sha256", *col_sha},
            {"ranging_sha256", *rng_sha},
            {"lod0_triangles", compiled.lod0_triangles},
            {"lod1_triangles", compiled.lod1_triangles},
            {"lod2_triangles", compiled.lod2_triangles},
            {"collision_triangles", compiled.collision_triangles},
            {"ranging_triangles", compiled.ranging_triangles},
            {"meshlet_count", compiled.lod0_stats.meshlet_count},
            {"acmr_before", compiled.lod0_stats.acmr_before},
            {"acmr_after", compiled.lod0_stats.acmr_after},
            {"required", true},
        });

        // Record semantic/part correspondence table summary
        std::set<uint32_t> parts, mats, sems;
        for (const auto& p : compiled.lod0.primitives) {
            for (const auto& pm : p.primitive_mappings) {
                parts.insert(pm.part_id);
                mats.insert(pm.material_id);
                sems.insert(pm.semantic_class_id);
            }
        }
        semantics_summary["chunks"].push_back({
            {"chunk_id", chunk_id},
            {"triangle_count", compiled.lod0_triangles},
            {"part_ids", std::vector<uint32_t>(parts.begin(), parts.end())},
            {"material_ids", std::vector<uint32_t>(mats.begin(), mats.end())},
            {"semantic_class_ids", std::vector<uint32_t>(sems.begin(), sems.end())},
            {"mappings_complete", true},
        });

        rewritten_scene["tiles"].push_back({
            {"chunk_id", chunk_id},
            {"tile_x", tx},
            {"tile_y", ty},
            {"glb_path", vis_lod0_rel},
            {"meta_path", "runtime/tiles/" + chunk_id + ".meta.json"},
            {"triangle_count", compiled.lod0_triangles},
        });

        total_tris += compiled.lod0_triangles;
    }

    // Pack pure-CPU mipmap chains & real BC7 (color/ORM) / BC5 (normal) .gstex binary files.
    constexpr uint32_t kSynthesizedTileDim = 128u;
    const fs::path asset_lib_dir = DiscoverAssetLibraryDir(options.asset_library_dir, in_root);
    std::vector<PackedTextureDescriptor> packed_textures;
    std::set<std::string> used_gstex_names;
    struct CachedEncodedGsTex {
        gs::GsTexImage gstex;
        std::string source_sha256;
        std::string emitted_gstex_rel;
        std::string emitted_gstex_sha256;
        fs::path disk_cache_file;
    };
    std::map<std::string, CachedEncodedGsTex> encoded_gstex_cache;
    size_t asset_library_texture_count = 0;

    fs::path disk_gstex_cache_dir;
    {
        std::error_code ec;
        const char* env_cache = std::getenv("GS_GSTEX_CACHE_DIR");
        if (env_cache && (std::string(env_cache) == "none" || std::string(env_cache) == "0")) {
            disk_gstex_cache_dir.clear();
        } else if (env_cache && env_cache[0] != '\0') {
            disk_gstex_cache_dir = fs::path(env_cache);
        } else {
            fs::path tmp_base = fs::temp_directory_path(ec);
            if (!ec && !tmp_base.empty()) {
                disk_gstex_cache_dir = tmp_base / "gs_sim_gstex_cache_v2";
            }
        }
        if (!disk_gstex_cache_dir.empty()) {
            fs::create_directories(disk_gstex_cache_dir, ec);
            if (ec) disk_gstex_cache_dir.clear();
        }
    }

    auto emit_gstex_for_descriptor = [&](PackedTextureDescriptor& td,
                                         const AssetLibTexturePlan* asset_plan) -> bool {
        gs::BcFormat bc_fmt = ToGsBcFormat(td.format);
        std::string tex_source = "procedural_fallback";
        std::string cache_key;
        CachedEncodedGsTex* cache_entry_ptr = nullptr;
        gs::GsTexImage local_gstex;
        const gs::GsTexImage* gstex_ptr = nullptr;
        uint32_t enc_w = kSynthesizedTileDim;
        uint32_t enc_h = kSynthesizedTileDim;

        if (asset_plan && asset_plan->found) {
            cache_key = asset_plan->cache_key + "|" + std::to_string(static_cast<int>(bc_fmt));
            auto cit = encoded_gstex_cache.find(cache_key);
            if (cit != encoded_gstex_cache.end()) {
                cache_entry_ptr = &cit->second;
                gstex_ptr = &cache_entry_ptr->gstex;
                enc_w = cache_entry_ptr->gstex.header.width;
                enc_h = cache_entry_ptr->gstex.header.height;
                td.source_path = asset_plan->logical_source_path;
                if (!cache_entry_ptr->source_sha256.empty()) {
                    td.source_sha256 = cache_entry_ptr->source_sha256;
                }
                tex_source = "asset_library";
            } else {
                // Content-addressed on-disk .gstex bake cache keyed by source file SHA-256 + max_dim + BcFormat.
                std::string primary_sha;
                fs::path disk_cache_file;
                if (!disk_gstex_cache_dir.empty()) {
                    const fs::path& main_f =
                        !asset_plan->primary_file.empty() ? asset_plan->primary_file : asset_plan->aux_file_a;
                    auto s_main = !main_f.empty() ? ComputeFileSha256Hex(main_f.string(), nullptr) : std::nullopt;
                    auto s_a = !asset_plan->aux_file_a.empty()
                                   ? ComputeFileSha256Hex(asset_plan->aux_file_a.string(), nullptr)
                                   : std::nullopt;
                    auto s_b = !asset_plan->aux_file_b.empty()
                                   ? ComputeFileSha256Hex(asset_plan->aux_file_b.string(), nullptr)
                                   : std::nullopt;
                    if (s_main) {
                        primary_sha = *s_main;
                        std::string key_material =
                            "gstex_v2|" + primary_sha + "|" + (s_a ? *s_a : "") + "|" + (s_b ? *s_b : "") +
                            "|" + std::to_string(static_cast<int>(asset_plan->pack_orm_channels)) +
                            "|" + std::to_string(options.max_texture_dim) +
                            "|" + std::to_string(static_cast<int>(bc_fmt));
                        disk_cache_file = disk_gstex_cache_dir / (ComputeStringSha256Hex(key_material) + ".gstex");
                        std::error_code ec;
                        if (fs::is_regular_file(disk_cache_file, ec) &&
                            gs::LoadGsTex(disk_cache_file.string(), local_gstex, nullptr)) {
                            enc_w = local_gstex.header.width;
                            enc_h = local_gstex.header.height;
                            td.source_path = asset_plan->logical_source_path;
                            td.source_sha256 = primary_sha;
                            CachedEncodedGsTex entry;
                            entry.gstex = std::move(local_gstex);
                            entry.source_sha256 = primary_sha;
                            entry.disk_cache_file = disk_cache_file;
                            auto [it, _] = encoded_gstex_cache.emplace(cache_key, std::move(entry));
                            cache_entry_ptr = &it->second;
                            gstex_ptr = &cache_entry_ptr->gstex;
                            tex_source = "asset_library";
                        }
                    }
                }

                if (!gstex_ptr) {
                    ResolvedAssetLibTexture loaded_ext = LoadAssetLibTexturePlan(*asset_plan, options.max_texture_dim);
                    if (loaded_ext.found && !loaded_ext.rgba8.empty()) {
                        enc_w = loaded_ext.width;
                        enc_h = loaded_ext.height;
                        td.source_path = loaded_ext.logical_source_path;
                        if (!loaded_ext.source_sha256.empty()) {
                            td.source_sha256 = loaded_ext.source_sha256;
                        }
                        if (!gs::EncodeRgbaToGsTex(loaded_ext.rgba8.data(), enc_w, enc_h, bc_fmt,
                                                   local_gstex, /*generate_mips=*/true)) {
                            res.error = "Failed BC5/BC7 .gstex encoding for texture '" + td.texture_id + "'";
                            return false;
                        }
                        fs::path saved_cache_path;
                        if (!disk_cache_file.empty()) {
                            std::error_code ec;
                            uint64_t tmp_id = g_staging_counter.fetch_add(1);
                            fs::path tmp_cache = disk_cache_file;
                            tmp_cache += ".tmp." + std::to_string(tmp_id);
                            if (gs::SaveGsTex(tmp_cache.string(), local_gstex, nullptr)) {
                                fs::rename(tmp_cache, disk_cache_file, ec);
                                if (!ec) {
                                    saved_cache_path = disk_cache_file;
                                } else {
                                    fs::remove(tmp_cache, ec);
                                }
                            }
                        }
                        CachedEncodedGsTex entry;
                        entry.gstex = std::move(local_gstex);
                        entry.source_sha256 = loaded_ext.source_sha256;
                        entry.disk_cache_file = saved_cache_path;
                        auto [it, _] = encoded_gstex_cache.emplace(cache_key, std::move(entry));
                        cache_entry_ptr = &it->second;
                        gstex_ptr = &cache_entry_ptr->gstex;
                        tex_source = "asset_library";
                    }
                }
            }
        }

        if (!gstex_ptr && !td.source_path.empty() && HasDecodableLdrExtension(td.source_path)) {
            std::string resolved_src;
            if (IsRelativePathSafeWithinRoot(in_root.string(), td.source_path, &resolved_src, nullptr) &&
                fs::is_regular_file(resolved_src)) {
                cache_key = "BUNDLED|" + resolved_src + "|" + std::to_string(options.max_texture_dim) +
                            "|" + std::to_string(static_cast<int>(bc_fmt));
                auto cit = encoded_gstex_cache.find(cache_key);
                if (cit != encoded_gstex_cache.end()) {
                    cache_entry_ptr = &cit->second;
                    gstex_ptr = &cache_entry_ptr->gstex;
                    enc_w = gstex_ptr->header.width;
                    enc_h = gstex_ptr->header.height;
                    tex_source = "bundled_asset";
                } else {
                    bool is_srgb = (td.format == TextureCompressionFormat::kBC7_SRGB);
                    auto loaded = gs::LoadLdrTexture(resolved_src, is_srgb, options.max_texture_dim, nullptr);
                    if (loaded && loaded->IsValid()) {
                        enc_w = loaded->width;
                        enc_h = loaded->height;
                        if (!gs::EncodeRgbaToGsTex(loaded->rgba8.data(), enc_w, enc_h, bc_fmt,
                                                   local_gstex, /*generate_mips=*/true)) {
                            res.error = "Failed BC5/BC7 .gstex encoding for texture '" + td.texture_id + "'";
                            return false;
                        }
                        CachedEncodedGsTex entry;
                        entry.gstex = std::move(local_gstex);
                        auto [it, _] = encoded_gstex_cache.emplace(cache_key, std::move(entry));
                        cache_entry_ptr = &it->second;
                        gstex_ptr = &cache_entry_ptr->gstex;
                        tex_source = "bundled_asset";
                    }
                }
            }
        }

        if (!gstex_ptr) {
            enc_w = kSynthesizedTileDim;
            enc_h = kSynthesizedTileDim;
            std::vector<uint8_t> src_rgba =
                SynthesizeDeterministicPbrTile(td.texture_id, td.semantic_role, enc_w, enc_h);
            if (!gs::EncodeRgbaToGsTex(src_rgba.data(), enc_w, enc_h, bc_fmt, local_gstex, /*generate_mips=*/true)) {
                res.error = "Failed BC5/BC7 .gstex encoding for texture '" + td.texture_id + "'";
                return false;
            }
            gstex_ptr = &local_gstex;
            tex_source = "procedural_fallback";
        }

        // Always align descriptor base_width/base_height/mip_count with actual encoded .gstex dimensions.
        td = BuildTextureCompressionDescriptor(
            td.texture_id, td.source_path, td.source_sha256, td.semantic_role, enc_w, enc_h);
        td.texture_source = tex_source;

        if (cache_entry_ptr && !cache_entry_ptr->emitted_gstex_rel.empty()) {
            // Intra-map deduplication: reuse canonical .gstex binary already emitted into runtime/textures/.
            td.gstex_path = cache_entry_ptr->emitted_gstex_rel;
            td.gstex_sha256 = cache_entry_ptr->emitted_gstex_sha256;
        } else {
            std::string base_name = SanitizeTextureFilename(td.texture_id);
            std::string unique_name = base_name;
            uint32_t suffix = 1u;
            while (!used_gstex_names.insert(unique_name).second) {
                unique_name = base_name + "_" + std::to_string(suffix++);
            }
            std::string gstex_rel = "runtime/textures/" + unique_name + ".gstex";
            fs::path gstex_abs = staging / gstex_rel;
            std::error_code copy_ec;
            bool copied_from_cache = false;
            if (cache_entry_ptr && !cache_entry_ptr->disk_cache_file.empty() &&
                fs::is_regular_file(cache_entry_ptr->disk_cache_file, copy_ec)) {
                fs::create_directories(gstex_abs.parent_path(), copy_ec);
                copied_from_cache = fs::copy_file(
                    cache_entry_ptr->disk_cache_file, gstex_abs,
                    fs::copy_options::overwrite_existing, copy_ec);
            }
            if (!copied_from_cache) {
                if (!gs::SaveGsTex(gstex_abs.string(), *gstex_ptr, &res.error)) {
                    return false;
                }
            }
            auto gsha = ComputeFileSha256Hex(gstex_abs.string(), &res.error);
            if (!gsha) {
                return false;
            }
            td.gstex_path = gstex_rel;
            td.gstex_sha256 = *gsha;
            if (cache_entry_ptr) {
                cache_entry_ptr->emitted_gstex_rel = gstex_rel;
                cache_entry_ptr->emitted_gstex_sha256 = *gsha;
            }
        }

        td.gstex_width = gstex_ptr->header.width;
        td.gstex_height = gstex_ptr->header.height;
        td.gstex_mip_levels = gstex_ptr->header.mip_levels;
        td.compressed_bytes = gstex_ptr->header.payload_bytes;
        td.uncompressed_bytes = gstex_ptr->UncompressedRgba8Bytes();
        td.gstex_compression_ratio = gstex_ptr->CompressionRatio();
        if (td.texture_source == "asset_library") {
            ++asset_library_texture_count;
        }
        return true;
    };

    for (const auto& da : dedup_assets_json) {
        std::string canonical_path = da.value("canonical_path", std::string(""));
        std::string sha = da.value("sha256", std::string(""));
        if (!canonical_path.empty() &&
            (HasTextureExtension(canonical_path) ||
             canonical_path.find("/textures/") != std::string::npos)) {
            TextureSemanticRole role = InferTextureRoleFromPath(canonical_path);
            std::string tex_id = fs::path(canonical_path).stem().string();
            PackedTextureDescriptor td = BuildTextureCompressionDescriptor(
                tex_id, canonical_path, sha, role, kSynthesizedTileDim, kSynthesizedTileDim);
            if (!emit_gstex_for_descriptor(td, nullptr)) {
                cleanup_staging();
                return res;
            }
            packed_textures.push_back(std::move(td));
        }
    }
    // Resolve real 1K/2K PBR textures from asset_library/ for discovered tile materials
    // and pack them via BC7 (baseColor/ORM) and BC5 (normal) .gstex; fall back to
    // deterministic procedural tiles ONLY when no matching texture exists in asset_library/.
    if (discovered_material_names.empty()) {
        discovered_material_names.insert("road_asphalt");
    }
    for (const auto& mat_name : discovered_material_names) {
        struct ChannelSpec {
            std::string suffix;
            TextureSemanticRole role;
        };
        const ChannelSpec specs[3] = {
            {"_base_color", TextureSemanticRole::kBaseColor},
            {"_normal", TextureSemanticRole::kNormal},
            {"_orm", TextureSemanticRole::kRoughnessMetallicAo},
        };
        for (const auto& sp : specs) {
            AssetLibTexturePlan plan =
                PlanRealPbrTextureFromAssetLibrary(asset_lib_dir, mat_name, sp.role, options.max_texture_dim);
            PackedTextureDescriptor td = BuildTextureCompressionDescriptor(
                mat_name + sp.suffix, "", source_map_digest, sp.role,
                kSynthesizedTileDim, kSynthesizedTileDim);
            if (!emit_gstex_for_descriptor(td, plan.found ? &plan : nullptr)) {
                cleanup_staging();
                return res;
            }
            packed_textures.push_back(std::move(td));
        }
    }

    size_t bc7_count = 0;
    size_t bc5_count = 0;
    uint64_t total_compressed_tex_bytes = 0;
    uint64_t total_gstex_compressed = 0;
    uint64_t total_gstex_uncompressed = 0;
    nlohmann::json packed_textures_json = nlohmann::json::array();
    for (const auto& td : packed_textures) {
        if (td.format == TextureCompressionFormat::kBC5_UNORM) {
            ++bc5_count;
        } else {
            ++bc7_count;
        }
        total_compressed_tex_bytes += td.total_compressed_bytes;
        total_gstex_compressed += td.compressed_bytes;
        total_gstex_uncompressed += td.uncompressed_bytes;
        packed_textures_json.push_back(SerializePackedTextureDescriptor(td));
    }

    const double overall_gstex_ratio =
        total_gstex_compressed > 0
            ? static_cast<double>(total_gstex_uncompressed) / static_cast<double>(total_gstex_compressed)
            : 1.0;

    nlohmann::json tex_manifest = {
        {"schema_version", 1},
        {"map_id", map_id},
        {"color_format", "BC7_SRGB"},
        {"normal_format", "BC5_UNORM"},
        {"orm_format", "BC7_UNORM"},
        {"orm_channel_layout", "R=occlusion,G=roughness,B=metallic"},
        {"bc7_texture_count", bc7_count},
        {"bc5_texture_count", bc5_count},
        {"asset_library_texture_count", asset_library_texture_count},
        {"asset_library_dir", asset_lib_dir.empty() ? "" : asset_lib_dir.string()},
        {"total_compressed_bytes", total_compressed_tex_bytes},
        {"gstex_file_count", packed_textures.size()},
        {"gstex_compressed_bytes", total_gstex_compressed},
        {"gstex_uncompressed_bytes", total_gstex_uncompressed},
        {"gstex_compression_ratio", overall_gstex_ratio},
        {"textures", packed_textures_json},
    };

    // Write rewritten editor/scene.json, runtime/semantics/primitive_mappings.json,
    // runtime/textures/texture_descriptors.json, and aggregated third-party notices.
    {
        std::ofstream ofs(staging / "editor" / "scene.json");
        ofs << rewritten_scene.dump(2) << "\n";
    }
    {
        std::ofstream ofs(staging / "runtime" / "semantics" / "primitive_mappings.json");
        ofs << semantics_summary.dump(2) << "\n";
    }
    {
        std::ofstream ofs(staging / "runtime" / "textures" / "texture_descriptors.json");
        ofs << tex_manifest.dump(2) << "\n";
    }
    {
        std::ofstream ofs(staging / "notices" / "THIRD_PARTY_NOTICES.txt");
        ofs << BuildThirdPartyNoticesText(in_root, map_id, options.revision);
    }

    nlohmann::json bundled_files;
    if (!CollectBundledFiles(staging, bundled_files, &res.error)) {
        cleanup_staging();
        return res;
    }

    nlohmann::json enu_origin = road_net_j.contains("enu_origin")
                                    ? road_net_j["enu_origin"]
                                    : nlohmann::json{{"has_georef", false},
                                                     {"projection", "local_enu"},
                                                     {"elevation_datum", "ellipsoidal"}};

    nlohmann::json map_json = {
        {"format_version", 1},
        {"schema_version", 1},
        {"compiler_version", "1.1.0"},
        {"map_id", map_id},
        {"map_version", options.map_version},
        {"revision", options.revision},
        {"delivery_type", "full_authoring"},
        {"acceptance_status", options.acceptance_status},
        {"tile_size_m", tile_size_m},
        {"enu_origin", enu_origin},
        {"source_map_digest", source_map_digest},
        {"road_source", road_source_rel},
        {"road_source_sha256", road_source_rel.empty() ? "" : source_map_digest},
        {"editor_entry", "editor/scene.json"},
        {"runtime_entry", "runtime/roads/road_network.json"},
        {"texture_compression", {
            {"descriptor_path", "runtime/textures/texture_descriptors.json"},
            {"color_format", "BC7_SRGB"},
            {"normal_format", "BC5_UNORM"},
            {"bc7_count", bc7_count},
            {"bc5_count", bc5_count},
            {"asset_library_texture_count", asset_library_texture_count},
            {"total_textures", packed_textures.size()},
            {"total_compressed_bytes", total_compressed_tex_bytes},
            {"gstex_count", packed_textures.size()},
            {"gstex_compressed_bytes", total_gstex_compressed},
            {"gstex_uncompressed_bytes", total_gstex_uncompressed},
            {"gstex_compression_ratio", overall_gstex_ratio},
        }},
        {"files", bundled_files},
        {"chunks", chunks_json},
        {"deduplicated_assets", dedup_assets_json},
        {"notices", nlohmann::json::array({"notices/THIRD_PARTY_NOTICES.txt"})},
    };

    {
        std::ofstream ofs(staging / "map.json");
        ofs << map_json.dump(2) << "\n";
    }

    // Verify staged package BEFORE atomic publish!
    auto verify_res = VerifyStandaloneMapPackage(staging.string(), false);
    if (!verify_res.ok) {
        res.error = "Pre-publish verification failed: " + verify_res.error;
        cleanup_staging();
        return res;
    }

    if (!AtomicPublishDirectory(staging, output_dir, &res.error)) {
        cleanup_staging();
        return res;
    }

    res.ok = true;
    res.map_json_path = (fs::path(output_dir) / "map.json").string();
    res.chunk_count = chunks_json.size();
    res.bundled_file_count = bundled_files.size();
    res.deduplicated_asset_count = dedup_assets_json.size();
    res.total_triangles = total_tris;
    res.packed_texture_count = packed_textures.size();
    res.gstex_file_count = packed_textures.size();
    res.asset_library_texture_count = asset_library_texture_count;
    res.total_gstex_compressed_bytes = total_gstex_compressed;
    return res;
}

MapPackageResult ExportSlimMapPackage(const std::string& complete_map_dir,
                                      const std::string& slim_output_dir) {
    MapPackageResult res;
    auto verify_in = VerifyStandaloneMapPackage(complete_map_dir, false);
    if (!verify_in.ok) {
        res.error = "Source map package failed verification prior to slim export: " + verify_in.error;
        return res;
    }

    fs::path src_root(complete_map_dir);
    nlohmann::json src_map;
    try {
        std::ifstream ifs(src_root / "map.json");
        ifs >> src_map;
    } catch (const std::exception& e) {
        res.error = std::string("Failed reading source map.json: ") + e.what();
        return res;
    }

    fs::path staging = MakeStagingDir(slim_output_dir);
    std::error_code ec;
    fs::remove_all(staging, ec);
    fs::create_directories(staging, ec);

    auto cleanup_staging = [&]() {
        std::error_code cec;
        fs::remove_all(staging, cec);
    };

    // Copy ONLY runtime-needed files: runtime/, notices/, road_source (.xodr if present),
    // and runtime assets — strictly EXCLUDING editor/ and preview/!
    if (src_map.contains("files") && src_map["files"].is_array()) {
        for (const auto& f : src_map["files"]) {
            std::string rel = NormalizeRelativePath(f.value("path", std::string("")));
            if (rel.empty()) continue;
            if (rel.rfind("editor/", 0) == 0 || rel.rfind("preview/", 0) == 0 ||
                rel.rfind("reports/", 0) == 0) {
                continue;  // Strip editor/preview/reports from slim runtime package!
            }
            if (!CopyFileSafely(src_root, rel, staging, rel, &res.error)) {
                cleanup_staging();
                return res;
            }
        }
    }

    nlohmann::json slim_files;
    if (!CollectBundledFiles(staging, slim_files, &res.error)) {
        cleanup_staging();
        return res;
    }

    nlohmann::json slim_map = src_map;
    slim_map["delivery_type"] = "runtime_slim";
    slim_map.erase("editor_entry");
    slim_map["files"] = slim_files;

    // Recompute chunk SHA-256 digests directly from staged slim files
    if (slim_map.contains("chunks") && slim_map["chunks"].is_array()) {
        for (auto& c : slim_map["chunks"]) {
            std::string vis = c.value("visual_path", std::string(""));
            if (!vis.empty()) {
                auto sha = ComputeFileSha256Hex((staging / vis).string(), &res.error);
                if (!sha) { cleanup_staging(); return res; }
                c["sha256"] = *sha;
            }
            std::string col = c.value("collision_path", std::string(""));
            if (!col.empty()) {
                auto sha = ComputeFileSha256Hex((staging / col).string(), &res.error);
                if (!sha) { cleanup_staging(); return res; }
                c["collision_sha256"] = *sha;
            }
            std::string rng = c.value("ranging_path", std::string(""));
            if (!rng.empty()) {
                auto sha = ComputeFileSha256Hex((staging / rng).string(), &res.error);
                if (!sha) { cleanup_staging(); return res; }
                c["ranging_sha256"] = *sha;
            }
        }
    }

    {
        std::ofstream ofs(staging / "map.json");
        ofs << slim_map.dump(2) << "\n";
    }

    auto verify_slim = VerifyStandaloneMapPackage(staging.string(), true);
    if (!verify_slim.ok) {
        res.error = "Pre-publish slim verification failed: " + verify_slim.error;
        cleanup_staging();
        return res;
    }

    if (!AtomicPublishDirectory(staging, slim_output_dir, &res.error)) {
        cleanup_staging();
        return res;
    }

    res.ok = true;
    res.map_json_path = (fs::path(slim_output_dir) / "map.json").string();
    res.chunk_count = slim_map.contains("chunks") ? slim_map["chunks"].size() : 0;
    res.bundled_file_count = slim_files.size();
    return res;
}

MapPackageResult VerifyStandaloneMapPackage(const std::string& map_dir, bool require_slim) {
    MapPackageResult res;
    std::error_code ec;
    fs::path root(map_dir);
    if (!fs::is_directory(root, ec)) {
        res.error = "Map directory does not exist: " + map_dir;
        return res;
    }
    if (!CheckNoEscapingSymlinksInTree(root, &res.error)) {
        return res;
    }

    fs::path mj_path = root / "map.json";
    if (!fs::exists(mj_path)) {
        res.error = "Missing map.json in " + map_dir;
        return res;
    }

    nlohmann::json mj;
    try {
        std::ifstream ifs(mj_path);
        ifs >> mj;
    } catch (const std::exception& e) {
        res.error = std::string("Failed parsing map.json: ") + e.what();
        return res;
    }

    uint32_t fmt_ver = mj.value("format_version", mj.value("schema_version", 0u));
    if (fmt_ver != 1) {
        res.error = "Unsupported map.json format_version: " + std::to_string(fmt_ver);
        return res;
    }
    if (mj.value("map_id", std::string("")).empty() ||
        mj.value("map_version", std::string("")).empty()) {
        res.error = "map.json missing required map_id or map_version";
        return res;
    }

    if (require_slim) {
        if (mj.value("delivery_type", std::string("")) != "runtime_slim") {
            res.error = "Expected delivery_type='runtime_slim'";
            return res;
        }
        if (fs::exists(root / "editor")) {
            res.error = "Slim runtime map directory must not contain editor/ directory";
            return res;
        }
        if (mj.contains("editor_entry")) {
            res.error = "Slim runtime map.json must not declare editor_entry";
            return res;
        }
    }

    auto verify_ref = [&](const std::string& rel, const std::string& expected_sha,
                          const std::string& ctx) -> bool {
        if (require_slim && rel.rfind("editor/", 0) == 0) {
            res.error = "Slim map references forbidden editor/ path in " + ctx + ": " + rel;
            return false;
        }
        std::string resolved;
        if (!IsRelativePathSafeWithinRoot(root.string(), rel, &resolved, &res.error)) {
            res.error = ctx + ": " + res.error;
            return false;
        }
        if (!fs::exists(resolved)) {
            res.error = ctx + ": Referenced file missing: " + rel;
            return false;
        }
        if (!expected_sha.empty()) {
            auto actual = ComputeFileSha256Hex(resolved, &res.error);
            if (!actual) return false;
            if (*actual != expected_sha) {
                res.error = ctx + ": SHA-256 mismatch for '" + rel + "' (expected " +
                            expected_sha + ", got " + *actual + ")";
                return false;
            }
        }
        return true;
    };

    if (mj.contains("road_source") && mj["road_source"].is_string() &&
        !mj["road_source"].get<std::string>().empty()) {
        if (!verify_ref(mj["road_source"].get<std::string>(),
                        mj.value("road_source_sha256", std::string("")), "road_source")) {
            return res;
        }
    }

    if (mj.contains("files") && mj["files"].is_array()) {
        for (size_t i = 0; i < mj["files"].size(); ++i) {
            const auto& f = mj["files"][i];
            std::string rel = f.value("path", std::string(""));
            if (!verify_ref(rel,
                            f.value("sha256", std::string("")),
                            "files[" + std::to_string(i) + "]")) {
                return res;
            }
            if (rel.size() >= 6 && rel.substr(rel.size() - 6) == ".gstex") {
                gs::GsTexImage img;
                std::string gstex_err;
                if (!gs::LoadGsTex((root / rel).string(), img, &gstex_err)) {
                    res.error = "Bundled .gstex validation failed for '" + rel + "': " + gstex_err;
                    return res;
                }
                ++res.gstex_file_count;
                res.total_gstex_compressed_bytes += img.header.payload_bytes;
            }
        }
        res.bundled_file_count = mj["files"].size();
    }

    if (mj.contains("chunks") && mj["chunks"].is_array()) {
        AssetValidationOptions vopts;
        vopts.enforce_naming = false;
        vopts.enforce_budget = false;
        vopts.require_primitive_mappings = true;

        for (size_t i = 0; i < mj["chunks"].size(); ++i) {
            const auto& c = mj["chunks"][i];
            std::string vis = c.value("visual_path", std::string(""));
            std::string col = c.value("collision_path", std::string(""));
            std::string rng = c.value("ranging_path", std::string(""));
            if (!verify_ref(vis, c.value("sha256", std::string("")), "chunks[" + std::to_string(i) + "].visual_path")) return res;
            if (!verify_ref(col, c.value("collision_sha256", std::string("")), "chunks[" + std::to_string(i) + "].collision_path")) return res;
            if (!verify_ref(rng, c.value("ranging_sha256", std::string("")), "chunks[" + std::to_string(i) + "].ranging_path")) return res;

            for (const auto& glb_rel : {vis, col, rng}) {
                auto vr = ValidateAssetFile((root / glb_rel).string(), vopts);
                if (!vr.ok) {
                    res.error = "Chunk GLB validation failed for '" + glb_rel + "': " + vr.error;
                    return res;
                }
            }
        }
        res.chunk_count = mj["chunks"].size();
    }

    res.ok = true;
    res.map_json_path = mj_path.string();
    return res;
}

}  // namespace gs::tools
