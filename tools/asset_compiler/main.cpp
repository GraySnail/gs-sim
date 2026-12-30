#include <iostream>
#include <string>

#include <nlohmann/json.hpp>

#include "tools/asset_compiler/map_packager.hpp"
#include "tools/asset_compiler/mesh_compiler.hpp"

namespace {

void PrintUsage() {
    std::cerr
        << "Usage:\n"
        << "  asset_compiler --validate-asset <file.glb> [--category <cat>] [--lod <n>] [--no-naming]\n"
        << "  asset_compiler --compile-asset <file.glb> --output <out_dir> [--category <cat>] [--lod <n>] [--no-naming]\n"
        << "  asset_compiler --package-map <converted_dir> --output <map_out_dir> [--map-id <id>] [--revision <rev>] [--map-version <ver>] [--asset-library <dir>] [--max-texture-dim <N>]\n"
        << "  asset_compiler --export-slim <complete_map_dir> <slim_out_dir>\n"
        << "  asset_compiler --verify-map <map_dir> [--require-slim]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string validate_asset;
    std::string compile_asset;
    std::string package_map;
    std::string export_slim_src;
    std::string export_slim_dst;
    std::string verify_map;
    std::string output_dir;
    std::string category;
    std::string map_id;
    std::string revision = "r1";
    std::string map_version = "1.0.0";
    std::string asset_library_dir;
    uint32_t max_texture_dim = gs::tools::MapPackageOptions{}.max_texture_dim;
    uint32_t lod_level = 0;
    bool enforce_naming = true;
    bool require_slim = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--validate-asset" && i + 1 < argc) {
            validate_asset = argv[++i];
        } else if (arg == "--compile-asset" && i + 1 < argc) {
            compile_asset = argv[++i];
        } else if (arg == "--package-map" && i + 1 < argc) {
            package_map = argv[++i];
        } else if (arg == "--export-slim" && i + 2 < argc) {
            export_slim_src = argv[++i];
            export_slim_dst = argv[++i];
        } else if (arg == "--verify-map" && i + 1 < argc) {
            verify_map = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_dir = argv[++i];
        } else if (arg == "--category" && i + 1 < argc) {
            category = argv[++i];
        } else if (arg == "--lod" && i + 1 < argc) {
            lod_level = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--map-id" && i + 1 < argc) {
            map_id = argv[++i];
        } else if (arg == "--revision" && i + 1 < argc) {
            revision = argv[++i];
        } else if (arg == "--map-version" && i + 1 < argc) {
            map_version = argv[++i];
        } else if (arg == "--asset-library" && i + 1 < argc) {
            asset_library_dir = argv[++i];
        } else if (arg == "--max-texture-dim" && i + 1 < argc) {
            max_texture_dim = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--no-naming") {
            enforce_naming = false;
        } else if (arg == "--require-slim") {
            require_slim = true;
        } else if (arg == "--help" || arg == "-h") {
            PrintUsage();
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            PrintUsage();
            return 2;
        }
    }

    if (!validate_asset.empty()) {
        gs::tools::AssetValidationOptions opts;
        opts.category_key = category;
        opts.lod_level = lod_level;
        opts.enforce_naming = enforce_naming;
        opts.enforce_budget = !category.empty();
        opts.require_primitive_mappings = true;
        auto vr = gs::tools::ValidateAssetFile(validate_asset, opts);
        if (!vr.ok) {
            std::cerr << "Validation failed: " << vr.error << "\n";
            return 1;
        }
        nlohmann::json out = {
            {"status", "ok"},
            {"asset_name", vr.asset_name},
            {"triangles", vr.triangle_count},
            {"triangle_budget", vr.triangle_budget},
        };
        std::cout << out.dump(2) << "\n";
        return 0;
    }

    if (!compile_asset.empty()) {
        if (output_dir.empty()) {
            std::cerr << "--compile-asset requires --output <out_dir>\n";
            return 2;
        }
        gs::tools::AssetValidationOptions opts;
        opts.category_key = category;
        opts.lod_level = lod_level;
        opts.enforce_naming = enforce_naming;
        opts.enforce_budget = !category.empty();
        opts.require_primitive_mappings = true;
        std::string err;
        if (!gs::tools::CompileSingleAssetToDir(compile_asset, output_dir, opts, &err)) {
            std::cerr << "Compile failed: " << err << "\n";
            return 1;
        }
        std::cout << nlohmann::json{{"status", "ok"}, {"output_dir", output_dir}}.dump(2) << "\n";
        return 0;
    }

    if (!package_map.empty()) {
        if (output_dir.empty()) {
            std::cerr << "--package-map requires --output <map_out_dir>\n";
            return 2;
        }
        gs::tools::MapPackageOptions opts;
        opts.map_id = map_id;
        opts.revision = revision;
        opts.map_version = map_version;
        opts.asset_library_dir = asset_library_dir;
        opts.max_texture_dim = max_texture_dim;
        auto pr = gs::tools::PackageStandaloneMap(package_map, output_dir, opts);
        if (!pr.ok) {
            std::cerr << "Map packaging failed: " << pr.error << "\n";
            return 1;
        }
        nlohmann::json out = {
            {"status", "ok"},
            {"map_json", pr.map_json_path},
            {"chunk_count", pr.chunk_count},
            {"bundled_file_count", pr.bundled_file_count},
            {"deduplicated_asset_count", pr.deduplicated_asset_count},
            {"total_triangles", pr.total_triangles},
            {"packed_texture_count", pr.packed_texture_count},
            {"asset_library_texture_count", pr.asset_library_texture_count},
        };
        std::cout << out.dump(2) << "\n";
        return 0;
    }

    if (!export_slim_src.empty() && !export_slim_dst.empty()) {
        auto sr = gs::tools::ExportSlimMapPackage(export_slim_src, export_slim_dst);
        if (!sr.ok) {
            std::cerr << "Slim export failed: " << sr.error << "\n";
            return 1;
        }
        nlohmann::json out = {
            {"status", "ok"},
            {"delivery_type", "runtime_slim"},
            {"map_json", sr.map_json_path},
            {"chunk_count", sr.chunk_count},
            {"bundled_file_count", sr.bundled_file_count},
        };
        std::cout << out.dump(2) << "\n";
        return 0;
    }

    if (!verify_map.empty()) {
        auto vr = gs::tools::VerifyStandaloneMapPackage(verify_map, require_slim);
        if (!vr.ok) {
            std::cerr << "Map verification failed: " << vr.error << "\n";
            return 1;
        }
        nlohmann::json out = {
            {"status", "ok"},
            {"map_json", vr.map_json_path},
            {"chunk_count", vr.chunk_count},
            {"bundled_file_count", vr.bundled_file_count},
        };
        std::cout << out.dump(2) << "\n";
        return 0;
    }

    PrintUsage();
    return 2;
}
