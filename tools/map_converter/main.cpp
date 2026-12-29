#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tools/map_converter/road_builder.hpp"
#include "tools/map_converter/standard_maps.hpp"
#include "tools/map_converter/xodr_parser.hpp"

namespace {

void PrintUsage() {
    std::cerr
        << "Usage:\n"
        << "  map_converter --input <file.xodr> --output <out_dir> [--tile-size 256] [--map-id <id>]\n"
        << "  map_converter --generate-standard-maps <out_dir> [--tile-size 256]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string input_xodr;
    std::string output_dir;
    std::string std_maps_dir;
    std::string map_id;
    float tile_size_m = 256.0f;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) {
            input_xodr = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_dir = argv[++i];
        } else if (arg == "--generate-standard-maps" && i + 1 < argc) {
            std_maps_dir = argv[++i];
        } else if (arg == "--tile-size" && i + 1 < argc) {
            tile_size_m = std::stof(argv[++i]);
        } else if (arg == "--map-id" && i + 1 < argc) {
            map_id = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            PrintUsage();
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            PrintUsage();
            return 2;
        }
    }

    if (tile_size_m <= 0.0f) {
        std::cerr << "Invalid --tile-size (must be > 0)\n";
        return 2;
    }

    if (!std_maps_dir.empty()) {
        std::vector<gs::tools::StandardMapEntry> entries;
        std::string err;
        if (!gs::tools::GenerateAndConvertStandardMaps(std_maps_dir, tile_size_m, &entries, &err)) {
            std::cerr << "Error generating standard maps: " << err << "\n";
            return 1;
        }
        nlohmann::json out = {
            {"status", "ok"},
            {"tile_size_m", tile_size_m},
            {"maps", nlohmann::json::array()},
        };
        for (const auto& e : entries) {
            out["maps"].push_back({
                {"map_id", e.map_id},
                {"xodr_path", e.xodr_path},
                {"converted_dir", e.converted_dir},
            });
        }
        std::cout << out.dump(2) << "\n";
        return 0;
    }

    if (input_xodr.empty() || output_dir.empty()) {
        PrintUsage();
        return 2;
    }

    std::string parse_err;
    auto parsed = gs::tools::ParseXodrFile(input_xodr, &parse_err);
    if (!parsed) {
        std::cerr << "OpenDRIVE parse error: " << parse_err << "\n";
        return 1;
    }

    gs::tools::MapConvertOptions opts;
    opts.tile_size_m = tile_size_m;
    opts.map_id = map_id;
    auto summary = gs::tools::ConvertXodrMapToDirectory(*parsed, input_xodr, output_dir, opts);
    if (!summary.ok) {
        std::cerr << "Map conversion error: " << summary.error << "\n";
        return 1;
    }

    nlohmann::json out = {
        {"status", "ok"},
        {"road_count", summary.road_count},
        {"tile_count", summary.tile_count},
        {"total_triangles", summary.total_triangles},
        {"facility_anchor_count", summary.facility_anchor_count},
        {"exclusion_zone_count", summary.exclusion_zone_count},
        {"ground_truth_section_count", summary.ground_truth_section_count},
        {"output_dir", output_dir},
    };
    std::cout << out.dump(2) << "\n";
    return 0;
}
