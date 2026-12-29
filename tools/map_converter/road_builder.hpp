#pragma once

#include <string>

#include "tools/map_converter/xodr_model.hpp"

namespace gs::tools {

struct MapConvertOptions {
    float tile_size_m = 256.0f;
    double max_horiz_chord_err_m = 0.002;  // 2 mm (target <= 10 mm)
    double max_elev_err_m = 0.0008;        // 0.8 mm (target <= 5 mm)
    double max_heading_step_rad = 0.03;    // ~1.7 deg
    double max_segment_len_m = 8.0;
    std::string map_id;
    bool export_primitive_mappings_sidecar = true;
};

struct MapConvertSummary {
    bool ok = false;
    std::string error;
    size_t road_count = 0;
    size_t tile_count = 0;
    size_t total_triangles = 0;
    size_t facility_anchor_count = 0;
    size_t exclusion_zone_count = 0;
    size_t ground_truth_section_count = 0;
};

// Converts a parsed OpenDRIVE map into locked-boundary ENU tiles, whitebox GLB,
// road_network.json, facility anchors, exclusion zones, scene.json, and ground-truth sections.
MapConvertSummary ConvertXodrMapToDirectory(const XodrMap& map,
                                            const std::string& source_xodr_path,
                                            const std::string& output_dir,
                                            const MapConvertOptions& options = {});

}  // namespace gs::tools
