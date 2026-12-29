#pragma once

#include <string>
#include <vector>

namespace gs::tools {

struct StandardMapEntry {
    std::string map_id;
    std::string xodr_path;
    std::string converted_dir;
};

// Generates Map01.xodr through Map06.xodr in out_dir AND converts all 6 into
// out_dir/Map01 .. out_dir/Map06.
bool GenerateAndConvertStandardMaps(const std::string& out_dir,
                                    float tile_size_m,
                                    std::vector<StandardMapEntry>* entries_out = nullptr,
                                    std::string* error_out = nullptr);

}  // namespace gs::tools
