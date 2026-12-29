# Offline C++17 Map & Asset Toolchain
# Strictly zero dependency on Vulkan, Sim Server, simulation runtime, or Blender Python.

add_executable(map_converter
    map_converter/xodr_parser.cpp
    map_converter/road_builder.cpp
    map_converter/standard_maps.cpp
    map_converter/main.cpp
)

target_link_libraries(map_converter PRIVATE
    sim_core
    nlohmann_json::nlohmann_json
)

target_compile_features(map_converter PRIVATE cxx_std_17)
set_target_properties(map_converter PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

find_library(MESHOPT_LIB meshoptimizer REQUIRED)

add_executable(asset_compiler
    asset_compiler/mesh_compiler.cpp
    asset_compiler/map_packager.cpp
    asset_compiler/main.cpp
)

target_link_libraries(asset_compiler PRIVATE
    sim_assets
    sim_core
    nlohmann_json::nlohmann_json
    ${MESHOPT_LIB}
)

target_compile_features(asset_compiler PRIVATE cxx_std_17)
set_target_properties(asset_compiler PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
