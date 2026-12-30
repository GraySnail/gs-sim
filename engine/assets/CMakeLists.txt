add_library(sim_assets
    config_loader.cpp
    mesh_asset.cpp
    texture_loader.cpp
    bc_codec.cpp
    ../materials/material_database.cpp
    ../streaming/chunk_streamer.cpp
    ../streaming/collision_chunk_streamer.cpp
)

target_include_directories(sim_assets PUBLIC
    ${CMAKE_SOURCE_DIR}
)

if(TARGET yaml-cpp::yaml-cpp)
    set(_GS_YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
    set(_GS_YAML_CPP_TARGET yaml-cpp)
endif()

target_link_libraries(sim_assets PUBLIC
    sim_core
    ${_GS_YAML_CPP_TARGET}
    nlohmann_json::nlohmann_json
    Threads::Threads
)

target_compile_features(sim_assets PUBLIC cxx_std_17)
set_target_properties(sim_assets PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
