add_library(sim_io
    shared_memory/buffer_lease_pool.cpp
    network/wire_protocol.cpp
    server/sim_server_io.cpp
    client/sim_client_sdk.cpp
    hil/hil_pipeline.cpp
    c_api/gs_sim_c_api.cpp
    ros/ros2_dds_bridge.cpp
    cuda/cuda_external_interop.cpp
)

target_include_directories(sim_io PUBLIC
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(sim_io
    PUBLIC sim_core Threads::Threads rt
    PRIVATE ${CMAKE_DL_LIBS}
)

set_target_properties(sim_io PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

target_compile_options(sim_io PRIVATE -Wall -Wextra)

# ---------------------------------------------------------------------------
# Public Versioned C ABI Shared Library (libgs_sim_c_api.so)
# Hides all internal C++17 STL/gs:: symbols and exports ONLY gs_sim_* C symbols
# so C11 / C++14 / Python ctypes / external clients get strict binary ABI isolation.
# ---------------------------------------------------------------------------
add_library(gs_sim_c_api SHARED
    c_api/gs_sim_c_api.cpp
)

target_include_directories(gs_sim_c_api
    PUBLIC ${CMAKE_SOURCE_DIR}
)

target_compile_definitions(gs_sim_c_api PRIVATE GS_SIM_C_API_BUILD=1)

target_link_libraries(gs_sim_c_api
    PRIVATE sim_io sim_core Threads::Threads rt ${CMAKE_DL_LIBS}
)

set_target_properties(gs_sim_c_api PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    VERSION 1.0.0
    SOVERSION 1
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

target_compile_options(gs_sim_c_api PRIVATE -Wall -Wextra)

if(UNIX AND NOT APPLE)
    target_link_options(gs_sim_c_api PRIVATE
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/c_api/gs_sim_c_api.map"
    )
    set_target_properties(gs_sim_c_api PROPERTIES
        LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/c_api/gs_sim_c_api.map"
    )
endif()
