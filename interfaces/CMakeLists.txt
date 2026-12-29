add_library(sim_io STATIC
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

# Link sim_core PRIVATE on static library so libsim_core.a is propagated for linking
# without forcing cxx_std_17 compile features onto C++14 C-ABI clients (test_cpp14_client).
target_link_libraries(sim_io
    PRIVATE sim_core ${CMAKE_DL_LIBS}
    PUBLIC Threads::Threads rt
)

set_target_properties(sim_io PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

target_compile_options(sim_io PRIVATE -Wall -Wextra)
