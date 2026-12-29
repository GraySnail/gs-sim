# ---------------------------------------------------------------------------
# Strictly No-GPU Engine Application Library (ZERO Vulkan / X11 / CUDA)
# Links ONLY: sim_runtime sim_world sim_collision sim_sensors sim_io sim_assets sim_core
# ---------------------------------------------------------------------------
add_library(sim_app_nogpu_lib
    io_bridge.cpp
    ipc_server.cpp
    sim_engine_app.cpp
)

target_include_directories(sim_app_nogpu_lib PUBLIC
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(sim_app_nogpu_lib PUBLIC
    sim_runtime
    sim_world
    sim_collision
    sim_sensors
    sim_io
    sim_assets
    sim_core
    Threads::Threads
    rt
)

target_compile_features(sim_app_nogpu_lib PUBLIC cxx_std_17)
set_target_properties(sim_app_nogpu_lib PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

# ---------------------------------------------------------------------------
# Full Engine Application Library (enables GS_ENABLE_VULKAN when sim_gpu exists)
# ---------------------------------------------------------------------------
add_library(sim_app_lib
    io_bridge.cpp
    ipc_server.cpp
    sim_engine_app.cpp
)

target_include_directories(sim_app_lib PUBLIC
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(sim_app_lib PUBLIC
    sim_runtime
    sim_world
    sim_collision
    sim_sensors
    sim_io
    sim_assets
    sim_core
    Threads::Threads
    rt
)

if(TARGET sim_gpu)
    target_link_libraries(sim_app_lib PUBLIC sim_gpu)
    target_compile_definitions(sim_app_lib PUBLIC GS_ENABLE_VULKAN=1)
endif()

target_compile_features(sim_app_lib PUBLIC cxx_std_17)
set_target_properties(sim_app_lib PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

# ---------------------------------------------------------------------------
# CLI Executables: gs_sim_server (full Vulkan + mock) & gs_sim_nogpu (zero GPU)
# ---------------------------------------------------------------------------
add_executable(gs_sim_server main.cpp)
target_link_libraries(gs_sim_server PRIVATE sim_app_lib)
set_target_properties(gs_sim_server PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

add_executable(gs_sim_nogpu main.cpp)
target_link_libraries(gs_sim_nogpu PRIVATE sim_app_nogpu_lib)
set_target_properties(gs_sim_nogpu PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

# ---------------------------------------------------------------------------
# Standalone Cross-Process Client & HIL Receiver CLIs (ZERO Vulkan / GPU / World deps)
# ---------------------------------------------------------------------------
add_executable(gs_sim_client client_main.cpp)
target_link_libraries(gs_sim_client PRIVATE sim_io sim_core Threads::Threads rt)
set_target_properties(gs_sim_client PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

add_executable(gs_sim_hil_receiver hil_receiver_main.cpp)
target_link_libraries(gs_sim_hil_receiver PRIVATE sim_io sim_core Threads::Threads rt)
set_target_properties(gs_sim_hil_receiver PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

if(TARGET sim_viz)
    add_executable(gs_sim_viz_bridge viz_bridge_main.cpp)
    target_link_libraries(gs_sim_viz_bridge PRIVATE sim_viz sim_io sim_core Threads::Threads rt)
    set_target_properties(gs_sim_viz_bridge PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
endif()
