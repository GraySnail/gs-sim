add_library(sim_runtime STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../clock/simulation_clock.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../scheduler/master_scheduler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../scheduler/cross_step_acquisition.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../replay/replay_checkpoint.cpp
    lifecycle_controller.cpp
)

target_include_directories(sim_runtime PUBLIC
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(sim_runtime PUBLIC
    sim_core
    sim_assets
    Threads::Threads
)

target_compile_features(sim_runtime PUBLIC cxx_std_17)
set_target_properties(sim_runtime PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
