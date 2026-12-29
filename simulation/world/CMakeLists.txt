add_library(sim_world STATIC
    ecs_world.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../road/road_network.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../control/vehicle_control.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../vehicle/vehicle_dynamics.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../scenario/scenario_executor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../scenario/xosc_parser.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../scenario/esmini_adapter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../weather/weather_system.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../sampling/state_sampling_service.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../snapshot/world_snapshot.cpp
)

target_link_libraries(sim_world PUBLIC
    sim_core
    sim_assets
    sim_collision
)

target_include_directories(sim_world PUBLIC
    ${CMAKE_SOURCE_DIR}
)

target_compile_features(sim_world PUBLIC cxx_std_17)
set_target_properties(sim_world PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
