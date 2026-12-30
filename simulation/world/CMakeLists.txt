if(TARGET yaml-cpp::yaml-cpp)
    set(_GS_WORLD_YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
    set(_GS_WORLD_YAML_CPP_TARGET yaml-cpp)
endif()

add_library(sim_world
    ecs_world.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../road/road_network.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../control/vehicle_control.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../vehicle/vehicle_dynamics.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../vehicle/tir_parser.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../vehicle/four_wheel_dynamics.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../vehicle/fmi2_vehicle_model.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../scenario/scenario_executor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../scenario/traffic_manager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../scenario/xosc_parser.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../scenario/esmini_adapter.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../weather/weather_system.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../sampling/state_sampling_service.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../snapshot/world_snapshot.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../snapshot/world_checkpoint.cpp
)

target_link_libraries(sim_world
    PUBLIC
        sim_core
        sim_assets
        sim_collision
        nlohmann_json::nlohmann_json
    PRIVATE
        ${_GS_WORLD_YAML_CPP_TARGET}
        ${CMAKE_DL_LIBS}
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
