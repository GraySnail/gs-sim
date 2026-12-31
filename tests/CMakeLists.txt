add_executable(test_core test_core.cpp)
target_link_libraries(test_core PRIVATE sim_core GTest::gtest_main Threads::Threads)
add_test(NAME test_core COMMAND test_core WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

if(TARGET sim_assets AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_assets_materials.cpp")
    add_executable(test_assets_materials test_assets_materials.cpp)
    target_link_libraries(test_assets_materials PRIVATE sim_assets sim_core GTest::gtest_main Threads::Threads)
    add_test(NAME test_assets_materials COMMAND test_assets_materials WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_collision AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_collision.cpp")
    add_executable(test_collision test_collision.cpp)
    target_link_libraries(test_collision PRIVATE sim_collision sim_core GTest::gtest_main Threads::Threads)
    add_test(NAME test_collision COMMAND test_collision WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_sensors AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_sensors.cpp")
    add_executable(test_sensors test_sensors.cpp)
    target_link_libraries(test_sensors PRIVATE sim_sensors sim_core GTest::gtest_main Threads::Threads)
    add_test(NAME test_sensors COMMAND test_sensors WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_io AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_server_client_hil.cpp")
    add_executable(test_server_client_hil test_server_client_hil.cpp)
    target_link_libraries(test_server_client_hil PRIVATE sim_io sim_core GTest::gtest_main Threads::Threads)
    add_test(NAME test_server_client_hil COMMAND test_server_client_hil WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET gs_sim_c_api AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_cpp14_client.cpp")
    add_executable(test_cpp14_client test_cpp14_client.cpp)
    target_link_libraries(test_cpp14_client PRIVATE gs_sim_c_api Threads::Threads)
    set_target_properties(test_cpp14_client PROPERTIES
        CXX_STANDARD 14
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    if(TARGET gs_sim_nogpu)
        target_compile_definitions(test_cpp14_client PRIVATE
            GS_NOGPU_BIN_PATH="$<TARGET_FILE:gs_sim_nogpu>"
        )
    endif()
    add_test(NAME test_cpp14_client COMMAND test_cpp14_client WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_world AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_world_vehicle_scenario.cpp")
    add_executable(test_world_vehicle_scenario test_world_vehicle_scenario.cpp)
    target_link_libraries(test_world_vehicle_scenario PRIVATE sim_world sim_collision sim_assets sim_core GTest::gtest_main Threads::Threads)
    add_test(NAME test_world_vehicle_scenario COMMAND test_world_vehicle_scenario WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_runtime AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_runtime_scheduler.cpp")
    add_executable(test_runtime_scheduler test_runtime_scheduler.cpp)
    target_link_libraries(test_runtime_scheduler PRIVATE sim_runtime sim_assets sim_core GTest::gtest_main Threads::Threads)
    target_compile_definitions(test_runtime_scheduler PRIVATE GS_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME test_runtime_scheduler COMMAND test_runtime_scheduler WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_gpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_vulkan_renderer.cpp")
    add_executable(test_vulkan_renderer test_vulkan_renderer.cpp)
    target_link_libraries(test_vulkan_renderer PRIVATE sim_gpu sim_sensors sim_assets sim_core GTest::gtest_main Threads::Threads)
    add_test(NAME test_vulkan_renderer COMMAND test_vulkan_renderer WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_gpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_vulkan_rt_ext.cpp")
    add_executable(test_vulkan_rt_ext test_vulkan_rt_ext.cpp)
    target_link_libraries(test_vulkan_rt_ext PRIVATE sim_gpu sim_sensors sim_assets sim_core GTest::gtest_main Threads::Threads)
    add_test(NAME test_vulkan_rt_ext COMMAND test_vulkan_rt_ext WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_assets AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_photoreal_assets.cpp")
    add_executable(test_photoreal_assets test_photoreal_assets.cpp)
    target_link_libraries(test_photoreal_assets PRIVATE sim_assets sim_core GTest::gtest_main Threads::Threads)
    target_compile_definitions(test_photoreal_assets PRIVATE GS_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME test_photoreal_assets COMMAND test_photoreal_assets WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_gpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_vulkan_photoreal.cpp")
    add_executable(test_vulkan_photoreal test_vulkan_photoreal.cpp)
    target_link_libraries(test_vulkan_photoreal PRIVATE sim_gpu sim_sensors sim_assets sim_core GTest::gtest_main Threads::Threads)
    target_compile_definitions(test_vulkan_photoreal PRIVATE GS_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME test_vulkan_photoreal COMMAND test_vulkan_photoreal WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_world AND TARGET sim_io AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_ecosystem_integrations.cpp")
    add_executable(test_ecosystem_integrations test_ecosystem_integrations.cpp)
    target_link_libraries(test_ecosystem_integrations PRIVATE sim_world sim_collision sim_io sim_assets sim_core GTest::gtest_main Threads::Threads)
    target_compile_definitions(test_ecosystem_integrations PRIVATE
        GS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        GS_TOOLS_BIN_DIR="${CMAKE_BINARY_DIR}/tools"
    )
    add_test(NAME test_ecosystem_integrations COMMAND test_ecosystem_integrations WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_world AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_xosc_parser.cpp")
    add_executable(test_xosc_parser test_xosc_parser.cpp)
    target_link_libraries(test_xosc_parser PRIVATE sim_world sim_collision sim_assets sim_core GTest::gtest_main Threads::Threads)
    target_compile_definitions(test_xosc_parser PRIVATE GS_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME test_xosc_parser COMMAND test_xosc_parser WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_app_lib AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_e2e_acceptance.cpp")
    add_executable(test_e2e_acceptance test_e2e_acceptance.cpp)
    target_link_libraries(test_e2e_acceptance PRIVATE sim_app_lib GTest::gtest_main Threads::Threads)
    add_test(NAME test_e2e_acceptance COMMAND test_e2e_acceptance WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_app_nogpu_lib AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_cross_process_ipc.cpp")
    add_executable(test_cross_process_ipc test_cross_process_ipc.cpp)
    target_link_libraries(test_cross_process_ipc PRIVATE sim_io sim_core GTest::gtest_main Threads::Threads)
    target_compile_definitions(test_cross_process_ipc PRIVATE
        GS_BIN_DIR="${CMAKE_BINARY_DIR}/app"
        GS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )
    add_test(NAME test_cross_process_ipc COMMAND test_cross_process_ipc WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_gpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_multicam_overlap_svgf.cpp")
    add_executable(test_multicam_overlap_svgf test_multicam_overlap_svgf.cpp)
    target_link_libraries(test_multicam_overlap_svgf PRIVATE sim_gpu sim_sensors sim_assets sim_core GTest::gtest_main Threads::Threads)
    target_compile_definitions(test_multicam_overlap_svgf PRIVATE GS_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME test_multicam_overlap_svgf COMMAND test_multicam_overlap_svgf WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_gpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_bc_codec_and_streaming.cpp")
    add_executable(test_bc_codec_and_streaming test_bc_codec_and_streaming.cpp)
    target_link_libraries(test_bc_codec_and_streaming PRIVATE sim_gpu sim_sensors sim_assets sim_core GTest::gtest_main Threads::Threads)
    target_compile_definitions(test_bc_codec_and_streaming PRIVATE GS_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME test_bc_codec_and_streaming COMMAND test_bc_codec_and_streaming WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_world AND TARGET sim_collision AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_jolt_and_calibrated_dynamics.cpp")
    add_library(fmi2_test_vehicle SHARED fmi2_test_vehicle.cpp)
    set_target_properties(fmi2_test_vehicle PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    add_executable(test_jolt_and_calibrated_dynamics test_jolt_and_calibrated_dynamics.cpp)
    target_link_libraries(test_jolt_and_calibrated_dynamics PRIVATE sim_world sim_collision sim_assets sim_core GTest::gtest_main Threads::Threads)
    target_compile_definitions(test_jolt_and_calibrated_dynamics PRIVATE
        GS_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
        GS_FMI2_TEST_LIB_PATH="$<TARGET_FILE:fmi2_test_vehicle>"
    )
    add_dependencies(test_jolt_and_calibrated_dynamics fmi2_test_vehicle)
    add_test(NAME test_jolt_and_calibrated_dynamics COMMAND test_jolt_and_calibrated_dynamics WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_gpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_gpu_lidar_radar.cpp")
    add_executable(test_gpu_lidar_radar test_gpu_lidar_radar.cpp)
    target_link_libraries(test_gpu_lidar_radar PRIVATE sim_gpu sim_sensors sim_assets sim_core GTest::gtest_main Threads::Threads)
    target_compile_definitions(test_gpu_lidar_radar PRIVATE GS_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME test_gpu_lidar_radar COMMAND test_gpu_lidar_radar WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()

if(TARGET sim_viz AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_viz_mcap_and_ws.cpp")
    add_executable(test_viz_mcap_and_ws test_viz_mcap_and_ws.cpp)
    target_link_libraries(test_viz_mcap_and_ws PRIVATE sim_viz sim_io sim_core GTest::gtest_main Threads::Threads)
    add_test(NAME test_viz_mcap_and_ws COMMAND test_viz_mcap_and_ws WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
