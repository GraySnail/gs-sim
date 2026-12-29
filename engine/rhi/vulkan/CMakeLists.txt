set(GS_SHADER_SRC_DIR "${CMAKE_SOURCE_DIR}/engine/shaders")
set(GS_SHADER_BIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${GS_SHADER_BIN_DIR}")

set(GS_SHADER_FILES
    perspective_pbr.vert
    perspective_pbr.frag
    fisheye_raycast.comp
)

set(GS_VK13_SHADER_FILES
    ray_query_rt.comp
    multiview_pbr.vert
    multiview_pbr.frag
    ddgi_update.comp
    sharc_resolve.comp
    svgf_temporal.comp
    photoreal_pt.comp
    denoise_isp.comp
    lidar_rt.comp
    radar_rt.comp
)

set(GS_SPV_OUTPUTS)
foreach(SHADER_FILE ${GS_SHADER_FILES})
    set(SHADER_SRC "${GS_SHADER_SRC_DIR}/${SHADER_FILE}")
    set(SHADER_SPV "${GS_SHADER_BIN_DIR}/${SHADER_FILE}.spv")
    add_custom_command(
        OUTPUT "${SHADER_SPV}"
        COMMAND "${GLSLANG_VALIDATOR}" -V "${SHADER_SRC}" -o "${SHADER_SPV}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling GLSL 450 shader ${SHADER_FILE} -> SPIR-V"
        VERBATIM
    )
    list(APPEND GS_SPV_OUTPUTS "${SHADER_SPV}")
endforeach()

foreach(SHADER_FILE ${GS_VK13_SHADER_FILES})
    set(SHADER_SRC "${GS_SHADER_SRC_DIR}/${SHADER_FILE}")
    set(SHADER_SPV "${GS_SHADER_BIN_DIR}/${SHADER_FILE}.spv")
    add_custom_command(
        OUTPUT "${SHADER_SPV}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 "${SHADER_SRC}" -o "${SHADER_SPV}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling Vulkan 1.3 GLSL shader ${SHADER_FILE} -> SPIR-V"
        VERBATIM
    )
    list(APPEND GS_SPV_OUTPUTS "${SHADER_SPV}")
endforeach()

add_custom_target(sim_gpu_shaders DEPENDS ${GS_SPV_OUTPUTS})

add_library(sim_gpu
    vulkan_context.cpp
    vulkan_external_interop.cpp
    ../../scene/gpu_scene.cpp
    ../../renderer/visibility/multi_view_culler.cpp
    ../../renderer/graph/render_graph.cpp
    ../../renderer/temporal_history.cpp
    ../../renderer/raytracing/rt_backend.cpp
    ../../renderer/raytracing/vulkan_rt_pipeline.cpp
    ../../renderer/raytracing/photoreal_vulkan_renderer.cpp
    ../../renderer/raytracing/map_streaming_bridge.cpp
    ../../renderer/raytracing/gpu_ranging_sensor.cpp
    ../../renderer/raster/multiview_pass.cpp
    ../../renderer/lighting/lighting_system.cpp
    ../../renderer/vulkan_renderer.cpp
    ../../renderer/camera_suite_benchmark.cpp
)

add_dependencies(sim_gpu sim_gpu_shaders)

target_include_directories(sim_gpu PUBLIC
    ${CMAKE_SOURCE_DIR}
)

target_compile_definitions(sim_gpu PUBLIC
    GS_SHADER_SPV_DIR="${GS_SHADER_BIN_DIR}"
)

target_link_libraries(sim_gpu PUBLIC
    sim_core
    sim_assets
    sim_sensors
    Vulkan::Vulkan
)

target_compile_features(sim_gpu PUBLIC cxx_std_17)
set_target_properties(sim_gpu PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
