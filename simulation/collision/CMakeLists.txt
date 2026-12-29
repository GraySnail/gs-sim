include(FetchContent)

# Configure Jolt Physics v5.2.0 for strict cross-platform determinism, C++17 RTTI/exceptions
# compatibility, and clean static/shared linkage with -fPIC.
set(CROSS_PLATFORM_DETERMINISTIC ON CACHE BOOL "" FORCE)
set(DOUBLE_PRECISION OFF CACHE BOOL "" FORCE)
set(GENERATE_DEBUG_SYMBOLS OFF CACHE BOOL "" FORCE)
set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
set(TARGET_UNIT_TESTS OFF CACHE BOOL "" FORCE)
set(TARGET_HELLO_WORLD OFF CACHE BOOL "" FORCE)
set(TARGET_PERFORMANCE_TEST OFF CACHE BOOL "" FORCE)
set(TARGET_SAMPLES OFF CACHE BOOL "" FORCE)
set(TARGET_VIEWER OFF CACHE BOOL "" FORCE)
set(USE_ASSERTS OFF CACHE BOOL "" FORCE)
set(OVERRIDE_CXX_FLAGS OFF CACHE BOOL "" FORCE)
set(CPP_EXCEPTIONS_ENABLED ON CACHE BOOL "" FORCE)
set(CPP_RTTI_ENABLED ON CACHE BOOL "" FORCE)
set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(GS_JOLT_SOURCE_DIR "" CACHE PATH "Optional local path to JoltPhysics source tree for offline builds")
if(GS_JOLT_SOURCE_DIR)
    if(EXISTS "${GS_JOLT_SOURCE_DIR}/Build/CMakeLists.txt")
        FetchContent_Declare(
            JoltPhysics
            SOURCE_DIR "${GS_JOLT_SOURCE_DIR}"
            SOURCE_SUBDIR Build
        )
    elseif(EXISTS "${GS_JOLT_SOURCE_DIR}/CMakeLists.txt")
        FetchContent_Declare(
            JoltPhysics
            SOURCE_DIR "${GS_JOLT_SOURCE_DIR}"
        )
    else()
        message(FATAL_ERROR
            "GS_JOLT_SOURCE_DIR='${GS_JOLT_SOURCE_DIR}' does not exist or does not contain "
            "Build/CMakeLists.txt or CMakeLists.txt")
    endif()
else()
    FetchContent_Declare(
        JoltPhysics
        GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git
        GIT_TAG v5.2.0
        GIT_SHALLOW TRUE
        SOURCE_SUBDIR Build
    )
endif()
FetchContent_MakeAvailable(JoltPhysics)

add_library(sim_collision
    collision_proxy.cpp
    broadphase.cpp
    narrowphase_ccd.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../physics/local_solver.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../physics/jolt_physics_backend.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../physics/physics_backend_adapter.cpp
)

# Jolt is strictly PRIVATE to sim_collision so Jolt headers/macros never leak into
# downstream targets (sim_world, sim_runtime, gs_sim_c_api, etc.).
target_link_libraries(sim_collision
    PUBLIC
        sim_core
    PRIVATE
        Jolt
)

target_include_directories(sim_collision PUBLIC
    ${CMAKE_SOURCE_DIR}
)

target_compile_features(sim_collision PUBLIC cxx_std_17)
set_target_properties(sim_collision PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
