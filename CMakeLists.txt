cmake_minimum_required(VERSION 3.20)
project(gs_sim VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_SHARED_LIBS "Build internal simulation libraries as shared libraries (default OFF: static)" OFF)
option(GS_BUILD_GPU "Build Vulkan GPU rendering subsystem (sim_gpu)" ON)
option(GS_BUILD_TOOLS "Build offline C++17 map/asset tools" ON)
option(GS_BUILD_TESTS "Build unit and integration tests" ON)

find_package(Threads REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(nlohmann_json REQUIRED)

if(GS_BUILD_GPU)
    find_package(Vulkan REQUIRED)
    find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)
endif()

set(_GS_OWN_SUBDIRS)

add_subdirectory(engine/core)
list(APPEND _GS_OWN_SUBDIRS engine/core)

if(EXISTS "${CMAKE_SOURCE_DIR}/engine/assets/CMakeLists.txt")
    add_subdirectory(engine/assets)
    list(APPEND _GS_OWN_SUBDIRS engine/assets)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/simulation/collision/CMakeLists.txt")
    add_subdirectory(simulation/collision)
    list(APPEND _GS_OWN_SUBDIRS simulation/collision)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/simulation/world/CMakeLists.txt")
    add_subdirectory(simulation/world)
    list(APPEND _GS_OWN_SUBDIRS simulation/world)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/simulation/runtime/CMakeLists.txt")
    add_subdirectory(simulation/runtime)
    list(APPEND _GS_OWN_SUBDIRS simulation/runtime)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/sensors/CMakeLists.txt")
    add_subdirectory(sensors)
    list(APPEND _GS_OWN_SUBDIRS sensors)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/interfaces/CMakeLists.txt")
    add_subdirectory(interfaces)
    list(APPEND _GS_OWN_SUBDIRS interfaces)
endif()

if(GS_BUILD_GPU AND EXISTS "${CMAKE_SOURCE_DIR}/engine/rhi/vulkan/CMakeLists.txt")
    add_subdirectory(engine/rhi/vulkan)
    list(APPEND _GS_OWN_SUBDIRS engine/rhi/vulkan)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/app/CMakeLists.txt")
    add_subdirectory(app)
    list(APPEND _GS_OWN_SUBDIRS app)
endif()

if(GS_BUILD_TOOLS AND EXISTS "${CMAKE_SOURCE_DIR}/tools/CMakeLists.txt")
    add_subdirectory(tools)
    list(APPEND _GS_OWN_SUBDIRS tools)
endif()

if(GS_BUILD_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)
    add_subdirectory(tests)
    list(APPEND _GS_OWN_SUBDIRS tests)
endif()

# Apply project-wide -Wall -Wextra warnings strictly to GS-Sim's own targets
# without leaking flags into third-party FetchContent builds (e.g., JoltPhysics).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    foreach(_gs_dir IN LISTS _GS_OWN_SUBDIRS)
        get_directory_property(_gs_targets
            DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${_gs_dir}"
            BUILDSYSTEM_TARGETS
        )
        foreach(_gs_tgt IN LISTS _gs_targets)
            if(_gs_tgt STREQUAL "Jolt")
                continue()
            endif()
            get_target_property(_gs_tgt_type "${_gs_tgt}" TYPE)
            if(_gs_tgt_type MATCHES "^(STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY|OBJECT_LIBRARY|EXECUTABLE)$")
                get_target_property(_gs_existing_opts "${_gs_tgt}" COMPILE_OPTIONS)
                if(NOT _gs_existing_opts OR NOT "-Wall" IN_LIST _gs_existing_opts)
                    target_compile_options("${_gs_tgt}" PRIVATE -Wall)
                endif()
                if(NOT _gs_existing_opts OR NOT "-Wextra" IN_LIST _gs_existing_opts)
                    target_compile_options("${_gs_tgt}" PRIVATE -Wextra)
                endif()
            endif()
        endforeach()
    endforeach()
endif()
