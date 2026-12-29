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

add_subdirectory(engine/core)

if(EXISTS "${CMAKE_SOURCE_DIR}/engine/assets/CMakeLists.txt")
    add_subdirectory(engine/assets)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/simulation/collision/CMakeLists.txt")
    add_subdirectory(simulation/collision)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/simulation/world/CMakeLists.txt")
    add_subdirectory(simulation/world)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/simulation/runtime/CMakeLists.txt")
    add_subdirectory(simulation/runtime)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/sensors/CMakeLists.txt")
    add_subdirectory(sensors)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/interfaces/CMakeLists.txt")
    add_subdirectory(interfaces)
endif()

if(GS_BUILD_GPU AND EXISTS "${CMAKE_SOURCE_DIR}/engine/rhi/vulkan/CMakeLists.txt")
    add_subdirectory(engine/rhi/vulkan)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/app/CMakeLists.txt")
    add_subdirectory(app)
endif()

if(GS_BUILD_TOOLS AND EXISTS "${CMAKE_SOURCE_DIR}/tools/CMakeLists.txt")
    add_subdirectory(tools)
endif()

if(GS_BUILD_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)
    add_subdirectory(tests)
endif()
