add_library(sim_core STATIC
    core_impl.cpp
)

target_include_directories(sim_core PUBLIC
    ${CMAKE_SOURCE_DIR}
)

target_compile_features(sim_core PUBLIC cxx_std_17)
set_target_properties(sim_core PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
