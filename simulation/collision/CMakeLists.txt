add_library(sim_collision STATIC
    collision_proxy.cpp
    broadphase.cpp
    narrowphase_ccd.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../physics/local_solver.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../physics/physics_backend_adapter.cpp
)

target_link_libraries(sim_collision PUBLIC
    sim_core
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
