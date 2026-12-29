add_library(sim_sensors STATIC
    stream_registry.cpp
    camera/models/camera_models.cpp
    camera/distortion/ray_lut.cpp
    camera/isp/pixel_format.cpp
    lidar/lidar_sensor.cpp
    ultrasonic/uss_sensor.cpp
    radar/radar_sensor.cpp
    imu/imu_sensor.cpp
    gnss/gnss_sensor.cpp
    ground_truth.cpp
)

target_include_directories(sim_sensors PUBLIC
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(sim_sensors PUBLIC
    sim_core
)

target_compile_features(sim_sensors PUBLIC cxx_std_17)
set_target_properties(sim_sensors PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
