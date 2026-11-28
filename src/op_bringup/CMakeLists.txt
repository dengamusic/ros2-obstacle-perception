cmake_minimum_required(VERSION 3.16)
project(op_bringup)
find_package(ament_cmake REQUIRED)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(launch_testing_ament_cmake REQUIRED)
  # Software-in-the-loop fault-injection test (synthetic bag unless SIL_BAG is set; see test/test_sil.py).
  add_launch_test(test/test_sil.py TIMEOUT 900 ENV
    FASTRTPS_DEFAULT_PROFILES_FILE=${CMAKE_CURRENT_SOURCE_DIR}/config/fastdds_large_messages.xml
    ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST)
endif()
ament_package()
