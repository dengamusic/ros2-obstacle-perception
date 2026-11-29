cmake_minimum_required(VERSION 3.16)
project(op_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror)
option(OP_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(OP_COVERAGE "Build with coverage instrumentation" OFF)
if(OP_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()
if(OP_COVERAGE)
  add_compile_options(--coverage -O0)
  add_link_options(--coverage)
endif()

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)

# The algorithm library: Eigen + yaml-cpp only, no ROS, no PCL.
add_library(op_core
  src/ground_segmentation.cpp src/clustering.cpp src/box_fit.cpp src/kitti_io.cpp src/params_yaml.cpp src/painting.cpp src/image_quality.cpp)
target_include_directories(op_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(op_core PUBLIC Eigen3::Eigen yaml-cpp)
set_target_properties(op_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# Offline runner (PCL for the PCL clustering baseline, OpenCV to read camera class maps).
# PCL's config loads VTK, whose Ubuntu 24.04 package references MPI::MPI_C without providing it. Nothing we
# link uses VTK, so an empty stand-in target is enough.
if(NOT TARGET MPI::MPI_C)
  add_library(MPI::MPI_C INTERFACE IMPORTED)
endif()
find_package(PCL QUIET COMPONENTS common search segmentation)
find_package(OpenCV QUIET COMPONENTS core imgcodecs imgproc)
if(PCL_FOUND AND OpenCV_FOUND)
  add_executable(run_offline tools/run_offline.cpp)
  # PCL headers do not survive our warning set; treat them as system headers.
  target_include_directories(run_offline SYSTEM PRIVATE ${PCL_INCLUDE_DIRS})
  target_link_libraries(run_offline op_core ${PCL_LIBRARIES} opencv_core opencv_imgcodecs)
  target_compile_options(run_offline PRIVATE -Wno-conversion)
  install(TARGETS run_offline DESTINATION lib/${PROJECT_NAME})
  # Image-quality statistics on clean and synthetically degraded frames, to set the monitor's thresholds.
  add_executable(image_quality_offline tools/image_quality_offline.cpp)
  target_link_libraries(image_quality_offline op_core opencv_core opencv_imgcodecs opencv_imgproc)
  install(TARGETS image_quality_offline DESTINATION lib/${PROJECT_NAME})
endif()

install(DIRECTORY include/ DESTINATION include)
install(TARGETS op_core EXPORT export_op_core ARCHIVE DESTINATION lib LIBRARY DESTINATION lib)
ament_export_targets(export_op_core HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3 yaml-cpp)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_op_core
    test/test_ground_segmentation.cpp test/test_clustering.cpp test/test_box_fit.cpp test/test_params_yaml.cpp test/test_painting.cpp test/test_image_quality.cpp test/test_kitti_io.cpp
    test/synthetic.cpp)
  target_link_libraries(test_op_core op_core)
  target_compile_definitions(test_op_core PRIVATE TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data")
endif()

ament_package()
