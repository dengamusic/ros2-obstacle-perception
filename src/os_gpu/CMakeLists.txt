cmake_minimum_required(VERSION 3.18)
project(os_gpu LANGUAGES CXX)

# The GPU package is optional: without a CUDA compiler and TensorRT (e.g. the CPU-only CI image) it builds
# nothing and the stack runs LiDAR-only.
include(CheckLanguage)
check_language(CUDA)
find_library(NVINFER nvinfer)
find_package(ament_cmake REQUIRED)
if(NOT CMAKE_CUDA_COMPILER OR NOT NVINFER)
  message(WARNING "os_gpu: CUDA compiler or TensorRT not found - skipping the GPU segmentation package")
  ament_package()
  return()
endif()
enable_language(CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86 89)  # Ampere (A40/A6000/RTX 30) and Ada (RTX 40, L40)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra> $<$<COMPILE_LANGUAGE:CXX>:-Werror>)

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(diagnostic_updater REQUIRED)

# ROS-free segmentation library.
add_library(os_gpu_core SHARED src/trt_segmenter.cpp src/kernels.cu)
target_include_directories(os_gpu_core PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(os_gpu_core PUBLIC CUDA::cudart ${NVINFER})

add_executable(segment_offline tools/segment_offline.cpp)
target_link_libraries(segment_offline os_gpu_core opencv_core opencv_imgcodecs opencv_imgproc)

add_library(os_gpu_nodes SHARED src/segmentation_node.cpp)
target_link_libraries(os_gpu_nodes os_gpu_core rclcpp::rclcpp rclcpp_lifecycle::rclcpp_lifecycle
  rclcpp_components::component ${sensor_msgs_TARGETS} diagnostic_updater::diagnostic_updater)
rclcpp_components_register_node(os_gpu_nodes PLUGIN "os_gpu::SegmentationNode" EXECUTABLE segmentation)

install(TARGETS os_gpu_core os_gpu_nodes ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS segment_offline DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_os_gpu test/test_kernels.cpp)
  target_link_libraries(test_os_gpu os_gpu_core)
endif()

ament_package()
