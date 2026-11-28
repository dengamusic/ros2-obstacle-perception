# Builds the Patchwork++ baseline runner against a pinned checkout (see build.sh). Not part of the stack.
cmake_minimum_required(VERSION 3.16)
project(patchworkpp_baseline LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_BUILD_TYPE Release)
set(USE_SYSTEM_EIGEN3 ON CACHE BOOL "" FORCE)
add_subdirectory(${PATCHWORK_SRC}/cpp patchwork)
add_executable(patchworkpp_runner runner.cpp)
target_link_libraries(patchworkpp_runner PRIVATE patchworkpp::ground_seg_cores)
