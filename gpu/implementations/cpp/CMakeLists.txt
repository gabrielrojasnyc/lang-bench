cmake_minimum_required(VERSION 3.22)
project(lang_bench_gpu_cpp CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_SOURCE_DIR}/../../../.toolchains/google-benchmark google-benchmark EXCLUDE_FROM_ALL)

set(BRIDGE ${CMAKE_SOURCE_DIR}/../../bridge)

foreach(workload detection generation)
  add_executable(${workload}_bench src/${workload}_bench.cpp src/${workload}.cpp)
  target_compile_options(${workload}_bench PRIVATE -Wall -Wextra)
  target_include_directories(${workload}_bench PRIVATE ${BRIDGE})
  target_link_libraries(${workload}_bench benchmark::benchmark)
endforeach()
target_link_libraries(detection_bench ${BRIDGE}/build/libdetector.so)
target_link_libraries(generation_bench ${BRIDGE}/build/libgenerator.so)
