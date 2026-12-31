cmake_minimum_required(VERSION 3.22)
project(lang_bench_cpp CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_SOURCE_DIR}/../../../.toolchains/google-benchmark google-benchmark EXCLUDE_FROM_ALL)

add_library(model src/model.cpp)
target_compile_options(model PRIVATE -Wall -Wextra)

add_executable(tokens src/tokens.cpp)
target_link_libraries(tokens model)

add_executable(bench src/bench.cpp)
target_link_libraries(bench model benchmark::benchmark)
