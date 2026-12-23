# engine/src/dsv41/hip/CMakeLists.txt
# Standalone or parent-compatible AMD HIP 4-arch backend for strata-dsv41.
# Supports RDNA4 (gfx1201), RDNA3.5 (gfx1151), RDNA3 (gfx1100), RDNA2 (gfx1031) on Linux & Windows.
# Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

cmake_minimum_required(VERSION 3.24)
get_filename_component(_ds4_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata-dsv41-hip LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "gfx1031;gfx1100;gfx1151;gfx1201" CACHE STRING "AMD RDNA2/3/3.5/4 targets" FORCE)
  endif()
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  find_package(hip CONFIG REQUIRED)
  find_package(Threads REQUIRED)
  option(STRATA_BUILD_TESTS "Build strata-dsv41 HIP tests" ON)
endif()

set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_hip_kernels.hip" PROPERTIES LANGUAGE HIP)

add_library(strata_dsv41_hip STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_hip_kernels.hip"
)
target_include_directories(strata_dsv41_hip PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ds4_engine_root}/include"
)
target_compile_definitions(strata_dsv41_hip PUBLIC STRATA_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
target_link_libraries(strata_dsv41_hip PUBLIC hip::host Threads::Threads)

if(STRATA_BUILD_TESTS AND EXISTS "${_ds4_engine_root}/tests/dsv41/ds4_hip_test.cpp")
  enable_testing()
  add_executable(ds4_hip_test "${_ds4_engine_root}/tests/dsv41/ds4_hip_test.cpp")
  target_link_libraries(ds4_hip_test PRIVATE strata_dsv41_hip)
  set_target_properties(ds4_hip_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_hip_test COMMAND ds4_hip_test)
endif()
