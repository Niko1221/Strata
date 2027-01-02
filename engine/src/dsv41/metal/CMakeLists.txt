# engine/src/dsv41/metal/CMakeLists.txt
# Standalone or parent-compatible Apple Silicon Metal 3.1/4 backend for strata-dsv41.
# Baseline arm64 ONLY (ZERO +i8mm flags for M1..M5 safety).
# Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

cmake_minimum_required(VERSION 3.24)
get_filename_component(_ds4_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum macOS deployment target")
  project(strata-dsv41-metal LANGUAGES CXX OBJCXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_OBJCXX_STANDARD 20)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  option(STRATA_BUILD_TESTS "Build strata-dsv41 Metal tests" ON)
  find_package(Threads REQUIRED)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
endif()

set(_ds4_metal_gen "${CMAKE_CURRENT_BINARY_DIR}/metal_gen")
file(MAKE_DIRECTORY "${_ds4_metal_gen}")

set(_ds4_air "${_ds4_metal_gen}/ds4_mv_quant.air")
set(_ds4_lib "${_ds4_metal_gen}/ds4_mv_kernels.metallib")
set(_ds4_hdr "${_ds4_metal_gen}/ds4_mv_metallib_embedded.h")

add_custom_command(
  OUTPUT "${_ds4_air}"
  COMMAND xcrun -sdk macosx metal -std=metal3.1 -O3
          -c "${CMAKE_CURRENT_SOURCE_DIR}/shaders/ds4_mv_quant.metal"
          -o "${_ds4_air}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/ds4_mv_quant.metal"
  COMMENT "Compiling cleanroom ds4_mv_quant.metal"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_ds4_lib}"
  COMMAND xcrun -sdk macosx metallib "${_ds4_air}" -o "${_ds4_lib}"
  DEPENDS "${_ds4_air}"
  COMMENT "Linking ds4_mv_kernels.metallib"
  VERBATIM
)

add_custom_command(
  OUTPUT "${_ds4_hdr}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/embed_metallib.py"
          "${_ds4_lib}" "${_ds4_hdr}"
  DEPENDS "${_ds4_lib}" "${CMAKE_CURRENT_SOURCE_DIR}/embed_metallib.py"
  COMMENT "Embedding ds4_mv_kernels.metallib"
  VERBATIM
)

add_library(strata_dsv41_metal STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_metal_backend.mm"
  "${_ds4_hdr}"
)
target_include_directories(strata_dsv41_metal PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ds4_engine_root}/include"
  PRIVATE "${_ds4_metal_gen}"
)
target_compile_definitions(strata_dsv41_metal PRIVATE DS4_METAL_EMBED_LIB=1)
target_compile_options(strata_dsv41_metal PRIVATE
  -O2
  -ffp-contract=off
  $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)
target_link_libraries(strata_dsv41_metal PUBLIC
  "-framework Metal"
  "-framework Foundation"
  Threads::Threads
)

if(STRATA_BUILD_TESTS AND EXISTS "${_ds4_engine_root}/tests/dsv41/ds4_metal_test.mm")
  enable_testing()
  add_executable(ds4_metal_test "${_ds4_engine_root}/tests/dsv41/ds4_metal_test.mm")
  target_link_libraries(ds4_metal_test PRIVATE strata_dsv41_metal)
  target_compile_options(ds4_metal_test PRIVATE -O2 -ffp-contract=off $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  set_target_properties(ds4_metal_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_metal_test COMMAND ds4_metal_test)
endif()
