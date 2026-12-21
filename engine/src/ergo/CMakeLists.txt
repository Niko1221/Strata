# engine/src/ergo/CMakeLists.txt - Standalone & integrated CMake build for `strata-ergo`
# Amazon-FMR/Ergo (1.1T / 55B active MoE) 12 GB VRAM Streaming Inference Engine
# MIT License - Copyright (c) 2026 Strata contributors
cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_ergo VERSION 0.1.0 LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  option(STRATA_ENABLE_CUDA "Build CUDA 12GB-VRAM streaming backend for strata-ergo" ON)
endif()

add_executable(strata-ergo
  "${CMAKE_CURRENT_SOURCE_DIR}/ergo_main.cpp"
)
target_include_directories(strata-ergo PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
)

if(MSVC)
  target_compile_options(strata-ergo PRIVATE /W4 /wd4996 /utf-8)
  target_compile_definitions(strata-ergo PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
  target_compile_options(strata-ergo PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

if(STRATA_ENABLE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  if(NOT DEFINED STRATA_ERGO_CUDA_ARCHS OR "${STRATA_ERGO_CUDA_ARCHS}" STREQUAL "")
    if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
      set(STRATA_ERGO_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
    elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
      set(STRATA_ERGO_CUDA_ARCHS "75;80;86;89;120")
    else()
      set(STRATA_ERGO_CUDA_ARCHS "75;80;86;89")
    endif()
  endif()

  add_library(strata_ergo_cuda STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/cuda/ergo_cuda_backend.cu"
  )
  target_include_directories(strata_ergo_cuda PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/cuda"
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
  )
  set_target_properties(strata_ergo_cuda PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${STRATA_ERGO_CUDA_ARCHS}"
    CUDA_RUNTIME_LIBRARY Shared
    POSITION_INDEPENDENT_CODE ON
  )
  target_compile_options(strata_ergo_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  if(MSVC)
    target_compile_definitions(strata_ergo_cuda PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(strata_ergo_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/wd4819>)
  endif()
  target_link_libraries(strata_ergo_cuda PUBLIC CUDA::cudart)

  target_compile_definitions(strata-ergo PRIVATE STRATA_ERGO_ENABLE_CUDA=1)
  target_link_libraries(strata-ergo PRIVATE strata_ergo_cuda)
  if(STRATA_UNIFIED_FAMILIES AND TARGET strata)
    add_library(strata_ergo STATIC ergo_main.cpp)
    target_include_directories(strata_ergo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../include" "${CMAKE_CURRENT_SOURCE_DIR}/..")
    target_compile_definitions(strata_ergo PRIVATE STRATA_UNIFIED_ENTRYPOINT=1 STRATA_ERGO_ENABLE_CUDA=1)
    if(MSVC)
      target_compile_options(strata_ergo PRIVATE /utf-8 /wd4996)
      target_compile_definitions(strata_ergo PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    target_link_libraries(strata_ergo PRIVATE strata_ergo_cuda)
    if(NOT STRATA_BUILD_ERGO)
      set_target_properties(strata-ergo PROPERTIES EXCLUDE_FROM_ALL YES)
    endif()
  endif()
else()
  target_compile_definitions(strata-ergo PRIVATE STRATA_PROJECT_CPU_ONLY=1)
endif()
