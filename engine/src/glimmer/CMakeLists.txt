# engine/src/glimmer/CMakeLists.txt - Standalone & parent-compatible Muse-Glimmer 1.5 GGUF + DFlash-2 engine

cmake_minimum_required(VERSION 3.24)

get_filename_component(_glimmer_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

# Single-source-of-truth engine version from engine/CMakeLists.txt (matching nemochonk/CMakeLists.txt).
if(NOT DEFINED GLIMMER_VERSION OR GLIMMER_VERSION STREQUAL "")
  set(GLIMMER_VERSION "0.1.89")
  if(EXISTS "${_glimmer_engine_root}/CMakeLists.txt")
    file(STRINGS "${_glimmer_engine_root}/CMakeLists.txt" _glimmer_ver_lines
      REGEX "^project\\(strata VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
    if(_glimmer_ver_lines)
      list(GET _glimmer_ver_lines 0 _glimmer_ver_line)
      if(_glimmer_ver_line MATCHES "VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(GLIMMER_VERSION "${CMAKE_MATCH_1}")
      endif()
    endif()
  endif()
endif()

set(_glimmer_standalone OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_glimmer_standalone ON)
  project(strata-glimmer LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()

  option(STRATA_ENABLE_HIP "Enable AMD HIP backend" OFF)
  option(STRATA_ENABLE_CUDA "Enable CUDA backend" ON)
  option(STRATA_BUILD_TESTS "Build strata-glimmer unit tests" OFF)

  if(STRATA_ENABLE_HIP)
    set(STRATA_ENABLE_CUDA OFF CACHE BOOL "Enable CUDA backend" FORCE)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
      set(CMAKE_HIP_ARCHITECTURES "gfx1031;gfx1100;gfx1151;gfx1201" CACHE STRING "HIP architectures" FORCE)
    endif()
    enable_language(HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    find_package(hip CONFIG REQUIRED)
    find_package(Threads REQUIRED)
  else()
    # #585: Link shared CUDA runtime consistently on MSVC to avoid duplicate cudart symbols.
    if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
      set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
    endif()

    # #4023: Snapshot whether the caller supplied CMAKE_CUDA_ARCHITECTURES or CUDAARCHS
    # BEFORE enable_language(CUDA), because CMake populates CMAKE_CUDA_ARCHITECTURES inside it.
    set(_glimmer_cuda_arch_defaulted OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
      set(_glimmer_cuda_arch_defaulted ON)
    endif()

    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    if(_glimmer_cuda_arch_defaulted)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120a;121a" CACHE STRING "CUDA architectures" FORCE)
      else()
        set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90" CACHE STRING "CUDA architectures" FORCE)
      endif()
      message(STATUS "strata-glimmer: auto-selected CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} (CUDA ${CMAKE_CUDA_COMPILER_VERSION})")
    endif()

    find_package(CUDAToolkit REQUIRED)
    find_package(Threads REQUIRED)
  endif()
else()
  if((NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP) OR STRATA_HIP_GFX906)
    return()
  endif()
endif()

option(STRATA_GLIMMER_AVX2 "Enable AVX2/FMA compile flag for glimmer_vision.cpp on MSVC x86-64" OFF)

set(_glimmer_includes
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_glimmer_engine_root}/third_party/stb
  ${_glimmer_engine_root}/include
)

if(STRATA_ENABLE_HIP)
  # Cleanroom AMD HIP backend uses native Wave32 WMMA + tiled dense GEMMs (zero hipBLAS/rocBLAS/hipBLASLt!).
  set(_glimmer_libs
    hip::host
    Threads::Threads
  )
  set(_glimmer_hipblaslt_def "STRATA_GLIMMER_HAS_HIPBLASLT=0")
  set(_glimmer_gpu_srcs
    hip/glimmer_hip_engine.cu
    hip/glimmer_hip_quant.cu
  )
  set_source_files_properties(${_glimmer_gpu_srcs} PROPERTIES LANGUAGE HIP)
else()
  set(_glimmer_libs
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    Threads::Threads
  )
  set(_glimmer_gpu_srcs
    glimmer_engine.cu
    nc_kquant_kernels.cu
  )
endif()
if(UNIX AND NOT APPLE)
  list(APPEND _glimmer_libs ${CMAKE_DL_LIBS})
endif()

set(_glimmer_cpu_ffn_srcs
  glimmer_cpu_ffn_base.cpp
  glimmer_cpu_ffn_avx2.cpp
  glimmer_cpu_ffn_avx512.cpp
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  if(MSVC)
    set_source_files_properties(glimmer_cpu_ffn_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
      set_source_files_properties(glimmer_cpu_ffn_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni;/clang:-ffp-contract=off")
    else()
      set_source_files_properties(glimmer_cpu_ffn_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif()
  else()
    set_source_files_properties(glimmer_cpu_ffn_base.cpp glimmer_main.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=off")
    set_source_files_properties(glimmer_cpu_ffn_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(glimmer_cpu_ffn_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()

add_executable(strata-glimmer
  glimmer_main.cpp
  glimmer_vision.cpp
  ${_glimmer_gpu_srcs}
  ${_glimmer_cpu_ffn_srcs}
)
if(COMMAND strata_utf8_manifest)
  strata_utf8_manifest(strata-glimmer)
elseif(WIN32 AND STRATA_ENABLE_HIP AND EXISTS "${_glimmer_engine_root}/cmake/strata-utf8.manifest")
  target_link_options(strata-glimmer PRIVATE
    "LINKER:/MANIFEST:EMBED"
    "LINKER:/MANIFESTINPUT:${_glimmer_engine_root}/cmake/strata-utf8.manifest")
endif()
if(_glimmer_standalone)
  if(STRATA_ENABLE_HIP)
    set_target_properties(strata-glimmer PROPERTIES HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
  else()
    set_target_properties(strata-glimmer PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
endif()
target_include_directories(strata-glimmer PRIVATE ${_glimmer_includes})
target_compile_definitions(strata-glimmer PRIVATE GLIMMER_VERSION="${GLIMMER_VERSION}")
if(STRATA_ENABLE_HIP)
  target_compile_definitions(strata-glimmer PRIVATE
    STRATA_GLIMMER_HIP=1
    $<$<COMPILE_LANGUAGE:HIP>:STRATA_USE_HIP=1>
    ${_glimmer_hipblaslt_def}
    $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
  )
  target_compile_options(strata-glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-value>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off;-Wno-unused-value>
  )
  if(WIN32)
    list(APPEND _glimmer_libs dxgi)
  endif()
else()
  target_compile_options(strata-glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off>
  )
endif()
# GCC/Clang x86-64 uses per-function runtime CPUID dispatch in glimmer_vision.cpp with no file-level AVX2 flag.
# MSVC opt-in stays OFF by default so baseline TUs are never tainted with AVX2.
if(STRATA_GLIMMER_AVX2 AND MSVC)
  set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
endif()
target_link_libraries(strata-glimmer PRIVATE ${_glimmer_libs})
if(WIN32)
  if(MSVC)
    target_link_options(strata-glimmer PRIVATE /STACK:33554432)
    if(NOT STRATA_ENABLE_HIP)
      set_target_properties(strata-glimmer PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    endif()
  elseif(STRATA_ENABLE_HIP)
    target_link_options(strata-glimmer PRIVATE "LINKER:/STACK:33554432")
  endif()
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(STRATA_BUILD_TESTS AND NOT STRATA_ENABLE_HIP)
  add_executable(glimmer_unit_tests
    tests/glimmer_unit_tests.cu
    glimmer_vision.cpp
    nc_kquant_kernels.cu
    ${_glimmer_cpu_ffn_srcs}
  )
  if(COMMAND strata_utf8_manifest)
    strata_utf8_manifest(glimmer_unit_tests)
  endif()
  if(_glimmer_standalone)
    set_target_properties(glimmer_unit_tests PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  target_include_directories(glimmer_unit_tests PRIVATE ${_glimmer_includes})
  target_compile_definitions(glimmer_unit_tests PRIVATE GLIMMER_VERSION="${GLIMMER_VERSION}")
  target_compile_options(glimmer_unit_tests PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off>
  )
  target_link_libraries(glimmer_unit_tests PRIVATE ${_glimmer_libs})
  if(MSVC)
    target_link_options(glimmer_unit_tests PRIVATE /STACK:33554432)
    set_target_properties(glimmer_unit_tests PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  endif()
  set_target_properties(glimmer_unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  enable_testing()
  add_test(NAME glimmer_unit_tests COMMAND glimmer_unit_tests)
  set_tests_properties(glimmer_unit_tests PROPERTIES SKIP_RETURN_CODE 77)
endif()
