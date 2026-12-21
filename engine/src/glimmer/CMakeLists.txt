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
option(STRATA_ENABLE_SYCL "Enable Intel Arc SYCL backend for strata-glimmer" OFF)
set(STRATA_SYCL_AOT "bmg-g31,bmg-g21" CACHE STRING "SYCL AOT targets (e.g. bmg-g31,bmg-g21 or empty for SPIR-V JIT)")
set(STRATA_SYCL_LINK_JOBS "8" CACHE STRING "Parallel AOT ocloc link jobs (-fsycl-max-parallel-link-jobs)")
option(STRATA_BUILD_TESTS "Build strata-glimmer unit tests" OFF)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_glimmer_standalone ON)
  project(strata-glimmer LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  find_package(Threads REQUIRED)
  if(NOT STRATA_ENABLE_SYCL)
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
    option(STRATA_ENABLE_CUDA "Enable CUDA backend" ON)
  endif()
else()
  if(NOT STRATA_ENABLE_SYCL AND (NOT STRATA_ENABLE_CUDA OR STRATA_HIP_GFX906))
    return()
  endif()
endif()

option(STRATA_GLIMMER_AVX2 "Enable AVX2/FMA compile flag for glimmer_vision.cpp on MSVC x86-64" OFF)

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

# ---- Intel Arc SYCL Backend Branch (Xe2 bmg-g31 B70 / bmg-g21 B580 + Linux/Windows portable) ----
if(STRATA_ENABLE_SYCL)
  set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)
  set(_glimmer_sycl_compile -fsycl -fsycl-device-code-split=per_kernel)
  set(_glimmer_sycl_link -fsycl -fsycl-device-code-split=per_kernel)

  set(_sycl_aot_devs "${STRATA_SYCL_AOT}")
  set(_sycl_with_spir64 OFF)
  if(_sycl_aot_devs MATCHES "(^|,)spir64(,|$)")
    set(_sycl_with_spir64 ON)
    string(REGEX REPLACE "(^|,)spir64" "" _sycl_aot_devs "${_sycl_aot_devs}")
    string(REGEX REPLACE "^,|,+$" "" _sycl_aot_devs "${_sycl_aot_devs}")
  endif()

  if(_sycl_aot_devs)
    if(_sycl_with_spir64)
      list(APPEND _glimmer_sycl_compile -fsycl-targets=spir64_gen,spir64)
      list(APPEND _glimmer_sycl_link -fsycl-targets=spir64_gen,spir64
        -Xsycl-target-backend=spir64_gen "-device ${_sycl_aot_devs} -options -cl-fp32-correctly-rounded-divide-sqrt"
        -Xsycl-target-backend=spir64 "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
    else()
      list(APPEND _glimmer_sycl_compile -fsycl-targets=spir64_gen)
      list(APPEND _glimmer_sycl_link -fsycl-targets=spir64_gen
        -Xsycl-target-backend=spir64_gen "-device ${_sycl_aot_devs} -options -cl-fp32-correctly-rounded-divide-sqrt")
    endif()
    if(STRATA_SYCL_LINK_JOBS GREATER 1)
      list(APPEND _glimmer_sycl_link -fsycl-max-parallel-link-jobs=${STRATA_SYCL_LINK_JOBS})
    endif()
    if(_sycl_aot_devs MATCHES "(bmg|lnl)")
      add_compile_definitions(STRATA_GLIMMER_XE2_ESIMD=1)
    endif()
    message(STATUS "strata-glimmer SYCL: AOT targets='${_sycl_aot_devs}' spir64=${_sycl_with_spir64}")
  else()
    list(APPEND _glimmer_sycl_link -Xsycl-target-backend=spir64
      "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
    add_compile_definitions(STRATA_GLIMMER_XE2_ESIMD=1)
    message(STATUS "strata-glimmer SYCL: universal SPIR-V JIT build")
  endif()

  if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(_glimmer_sycl_fp /fp:precise)
  else()
    set(_glimmer_sycl_fp -fp-model=precise)
  endif()

  set(_glimmer_sycl_srcs
    sycl/glimmer_sycl_rt.dp.cpp
    sycl/glimmer_sycl_kernels.dp.cpp
    sycl/glimmer_sycl_kquant.dp.cpp
    sycl/glimmer_sycl_xmx_esimd.dp.cpp
    sycl/glimmer_sycl_bitplane_esimd.dp.cpp
    sycl/glimmer_sycl_engine.dp.cpp
  )
  set_source_files_properties(${_glimmer_sycl_srcs} PROPERTIES
    COMPILE_OPTIONS "${_glimmer_sycl_compile};${_glimmer_sycl_fp};-Wno-unused-parameter;-Wno-unused-variable;-Wno-deprecated-declarations;-Wno-ignored-attributes"
  )

  set(_glimmer_sycl_includes
    ${CMAKE_CURRENT_SOURCE_DIR}/sycl
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${_glimmer_engine_root}/third_party/stb
    ${_glimmer_engine_root}/include
  )
  set(_glimmer_sycl_libs Threads::Threads)
  if(UNIX AND NOT APPLE)
    list(APPEND _glimmer_sycl_libs ${CMAKE_DL_LIBS})
  endif()
  if(WIN32)
    get_filename_component(_icx_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(_icx_root "${_icx_bin_dir}" DIRECTORY)
    file(GLOB _icx_rt_builtins "${_icx_root}/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
    if(_icx_rt_builtins)
      list(GET _icx_rt_builtins 0 _icx_rt_builtins_lib)
      list(APPEND _glimmer_sycl_libs "${_icx_rt_builtins_lib}")
    endif()
  endif()

  add_executable(strata-glimmer
    glimmer_main.cpp
    glimmer_vision.cpp
    ${_glimmer_cpu_ffn_srcs}
    ${_glimmer_sycl_srcs}
  )
  if(COMMAND strata_utf8_manifest)
    strata_utf8_manifest(strata-glimmer)
  endif()
  target_include_directories(strata-glimmer PRIVATE ${_glimmer_sycl_includes})
  target_compile_definitions(strata-glimmer PRIVATE GLIMMER_VERSION="${GLIMMER_VERSION}" STRATA_GLIMMER_SYCL=1)
  if(STRATA_GLIMMER_AVX2 AND MSVC)
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  endif()
  target_link_libraries(strata-glimmer PRIVATE ${_glimmer_sycl_libs})
  target_link_options(strata-glimmer PRIVATE ${_glimmer_sycl_link})
  if(MSVC OR WIN32)
    target_link_options(strata-glimmer PRIVATE -Xlinker /STACK:33554432)
  endif()
  set_target_properties(strata-glimmer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  if(STRATA_BUILD_TESTS)
    set(_glimmer_sycl_test_srcs
      sycl/glimmer_sycl_tests.dp.cpp
      sycl/glimmer_sycl_rt.dp.cpp
      sycl/glimmer_sycl_kernels.dp.cpp
      sycl/glimmer_sycl_kquant.dp.cpp
      sycl/glimmer_sycl_xmx_esimd.dp.cpp
      sycl/glimmer_sycl_bitplane_esimd.dp.cpp
    )
    set_source_files_properties(sycl/glimmer_sycl_tests.dp.cpp PROPERTIES
      COMPILE_OPTIONS "${_glimmer_sycl_compile};${_glimmer_sycl_fp};-Wno-unused-parameter;-Wno-unused-variable;-Wno-deprecated-declarations"
    )
    add_executable(glimmer_unit_tests
      ${_glimmer_sycl_test_srcs}
      glimmer_vision.cpp
      ${_glimmer_cpu_ffn_srcs}
    )
    if(COMMAND strata_utf8_manifest)
      strata_utf8_manifest(glimmer_unit_tests)
    endif()
    target_include_directories(glimmer_unit_tests PRIVATE ${_glimmer_sycl_includes})
    target_compile_definitions(glimmer_unit_tests PRIVATE GLIMMER_VERSION="${GLIMMER_VERSION}" STRATA_GLIMMER_SYCL=1)
    target_link_libraries(glimmer_unit_tests PRIVATE ${_glimmer_sycl_libs})
    target_link_options(glimmer_unit_tests PRIVATE ${_glimmer_sycl_link})
    if(MSVC OR WIN32)
      target_link_options(glimmer_unit_tests PRIVATE -Xlinker /STACK:33554432)
    endif()
    set_target_properties(glimmer_unit_tests PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    enable_testing()
    add_test(NAME glimmer_unit_tests COMMAND glimmer_unit_tests)
    set_tests_properties(glimmer_unit_tests PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  return()
endif()

set(_glimmer_includes
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_glimmer_engine_root}/third_party/stb
  ${_glimmer_engine_root}/include
)

set(_glimmer_libs
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
)
if(UNIX AND NOT APPLE)
  list(APPEND _glimmer_libs ${CMAKE_DL_LIBS})
endif()

add_executable(strata-glimmer
  glimmer_main.cpp
  glimmer_engine.cu
  glimmer_vision.cpp
  nc_kquant_kernels.cu
  ${_glimmer_cpu_ffn_srcs}
)
if(COMMAND strata_utf8_manifest)
  strata_utf8_manifest(strata-glimmer)
endif()
if(_glimmer_standalone)
  set_target_properties(strata-glimmer PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
endif()
target_include_directories(strata-glimmer PRIVATE ${_glimmer_includes})
target_compile_definitions(strata-glimmer PRIVATE GLIMMER_VERSION="${GLIMMER_VERSION}")
target_compile_options(strata-glimmer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off>
)
# GCC/Clang x86-64 uses per-function runtime CPUID dispatch in glimmer_vision.cpp with no file-level AVX2 flag.
# MSVC opt-in stays OFF by default so baseline TUs are never tainted with AVX2.
if(STRATA_GLIMMER_AVX2 AND MSVC)
  set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
endif()
target_link_libraries(strata-glimmer PRIVATE ${_glimmer_libs})
if(MSVC)
  target_link_options(strata-glimmer PRIVATE /STACK:33554432)
  set_target_properties(strata-glimmer PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(STRATA_BUILD_TESTS)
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
