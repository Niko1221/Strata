# engine/src/dsv41/CMakeLists.txt - Cleanroom DeepSeek-V4.1-Flash-1214 engine (strata-dsv41)
# Standalone or parent-compatible (via -DSTRATA_BUILD_DSV41=ON in engine/CMakeLists.txt).
# 100% cleanroom: ZERO ggml, ZERO llama.cpp, ZERO MMQ, ZERO MITNC-1.0.

cmake_minimum_required(VERSION 3.24)

get_filename_component(_dsv41_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(_dsv41_tests_dir "${_dsv41_engine_root}/tests/dsv41")

set(_dsv41_standalone OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_dsv41_standalone ON)
  set(_dsv41_version "0.1.90")
  if(EXISTS "${_dsv41_engine_root}/CMakeLists.txt")
    file(STRINGS "${_dsv41_engine_root}/CMakeLists.txt" _dsv41_ver_lines
      REGEX "^project\\(strata VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
    if(_dsv41_ver_lines)
      list(GET _dsv41_ver_lines 0 _dsv41_ver_line)
      if(_dsv41_ver_line MATCHES "VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(_dsv41_version "${CMAKE_MATCH_1}")
      endif()
    endif()
  endif()
  project(strata-dsv41 VERSION ${_dsv41_version} LANGUAGES CXX)
  add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  option(STRATA_ENABLE_HIP "Build AMD HIP strata-dsv41 binary and GPU tests" OFF)
  option(STRATA_ENABLE_CUDA "Build CUDA strata-dsv41 binary and GPU tests" ON)
  option(STRATA_BUILD_TESTS "Build strata-dsv41 unit tests" ON)
  if(STRATA_ENABLE_HIP)
    set(STRATA_ENABLE_CUDA OFF CACHE BOOL "Build CUDA strata-dsv41 binary and GPU tests" FORCE)
  endif()
  if(NOT CMAKE_SYSTEM_PROCESSOR OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$")
    set(STRATA_CPU_X86 ON)
  else()
    set(STRATA_CPU_X86 OFF)
  endif()
  find_package(Threads REQUIRED)
  if(STRATA_ENABLE_HIP)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
      set(CMAKE_HIP_ARCHITECTURES "gfx1031;gfx1100;gfx1151;gfx1201" CACHE STRING "AMD HIP architectures (RDNA2/3/3.5/4)" FORCE)
    endif()
    enable_language(HIP)
    set(CMAKE_HIP_STANDARD 20)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    find_package(hip CONFIG REQUIRED)
    find_package(hipblas CONFIG REQUIRED)
    set(_dsv41_hip_blas_targets roc::hipblas)
    if(hipblas_VERSION VERSION_LESS "1.0")
      find_package(rocblas CONFIG REQUIRED)
      list(APPEND _dsv41_hip_blas_targets roc::rocblas)
    endif()
    if(WIN32 AND EXISTS "${_dsv41_engine_root}/cmake/strata-utf8.manifest")
      add_library(strata_dsv41_hip_win_manifest INTERFACE)
      target_link_options(strata_dsv41_hip_win_manifest INTERFACE
        "LINKER:/MANIFEST:EMBED"
        "LINKER:/MANIFESTINPUT:${_dsv41_engine_root}/cmake/strata-utf8.manifest")
      link_libraries(strata_dsv41_hip_win_manifest)
    endif()
  elseif(STRATA_ENABLE_CUDA)
    if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
      set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
    endif()
    set(_dsv41_cuda_arch_defaulted OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
      set(_dsv41_cuda_arch_defaulted ON)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(_dsv41_cuda_arch_defaulted)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120a;121a" CACHE STRING "CUDA architectures" FORCE)
      elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
        set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89;90;120a" CACHE STRING "CUDA architectures" FORCE)
      else()
        set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89;90" CACHE STRING "CUDA architectures" FORCE)
      endif()
    endif()
    find_package(CUDAToolkit REQUIRED)
  endif()
endif()

# Ensure cleanroom strata_quant library exists (zero ggml dependency).
if(NOT TARGET strata_quant)
  set(_sq "${_dsv41_engine_root}")
  set(_dsv41_sq_srcs
    "${_sq}/src/quant/types.cpp"
    "${_sq}/src/quant/isa.cpp"
    "${_sq}/src/quant/dispatch.cpp"
    "${_sq}/src/quant/selfcheck.cpp"
    "${_sq}/src/quant/act_ref.cpp"
    "${_sq}/src/quant/dot_generic.cpp"
    "${_sq}/src/quant/dequant.cpp"
  )
  add_library(strata_quant STATIC ${_dsv41_sq_srcs})
  target_include_directories(strata_quant PUBLIC "${_sq}/include" PRIVATE "${_sq}/src/quant")
  if(NOT STRATA_CPU_X86)
    target_sources(strata_quant PRIVATE "${_sq}/src/quant/sk_codecs.cpp")
  endif()
  if(NOT MSVC)
    set_source_files_properties("${_sq}/src/quant/dot_generic.cpp" "${_sq}/src/quant/act_ref.cpp"
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()
  if(STRATA_CPU_X86)
    target_sources(strata_quant PRIVATE
      "${_sq}/src/quant/x86/dot_avx2.cpp" "${_sq}/src/quant/x86/act_avx2.cpp"
      "${_sq}/src/quant/x86/dot_avx.cpp" "${_sq}/src/quant/x86/act_avx.cpp"
      "${_sq}/src/quant/x86/dot_avx512.cpp" "${_sq}/src/quant/x86/act_avx512.cpp"
      "${_sq}/src/quant/sk_dispatch.cpp" "${_sq}/src/quant/sk_codecs_base.cpp"
      "${_sq}/src/quant/x86/sk_codecs_avx2.cpp" "${_sq}/src/quant/x86/sk_codecs_avx512.cpp"
    )
    target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_X86_TIERS=1 STRATA_SK_X86_TIERS=1)
    if(MSVC)
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx2.cpp" "${_sq}/src/quant/x86/dot_avx2.cpp" "${_sq}/src/quant/x86/act_avx2.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      set_source_files_properties("${_sq}/src/quant/x86/dot_avx.cpp" "${_sq}/src/quant/x86/act_avx.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx512.cpp" "${_sq}/src/quant/x86/dot_avx512.cpp" "${_sq}/src/quant/x86/act_avx512.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
      set_source_files_properties("${_sq}/src/quant/sk_codecs_base.cpp"
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx2.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx512.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
      set_source_files_properties("${_sq}/src/quant/x86/dot_avx2.cpp" "${_sq}/src/quant/x86/act_avx2.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=fast")
      set_source_files_properties("${_sq}/src/quant/x86/dot_avx.cpp" "${_sq}/src/quant/x86/act_avx.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=fast")
      set_source_files_properties("${_sq}/src/quant/x86/dot_avx512.cpp" "${_sq}/src/quant/x86/act_avx512.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=fast")
    endif()
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    target_sources(strata_quant PRIVATE "${_sq}/src/quant/arm/dot_neon.cpp" "${_sq}/src/quant/arm/act_neon.cpp")
    target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_ARM_TIERS=1)
    set_source_files_properties("${_sq}/src/quant/arm/dot_neon.cpp" "${_sq}/src/quant/arm/act_neon.cpp"
      PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+fp16")
  endif()
endif()

# Per-ISA compile options for cleanroom Q1_0 CPU kernels (runtime CPUID dispatch in ds4_q10_cpu.cpp).
set(_dsv41_q10_cpu_srcs
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx2.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx512.cpp"
)
if(STRATA_CPU_X86)
  if(MSVC)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu.cpp"
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_q10_cpu_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()

# Host-only core library (Q1_0 + cleanroom quant CPU lane + Direct-GGUF / 3-format Engram loader).
add_library(strata_dsv41_host STATIC
  ${_dsv41_q10_cpu_srcs}
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gg_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_direct_gguf.cpp"
)
target_include_directories(strata_dsv41_host PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_dsv41_engine_root}/include"
)
target_link_libraries(strata_dsv41_host PUBLIC strata_quant Threads::Threads)
if(MSVC)
  target_compile_options(strata_dsv41_host PRIVATE /utf-8)
endif()

# Host unit tests (build and run with zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_q10_test.cpp")
  if(_dsv41_standalone)
    enable_testing()
  endif()
  add_executable(ds4_q10_test "${_dsv41_tests_dir}/ds4_q10_test.cpp")
  target_link_libraries(ds4_q10_test PRIVATE strata_dsv41_host)
  if(MSVC)
    target_compile_options(ds4_q10_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_q10_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_q10_test COMMAND ds4_q10_test)
endif()

if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_spec_tree_cpu_test.cpp")
  if(_dsv41_standalone)
    enable_testing()
  endif()
  add_executable(ds4_spec_tree_cpu_test "${_dsv41_tests_dir}/ds4_spec_tree_cpu_test.cpp")
  target_include_directories(ds4_spec_tree_cpu_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  if(MSVC)
    target_compile_options(ds4_spec_tree_cpu_test PRIVATE /utf-8 /W4)
  else()
    target_compile_options(ds4_spec_tree_cpu_test PRIVATE -Wall -Wextra -Werror)
  endif()
  set_target_properties(ds4_spec_tree_cpu_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_spec_tree_cpu_test COMMAND ds4_spec_tree_cpu_test)
endif()

# GPU targets (CUDA or AMD HIP): strata_dsv41_kernels, strata-dsv41, ds4_q10_cuda_test / ds4_q10_hip_test.
if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND NOT STRATA_HIP_GFX906)
  find_package(Threads REQUIRED)
  if(STRATA_ENABLE_HIP)
    set(_dsv41_hip_compat_dir "${_dsv41_engine_root}/include/strata/hip_compat")
    if(TARGET strata_hip_runtime)
      set(_dsv41_gpu_runtime strata_hip_runtime)
      set(_dsv41_gpu_blas ${STRATA_HIP_BLAS_TARGETS})
    else()
      add_library(strata_dsv41_hip_runtime INTERFACE)
      target_include_directories(strata_dsv41_hip_runtime BEFORE INTERFACE
        "${_dsv41_hip_compat_dir}"
        "${_dsv41_engine_root}/include")
      target_compile_definitions(strata_dsv41_hip_runtime INTERFACE STRATA_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
      if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx11")
        target_compile_definitions(strata_dsv41_hip_runtime INTERFACE STRATA_WMMA_GFX11=1)
      endif()
      target_link_libraries(strata_dsv41_hip_runtime INTERFACE hip::host)
      file(TO_CMAKE_PATH "${_dsv41_hip_compat_dir}/cuda_runtime.h" _dsv41_hip_force_rt)
      if(MSVC)
        target_compile_options(strata_dsv41_hip_runtime INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:/FI${_dsv41_hip_force_rt}>")
      else()
        target_compile_options(strata_dsv41_hip_runtime INTERFACE
          "$<$<COMPILE_LANGUAGE:CXX>:-include>" "$<$<COMPILE_LANGUAGE:CXX>:${_dsv41_hip_force_rt}>")
      endif()
      target_compile_options(strata_dsv41_hip_runtime INTERFACE
        "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_dsv41_hip_force_rt}>")
      set(_dsv41_gpu_runtime strata_dsv41_hip_runtime)
      if(DEFINED _dsv41_hip_blas_targets)
        set(_dsv41_gpu_blas ${_dsv41_hip_blas_targets})
      else()
        set(_dsv41_gpu_blas roc::hipblas)
      endif()
    endif()
    file(TO_CMAKE_PATH "${_dsv41_engine_root}/include/strata/dsv41/hip_extra.h" _dsv41_hip_extra_hdr)
    set(_dsv41_gpu_cu_srcs
      "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/vendor/sampler.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/vendor/moe_win.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_model.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_vision.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
    )
    set_source_files_properties(${_dsv41_gpu_cu_srcs} PROPERTIES LANGUAGE HIP)
    if(EXISTS "${_dsv41_tests_dir}/ds4_q10_cuda_test.cu")
      set_source_files_properties("${_dsv41_tests_dir}/ds4_q10_cuda_test.cu" PROPERTIES LANGUAGE HIP)
    endif()
  else()
    if(NOT TARGET CUDA::cudart)
      find_package(CUDAToolkit REQUIRED)
    endif()
    set(_dsv41_gpu_runtime CUDA::cudart)
    set(_dsv41_gpu_blas CUDA::cublas)
  endif()

  set(_dsv41_kernels_srcs
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/sampler.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/moe_win.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3_cpu.cpp"
  )
  if(NOT STRATA_ENABLE_HIP)
    list(APPEND _dsv41_kernels_srcs "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3_legacy.cu")
  endif()
  add_library(strata_dsv41_kernels STATIC ${_dsv41_kernels_srcs})
  target_include_directories(strata_dsv41_kernels PUBLIC
    "${_dsv41_engine_root}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_link_libraries(strata_dsv41_kernels PUBLIC ${_dsv41_gpu_runtime})
  if(STRATA_ENABLE_HIP)
    target_compile_options(strata_dsv41_kernels PRIVATE
      "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${_dsv41_hip_extra_hdr}>"
    )
  else()
    target_compile_options(strata_dsv41_kernels PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
    )
  endif()

  # Standalone HIP: compile RDNA3/3.5/4 WMMA dense prefill GEMM (wmma_gemm.cu + hip_unsloth_wmma.cu) when strata_prefill is absent.
  set(_dsv41_hip_extra_libs "")
  if(STRATA_ENABLE_HIP)
    if(TARGET strata_prefill)
      list(APPEND _dsv41_hip_extra_libs strata_prefill)
    elseif(EXISTS "${_dsv41_engine_root}/src/prefill/wmma_gemm.cu" AND EXISTS "${_dsv41_engine_root}/src/kernels/hip/hip_unsloth_wmma.cu")
      set(_dsv41_wmma_srcs
        "${_dsv41_engine_root}/src/prefill/wmma_gemm.cu"
        "${_dsv41_engine_root}/src/kernels/hip/hip_unsloth_wmma.cu"
      )
      set_source_files_properties(${_dsv41_wmma_srcs} PROPERTIES LANGUAGE HIP)
      add_library(strata_dsv41_hip_wmma STATIC ${_dsv41_wmma_srcs})
      target_include_directories(strata_dsv41_hip_wmma PUBLIC
        "${_dsv41_engine_root}/src/prefill"
        "${_dsv41_engine_root}/include"
      )
      target_link_libraries(strata_dsv41_hip_wmma PUBLIC ${_dsv41_gpu_runtime})
      list(APPEND _dsv41_hip_extra_libs strata_dsv41_hip_wmma)
    endif()
    if(WIN32)
      if(TARGET strata_core)
        list(APPEND _dsv41_hip_extra_libs strata_core)
      elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/hip/ds4_hip_win_mem.cpp")
        add_library(strata_dsv41_hip_win_mem STATIC "${CMAKE_CURRENT_SOURCE_DIR}/hip/ds4_hip_win_mem.cpp")
        target_link_libraries(strata_dsv41_hip_win_mem PUBLIC ${_dsv41_gpu_runtime})
        list(APPEND _dsv41_hip_extra_libs strata_dsv41_hip_win_mem)
      endif()
      list(APPEND _dsv41_hip_extra_libs winmm)
    endif()
  endif()

  # Selective Blackwell Wave 2 (sm_120a) library: compiled strictly for sm_120a so multi-arch fatbins
  # (e.g. 75;80;86;89;90;120a) never emit sm_120a PTX for older archs; bypassed cleanly at runtime on non-sm_120 GPUs.
  set(_dsv41_sm120_libs "")
  set(_dsv41_sm120_enabled OFF)
  if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP
     AND CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)120"
     AND EXISTS "${_dsv41_engine_root}/include/strata/cuda/sm120/dsv41_sm120.cuh"
     AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sm120_ops.cu")
    set(_dsv41_sm120_enabled ON)
    add_library(strata_dsv41_sm120 STATIC "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sm120_ops.cu")
    set_target_properties(strata_dsv41_sm120 PROPERTIES CUDA_ARCHITECTURES "120a")
    target_include_directories(strata_dsv41_sm120 PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${_dsv41_engine_root}/include"
    )
    target_compile_definitions(strata_dsv41_sm120 PUBLIC DS4_ENABLE_SM120_OPS=1)
    target_compile_options(strata_dsv41_sm120 PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
    )
    target_link_libraries(strata_dsv41_sm120 PUBLIC ${_dsv41_gpu_runtime} Threads::Threads)
    set(_dsv41_sm120_libs strata_dsv41_sm120)
  endif()

  # Build ID for --version
  if(NOT STRATA_BUILD_ID AND EXISTS "${_dsv41_engine_root}/BUILD_ID")
    file(STRINGS "${_dsv41_engine_root}/BUILD_ID" STRATA_BUILD_ID LIMIT_COUNT 1)
  endif()
  if(NOT STRATA_BUILD_ID)
    execute_process(COMMAND git -C "${_dsv41_engine_root}" rev-parse --short=9 HEAD
      OUTPUT_VARIABLE STRATA_BUILD_ID OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  if(NOT STRATA_BUILD_ID)
    set(STRATA_BUILD_ID "dsv41")
  endif()

  add_executable(strata-dsv41
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_model.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_vision.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf_cpu.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/ds4_packinfo.cpp"
    "${_dsv41_engine_root}/src/platform/io_priority.cpp"
  )
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/ds4_main.cpp"
    PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\"")
  target_include_directories(strata-dsv41 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
    "${_dsv41_engine_root}/src/prefill"
  )
  if(STRATA_ENABLE_HIP)
    target_compile_options(strata-dsv41 PRIVATE
      "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${_dsv41_hip_extra_hdr}>"
    )
  else()
    target_compile_options(strata-dsv41 PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
    )
  endif()
  target_link_libraries(strata-dsv41 PRIVATE
    strata_dsv41_host
    strata_dsv41_kernels
    ${_dsv41_sm120_libs}
    ${_dsv41_hip_extra_libs}
    ${_dsv41_gpu_runtime}
    ${_dsv41_gpu_blas}
    Threads::Threads
  )
  if(NOT WIN32 AND CMAKE_DL_LIBS)
    target_link_libraries(strata-dsv41 PRIVATE ${CMAKE_DL_LIBS})
  endif()
  if(COMMAND strata_utf8_manifest)
    strata_utf8_manifest(strata-dsv41)
  endif()
  set_target_properties(strata-dsv41 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_q10_cuda_test.cu")
    set(_dsv41_q10_gpu_test_name ds4_q10_cuda_test)
    if(STRATA_ENABLE_HIP)
      set(_dsv41_q10_gpu_test_name ds4_q10_hip_test)
    endif()
    add_executable(${_dsv41_q10_gpu_test_name}
      "${_dsv41_tests_dir}/ds4_q10_cuda_test.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
    )
    target_include_directories(${_dsv41_q10_gpu_test_name} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${_dsv41_engine_root}/include"
    )
    if(STRATA_ENABLE_HIP)
      target_compile_options(${_dsv41_q10_gpu_test_name} PRIVATE
        "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${_dsv41_hip_extra_hdr}>"
      )
    else()
      target_compile_options(${_dsv41_q10_gpu_test_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
      )
    endif()
    target_link_libraries(${_dsv41_q10_gpu_test_name} PRIVATE
      strata_dsv41_host
      strata_dsv41_kernels
      ${_dsv41_sm120_libs}
      ${_dsv41_hip_extra_libs}
      ${_dsv41_gpu_runtime}
      Threads::Threads
    )
    set_target_properties(${_dsv41_q10_gpu_test_name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME ${_dsv41_q10_gpu_test_name} COMMAND ${_dsv41_q10_gpu_test_name})
    set_tests_properties(${_dsv41_q10_gpu_test_name} PROPERTIES SKIP_RETURN_CODE 77)
  endif()

  if(_dsv41_sm120_enabled AND STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_sm120_test.cu")
    add_executable(ds4_sm120_test
      "${_dsv41_tests_dir}/ds4_sm120_test.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
    )
    set_target_properties(ds4_sm120_test PROPERTIES CUDA_ARCHITECTURES "120a")
    target_include_directories(ds4_sm120_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${_dsv41_engine_root}/include"
    )
    target_compile_options(ds4_sm120_test PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
    )
    target_link_libraries(ds4_sm120_test PRIVATE
      strata_dsv41_host
      strata_dsv41_kernels
      strata_dsv41_sm120
      ${_dsv41_gpu_runtime}
      Threads::Threads
    )
    set_target_properties(ds4_sm120_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME ds4_sm120_test COMMAND ds4_sm120_test)
    set_tests_properties(ds4_sm120_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()

  if(_dsv41_sm120_enabled AND STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sm120_wave2_test.cu")
    add_executable(ds4_sm120_wave2_test
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sm120_wave2_test.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
    )
    set_target_properties(ds4_sm120_wave2_test PROPERTIES CUDA_ARCHITECTURES "120a")
    target_include_directories(ds4_sm120_wave2_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${_dsv41_engine_root}/include"
    )
    target_compile_options(ds4_sm120_wave2_test PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
    )
    target_link_libraries(ds4_sm120_wave2_test PRIVATE
      strata_dsv41_host
      strata_dsv41_kernels
      strata_dsv41_sm120
      ${_dsv41_gpu_runtime}
      Threads::Threads
    )
    set_target_properties(ds4_sm120_wave2_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME ds4_sm120_wave2_test COMMAND ds4_sm120_wave2_test)
    set_tests_properties(ds4_sm120_wave2_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()

  if(STRATA_BUILD_TESTS AND NOT STRATA_ENABLE_HIP AND EXISTS "${_dsv41_tests_dir}/ds4_spec_tree_cuda_test.cu")
    add_executable(ds4_spec_tree_cuda_test
      "${_dsv41_tests_dir}/ds4_spec_tree_cuda_test.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
    )
    target_include_directories(ds4_spec_tree_cuda_test PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${_dsv41_engine_root}/include"
    )
    target_compile_options(ds4_spec_tree_cuda_test PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
    )
    target_link_libraries(ds4_spec_tree_cuda_test PRIVATE
      strata_dsv41_kernels
      ${_dsv41_gpu_runtime}
      Threads::Threads
    )
    set_target_properties(ds4_spec_tree_cuda_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME ds4_spec_tree_cuda_test COMMAND ds4_spec_tree_cuda_test)
    set_tests_properties(ds4_spec_tree_cuda_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endif()

# Host multi-vendor architecture & policy unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_mv_arch_test.cpp")
  add_executable(ds4_mv_arch_test "${_dsv41_tests_dir}/ds4_mv_arch_test.cpp")
  target_include_directories(ds4_mv_arch_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_mv_arch_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_mv_arch_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_mv_arch_test COMMAND ds4_mv_arch_test)
endif()

# Host non-hanging multi-GPU chunk unwind unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_chunk_unwind_test.cpp")
  add_executable(ds4_chunk_unwind_test "${_dsv41_tests_dir}/ds4_chunk_unwind_test.cpp")
  target_include_directories(ds4_chunk_unwind_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_link_libraries(ds4_chunk_unwind_test PRIVATE Threads::Threads)
  if(MSVC)
    target_compile_options(ds4_chunk_unwind_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_chunk_unwind_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_chunk_unwind_test COMMAND ds4_chunk_unwind_test)
endif()

# Host scheduling, mixed-tenant spec isolation & runaway guard unit test (zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_sched_test.cpp")
  add_executable(ds4_sched_test "${_dsv41_tests_dir}/ds4_sched_test.cpp")
  target_include_directories(ds4_sched_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  if(MSVC)
    target_compile_options(ds4_sched_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_sched_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_sched_test COMMAND ds4_sched_test)
endif()

# Host policy & regression unit tests (#11671, #11479, #11375, #11373, #11284; zero GPU required).
if(STRATA_BUILD_TESTS AND EXISTS "${_dsv41_tests_dir}/ds4_rules_test.cpp")
  add_executable(ds4_rules_test "${_dsv41_tests_dir}/ds4_rules_test.cpp")
  target_include_directories(ds4_rules_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_dsv41_engine_root}/include"
  )
  target_link_libraries(ds4_rules_test PRIVATE Threads::Threads)
  if(MSVC)
    target_compile_options(ds4_rules_test PRIVATE /utf-8)
  endif()
  set_target_properties(ds4_rules_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_rules_test COMMAND ds4_rules_test)
endif()
# Cleanroom multi-vendor backends (Apple Metal + AMD HIP 4-arch + Intel SYCL Xe2).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dsv41_multivendor.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/dsv41_multivendor.cmake")
endif()
