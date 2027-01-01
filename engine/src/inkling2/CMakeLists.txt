# engine/src/inkling2/CMakeLists.txt - Standalone & integrated CMake build for `strata-inkling` (component `inkling2`)
# MIT License - Copyright (c) 2026 Strata contributors
cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_inkling VERSION 0.1.101 LANGUAGES C CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(_ink_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
else()
  set(_ink_engine_root "${CMAKE_SOURCE_DIR}")
  enable_language(C)
endif()
include(${_ink_engine_root}/cmake/strata_symbols.cmake)   # -DSTRATA_KEEP_SYMBOLS=ON: host debug information, same machine code (the release scripts keep the symbol files)

# Vendored ZSTD decompressor (zero external libzstd dependency on Win/Linux/macOS)
set(_zstd_dir "${_ink_engine_root}/third_party/zstd-dec")
if(NOT TARGET strata_zstd_dec)
  add_library(strata_zstd_dec STATIC
    ${_zstd_dir}/common/debug.c
    ${_zstd_dir}/common/entropy_common.c
    ${_zstd_dir}/common/error_private.c
    ${_zstd_dir}/common/fse_decompress.c
    ${_zstd_dir}/common/xxhash.c
    ${_zstd_dir}/common/zstd_common.c
    ${_zstd_dir}/decompress/huf_decompress.c
    ${_zstd_dir}/decompress/zstd_ddict.c
    ${_zstd_dir}/decompress/zstd_decompress.c
    ${_zstd_dir}/decompress/zstd_decompress_block.c
  )
  target_include_directories(strata_zstd_dec PUBLIC ${_zstd_dir} ${_zstd_dir}/common ${_zstd_dir}/decompress)
  target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
endif()

# Standalone ISA-dispatched strata_quant library if not already defined by root engine/CMakeLists.txt
set(_ink_cpu_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$" OR NOT CMAKE_SYSTEM_PROCESSOR)
  set(_ink_cpu_x86 ON)
endif()
if(NOT TARGET strata_quant)
  set(_sq "${_ink_engine_root}")
  add_library(strata_quant STATIC
    ${_sq}/src/quant/types.cpp
    ${_sq}/src/quant/isa.cpp
    ${_sq}/src/quant/dispatch.cpp
    ${_sq}/src/quant/selfcheck.cpp
    ${_sq}/src/quant/act_ref.cpp
    ${_sq}/src/quant/dot_generic.cpp
    ${_sq}/src/quant/dequant.cpp
  )
  target_include_directories(strata_quant PUBLIC ${_sq}/include PRIVATE ${_sq}/src/quant)
  if(NOT MSVC)
    set_source_files_properties(${_sq}/src/quant/dot_generic.cpp ${_sq}/src/quant/act_ref.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    target_compile_options(strata_quant PRIVATE /fp:precise /clang:-ffp-contract=off)
  endif()
  if(_ink_cpu_x86)
    target_sources(strata_quant PRIVATE
      ${_sq}/src/quant/x86/dot_avx2.cpp
      ${_sq}/src/quant/x86/act_avx2.cpp
      ${_sq}/src/quant/x86/dot_avx.cpp
      ${_sq}/src/quant/x86/act_avx.cpp
      ${_sq}/src/quant/x86/dot_avx512.cpp
      ${_sq}/src/quant/x86/act_avx512.cpp
    )
    target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_X86_TIERS=1)
    # The S_K / SF4 / MX8 codecs (sk_codecs.cpp) as three tiers chosen at run time by sk_dispatch.cpp from caps() (see src/quant/sk_tiers.hpp):
    # a CPU without AVX2 never executes an AVX2 instruction of them.  The tier files are -ffp-contract=off: S_K results are bit-identical per tier.
    target_sources(strata_quant PRIVATE ${_sq}/src/quant/sk_dispatch.cpp ${_sq}/src/quant/sk_codecs_base.cpp
                                        ${_sq}/src/quant/x86/sk_codecs_avx2.cpp ${_sq}/src/quant/x86/sk_codecs_avx512.cpp)
    target_compile_definitions(strata_quant PRIVATE STRATA_SK_X86_TIERS=1)
    if(MSVC)
      set_source_files_properties(${_sq}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
        set_source_files_properties(${_sq}/src/quant/x86/sk_codecs_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni;/clang:-ffp-contract=off")
      else()
        set_source_files_properties(${_sq}/src/quant/x86/sk_codecs_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
      endif()
    else()
      set_source_files_properties(${_sq}/src/quant/sk_codecs_base.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
      set_source_files_properties(${_sq}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
      set_source_files_properties(${_sq}/src/quant/x86/sk_codecs_avx512.cpp PROPERTIES
                                  COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
    endif()
    if(MSVC)
      set_source_files_properties(${_sq}/src/quant/x86/dot_avx2.cpp ${_sq}/src/quant/x86/act_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      set_source_files_properties(${_sq}/src/quant/x86/dot_avx.cpp ${_sq}/src/quant/x86/act_avx.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
      if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
        set_source_files_properties(${_sq}/src/quant/x86/dot_avx512.cpp ${_sq}/src/quant/x86/act_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni")
      else()
        set_source_files_properties(${_sq}/src/quant/x86/dot_avx512.cpp ${_sq}/src/quant/x86/act_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
      endif()
    else()
      set_source_files_properties(${_sq}/src/quant/x86/dot_avx2.cpp ${_sq}/src/quant/x86/act_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=fast")
      set_source_files_properties(${_sq}/src/quant/x86/dot_avx.cpp ${_sq}/src/quant/x86/act_avx.cpp PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=fast")
      set_source_files_properties(${_sq}/src/quant/x86/dot_avx512.cpp ${_sq}/src/quant/x86/act_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=fast")
    endif()
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    target_sources(strata_quant PRIVATE ${_sq}/src/quant/arm/dot_neon.cpp ${_sq}/src/quant/arm/act_neon.cpp)
    target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_ARM_TIERS=1)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      set_source_files_properties(${_sq}/src/quant/arm/dot_neon.cpp ${_sq}/src/quant/arm/act_neon.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+fp16+i8mm;-ffp-contract=fast")
    else()
      set_source_files_properties(${_sq}/src/quant/arm/dot_neon.cpp ${_sq}/src/quant/arm/act_neon.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod+fp16+i8mm")
    endif()
  endif()
  if(NOT _ink_cpu_x86)
    # aarch64 and the rest: one compile-time-selected TU (NEON dotprod is checked at run time inside it); the x86 tiers are above
    target_sources(strata_quant PRIVATE ${_sq}/src/quant/sk_codecs.cpp)
  endif()
endif()

# Core Inkling-2-Mini + .strata v1.1 + Official HF safetensors + Community GGUF static library
add_library(strata_inkling_core STATIC
  ${_ink_engine_root}/src/artifact/strata_reader.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling2_loop.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/ink_cpu_backend.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avx2.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avxvnni.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avx512.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avx512_gate.cpp
  ${_ink_engine_root}/src/platform/vram_guard.cpp
)
target_include_directories(strata_inkling_core PUBLIC
  ${_ink_engine_root}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_ink_engine_root}/third_party/stb
)
target_link_libraries(strata_inkling_core PUBLIC strata_zstd_dec strata_quant)
if(WIN32)
  target_compile_definitions(strata_inkling_core PUBLIC _CRT_SECURE_NO_WARNINGS)
endif()

find_package(Threads REQUIRED)
target_link_libraries(strata_inkling_core PUBLIC Threads::Threads)

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(strata_inkling_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# #6618: Keep base startup/control TUs strictly free of AVX2/FMA/F16C so CPUs without AVX2
# (e.g. Ivy Bridge Xeon E5 v2) never SIGILL; compile ONLY ink_host_avx2.cpp with AVX2+FMA
# and dispatch at runtime via strata::quant::caps().avx2 (also honoring STRATA_ISA_FLOOR)!
if(_ink_cpu_x86)
  if(MSVC)
    target_compile_options(strata_inkling_core PRIVATE /O2)
    if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
      target_compile_options(strata_inkling_core PRIVATE /fp:precise /clang:-ffp-contract=off)
    endif()
    if(STRATA_ISA_FLOOR STREQUAL "avx")
      target_compile_options(strata_inkling_core PRIVATE /arch:AVX)
    endif()
    if(NOT STRATA_ISA_FLOOR STREQUAL "none" AND NOT STRATA_ISA_FLOOR STREQUAL "avx")
      set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avx2.cpp PROPERTIES
        COMPILE_OPTIONS "/arch:AVX2"
        COMPILE_DEFINITIONS "INK_BUILD_HOST_AVX2=1")
      if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avxvnni.cpp PROPERTIES
          COMPILE_OPTIONS "/arch:AVX2;/clang:-mavxvnni"
          COMPILE_DEFINITIONS "INK_BUILD_HOST_AVXVNNI=1")
      else()
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avxvnni.cpp PROPERTIES
          COMPILE_OPTIONS "/arch:AVX2"
          COMPILE_DEFINITIONS "INK_BUILD_HOST_AVXVNNI=1")
      endif()
      # AVX-512 host kernels: this one file only, called only after caps().avx512 (a CPU without it never runs an instruction of it)
      set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "/arch:AVX512"
        COMPILE_DEFINITIONS "INK_BUILD_HOST_AVX512=1")
      target_compile_definitions(strata_inkling_core PRIVATE INK_HOST_AVX512_BUILT=1)
    endif()
  else()
    target_compile_options(strata_inkling_core PRIVATE -O3)
    if(STRATA_ISA_FLOOR STREQUAL "avx")
      target_compile_options(strata_inkling_core PRIVATE -mavx -mno-avx2 -mno-fma -mno-f16c)
    elseif(STRATA_ISA_FLOOR STREQUAL "none")
      target_compile_options(strata_inkling_core PRIVATE -msse4.2 -mpopcnt -mno-avx -mno-avx2 -mno-fma -mno-f16c)
    else()
      target_compile_options(strata_inkling_core PRIVATE -msse4.2 -mpopcnt -mno-avx -mno-avx2 -mno-fma -mno-f16c)
      set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avx2.cpp PROPERTIES
        COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c"
        COMPILE_DEFINITIONS "INK_BUILD_HOST_AVX2=1")
      include(CheckCXXSourceCompiles)
      set(CMAKE_REQUIRED_FLAGS "-mavx2 -mavxvnni")
      check_cxx_source_compiles([=[
#include <immintrin.h>
int main() { __m256i z = _mm256_setzero_si256(); return _mm256_extract_epi32(_mm256_dpbusd_avx_epi32(z, z, z), 0); }
]=] INK_HAVE_AVXVNNI)
      unset(CMAKE_REQUIRED_FLAGS)
      if(INK_HAVE_AVXVNNI)
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avxvnni.cpp PROPERTIES
          COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-mavxvnni"
          COMPILE_DEFINITIONS "INK_BUILD_HOST_AVXVNNI=1")
      endif()
      # AVX-512 (F, BW, VL, DQ; no VNNI, so Skylake-X runs it too): this one file only, behind caps().avx512
      set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/ink_host_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "-O3;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c"
        COMPILE_DEFINITIONS "INK_BUILD_HOST_AVX512=1")
      target_compile_definitions(strata_inkling_core PRIVATE INK_HOST_AVX512_BUILT=1)
    endif()
  endif()
endif()

# Standalone `strata-inkling` executable
add_executable(strata-inkling
  ${CMAKE_CURRENT_SOURCE_DIR}/ink_main.cpp
)
target_link_libraries(strata-inkling PRIVATE strata_inkling_core)
if(COMMAND strata_utf8_manifest)
  strata_utf8_manifest(strata-inkling)
endif()

# The host S_K row kernels (ink_host_avx2.cpp) against a scalar reference, bit for bit (no GPU; skips itself on a CPU without AVX2)
if(STRATA_BUILD_TESTS)
  add_executable(ink_host_sk_test ${_ink_engine_root}/tests/core/ink_host_sk_test.cpp)
  target_link_libraries(ink_host_sk_test PRIVATE strata_inkling_core)
  if(MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    target_compile_options(ink_host_sk_test PRIVATE /fp:precise /clang:-ffp-contract=off)
  endif()
  add_test(NAME ink_host_sk_test COMMAND ink_host_sk_test)
endif()

# Optional GPU backend plug-ins (automatically wired when backend lane lands its subfolder!)
if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
  if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED STRATA_INK_CUDA_ARCHS OR "${STRATA_INK_CUDA_ARCHS}" STREQUAL "")
    if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
      set(STRATA_INK_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|ARM64|arm64)$")
      set(STRATA_INK_CUDA_ARCHS "121")
    elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.0")
      set(STRATA_INK_CUDA_ARCHS "75;80;86;89;120")
    elseif(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
      set(STRATA_INK_CUDA_ARCHS "60;61;70;75;80;86;89;120")
    else()
      set(STRATA_INK_CUDA_ARCHS "60;61;70;75;80;86;89")
    endif()
  endif()
  add_library(strata_inkling_ep_cuda STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/hybrid_doorbell.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/ep_dual_gpu.cu
  )
  target_include_directories(strata_inkling_ep_cuda PUBLIC
    ${_ink_engine_root}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(strata_inkling_ep_cuda PUBLIC strata_inkling_core CUDA::cudart CUDA::cublas)
  target_compile_definitions(strata_inkling_ep_cuda PUBLIC INKLING_ENABLE_EP_CUDA=1)
  if(WIN32)
    target_compile_definitions(strata_inkling_ep_cuda PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  set_target_properties(strata_inkling_ep_cuda PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${STRATA_INK_CUDA_ARCHS}"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RUNTIME_LIBRARY Shared
    POSITION_INDEPENDENT_CODE ON
  )
  set_target_properties(strata-inkling PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  target_link_libraries(strata-inkling PRIVATE strata_inkling_ep_cuda)
  target_compile_definitions(strata-inkling PRIVATE INKLING_ENABLE_EP_CUDA=1)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cuda/CMakeLists.txt" AND STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
  add_subdirectory(cuda)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/hip/CMakeLists.txt" AND STRATA_ENABLE_HIP)
  add_subdirectory(hip)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/metal/CMakeLists.txt" AND APPLE)
  add_subdirectory(metal)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/sycl/CMakeLists.txt" AND STRATA_ENABLE_SYCL)
  add_subdirectory(sycl)
endif()

# Q1-13 .strata v1.1 fixture parity test
if(EXISTS "${_ink_engine_root}/tests/quant/strata_v1_1_inkling2_test.cpp")
  add_executable(strata_v1_1_inkling2_test
    ${_ink_engine_root}/tests/quant/strata_v1_1_inkling2_test.cpp
  )
  target_link_libraries(strata_v1_1_inkling2_test PRIVATE strata_inkling_core)
endif()

# The .strata header layouts (4 KiB and 16 KiB aligned): the real 0.2.22 headers, synthetic files of both layouts, what is refused (no model, no GPU)
if(EXISTS "${_ink_engine_root}/tests/quant/strata_reader_layout_test.cpp")
  add_executable(strata_reader_layout_test ${_ink_engine_root}/tests/quant/strata_reader_layout_test.cpp)
  target_link_libraries(strata_reader_layout_test PRIVATE strata_inkling_core)
  add_test(NAME strata_reader_layout_test COMMAND strata_reader_layout_test)
endif()

# Which picture reader Inkling-2-Mini uses (ink_vision_policy.h): the 24 GB rule on every backend, asked-for wins (header only, no GPU)
if(EXISTS "${_ink_engine_root}/tests/core/ink_vision_policy_test.cpp")
  add_executable(ink_vision_policy_test ${_ink_engine_root}/tests/core/ink_vision_policy_test.cpp)
  add_test(NAME ink_vision_policy_test COMMAND ink_vision_policy_test)
endif()

# Row-split expert evaluation of the hybrid CPU pool (decode): bit-identical to eval_inkling2_expert for every split
if(EXISTS "${_ink_engine_root}/tests/quant/ink_expert_split_test.cpp")
  add_executable(ink_expert_split_test ${_ink_engine_root}/tests/quant/ink_expert_split_test.cpp)
  target_link_libraries(ink_expert_split_test PRIVATE strata_inkling_core)
  add_test(NAME ink_expert_split_test COMMAND ink_expert_split_test)
endif()
# The opt-in router tail skip: spec parser and the --turbo / --turbo-max presets (header only, no GPU)
if(EXISTS "${_ink_engine_root}/tests/core/ink_tail_skip_test.cpp")
  add_executable(ink_tail_skip_test ${_ink_engine_root}/tests/core/ink_tail_skip_test.cpp)
  target_include_directories(ink_tail_skip_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME ink_tail_skip_test COMMAND ink_tail_skip_test)
endif()
# The fast lane's host dot kernels per ISA tier (AVX2, AVX-512) against plain C++: S_K bit-identical, SF4 / MX8 within a tolerance (no GPU)
if(EXISTS "${_ink_engine_root}/tests/core/ink_host_simd_test.cpp")
  add_executable(ink_host_simd_test ${_ink_engine_root}/tests/core/ink_host_simd_test.cpp)
  target_link_libraries(ink_host_simd_test PRIVATE strata_inkling_core)
  add_test(NAME ink_host_simd_test COMMAND ink_host_simd_test)
endif()
# The run-time ISA tiers of the S_K / SF4 / MX8 codecs (base / avx2 / avx512) against each other: S_K bit-identical (no GPU); x86 only
if(_ink_cpu_x86 AND NOT TARGET sk_tier_test AND EXISTS "${_ink_engine_root}/tests/quant/sk_tier_test.cpp")
  add_executable(sk_tier_test ${_ink_engine_root}/tests/quant/sk_tier_test.cpp)
  target_include_directories(sk_tier_test PRIVATE ${_ink_engine_root}/src/quant)
  target_link_libraries(sk_tier_test PRIVATE strata_quant)
  if(MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
    target_compile_options(sk_tier_test PRIVATE /fp:precise /clang:-ffp-contract=off)
  endif()
  add_test(NAME sk_tier_test COMMAND sk_tier_test)
endif()
if(_ink_cpu_x86 AND NOT TARGET sk_tier_bench AND EXISTS "${_ink_engine_root}/tests/quant/sk_tier_bench.cpp")
  add_executable(sk_tier_bench ${_ink_engine_root}/tests/quant/sk_tier_bench.cpp)
  target_include_directories(sk_tier_bench PRIVATE ${_ink_engine_root}/src/quant)
  target_link_libraries(sk_tier_bench PRIVATE strata_quant)
endif()
if(EXISTS "${_ink_engine_root}/tests/core/ink_host_simd_bench.cpp")
  add_executable(ink_host_simd_bench ${_ink_engine_root}/tests/core/ink_host_simd_bench.cpp)
  target_link_libraries(ink_host_simd_bench PRIVATE strata_inkling_core)
endif()

install(TARGETS strata-inkling RUNTIME DESTINATION bin COMPONENT inkling2)

option(STRATA_INK_BUILD_PREFIX_TESTS "Build the GPU-free shared-prefix protocol regression" OFF)
if(STRATA_INK_BUILD_PREFIX_TESTS)
  enable_testing()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(ink_prefix_mock ink_prefix_mock.cpp)
  target_link_libraries(ink_prefix_mock PRIVATE strata_inkling_core)
  add_test(NAME ink_shared_prefix COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test_shared_prefix.py $<TARGET_FILE:ink_prefix_mock>)
  set_tests_properties(ink_shared_prefix PROPERTIES TIMEOUT 30)
  add_executable(ink_conv_disk_test ink_conv_disk_test.cpp)
  target_link_libraries(ink_conv_disk_test PRIVATE strata_inkling_core)
  add_test(NAME ink_conv_disk COMMAND ink_conv_disk_test)
  set_tests_properties(ink_conv_disk PROPERTIES TIMEOUT 30)
  add_executable(ink_gov_test ink_gov_test.cpp)
  add_test(NAME ink_gov COMMAND ink_gov_test)
  set_tests_properties(ink_gov PROPERTIES TIMEOUT 30)
  add_executable(ink_df2_budget_test ink_df2_budget_test.cpp)
  add_test(NAME ink_df2_budget COMMAND ink_df2_budget_test)
  set_tests_properties(ink_df2_budget PROPERTIES TIMEOUT 30)
  add_executable(ink_serve_plan_test ink_serve_plan_test.cpp)
  target_include_directories(ink_serve_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME ink_serve_plan COMMAND ink_serve_plan_test)

  add_executable(ink_layer_split_test cuda/ink_layer_split_test.cpp)
  target_include_directories(ink_layer_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cuda)
  add_test(NAME ink_layer_split COMMAND ink_layer_split_test)
  set_tests_properties(ink_serve_plan PROPERTIES TIMEOUT 30)
endif()
