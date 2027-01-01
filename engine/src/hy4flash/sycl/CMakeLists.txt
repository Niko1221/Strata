# engine/src/hy4flash/sycl/CMakeLists.txt
# Cross-OS (Windows oneAPI 2026.2 MSVC frontend + Linux x86_64 icpx 2026.2 GLIBC <= 2.35)
# build for Hy4.1-Flash Intel Arc SYCL engine (`strata-hy4-sycl`).
#
# Hardware coverage in ONE binary (default STRATA_SYCL_AOT="bmg-g31,bmg-g21,acm-g10,spir64"):
#   - Arc Pro B70 (`bmg-g31`, 32 GB) & Arc Pro B60 / B580 (`bmg-g21`, 24/12 GB):
#       Wave-2/Wave-3 GRF128 0 B-spill Xe2 ESIMD XMX DPAS fast paths + SG16 XMX
#   - Arc A770 / A750 (`acm-g10`) & Core Ultra / generic (`spir64`):
#       Clean portable SG32/SG16 SYCL fallback paths (and SG8 XMX when built without bmg)
#
# 100% Cleanroom: zero external runtime or quantization framework dependencies.

cmake_minimum_required(VERSION 3.24)
get_filename_component(_hy4_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
get_filename_component(_hy4_run_root    "${CMAKE_CURRENT_SOURCE_DIR}/../run" ABSOLUTE)

set(STRATA_SYCL_AOT "bmg-g31,bmg-g21,spir64" CACHE STRING
    "SYCL AOT targets (default bmg-g31,bmg-g21,spir64: native Xe2 AOT + spir64 JIT for Alchemist/Core Ultra)")
set(STRATA_SYCL_LINK_JOBS "8" CACHE STRING "Parallel SYCL AOT link jobs")

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_hy4_version "0.1.96")
  if(EXISTS "${_hy4_engine_root}/CMakeLists.txt")
    file(STRINGS "${_hy4_engine_root}/CMakeLists.txt" _hy4_ver_lines
      REGEX "^project\\(strata VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
    if(_hy4_ver_lines)
      list(GET _hy4_ver_lines 0 _hy4_ver_line)
      if(_hy4_ver_line MATCHES "VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(_hy4_version "${CMAKE_MATCH_1}")
      endif()
    endif()
  endif()
  project(strata-hy4-sycl VERSION ${_hy4_version} LANGUAGES C CXX)
  add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
  if(WIN32)
    add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
  endif()
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  option(STRATA_BUILD_TESTS "Build Hy4.1 SYCL unit tests" ON)
  if(NOT CMAKE_SYSTEM_PROCESSOR OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$")
    set(STRATA_CPU_X86 ON)
  else()
    set(STRATA_CPU_X86 OFF)
  endif()
  find_package(Threads REQUIRED)
endif()
add_compile_definitions(STRATA_VERSION_STR="${PROJECT_VERSION}" HY4_VERSION="${PROJECT_VERSION}")

set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)
set(_hy4_sycl_compile -fsycl -fsycl-device-code-split=per_kernel)
set(_hy4_sycl_link    -fsycl -fsycl-device-code-split=per_kernel)

set(_hy4_aot_devs "${STRATA_SYCL_AOT}")
set(_hy4_with_spir64 OFF)
if(_hy4_aot_devs MATCHES "(^|,)spir64(,|$)")
  set(_hy4_with_spir64 ON)
  string(REGEX REPLACE "(^|,)spir64" "" _hy4_aot_devs "${_hy4_aot_devs}")
  string(REGEX REPLACE "^,|,+$" "" _hy4_aot_devs "${_hy4_aot_devs}")
endif()

# Battlemage Xe2 (bmg-g31 / bmg-g21) supports SG16 & SG32 (no SG8).
# When bmg is in AOT targets, disable SG8 XMX kernels and enable SG16 XMX + Xe2 ESIMD!
set(_hy4_sycl_defs "")
if(_hy4_aot_devs MATCHES "bmg")
  list(APPEND _hy4_sycl_defs HY4S_DISABLE_SG8 HY4S_ENABLE_SG16_XMX)
endif()

if(_hy4_aot_devs)
  if(_hy4_with_spir64)
    list(APPEND _hy4_sycl_compile -fsycl-targets=spir64_gen,spir64)
    list(APPEND _hy4_sycl_link    -fsycl-targets=spir64_gen,spir64
      -Xsycl-target-backend=spir64_gen "-device ${_hy4_aot_devs} -options \"-cl-fp32-correctly-rounded-divide-sqrt\""
      -Xsycl-target-backend=spir64 "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
  else()
    list(APPEND _hy4_sycl_compile -fsycl-targets=spir64_gen)
    list(APPEND _hy4_sycl_link    -fsycl-targets=spir64_gen
      -Xsycl-target-backend=spir64_gen "-device ${_hy4_aot_devs} -options \"-cl-fp32-correctly-rounded-divide-sqrt\"")
  endif()
  if(STRATA_SYCL_LINK_JOBS GREATER 1)
    list(APPEND _hy4_sycl_link -fsycl-max-parallel-link-jobs=${STRATA_SYCL_LINK_JOBS})
  endif()
else()
  list(APPEND _hy4_sycl_link -Xsycl-target-backend=spir64
    "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
endif()

if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set(_hy4_sycl_fp /fp:precise)
  set(_hy4_msvc_frontend ON)
else()
  set(_hy4_sycl_fp -fp-model=precise)
  set(_hy4_msvc_frontend OFF)
endif()

# ---- Bundled zstd-dec (zero external DLL dependency on Windows & Linux for legacy .strata) ----
set(_hy4_zstd_dir "${_hy4_engine_root}/third_party/zstd-dec")
set(_hy4_zstd_lib "")
set(_hy4_zstd_inc "")
if(EXISTS "${_hy4_zstd_dir}/zstd.h")
  file(GLOB _hy4_zstd_srcs
    "${_hy4_zstd_dir}/common/*.c"
    "${_hy4_zstd_dir}/decompress/*.c"
  )
  add_library(strata_hy4_zstd_dec STATIC ${_hy4_zstd_srcs})
  target_include_directories(strata_hy4_zstd_dec PUBLIC "${_hy4_zstd_dir}" PRIVATE "${_hy4_zstd_dir}/common" "${_hy4_zstd_dir}/decompress")
  target_compile_definitions(strata_hy4_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
  set(_hy4_zstd_lib strata_hy4_zstd_dec)
  set(_hy4_zstd_inc "${_hy4_zstd_dir}")
else()
  find_library(_hy4_zstd_lib NAMES zstd libzstd zstd_static)
  find_path(_hy4_zstd_inc NAMES zstd.h)
endif()

# ---- Optional oneMKL SYCL BLAS (fast dense prefill GEMM when installed) ----
set(_hy4_mkl_libs "")
set(_hy4_mkl_inc "")
if(DEFINED ENV{MKLROOT} AND EXISTS "$ENV{MKLROOT}/include/oneapi/mkl/blas.hpp")
  set(_hy4_mkl_inc "$ENV{MKLROOT}/include")
  list(APPEND _hy4_sycl_defs HY4S_USE_ONEMKL)
  if(WIN32)
    find_library(_mkl_sycl_blas NAMES mkl_sycl_blas PATHS "$ENV{MKLROOT}/lib" "$ENV{MKLROOT}/lib/intel64")
    find_library(_mkl_intel_lp64 NAMES mkl_intel_lp64 PATHS "$ENV{MKLROOT}/lib" "$ENV{MKLROOT}/lib/intel64")
    find_library(_mkl_seq NAMES mkl_sequential PATHS "$ENV{MKLROOT}/lib" "$ENV{MKLROOT}/lib/intel64")
    find_library(_mkl_core NAMES mkl_core PATHS "$ENV{MKLROOT}/lib" "$ENV{MKLROOT}/lib/intel64")
    if(_mkl_sycl_blas AND _mkl_intel_lp64 AND _mkl_seq AND _mkl_core)
      set(_hy4_mkl_libs ${_mkl_sycl_blas} ${_mkl_intel_lp64} ${_mkl_seq} ${_mkl_core})
    endif()
  else()
    set(_hy4_mkl_libs "-L$ENV{MKLROOT}/lib" "-Wl,-rpath,$ENV{MKLROOT}/lib"
      -lmkl_sycl_blas -lmkl_intel_lp64 -lmkl_sequential -lmkl_core)
  endif()
endif()

# ---- Cleanroom strata_quant CPU library (AVX-512 VNNI + AVX2 + scalar) ----
if(NOT TARGET strata_quant)
  set(_sq "${_hy4_engine_root}")
  add_library(strata_quant STATIC
    "${_sq}/src/quant/types.cpp"
    "${_sq}/src/quant/isa.cpp"
    "${_sq}/src/quant/dispatch.cpp"
    "${_sq}/src/quant/selfcheck.cpp"
    "${_sq}/src/quant/act_ref.cpp"
    "${_sq}/src/quant/dot_generic.cpp"
    "${_sq}/src/quant/dequant.cpp"
  )
  target_include_directories(strata_quant PUBLIC "${_sq}/include" PRIVATE "${_sq}/src/quant")
  if(NOT STRATA_CPU_X86)
    target_sources(strata_quant PRIVATE "${_sq}/src/quant/sk_codecs.cpp")
  endif()
  if(_hy4_msvc_frontend)
    set_source_files_properties("${_sq}/src/quant/dot_generic.cpp" "${_sq}/src/quant/act_ref.cpp"
      PROPERTIES COMPILE_OPTIONS "/fp:precise;/clang:-ffp-contract=off")
  else()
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
    if(_hy4_msvc_frontend)
      set_source_files_properties("${_sq}/src/quant/sk_codecs_base.cpp"
        PROPERTIES COMPILE_OPTIONS "/fp:precise;/clang:-ffp-contract=off")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx2.cpp" "${_sq}/src/quant/x86/dot_avx2.cpp" "${_sq}/src/quant/x86/act_avx2.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      set_source_files_properties("${_sq}/src/quant/x86/dot_avx.cpp" "${_sq}/src/quant/x86/act_avx.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx512.cpp" "${_sq}/src/quant/x86/dot_avx512.cpp" "${_sq}/src/quant/x86/act_avx512.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni")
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
  endif()
endif()

# ---- Host support library (GGUF header-only + legacy .strata readers + CPU experts + IQ tables + Wave-A fused CPU MoE) ----
set(_hy4_fused_cpu_srcs
  "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_fused_gu_cpu_wrap.cpp"
)
if(STRATA_CPU_X86)
  list(APPEND _hy4_fused_cpu_srcs
    "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows_avx2.cpp"
    "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows_avxvnni.cpp"
    "${_hy4_engine_root}/src/hy4flash_gguf/cpu/fused_gu_cpu_avxvnni.cpp"
    "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows_vnni.cpp"
  )
endif()
add_library(strata_hy4_sycl_host STATIC
  "${_hy4_engine_root}/src/artifact/strata_reader.cpp"
  "${_hy4_engine_root}/src/ngram/hy4_engram_reader.cpp"
  "${_hy4_run_root}/hy4_engram.cpp"
  "${_hy4_run_root}/hy4_cpu_experts.cpp"
  "${_hy4_run_root}/hy4_cpu_k512.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_gguf_tables.cpp"
  ${_hy4_fused_cpu_srcs}
)
target_include_directories(strata_hy4_sycl_host PUBLIC
  "${_hy4_engine_root}/include"
  "${_hy4_engine_root}/src/hy4flash_gguf"
  "${_hy4_run_root}"
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_hy4_engine_root}/third_party/stb"
)
target_compile_definitions(strata_hy4_sycl_host PUBLIC HY4S_HAVE_FUSED_GU_CPU=1)
if(STRATA_CPU_X86)
  target_compile_definitions(strata_hy4_sycl_host PUBLIC STRATA_OWN_ROWS_X86=1 STRATA_OWN_ROWS_AVXVNNI=1)
  if(_hy4_msvc_frontend)
    set_source_files_properties(
      "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/sy_fused_gu_cpu_wrap.cpp"
      PROPERTIES COMPILE_OPTIONS "/fp:precise;/clang:-ffp-contract=off")
    set_source_files_properties(
      "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise;/clang:-ffp-contract=off")
    set_source_files_properties(
      "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows_avxvnni.cpp"
      "${_hy4_engine_root}/src/hy4flash_gguf/cpu/fused_gu_cpu_avxvnni.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/clang:-mavxvnni;/fp:precise;/clang:-ffp-contract=off")
    set_source_files_properties(
      "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows_vnni.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni;/fp:precise;/clang:-ffp-contract=off")
  else()
    set_source_files_properties(
      "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/sy_fused_gu_cpu_wrap.cpp"
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(
      "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(
      "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows_avxvnni.cpp"
      "${_hy4_engine_root}/src/hy4flash_gguf/cpu/fused_gu_cpu_avxvnni.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavxvnni;-ffp-contract=off")
    set_source_files_properties(
      "${_hy4_engine_root}/src/hy4flash_gguf/cpu/own_rows_vnni.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()
if(_hy4_zstd_inc)
  target_include_directories(strata_hy4_sycl_host PRIVATE "${_hy4_zstd_inc}")
endif()
if(_hy4_msvc_frontend)
  target_compile_options(strata_hy4_sycl_host PRIVATE /utf-8 -Wno-deprecated-declarations)
else()
  target_compile_options(strata_hy4_sycl_host PRIVATE -Wno-deprecated-declarations)
endif()
target_link_libraries(strata_hy4_sycl_host PUBLIC strata_quant Threads::Threads)
if(_hy4_zstd_lib)
  target_link_libraries(strata_hy4_sycl_host PUBLIC ${_hy4_zstd_lib})
endif()

# ---- SYCL GPU kernels library (Xe2 GRF128 0 B-spill ESIMD + portable SG32/SG16 SYCL) ----
add_library(strata_hy4_sycl_gpu STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_xe2_esimd.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_esimd_moe_v2.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_esimd_moe_decode_v3.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_esimd_mla_q8.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_xe2_flash_mla.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_xe2_mla_xmx_v3.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_l0_copy_engine.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_gguf_experts.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_mla.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_gpuexp.cpp"
)
target_include_directories(strata_hy4_sycl_gpu PUBLIC
  "${_hy4_engine_root}/include"
  "${_hy4_run_root}"
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_hy4_engine_root}/third_party/stb"
)
if(_hy4_mkl_inc)
  target_include_directories(strata_hy4_sycl_gpu PUBLIC "${_hy4_mkl_inc}")
endif()
target_compile_definitions(strata_hy4_sycl_gpu PUBLIC ${_hy4_sycl_defs})
target_compile_options(strata_hy4_sycl_gpu PRIVATE
  ${_hy4_sycl_compile} ${_hy4_sycl_fp} -Wno-deprecated-declarations -Wno-ignored-attributes)
if(_hy4_msvc_frontend)
  target_compile_options(strata_hy4_sycl_gpu PRIVATE /utf-8)
endif()
target_link_options(strata_hy4_sycl_gpu INTERFACE ${_hy4_sycl_link})
target_link_libraries(strata_hy4_sycl_gpu PUBLIC strata_hy4_sycl_host strata_quant Threads::Threads)

# ---- Full strata-hy4-sycl Executable ----
add_executable(strata-hy4-sycl
  "${CMAKE_CURRENT_SOURCE_DIR}/sy_main.cpp"
)
target_include_directories(strata-hy4-sycl PRIVATE
  "${_hy4_engine_root}/include"
  "${_hy4_run_root}"
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_hy4_engine_root}/third_party/stb"
)
if(_hy4_mkl_inc)
  target_include_directories(strata-hy4-sycl PRIVATE "${_hy4_mkl_inc}")
endif()
target_compile_definitions(strata-hy4-sycl PRIVATE ${_hy4_sycl_defs})
target_compile_options(strata-hy4-sycl PRIVATE
  ${_hy4_sycl_compile} ${_hy4_sycl_fp} -Wno-deprecated-declarations -Wno-ignored-attributes)
if(_hy4_msvc_frontend)
  target_compile_options(strata-hy4-sycl PRIVATE /utf-8)
endif()
target_link_libraries(strata-hy4-sycl PRIVATE
  strata_hy4_sycl_gpu
  strata_hy4_sycl_host
  strata_quant
  ${_hy4_mkl_libs}
  Threads::Threads
)
target_link_options(strata-hy4-sycl PRIVATE ${_hy4_sycl_link})
set_target_properties(strata-hy4-sycl PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# ---- Unit Test Executable (cleanroom pack/unpack, FP8, SHA-256, Engram carry, SWA journal, DFly2.1 math) ----
if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/sy_hy41_unit_test.cpp")
  enable_testing()
  add_executable(strata-hy4-sycl-unit-test
    "${CMAKE_CURRENT_SOURCE_DIR}/sy_hy41_unit_test.cpp"
  )
  target_compile_definitions(strata-hy4-sycl-unit-test PRIVATE ${_hy4_sycl_defs})
  target_compile_options(strata-hy4-sycl-unit-test PRIVATE
    ${_hy4_sycl_compile} ${_hy4_sycl_fp} -Wno-deprecated-declarations -Wno-ignored-attributes)
  if(_hy4_msvc_frontend)
    target_compile_options(strata-hy4-sycl-unit-test PRIVATE /utf-8)
  endif()
  target_link_libraries(strata-hy4-sycl-unit-test PRIVATE
    strata_hy4_sycl_gpu
    strata_hy4_sycl_host
    strata_quant
    Threads::Threads
  )
  target_link_options(strata-hy4-sycl-unit-test PRIVATE ${_hy4_sycl_link})
  set_target_properties(strata-hy4-sycl-unit-test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME strata-hy4-sycl-unit-test COMMAND strata-hy4-sycl-unit-test)
endif()

if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_hy4_sycl_v2.dp.cpp")
  add_executable(test_hy4_sycl_v2
    "${CMAKE_CURRENT_SOURCE_DIR}/test_hy4_sycl_v2.dp.cpp"
  )
  target_compile_definitions(test_hy4_sycl_v2 PRIVATE ${_hy4_sycl_defs})
  target_compile_options(test_hy4_sycl_v2 PRIVATE
    ${_hy4_sycl_compile} ${_hy4_sycl_fp} -Wno-deprecated-declarations -Wno-ignored-attributes)
  if(_hy4_msvc_frontend)
    target_compile_options(test_hy4_sycl_v2 PRIVATE /utf-8)
  endif()
  target_link_libraries(test_hy4_sycl_v2 PRIVATE
    strata_hy4_sycl_gpu
    strata_hy4_sycl_host
    strata_quant
    Threads::Threads
  )
  target_link_options(test_hy4_sycl_v2 PRIVATE ${_hy4_sycl_link})
  set_target_properties(test_hy4_sycl_v2 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_hy4_sycl_v2 COMMAND test_hy4_sycl_v2)
endif()

if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_hy4_sycl_v3_opt2.dp.cpp")
  add_executable(test_hy4_sycl_v3_opt2
    "${CMAKE_CURRENT_SOURCE_DIR}/test_hy4_sycl_v3_opt2.dp.cpp"
  )
  target_compile_definitions(test_hy4_sycl_v3_opt2 PRIVATE ${_hy4_sycl_defs})
  target_compile_options(test_hy4_sycl_v3_opt2 PRIVATE
    ${_hy4_sycl_compile} ${_hy4_sycl_fp} -Wno-deprecated-declarations -Wno-ignored-attributes)
  if(_hy4_msvc_frontend)
    target_compile_options(test_hy4_sycl_v3_opt2 PRIVATE /utf-8)
  endif()
  target_link_libraries(test_hy4_sycl_v3_opt2 PRIVATE
    strata_hy4_sycl_gpu
    strata_hy4_sycl_host
    strata_quant
    Threads::Threads
  )
  target_link_options(test_hy4_sycl_v3_opt2 PRIVATE ${_hy4_sycl_link})
  set_target_properties(test_hy4_sycl_v3_opt2 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_hy4_sycl_v3_opt2 COMMAND test_hy4_sycl_v3_opt2)
endif()
