# Strata on Intel GPUs - the SYCL build of the engine (Phase 4 of the Intel port, docs/INTEL.md).
#
# This is a separate project on purpose. The top-level build describes the CUDA engine; every source it lists is
# taken from ../src unless this directory carries a migrated copy: `src/X.cu` -> `sycl/src/X.dp.cpp`,
# `src/X.cpp` -> `sycl/src/X.cpp` (only host files that called the CUDA runtime were migrated). Headers resolve
# the same way through the include order. Upstream files are never edited, so the port is the content of this
# directory plus the tool that produced it (../../sycl/tools/migrate.sh).
#
#   cmake -S sycl -B build-sycl -G Ninja -DCMAKE_CXX_COMPILER=icpx && cmake --build build-sycl
#
# Device code is JIT-compiled from SPIR-V unless STRATA_SYCL_AOT names a device (bmg-g31 for the Arc Pro B70).
cmake_minimum_required(VERSION 3.24)
# the engine's version is the project's (../CMakeLists.txt): the log line and BUILD.json say 0.1.40.2, not a number of the port's own
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../CMakeLists.txt _strata_proj REGEX "^project\\(strata VERSION [0-9.]+")
string(REGEX MATCH "VERSION ([0-9.]+)" _m "${_strata_proj}")
if(CMAKE_MATCH_1)
  set(STRATA_SYCL_VERSION ${CMAKE_MATCH_1})
else()
  set(STRATA_SYCL_VERSION 0.1.40.2)
endif()
project(strata_sycl VERSION ${STRATA_SYCL_VERSION} LANGUAGES C CXX)
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/strata_symbols.cmake)   # -DSTRATA_KEEP_SYMBOLS=ON: host debug information, same machine code
set(STRATA_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
include(${STRATA_ROOT}/cmake/strata_geometry.cmake)   # -DSTRATA_GEOMETRY=<name> (default flash_next, no flag added)
set(_strata_is_q4_lite OFF)
if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite")
  set(_strata_is_q4_lite ON)
  add_compile_definitions(STRATA_Q4_LITE=1)
endif()
# The Qwen4 .strata (Q4S) expert route (Q4sExpertSource, q4s_expert.dp.cpp, the Q4S CPU rows, layout v6, MTP.strata): the q4_lite shape only,
# as in the CUDA / HIP engines (cmake/strata_geometry.cmake, -DSTRATA_Q4S=OFF leaves it out).  Every other SYCL build - Flash-Next and the
# other shapes - compiles the sources it had before: no q4lite files, no zstd, no .strata reader.
if(STRATA_Q4S AND NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite")
  set(STRATA_HAVE_Q4S_BUILD ON)
  add_compile_definitions(STRATA_HAVE_Q4S=1)
  message(STATUS "Strata SYCL: Qwen4 .strata (Q4S) expert route compiled in (STRATA_HAVE_Q4S)")
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
# icpx links SYCL code through temporary objects in /tmp/icpx-*, which it deletes when the link ends. With the linker's own dependency
# file (CMake 3.27+, Ninja and Makefile generators), those objects become link inputs that never exist again, so every executable relinks on every build.
# Off, a link depends only on the libraries named here: a library the linker finds on its own (a oneAPI runtime upgrade) needs a clean build.
set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
option(STRATA_SYCL_WORKLOAD_TRACE "Build diagnostic CPU annotations and optional routing audit" OFF)
if(STRATA_SYCL_WORKLOAD_TRACE)
  set_property(SOURCE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/prefill.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/gemm.dp.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/program/generate.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core/verify.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core/mtp.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/native_mmvq.dp.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/iq_kernels.dp.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/qsa_decode_attn.dp.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/fused_gr.dp.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS STRATA_SYCL_WORKLOAD_TRACE=1)
endif()

set(STRATA_SYCL_AOT "" CACHE STRING "AOT device for the GPU code, e.g. bmg-g31 (empty: SPIR-V, JIT at run time)")
# Maximum verify/batch window width for SYCL (AUTO -> 64 for q4_lite on BMG/universal, 8 otherwise).
# On non-B70 GPUs, the engine clamps batch/spec windows to 8 at runtime so non-B70 behavior is byte-identical.
set(STRATA_WINDOW_MAX_T "AUTO" CACHE STRING "Maximum rows in one SYCL verify/batch window (AUTO, 8, 16, 32, 64, 128)")
set_property(CACHE STRATA_WINDOW_MAX_T PROPERTY STRINGS AUTO 8 16 32 64 128)
if(STRATA_WINDOW_MAX_T STREQUAL "AUTO")
  if(STRATA_GEOMETRY STREQUAL "q4_lite" AND (STRATA_SYCL_AOT MATCHES "bmg" OR STRATA_SYCL_AOT STREQUAL ""))
    set(_strata_window_max_t "64")
  else()
    set(_strata_window_max_t "8")
  endif()
else()
  set(_strata_window_max_t "${STRATA_WINDOW_MAX_T}")
endif()
if(NOT _strata_window_max_t MATCHES "^(8|16|32|64|128)$")
  message(FATAL_ERROR "STRATA_WINDOW_MAX_T must be AUTO, 8, 16, 32, 64 or 128 (got '${STRATA_WINDOW_MAX_T}')")
endif()
if(NOT _strata_window_max_t STREQUAL "8")
  add_compile_definitions(STRATA_VERIFY_MAX_T=${_strata_window_max_t})
  message(STATUS "Strata SYCL: wide verify/batch window enabled (STRATA_WINDOW_MAX_T=${_strata_window_max_t})")
endif()
# PR #4185 (glorysdj): the packed Q2 / IQ4 lookup / IQ3_S sign arithmetic of the mixed-IQ3 decode kernels. Integer arithmetic with the
# same results as the code it replaces (bit-exact, checked end to end on 2x Arc Pro B65), faster on Battlemage; ON by default in every
# build, including the JIT release package. -DSTRATA_SYCL_IQ_DECODE_FAST=OFF builds the earlier helpers.
option(STRATA_SYCL_IQ_DECODE_FAST "Packed IQ/Q2 decode helpers (bit-exact integer arithmetic, faster on Battlemage)" ON)
if(STRATA_SYCL_IQ_DECODE_FAST)
  add_compile_definitions(STRATA_Q2_WORD_FAST=1 STRATA_IQ4NL_LUT_SWAR=1 STRATA_IQ4XS_LUT_SWAR=1
                         STRATA_IQ4_LUT_SWAR=1 STRATA_IQ3S_SIGN_FAST=1 STRATA_IQ3S_SIGN_APPLY_FAST=1)
endif()
# The device spins on host flags are bounded (include/strata/sycl_doorbell.hpp). The bound is chosen per device at run
# time (20,000 reads on a B-series card, 1,000,000 when the CPU serves experts and the host is waited for, 2,000,000
# elsewhere; STRATA_SPIN_MAX overrides). STRATA_SYCL_SPIN_MAX fixes one bound for every device in this build.
set(STRATA_SYCL_SPIN_MAX "" CACHE STRING "fixed bound of the device's spins on host flags, in reads (empty: chosen per device at run time)")
# A test build only: STRATA_TEST_POOL_DELAY=W:K:MS delays one CPU step of one verify window (verify.cpp, test_pool_delay),
# for the fault-injection check of #5160. Released engines are built without it and have no such switch.
option(STRATA_SYCL_TEST_HOOKS "compile the fault-injection test hooks (never in a release build)" OFF)
if(STRATA_SYCL_TEST_HOOKS)
  add_compile_definitions(STRATA_SYCL_TEST_HOOKS=1)
endif()
if(STRATA_SYCL_SPIN_MAX)
  add_compile_definitions(STRATA_SYCL_SPIN_MAX=${STRATA_SYCL_SPIN_MAX}u)
endif()
set(_sycl_flags -fsycl)
set(_sycl_aot_devs "${STRATA_SYCL_AOT}")
set(_sycl_with_spir64 OFF)
if(_sycl_aot_devs MATCHES "(^|,)spir64(,|$)")
  set(_sycl_with_spir64 ON)
  string(REGEX REPLACE "(^|,)spir64" "" _sycl_aot_devs "${_sycl_aot_devs}")
  string(REGEX REPLACE "^,|,+$" "" _sycl_aot_devs "${_sycl_aot_devs}")
endif()
if(_sycl_aot_devs MATCHES "^(bmg|lnl)" AND NOT _sycl_with_spir64 AND NOT _sycl_aot_devs MATCHES "(acm|dg2)")
  add_compile_definitions(STRATA_XMX_SG16=1)   # pure Xe2 AOT: SG16 joint_matrix 8x16x16 + ESIMD DPAS only
elseif(_sycl_aot_devs MATCHES "^(acm|dg2)" AND NOT _sycl_with_spir64 AND NOT _sycl_aot_devs MATCHES "(bmg|lnl)")
  add_compile_definitions(STRATA_XMX_SG8_ONLY=1)   # pure Alchemist AOT: SG8 joint_matrix 8x8x16 only
elseif(_sycl_aot_devs MATCHES "^pvc")
  add_compile_definitions(STRATA_NO_DG2_XMX=1)   # Xe-HPC
endif()
# When _sycl_aot_devs is empty (SPIR-V universal build) or includes spir64 (+ AOT), BOTH SG16 (Xe2) and SG8 (Alchemist)
# per-kernel modules are compiled and dispatched at run time via strata::intel_gpu_gen().
# The fused int8 DPAS expert kernels (src/prefill/esimd_moe.dp.cpp, ESIMD, s8 8x16x32).  AUTO: built for the JIT build and for an AOT build of
# Xe2 (bmg, lnl); stubs for an AOT build of any other device.  OFF: stubs everywhere, available() is false and the prompt's experts take the
# grouped XMX path instead (slower prompts on Battlemage, same answers).  #3219: IGC 2.36.3 (Compute Runtime 26.22.38646.4, in an old
# strata-sycl-dev image) dies with an internal error on 77 of these kernels for bmg-g31; a newer IGC builds them.  ON keeps them on a device AUTO
# would stub.
set(STRATA_SYCL_I8_ESIMD "AUTO" CACHE STRING "the fused int8 ESIMD expert kernels: AUTO, ON or OFF (OFF: the XMX path, for a device compiler that cannot build them)")
set_property(CACHE STRATA_SYCL_I8_ESIMD PROPERTY STRINGS AUTO ON OFF)
if(NOT STRATA_SYCL_I8_ESIMD MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "STRATA_SYCL_I8_ESIMD must be AUTO, ON or OFF (got '${STRATA_SYCL_I8_ESIMD}')")
endif()
set(_i8_esimd ON)
if(STRATA_SYCL_I8_ESIMD STREQUAL "OFF")
  set(_i8_esimd OFF)
elseif(STRATA_SYCL_I8_ESIMD STREQUAL "AUTO" AND _sycl_aot_devs AND NOT _sycl_with_spir64 AND NOT _sycl_aot_devs MATCHES "(bmg|lnl)")
  set(_i8_esimd OFF)   # 151-b70: DPAS s8 8x16x32 is Xe2-only: no AOT build for pure Alchemist / Xe-HPC
endif()
if(NOT _i8_esimd)
  add_compile_definitions(STRATA_I8_NO_ESIMD=1)
  message(STATUS "Strata SYCL: the fused int8 ESIMD expert kernels are off (STRATA_SYCL_I8_ESIMD=${STRATA_SYCL_I8_ESIMD}): stubs, the XMX path serves the prompt's experts")
endif()
if(_sycl_aot_devs)
  if(_sycl_with_spir64)
    list(APPEND _sycl_flags -fsycl-targets=spir64_gen,spir64)
    set(_sycl_link -fsycl -fsycl-targets=spir64_gen,spir64
        -Xsycl-target-backend=spir64_gen "-device ${_sycl_aot_devs} -options -cl-fp32-correctly-rounded-divide-sqrt"
        -Xsycl-target-backend=spir64 "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
  else()
    list(APPEND _sycl_flags -fsycl-targets=spir64_gen)
    # the divide/sqrt rounding option (below) must reach ocloc here: an AOT build has no spir64 backend to take it
    set(_sycl_link -fsycl -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen
        "-device ${_sycl_aot_devs} -options -cl-fp32-correctly-rounded-divide-sqrt")
  endif()
else()
  set(_sycl_link -fsycl)
endif()
# The Intel GPU's fp32 divide is not correctly rounded by default (OpenCL allows 2.5 ulp). Strata's quantizers
# are byte-exact against ggml through `amax / 127`, so the device compiler is told to round divides and sqrt
# properly; measured: quantize_act_parity goes from 303k mismatches to byte-exact. (Same as
# SYCL_PROGRAM_COMPILE_OPTIONS=-cl-fp32-correctly-rounded-divide-sqrt at run time.) The AOT build passes it to
# ocloc above; without that the 303k mismatches came back on 2026-09-30, unnoticed since the AOT switch.
if(NOT _sycl_aot_devs)
  # The JIT build is the Alchemist (Arc A-series) build. There IGC turns a kernel's pointer arguments into surface
  # accesses with a 32-bit offset from the allocation's base, so a kernel misreads bytes more than 4 GiB into an
  # allocation while copies of the same bytes are right. Measured on an Arc A770 (Coder IQ1_M, 4.46 GiB expert cache):
  # every expert in the cache's last 0.46 GiB dequantized to NaN in the prompt path, and every prompt answered "!!!!"
  # (token 0). This option keeps the kernels on 64-bit (stateless) addresses; with it the same prompts are right.
  # (One backend argument for both: CMake drops a repeated -Xsycl-target-backend=spir64.)
  option(STRATA_SYCL_JIT_STATELESS "JIT build: keep kernels on 64-bit addresses (-ze-opt-greater-than-4GB-buffer-required)" ON)
  if(STRATA_SYCL_JIT_STATELESS)
    list(APPEND _sycl_link "-Xsycl-target-backend=spir64"
         "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
  else()
    list(APPEND _sycl_link "-Xsycl-target-backend=spir64" "-cl-fp32-correctly-rounded-divide-sqrt")
  endif()
endif()
# Every translation unit gets -fsycl: the migrated host files construct queues and USM, not only the kernels.
# icpx defaults to a fast floating-point model (reciprocal approximations, reassociation); the kernels are
# compared byte-for-byte against ggml's, which nvcc built value-safe, so ask for the same here.
# Every kernel was written for 32-lane warps (lane = tid & 31, warp-synchronous reductions). dpct pins the
# sub-group size only where it saw a shuffle; the rest would get Xe2's default of 16 and race. Force 32 everywhere.
list(APPEND _sycl_flags -fsycl-default-sub-group-size=32)
# One device module per kernel: the first launch of a kernel then loads only its own module. With the default
# split the first launch in the prompt path (the embedding gather) paid 245 ms for the image it shared (2026-09-30).
list(APPEND _sycl_link -fsycl-device-code-split=per_kernel)
list(APPEND _sycl_flags -fsycl-device-code-split=per_kernel)
set(STRATA_SYCL_LINK_JOBS "8" CACHE STRING "Parallel AOT ocloc link jobs (-fsycl-max-parallel-link-jobs, 0 disables)")
if(_sycl_aot_devs AND STRATA_SYCL_LINK_JOBS GREATER 1)
  list(APPEND _sycl_link -fsycl-max-parallel-link-jobs=${STRATA_SYCL_LINK_JOBS})
endif()
if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set(_sycl_fp_precise /fp:precise)
else()
  set(_sycl_fp_precise -fp-model=precise)
endif()

add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${_sycl_flags}>" ${_sycl_fp_precise} -Wno-unused-parameter
                    -Wno-unused-variable -Wno-deprecated-declarations)
if(WIN32)
  set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/iq_kernels.dp.cpp
               APPEND PROPERTY COMPILE_OPTIONS /fp:precise /clang:-ffp-contract=off)
endif()
add_link_options(${_sycl_link})

# --- source resolution: the migrated copy when there is one, the original otherwise -------------------------------
function(strata_resolve out)
  set(r "")
  foreach(f IN LISTS ARGN)
    if(f MATCHES "\\.cu$")
      string(REGEX REPLACE "\\.cu$" ".dp.cpp" m "${f}")
      if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${m})
        list(APPEND r ${CMAKE_CURRENT_SOURCE_DIR}/${m})
      else()
        message(FATAL_ERROR "no migrated copy of ${f} (expected ${m})")
      endif()
    elseif(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${f})
      list(APPEND r ${CMAKE_CURRENT_SOURCE_DIR}/${f})
    elseif(EXISTS ${STRATA_ROOT}/${f})
      list(APPEND r ${STRATA_ROOT}/${f})
    else()
      message(FATAL_ERROR "no such source: ${f}")
    endif()
  endforeach()
  set(${out} ${r} PARENT_SCOPE)
endfunction()

add_library(strata_includes INTERFACE)
target_include_directories(strata_includes INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include      # migrated headers + dpct/ helpers, first
  ${STRATA_ROOT}/include)
target_compile_options(strata_includes INTERFACE -Wall -Wextra)

# --- CPU-side pieces, identical to the top-level build ------------------------------------------------------------
strata_resolve(_spec src/spec/suffix_drafter.cpp src/spec/pack_bpe_codec.cpp src/spec/controller.cpp src/spec/draft_policy.cpp
                    src/spec/draft_source.cpp)
add_library(strata_spec STATIC ${_spec})
target_link_libraries(strata_spec PUBLIC strata_includes)

strata_resolve(_cpu src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp src/kernels/cpu/expert_layout.cpp
                    src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/hadamard.cpp)   # hadamard.cpp: expert_layout.cpp reads hadamard.txt
add_library(strata_kernels_cpu STATIC ${_cpu})
set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS
  "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
# AVX-VNNI copies of the AVX-2 expert kernels (q2_avx2.cpp, iq_avx2.cpp), taken at run time where the CPU has them
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] STRATA_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
if(STRATA_HAVE_AVXVNNI_INTRINSICS)
  set(_strata_avxvnni STRATA_AVXVNNI=1)
else()
  set(_strata_avxvnni STRATA_AVXVNNI=0)
endif()
set_property(SOURCE ${STRATA_ROOT}/src/kernels/cpu/q2_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_strata_avxvnni})
find_package(Threads REQUIRED)
target_link_libraries(strata_kernels_cpu PUBLIC strata_includes Threads::Threads)

option(STRATA_NATIVE_EXPERTS "Native (IQ) expert support (the CPU expert pool)" ON)
# Own-stack step 4 (0.2.16): the CPU expert pool and --mtp-q4 on the Strata quant layer (src/quant, its x86 tiers picked at run time, as in the
# x86 CUDA / HIP engines) instead of ggml-cpu's type traits.  -DSTRATA_OWN_CPU_QUANT=OFF builds the ggml-cpu pool (ggml-cpu built for this
# build machine's CPU, GGML_NATIVE, as up to 0.2.15).
option(STRATA_OWN_CPU_QUANT "CPU expert pool and --mtp-q4 on the Strata quant layer instead of ggml-cpu's type traits" ON)
option(STRATA_SYCL_PARITY "Build the kernel parity tests" ON)
# Q6_K gate/up in the grouped expert kernels (UD-Q6_K_XL, layer 2 of UD-Q5_K_XL): on by default, as in the CUDA / HIP
# build (MODEL-UPDATE Phase 1)
option(STRATA_Q6K_EXPERTS "Build the Q6_K gate/up grouped expert kernels (UD-Q6_K_XL, UD-Q5_K_XL)" ON)
if(STRATA_Q6K_EXPERTS)
  add_compile_definitions(STRATA_Q6K_EXPERTS=1)
endif()
include(${STRATA_ROOT}/cmake/strata_ggml.cmake)        # -DSTRATA_ORACLE_GGML_DIR (tests only), or the vendored third_party/strata-ggml
include(${STRATA_ROOT}/cmake/backends/sycl.cmake)
include(${STRATA_ROOT}/cmake/backends/quant.cmake)     # strata_quant_layer(): the Strata quant layer
strata_ggml_resolve("${STRATA_ROOT}")
if(STRATA_NATIVE_EXPERTS)
  # ggml-base / ggml-cpu only where something links them: the ggml-cpu pool and the parity programs (ggml as their reference).  The release
  # build (packaging/build_sycl_linux.sh: parity off) has no ggml.
  if(NOT STRATA_OWN_CPU_QUANT OR STRATA_SYCL_PARITY)
    strata_sycl_ggml()
  else()
    message(STATUS "Strata SYCL: no ggml in this build (own CPU pool, parity tests off)")
  endif()
  strata_resolve(_cpu_native src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/iq_avx2.cpp
                             src/kernels/cpu/kq_avx2.cpp src/kernels/cpu/kq_dots_avx2.cpp src/kernels/cpu/kq_avx512.cpp src/kernels/cpu/kq_avx1.cpp   # 0.1.31: the Q4_K/Q5_K/Q5_1/Q8_0 expert rows
                             src/kernels/cpu/q2_avx1.cpp src/kernels/cpu/iq_avx1.cpp   # 0.1.42: AVX1 (no AVX2) Q2_0 / i-quant rows
                             src/kernels/cpu/nvfp4_avx512.cpp src/kernels/cpu/nvfp4_avx2.cpp   # NVFP4 expert rows (native_expert.cpp calls them)
                             src/kernels/cpu/tq_cpu.cpp src/kernels/cpu/tq_avx2.cpp src/kernels/cpu/tq_avx512.cpp)   # Gyro trellis CPU rows (native_expert.cpp calls them; the SYCL GPU path does not run these types)
  target_sources(strata_kernels_cpu PRIVATE ${_cpu_native})
  target_include_directories(strata_kernels_cpu PRIVATE ${STRATA_ROOT}/third_party/ggml)
  if(STRATA_HAVE_Q4S_BUILD)
    # The Q4S (.strata v1.1/v1.2) CPU rows: q4lite's S_K + FWHT-128 expert (q4_moe_cpu.cpp, its pool's CPU check q4_moe_cpu_rdna23.cpp and
    # AVX-512 kernels q4_moe_cpu_rdna23_avx512.cpp) and the engine's Q4S tiers (q4s_cpu.cpp, q4s_avx2.cpp: AVX2 + FMA + F16C).  Contraction
    # off on all of them, so every tier is q4_moe_cpu.cpp's scalar expert bit for bit.  native_expert.cpp keeps its flags.
    set(_q4s_cpu ${STRATA_ROOT}/src/q4lite/q4_moe_cpu.cpp ${STRATA_ROOT}/src/q4lite/q4_moe_cpu_rdna23.cpp
                 ${STRATA_ROOT}/src/q4lite/q4_moe_cpu_rdna23_avx512.cpp
                 ${STRATA_ROOT}/src/kernels/cpu/q4s_cpu.cpp ${STRATA_ROOT}/src/kernels/cpu/q4s_avx2.cpp)
    target_sources(strata_kernels_cpu PRIVATE ${_q4s_cpu})
    target_include_directories(strata_kernels_cpu PRIVATE ${STRATA_ROOT}/src/q4lite)
    if(WIN32)
      set(_q4s_fp /fp:precise /clang:-ffp-contract=off)
      set_source_files_properties(${STRATA_ROOT}/src/q4lite/q4_moe_cpu_rdna23_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni;/clang:-ffp-contract=off")
    else()
      set(_q4s_fp -ffp-contract=off)
      set_source_files_properties(${STRATA_ROOT}/src/q4lite/q4_moe_cpu_rdna23_avx512.cpp PROPERTIES
        COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-mfma;-mf16c;-ffp-contract=off")
      # q4lite's own pool asks __builtin_cpu_supports (GCC / Clang on Linux) for its AVX-512 tier; the engine's Q4S rows check the CPU themselves
      set_property(SOURCE ${STRATA_ROOT}/src/q4lite/q4_moe_cpu.cpp ${STRATA_ROOT}/src/q4lite/q4_moe_cpu_rdna23.cpp
                          ${STRATA_ROOT}/src/q4lite/q4_moe_cpu_rdna23_avx512.cpp
                   APPEND PROPERTY COMPILE_DEFINITIONS Q4LITE_HAVE_RDNA23_AVX512=1)
    endif()
    set_property(SOURCE ${STRATA_ROOT}/src/q4lite/q4_moe_cpu.cpp ${STRATA_ROOT}/src/kernels/cpu/q4s_cpu.cpp
                 APPEND PROPERTY COMPILE_OPTIONS ${_q4s_fp})
    set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/q4s_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;${_q4s_fp}")
  endif()
  set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/iq_avx512.cpp ${STRATA_ROOT}/src/kernels/cpu/nvfp4_avx512.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx512vpopcntdq;-mbmi2;-mf16c;-mfma")   # (as the root CMakeLists.txt: iq_avx512.cpp uses pdep / pext / vpopcnt)
  set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/tq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS
    "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c")
  set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/kq_avx2.cpp ${STRATA_ROOT}/src/kernels/cpu/kq_dots_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS
    "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c")
  set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
  set_source_files_properties(${STRATA_ROOT}/src/kernels/cpu/q2_avx1.cpp ${STRATA_ROOT}/src/kernels/cpu/iq_avx1.cpp PROPERTIES
    COMPILE_OPTIONS "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  set_property(SOURCE ${STRATA_ROOT}/src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_strata_avxvnni})
  if(TARGET ggml-base)   # the ggml-cpu pool, or a parity build: ggml's libraries as before (with the own pool the engine calls none of them)
    target_link_libraries(strata_kernels_cpu PUBLIC ggml-cpu ggml-base)
  endif()
  target_compile_definitions(strata_kernels_cpu PUBLIC STRATA_NATIVE_EXPERTS=1)
  if(STRATA_OWN_CPU_QUANT)
    set(STRATA_QUANT_ROOT ${STRATA_ROOT})
    set(STRATA_CPU_X86 ON)   # (the SYCL engine is built for Linux x86_64 only)
    strata_quant_layer()
    target_link_libraries(strata_kernels_cpu PUBLIC strata_quant)
    target_compile_definitions(strata_kernels_cpu PUBLIC STRATA_OWN_CPU_QUANT=1)
  endif()
endif()

# --- the GPU engine ------------------------------------------------------------------------------------------------
strata_resolve(_core src/core/device.cu src/core/pinned.cu src/platform/memory.cpp src/core/graph.cpp
                     src/core/weights.cpp src/core/layout.cpp)
add_library(strata_core STATIC ${_core})
target_link_libraries(strata_core PUBLIC strata_includes)
# zeMemAllocHost for the host memory a kernel polls (include/strata/sycl_queue.hpp, host_malloc_polled): only when libze-dev's header is there
find_library(STRATA_ZE_LOADER ze_loader)
if(STRATA_ZE_LOADER)
  target_link_libraries(strata_core PUBLIC ${STRATA_ZE_LOADER})
endif()

set(_kernel_cu dequant_s2 s2_gemv s_gemv s2_gemv_quads s2_gemv_fast router_top10 quantize_act rope sampler s2_gemv_q8
    s2_expert_grouped shared_expert gr gdn qsa elementwise bf16_gemv native_mmvq native_bf16 native_gr_norm native_moe
    native_gdn native_gr_postops native_router native_gdn_preprocess native_qsa native_rope native_ple_postops
    native_flash_attn native_qsa_indexer native_qsa_score ple kv_q8 kv_stream kv_q4 fused_gr cvec qsa_decode_attn
    qsa_prompt_attn fused_gdn dequant_bf16 qsa_select verify_kernels iq_kernels dflash2)
if(_strata_is_q4_lite)
  list(APPEND _kernel_cu qwen4_draft_head)
endif()
if(STRATA_HAVE_Q4S_BUILD)   # the Qwen4 .strata (Q4S) experts' kernels (q4_lite only); their FWHT / dot parity needs contraction off
  list(APPEND _kernel_cu q4s_expert)
  if(WIN32)
    set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/q4s_expert.dp.cpp APPEND PROPERTY COMPILE_OPTIONS /fp:precise /clang:-ffp-contract=off)
  else()
    set_property(SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/q4s_expert.dp.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
  endif()
endif()
set(_kernel_files "")
foreach(k IN LISTS _kernel_cu)
  list(APPEND _kernel_files src/kernels/cuda/${k}.cu)
endforeach()
if(STRATA_WITH_LOOP_BUILD)   # q4_lite only: the generic engine sources name the loop adapter entry points
  list(APPEND _kernel_files src/kernels/loop_adapter_stub.cpp)
endif()
strata_resolve(_kernels ${_kernel_files} src/kernels/ngram.cpp src/ngram/ple_reader.cpp src/platform/direct_file.cpp)
list(APPEND _kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/qsa_prompt_attn_xmx.dp.cpp)   # port-only: the XMX prompt attention
list(APPEND _kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/qsa_prompt_attn_union.dp.cpp) # port-only: the same over 8-query selection unions
list(APPEND _kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/qsa_prompt_attn_esimd.dp.cpp) # port-only: the int8 DPAS (ESIMD) prompt attention
list(APPEND _kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/weight_permute.dp.cpp)
list(APPEND _kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/ep_kernels.dp.cpp)            # port-only: expert parallelism over two cards (#3273)
list(APPEND _kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/b70_xmx_esimd.dp.cpp)         # port-only: STRATA_KQP_B70 0-ULP INT8 XMX ESIMD kernels
list(APPEND _kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/vhead_bitplane_esimd.dp.cpp)  # port-only: Xe2 ESIMD INT8 DPAS bitplane LM head Stage 1
list(APPEND _kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/vhead_bitplane_sycl.dp.cpp)   # port-only: Xe2 bitplane LM head repack & Stage 2 exact refiner
add_library(strata_kernels STATIC ${_kernels})
target_include_directories(strata_kernels PRIVATE ${STRATA_ROOT}/third_party/ggml)
target_link_libraries(strata_kernels PUBLIC strata_core)

# Wave-3 / Wave-4 Intel Arc Pro B70 (Xe2 / BMG) ESIMD kernels (GRF128, 0 B spills, /fp:precise).
# Strictly fenced to STRATA_GEOMETRY STREQUAL "q4_lite" (STRATA_Q4_LITE=1): flash_next and all other
# geometries compile zero Wave-3/Wave-4 sources and link zero Wave-3/Wave-4 targets (inline no-ops in
# qwen4_xe2_w3.hpp), guaranteeing zero functional or binary changes to Qwen3.8-Flash-Next.
set(_xe2_w3_enabled OFF)
if(_strata_is_q4_lite)
  if(_i8_esimd AND (NOT _sycl_aot_devs OR _sycl_aot_devs MATCHES "bmg"))
    set(_xe2_w3_enabled ON)
  endif()
  if(_xe2_w3_enabled)
    set(_xe2_w3_srcs
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/xe2_gdn.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/xe2_norm3.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/xe2_kvpack.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/xe2_replay.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/xe2_router_qwen4.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/xe2_moe3_raw.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/xe2_iqx_raw.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/qwen4_xe2_w3.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/qwen4_xe2_w3_gdn.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/qwen4_xe2_w4.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/qwen4_xe2_w4_moep.dp.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/qwen4_xe2_w4_stream.dp.cpp)
    add_library(strata_xe2_w3 STATIC ${_xe2_w3_srcs})
    target_include_directories(strata_xe2_w3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/xe2)
    target_link_libraries(strata_xe2_w3 PUBLIC strata_core)
    if(WIN32)
      target_compile_options(strata_xe2_w3 PRIVATE /fp:precise)
    else()
      target_compile_options(strata_xe2_w3 PRIVATE -ffp-model=precise)
    endif()
    add_executable(qwen4_xe2_w3_bench EXCLUDE_FROM_ALL
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/qwen4_xe2_w3_bench.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/qwen4_xe2_w3_bench_gdn.cpp
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/qwen4_xe2_w3_bench_kv.cpp)
    target_include_directories(qwen4_xe2_w3_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/xe2)
    target_link_libraries(qwen4_xe2_w3_bench PRIVATE strata_xe2_w3 strata_core)
    target_link_options(qwen4_xe2_w3_bench PRIVATE ${_sycl_link})
    message(STATUS "Strata SYCL: Wave-3 Xe2 B70 kernels compiled (strata_xe2_w3, GRF128, q4_lite)")
  else()
    add_library(strata_xe2_w3 STATIC ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xe2/qwen4_xe2_w3_stub.cpp)
    target_link_libraries(strata_xe2_w3 PUBLIC strata_core)
    message(STATUS "Strata SYCL: Wave-3 Xe2 B70 kernels stubbed (q4_lite non-BMG target)")
  endif()
  target_link_libraries(strata_kernels PUBLIC strata_xe2_w3)
else()
  message(STATUS "Strata SYCL: Wave-3/Wave-4 Xe2 kernels fenced off (STRATA_GEOMETRY=${STRATA_GEOMETRY})")
endif()

strata_resolve(_engine src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp src/core/remote_experts.cpp
                       src/core/expert_cache.cpp src/core/native_head.cpp src/core/native_dense.cpp src/core/verify.cpp
                       src/core/mtp.cpp src/core/conversation_snapshot.cpp src/core/conversation_state.cpp
                       src/core/conversation_memory.cpp   # 0.1.31: the conversation snapshots (#216)
                       src/core/arch_defaults.cpp src/core/vmm.cpp   # vmm.cpp is the port's stub: no driver VMM on Level Zero
                       src/core/conversation_file.cpp src/core/cpu_moe_pool.cpp
                       src/core/peer_experts.cpp src/core/remote_expert_opt_stub.cpp)         # 0.1.36+: --peer-device (a stub in the port: no second GPU tier yet)
add_library(strata_engine STATIC ${_engine} ${CMAKE_CURRENT_SOURCE_DIR}/src/core/gguf_expert_source.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/core/dflash2.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/core/shared_kv_pool.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/src/core/copy_queue.cpp)   # 0.1.43: a queue on the copy engine
target_include_directories(strata_engine PRIVATE ${STRATA_ROOT}/src/core)   # conversation_checked.hpp (#include "...")
target_link_libraries(strata_engine PUBLIC strata_core strata_kernels strata_kernels_cpu)
if(STRATA_HAVE_Q4S_BUILD)
  # the .strata container reader (Q4sExpertSource, MTP.strata) and its bundled zstd decoder (Section 0 manifest)
  set(_sycl_zstd_dir "${STRATA_ROOT}/third_party/zstd-dec")
  if(NOT TARGET strata_zstd_dec)
    add_library(strata_zstd_dec STATIC
      ${_sycl_zstd_dir}/common/debug.c
      ${_sycl_zstd_dir}/common/entropy_common.c
      ${_sycl_zstd_dir}/common/error_private.c
      ${_sycl_zstd_dir}/common/fse_decompress.c
      ${_sycl_zstd_dir}/common/xxhash.c
      ${_sycl_zstd_dir}/common/zstd_common.c
      ${_sycl_zstd_dir}/decompress/huf_decompress.c
      ${_sycl_zstd_dir}/decompress/zstd_ddict.c
      ${_sycl_zstd_dir}/decompress/zstd_decompress.c
      ${_sycl_zstd_dir}/decompress/zstd_decompress_block.c)
    target_include_directories(strata_zstd_dec PUBLIC ${_sycl_zstd_dir} ${_sycl_zstd_dir}/common ${_sycl_zstd_dir}/decompress)
    target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
  endif()
  target_sources(strata_engine PRIVATE ${STRATA_ROOT}/src/artifact/strata_reader.cpp ${STRATA_ROOT}/src/q4lite/q4_file.cpp)
  if(NOT STRATA_OWN_CPU_QUANT)
    # When strata_quant is not built, supply strata::quant::sk::dequant_sk_row for q4_file.cpp.
    target_sources(strata_engine PRIVATE ${STRATA_ROOT}/src/quant/sk_codecs.cpp)
    if(WIN32)
      set_property(SOURCE ${STRATA_ROOT}/src/quant/sk_codecs.cpp APPEND PROPERTY COMPILE_OPTIONS /fp:precise /clang:-ffp-contract=off)
    else()
      set_property(SOURCE ${STRATA_ROOT}/src/quant/sk_codecs.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
    endif()
  endif()
  target_link_libraries(strata_engine PRIVATE strata_zstd_dec)
endif()

# cuBLAS -> oneMKL through dpct::blas (needs the MKL SYCL BLAS domain)
strata_resolve(_prefill src/prefill/gemm.cu src/prefill/kernels.cu src/prefill/prefill.cpp)
add_library(strata_prefill STATIC ${_prefill}
            ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_fused_stub.cpp   # upstream's fused int8 kernels: not built here
            ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/xmx_moe.dp.cpp         # A770 port: grouped XMX expert GEMM
            ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/esimd_moe.dp.cpp)       # 151-b70: fused int8 DPAS expert products (ESIMD, Battlemage)
# Windows has no oneMKL in the toolchain we build with: the dense prompt GEMM is then the engine's own XMX kernel
# (src/prefill/xmx_dense_gemm.dp.cpp).  Linux keeps oneMKL unless -DSTRATA_SYCL_NO_ONEMKL=ON; STRATA_DENSE_XMX=1 at run time takes the own
# kernel in an oneMKL build, for A/B runs.
if(WIN32)
  set(_no_mkl_default ON)
else()
  set(_no_mkl_default OFF)
endif()
option(STRATA_SYCL_NO_ONEMKL "Build without oneMKL (the dense prompt GEMM is the engine's own XMX kernel)" ${_no_mkl_default})
target_sources(strata_prefill PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/xmx_dense_gemm.dp.cpp)
if(STRATA_SYCL_NO_ONEMKL)
  target_compile_definitions(strata_prefill PUBLIC STRATA_SYCL_NO_ONEMKL=1)
  message(STATUS "Strata SYCL: no oneMKL (own XMX dense GEMM)")
else()
  if(WIN32)
    target_compile_options(strata_prefill PUBLIC -Qmkl=sequential)
    target_link_options(strata_prefill PUBLIC -Qmkl=sequential)
    target_link_libraries(strata_prefill PUBLIC mkl_sycl_blas_dll.lib)
  else()
    target_compile_options(strata_prefill PUBLIC -qmkl=sequential)
    target_link_options(strata_prefill PUBLIC -qmkl=sequential)
  endif()
endif()
target_link_libraries(strata_prefill PUBLIC strata_engine)

# The native Qwen4 kernels use the Xe2 DPAS layout. Keep their images out of portable
# and mixed-architecture builds.
set(_q4s_gdn_c16 OFF)
if(STRATA_HAVE_Q4S_BUILD AND NOT _sycl_with_spir64 AND
   _sycl_aot_devs MATCHES "^bmg-g(21|31)(,bmg-g(21|31))*$")
  set(_q4s_gdn_c16 ON)
  target_sources(strata_kernels_cpu PRIVATE src/prefill/q4s_pack_avx2.cpp)
  set_source_files_properties(src/prefill/q4s_pack_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
  set_property(SOURCE src/kernels/cuda/q4s_expert.dp.cpp src/program/generate.cpp src/core/native_dense.cpp
    src/core/verify.cpp src/kernels/cuda/native_mmvq.dp.cpp src/kernels/cuda/shared_expert.dp.cpp
    src/kernels/cuda/qsa_select.dp.cpp src/kernels/cuda/qsa_decode_attn.dp.cpp
    src/kernels/cuda/fused_gr.dp.cpp src/kernels/sycl_q4s_parity.cpp
    src/kernels/qsa_topk_parity.cpp
    src/kernels/qwen4_packed_projection_parity.cpp
    src/kernels/cuda/dflash2.dp.cpp src/prefill/prefill.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS STRATA_Q4S_BMG_AOT=1)
  target_sources(strata_prefill PRIVATE src/prefill/qwen4_gdn_mixer.dp.cpp src/prefill/qwen4_hc_down.dp.cpp
    src/prefill/qwen4_qsa_prompt.dp.cpp
    src/prefill/qwen4_qsa_prepare.cpp src/prefill/qwen4_qsa_scores.dp.cpp)
  target_compile_definitions(strata_prefill PRIVATE STRATA_HAS_QWEN4_GDN_C16=1 STRATA_HAS_QWEN4_QSA_PACKED=1)
endif()

# AUTO checks the build target and the local headers on every configure.
# STRATA_SYCL_TLA_DIR overrides the local sycl-tla directory when present.
# At run time, TLA prompt attention remains strictly opt-in behind STRATA_SYCL_TLA_ATTN=1.
get_property(_tla_attn_type CACHE STRATA_SYCL_TLA_ATTN PROPERTY TYPE)
if(_tla_attn_type STREQUAL "BOOL")
  get_property(_tla_attn_help CACHE STRATA_SYCL_TLA_ATTN PROPERTY HELPSTRING)
  if(STRATA_SYCL_TLA_ATTN)
    set(_tla_attn_value ON)
  elseif(_tla_attn_help STREQUAL "Build opt-in TLA FP32 prompt attention for B70")
    set(_tla_attn_value AUTO)
  else()
    set(_tla_attn_value OFF)
  endif()
  set(STRATA_SYCL_TLA_ATTN "${_tla_attn_value}" CACHE STRING "Battlemage FP32 TLA prompt attention: AUTO, ON or OFF" FORCE)
endif()
set(STRATA_SYCL_TLA_ATTN "AUTO" CACHE STRING "Battlemage FP32 TLA prompt attention: AUTO, ON or OFF")
set_property(CACHE STRATA_SYCL_TLA_ATTN PROPERTY STRINGS AUTO ON OFF)
set(_tla_default_dir "${STRATA_ROOT}/third_party/sycl-tla")
set(_qwen4_bmg_aot OFF)
if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite" AND
   STRATA_SYCL_AOT MATCHES "^bmg-g(21|31)(,bmg-g(21|31))*$")
  set(_qwen4_bmg_aot ON)
  set_property(SOURCE src/kernels/cuda/fused_gr.dp.cpp APPEND PROPERTY COMPILE_DEFINITIONS STRATA_HAS_QWEN4_HC_NATIVE_BF16=1)
endif()
set(STRATA_SYCL_TLA_DIR "" CACHE PATH "sycl-tla checkout containing include/cute/tensor.hpp")
set(_tla_attn_dir "${STRATA_SYCL_TLA_DIR}")
if(NOT _tla_attn_dir)
  set(_tla_attn_dir "${_tla_default_dir}")
endif()
if(NOT STRATA_SYCL_TLA_ATTN MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "STRATA_SYCL_TLA_ATTN must be AUTO, ON or OFF")
endif()
set(_tla_attn_enabled OFF)
if(NOT STRATA_SYCL_TLA_ATTN STREQUAL "OFF")
  set(_tla_missing "")
  foreach(_header IN ITEMS cute/tensor.hpp cute/atom/copy_traits_xe_2d.hpp)
    if(NOT _tla_attn_dir OR NOT EXISTS "${_tla_attn_dir}/include/${_header}")
      list(APPEND _tla_missing "${_header} under STRATA_SYCL_TLA_DIR/include")
    endif()
  endforeach()
  if(_tla_missing)
    list(JOIN _tla_missing ", " _tla_reason)
    if(STRATA_SYCL_TLA_ATTN STREQUAL "ON")
      message(FATAL_ERROR "Cannot enable TLA prompt attention: missing ${_tla_reason}")
    endif()
  elseif(NOT _sycl_aot_devs OR _sycl_aot_devs MATCHES "^bmg-g(21|31)(,bmg-g(21|31))*$")
    set(_tla_attn_enabled ON)
  elseif(STRATA_SYCL_TLA_ATTN STREQUAL "ON")
    message(FATAL_ERROR "TLA prompt attention requires a portable or Battlemage build")
  endif()
endif()
message(STATUS "Strata SYCL: Battlemage TLA prompt attention: ${_tla_attn_enabled}")
if(_tla_attn_enabled)
  set(_tla_attn ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/qsa_prompt_attn_tla.dp.cpp)
  target_sources(strata_kernels PRIVATE ${_tla_attn})
  set_property(SOURCE ${_tla_attn} APPEND PROPERTY COMPILE_OPTIONS
    "-isystem" "${_tla_attn_dir}/include")
  set_property(SOURCE ${_tla_attn} APPEND PROPERTY COMPILE_DEFINITIONS
    CUTLASS_ENABLE_SYCL SYCL_INTEL_TARGET CUTLASS_ENABLE_HEADERS_ONLY)
  target_compile_definitions(strata_prefill PRIVATE STRATA_SYCL_TLA_ATTN=1)
endif()


# The expert kernels use the same local sycl-tla tree as prompt attention.
# Building them does not select the opt-in routed expert path at run time.
set(STRATA_SYCL_TLA_EXPERT_GU "AUTO" CACHE STRING "Build Battlemage TLA expert kernels (AUTO, ON or OFF)")
set_property(CACHE STRATA_SYCL_TLA_EXPERT_GU PROPERTY STRINGS AUTO ON OFF)
set(_expert_tla_mode "${STRATA_SYCL_TLA_EXPERT_GU}")
if(NOT _expert_tla_mode MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "STRATA_SYCL_TLA_EXPERT_GU must be AUTO, ON or OFF")
endif()
set(_expert_tla_dir "${STRATA_SYCL_TLA_DIR}")
if(NOT _expert_tla_dir)
  set(_expert_tla_dir "${STRATA_ROOT}/third_party/sycl-tla")
endif()
set(_expert_tla_enabled OFF)
if(NOT _expert_tla_mode STREQUAL "OFF" AND STRATA_ZE_LOADER AND (NOT _sycl_aot_devs OR _sycl_aot_devs MATCHES "^bmg-g(21|31)(,bmg-g(21|31))*$"))
  set(_expert_tla_enabled ON)
  foreach(_header IN ITEMS cute/layout.hpp cute/numeric/numeric_types.hpp cute/util/type_traits.hpp
                           cute/arch/mma_xe_legacy.hpp cute/arch/copy_xe_legacy_builtin.hpp)
    if(NOT EXISTS "${_expert_tla_dir}/include/${_header}")
      set(_expert_tla_enabled OFF)
      break()
    endif()
  endforeach()
endif()
if(_expert_tla_mode STREQUAL "ON" AND NOT _expert_tla_enabled)
  message(FATAL_ERROR "STRATA_SYCL_TLA_EXPERT_GU=ON requires local sycl-tla headers, Level Zero and a portable or Battlemage target")
endif()
if(_expert_tla_enabled)
  set(_expert_gu ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/bmg_gate_up.cpp
                ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/bmg_direct_experts.cpp)
  if(_qwen4_bmg_aot AND NOT STRATA_SYCL_NO_ONEMKL)
    message(STATUS "Strata SYCL: enabling Qwen4 HC upmix for Battlemage in AOT targets ${STRATA_SYCL_AOT}")
    list(APPEND _expert_gu ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/bmg_hc_upmix.cpp)
    target_compile_definitions(strata_prefill PRIVATE STRATA_HAS_TLA_HC_UPMIX=1)
  endif()
  target_sources(strata_prefill PRIVATE ${_expert_gu} src/prefill/bmg_expert_window.cpp)
  set_property(SOURCE ${_expert_gu} APPEND PROPERTY COMPILE_OPTIONS "-isystem" "${_expert_tla_dir}/include")
  set_property(SOURCE ${_expert_gu} APPEND PROPERTY COMPILE_DEFINITIONS
    CUTLASS_ENABLE_SYCL SYCL_INTEL_TARGET CUTLASS_ENABLE_HEADERS_ONLY CUTLASS_SYCL_BUILTIN_ENABLE)
  if(_sycl_aot_devs MATCHES "bmg-g31")
    set_property(SOURCE ${_expert_gu} APPEND PROPERTY COMPILE_DEFINITIONS STRATA_SYCL_TLA_AOT=1)
  endif()
  target_compile_definitions(strata_prefill PRIVATE STRATA_HAS_TLA_EXPERT_GU=1)
endif()
message(STATUS "Strata SYCL: Battlemage TLA routed experts: ${_expert_tla_enabled}")

strata_resolve(_main src/program/generate.cpp)
add_executable(strata ${_main})
target_link_libraries(strata PRIVATE strata_engine strata_prefill strata_spec)
if(MSVC)
  target_link_options(strata PRIVATE "LINKER:/STACK:8388608")
endif()
# 0.2.32 (the kquants on Battlemage): the grouped expert products against the current path on a GGUF's real expert matrices.  Built only on
# request (cmake --build <dir> --target xmx_kq_parity), in the release configuration: the same Gemm::f16 route as strata.exe.
add_executable(xmx_kq_parity EXCLUDE_FROM_ALL src/prefill/xmx_kq_parity.cpp)
target_link_libraries(xmx_kq_parity PRIVATE strata_prefill strata_engine strata_kernels)
add_executable(b70_xmx_parity EXCLUDE_FROM_ALL src/kernels/b70_xmx_parity.cpp)
target_link_libraries(b70_xmx_parity PRIVATE strata_kernels)

# --- the kernel parity self-tests (each runs on the card and compares against a CPU reference) ---------------------
if(STRATA_SYCL_PARITY)   # (the option is declared above, next to STRATA_OWN_CPU_QUANT: it decides whether ggml is configured)
  enable_testing()
  add_executable(bmg_expert_window_plan_test src/prefill/bmg_expert_window_plan_test.cpp)
  add_test(NAME bmg_expert_window_plan_test COMMAND bmg_expert_window_plan_test)
  add_executable(kq_group_test src/prefill/kq_group_test.cpp)
  target_link_libraries(kq_group_test PRIVATE strata_includes)
  if(STRATA_SYCL_NO_ONEMKL)   # the gate's default follows the build's per-expert GEMM (kq_group.hpp)
    target_compile_definitions(kq_group_test PRIVATE STRATA_SYCL_NO_ONEMKL=1)
  endif()
  add_test(NAME kq_group_test COMMAND kq_group_test)
  add_test(NAME bmg_expert_defaults_test COMMAND ${CMAKE_COMMAND} -E env
    --unset=STRATA_SYCL_BMG_ROUTED_EXPERTS --unset=STRATA_SYCL_BMG_EXPERT_WINDOW
    $<TARGET_FILE:bmg_expert_window_plan_test> experts auto)
  add_test(NAME bmg_expert_window_off_test COMMAND ${CMAKE_COMMAND} -E env
    --unset=STRATA_SYCL_BMG_ROUTED_EXPERTS STRATA_SYCL_BMG_EXPERT_WINDOW=0
    $<TARGET_FILE:bmg_expert_window_plan_test> experts off)
  add_test(NAME bmg_expert_override_test COMMAND ${CMAKE_COMMAND} -E env
    STRATA_SYCL_BMG_ROUTED_EXPERTS=0 STRATA_SYCL_BMG_EXPERT_WINDOW=1
    $<TARGET_FILE:bmg_expert_window_plan_test> off on)
  add_executable(bmg_expert_rows_parity src/prefill/bmg_expert_rows_parity.cpp)
  target_link_libraries(bmg_expert_rows_parity PRIVATE strata_includes)
  add_test(NAME bmg_expert_rows_parity COMMAND ${CMAKE_COMMAND} -E env
    --unset=STRATA_SYCL_BMG_ROUTED_EXPERTS $<TARGET_FILE:bmg_expert_rows_parity>)
  set_tests_properties(bmg_expert_rows_parity PROPERTIES SKIP_RETURN_CODE 77)

  # Build b70_xmx_parity by default so CTest can run it. With parity off it stays on demand for --bench.
  set_property(TARGET b70_xmx_parity PROPERTY EXCLUDE_FROM_ALL FALSE)
  add_test(NAME b70_xmx_parity COMMAND b70_xmx_parity)
  set_tests_properties(b70_xmx_parity PROPERTIES SKIP_RETURN_CODE 77)

  # Host-only proposal contracts of the gated MTP proposal; no SYCL runtime or GPU library needed.
  add_executable(gated_proposal_test ${STRATA_ROOT}/src/core/gated_proposal_test.cpp)
  target_include_directories(gated_proposal_test PRIVATE ${STRATA_ROOT}/include)
  add_test(NAME gated_proposal_test COMMAND gated_proposal_test)
  # Host-only: the B70 burst co-read admission is off unless STRATA_KQP_B70_BURST_ADMIT is set (strata/core/kqp_b70_burst.hpp).
  add_executable(kqp_b70_burst_test ${STRATA_ROOT}/tests/core/kqp_b70_burst_test.cpp)
  target_include_directories(kqp_b70_burst_test PRIVATE ${STRATA_ROOT}/include)
  add_test(NAME kqp_b70_burst_test COMMAND kqp_b70_burst_test)
  # Host-only: the CPU jobs of a verify window (WindowJobs); no SYCL runtime or GPU.
  add_executable(window_jobs_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/window_jobs_test.cpp)
  target_include_directories(window_jobs_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
  add_test(NAME window_jobs_test COMMAND window_jobs_test)
  add_test(NAME window_jobs_test_legacy COMMAND window_jobs_test --legacy)   # the 756242554 loop: must fail
  set_tests_properties(window_jobs_test_legacy PROPERTIES WILL_FAIL TRUE)
  # Host-only: a GPU wait on the host that runs out fails its window (window_wait.hpp; #5160). --legacy replays the old
  # protocol (a wait that runs out just returns) and must fail.
  find_package(Threads REQUIRED)
  if(STRATA_NATIVE_EXPERTS AND STRATA_HAVE_Q4S_BUILD)
    add_executable(q4s_batches_test ${STRATA_ROOT}/tests/core/q4s_batches_test.cpp)
    target_include_directories(q4s_batches_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
    add_test(NAME q4s_batches_test COMMAND q4s_batches_test)

    add_executable(q4s_prompt_slots_test ${STRATA_ROOT}/tests/core/q4s_prompt_slots_test.cpp)
    target_include_directories(q4s_prompt_slots_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
    add_test(NAME q4s_prompt_slots_test COMMAND q4s_prompt_slots_test)

    add_executable(q4s_short_rows_test ${STRATA_ROOT}/tests/core/q4s_short_rows_test.cpp)
    target_include_directories(q4s_short_rows_test PRIVATE ${STRATA_ROOT}/src/q4lite ${STRATA_ROOT}/src/kernels/cpu)
    target_link_libraries(q4s_short_rows_test PRIVATE strata_kernels_cpu)
    add_test(NAME q4s_short_rows_test COMMAND q4s_short_rows_test)
    set_tests_properties(q4s_short_rows_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()

  add_executable(aux_cpus_test ${STRATA_ROOT}/tests/platform/aux_cpus_test.cpp)
  target_include_directories(aux_cpus_test PRIVATE ${STRATA_ROOT}/include)
  target_link_libraries(aux_cpus_test PRIVATE strata_core Threads::Threads)
  add_test(NAME aux_cpus_test COMMAND aux_cpus_test)
  add_executable(window_wait_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/window_wait_test.cpp)
  target_include_directories(window_wait_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(window_wait_test PRIVATE Threads::Threads)
  add_test(NAME window_wait_test COMMAND window_wait_test)
  add_test(NAME window_wait_test_legacy COMMAND window_wait_test --legacy)
  set_tests_properties(window_wait_test_legacy PROPERTIES WILL_FAIL TRUE)
  add_executable(runtime_files_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/runtime_files_test.cpp)   # #5914: the loaded runtime files (host only)
  target_include_directories(runtime_files_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME runtime_files_test COMMAND runtime_files_test)
  add_executable(ze_loader_select_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/ze_loader_select_test.cpp)   # #9001 / #9053: Windows dual ze_loader.dll selection (host only)
  target_include_directories(ze_loader_select_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME ze_loader_select_test COMMAND ze_loader_select_test)
  # Host-only: the conversation cache's SSD tier - its folder per engine process and its budget (conversation_spill.hpp).
  # No GPU, no model; the same source the CUDA/HIP engine builds under STRATA_BUILD_CONVERSATION_TESTS.
  add_executable(conversation_spill_test ${STRATA_ROOT}/src/core/conversation_spill_test.cpp ${STRATA_ROOT}/src/core/conversation_file.cpp)
  target_include_directories(conversation_spill_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
  target_compile_features(conversation_spill_test PRIVATE cxx_std_17)
  target_link_libraries(conversation_spill_test PRIVATE Threads::Threads)
  add_test(NAME conversation_spill_test COMMAND conversation_spill_test)
  add_executable(spec_admission_test ${STRATA_ROOT}/src/core/spec_admission_test.cpp ${STRATA_ROOT}/src/spec/draft_policy.cpp)
  target_include_directories(spec_admission_test PRIVATE ${STRATA_ROOT}/include)
  add_test(NAME spec_admission_default COMMAND ${CMAKE_COMMAND} -E env --unset=STRATA_SPEC_PROB_GATE $<TARGET_FILE:spec_admission_test>)
  add_test(NAME spec_admission_pick COMMAND ${CMAKE_COMMAND} -E env STRATA_SPEC_PROB_GATE=pick $<TARGET_FILE:spec_admission_test> pick)
  add_test(NAME spec_admission_top COMMAND ${CMAKE_COMMAND} -E env STRATA_SPEC_PROB_GATE=top $<TARGET_FILE:spec_admission_test> top)
  add_test(NAME spec_admission_exact_top_only COMMAND ${CMAKE_COMMAND} -E env STRATA_SPEC_PROB_GATE=TOP $<TARGET_FILE:spec_admission_test> pick)
  if(STRATA_NATIVE_EXPERTS)
    # a token's native expert rows are the same bits at every number of tokens that share its expert (host CPU kernels)
    add_executable(native_arithmetic_parity ${STRATA_ROOT}/src/kernels/cpu/native_arithmetic_parity.cpp)
    target_link_libraries(native_arithmetic_parity PRIVATE strata_kernels_cpu)
    add_test(NAME native_arithmetic_parity COMMAND native_arithmetic_parity)
    add_test(NAME native_arithmetic_parity_avx COMMAND ${CMAKE_COMMAND} -E env
             STRATA_FORCE_ISA=avx $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_kq256 COMMAND ${CMAKE_COMMAND} -E env
             STRATA_KQ256=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_mt1 COMMAND ${CMAKE_COMMAND} -E env STRATA_IQ_MT_MIN=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_no512 COMMAND ${CMAKE_COMMAND} -E env STRATA_NO_IQ512=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_ggml COMMAND ${CMAKE_COMMAND} -E env STRATA_NO_IQ512=1 STRATA_NO_IQ256=1 STRATA_NO_IQ4NL=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_nvfp4_avx2 COMMAND ${CMAKE_COMMAND} -E env
             STRATA_NO_NVFP4_512=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_nvfp4_ggml COMMAND ${CMAKE_COMMAND} -E env
             STRATA_NO_NVFP4_512=1 STRATA_NO_NVFP4_256=1 $<TARGET_FILE:native_arithmetic_parity>)
  endif()
  foreach(probe IN ITEMS bmg_gdn_tiles_parity bmg_gdn_residual_parity)
    add_executable(${probe} src/prefill/${probe}.cpp)
    target_link_libraries(${probe} PRIVATE strata_prefill)
    add_test(NAME ${probe} COMMAND ${probe})
    set_tests_properties(${probe} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
  add_test(NAME bmg_gdn_auto_dispatch COMMAND ${CMAKE_COMMAND} -E env --unset=STRATA_GDN_CONV_SERIAL --unset=STRATA_GDN_CONVL2
    $<TARGET_FILE:bmg_gdn_tiles_parity> --auto)
  add_test(NAME bmg_gdn_serial_override COMMAND ${CMAKE_COMMAND} -E env STRATA_GDN_CONV_SERIAL=1 STRATA_GDN_CONVL2=1
    $<TARGET_FILE:bmg_gdn_tiles_parity> --serial)
  add_test(NAME bmg_gdn_fused_override COMMAND ${CMAKE_COMMAND} -E env --unset=STRATA_GDN_CONV_SERIAL STRATA_GDN_CONVL2=1
    $<TARGET_FILE:bmg_gdn_tiles_parity> --fused)
  add_test(NAME bmg_gdn_separate_override COMMAND ${CMAKE_COMMAND} -E env --unset=STRATA_GDN_CONV_SERIAL STRATA_GDN_CONVL2=0
    $<TARGET_FILE:bmg_gdn_tiles_parity> --separate)
  set_tests_properties(bmg_gdn_auto_dispatch bmg_gdn_serial_override bmg_gdn_fused_override bmg_gdn_separate_override
    PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(gemm_stride_parity src/prefill/gemm_stride_parity.cpp)
  target_link_libraries(gemm_stride_parity PRIVATE strata_prefill)
  add_test(NAME gemm_stride_parity COMMAND gemm_stride_parity)
  if(_expert_tla_enabled)
    add_executable(bmg_expert_window_mkl_parity src/prefill/bmg_expert_window_mkl_parity.cpp)
    target_link_libraries(bmg_expert_window_mkl_parity PRIVATE strata_prefill)
    add_test(NAME bmg_expert_window_mkl_parity COMMAND bmg_expert_window_mkl_parity)
    set_tests_properties(bmg_expert_window_mkl_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(bmg_direct_experts_parity ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/bmg_direct_experts_parity.cpp)
    target_link_libraries(bmg_direct_experts_parity PRIVATE strata_prefill)
    add_test(NAME bmg_direct_experts_parity COMMAND bmg_direct_experts_parity)
    set_tests_properties(bmg_direct_experts_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(bmg_gate_up_parity ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/bmg_gate_up_parity.cpp)
    target_link_libraries(bmg_gate_up_parity PRIVATE strata_prefill)
    add_test(NAME bmg_gate_up_parity COMMAND bmg_gate_up_parity)
    set_tests_properties(bmg_gate_up_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  foreach(p IN ITEMS dequant_s2 s2_gemv shared_expert gr gdn s2_gemv_q8 sampler rope quantize_act router_top10
                     s_gemv elementwise bf16_gemv s_gemv_q8k qsa kv_q8 kv_stream kv_q4 cvec mmvq_kreg gr_q8 gr_fused)
    strata_resolve(_src src/kernels/${p}_parity.cpp)
    add_executable(${p}_parity ${_src})
    target_include_directories(${p}_parity PRIVATE ${STRATA_ROOT}/src/kernels)   # the oracle .inc fixtures
    target_link_libraries(${p}_parity PRIVATE strata_kernels)
    add_test(NAME ${p}_parity COMMAND ${p}_parity --selftest)
  endforeach()
  target_link_libraries(gdn_parity PRIVATE strata_prefill)  # prefill recurrence variant tests
  add_test(NAME prefill_gdn_parity COMMAND gdn_parity --selftest --prefill-only)
  if(_q4s_gdn_c16)
    if(_i8_esimd)
      add_executable(qwen4_gguf_i8_parity src/prefill/qwen4_gguf_i8_parity.cpp)
      target_link_libraries(qwen4_gguf_i8_parity PRIVATE strata_prefill strata_engine strata_kernels)
      add_test(NAME qwen4_gguf_i8_parity COMMAND qwen4_gguf_i8_parity)
      set_tests_properties(qwen4_gguf_i8_parity PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_executable(qwen4_prompt_projections_test src/prefill/qwen4_prompt_projections_test.cpp)
    target_compile_definitions(qwen4_prompt_projections_test PRIVATE STRATA_HAS_QWEN4_GDN_C16=1)
    target_link_libraries(qwen4_prompt_projections_test PRIVATE strata_prefill)
    if(_expert_tla_enabled AND _qwen4_bmg_aot AND NOT STRATA_SYCL_NO_ONEMKL)
      target_compile_definitions(qwen4_prompt_projections_test PRIVATE STRATA_HAS_TLA_HC_UPMIX=1)
    endif()
    add_test(NAME qwen4_prompt_projections_parity COMMAND qwen4_prompt_projections_test)
    set_tests_properties(qwen4_prompt_projections_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(qwen4_qsa_prompt_test src/prefill/qwen4_qsa_prompt_test.cpp)
    target_compile_definitions(qwen4_qsa_prompt_test PRIVATE STRATA_HAS_QWEN4_QSA_PACKED=1)
    target_link_libraries(qwen4_qsa_prompt_test PRIVATE strata_prefill)
    add_test(NAME qwen4_qsa_prompt_parity COMMAND ${CMAKE_COMMAND} -E env STRATA_PROMPT_ATTN_ESIMD=2 $<TARGET_FILE:qwen4_qsa_prompt_test>)
    add_test(NAME qwen4_qsa_rollback COMMAND ${CMAKE_COMMAND} -E env STRATA_TOPK_OLD=1 $<TARGET_FILE:qwen4_qsa_prompt_test> --rollback)
    set_tests_properties(qwen4_qsa_prompt_parity qwen4_qsa_rollback PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(qwen4_gdn_mixer_test src/prefill/qwen4_gdn_mixer_test.cpp)
    target_compile_definitions(qwen4_gdn_mixer_test PRIVATE STRATA_HAS_QWEN4_GDN_C16=1)
    target_link_libraries(qwen4_gdn_mixer_test PRIVATE strata_prefill)
    add_test(NAME qwen4_gdn_mixer_parity COMMAND ${CMAKE_COMMAND} -E env STRATA_SYCL_QWEN4_GDN_C16=1 $<TARGET_FILE:qwen4_gdn_mixer_test>)
    set_tests_properties(qwen4_gdn_mixer_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # #1795: iq_parity and ple_parity are registered as the top-level CMakeLists.txt does, not by the loop above
  # (iq_parity takes a fixture directory, not --selftest; ple_parity reads real artifacts from the engine root).
  foreach(p IN ITEMS iq ple)
    strata_resolve(_src src/kernels/${p}_parity.cpp)
    add_executable(${p}_parity ${_src})
    target_include_directories(${p}_parity PRIVATE ${STRATA_ROOT}/src/kernels)
    target_link_libraries(${p}_parity PRIVATE strata_kernels)
  endforeach()
  # iq: tools/iq_fixture.py writes the fixtures into the build tree (needs python3 with numpy; exit 3 = skip)
  set(_iq_python "")
  set(_iq_candidates "")
  if(IQ_FIXTURE_PYTHON)
    list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
  else()
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
      list(APPEND _iq_candidates ${Python3_EXECUTABLE})
    endif()
    list(APPEND _iq_candidates "${STRATA_ROOT}/.venv/bin/python" "${STRATA_ROOT}/.venv/Scripts/python.exe" /usr/bin/python3 python3)
  endif()
  foreach(_cand IN LISTS _iq_candidates)
    if(_cand STREQUAL "")
      continue()
    endif()
    execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
    if(_iq_probe EQUAL 0)
      set(_iq_python "${_cand}")
      break()
    endif()
  endforeach()
  if(NOT _iq_python STREQUAL "")
    add_test(NAME iq_parity_fixtures COMMAND ${_iq_python} ${STRATA_ROOT}/../terminal/tools/iq_fixture.py
                                             --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
    add_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  else()
    message(STATUS "STRATA SYCL tests: no python3 with numpy found - iq_parity and its fixtures are not registered")
  endif()
  # ple: real inputs (the Q2_0 shard-2 GGUF, the dense pack, the ggml capture); a missing one is a hard error INSIDE
  # the test, as in the top-level build.  The working directory is the engine root, so the relative defaults resolve
  # there.  Point it at your files with -DSTRATA_PLE_GGUF=<shard 2 .gguf> and -DSTRATA_PLE_FIXTURE_DIR=<dir>.
  set(STRATA_PLE_GGUF "" CACHE FILEPATH "Q2_0 shard 2 GGUF that ple_parity reads (default: ../../Q2_0/... from the engine root)")
  set(STRATA_PLE_FIXTURE_DIR "${STRATA_ROOT}/bench/micro" CACHE PATH
      "Directory containing required ple_in.bin and ple_out.bin parity fixtures")
  set(_ple_args --selftest --in "${STRATA_PLE_FIXTURE_DIR}/ple_in.bin" --out "${STRATA_PLE_FIXTURE_DIR}/ple_out.bin")
  if(STRATA_PLE_GGUF)
    list(APPEND _ple_args --gguf "${STRATA_PLE_GGUF}")
  endif()
  add_test(NAME ple_parity COMMAND ple_parity ${_ple_args} WORKING_DIRECTORY ${STRATA_ROOT})
  # #6026 / #6013: the PLE reader's selftest (CPU and disk only), as the CUDA/HIP build registers it; it covers which
  # --ple-gguf files are a table and not a model shard (ple_gguf_table_only), shared with generate.cpp here
  add_executable(ple_reader_test ${STRATA_ROOT}/src/ngram/ple_reader_test.cpp)
  target_link_libraries(ple_reader_test PRIVATE strata_kernels)
  add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)
  # 0.1.31: the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
  # (no --selftest flag: it runs its checks by default), and the rewritten per-hit/grouped expert kernels vs the
  # previous ones, bitwise
  strata_resolve(_src src/kernels/iq_multi_parity.cpp)
  add_executable(iq_multi_parity ${_src})
  target_link_libraries(iq_multi_parity PRIVATE strata_kernels)
  add_test(NAME iq_multi_parity COMMAND iq_multi_parity)
  strata_resolve(_src src/kernels/s2_expert_grouped_parity.cpp)
  add_executable(s2_expert_grouped_parity ${_src})
  target_link_libraries(s2_expert_grouped_parity PRIVATE strata_kernels)
  add_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)
  # upstream PR #363: native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the v1 launches
  strata_resolve(_src src/kernels/native_grouped_parity.cpp)
  add_executable(native_grouped_parity ${_src})
  target_link_libraries(native_grouped_parity PRIVATE strata_kernels)
  add_test(NAME native_grouped_parity COMMAND native_grouped_parity)
  # STRATA_IQ_DECODE_FAST: the cheaper IQ decodes in the grouped expert kernels against the current ones, bitwise
  add_test(NAME native_grouped_parity_iq_decode COMMAND native_grouped_parity --iq)
  if(STRATA_GEOMETRY STREQUAL "q4_lite" AND NOT STRATA_GEOMETRY_FILE)
    add_test(NAME native_grouped_parity_iq_esimd COMMAND native_grouped_parity --iq-esimd)
    set_tests_properties(native_grouped_parity_iq_esimd PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # 0.1.40 (#783): the batched verify-window kernels against the ones they replace, bitwise (synthetic, no model)
  foreach(p IN ITEMS verify native_multi kv_steps resident_plan gr_multi resident_plan_ep)   # resident_plan_ep: port-only (#3273)
    strata_resolve(_src src/kernels/${p}_parity.cpp)
    add_executable(${p}_parity ${_src})
    target_include_directories(${p}_parity PRIVATE ${STRATA_ROOT}/src/kernels)
    target_link_libraries(${p}_parity PRIVATE strata_kernels)
    add_test(NAME ${p}_parity COMMAND ${p}_parity)
  endforeach()
  # the opt-in decode QSA paths (STRATA_BATCH_QSA_ATTN, STRATA_QSA_TOPK_SCAN, STRATA_QSA_SCORES_TRANSPOSED,
  # STRATA_ATTN_MERGE_ACTIVE) against the default ones, bitwise
  strata_resolve(_src src/kernels/qsa_verify_batch_parity.cpp)
  add_executable(qsa_verify_batch_parity ${_src})
  target_link_libraries(qsa_verify_batch_parity PRIVATE strata_kernels)
  set(_qvb_ref ${CMAKE_CURRENT_BINARY_DIR}/qsa_verify_batch_ref.txt)
  add_test(NAME qsa_verify_batch_parity COMMAND qsa_verify_batch_parity --selftest --write-ref ${_qvb_ref})
  set_tests_properties(qsa_verify_batch_parity PROPERTIES FIXTURES_SETUP qsa_verify_batch_ref)
  add_test(NAME qsa_verify_batch_parity_switches COMMAND qsa_verify_batch_parity --selftest --ref ${_qvb_ref})
  set_tests_properties(qsa_verify_batch_parity_switches PROPERTIES FIXTURES_REQUIRED qsa_verify_batch_ref
                       ENVIRONMENT "STRATA_QSA_TOPK_SCAN=1;STRATA_QSA_SCORES_TRANSPOSED=1;STRATA_ATTN_MERGE_ACTIVE=1")
  # Test the SYCL decode and prefill top-k implementations. The native sm_90 cluster top-k has its own tests.
  add_executable(qsa_topk_parity src/kernels/qsa_topk_parity.cpp)
  target_link_libraries(qsa_topk_parity PRIVATE strata_kernels)
  add_test(NAME qsa_topk_decode_parity COMMAND qsa_topk_parity 4101 8 1 8192 0)
  add_test(NAME qsa_topk_prefill_parity COMMAND qsa_topk_parity 4095 64 1 8192 1)
  if(_q4s_gdn_c16 AND STRATA_GEOMETRY STREQUAL "q4_lite")
    add_test(NAME qwen4_live_topk_parity COMMAND qsa_topk_parity --qwen4-live)
    set_tests_properties(qwen4_live_topk_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # (upstream PR #413's gdn_rec_parity is an SM-holding NVIDIA bench - PTX timers, __nanosleep - not built here; the
  # key-head kernel is checked through the engine: output hashes with STRATA_GDN_KEYHEAD=1 and without)
  # the conversation snapshots (#216) against the engine, as upstream's STRATA_BUILD_CONVERSATION_TESTS
  strata_resolve(_src src/core/conversation_snapshot_test.cpp)
  add_executable(conversation_snapshot_test ${_src})
  target_link_libraries(conversation_snapshot_test PRIVATE strata_engine)
  add_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
  set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the prompt-attention parity takes a context length, not --selftest: the XMX prompt kernel (opt-in in the engine;
  # it refuses Q4_0 pools) and the prompt path's per-cell kernel, both against the warp kernel and FP64
  strata_resolve(_src src/kernels/qsa_prompt_attn_parity.cpp)
  add_executable(qsa_prompt_attn_parity ${_src})
  target_link_libraries(qsa_prompt_attn_parity PRIVATE strata_kernels)
  add_test(NAME qsa_prompt_attn_parity COMMAND qsa_prompt_attn_parity 8192 512 2)
  if(_tla_attn_enabled)
    target_compile_definitions(qsa_prompt_attn_parity PRIVATE STRATA_SYCL_TLA_ATTN=1)
    add_test(NAME qsa_bmg_default_prefill_parity COMMAND ${CMAKE_COMMAND} -E env
      STRATA_SYCL_TLA_ATTN=1 --unset=STRATA_PROMPT_ATTN_ESIMD --unset=STRATA_PROMPT_ATTN_XMX
      $<TARGET_FILE:qsa_prompt_attn_parity> 8192 65 1 --bmg-default)
    target_link_libraries(qsa_prompt_attn_parity PRIVATE strata_prefill)
    add_test(NAME qsa_bmg_tla_pipeline_parity COMMAND ${CMAKE_COMMAND} -E env
      STRATA_SYCL_TLA_ATTN=1 --unset=STRATA_PROMPT_ATTN_ESIMD --unset=STRATA_PROMPT_ATTN_XMX
      $<TARGET_FILE:qsa_prompt_attn_parity> 4099 257 1 --bmg-pipeline)
    add_test(NAME qsa_bmg_tla_prefix_parity COMMAND ${CMAKE_COMMAND} -E env
      STRATA_SYCL_TLA_ATTN=1 --unset=STRATA_PROMPT_ATTN_ESIMD --unset=STRATA_PROMPT_ATTN_XMX
      $<TARGET_FILE:qsa_prompt_attn_parity> 1021 257 1 --bmg-pipeline)
    set_tests_properties(qsa_bmg_default_prefill_parity qsa_bmg_tla_pipeline_parity
                         qsa_bmg_tla_prefix_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # port-only: the union-tile XMX prompt attention (STRATA_PROMPT_ATTN_UNION=1) against the FP32 kernel and FP64, then
  # the time of both; skipped (77) on a card other than Battlemage
  add_executable(qsa_prompt_attn_union_parity ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/qsa_prompt_attn_union_parity.cpp)
  target_link_libraries(qsa_prompt_attn_union_parity PRIVATE strata_kernels)
  add_test(NAME qsa_prompt_attn_union_parity COMMAND qsa_prompt_attn_union_parity --selftest)
  set_tests_properties(qsa_prompt_attn_union_parity PROPERTIES SKIP_RETURN_CODE 77)
  # the hybrid K8V4 KV test (upstream 0.1.27) passes its appends, gathers and attention here and fails only its
  # last step, the same tensor-core prompt kernel. Built, not registered, until that kernel is ported.
  strata_resolve(_src src/kernels/kv_hybrid_parity.cpp)
  add_executable(kv_hybrid_parity ${_src})
  target_include_directories(kv_hybrid_parity PRIVATE ${STRATA_ROOT}/src/kernels)
  target_link_libraries(kv_hybrid_parity PRIVATE strata_kernels)
  add_executable(dequant_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/dequant_bench.cpp)   # prompt-path expert dequant timing + output hash
  target_link_libraries(dequant_bench PRIVATE strata_kernels)
  # prompt QSA selection per stage (block scores: the warp kernel and the opt-in STRATA_SELECT_XMX=1 XMX one, then top-k)
  add_executable(qsa_select_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/qsa_select_bench.cpp)
  target_link_libraries(qsa_select_bench PRIVATE strata_kernels)
  add_executable(iq2xxs_fused_parity ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/iq2xxs_fused_parity.cpp)
  target_link_libraries(iq2xxs_fused_parity PRIVATE strata_kernels)
  add_test(NAME iq2xxs_fused_parity COMMAND ${CMAKE_COMMAND} -E env
    --unset=STRATA_SYCL_BMG_ROUTED_EXPERTS $<TARGET_FILE:iq2xxs_fused_parity>)
  add_test(NAME bmg_native_dequant_parity COMMAND ${CMAKE_COMMAND} -E env
    --unset=STRATA_SYCL_BMG_ROUTED_EXPERTS $<TARGET_FILE:iq2xxs_fused_parity> --native)
  set_tests_properties(bmg_native_dequant_parity PROPERTIES SKIP_RETURN_CODE 77)
  if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite")
    add_executable(qwen4_moe_down_parity src/kernels/qwen4_moe_down_parity.cpp)
    target_link_libraries(qwen4_moe_down_parity PRIVATE strata_kernels)
    add_test(NAME qwen4_moe_down_parity COMMAND qwen4_moe_down_parity)
    set_tests_properties(qwen4_moe_down_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()

  add_executable(qwen4_packed_projection_parity src/kernels/qwen4_packed_projection_parity.cpp)
  target_link_libraries(qwen4_packed_projection_parity PRIVATE strata_kernels)
  add_test(NAME qwen4_packed_projection_parity COMMAND qwen4_packed_projection_parity)
  set_tests_properties(qwen4_packed_projection_parity PROPERTIES SKIP_RETURN_CODE 77)
  if(_strata_is_q4_lite)
    add_executable(qwen4_draft_head_parity src/kernels/qwen4_draft_head_parity.cpp)
    target_link_libraries(qwen4_draft_head_parity PRIVATE strata_kernels)
    add_test(NAME qwen4_draft_head_parity COMMAND qwen4_draft_head_parity)
    set_tests_properties(qwen4_draft_head_parity PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(qwen4_greedy_head_parity src/kernels/qwen4_greedy_head_parity.cpp)
    target_link_libraries(qwen4_greedy_head_parity PRIVATE strata_kernels)
    add_test(NAME qwen4_greedy_head_parity COMMAND qwen4_greedy_head_parity)
    set_tests_properties(qwen4_greedy_head_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  add_executable(mmvq_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_bench.cpp)   # dense mmvq timing
  target_link_libraries(mmvq_bench PRIVATE strata_kernels)
  add_executable(dflash2_ring_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/dflash2_ring_test.cpp)   # DF2-SYCL: the ring log: rebuilt K/V rows are the original ones
  target_link_libraries(dflash2_ring_test PRIVATE strata_engine strata_prefill strata_spec)
  add_executable(dflash2_head_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/dflash2_head_test.cpp)   # #5286: the draft head of a planar Q6_K output head (needs one SYCL GPU, no model)
  target_link_libraries(dflash2_head_test PRIVATE strata_engine strata_prefill strata_spec)
  add_test(NAME dflash2_head_test COMMAND dflash2_head_test)
  set_tests_properties(dflash2_head_test PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME dflash2_head_test_legacy COMMAND dflash2_head_test --legacy)   # the GGUF-row gather of a planar head (before #5286): must fail
  set_tests_properties(dflash2_head_test_legacy PROPERTIES WILL_FAIL TRUE)
  add_executable(short_cache_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/short_cache_test.cpp)   # the sizing of a start short of VRAM (CPU, no model)
  target_include_directories(short_cache_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME short_cache_test COMMAND short_cache_test)
  add_executable(spin_bound_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/spin_bound_test.cpp)   # the choice of the device-spin bound (CPU, no device)
  target_link_libraries(spin_bound_test PRIVATE strata_includes)
  add_test(NAME spin_bound_test COMMAND spin_bound_test)
  add_executable(verify_env_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/verify_env_test.cpp)   # #6250: NO_HOST=1 alone gets the device plan (CPU, no device)
  target_include_directories(verify_env_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME verify_env_test COMMAND verify_env_test)
  add_executable(uma_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/uma_test.cpp)   # #6448: an integrated GPU's room from /proc/meminfo (CPU, no device)
  target_include_directories(uma_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME uma_test COMMAND uma_test)
  add_executable(device_lost_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/device_lost_test.cpp)   # #6445: DEVICE_LOST detection & diagnostics (CPU, no device)
  target_include_directories(device_lost_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME device_lost_test COMMAND device_lost_test)
  add_executable(verify_refusal_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/verify_refusal_test.cpp)   # a refused start (no VRAM expert tier) ends cleanly: the verifiers leave the default queue alone
  target_link_libraries(verify_refusal_test PRIVATE strata_engine strata_prefill strata_spec)
  add_test(NAME verify_refusal_test COMMAND verify_refusal_test)   # needs one SYCL GPU
  # #5405: release() leaves the device's default in-order queue alone (needs one SYCL device)
  add_executable(prefill_release_test ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/prefill_release_test.cpp)
  target_link_libraries(prefill_release_test PRIVATE strata_engine strata_prefill strata_spec)
  add_test(NAME prefill_release_test COMMAND prefill_release_test)
  set_tests_properties(prefill_release_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(host_memory_zfs_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/host_memory_zfs_test.cpp)   # #5519: the ZFS ARC credit (fixtures)
  target_link_libraries(host_memory_zfs_test PRIVATE strata_engine strata_prefill strata_spec)
  add_test(NAME host_memory_zfs_test COMMAND host_memory_zfs_test)
  set_tests_properties(host_memory_zfs_test PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(dflash2_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/dflash2_bench.cpp)   # DF2-SYCL: the DFlash2 Q4_0 drafter round on an Arc, kernel checks
  target_link_libraries(dflash2_bench PRIVATE strata_kernels)
  add_executable(dense_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/dense_bench.cpp)   # the decode window's dense GEMVs, graph, hash
  target_link_libraries(dense_bench PRIVATE strata_kernels)
  add_executable(mmvq_sg_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mmvq_sg_bench.cpp)   # SIMD16 vs 32 decode mmvq
  target_link_libraries(mmvq_sg_bench PRIVATE strata_kernels)
  add_executable(q6k_align_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/q6k_align_bench.cpp)   # Q6_K block alignment
  target_link_libraries(q6k_align_bench PRIVATE strata_kernels)
  add_executable(dq_dense_parity ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/dq_dense_parity.cpp)   # dense dequantizers + mmvq vs the CPU dequantizers, random blocks, no model
  target_link_libraries(dq_dense_parity PRIVATE strata_kernels)
  add_executable(gr_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/gr_bench.cpp)   # fused GR read timing
  target_link_libraries(gr_bench PRIVATE strata_kernels)
  add_executable(fused_gr_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/fused_gr_bench.cpp)
  target_link_libraries(fused_gr_bench PRIVATE strata_kernels)
  add_executable(sycl_router_fast ${CMAKE_CURRENT_SOURCE_DIR}/probe/router_fast.cpp)
  target_link_libraries(sycl_router_fast PRIVATE strata_kernels)
  add_test(NAME sycl_router_fast COMMAND sycl_router_fast)
  set_tests_properties(sycl_router_fast PROPERTIES ENVIRONMENT "STRATA_SYCL_A770_FAST=1")
  add_executable(sycl_payload_pairs ${CMAKE_CURRENT_SOURCE_DIR}/probe/payload_pairs.cpp)
  target_link_libraries(sycl_payload_pairs PRIVATE strata_kernels)
  add_test(NAME sycl_payload_pairs COMMAND sycl_payload_pairs)
  set_tests_properties(sycl_payload_pairs PROPERTIES ENVIRONMENT "STRATA_SYCL_A770_FAST=1;STRATA_DOORBELL_CHECK=1")   # opt-in paths; publish_res copies x only with the check
  add_executable(xmx_gemm_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xmx_gemm_bench.cpp)   # XMX quantized GEMM vs dequant+oneMKL
  target_link_libraries(xmx_gemm_bench PRIVATE strata_kernels strata_prefill)   # -qmkl for the oneMKL reference
  add_executable(xmx_group_parity ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/xmx_group_parity.cpp)   # A770: fused grouped XMX
  target_link_libraries(xmx_group_parity PRIVATE strata_kernels strata_prefill)
  add_executable(esimd_moe_parity ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/esimd_moe_parity.cpp)   # 151-b70: fused int8 expert products vs dequant+oneMKL and FP64
  target_link_libraries(esimd_moe_parity PRIVATE strata_kernels strata_prefill)
  add_test(NAME esimd_moe_parity COMMAND esimd_moe_parity 60 8 2)   # 151-b70: skips (exit 0) on a device without the s8 8x16x32 DPAS
  foreach(down_type IN ITEMS 20 42)
    add_test(NAME esimd_moe_iq2xxs_${down_type} COMMAND esimd_moe_parity 60 8 2 1 16 ${down_type})
    set_tests_properties(esimd_moe_iq2xxs_${down_type} PROPERTIES
      ENVIRONMENT "STRATA_SYCL_IQ2_XXS_I8=1;SYCL_CACHE_PERSISTENT=0"
      SKIP_REGULAR_EXPRESSION "SKIP \\(no ESIMD")

    # Exercise the non-work-group down reads with an independent IQ3_XXS gate/up.
    add_test(NAME esimd_moe_down_no_wg_${down_type} COMMAND esimd_moe_parity 60 8 2 1 18 ${down_type})
    set_tests_properties(esimd_moe_down_no_wg_${down_type} PROPERTIES
      ENVIRONMENT "STRATA_I8_WG=0;SYCL_CACHE_PERSISTENT=0"
      SKIP_REGULAR_EXPRESSION "SKIP \\(no ESIMD")
  endforeach()
  if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite")
    foreach(pair IN ITEMS "16;17" "17;22" "22;18" "18;16")
      list(GET pair 0 _gu)
      list(GET pair 1 _dn)
      add_test(NAME esimd_moe_iq_low_${_gu}_${_dn} COMMAND esimd_moe_parity 60 8 2 1 ${_gu} ${_dn})
      set_tests_properties(esimd_moe_iq_low_${_gu}_${_dn} PROPERTIES
        ENVIRONMENT "STRATA_SYCL_IQ2_XXS_I8=1;SYCL_CACHE_PERSISTENT=0"
        SKIP_REGULAR_EXPRESSION "SKIP \\(no ESIMD")
    endforeach()
    add_test(NAME esimd_moe_q8_0_no_wg COMMAND esimd_moe_parity 60 8 2 1 8 8)
    set_tests_properties(esimd_moe_q8_0_no_wg PROPERTIES
      ENVIRONMENT "STRATA_I8_WG=0;SYCL_CACHE_PERSISTENT=0"
      SKIP_REGULAR_EXPRESSION "SKIP \\(no ESIMD")
  endif()
  add_executable(esimd_iq2xxs_optin_test ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/esimd_iq2xxs_optin_test.cpp)
  target_link_libraries(esimd_iq2xxs_optin_test PRIVATE strata_prefill)
  add_test(NAME esimd_iq2xxs_unset COMMAND ${CMAKE_COMMAND} -E env --unset=STRATA_SYCL_IQ2_XXS_I8 $<TARGET_FILE:esimd_iq2xxs_optin_test> 0)
  foreach(value IN ITEMS 0 false 01 11 1)
    if(value STREQUAL "1")
      set(expected 1)
    else()
      set(expected 0)
    endif()
    add_test(NAME esimd_iq2xxs_flag_${value} COMMAND esimd_iq2xxs_optin_test ${expected})
    set_tests_properties(esimd_iq2xxs_flag_${value} PROPERTIES ENVIRONMENT "STRATA_SYCL_IQ2_XXS_I8=${value}")
  endforeach()
  add_executable(esimd_moe_mode_test ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/esimd_moe_mode_test.cpp)   # 151-b70: the default choice of the expert chain (no GPU)
  target_include_directories(esimd_moe_mode_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME esimd_moe_mode_test COMMAND esimd_moe_mode_test)
  add_executable(pipeline_auto_test ${CMAKE_CURRENT_SOURCE_DIR}/src/core/pipeline_auto_test.cpp)   # the default of --pipeline-windows (no GPU)
  target_include_directories(pipeline_auto_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME pipeline_auto_test COMMAND pipeline_auto_test)
  add_executable(slot_history_test ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/slot_history_test.cpp)   # the penalty-history rows of a batch window, per slot (CPU, no model)
  target_include_directories(slot_history_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME slot_history_test COMMAND slot_history_test)
  if(_i8_esimd)   # DPAS s8 8x16x32 (Xe2): not for an Alchemist / Xe-HPC AOT build, nor with STRATA_SYCL_I8_ESIMD=OFF
    add_executable(esimd_dpas_probe ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/esimd_dpas_probe.cpp)   # ESIMD DPAS peak (registers only)
    add_executable(esimd_i8_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/esimd_i8_bench.cpp)   # ESIMD int8 DPAS GEMM on pre-decoded weights
  endif()
  # one native expert three ways on real GGUF rows (ggml reference, CPU path, GPU native_expert_grouped):
  #   native_expert_parity <shard1.gguf> [layer ...]
  if(STRATA_NATIVE_EXPERTS)
    add_executable(native_expert_parity ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${STRATA_ROOT}/third_party/ggml)
    target_link_libraries(native_expert_parity PRIVATE strata_kernels strata_kernels_cpu)
    # round 0214: every expert type pair of the new Unsloth Qwen3.8-Flash-Next sets (ggml-quantized random weights at 2560/640)
    foreach(_g iq1_m iq2_xxs iq2_xs iq2_s q2_0 iq3_xxs iq4_xs)
      foreach(_d q2_0 iq4_nl q5_0 q8_0)
        add_test(NAME native_expert_parity_new_${_g}_${_d} COMMAND native_expert_parity --synthetic ${_g}/${_d})
        set_tests_properties(native_expert_parity_new_${_g}_${_d} PROPERTIES TIMEOUT 600)
      endforeach()
    endforeach()
    # N2: all 27 missing K-build (18) + Unsloth/other (9) + 2 C1 expert (gate/up, down) quant-pair tests at Qwen4 geometry (2048/512)
    set(_strata_sycl_q4_missing_pairs
        q2_0/q2_0 q2_0/q2_k q2_0/q3_k q2_0/q4_k
        q2_k/q2_k q2_k/q3_k q2_k/iq4_xs
        q3_k/q2_0 q3_k/q2_k q3_k/q3_k q3_k/q4_k q3_k/iq4_xs
        q4_k/q4_k q4_k/iq4_xs
        q5_k/q2_k
        iq4_xs/q3_k iq4_xs/q4_k iq4_xs/iq4_xs
        iq3_s/iq4_xs iq4_xs/q5_k q4_k/q5_k q4_k/q6_k q5_k/q5_k q5_k/q6_k q6_k/q6_k q8_0/q8_0 iq2_xxs/iq1_s
        iq3_xxs/iq4_xs iq3_s/q4_k)
    foreach(_pair ${_strata_sycl_q4_missing_pairs})
      string(REPLACE "/" "_" _pname "${_pair}")
      add_test(NAME native_expert_parity_q4k_${_pname} COMMAND native_expert_parity --synthetic ${_pair})
      set_tests_properties(native_expert_parity_q4k_${_pname} PROPERTIES TIMEOUT 600
                           ENVIRONMENT "Q4KQ_PARITY_EMBD=2048;Q4KQ_PARITY_FF=512")
    endforeach()
    # SYCL port: the same grouped native experts timed per mode on real GGUF rows at the decode window's shape
    # (G experts, T tokens), checked bit for bit against the reference mode.  The source was in the tree without a
    # target, so the numbers that decide the decode expert path could not be reproduced.
    #   native_expert_bench <shard1.gguf> <layer> <G> <T> <ref mode> <mode> [iters]
    add_executable(native_expert_bench ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${STRATA_ROOT}/third_party/ggml)
    target_link_libraries(native_expert_bench PRIVATE strata_kernels strata_kernels_cpu)
    # Gyro (APR) trellis experts on real GGUF tensors: tq_sycl_parity <pack> <model.gguf> [layer ...]
    add_executable(tq_sycl_parity ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/tq_sycl_parity.cpp)
    target_include_directories(tq_sycl_parity PRIVATE ${STRATA_ROOT}/third_party/ggml)
    if(WIN32)
      target_compile_options(tq_sycl_parity PRIVATE /fp:precise /clang:-ffp-contract=off)
    else()
      target_compile_options(tq_sycl_parity PRIVATE -ffp-contract=off)
    endif()
    target_link_libraries(tq_sycl_parity PRIVATE strata_engine strata_kernels strata_kernels_cpu)
    # random trellis codes (every bit pattern is valid): the GPU kernels against a host replay of their own arithmetic, bit for bit,
    # the prompt-path dequantizers against the fp16 codebook, and the Hadamard rotations against the CPU's
    add_test(NAME tq_sycl_parity_synthetic COMMAND tq_sycl_parity --synthetic 145/146 144/144 144/146 145/144)
    add_test(NAME tq_sycl_parity_synthetic_hadamard COMMAND tq_sycl_parity --synthetic --hadamard 145/146 144/144)
    # Gyro-L's pair trellis: the three layer pairs its file uses (TQP5, TQP6, TQP7 for gate/up and down) and one mixed pair
    add_test(NAME tq_sycl_parity_synthetic_tqp COMMAND tq_sycl_parity --synthetic 147/147 148/148 149/149 148/149)
    add_test(NAME tq_sycl_parity_synthetic_tqp_hadamard COMMAND tq_sycl_parity --synthetic --hadamard 147/147 149/149)
    if(STRATA_HAVE_Q4S_BUILD)
      # Q4S (.strata v1.1/v1.2 S_K codes 1..8 + FWHT-128) SYCL grouped expert & prefill parity vs q4_moe_cpu.cpp
      add_executable(sycl_q4s_parity ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/sycl_q4s_parity.cpp)
      target_include_directories(sycl_q4s_parity PRIVATE ${STRATA_ROOT}/src/q4lite)
      if(WIN32)
        target_compile_options(sycl_q4s_parity PRIVATE /fp:precise /clang:-ffp-contract=off)
      else()
        target_compile_options(sycl_q4s_parity PRIVATE -ffp-contract=off)
      endif()
      target_link_libraries(sycl_q4s_parity PRIVATE strata_kernels strata_kernels_cpu)
      add_test(NAME sycl_q4s_parity COMMAND sycl_q4s_parity)
      set_tests_properties(sycl_q4s_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      if(_q4s_gdn_c16)
        target_link_libraries(sycl_q4s_parity PRIVATE strata_engine strata_prefill strata_spec)
        add_test(NAME sycl_q4s_partial_parity COMMAND sycl_q4s_parity --partial)
        set_tests_properties(sycl_q4s_partial_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
        add_test(NAME sycl_q4s_resident_parity COMMAND ${CMAKE_COMMAND} -E env STRATA_Q4S_XMX_1PASS=1
                 $<TARGET_FILE:sycl_q4s_parity> --resident)
        set_tests_properties(sycl_q4s_resident_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      endif()
    endif()
    # MODEL-UPDATE: the CPU pool's expert rows per format against the RAM bandwidth (as the top-level build's)
    add_executable(kq_cpu_bench ${STRATA_ROOT}/src/kernels/cpu/kq_cpu_bench.cpp)
    target_link_libraries(kq_cpu_bench PRIVATE strata_kernels_cpu)
  endif()
endif()
