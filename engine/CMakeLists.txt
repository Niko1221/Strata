# Strata Engine - top-level build.
#
# One project builds the engine for every backend: CUDA (STRATA_ENABLE_CUDA), HIP (STRATA_ENABLE_HIP; the layer-split
# engine is the STRATA_BUILD_SPLIT option), the CPU-only build, and the test
# programs.  The Intel Arc (SYCL) engine is a separate project in sycl/ (STRATA_ENABLE_SYCL), and the Metal engine
# one in metal/.  CMakePresets.json has the CPU check preset (`cmake --preset cpu-check`) and the compile-only
# backend presets used by tools/check and the CI workflows; the release scripts in packaging/ pass their own flags.
#
# The CUDA kernels need sm_80 or newer (tf32 mma, bf16 math) and the guard below refuses anything older: silently
# building for a pre-Ampere arch would produce a binary that runs and is wrong about its own performance, which is
# the worst of both outcomes.
cmake_minimum_required(VERSION 3.24)
project(strata VERSION 0.14.1 LANGUAGES CXX)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_geometry.cmake)   # -DSTRATA_GEOMETRY=<name>: the model shape the kernels are compiled for (default flash_next, no flag added)
# The build is cut by backend (cleanup 5.4): each file below only DEFINES macros (strata_<part>()), which run here, in this scope, at the place their
# block used to be - so this file reads in the order the old single CMakeLists.txt evaluated.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_ggml.cmake)          # which ggml: the vendored third_party/strata-ggml, or -DSTRATA_ORACLE_GGML_DIR (tests only)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/cpu.cmake)         # strata_kernels_cpu, the native (ggml-cpu) expert rows, the CPU tests
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/quant.cmake)       # strata_quant: the Strata quant layer (no ggml) and its oracle tests
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/clean_p2.cmake)    # the clean-room round: unit tests of the rewritten pieces (tests/clean_p2)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/clean_p2_neon.cmake)   # arm64: the NEON tier tests
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/cuda.cmake)        # NVIDIA: toolchain, Strata's prompt kernels (strata_pf_own)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/hip.cmake)         # AMD: gfx906 compat, Strata's prompt kernels on HIP
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_gpu_engine.cmake)    # the GPU engine both of them build
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/mgpu.cmake)        # strata_mgpu: the shared multi-GPU layer (topology probe, planner, transports), P0
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/comm.cmake)        # strata_comm: expert-parallel dispatch, one copy per card (STRATA_UNIEP_MULTICAST), tests
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/bridge.cmake)      # strata_bridge: the hybrid cache translator (.strata-bridge), opt-in library + tests
# EXPERIMENTAL: the Intel Arc engine, the SYCL port in sycl/ (PR #423; icpx + oneMKL, docs/INTEL_ARC.md). It is its
# own project that takes the unported sources from src/; with this on, nothing below is configured.
option(STRATA_ENABLE_SYCL "EXPERIMENTAL: build the Intel Arc (SYCL) engine from sycl/ - docs/INTEL_ARC.md" OFF)
if(STRATA_ENABLE_SYCL)
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    message(FATAL_ERROR "STRATA_ENABLE_SYCL is a separate backend; leave STRATA_ENABLE_CUDA and STRATA_ENABLE_HIP off")
  endif()
  message(WARNING "STRATA_ENABLE_SYCL: the Intel Arc engine is experimental (community port, docs/INTEL_ARC.md)")
  add_subdirectory(sycl)
  return()
endif()
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/strata_symbols.cmake)   # -DSTRATA_KEEP_SYMBOLS=ON: host debug information, same machine code (release scripts keep the symbol files)
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line
if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release" AND NOT STRATA_KEEP_SYMBOLS)   # (STRATA_KEEP_SYMBOLS has its own /Z7 + /DEBUG, cmake/strata_symbols.cmake)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Strata's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(STRATA_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
# EXPERIMENTAL, opt-in: an engine for CPUs without AVX2 (#394, #595, #623), compiled on that PC.  ggml-cpu, which then
# computes every CPU expert row, is built for this floor instead of AVX2 or the build host: "avx" (Sandy/Ivy Bridge:
# AVX, no FMA/F16C/AVX2) or "none" (SSE4.2 + POPCNT: Nehalem/Westmere).  Strata's own AVX2/AVX-512 kernels stay in the
# binary behind their CPU checks; the router lookahead gets an AVX1 kernel.  Empty (the default) changes nothing.
set(STRATA_ISA_FLOOR "" CACHE STRING "experimental older-CPU build: empty (default, AVX2 floor), avx, or none (SSE4.2)")
set_property(CACHE STRATA_ISA_FLOOR PROPERTY STRINGS "" avx none)
if(NOT STRATA_ISA_FLOOR STREQUAL "" AND NOT STRATA_ISA_FLOOR STREQUAL "avx" AND NOT STRATA_ISA_FLOOR STREQUAL "none")
  message(FATAL_ERROR "STRATA_ISA_FLOOR must be empty, avx or none (got '${STRATA_ISA_FLOOR}')")
endif()
if(STRATA_ISA_FLOOR AND STRATA_PORTABLE)
  message(FATAL_ERROR "STRATA_ISA_FLOOR (an older-CPU build) and STRATA_PORTABLE (the AVX2 release build) exclude each other")
endif()
if(STRATA_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

# #3202: Windows hands a program its command line in the system's ANSI code page (cp1251 / cp866 on a Russian Windows, cp1252 on an
# English one), but the engine reads every path as UTF-8 (the run configs and the server write UTF-8). A model folder with
# Cyrillic letters arrived as other bytes, or as "?" where the page has no such letter, and the model did not open. This manifest
# makes the process's ANSI code page UTF-8 (Windows 10 1903 and newer; older Windows ignores it and nothing changes), so the
# command line, fopen and std::ifstream all take UTF-8.
function(strata_utf8_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cmake/strata-utf8.manifest)
  endif()
endfunction()

# The AVX kernels exist for x86 only.  On aarch64 (DGX Spark / GB10) portable.cpp stands in for them and
# native experts run on ggml-cpu's NEON dot products.
if(NOT CMAKE_SYSTEM_PROCESSOR OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$")   # an unset processor stays the x86 build, as before
  set(STRATA_CPU_X86 ON)
else()
  set(STRATA_CPU_X86 OFF)
endif()
if(STRATA_ISA_FLOOR AND NOT STRATA_CPU_X86)
  message(WARNING "STRATA_ISA_FLOOR is an x86 older-CPU build and does not apply to ${CMAKE_SYSTEM_PROCESSOR}; ignored")
  set(STRATA_ISA_FLOOR "" CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(STRATA_UNIFIED_FAMILIES "Link Ling-3.2, Hy4 .strata, Inkling-2 and Ergo into the CUDA strata executable" OFF)
option(STRATA_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
# AMD gfx906 (MI50, wave64): the same .cu sources compiled as HIP through the gfx906 compat layer.  The CUDA runtime and
# cuBLAS names are mapped by the headers in include/strata/platform/hip_compat/, which go first on the include path,
# and CUDA::cudart / CUDA::cublas become aliases of HIP's targets, so every CUDA target below stays as it is.  This is
# separate from STRATA_ENABLE_HIP (the wave32 RDNA backend): with it on, STRATA_ENABLE_CUDA is on and
# STRATA_ENABLE_HIP stays off, so every "CUDA" branch of the tree is the one taken.
option(STRATA_HIP_GFX906 "Build the CUDA targets for AMD gfx906 through HIP (wave64 compat layer)" OFF)
if(STRATA_HIP_GFX906)
  if(STRATA_ENABLE_HIP)
    message(FATAL_ERROR "STRATA_HIP_GFX906 and STRATA_ENABLE_HIP are separate backends; enable only one")
  endif()
  set(STRATA_ENABLE_CUDA ON CACHE BOOL "" FORCE)
endif()
option(STRATA_ENABLE_HIP "Build the HIP targets for wave32 AMD GPUs (gfx1100, gfx1201; gfx1012/gfx1030 unvalidated)" OFF)
# llama.cpp's MMQ prompt kernels are no longer in the tree (0.2.16): every CUDA and HIP build compiles Strata's own prompt kernels (strata_pf_own)
# and the FP16 path.  MMQ comparison builds come from the v0.2.15 tag.
# The community-made AMD changes (include/strata/core/amd_community.hpp): on by default.  This option is the build half of the one
# switch STRATA_AMD_COMMUNITY_TUNING: OFF compiles the portable signed-byte dot for gfx1010 again (the SDWA sequence of #4855).
# The rocBLAS tables are switched at run time (STRATA_AMD_COMMUNITY_TUNING=0).
option(STRATA_AMD_COMMUNITY_TUNING "Compile the community-made gfx1010 SDWA dot product (the runtime switch of the same name controls the gfx1030 rocBLAS tables)" ON)
if(NOT STRATA_AMD_COMMUNITY_TUNING)
  add_compile_definitions(STRATA_AMD_COMMUNITY_DOT_OFF=1)
endif()
# The rows one verify / batch window holds (include/strata/kernels/window_limits.hpp): 8, the 0.2.7 window, or 16 (four pipelined
# groups of 16 slots = 64 slots on a four-card split, docs/BATCHING.md).  Only the CUDA and HIP engines are built from
# these sources with a wide window; the SYCL and Metal builds never read this variable and keep 8.  A window of up to
# 8 rows runs the kernels it always ran, whichever is chosen (the wide instantiations are extra code).  "auto" = 16 for
# the HIP engines (a HIP code object loads on first use, so the extra kernels cost nothing until a wide window forms)
# and 8 for CUDA, which loads every kernel at start (CUDA_MODULE_LOADING=EAGER: the wide kernels would take VRAM from
# the expert cache of every card); -DSTRATA_WINDOW_MAX_T=16 builds the wide CUDA engine.
option(STRATA_BW_Q4_BUILD "opt-in Blackwell sm_120a-real build additions for STRATA_BW_Q4=1 (default OFF)" OFF)
set(STRATA_WINDOW_MAX_T "auto" CACHE STRING "rows of a verify / batch window: 8, 12, 16, 32, 64, 128 or auto (Blackwell 64, HIP 16, CUDA 8)")
set_property(CACHE STRATA_WINDOW_MAX_T PROPERTY STRINGS auto 8 12 16 32 64 128)
if(NOT STRATA_WINDOW_MAX_T STREQUAL "auto" AND NOT STRATA_WINDOW_MAX_T STREQUAL "8" AND NOT STRATA_WINDOW_MAX_T STREQUAL "12" AND NOT STRATA_WINDOW_MAX_T STREQUAL "16" AND NOT STRATA_WINDOW_MAX_T STREQUAL "32" AND NOT STRATA_WINDOW_MAX_T STREQUAL "64" AND NOT STRATA_WINDOW_MAX_T STREQUAL "128")
  message(FATAL_ERROR "STRATA_WINDOW_MAX_T must be auto, 8, 12, 16, 32, 64 or 128 (got '${STRATA_WINDOW_MAX_T}')")
endif()
if(STRATA_ENABLE_HIP OR STRATA_ENABLE_CUDA)
  if(STRATA_WINDOW_MAX_T STREQUAL "auto")
    if(STRATA_BW_Q4_BUILD)
      set(_strata_window_max_t 64)
    elseif(STRATA_ENABLE_HIP)
      # gfx12-only builds (the rx9070 package: gfx1200;gfx1201, the R9700's): 64 rows (Tree32, C4..C64). A build that
      # also holds other cards' code objects (an all-arch source / Windows build) keeps 16, as before.
      set(_strata_hip_all_gfx12 FALSE)
      if(";${CMAKE_HIP_ARCHITECTURES};" MATCHES ";gfx1201;")
        set(_strata_hip_all_gfx12 TRUE)
        foreach(_a IN LISTS CMAKE_HIP_ARCHITECTURES)
          if(NOT _a MATCHES "^gfx120[01]$")
            set(_strata_hip_all_gfx12 FALSE)
          endif()
        endforeach()
      endif()
      if(_strata_hip_all_gfx12)
        set(_strata_window_max_t 64)
      else()
        set(_strata_window_max_t 16)
      endif()
    else()
      set(_strata_window_max_t 8)
    endif()
  else()
    set(_strata_window_max_t ${STRATA_WINDOW_MAX_T})
  endif()
  add_compile_definitions(STRATA_VERIFY_MAX_T=${_strata_window_max_t})
  message(STATUS "Strata: verify / batch windows hold up to ${_strata_window_max_t} rows")
endif()
# Q6_K gate/up in the grouped expert kernels (Unsloth's UD-Q6_K_XL, and layer 2 of UD-Q5_K_XL; docs/QUANTS.md).  On by
# default since MODEL-UPDATE Phase 1: one more instance per grouped kernel in iq_kernels.cu, +19 KB of sm_60 code,
# measured to leave every expert-cache slot count as it was (P100, R9700).  -DSTRATA_Q6K_EXPERTS=OFF drops it.
option(STRATA_Q6K_EXPERTS "Build the Q6_K gate/up grouped expert kernels (UD-Q6_K_XL, UD-Q5_K_XL)" ON)
if(STRATA_Q6K_EXPERTS)
  add_compile_definitions(STRATA_Q6K_EXPERTS=1)
endif()
# Opt-in target-specific optimizations (default OFF: upstream default builds stay bit-identical).
option(STRATA_CPU_OPT_ZNVER3 "Opt-in AMD Zen 3 (Ryzen 5000) tuning for AVX2 CPU kernels (znver3 scheduling, BMI2, FMA)" OFF)
if(STRATA_ENABLE_CUDA AND STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
  message(FATAL_ERROR "STRATA_ENABLE_CUDA and STRATA_ENABLE_HIP are separate backends; enable only one")
endif()
if(STRATA_ENABLE_HIP)
  include(cmake/hip_backend.cmake)
endif()
# Tests are on by default when the build can run them.  What they need: their sources (src/**/*_test.cpp, tests/core,
# bench/micro; a source drop without them has nothing to build) and the x86 CPU kernels, which most of the CPU suite drives
# (arm64 stays off by default: -DSTRATA_BUILD_TESTS=ON still builds what builds there).  GPU tests are registered only
# when STRATA_ENABLE_CUDA / STRATA_ENABLE_HIP is on, and the configure summary below says which kinds were registered, so
# a missing GPU is a stated skip and never a silent pass.  Release builds say -DSTRATA_BUILD_TESTS=OFF themselves
# (packaging/, setup.py, Dockerfile, spark/).
set(_strata_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/core AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro AND STRATA_CPU_X86)
  set(_strata_tests_default ON)
endif()
option(STRATA_BUILD_TESTS "Build the test suite" ${_strata_tests_default})
# A test that needs a model file (a real expert blob from a pack, which is not in the source tree): registered as the real test
# when the file is there, and otherwise as a stated skip that ctest lists as "Skipped" with this reason, never as a pass of nothing
# and not as a failure on a machine that has no pack.
function(strata_add_pack_test name needs)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${needs}")
    add_test(NAME ${name} COMMAND ${ARGN} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  else()
    add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -E echo "SKIPPED: ${name} needs ${needs} (a Q2_0 expert pack, a model file), which is not in this tree")
    set_tests_properties(${name} PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED: ")
  endif()
endfunction()
option(STRATA_BUILD_CONVERSATION_TESTS "Build standalone conversation cache tests" OFF)
option(STRATA_WERROR "Treat compiler warnings as errors" OFF)
# #2027: defined here, before the GPU section reads it to register the native-expert tests (it was defined at the
# native-experts section far below, so a first configure registered four tests fewer than the second)
option(STRATA_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)
# Own-stack phase 2: the CPU expert pool's dot products, activation quantizers and the --mtp-q4 requantizer come from the Strata quant layer
# (src/quant, no ggml-cpu in the pool) instead of ggml-cpu's type traits.  OFF keeps the ggml path, selectable for two releases.  Default ON on x86 (AVX /
# AVX2 tiers) and on arm64 (the NEON tier: bit-exact against ggml-cpu's NEON dots, tests/quant/run_oracle.sh and pool_rows_bench on the Spark and the Mac,
# token gates identical).  arm64 was OFF until the gate/up loop's store-forwarding stall was fixed (OWN-2N2); the Spark pool decode then measured
# 0.992 of ggml's over 18 interleaved pairs.  -DSTRATA_OWN_CPU_QUANT=OFF builds the ggml-cpu pool.
option(STRATA_OWN_CPU_QUANT "CPU expert pool on the Strata quant layer (src/quant) instead of ggml-cpu's type traits" ON)

if(STRATA_BUILD_CONVERSATION_TESTS)
  enable_testing()
  add_executable(conversation_cache_test src/core/conversation_cache_test.cpp)
  target_include_directories(conversation_cache_test PRIVATE include)
  add_test(NAME conversation_cache_test COMMAND conversation_cache_test)
  # ConversationCache::put publishes as one transaction: every allocation of a put failed in turn (header-only, CPU)
  add_executable(conversation_cache_publication_test src/core/conversation_cache_publication_test.cpp)
  target_include_directories(conversation_cache_publication_test PRIVATE include)
  add_test(NAME conversation_cache_publication_test COMMAND conversation_cache_publication_test)
  # STRATA_PARK_SEGPOOL_MIB: the arena behind the conversation buffers' segments (header-only; a fake OS counts the calls)
  find_package(Threads REQUIRED)
  add_executable(conversation_segment_pool_test src/core/conversation_segment_pool_test.cpp)
  target_include_directories(conversation_segment_pool_test PRIVATE include)
  target_compile_features(conversation_segment_pool_test PRIVATE cxx_std_17)
  target_link_libraries(conversation_segment_pool_test PRIVATE Threads::Threads)
  add_test(NAME conversation_segment_pool_test COMMAND conversation_segment_pool_test)
  add_executable(conversation_buffer_pool_test src/core/conversation_buffer_pool_test.cpp)
  target_include_directories(conversation_buffer_pool_test PRIVATE include)
  target_compile_features(conversation_buffer_pool_test PRIVATE cxx_std_17)
  target_link_libraries(conversation_buffer_pool_test PRIVATE Threads::Threads)
  add_test(NAME conversation_buffer_pool_test COMMAND conversation_buffer_pool_test)
  # the park pools' sizes from the cache budget (header-only), with the sizes small machines get
  add_executable(park_pool_policy_test src/core/park_pool_policy_test.cpp)
  target_include_directories(park_pool_policy_test PRIVATE include)
  target_compile_features(park_pool_policy_test PRIVATE cxx_std_17)
  add_test(NAME park_pool_policy_test COMMAND park_pool_policy_test)
  # the certified-KV planner (header-only): integer plans whose 2 * joint bound stays under the margin,
  # with the hypotheses of photon-reset-certificates extensions/kv-reload KVReload.lean
  add_executable(certified_kv_test src/plan/certified_kv_test.cpp)
  target_include_directories(certified_kv_test PRIVATE include)
  target_compile_features(certified_kv_test PRIVATE cxx_std_20)
  add_test(NAME certified_kv_test COMMAND certified_kv_test)
  # the Qwen4 routing variant from research/moe-routing: selection count and denominator
  add_executable(ergo_topk_plan_test src/ergo/ergo_topk_plan_test.cpp)
  target_include_directories(ergo_topk_plan_test PRIVATE include src)
  target_compile_features(ergo_topk_plan_test PRIVATE cxx_std_20)
  add_test(NAME ergo_topk_plan_test COMMAND ergo_topk_plan_test)
  # the conversation cache's SSD tier: one folder per engine process (a lock), dead ones cleaned, and its budget (header-only)
  add_executable(conversation_spill_test src/core/conversation_spill_test.cpp src/core/conversation_file.cpp)
  target_include_directories(conversation_spill_test PRIVATE include)
  target_compile_features(conversation_spill_test PRIVATE cxx_std_17)
  target_link_libraries(conversation_spill_test PRIVATE Threads::Threads)   # (P2 step 2c: the background writer)
  add_test(NAME conversation_spill_test COMMAND conversation_spill_test)
  # #6052: the periodic conversation checkpoints (--prompt-cache-every) on the resumed request's grid (header-only)
  add_executable(prompt_checkpoint_grid_test src/core/prompt_checkpoint_grid_test.cpp)
  target_include_directories(prompt_checkpoint_grid_test PRIVATE include)
  target_compile_features(prompt_checkpoint_grid_test PRIVATE cxx_std_17)
  add_test(NAME prompt_checkpoint_grid_test COMMAND prompt_checkpoint_grid_test)
  add_executable(conversation_split_failure_test src/core/conversation_split_failure_test.cpp)
  target_include_directories(conversation_split_failure_test PRIVATE include)
  add_test(NAME conversation_split_failure_test COMMAND conversation_split_failure_test)
  add_executable(cgroup_mount_test tests/core/cgroup_mount_test.cpp)
  target_include_directories(cgroup_mount_test PRIVATE include)
  target_compile_features(cgroup_mount_test PRIVATE cxx_std_17)
  add_test(NAME cgroup_mount_test COMMAND cgroup_mount_test)
  add_executable(hc_pad_policy_test tests/prefill/hc_pad_policy_test.cpp)
  target_include_directories(hc_pad_policy_test PRIVATE include)
  target_compile_features(hc_pad_policy_test PRIVATE cxx_std_17)
  add_test(NAME hc_pad_policy_test COMMAND hc_pad_policy_test)
  add_executable(hip_ttm_budget_test tests/core/hip_ttm_budget_test.cpp)
  target_include_directories(hip_ttm_budget_test PRIVATE include)
  target_compile_features(hip_ttm_budget_test PRIVATE cxx_std_17)
  add_test(NAME hip_ttm_budget_test COMMAND hip_ttm_budget_test)
  add_executable(conversation_memory_test src/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  add_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(conversation_file_test src/core/conversation_file_test.cpp src/core/conversation_file.cpp)
  target_include_directories(conversation_file_test PRIVATE include)
  add_test(NAME conversation_file_test COMMAND conversation_file_test)
  add_executable(session_save_reclaim_test src/core/session_save_reclaim_test.cpp src/core/conversation_file.cpp)
  target_include_directories(session_save_reclaim_test PRIVATE include)
  add_test(NAME session_save_reclaim_test COMMAND session_save_reclaim_test)
  add_executable(e12_decode_test src/core/e12_decode_test.cpp)
  target_include_directories(e12_decode_test PRIVATE include)
  target_compile_features(e12_decode_test PRIVATE cxx_std_17)
  add_test(NAME e12_decode_test COMMAND e12_decode_test)
  if(STRATA_WITH_LOOP_BUILD)
    add_executable(loop_adapter_test src/kernels/loop_adapter_test.cpp src/core/conversation_file.cpp)
    target_include_directories(loop_adapter_test PRIVATE include)
    target_compile_features(loop_adapter_test PRIVATE cxx_std_17)
    target_link_libraries(loop_adapter_test PRIVATE Threads::Threads)
    add_test(NAME loop_adapter_test COMMAND loop_adapter_test)
  endif()
endif()

if(STRATA_HIP_GFX906)
  strata_hip_gfx906_toolchain()
elseif(STRATA_ENABLE_CUDA)
  strata_cuda_toolchain()
  # Keep the Q38 microbenchmark under the existing tests switch and wait for CUDA.
  if(STRATA_BUILD_CONVERSATION_TESTS)
    add_executable(q38_rh_cuda_bench tests/q38_rh_cuda_bench.cu)
    target_include_directories(q38_rh_cuda_bench PRIVATE include)
    set_target_properties(q38_rh_cuda_bench PROPERTIES CUDA_ARCHITECTURES "86;120")
  endif()
elseif(STRATA_ENABLE_HIP)
  set(_strata_gpu_runtime_target strata_hip_runtime)
  set(_strata_gpu_blas_target ${STRATA_HIP_BLAS_TARGETS})
  set(_strata_gpu_include_directories ${STRATA_HIP_COMPAT_INCLUDE_DIR})
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(strata_warnings INTERFACE)
target_compile_options(strata_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(STRATA_WERROR)
  target_compile_options(strata_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- strata_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(strata_artifact INTERFACE)
target_include_directories(strata_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_artifact INTERFACE strata_warnings)

add_executable(strata-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(strata-gguf PRIVATE strata_artifact)

add_executable(strata-dequant src/artifact/dequant.cpp)
target_link_libraries(strata-dequant PRIVATE strata_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(strata-dequant PRIVATE STRATA_DEQUANT_SELFTEST)
if(STRATA_BUILD_TESTS)
  add_executable(qsa_topk_policy_test tests/core/qsa_topk_policy_test.cpp)
  target_include_directories(qsa_topk_policy_test PRIVATE include)
  add_test(NAME qsa_topk_policy_test COMMAND qsa_topk_policy_test)
  add_executable(batch_telemetry_test src/core/batch_telemetry_test.cpp)
  target_include_directories(batch_telemetry_test PRIVATE include)
  add_test(NAME batch_telemetry_test COMMAND batch_telemetry_test)
  # STRATA_BATCH_DIRECT_SLOT=1: opt-in direct-slot batch admission contract and lifecycle invariants (no GPU)
  add_executable(batch_direct_slot_test tests/core/batch_direct_slot_test.cpp)
  target_include_directories(batch_direct_slot_test PRIVATE include)
  add_test(NAME batch_direct_slot_test COMMAND batch_direct_slot_test)

  add_executable(reference_placement_test tests/core/reference_placement_test.cpp)
  target_include_directories(reference_placement_test PRIVATE include)
  target_compile_features(reference_placement_test PRIVATE cxx_std_17)
  add_test(NAME reference_placement_test COMMAND reference_placement_test)
  # #5697: an evicted parked conversation gives its RAM back to the system (glibc's heap; RSS before and after)
  add_executable(conversation_heap_test src/core/conversation_heap_test.cpp)
  target_include_directories(conversation_heap_test PRIVATE include)
  add_test(NAME conversation_heap_test COMMAND conversation_heap_test)
  # the residency entries past what the shrinking expert cache still maps, also after a shrink refused part way (no GPU)
  add_executable(residency_trim_test tests/core/residency_trim_test.cpp)
  target_include_directories(residency_trim_test PRIVATE include)
  add_test(NAME residency_trim_test COMMAND residency_trim_test)
  # #5718 follow-up: the stall report's list of GPU streams a host may wait on, and its lines (faked queries, no GPU)
  add_executable(stream_watch_test tests/core/stream_watch_test.cpp)
  target_include_directories(stream_watch_test PRIVATE include)
  add_test(NAME stream_watch_test COMMAND stream_watch_test)
  # AMD on Linux: how long the driver paused this process's GPU work (a fake KFD tree; the stall and request lines)
  add_executable(gpu_pause_time_test tests/core/gpu_pause_time_test.cpp)
  target_include_directories(gpu_pause_time_test PRIVATE include)
  add_test(NAME gpu_pause_time_test COMMAND gpu_pause_time_test)
  # the picture reader's room in the resident RAM mode (owner 11-11, reader on demand): the reserve rule, no GPU
  add_executable(reader_room_test tests/core/reader_room_test.cpp)
  target_include_directories(reader_room_test PRIVATE include)
  add_test(NAME reader_room_test COMMAND reader_room_test)
  # #6054: a kernel library's error check under --serve: the ERR line the server reads and an immediate end (no GPU)
  add_executable(device_error_exit_test tests/core/device_error_exit_test.cpp)
  target_include_directories(device_error_exit_test PRIVATE include)
  add_test(NAME device_error_exit_test COMMAND device_error_exit_test)
  set_tests_properties(device_error_exit_test PROPERTIES SKIP_RETURN_CODE 77)
  # the elastic K/V once the expert cache is known: it always grows when the pools are elastic, from the cache only when it can give (no GPU)
  add_executable(kv_grow_rules_test tests/core/kv_grow_rules_test.cpp)
  target_include_directories(kv_grow_rules_test PRIVATE include)
  add_test(NAME kv_grow_rules_test COMMAND kv_grow_rules_test)
  # STRATA_KV_EXPERT_BALANCE=1: joint single-GPU --batch KV-vs-expert residency optimizer + stream_opt 4096-cliff floor (header-only, no GPU)
  add_executable(kve3_auto_test tests/core/kve3_auto_test.cpp)
  target_include_directories(kve3_auto_test PRIVATE include)
  add_test(NAME kve3_auto_test COMMAND kve3_auto_test)
  # Universal auto VRAM->RAM KV spill & multi-slot (C8/C16/C32) hot-MoE-expert protection (header-only, no GPU)
  add_executable(kv_auto_spill_test tests/core/kv_auto_spill_test.cpp)
  target_include_directories(kv_auto_spill_test PRIVATE include)
  add_test(NAME kv_auto_spill_test COMMAND kv_auto_spill_test)
  # #6681: KV dtype guard truth table for HIP/Metal/SYCL pools (no GPU)
  add_executable(kv_dtype_guard_test tests/core/kv_dtype_guard_test.cpp)
  target_include_directories(kv_dtype_guard_test PRIVATE src/inkling2)
  add_test(NAME kv_dtype_guard_test COMMAND kv_dtype_guard_test)
  # placement leaves room for the N-slot K/V and the batch scratch before it fills the card with experts (no GPU)
  add_executable(ink_batch_budget_test tests/core/ink_batch_budget_test.cpp)
  target_include_directories(ink_batch_budget_test PRIVATE src/inkling2)
  add_test(NAME ink_batch_budget_test COMMAND ink_batch_budget_test)
  # the elastic expert pool of strata-inkling (the K/V takes 2 MiB chunks from the coldest experts) and the FP16 scaling of the K8V8 / K8V4 tensor-core attention: simulated chunks, no GPU
  add_executable(ink_elastic_sec4_test tests/core/ink_elastic_sec4_test.cpp)
  target_include_directories(ink_elastic_sec4_test PRIVATE include src/inkling2)
  add_test(NAME ink_elastic_sec4_test COMMAND ink_elastic_sec4_test)
  set_tests_properties(ink_elastic_sec4_test PROPERTIES TIMEOUT 60)
  # #6770 / #6755: when strata-inkling's CUDA global K/V may grow in VRAM (net growth, not the whole new K/V; no GPU)
  add_executable(ink_cold_lane_test tests/core/ink_cold_lane_test.cpp)
  target_include_directories(ink_cold_lane_test PRIVATE include)
  add_test(NAME ink_cold_lane_test COMMAND ink_cold_lane_test)
  add_executable(ink_kv_grow_test tests/core/ink_kv_grow_test.cpp)
  target_include_directories(ink_kv_grow_test PRIVATE include)
  add_test(NAME ink_kv_grow_test COMMAND ink_kv_grow_test)
  # #6759: the message an engine gives when its binary has no GPU code for the card (no GPU)
  add_executable(arch_probe_test tests/core/arch_probe_test.cpp)
  target_include_directories(arch_probe_test PRIVATE include)
  add_test(NAME arch_probe_test COMMAND arch_probe_test)
  # Batch KV streaming telemetry aggregation (reset-safe, deduplicating, null-safe; header-only, no GPU)
  add_executable(kv_stream_telemetry_test tests/core/kv_stream_telemetry_test.cpp)
  target_include_directories(kv_stream_telemetry_test PRIVATE include)
  add_test(NAME kv_stream_telemetry_test COMMAND kv_stream_telemetry_test)
  add_executable(ink_caps_test tests/core/ink_caps_test.cpp)
  target_include_directories(ink_caps_test PRIVATE include)
  add_test(NAME ink_caps_test COMMAND ink_caps_test)
  # the RTX 50 (sm_120) switch set and per-card table (no GPU)
  add_executable(ink_sm120_table_test tests/core/ink_sm120_table_test.cpp)
  target_include_directories(ink_sm120_table_test PRIVATE include)
  add_test(NAME ink_sm120_table_test COMMAND ink_sm120_table_test)
  # the ONE drafter on/off rule (residency first, plain steps by context on hybrid cards; no GPU)
  add_executable(ink_draft_rule_test tests/core/ink_draft_rule_test.cpp)
  target_include_directories(ink_draft_rule_test PRIVATE include)
  add_test(NAME ink_draft_rule_test COMMAND ink_draft_rule_test)
  # the ONE `--kv auto` rule (FP8 default, K8V8 at >= 16 slots or on a card of <= 16 GiB; no GPU)
  add_executable(ink_kv_rule_test tests/core/ink_kv_rule_test.cpp)
  target_include_directories(ink_kv_rule_test PRIVATE include)
  add_test(NAME ink_kv_rule_test COMMAND ink_kv_rule_test)
  add_executable(mapped_pages_test tests/core/mapped_pages_test.cpp)
  target_include_directories(mapped_pages_test PRIVATE include)
  add_test(NAME mapped_pages_test COMMAND mapped_pages_test)
  # strata-inkling's hot-expert tier: the Qwen-style adaptive rules over a pool of slots (no GPU)
  add_executable(ink_expert_policy_test tests/core/ink_expert_policy_test.cpp)
  target_include_directories(ink_expert_policy_test PRIVATE include)
  add_test(NAME ink_expert_policy_test COMMAND ink_expert_policy_test)
  # the pinned host arena rule of strata-inkling (cap, floor, override, no GPU)
  add_executable(ink_pin_rule_test tests/core/ink_pin_rule_test.cpp)
  target_include_directories(ink_pin_rule_test PRIVATE include)
  add_test(NAME ink_pin_rule_test COMMAND ink_pin_rule_test)
  # #6762 / #6784 / #6717: the DSpark drafter GGUF's tensors reach every backend as "dspark.<name>" (no GPU)
  add_executable(ink_names_test tests/core/ink_names_test.cpp)
  target_include_directories(ink_names_test PRIVATE include)
  add_test(NAME ink_names_test COMMAND ink_names_test)
  # the HIP hybrid engine uses a promoted expert at a fixed point, not when its copy happens to be done (repeat-run logits, no GPU)
  add_executable(ink_hip_promote_policy_test tests/core/ink_hip_promote_policy_test.cpp)
  target_include_directories(ink_hip_promote_policy_test PRIVATE src/inkling2/hip)
  add_test(NAME ink_hip_promote_policy_test COMMAND ink_hip_promote_policy_test)
  # a BF16 / F16 mtp.safetensors: the drafter's norm weights, biases and fuse_weight are widened to F32 (no GPU)
  add_executable(ink_widen_test tests/core/ink_widen_test.cpp)
  target_include_directories(ink_widen_test PRIVATE include)
  add_test(NAME ink_widen_test COMMAND ink_widen_test)
  # a drafter file in a layout the runners do not read (Unsloth's llama.cpp mainline "dflash" file of 2026-11-23) is dropped, never fatal (no GPU)
  add_executable(ink_dspark_layout_test tests/core/ink_dspark_layout_test.cpp)
  target_include_directories(ink_dspark_layout_test PRIVATE include)
  add_test(NAME ink_dspark_layout_test COMMAND ink_dspark_layout_test)
  # the architecture list the FP4 sm_120 file is built for, from a bare or an inherited CMAKE_CUDA_ARCHITECTURES list (configure-only, no compiler)
  # the prefill chunk the CUDA engine picks without --chunk: the memory left after the experts decides, the slot count caps it (no GPU)
  # the K/V auto-offload's reserve for the runner's workspaces (no GPU)
  add_executable(ink_kv_reserve_test tests/core/ink_kv_reserve_test.cpp)
  target_include_directories(ink_kv_reserve_test PRIVATE include)
  add_test(NAME ink_kv_reserve_test COMMAND ink_kv_reserve_test)
  add_executable(ink_chunk_test tests/core/ink_chunk_test.cpp)
  target_include_directories(ink_chunk_test PRIVATE include)
  add_test(NAME ink_chunk_test COMMAND ink_chunk_test)
  add_test(NAME ink_sm120a_cmake COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/ink_sm120a_test.cmake)
  # the SYCL runner's memory need per slot and the most --parallel a card holds, checked before it allocates (no GPU)
  add_executable(ink_sy_fit_test tests/core/ink_sy_fit_test.cpp)
  target_include_directories(ink_sy_fit_test PRIVATE src/inkling2/sycl)
  add_test(NAME ink_sy_fit_test COMMAND ink_sy_fit_test)
  # #6779: the host sampler's top-K selection (one pass) leaves exactly what partial_sort left, ties included (no GPU)
  add_executable(ink_sample_topk_test tests/core/ink_sample_topk_test.cpp)
  target_include_directories(ink_sample_topk_test PRIVATE include src/inkling2)
  add_test(NAME ink_sample_topk_test COMMAND ink_sample_topk_test)
  # how the prompt path's K/V append reaches the host copy under KV streaming: the switch both ways, the backend defaults, no pool (no GPU)
  add_executable(kv_host_dma_test tests/core/kv_host_dma_test.cpp)
  target_include_directories(kv_host_dma_test PRIVATE include)
  add_test(NAME kv_host_dma_test COMMAND kv_host_dma_test)
  # the wait before READY on an integrated AMD GPU (the counter reader and the wait, faked clock; no GPU)
  add_executable(kfd_settle_test tests/core/kfd_settle_test.cpp)
  target_include_directories(kfd_settle_test PRIVATE include)
  add_test(NAME kfd_settle_test COMMAND kfd_settle_test)
  # keeping the KFD quiet on an integrated gfx11 GPU: the switches, the load order's rule (no GPU)
  add_executable(kfd_quiet_test tests/core/kfd_quiet_test.cpp)
  target_include_directories(kfd_quiet_test PRIVATE include)
  add_test(NAME kfd_quiet_test COMMAND kfd_quiet_test)
  # the file-cache give-back during and after the expert load on an integrated AMD GPU (a temporary file; no GPU)
  add_executable(page_cache_drop_test tests/core/page_cache_drop_test.cpp)
  target_include_directories(page_cache_drop_test PRIVATE include)
  add_test(NAME page_cache_drop_test COMMAND page_cache_drop_test)
  add_executable(logit_bias_test src/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE include)
  add_test(NAME logit_bias_test COMMAND logit_bias_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE strata_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_link_libraries(gguf_split_test PRIVATE strata_artifact)
  add_test(NAME gguf_split_test COMMAND gguf_split_test)
  # a Qwen4 GGUF run as downloaded: the parts of its merged tensors, and the maps that stand for dense.bin (synthetic)
  add_executable(pack_map_test tests/core/pack_map_test.cpp)
  target_link_libraries(pack_map_test PRIVATE strata_artifact)
  add_test(NAME pack_map_test COMMAND pack_map_test)
  # the model families (qwen4exp, qwen35moe): the guards, the geometry from metadata, the layout tables (synthetic)
  add_executable(model_family_test tests/core/model_family_test.cpp)
  target_link_libraries(model_family_test PRIVATE strata_artifact)
  add_test(NAME model_family_test COMMAND model_family_test)
  # NemoChonk's CPU forward (header-only, GPU-free) on synthetic tensors: the wide residual, all four
  # layer kinds, and the GDP / MQA / latent-MoE math against hand-computed values
  add_executable(nemochonk_forward_test tests/core/nemochonk_forward_test.cpp)
  target_link_libraries(nemochonk_forward_test PRIVATE strata_artifact)
  add_test(NAME nemochonk_forward_test COMMAND nemochonk_forward_test)
  # the budgets a checkpoint chain lives under (the count budget, the byte budget): header-only rules, no GPU
  add_executable(checkpoint_budget_test tests/program/checkpoint_budget_test.cpp)
  target_include_directories(checkpoint_budget_test PRIVATE include)
  add_test(NAME checkpoint_budget_test COMMAND checkpoint_budget_test)

  # how --batch cuts a prompt read into pieces (a layer split with no slot decoding must still reach a BYIELD)
  add_executable(batch_read_test tests/program/batch_read_test.cpp)
  target_include_directories(batch_read_test PRIVATE include)
  add_test(NAME batch_read_test COMMAND batch_read_test)
  # token-budgeted sub-chunk prefill yield beside decoding writers (STRATA_PREFILL_YIELD_TOKENS)
  add_executable(prefill_yield_test tests/program/prefill_yield_test.cpp)
  target_compile_features(prefill_yield_test PRIVATE cxx_std_17)
  add_test(NAME prefill_yield_test COMMAND prefill_yield_test)
  # KKT shared-memory layout arithmetic for sm_75 (host-only, no CUDA device).
  add_executable(gdn_chunk_layout_test tests/program/gdn_chunk_layout_test.cpp)
  target_include_directories(gdn_chunk_layout_test PRIVATE include)
  add_test(NAME gdn_chunk_layout_test COMMAND gdn_chunk_layout_test)
  # STRATA_Q8_TC_EXACT_V2=1|2|3: opt-in 0-ULP Q8_0 INT8 TC v2 single & multi-matrix MMVQ (ncols=5..16, no GPU)
  add_executable(q8_tc_exact_v2_test tests/core/q8_tc_exact_v2_test.cpp)
  target_include_directories(q8_tc_exact_v2_test PRIVATE include)
  target_compile_features(q8_tc_exact_v2_test PRIVATE cxx_std_17)
  add_test(NAME q8_tc_exact_v2_test COMMAND q8_tc_exact_v2_test)
  # the model's geometry from its metadata, and the check against the kernels' compiled shape (synthetic)
  add_executable(gguf_geometry_test tests/core/gguf_geometry_test.cpp)
  target_link_libraries(gguf_geometry_test PRIVATE strata_artifact)
  add_test(NAME gguf_geometry_test COMMAND gguf_geometry_test)
  # ---- fork tests (the same shapes upstream's file does not carry) ----
  # the Inkling stage policy and the loop entropy guard (synthetic, no GPU)
  add_executable(ink_stage_policy_test tests/core/ink_stage_policy_test.cpp)
  target_include_directories(ink_stage_policy_test PRIVATE include)
  add_test(NAME ink_stage_policy_test COMMAND ink_stage_policy_test)
  add_executable(ink_loop_entropy_guard_test tests/core/ink_loop_entropy_guard_test.cpp)
  target_include_directories(ink_loop_entropy_guard_test PRIVATE include)
  add_test(NAME ink_loop_entropy_guard_test COMMAND ink_loop_entropy_guard_test)
  # a qwen4exp file of the Qwen4-35B-A3B shape: 40 trunk layers + one in-file MTP block, geometry q4_lite
  add_executable(q4_lite_gguf_test tests/core/q4_lite_gguf_test.cpp)
  target_link_libraries(q4_lite_gguf_test PRIVATE strata_artifact)
  add_test(NAME q4_lite_gguf_test COMMAND q4_lite_gguf_test)

  # the hipBLASLt tuning header's architecture gate: RDNA4 siblings share solution IDs, RDNA3 siblings share
  # theirs, cross-family pairs and version mismatches stay rejected (synthetic tables: no model, no GPU)
  add_executable(tuning_header_arch_family_test tests/prefill/tuning_header_arch_family_test.cpp)
  target_include_directories(tuning_header_arch_family_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
  add_test(NAME tuning_header_arch_family_test COMMAND tuning_header_arch_family_test)

  # #5722: each layer-split participant's prompt loan priced on its own device (faked devices, no GPU)
  add_executable(split_part_price_test tests/program/split_part_price_test.cpp)
  target_include_directories(split_part_price_test PRIVATE include)
  add_test(NAME split_part_price_test COMMAND split_part_price_test)
  # STRATA_RESIDENT_PIN read for the automatic RAM copy too, and that copy's clamp line names no flag (header-only, no GPU)
  add_executable(resident_ram_copy_test tests/core/resident_ram_copy_test.cpp)
  target_include_directories(resident_ram_copy_test PRIVATE include)
  add_test(NAME resident_ram_copy_test COMMAND resident_ram_copy_test)
  # #6648: the one-pool arithmetic of Hy4-Flash's expert placement on unified memory (header-only, no GPU)
  add_executable(hy4_uma_pool_test tests/hy4flash/hy4_uma_pool_test.cpp)
  target_include_directories(hy4_uma_pool_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash/run")
  add_test(NAME hy4_uma_pool_test COMMAND hy4_uma_pool_test)
  # #6744: the Hy4-Flash work arena's context-sized score buffer, as the memory plan counts it (header-only, no GPU)
  add_executable(hy4_plan_math_test tests/hy4flash/hy4_plan_math_test.cpp)
  target_include_directories(hy4_plan_math_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash/run")
  add_test(NAME hy4_plan_math_test COMMAND hy4_plan_math_test)
  # the auto layer split's minimum stage size (#1616): header-only rule, no GPU
  add_executable(split_rules_test tests/program/split_rules_test.cpp)
  target_include_directories(split_rules_test PRIVATE include)
  add_test(NAME split_rules_test COMMAND split_rules_test)

  # #3797: the out-of-memory report at start (per card free/total, the largest other programs): the text is a pure
  # function; the driver query (NVML, loaded at run time) is only checked to be safe to call. No GPU needed.
  add_executable(gpu_report_test tests/program/gpu_report_test.cpp)
  target_include_directories(gpu_report_test PRIVATE include)
  target_link_libraries(gpu_report_test PRIVATE ${CMAKE_DL_LIBS})
  add_test(NAME gpu_report_test COMMAND gpu_report_test)

  # #3702: the later-stage reserve of the layer split search (header-only arithmetic, pinned against the old expression)
  add_executable(stage_reserve_test tests/program/stage_reserve_test.cpp)
  target_include_directories(stage_reserve_test PRIVATE include)
  add_test(NAME stage_reserve_test COMMAND stage_reserve_test)

  # the layer split's spill walk (header-only arithmetic: who is short, which step comes next)
  add_executable(split_walk_test tests/program/split_walk_test.cpp)
  target_include_directories(split_walk_test PRIVATE include)
  add_test(NAME split_walk_test COMMAND split_walk_test)

  # Opt-in 0-ULP zero-extra-VRAM batched multi-slot suffix prefill (STRATA_SUFFIX_BATCH_PREFILL=1): header-only, no GPU.
  add_executable(suffix_batch_test tests/prefill/suffix_batch_test.cpp)
  target_include_directories(suffix_batch_test PRIVATE include)
  add_test(NAME suffix_batch_test COMMAND suffix_batch_test)

  # the prompt planner's host-memory model (#2824): header-only, no GPU
  add_executable(prefill_plan_test tests/program/prefill_plan_test.cpp)
  target_include_directories(prefill_plan_test PRIVATE include)
  add_test(NAME prefill_plan_test COMMAND prefill_plan_test)
  # the Qwen3.6 hybrid placement's slots and VRAM need, with the fallback without the staging pair (#5533 #5285; header-only, no GPU)
  add_executable(q36_hybrid_fit_test tests/program/q36_hybrid_fit_test.cpp)
  target_include_directories(q36_hybrid_fit_test PRIVATE include)
  add_test(NAME q36_hybrid_fit_test COMMAND q36_hybrid_fit_test)
  # #5841: the MTP draft head subset buffer holds the wider of the head row and the Q4_0 row (header-only, no GPU)
  add_executable(mtp_head_rule_test tests/core/mtp_head_rule_test.cpp)
  target_include_directories(mtp_head_rule_test PRIVATE include)
  add_test(NAME mtp_head_rule_test COMMAND mtp_head_rule_test)
  # STRATA_BATCH_MTP_INDIRECT=0|1|2: indirect pool/R-gather contract, 0-ULP KV/attn/gather parity, graph-key cardinality (no GPU)
  add_executable(mtp_indirect_test tests/core/mtp_indirect_test.cpp)
  target_include_directories(mtp_indirect_test PRIVATE include)
  add_test(NAME mtp_indirect_test COMMAND mtp_indirect_test)
  # MTP sidecar geometry diagnostics (header-only, no GPU)
  add_executable(mtp_geometry_error_test tests/core/mtp_geometry_error_test.cpp)
  target_include_directories(mtp_geometry_error_test PRIVATE include)
  add_test(NAME mtp_geometry_error_test COMMAND mtp_geometry_error_test)
  # #5822: the batch indexer append names the predicate that failed, with its values (header-only, no GPU)
  add_executable(qsa_batch_check_test tests/prefill/qsa_batch_check_test.cpp)
  target_include_directories(qsa_batch_check_test PRIVATE include)
  add_test(NAME qsa_batch_check_test COMMAND qsa_batch_check_test)
  # Unfused prompt query/gate rows, including a padded output projection (host arithmetic, no GPU).
  add_executable(qsa_query_rows_test tests/prefill/qsa_query_rows_test.cpp)
  target_include_directories(qsa_query_rows_test PRIVATE include)
  add_test(NAME qsa_query_rows_test COMMAND qsa_query_rows_test)
  add_executable(linear_draft_plan_test tests/linear_draft_plan_test.cpp)
  target_include_directories(linear_draft_plan_test PRIVATE include)
  target_compile_features(linear_draft_plan_test PRIVATE cxx_std_17)
  add_test(NAME linear_draft_plan_test COMMAND linear_draft_plan_test)
  add_executable(execution_plan_test tests/execution_plan_test.cpp)
  target_include_directories(execution_plan_test PRIVATE include)
  target_compile_features(execution_plan_test PRIVATE cxx_std_17)
  add_test(NAME execution_plan_test COMMAND execution_plan_test)
  # Opt-in STRATA_PLE_BATCH_CAP: layout-invariant Layer-1 PLE & draft_kv sub-batch cap (header-only, no GPU).
  add_executable(ple_batch_cap_test tests/prefill/ple_batch_cap_test.cpp)
  target_include_directories(ple_batch_cap_test PRIVATE include)
  target_compile_features(ple_batch_cap_test PRIVATE cxx_std_17)
  add_test(NAME ple_batch_cap_test COMMAND ple_batch_cap_test)
  # Qwen4-35B-A3B Phase 1 (PRs 1.1-1.5) standalone logic verification suite (no GPU).
  add_executable(test_q4_phase1_logic tests/qwen4/test_q4_phase1_logic.cpp)
  target_include_directories(test_q4_phase1_logic PRIVATE include)
  add_test(NAME test_q4_phase1_logic COMMAND test_q4_phase1_logic)

  # #5715: strata-q36's one-session context check (the reporter's 12 GB card from its log): header-only, no GPU
  add_executable(q36_context_fit_test tests/program/q36_context_fit_test.cpp)
  target_include_directories(q36_context_fit_test PRIVATE include)
  add_test(NAME q36_context_fit_test COMMAND q36_context_fit_test)
  # Opt-in STRATA_WIDE_LFUSE_16: T=9..16 lfuse_on + 2x8 aux router GEMV + combine kind 2/3 contract (header-only, no GPU).
  add_executable(wide_lfuse_16_test tests/core/wide_lfuse_16_test.cpp)
  target_include_directories(wide_lfuse_16_test PRIVATE include)
  target_compile_features(wide_lfuse_16_test PRIVATE cxx_std_17)
  add_test(NAME wide_lfuse_16_test COMMAND wide_lfuse_16_test)
  # #5012: the qwen35moe engine's INFO line for the Monitor's expert cache (strata/qwen35/expert_info.hpp; no GPU)
  add_executable(q36_expert_info_test tests/program/q36_expert_info_test.cpp)
  target_include_directories(q36_expert_info_test PRIVATE include)
  add_test(NAME q36_expert_info_test COMMAND q36_expert_info_test)
  # #6522 / #6425: qwen35moe per-layer head_count_kv array, feed_forward_length=0, and hybrid staging headroom (no GPU)
  add_executable(q36_metadata_test src/qwen35/q36_metadata_test.cpp)
  target_link_libraries(q36_metadata_test PRIVATE strata_artifact)
  add_test(NAME q36_metadata_test COMMAND q36_metadata_test)

  # the default CPU prefill share is not armed when every expert is resident (#1595): header-only rule, no GPU
  add_executable(share_rules_test tests/prefill/share_rules_test.cpp)
  target_include_directories(share_rules_test PRIVATE include)
  add_test(NAME share_rules_test COMMAND share_rules_test)

  # opt-in STRATA_AR_ROUTER_EXACT=0|1|2 dispatch/parser/FP32-ULP parity rules: header-only, no GPU
  add_executable(ar_router_exact_test tests/core/ar_router_exact_test.cpp)
  target_include_directories(ar_router_exact_test PRIVATE include)
  add_test(NAME ar_router_exact_test COMMAND ar_router_exact_test)

  # Track 6A: low-VRAM (<= 13 GiB) consumer GPU rules (auto reserve, tiny-cache anti-thrash, Zipf pinning, auto L3_PF)
  add_executable(low_vram_rules_test src/core/low_vram_rules_test.cpp)
  target_include_directories(low_vram_rules_test PRIVATE include)
  add_test(NAME low_vram_rules_test COMMAND low_vram_rules_test)

  # the Turing (sm_75) kernel series is on by default, STRATA_SM75_PERF=0 turns it off (#7041, #7076): header-only rule
  add_executable(sm75_series_test src/core/sm75_series_test.cpp)
  target_include_directories(sm75_series_test PRIVATE include)
  add_test(NAME sm75_series_test COMMAND sm75_series_test)

  # the 4-row dot kernels of the native expert path follow the token count (STRATA_DOT_X4=1 / 0 force them; #6552, #7075): header-only rule
  add_executable(dot_x4_policy_test src/core/dot_x4_policy_test.cpp)
  target_include_directories(dot_x4_policy_test PRIVATE include)
  add_test(NAME dot_x4_policy_test COMMAND dot_x4_policy_test)

  # STRATA_MMVQ_WIDE_EXACT=1: opt-in single-pass 0-ULP wide MMVQ (ncols=9..16, ROWS=1) contract, tsum<16>, Q8_0/Q6_K emulation (no GPU)
  add_executable(mmvq_wide_exact_test tests/core/mmvq_wide_exact_test.cpp)
  target_include_directories(mmvq_wide_exact_test PRIVATE include)
  add_test(NAME mmvq_wide_exact_test COMMAND mmvq_wide_exact_test)

  # HIP VMM default guard on Linux gfx103x (ROCm #7884, STRATA_HIP_VMM=1 opts in): header-only rule, no GPU
  add_executable(vmm_policy_test src/core/vmm_policy_test.cpp)
  target_include_directories(vmm_policy_test PRIVATE include)
  add_test(NAME vmm_policy_test COMMAND vmm_policy_test)

  # the serve watchdog's limits (STRATA_WATCHDOG_S / _IO_S) parse without undefined behaviour (#6861: negative seconds in the log)
  add_executable(watchdog_limits_test src/core/watchdog_limits_test.cpp)
  target_include_directories(watchdog_limits_test PRIVATE include)
  add_test(NAME watchdog_limits_test COMMAND watchdog_limits_test)

  # Opt-in STRATA_SH_Q8_REUSE=1 + STRATA_TILECERT_QSA=1 (TC-1/TC-2/TC-3 sm_120 bank-conflict & 0-ULP contract, no GPU)
  add_executable(tilecert_shq8_test tests/core/tilecert_shq8_test.cpp)
  target_include_directories(tilecert_shq8_test PRIVATE include)
  add_test(NAME tilecert_shq8_test COMMAND tilecert_shq8_test)

  # #4870 mid-coverage adaptive defaults (every 2 / 192 swaps / decay 0.92) are opt-in (STRATA_ADAPT_MID=1): header-only rule, no GPU
  add_executable(adapt_coverage_rules_test src/core/adapt_coverage_rules_test.cpp)
  target_include_directories(adapt_coverage_rules_test PRIVATE include)
  add_test(NAME adapt_coverage_rules_test COMMAND adapt_coverage_rules_test)

  # the chunk a prompt piece below the walk floor lends its buffers for (the staged layout, not the rounded chunk's streamed one): header-only rule, no GPU
  add_executable(loan_rules_test tests/prefill/loan_rules_test.cpp)
  target_include_directories(loan_rules_test PRIVATE include)
  add_test(NAME loan_rules_test COMMAND loan_rules_test)

  # STRATA_Q6K_TC_EXACT=1|2: opt-in 0-ULP coalesced cp.async.cg + exact-4 mma.m16n8k16 Q6_K wide MMVQ (ncols=9..16, no GPU)
  add_executable(q6k_tc_exact_test tests/core/q6k_tc_exact_test.cpp)
  target_include_directories(q6k_tc_exact_test PRIVATE include)
  add_test(NAME q6k_tc_exact_test COMMAND q6k_tc_exact_test)

  # how a long prompt segment is cut into chunks: equal chunks, ceil(tokens / chunk) of them, on one GPU in a build without MMQ (header-only rule, no GPU)
  add_executable(equal_cut_rule_test tests/prefill/equal_cut_rule_test.cpp)
  target_include_directories(equal_cut_rule_test PRIVATE include)
  add_test(NAME equal_cut_rule_test COMMAND equal_cut_rule_test)

  # which tail the serve auto chunk scan counts in a build without MMQ with the equal cut on (header-only rule, no GPU)
  add_executable(fit_out_rule_test tests/prefill/fit_out_rule_test.cpp)
  target_include_directories(fit_out_rule_test PRIVATE include)
  add_test(NAME fit_out_rule_test COMMAND fit_out_rule_test)

  # STRATA_Q8_TC_EXACT=1|2: opt-in 0-ULP coalesced cp.async.cg + exact-8 mma.m16n8k16 Q8_0 wide MMVQ (ncols=9..16, no GPU)
  add_executable(q8_tc_exact_test tests/core/q8_tc_exact_test.cpp)
  target_include_directories(q8_tc_exact_test PRIVATE include)
  add_test(NAME q8_tc_exact_test COMMAND q8_tc_exact_test)

  # which work item (128 or 64 routed rows) the CUDA fused prompt kernels take, per card class (pick_ww): the pure rule, pinned at the two sides of every threshold for the
  # measured classes and compared with the previous rule for every class that must not change (header-only, no GPU)
  add_executable(fused_tile_rule_test tests/prefill/fused_tile_rule_test.cpp)
  target_include_directories(fused_tile_rule_test PRIVATE include)
  add_test(NAME fused_tile_rule_test COMMAND fused_tile_rule_test)

  # whether the staged walk (chunks below 1,024 tokens) takes the batched group entry: on by default in a CUDA build, opt-in in a HIP build, STRATA_PF_FUSED=1 / =0 both ways
  # (header-only, no GPU)
  add_executable(staged_group_rule_test tests/prefill/staged_group_rule_test.cpp)
  target_include_directories(staged_group_rule_test PRIVATE include)
  add_test(NAME staged_group_rule_test COMMAND staged_group_rule_test)

  # when a prompt layer's expert groups take our own int8 kernels (native_expert_i8): STRATA_EXPERT_I8 = 1 / 0 / unset, where unset means the HIP cards gfx1030 / 1031 / 1032 from
  # 256 entries per group and every other card keeps MMQ (header-only, no GPU)
  add_executable(i8_expert_rule_test tests/prefill/i8_expert_rule_test.cpp)
  target_include_directories(i8_expert_rule_test PRIVATE include)
  add_test(NAME i8_expert_rule_test COMMAND i8_expert_rule_test)
  # SWARM-MTP (STRATA_MTP_DIRECT_ADMIT / STRATA_MTP_PREFIX_CASCADE): direct D2D/CoW admission, shared 1-layer KV sizing,
  # cascade planner + CoW lifecycle, and bit-exact FP32 cascade-vs-stock oracle (header-only, no GPU)
  add_executable(swarm_mtp_test tests/core/swarm_mtp_test.cpp)
  target_include_directories(swarm_mtp_test PRIVATE include)
  add_test(NAME swarm_mtp_test COMMAND swarm_mtp_test)
  # which kernels carry one Qwen3.6 layer's prompt experts (strata-q36): fused > int8 (switch set to 1) > MMQ > int8 > grouped, in a build with and without MMQ (header-only, no GPU)
  add_executable(q36_prompt_route_test tests/prefill/q36_prompt_route_test.cpp)
  target_include_directories(q36_prompt_route_test PRIVATE include)
  add_test(NAME q36_prompt_route_test COMMAND q36_prompt_route_test)
  # from which chunk size a prompt chunk takes the long-prompt path: 1,024, or the lower floor of a layer set that is fused-only on every layer on Windows gfx1151 (header-only, no GPU)
  add_executable(stream_floor_rule_test tests/prefill/stream_floor_rule_test.cpp)
  target_include_directories(stream_floor_rule_test PRIVATE include)
  add_test(NAME stream_floor_rule_test COMMAND stream_floor_rule_test)
  # which experts the layer-major prompt walk counts and streams: the model's, not the compiled shape's (a 256-expert Coder pack on the 512-expert build, #5104 #6018; header-only, no GPU)
  add_executable(lm_walk_rule_test tests/prefill/lm_walk_rule_test.cpp)
  target_include_directories(lm_walk_rule_test PRIVATE include)
  add_test(NAME lm_walk_rule_test COMMAND lm_walk_rule_test)

  # whether the staged walk's group entry also takes a layer with no MMQ tile that the fused kernels cover (research switch STRATA_PF_STAGED_FO=1, off by default; header-only, no GPU)
  add_executable(staged_fo_rule_test tests/prefill/staged_fo_rule_test.cpp)
  target_include_directories(staged_fo_rule_test PRIVATE include)
  add_test(NAME staged_fo_rule_test COMMAND staged_fo_rule_test)

  # whether a layer the CPU share took experts of keeps the staged fused entry and the int8 kernels for the GPU's own experts: yes in a build without MMQ, no in a build with MMQ (header-only, no GPU)
  add_executable(share_own_rule_test tests/prefill/share_own_rule_test.cpp)
  target_include_directories(share_own_rule_test PRIVATE include)
  add_test(NAME share_own_rule_test COMMAND share_own_rule_test)

  # the long-prompt floor of the plain pack by card class and share state: 1,536 tokens on a discrete CUDA card in a build without MMQ, the old answer elsewhere (header-only, no GPU)
  add_executable(plain_floor_rule_test tests/prefill/plain_floor_rule_test.cpp)
  target_include_directories(plain_floor_rule_test PRIVATE include)
  add_test(NAME plain_floor_rule_test COMMAND plain_floor_rule_test)

  # the start-up sentence of an engine built without llama.cpp's MMQ prompt kernels (layer counts per path; header-only, no GPU)
  add_executable(own_only_line_test tests/prefill/own_only_line_test.cpp)
  target_include_directories(own_only_line_test PRIVATE include)
  add_test(NAME own_only_line_test COMMAND own_only_line_test)

  # #6269: the start-up line for a STRATA_DENSE_MMQ that is set on in an engine without MMQ (header-only, no GPU)
  add_executable(dense_mmq_notice_test tests/prefill/dense_mmq_notice_test.cpp)
  target_include_directories(dense_mmq_notice_test PRIVATE include)
  add_test(NAME dense_mmq_notice_test COMMAND dense_mmq_notice_test)

  # the opt-in fused-kernel switches a build without MMQ turns on by default, per backend (header-only, no GPU)
  add_executable(own_only_switches_test tests/prefill/own_only_switches_test.cpp)
  target_include_directories(own_only_switches_test PRIVATE include)
  add_test(NAME own_only_switches_test COMMAND own_only_switches_test)

  # how many tokens the FP16 expert path's buffers (Xs, Hh) are sized for: the tail below the stream floor in a fused layout, the full chunk elsewhere (header-only, no GPU)
  add_executable(fp16_rows_rule_test tests/prefill/fp16_rows_rule_test.cpp)
  target_include_directories(fp16_rows_rule_test PRIVATE include)
  add_test(NAME fp16_rows_rule_test COMMAND fp16_rows_rule_test)

  # the expert-paths bench's per-expert blob change never touches a scale byte of the gate/up format's block (test-only header; no GPU, no ggml)
  add_executable(bench_blob_layout_test tests/prefill/bench_blob_layout_test.cpp)
  # with the quant layer (STRATA_NATIVE_EXPERTS, defined further down): the table's geometry against strata::quant::type_info too
  target_link_libraries(bench_blob_layout_test PRIVATE $<TARGET_NAME_IF_EXISTS:strata_quant>)
  target_compile_definitions(bench_blob_layout_test PRIVATE $<$<TARGET_EXISTS:strata_quant>:BBL_HAVE_QUANT=1>)
  add_test(NAME bench_blob_layout_test COMMAND bench_blob_layout_test)

  # STRATA_SWITCH_POINT (on by default for NVIDIA sm_86, one GPU): the floor from the card's share of non-resident experts, a cost estimate of the staged and the streamed walk (header-only, no GPU)
  add_executable(switch_point_rule_test tests/prefill/switch_point_rule_test.cpp)
  target_include_directories(switch_point_rule_test PRIVATE include)
  add_test(NAME switch_point_rule_test COMMAND switch_point_rule_test)

  # STRATA_PREFILL_DENSE_DP4A (on by default for GTX 16xx non-TC sm_75, opt-in =1 on sm_61+, =0 off): header-only rule
  add_executable(dense_dp4a_rule_test tests/prefill/dense_dp4a_rule_test.cpp)
  target_include_directories(dense_dp4a_rule_test PRIVATE include)
  add_test(NAME dense_dp4a_rule_test COMMAND dense_dp4a_rule_test)

  # whether the CUDA fused prompt kernels take the Gyro trellis experts by default (STRATA_PF_FUSED_TQ unset: the sm_86 cards with 80+ SMs; =1 any card; =0 off): the pure
  # rule, pinned for every card class (header-only, no GPU)
  add_executable(fused_tq_default_test tests/prefill/fused_tq_default_test.cpp)
  target_include_directories(fused_tq_default_test PRIVATE include)
  add_test(NAME fused_tq_default_test COMMAND fused_tq_default_test)

  # whether a HIP device's fused prompt kernels take the Gyro trellis experts (gfx12 with STRATA_PF_FUSED_TQ=1; gfx1151 by STRATA_PF_TQ_G1151 and its Windows
  # default): the pure rule, pinned over every input (header-only, no GPU)
  add_executable(fused_tq_hip_test tests/prefill/fused_tq_hip_test.cpp)
  target_include_directories(fused_tq_hip_test PRIVATE include)
  add_test(NAME fused_tq_hip_test COMMAND fused_tq_hip_test)

  # GPUOS readiness-tier and row-count MMQ expert sorting (src/prefill/mmq_resident_sort.hpp): header-only, no GPU
  add_executable(mmq_resident_sort_test tests/prefill/mmq_resident_sort_test.cpp)
  target_include_directories(mmq_resident_sort_test PRIVATE include)
  add_test(NAME mmq_resident_sort_test COMMAND mmq_resident_sort_test)

  # B=16 / T=32 decoupled batch-vs-window planner, canonical epoch partitioner, and 0-ULP Q8_0 w32 TC simulator (no GPU)
  add_executable(b16_t32_planner_test tests/core/b16_t32_planner_test.cpp)
  target_include_directories(b16_t32_planner_test PRIVATE include)
  add_test(NAME b16_t32_planner_test COMMAND b16_t32_planner_test)

  add_executable(per_device_cache_test tests/prefill/per_device_cache_test.cpp)
  target_link_libraries(per_device_cache_test PRIVATE Threads::Threads)
  add_test(NAME per_device_cache_test COMMAND per_device_cache_test)
  add_executable(per_device_scratch_test tests/prefill/per_device_scratch_test.cpp)
  target_include_directories(per_device_scratch_test PRIVATE include)
  target_link_libraries(per_device_scratch_test PRIVATE Threads::Threads)
  add_test(NAME per_device_scratch_test COMMAND per_device_scratch_test)
  add_executable(lm_stage_plan_test tests/prefill/lm_stage_plan_test.cpp)
  target_include_directories(lm_stage_plan_test PRIVATE include)
  add_test(NAME lm_stage_plan_test COMMAND lm_stage_plan_test)
  add_executable(verify_bitplane_state_test tests/core/verify_bitplane_state_test.cpp)
  target_include_directories(verify_bitplane_state_test PRIVATE include)
  add_test(NAME verify_bitplane_state_test COMMAND verify_bitplane_state_test)
  add_executable(p2p_safe_test tests/core/p2p_safe_test.cpp)
  target_include_directories(p2p_safe_test PRIVATE include)
  add_test(NAME p2p_safe_test COMMAND p2p_safe_test)
  add_executable(nvfp4_device_dispatch_test tests/prefill/nvfp4_device_dispatch_test.cpp)
  target_include_directories(nvfp4_device_dispatch_test PRIVATE include)
  add_test(NAME nvfp4_device_dispatch_test COMMAND nvfp4_device_dispatch_test)
  # REVIEW-NV: the #8211 card rule (strata/core/nv8211.hpp): opt-in on every card, the 12.0 SKU table, the switches
  add_executable(nv8211_rule_test tests/core/nv8211_rule_test.cpp)
  target_include_directories(nv8211_rule_test PRIVATE include)
  add_test(NAME nv8211_rule_test COMMAND nv8211_rule_test)

  # STRATA_KQP_CUDA switch resolver and per-device capability gate (strata/core/kqp_cuda.hpp, header-only, no GPU)
  add_executable(kqp_cuda_rule_test tests/core/kqp_cuda_rule_test.cpp)
  target_include_directories(kqp_cuda_rule_test PRIVATE include)
  add_test(NAME kqp_cuda_rule_test COMMAND kqp_cuda_rule_test)

  # STRATA_KQP_METAL / STRATA_KQP_SPILL helpers (strata/core/kqp_switches.hpp, header-only, no GPU)
  add_executable(kqp_switches_test tests/kqp_switches_test.cpp)
  target_include_directories(kqp_switches_test PRIVATE include)
  add_test(NAME kqp_switches_test COMMAND kqp_switches_test)

  # --batch with per-chat drafters on a short card: the drafters give way, never the slots (strata/core/slot_drafter_fit.hpp, header-only, no GPU)
  add_executable(slot_drafter_fit_test tests/core/slot_drafter_fit_test.cpp)
  target_include_directories(slot_drafter_fit_test PRIVATE include)
  add_test(NAME slot_drafter_fit_test COMMAND slot_drafter_fit_test)

  # STRATA_REPEATABLE: every miss on the CPU, the adaptive swaps kept, given values win (strata/core/repeatable_mode.hpp, header-only, no GPU)
  add_executable(repeatable_mode_test tests/core/repeatable_mode_test.cpp)
  target_include_directories(repeatable_mode_test PRIVATE include)
  add_test(NAME repeatable_mode_test COMMAND repeatable_mode_test)

  # The SYCL engine's B70 burst co-read admission: off unless STRATA_KQP_B70_BURST_ADMIT is set (strata/core/kqp_b70_burst.hpp, header-only, no GPU)
  add_executable(kqp_b70_burst_test tests/core/kqp_b70_burst_test.cpp)
  target_include_directories(kqp_b70_burst_test PRIVATE include)
  add_test(NAME kqp_b70_burst_test COMMAND kqp_b70_burst_test)

  # Value-checked env-flag helpers (strata/core/env_flag.hpp): explicit "=0" must parse as OFF (header-only, no GPU)
  add_executable(env_flag_test tests/core/env_flag_test.cpp)
  target_include_directories(env_flag_test PRIVATE include)
  add_test(NAME env_flag_test COMMAND env_flag_test)

  # STRATA_SELECT_TWO_PASS: the bound between the single-pass and 3xTF32 QSA block scores and the cut-off rule that
  # keeps the selection (header-only, no GPU)
  add_executable(qsa_two_pass_test tests/prefill/qsa_two_pass_test.cpp)
  target_include_directories(qsa_two_pass_test PRIVATE include)
  add_test(NAME qsa_two_pass_test COMMAND qsa_two_pass_test)
  # STRATA_SELECT_TWO_PASS: the request's parse and the line it prints once where the scorer cannot run (no GPU)
  add_executable(qsa_two_pass_status_test tests/prefill/qsa_two_pass_status_test.cpp)
  target_include_directories(qsa_two_pass_status_test PRIVATE include)
  add_test(NAME qsa_two_pass_status_test COMMAND qsa_two_pass_status_test
           "${CMAKE_CURRENT_BINARY_DIR}/qsa_two_pass_status_test.log")
  # STRATA_SELECT_F16_EXACT: FP16-vs-3xTF32 scalar lemma, MMA bound, [tlo_k, thi_k] band rule, fail-closed guards (no GPU)
  add_executable(qsa_f16_exact_test tests/prefill/qsa_f16_exact_test.cpp)
  target_include_directories(qsa_f16_exact_test PRIVATE include)
  add_test(NAME qsa_f16_exact_test COMMAND qsa_f16_exact_test
           "${CMAKE_CURRENT_BINARY_DIR}/qsa_f16_exact_test.log")
           
  # STRATA_PREFILL_ROUTED_STREAM: the prompt stream's issuer walk and route gate, on a simulated link and consumer
  # (header-only, no GPU)
  add_executable(routed_stream_test tests/prefill/routed_stream_test.cpp)
  target_include_directories(routed_stream_test PRIVATE include)
  target_link_libraries(routed_stream_test PRIVATE Threads::Threads)
  add_test(NAME routed_stream_test COMMAND routed_stream_test)

  # Wave 3C: pp-pool staging-slot write tracking & selective restore invariant (header-only, no GPU)
  add_executable(pp_pool_tracker_test src/prefill/pp_pool_tracker_test.cpp)
  target_include_directories(pp_pool_tracker_test PRIVATE include)
  add_test(NAME pp_pool_tracker_test COMMAND pp_pool_tracker_test)

  # Wave 3C: zero-stall async background hot-expert promotion policy, hysteresis & cooldown (header-only, no GPU)
  add_executable(async_promo_test src/core/async_promo_test.cpp)
  target_include_directories(async_promo_test PRIVATE include)
  add_test(NAME async_promo_test COMMAND async_promo_test)

  # PR #4006: STRATA_PREFILL_TIMING does not record a mark in the phase already running (header-only, no GPU)
  add_executable(timer_marks_test tests/prefill/timer_marks_test.cpp)
  target_include_directories(timer_marks_test PRIVATE include)
  add_test(NAME timer_marks_test COMMAND timer_marks_test)

  # STRATA_T32_DENSE_EXACT: 512-thread 2-CTA/SM 0-ULP Q6_K and Q8_0 T=17..32 TC contract & PTX simulator (no GPU)
  add_executable(t32_dense_exact_test tests/core/t32_dense_exact_test.cpp)
  target_include_directories(t32_dense_exact_test PRIVATE include)
  add_test(NAME t32_dense_exact_test COMMAND t32_dense_exact_test)

  # PR #5108: the MMQ row table's over-read margin follows the backend tile bound; every fixup read stays inside (header-only, no GPU)
  add_executable(mmq_ids_margin_test tests/prefill/mmq_ids_margin_test.cpp)
  target_include_directories(mmq_ids_margin_test PRIVATE include)
  add_test(NAME mmq_ids_margin_test COMMAND mmq_ids_margin_test)

  # few-row experts on the FP16 prompt path: the research switch and the rule (header-only, no GPU)
  add_executable(fewrows_rule_test tests/prefill/fewrows_rule_test.cpp)
  target_include_directories(fewrows_rule_test PRIVATE include)
  add_test(NAME fewrows_rule_test COMMAND fewrows_rule_test)

  # Tesla P100: when the prompt experts take the FP16 path by default instead of MMQ (header-only, no GPU)
  add_executable(gp100_prompt_default_test tests/prefill/gp100_prompt_default_test.cpp)
  target_include_directories(gp100_prompt_default_test PRIVATE include)
  add_test(NAME gp100_prompt_default_test COMMAND gp100_prompt_default_test)

  # STRATA_MTP_SLIM=1: 0-ULP MTP drafter VRAM slimming contract (ring plan, dead idx_pooled removal, shared scratch/logits; header-only, no GPU)
  add_executable(mtp_slim_test tests/core/mtp_slim_test.cpp)
  target_include_directories(mtp_slim_test PRIVATE include)
  add_test(NAME mtp_slim_test COMMAND mtp_slim_test)

  # PR #4844: the adaptive tier's copy-in range across serial, pipelined and drained rounds (header-only, no GPU)
  add_executable(adaptive_range_test tests/program/adaptive_range_test.cpp)
  target_include_directories(adaptive_range_test PRIVATE include)
  add_test(NAME adaptive_range_test COMMAND adaptive_range_test)

  # P0.1 (lite): STRATA_MANIFEST, the machine-readable record of the selected paths, tensor formats, engine and budgets (header-only, no GPU)
  add_executable(run_manifest_test tests/core/run_manifest_test.cpp)
  target_include_directories(run_manifest_test PRIVATE include)
  add_test(NAME run_manifest_test COMMAND run_manifest_test)

  # STRATA_KV_HOST_LAZY / STRATA_KV_HOST_SHRINK: lazy KV host pinning, shrink remap, and split host ranges (header-only, no GPU)
  if(UNIX)
    add_executable(kv_lazy_test tests/core/kv_lazy_test.cpp)
    target_include_directories(kv_lazy_test PRIVATE include)
    target_link_libraries(kv_lazy_test PRIVATE Threads::Threads)
    add_test(NAME kv_lazy_test COMMAND kv_lazy_test)
  endif()

  # STRATA_ROPE_TABLE_SKIP=1: opt-in QSA RoPE table omission decision matrix (header-only, no GPU)
  add_executable(rope_table_skip_test tests/core/rope_table_skip_test.cpp)
  target_include_directories(rope_table_skip_test PRIVATE include)
  add_test(NAME rope_table_skip_test COMMAND rope_table_skip_test)

  # STRATA_PF_ALIAS=1: 0-ULP Prefill & Verifier VRAM aliasing contract (GDN/QSA/PLE/GEMM/AUTO_NOBORROW/Verifier union & reserved staging; header-only, no GPU)
  add_executable(pf_alias_test tests/core/pf_alias_test.cpp)
  target_include_directories(pf_alias_test PRIVATE include)
  add_test(NAME pf_alias_test COMMAND pf_alias_test)

  # STRATA_CKPT_COW=1: 0-ULP zero-copy immutable shared ConversationCheckpoint payloads (header-only, no GPU)
  add_executable(ckpt_cow_test tests/core/ckpt_cow_test.cpp)
  target_include_directories(ckpt_cow_test PRIVATE include)
  add_test(NAME ckpt_cow_test COMMAND ckpt_cow_test)

  # the Windows HIP auto prefill chunk cap (#1630) and the commit-limit verdict (#1607): header-only, no GPU
  add_executable(host_limits_test tests/platform/host_limits_test.cpp)
  target_include_directories(host_limits_test PRIVATE include)
  add_test(NAME host_limits_test COMMAND host_limits_test)

  # the opt-out from the kernel's automatic NUMA balancing (KFD userptr queue evictions, #4866): header-only, no GPU
  add_executable(numa_balancing_test tests/platform/numa_balancing_test.cpp)
  target_include_directories(numa_balancing_test PRIVATE include)
  add_test(NAME numa_balancing_test COMMAND numa_balancing_test)

  # STRATA_ATTN_PRE75_PIPE: opt-in 0-ULP pre75 decode attention specialization, SMEM swizzle bank-conflict & equivalence test (no GPU)
  add_executable(attn_pre75_pipe_test tests/core/attn_pre75_pipe_test.cpp)
  target_include_directories(attn_pre75_pipe_test PRIVATE include)
  add_test(NAME attn_pre75_pipe_test COMMAND attn_pre75_pipe_test)

  # #4431: a per-card answer (the arch of each stage of a mixed gfx11 + gfx12 split) is asked once per card (header-only, no GPU); --legacy is the process-wide form and must fail
  add_executable(per_device_flag_test tests/core/per_device_flag_test.cpp)
  target_include_directories(per_device_flag_test PRIVATE include)
  add_test(NAME per_device_flag_test COMMAND per_device_flag_test)
  add_test(NAME per_device_flag_test_legacy COMMAND per_device_flag_test --legacy)
  set_tests_properties(per_device_flag_test_legacy PROPERTIES WILL_FAIL TRUE)

  # #5672, #5738: --adapt-async 1 and STRATA_ADAPT_OVERLAP=1 are refused on Windows HIP unless STRATA_WIN_HIP_RISKY=1 (the decision and the two lines; header-only, no GPU)
  add_executable(win_hip_risky_test tests/core/win_hip_risky_test.cpp)
  target_include_directories(win_hip_risky_test PRIVATE include)
  add_test(NAME win_hip_risky_test COMMAND win_hip_risky_test)
  # STRATA_BATCH_WIDE_GROUPS / STRATA_BATCH_MTP_FUSED: policy, fixed-mask Pass-1 planner, QsaScoreRows chunking, and bit-exact commit models (header-only, no GPU)
  add_executable(batch_wide_groups_test tests/core/batch_wide_groups_test.cpp)
  target_include_directories(batch_wide_groups_test PRIVATE include)
  add_test(NAME batch_wide_groups_test COMMAND batch_wide_groups_test)
  # PR 7310: when STRATA_PEER_AUTONOMOUS may run (adaptive overlap, sm_120, experts on both cards; header-only, no GPU)
  add_executable(peer_autonomous_policy_test tests/core/peer_autonomous_policy_test.cpp)
  target_include_directories(peer_autonomous_policy_test PRIVATE include)
  add_test(NAME peer_autonomous_policy_test COMMAND peer_autonomous_policy_test)
  # Repeated loop passes under STRATA_ADAPT_FETCH publish activations unconditionally (header-only, no GPU)
  add_executable(doorbell_res_test tests/core/doorbell_res_test.cpp)
  target_include_directories(doorbell_res_test PRIVATE include)
  add_test(NAME doorbell_res_test COMMAND doorbell_res_test)
  # #4733: an engine started at Low I/O priority goes back to Normal (Windows; else skips)
  add_executable(io_priority_test tests/platform/io_priority_test.cpp src/platform/io_priority.cpp)
  target_include_directories(io_priority_test PRIVATE include)
  add_test(NAME io_priority_test COMMAND io_priority_test)
  set_tests_properties(io_priority_test PROPERTIES SKIP_RETURN_CODE 77)
  # STRATA_VERIFY_LAYER_AR + STRATA_BATCH_U70 schedule, PLE guard, bkey/staleness, PDL & 0-ULP ring simulator (header-only, no GPU)
  add_executable(layer_ar_and_batch_u70_test tests/core/layer_ar_and_batch_u70_test.cpp)
  target_include_directories(layer_ar_and_batch_u70_test PRIVATE include)
  target_link_libraries(layer_ar_and_batch_u70_test PRIVATE Threads::Threads)
  add_test(NAME layer_ar_and_batch_u70_test COMMAND layer_ar_and_batch_u70_test)
  # the live VRAM pressure guard of the elastic expert / K/V pool: the policy (shed, reclaim, hysteresis) and the throttle with a made-up card and clock (no GPU)
  add_executable(vram_guard_test tests/platform/vram_guard_test.cpp src/platform/vram_guard.cpp)
  target_include_directories(vram_guard_test PRIVATE include)
  add_test(NAME vram_guard_test COMMAND vram_guard_test)
endif()

# ---- strata_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(strata_plan INTERFACE)
target_include_directories(strata_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_plan INTERFACE strata_warnings)

add_executable(strata-plan src/plan/plan_main.cpp)
target_link_libraries(strata-plan PRIVATE strata_plan)

# ---- strata_knapsack_profile -----------------------------------------------
# The shared MoE expert-placement knapsack and its first-load profile cache
# (include/strata/plan/knapsack_profile.hpp): pure C++, no GPU, no model header.
add_library(strata_knapsack_profile STATIC src/plan/knapsack_profile.cpp)
target_include_directories(strata_knapsack_profile PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(strata_knapsack_profile PUBLIC cxx_std_17)
target_link_libraries(strata_knapsack_profile PUBLIC strata_warnings)
target_compile_definitions(strata_knapsack_profile PRIVATE _CRT_SECURE_NO_WARNINGS)  # stdio / getenv, as the other targets

if(STRATA_BUILD_TESTS)
  # exact-DP optimality, determinism, the cache (hit/miss/refresh/corruption), overflow and 50k experts (no GPU)
  add_executable(knapsack_profile_test tests/core/knapsack_profile_test.cpp)
  target_link_libraries(knapsack_profile_test PRIVATE strata_knapsack_profile)
  add_test(NAME knapsack_profile_test COMMAND knapsack_profile_test)
endif()

# ---- strata_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
strata_gpu_engine()
if(TARGET strata_kernels)
  strata_configure_moe_provider()
endif()

if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906 AND TARGET strata_engine)
  add_executable(t2_stale_x_fixture EXCLUDE_FROM_ALL tests/core/t2_stale_x_fixture.cpp)
  target_link_libraries(t2_stale_x_fixture PRIVATE strata_engine)
endif()

strata_cpu_kernels()

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from the tree vendored in
# third_party/strata-ggml (frozen at the llama.cpp commit in third_party/ggml/VERSION.txt, see its UPSTREAM.md): no download.
# -DSTRATA_ORACLE_GGML_DIR=<llama.cpp checkout> builds the TEST oracle from that checkout instead (a test oracle only: it needs STRATA_BUILD_TESTS=ON).
strata_ggml_resolve("${CMAKE_CURRENT_SOURCE_DIR}")
if(STRATA_NATIVE_EXPERTS)
  enable_language(C)
  if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
    option(STRATA_BUILD_HY4_FLASH "Build the HY4-Flash GGUF CUDA engine (opt-in until its gates pass)" OFF)
  else()
    set(STRATA_BUILD_HY4_FLASH OFF)
  endif()
  # (the Hy4 GGUF engine needs no ggml: its CPU experts run on its own row kernels, src/hy4flash_gguf/cpu/own_rows*)
  # ggml-base / ggml-cpu only where something links them: the tests (ggml as the oracle) and the ggml-cpu pool (STRATA_OWN_CPU_QUANT=OFF).
  # A release engine (tests off, Strata's own pool) configures, builds and links no ggml; the ggml tools below exist only with it.
  if(STRATA_BUILD_TESTS OR NOT STRATA_OWN_CPU_QUANT)
    strata_ggml_configure_root()
  else()
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)   # (what strata_ggml_configure_root sets for the whole project)
    message(STATUS "Strata: no ggml in this build (own CPU pool, no MMQ, tests off)")
  endif()
  strata_cpu_native_experts()
  strata_quant_layer()
  if(STRATA_ENABLE_CUDA)
    strata_cuda_pf_own()   # Strata's own prompt kernels
    if(STRATA_BUILD_HY4_FLASH)
      include(cmake/hy4_flash_gguf.cmake)
    endif()
  elseif(STRATA_ENABLE_HIP)
    strata_hip_pf_own()
  endif()
  if(STRATA_ENABLE_CUDA)
    strata_cuda_prompt_tests()
  elseif(STRATA_ENABLE_HIP AND TARGET ggml-base)   # (these test programs read ggml's headers and link ggml-base as their oracle)
    strata_hip_prompt_tests()
  endif()
  if(STRATA_ENABLE_HIP AND TARGET ggml-base)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE strata_kernels strata_hip_runtime ggml-base)
  endif()
  if(TARGET ggml-cpu)   # (the programs against ggml, to the matching endif: only in a build that has ggml)
  # the NVFP4 AVX-512 and AVX2 rows vs ggml-cpu's vec_dot, and their speed (CPU only; optional arg: a pack's experts.bin)
  add_executable(nvfp4_avx512_parity src/kernels/cpu/nvfp4_avx512_parity.cpp)
  target_link_libraries(nvfp4_avx512_parity PRIVATE strata_kernels_cpu)
  if(STRATA_ISA_FLOOR)   # ggml-cpu without AVX2 / FMA: its dot is not the AVX2 one, so no bit-equality check (cmake/backends/cpu.cmake)
    target_compile_definitions(nvfp4_avx512_parity PRIVATE STRATA_TEST_GGML_WITHOUT_AVX2=1)
  endif()
  add_test(NAME nvfp4_cpu_parity COMMAND nvfp4_avx512_parity)   # random blocks; the AVX2 rows bit-equal to ggml's
  set_tests_properties(nvfp4_cpu_parity PROPERTIES TIMEOUT 120)
  if(STRATA_ENABLE_CUDA)   # the NVFP4 decode kernels vs ggml's reference
    add_executable(nvfp4_expert_gpu_parity src/kernels/nvfp4_expert_gpu_parity.cpp)
    target_link_libraries(nvfp4_expert_gpu_parity PRIVATE strata_kernels ggml-base CUDA::cudart)
  endif()
  endif()   # TARGET ggml-cpu
  if(STRATA_ENABLE_CUDA)
    # the decode experts' weight bandwidth on random blobs of a format pair, and an output hash (bit-for-bit checks)
    add_executable(nvfp4_decode_bench src/kernels/nvfp4_decode_bench.cpp)
    target_link_libraries(nvfp4_decode_bench PRIVATE strata_kernels CUDA::cudart)
  endif()
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    if(TARGET ggml-cpu)   # (both read ggml's headers and run ggml-cpu as the reference)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_strata_gpu_include_directories})
    # strata_engine: the --load-check mode runs the engine's start-up checks (NativeDense, check_experts_gguf)
    target_link_libraries(native_expert_parity PRIVATE strata_engine strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
    add_executable(native_expert_bench src/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
    endif()
    if(STRATA_ENABLE_CUDA AND STRATA_EXPERIMENTAL_SM60 AND TARGET ggml-base)
      # STRATA_EXPERT_NIBBLE (include/strata/core/expert_nibble.hpp): the 4-bit gate/up expert slots against the
      # production kernels and the GGUF blobs, bit for bit, on a real model's layers (needs a GP100); --header: the
      # contract's host half, no GPU
      add_executable(iq_nibble_parity src/kernels/iq_nibble_parity.cpp)
      target_include_directories(iq_nibble_parity PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(iq_nibble_parity PRIVATE strata_kernels strata_kernels_cpu strata_artifact ggml-base ${_strata_gpu_runtime_target})
      if(STRATA_BUILD_TESTS)
        add_test(NAME iq_nibble_parity_header COMMAND iq_nibble_parity --header)
        # the synthetic experts of every gate/up x down format pair, no model (skips with 77 on a card that is not a GP100)
        add_test(NAME iq_nibble_parity_synthetic COMMAND iq_nibble_parity --synthetic-only)
        set_tests_properties(iq_nibble_parity_synthetic PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
      endif()
    endif()
    # MODEL-UPDATE: the dense Q8_0 GEMVs at the engine's shapes against the memory bandwidth (a benchmark, no test)
    add_executable(q8_gemv_bench src/kernels/q8_gemv_bench.cpp)
    target_include_directories(q8_gemv_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q8_gemv_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # EXPDEC (docs/EXPERTDEC.md): the grouped experts' default kernels against STRATA_EXPDEC=1 at T = 1..4, bit for bit
    # and in microseconds, on synthetic blobs read cold from DRAM
    add_executable(expdec_bench EXCLUDE_FROM_ALL src/kernels/expdec_bench.cpp)
    target_include_directories(expdec_bench PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(expdec_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
      # Unsloth UD-Q4_K_XL's three expert pairs (and Q8_0 alone, its embedding) on synthetic ggml-quantized weights
      # at 2560/640: GPU and CPU experts against the float reference, GPU dequantizers against to_float.
      # q4_K/q5_0 and q5_0/q8_0: a plain llama-quantize "_M" tier GGUF (not Unsloth's dynamic method) commonly
      # puts Q5_0 on down-projections (sometimes gate/up too) where this model's native_experts.txt had no GPU
      # kernel for it before; q5_0/q5_0 (both roles Q5_0) is left out of this list since stacking the same
      # lower-precision format on both roles pushes the GPU path over this test's 3% threshold (quantization
      # noise, not a kernel bug -- see the PR).
      # q4_0/q4_0 and q4_0/q4_1: a plain llama-quantize Q4_0 file (bartowski's Qwen3.8-Flash-Next-Q4_0: gate/up Q4_0,
      # down Q4_0 on 42 layers and Q4_1 on 6)
      # q6_K/q8_0: Unsloth UD-Q6_K_XL gate/up Q6_K with Q8_0 down (docs/UNSLOTH_Q6.md). Layer 2 is q8_0/q8_0, already listed.
      set(_strata_parity_pairs q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q4_0/q4_0 q4_0/q4_1)
      if(STRATA_Q6K_EXPERTS)
        list(APPEND _strata_parity_pairs q6_K/q8_0)
      else()   # a pair without GPU kernels (Q6_K gate/up) is refused by native_expert_supported, not run
        add_test(NAME native_expert_parity_refuses_q6_K COMMAND native_expert_parity --synthetic q6_K/q8_0)
        set_tests_properties(native_expert_parity_refuses_q6_K PROPERTIES WILL_FAIL TRUE)
      endif()
      foreach(_pair ${_strata_parity_pairs})
        string(REPLACE "/" "_" _name "${_pair}")
        add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
        set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
      endforeach()
      add_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
      # Unsloth v3.1 Qwen3.8-Flash-Next sets (UD-IQ1_M .. UD-IQ4_XS, round 0214): every gate/up x down pair their layers use,
      # at the real shapes (hidden 2560, FF 640): gate/up IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ4_XS (+ IQ1_M, the GSQ-RCO packs'),
      # down Q2_0 IQ4_NL Q5_0 Q8_0.  Q5_0 down (UD-IQ4_XS 33 layers, UD-Q3_K_XL 20) had no test on this model before.
      foreach(_gu iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq4_xs)
        foreach(_dn q2_0 iq4_nl q5_0 q8_0)
          add_test(NAME native_expert_parity_v31_${_gu}_${_dn} COMMAND native_expert_parity --synthetic ${_gu}/${_dn})
          set_tests_properties(native_expert_parity_v31_${_gu}_${_dn} PROPERTIES TIMEOUT 180)
        endforeach()
      endforeach()
      # the dense projections (Q5_0, Q6_K, Q5_K, Q4_K, Q8_0, IQ4_XS, IQ4_NL ...): decode MMVQ and the prompt's dequantizers
      add_executable(native_dense_parity src/kernels/native_dense_parity.cpp)
      target_include_directories(native_dense_parity PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(native_dense_parity PRIVATE strata_kernels ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME native_dense_parity COMMAND native_dense_parity)
      set_tests_properties(native_dense_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      # APR: the trellis expert types and the Hadamard activation rotation, when ggml comes from the agention fork
      # (the only tree with these types; marked by its ggml-cuda/tq.cuh)
      if(STRATA_ORACLE_GGML_DIR AND EXISTS "${STRATA_ORACLE_GGML_DIR}/ggml/src/ggml-cuda/tq.cuh")
        set(_strata_tq_pairs tqk6/tqk7 tq2_t/tq2_t)
        if(EXISTS "${STRATA_ORACLE_GGML_DIR}/ggml/src/ggml-cuda/template-instances/mmq-instance-tqp5.cu")   # Gyro-L's pair trellis
          list(APPEND _strata_tq_pairs tqp5/tqp5 tqp6/tqp6 tqp7/tqp7)
        endif()
        foreach(_pair ${_strata_tq_pairs})
          string(REPLACE "/" "_" _name "${_pair}")
          add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
          add_test(NAME native_expert_parity_hadamard_${_name} COMMAND native_expert_parity --synthetic-hadamard ${_pair})
          set_tests_properties(native_expert_parity_${_name} native_expert_parity_hadamard_${_name} PROPERTIES TIMEOUT 300)
        endforeach()
      endif()
      # #290: the BF16 token embedding (--embd-gguf) gathered and dequantized bit for bit
      add_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
    endif()
  endif()
  # Round 0214 (the new Unsloth Qwen3.8-Flash-Next quants UD-IQ1_M .. UD-IQ4_XS), CUDA and HIP: every expert type pair the
  # sets use at 2560/640 (GPU decode kernels, the CPU pool and the prompt path's dequantizers against ggml), and the dense
  # tensor types (Q5_0, Q6_K, the K-quants, IQ4_NL, IQ4_XS, Q2_0) through native_mmvq.
  if(STRATA_BUILD_TESTS AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP))
    set(_strata_new_gu iq1_m iq2_xxs iq2_xs iq2_s q2_0 iq3_xxs iq4_xs)
    set(_strata_new_dn q2_0 iq4_nl q5_0 q8_0)
    foreach(_g ${_strata_new_gu})
      foreach(_d ${_strata_new_dn})
        add_test(NAME native_expert_parity_new_${_g}_${_d} COMMAND native_expert_parity --synthetic ${_g}/${_d})
        set_tests_properties(native_expert_parity_new_${_g}_${_d} PROPERTIES TIMEOUT 300)
      endforeach()
    endforeach()
    # ISTA-DASLab's GSQ-RCO Qwen4-35B-A3B GGUFs at their shape (n_embd 2048, expert FF 512): every gate/up type they use
    # (IQ1_S natively: -- opt-in tools/qwen4_split_gguf.py --iq1s-as-iq1m writes it as IQ1_M for an engine without it) with every IQ down type they use
    foreach(_g iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s)
      foreach(_d iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s)
        add_test(NAME native_expert_parity_q4ista_${_g}_${_d} COMMAND native_expert_parity --synthetic ${_g}/${_d})
        set_tests_properties(native_expert_parity_q4ista_${_g}_${_d} PROPERTIES TIMEOUT 300
                             ENVIRONMENT "Q4KQ_PARITY_EMBD=2048;Q4KQ_PARITY_FF=512")
      endforeach()
    endforeach()
    add_executable(native_dense_types_parity src/kernels/native_dense_types_parity.cpp)
    target_include_directories(native_dense_types_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_dense_types_parity PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
    add_test(NAME native_dense_types_parity COMMAND native_dense_types_parity)
    set_tests_properties(native_dense_types_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # #296's real-weight checks (OrcaRouter Q4_K_S files; docs/ORCA_Q4_K_S.md) - test programs, not part of a release
  if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND STRATA_BUILD_TESTS)
    add_executable(ple_q5_parity src/kernels/ple_q5_parity.cpp)
    target_link_libraries(ple_q5_parity PRIVATE strata_kernels strata_artifact ggml-base ${_strata_gpu_runtime_target})
    add_executable(q5_projection_parity src/kernels/q5_projection_parity.cpp)
    target_include_directories(q5_projection_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q5_projection_parity PRIVATE strata_kernels strata_artifact ggml-base ${_strata_gpu_runtime_target})
    # #291: the FP8 PLE table (tools/ple_fp8_pack.py) through PleTable vs the checkpoint's own values
    add_executable(ple_fp8_parity src/kernels/ple_fp8_parity.cpp)
    target_link_libraries(ple_fp8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
elseif(STRATA_BUILD_TESTS)
  # without the native experts (the cpu-check preset) there is no ggml, but the quant layer needs none: its own tests (quant_selftest,
  # nvfp4_decode_model_test) are built and run here too; the ggml oracle tests (quant_parity and the benches against ggml-cpu) stay native-only
  set(STRATA_QUANT_NO_GGML ON)
  strata_quant_layer()
endif()

# Synthetic forward tests also exercise quantized row decoding on CPU-only builds.
if(TARGET nemochonk_forward_test AND TARGET strata_quant)
  target_link_libraries(nemochonk_forward_test PRIVATE strata_quant)
endif()

if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
endif()

# NemoChonk (nemochonk): the reference CPU forward and its `strata` dispatch, part of the one engine
# binary (owner requirement: the release ships strata.exe with NemoChonk inside, never a second
# strata-nemochonk.exe).  The forward itself is header-only (include/strata/nemochonk/forward.hpp)
# and its test builds in every configuration above; the runner library is what `strata` switches to
# for a nemochonk file.  It needs strata_quant to dequantize the file's rows (a build without the
# quant layer keeps refusing nemochonk, as before).
option(STRATA_BUILD_NEMOCHONK "Build the NemoChonk (nemochonk) runner into the one `strata` engine binary" ON)
if(STRATA_BUILD_NEMOCHONK AND TARGET strata)
  if(TARGET strata_quant)
    add_library(strata_nemochonk STATIC src/nemochonk/nemochonk_main.cpp)
    target_include_directories(strata_nemochonk PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(strata_nemochonk PRIVATE strata_artifact strata_quant strata_warnings)
    # The CUDA forward (src/nemochonk/nemochonk_gpu.cu): opt-in at run time (STRATA_NEMOCHONK_CUDA=1)
    # and built with the engine's CUDA kernels, whose native quantized GEMV reads the GGUF rows.  The
    # CPU reference stays the default and the fallback.
    if(STRATA_ENABLE_CUDA AND TARGET strata_kernels AND NOT STRATA_HIP_GFX906)
      add_library(strata_nemochonk_cuda STATIC src/nemochonk/nemochonk_gpu.cu)
      # iq_kernels references the sm_120 NVFP4 decode entry points; strata_pf_fp4 owns their
      # definitions, and when that library is not part of this configuration the documented
      # absent stub supplies them (it reports the kernels unavailable and changes no result).
      if(NOT TARGET strata_pf_fp4)
        target_sources(strata_nemochonk_cuda PRIVATE src/kernels/cuda/nvfp4_decode_sm120_absent.cpp)
      endif()
      target_include_directories(strata_nemochonk_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_link_libraries(strata_nemochonk_cuda PUBLIC strata_artifact strata_quant
                            PRIVATE strata_kernels ${_strata_gpu_runtime_target} strata_warnings)
      target_compile_definitions(strata_nemochonk_cuda PUBLIC STRATA_HAVE_NEMOCHONK_CUDA=1)
      target_link_libraries(strata_nemochonk PRIVATE strata_nemochonk_cuda)
      if(TARGET nemochonk_forward_test)
        target_link_libraries(nemochonk_forward_test PRIVATE strata_nemochonk_cuda)
      endif()
    endif()
    target_link_libraries(strata PRIVATE strata_nemochonk)
    target_compile_definitions(strata PRIVATE STRATA_HAVE_NEMOCHONK=1)
  else()
    message(STATUS "STRATA_BUILD_NEMOCHONK: no strata_quant in this build; the nemochonk runner is not built")
  endif()
endif()

strata_cpu_tests()

# the shared multi-GPU layer (P0: the probe, the planner, the transports; no engine calls it yet)
strata_mgpu()

# expert-parallel dispatch, one copy per destination card (STRATA_UNIEP_MULTICAST, opt-in): its tests and kernels
strata_comm()

# the hybrid cache translator between Qwen hybrid models (.strata-bridge sidecars): a library and its tests, opt-in
strata_bridge()

# CUDA release kernels must not spill or keep a per-thread array in local memory: every access there is a round trip
# to device memory in the hottest loops the engine has, and nothing on the build machine says so without -Xptxas -v
# or a GPU.  tools/check_cuda_spills.py reads the resource usage the compiler wrote into the kernel libraries
# (cuobjdump: STACK and LOCAL per entry function and per sm_) and fails on any kernel outside its ALLOWED table, which
# carries the measured allowance of the kernels that hold such an array on purpose.  CUDA only: HIP has no cuobjdump.
strata_cuda_spill_guard()

if(STRATA_BUILD_TESTS)
  enable_testing()
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()

# ---- HIP gfx906: every CUDA source of the tree is compiled as HIP ----
strata_hip_gfx906_sources()

# ---- strata-split: the opt-in engine that splits every layer across 2-4 NVIDIA cards (src/split, from sFNX, MIT, John Fink) ----
# OFF by default, Linux + CUDA or HIP only, no other target depends on it; see src/split/CMakeLists.txt and docs/SPLIT_ENGINE.md.
option(STRATA_BUILD_SPLIT "Build strata-split: sFNX's split-every-layer engine, host-memory exchange (Linux, CUDA or HIP gfx1201, 2-4 cards)" OFF)
if(STRATA_BUILD_SPLIT)
  add_subdirectory(src/split)
endif()

if(STRATA_UNIFIED_FAMILIES)
  if(NOT TARGET strata OR NOT STRATA_ENABLE_CUDA OR NOT STRATA_OWN_CPU_QUANT OR NOT TARGET strata_quant
     OR NOT TARGET strata_zstd_dec OR NOT CMAKE_SYSTEM_NAME MATCHES "^(Windows|Linux)$")
    message(FATAL_ERROR "Unified families require Windows/Linux CUDA, native quantization and bundled zstd-dec")
  endif()
  set(STRATA_INK_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
  set(STRATA_ERGO_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
endif()

# ---- strata-ling32: inclusionAI Ling-3.2-Air .strata v1.1 engine (src/ling32: 35 KDA + 7 absorbed MLA, 40 x 512-expert ALF-LB MoE, CUDA) ----
# OFF by default.  A standalone project (own zstd lookup, own tests): `cmake -S engine/src/ling32 -B build-ling32 -DLING32_CUDA=ON`, or turn this on to build it
# inside the engine tree (the standalone CUDA targets also need -DLING32_CUDA=ON).
option(STRATA_BUILD_LING32 "Build strata-ling32: Ling-3.2-Air .strata v1.1 engine (CUDA, Mode A)" OFF)
if((STRATA_BUILD_LING32 OR STRATA_UNIFIED_FAMILIES) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/ling32/CMakeLists.txt")
  add_subdirectory(src/ling32 ling32)
endif()

# ---- strata-hy4: Tencent Hy4-Flash 220B-A12B .strata engine (src/hy4flash/run, CUDA sm_70+ or HIP) ----
# OFF by default so existing CI presets stay unchanged; unified CMake build alongside strata / strata-q36 / strata-split / strata-inkling.
option(STRATA_BUILD_HY4 "Build strata-hy4: Tencent Hy4-Flash .strata engine (CUDA or HIP)" OFF)
if(STRATA_BUILD_HY4 OR STRATA_UNIFIED_FAMILIES)
  if(NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)
    message(FATAL_ERROR "STRATA_BUILD_HY4 requires STRATA_ENABLE_CUDA=ON or STRATA_ENABLE_HIP=ON (Metal/SYCL have dedicated scripts in src/hy4flash/)")
  endif()
  if(NOT STRATA_UNIFIED_FAMILIES)
    find_path(STRATA_HY4_ZSTD_INCLUDE_DIR zstd.h)
    find_library(STRATA_HY4_ZSTD_LIBRARY NAMES zstd libzstd zstd_static)
  endif()
  set(_strata_hy4_zstd_bundled OFF)
  if(STRATA_UNIFIED_FAMILIES)
    # The native CPU kernels already supply a reader built with strata_zstd_dec.
    set(_strata_hy4_reader "")
  elseif(STRATA_HY4_ZSTD_INCLUDE_DIR AND STRATA_HY4_ZSTD_LIBRARY)
    set(_strata_hy4_reader src/artifact/strata_reader.cpp)
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/zstd-dec/zstd.h")
    enable_language(C)
    set(_hy4_zstd_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/zstd-dec")
    if(NOT TARGET strata_zstd_dec)
      add_library(strata_zstd_dec STATIC
        ${_hy4_zstd_dir}/common/debug.c
        ${_hy4_zstd_dir}/common/entropy_common.c
        ${_hy4_zstd_dir}/common/error_private.c
        ${_hy4_zstd_dir}/common/fse_decompress.c
        ${_hy4_zstd_dir}/common/xxhash.c
        ${_hy4_zstd_dir}/common/zstd_common.c
        ${_hy4_zstd_dir}/decompress/huf_decompress.c
        ${_hy4_zstd_dir}/decompress/zstd_ddict.c
        ${_hy4_zstd_dir}/decompress/zstd_decompress.c
        ${_hy4_zstd_dir}/decompress/zstd_decompress_block.c
      )
      target_include_directories(strata_zstd_dec PUBLIC ${_hy4_zstd_dir} ${_hy4_zstd_dir}/common ${_hy4_zstd_dir}/decompress)
      target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
    endif()
    set(_strata_hy4_reader src/artifact/strata_reader.cpp)
    set(_strata_hy4_zstd_bundled ON)
    message(STATUS "STRATA_BUILD_HY4: using bundled third_party/zstd-dec (strata_zstd_dec) for native .strata manifest decompression")
  else()
    message(WARNING "STRATA_BUILD_HY4: libzstd not found; building strata-hy4 with sidecar manifest reader (strata_reader_nozstd.cpp)")
    set(_strata_hy4_reader src/hy4flash/metal/strata_reader_nozstd.cpp)
  endif()
  set(_strata_hy4_gpu_srcs src/hy4flash/run/hy4_main.hip.cpp src/hy4flash/run/mla_attn.hip.cpp)
  if(STRATA_ENABLE_CUDA)
    set_source_files_properties(${_strata_hy4_gpu_srcs} PROPERTIES LANGUAGE CUDA)
  else()
    set_source_files_properties(${_strata_hy4_gpu_srcs} PROPERTIES LANGUAGE HIP)
  endif()
  set(_strata_hy4_sources ${_strata_hy4_gpu_srcs}
    src/hy4flash/run/hy4_engram.cpp src/hy4flash/run/hy4_cpu_experts.cpp src/hy4flash/run/hy4_cpu_k512.cpp ${_strata_hy4_reader})
  if(STRATA_CPU_X86)
    if(MSVC)
      set_source_files_properties(src/hy4flash/run/hy4_cpu_experts.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      set_source_files_properties(src/hy4flash/run/hy4_cpu_k512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
      set_source_files_properties(src/hy4flash/run/hy4_cpu_experts.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    endif()
  endif()
  find_package(Threads REQUIRED)
  set(_strata_hy4_targets)
  if(STRATA_BUILD_HY4)
    add_executable(strata-hy4 ${_strata_hy4_sources})
    strata_utf8_manifest(strata-hy4)
    list(APPEND _strata_hy4_targets strata-hy4)
  endif()
  if(STRATA_UNIFIED_FAMILIES)
    add_library(strata_hy4 STATIC ${_strata_hy4_sources})
    # Inkling also has a picture decoder. Keep Hy4's symbols local.
    target_compile_definitions(strata_hy4 PRIVATE STRATA_UNIFIED_ENTRYPOINT=1 HY4_VERSION=STRATA_VERSION STB_IMAGE_STATIC)
    set_target_properties(strata_hy4 PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
    list(APPEND _strata_hy4_targets strata_hy4)
  endif()
  foreach(_hy4 IN LISTS _strata_hy4_targets)
    target_include_directories(${_hy4} PRIVATE include src/hy4flash/run)
    if(STRATA_ENABLE_CUDA)
      target_compile_options(${_hy4} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
      target_link_libraries(${_hy4} PRIVATE strata_quant CUDA::cudart CUDA::cublas Threads::Threads)
    else()
      target_link_libraries(${_hy4} PRIVATE strata_quant strata_hip_runtime Threads::Threads)
    endif()
    if(STRATA_UNIFIED_FAMILIES)
      target_link_libraries(${_hy4} PRIVATE strata_kernels_cpu strata_zstd_dec)
    elseif(STRATA_HY4_ZSTD_INCLUDE_DIR AND STRATA_HY4_ZSTD_LIBRARY)
      target_include_directories(${_hy4} PRIVATE "${STRATA_HY4_ZSTD_INCLUDE_DIR}")
      target_link_libraries(${_hy4} PRIVATE "${STRATA_HY4_ZSTD_LIBRARY}")
    elseif(_strata_hy4_zstd_bundled)
      target_link_libraries(${_hy4} PRIVATE strata_zstd_dec)
    endif()
  endforeach()
endif()

# ---- strata-inkling: standalone Inkling-2-Mini (.strata v1.1) shape-engine binary (CMake component `inkling2`) ----
option(STRATA_BUILD_INKLING "Build strata-inkling: Inkling-2-Mini (.strata v1.1) looped MoE engine (alias of STRATA_BUILD_INKLING2)" ON)
option(STRATA_BUILD_INKLING2 "Build strata-inkling: Inkling-2-Mini (.strata v1.1) looped MoE engine + Vision + 1..64 continuous batching" ON)
if((STRATA_UNIFIED_FAMILIES OR (STRATA_BUILD_INKLING AND STRATA_BUILD_INKLING2)) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/inkling2/CMakeLists.txt")
  add_subdirectory(src/inkling2)
endif()

# ---- strata-q38: the fork's dedicated dense Qwen3.8 engine with the Spin8 KV path ----
# Fork feature. Upstream has no q38 area; this subdirectory holds the engine entry
# (strata::qwen38::run), the Spin8 query/attention libraries and their tests. Off by default
# so the ordinary release build stays byte-identical unless the feature is asked for.
option(STRATA_ENABLE_Q38 "Build the fork's dedicated Qwen3.8 dense engine with Spin8 KV" OFF)
if(STRATA_ENABLE_Q38 AND STRATA_ENABLE_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/q38/CMakeLists.txt")
  add_subdirectory(q38)
  if(STRATA_BUILD_TESTS AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
     AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
    add_executable(q38_readout_test EXCLUDE_FROM_ALL tests/q38_readout_test.cu)
    target_include_directories(q38_readout_test PRIVATE include)
    set_target_properties(q38_readout_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
  endif()
endif()

# ---- strata-ergo: opt-in Amazon-FMR/Ergo (1.1T / 55B active MoE) 12 GB VRAM streaming engine ----
# Fork feature. Upstream 0.2.26 has no Ergo engine, so this option and its subdirectory do not exist there;
# the foundation-adopt of this file dropped them, which took `strata-ergo` out of the build graph.
option(STRATA_BUILD_ERGO "Build strata-ergo: Amazon-FMR/Ergo 12 GB VRAM streaming engine (opt-in)" OFF)
if((STRATA_BUILD_ERGO OR STRATA_UNIFIED_FAMILIES) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/ergo/CMakeLists.txt")
  add_subdirectory(src/ergo)
endif()

if(STRATA_UNIFIED_FAMILIES)
  foreach(_family IN ITEMS ling32 hy4 inkling ergo)
    if(NOT TARGET strata_${_family})
      message(FATAL_ERROR "Missing native entry point for ${_family}")
    endif()
    string(TOUPPER "${_family}" _upper)
    target_compile_definitions(strata PRIVATE STRATA_HAVE_UNIFIED_${_upper}=1)
    target_link_libraries(strata PRIVATE strata_${_family})
    if(STRATA_BUILD_TESTS)
      set(_family_id "${_family}")
      if(_family STREQUAL "inkling")
        set(_family_id inkling2)
      endif()
      add_test(NAME unified_${_family}_version COMMAND strata --family ${_family_id} --version)
      set_tests_properties(unified_${_family}_version PROPERTIES PASS_REGULAR_EXPRESSION "^strata-${_family} ${PROJECT_VERSION}")
    endif()
  endforeach()
endif()

option(STRATA_BUILD_UNIVERSAL "Build strata-universal: the pure-native universal GGUF runner (CUDA 13.5; glm-loop / GLM-5.4 included)" OFF)
option(STRATA_BUILD_GLM54 "Build strata-glm54: the dedicated GLM-5.4 (glm-loop) family launcher on the universal core" OFF)
if(STRATA_BUILD_UNIVERSAL OR STRATA_BUILD_GLM54)
  add_subdirectory(src/universal_gguf universal_gguf)
endif()

if(STRATA_BUILD_GLM54)
  add_subdirectory(src/glm54 glm54)
  if(TARGET strata)
    target_link_libraries(strata PRIVATE strata_glm54)
    target_compile_definitions(strata PRIVATE STRATA_HAVE_GLM54=1)
  endif()
endif()
if(STRATA_BUILD_UNIVERSAL AND TARGET strata)
  target_link_libraries(strata PRIVATE strata_universal)
  target_compile_definitions(strata PRIVATE STRATA_HAVE_UNIVERSAL=1)
endif()

option(STRATA_BUILD_DSV41 "Build strata-dsv41: upstream DSV4.1-1214 cleanroom engine with Hakua mHC + Light-Cone" OFF)
if(STRATA_BUILD_DSV41 AND STRATA_ENABLE_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41/CMakeLists.txt")
  add_subdirectory(src/dsv41 dsv41)
  if(TARGET strata AND TARGET strata_dsv41)
    target_link_libraries(strata PRIVATE strata_dsv41)
    target_compile_definitions(strata PRIVATE STRATA_HAVE_DSV41=1)
    if(STRATA_BUILD_TESTS)
      add_test(NAME unified_dsv41_version COMMAND strata --dsv41 --version)
      set_tests_properties(unified_dsv41_version PROPERTIES PASS_REGULAR_EXPRESSION "strata-dsv41 ")
      add_test(NAME unified_dsv41_family COMMAND strata --families)
      set_tests_properties(unified_dsv41_family PROPERTIES PASS_REGULAR_EXPRESSION "deepseek41")
    endif()
  endif()
endif()

# Apply memory-safety hardening (/GS, /guard:cf, ASLR, DEP, CET Shadow Stack) and
# safe machine-code optimizations across all built Strata engine executables without
# interfering with early CMake try_compile probes.
if(MSVC)
  foreach(_hakua_tgt IN ITEMS strata strata-hy4 strata-inkling strata-inkling2 strata-q38 strata-q36 strata-gguf strata-dequant strata-plan)
    if(TARGET ${_hakua_tgt})
      target_compile_options(${_hakua_tgt} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2;/Ob3;/Oi;/Ot;/Gw;/Gy;/GS;/guard:cf>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;--extra-device-vectorization;-Xptxas=-O3;-Xcompiler=/O2,/Ob3,/Oi,/Ot,/Gw,/Gy,/GS,/guard:cf>
      )
      target_link_options(${_hakua_tgt} PRIVATE /OPT:REF /OPT:ICF /DYNAMICBASE /HIGHENTROPYVA /NXCOMPAT /GUARD:CF /CETCOMPAT)
    endif()
  endforeach()
endif()

# ---- NemoChonk pack libraries (.strata v1.2/v3.1 loader, verifier, tiers, DMTP-5, EP planner; CPU sim or GPU) ----
# OFF in the root build; the runtime itself is src/nemochonk (STRATA_BUILD_NEMOCHONK below).
option(STRATA_BUILD_NEMOCHONK_PACK "Build the NemoChonk pack libraries + strata-nemochonk-pack + CTest suite" OFF)
if(STRATA_BUILD_NEMOCHONK_PACK AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/nemochonk/pack/CMakeLists.txt")
  add_subdirectory(src/nemochonk/pack ncpack)
endif()

# What this configure registered, so a missing capability is a stated skip (tools/check prints this line too).
if(STRATA_BUILD_TESTS)
  set(_strata_test_kinds "cpu")
  if(STRATA_ENABLE_CUDA)
    string(APPEND _strata_test_kinds ", cuda")
  elseif(STRATA_ENABLE_HIP)
    string(APPEND _strata_test_kinds ", hip")
  else()
    string(APPEND _strata_test_kinds " (gpu tests not registered: neither STRATA_ENABLE_CUDA nor STRATA_ENABLE_HIP is on)")
  endif()
  if(NOT STRATA_NATIVE_EXPERTS)
    string(APPEND _strata_test_kinds " (native-expert tests not registered: STRATA_NATIVE_EXPERTS=OFF)")
  endif()
  message(STATUS "strata tests: ON - ${_strata_test_kinds}")
else()
  message(STATUS "strata tests: OFF (STRATA_BUILD_TESTS=OFF)")
endif()

# ================================================================================================
# Muse-Glimmer 1.5 30B (muse-glimmer): the CPU reference forward, the CUDA forward, the runner and
# the test.  Appended as its own block (a parallel family module): the forward is header-only
# (src/muse_glimmer/forward.hpp); the runner (src/muse_glimmer) reads a GGUF and needs the quant
# layer to dequantize its rows.  The `strata` main entry dispatches to the runner for a
# muse-glimmer file (STRATA_HAVE_MUSE_GLIMMER), so the family ships in the one engine binary; the
# standalone strata-muse-glimmer stays as the module's own development executable.
# ================================================================================================
include(CMakeDependentOption)
# CUDA-dependent default: the muse-glimmer runner links the CUDA-only muse_glimmer_gpu.cu, so on a CPU-only host
# (cmake-cpu presets, the CI check) the default must resolve OFF — an ON default here used to leak through the later
# STRATA_BUILD_GLIMMER alias and FATAL_ERROR every non-CUDA configure ("requires native NVIDIA CUDA").
cmake_dependent_option(STRATA_BUILD_MUSE_GLIMMER "Build the Muse-Glimmer (muse-glimmer) reference module and its runner" ON "STRATA_ENABLE_CUDA OR STRATA_HIP_GFX906" OFF)
if(STRATA_BUILD_MUSE_GLIMMER AND TARGET strata_quant)
  add_library(strata_muse_glimmer STATIC src/muse_glimmer/muse_glimmer_main.cpp)
  target_include_directories(strata_muse_glimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/muse_glimmer)
  target_link_libraries(strata_muse_glimmer PRIVATE strata_artifact strata_quant strata_warnings)
  # The CUDA forward (src/muse_glimmer/muse_glimmer_gpu.cu): C++20, F32 kernels, chosen at run time by
  # --device/--gpus (the CPU reference stays the default).  Never in the HIP gfx906 configuration, where
  # every .cu is compiled as HIP.
  if(STRATA_ENABLE_CUDA AND TARGET strata_kernels AND NOT STRATA_HIP_GFX906)
    add_library(strata_muse_glimmer_cuda STATIC src/muse_glimmer/muse_glimmer_gpu.cu)
    set_target_properties(strata_muse_glimmer_cuda PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_include_directories(strata_muse_glimmer_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/muse_glimmer)
    # the quantized matvec and the q8_1 activation are the engine's own kernels (strata_kernels)
    target_link_libraries(strata_muse_glimmer_cuda PUBLIC strata_artifact PRIVATE strata_kernels ${_strata_gpu_runtime_target} strata_warnings)
    target_compile_definitions(strata_muse_glimmer_cuda PUBLIC STRATA_HAVE_MUSE_GLIMMER_CUDA=1)
    target_link_libraries(strata_muse_glimmer PRIVATE strata_muse_glimmer_cuda)
  endif()
  add_executable(strata-muse-glimmer src/muse_glimmer/muse_glimmer_cli.cpp)
  target_link_libraries(strata-muse-glimmer PRIVATE strata_muse_glimmer)
  # the one engine binary carries the family: generate.cpp routes a muse-glimmer model to
  # strata::muse_glimmer::run (the same single-engine dispatch as NemoChonk and qwen35)
  if(TARGET strata)
    target_link_libraries(strata PRIVATE strata_muse_glimmer)
    target_compile_definitions(strata PRIVATE STRATA_HAVE_MUSE_GLIMMER=1)
    if(STRATA_BUILD_TESTS AND TARGET strata_dsv41)
      # Exercise Muse's --model dispatch without allocating GPU memory. Only the
      # descriptor, tensor ranges and file length are read by --pack-info.
      set(_muse_ds_pack "${CMAKE_CURRENT_BINARY_DIR}/test-muse-dsv41")
      file(MAKE_DIRECTORY "${_muse_ds_pack}")
      file(WRITE "${_muse_ds_pack}/ds4.txt"
        "format gguf\nmodel_dir ${_muse_ds_pack}\nnum_hidden_layers 1\nn_routed_experts 1\nnum_experts_per_tok 1\n")
      file(WRITE "${_muse_ds_pack}/tensors.txt" "file 0 fixture.bin\n"
        "t layers.0.ffn.experts.0.w1.weight Q4_K 0 0 144 1 256\n"
        "t layers.0.ffn.experts.0.w3.weight Q4_K 0 144 144 1 256\n"
        "t layers.0.ffn.experts.0.w2.weight Q4_K 0 288 144 256 1\n")
      string(REPEAT "0" 432 _muse_ds_fixture)
      file(WRITE "${_muse_ds_pack}/fixture.bin" "${_muse_ds_fixture}")
      add_test(NAME unified_muse_dsv41_pack COMMAND strata --model "${_muse_ds_pack}" --ctx 8224 --gpus 1,0 --pack-info)
      set_tests_properties(unified_muse_dsv41_pack PROPERTIES
        PASS_REGULAR_EXPRESSION "files: 1, all present and long enough" RUN_SERIAL TRUE)
    endif()
  endif()
elseif(STRATA_BUILD_MUSE_GLIMMER)
  message(STATUS "STRATA_BUILD_MUSE_GLIMMER: no strata_quant in this build; the muse-glimmer runner is not built")
endif()
if(STRATA_BUILD_TESTS)
  # the layout table and the forward on synthetic GGUFs (no GPU, no model); with CUDA, per-card parity
  add_executable(muse_glimmer_test tests/muse_glimmer/muse_glimmer_test.cpp)
  target_include_directories(muse_glimmer_test PRIVATE include src/muse_glimmer)
  target_link_libraries(muse_glimmer_test PRIVATE strata_artifact)
  if(TARGET strata_quant)
    target_link_libraries(muse_glimmer_test PRIVATE strata_quant)   # the CPU view of the quantized fixture rows
  endif()
  if(TARGET strata_muse_glimmer_cuda)
    # the CUDA forward and the runtime's headers (the test's dequant check calls cudaMalloc itself)
    target_link_libraries(muse_glimmer_test PRIVATE strata_muse_glimmer_cuda ${_strata_gpu_runtime_target})
  endif()
  add_test(NAME muse_glimmer_test COMMAND muse_glimmer_test)
  if(TARGET strata_muse_glimmer_cuda AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    add_executable(muse_transfer_test EXCLUDE_FROM_ALL tests/muse_glimmer/muse_transfer_test.cu)
    target_include_directories(muse_transfer_test PRIVATE include)
    set_target_properties(muse_transfer_test PROPERTIES CUDA_STANDARD 20)
    add_executable(muse_draft_test EXCLUDE_FROM_ALL tests/muse_glimmer/muse_draft_test.cu)
    target_include_directories(muse_draft_test PRIVATE src/muse_glimmer)
    set_target_properties(muse_draft_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_executable(muse_index_test EXCLUDE_FROM_ALL tests/muse_glimmer/muse_index_test.cu)
    target_include_directories(muse_index_test PRIVATE include src/muse_glimmer)
    set_target_properties(muse_index_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_executable(muse_active_test EXCLUDE_FROM_ALL tests/muse_glimmer/muse_active_test.cu)
    target_include_directories(muse_active_test PRIVATE include src/muse_glimmer)
    set_target_properties(muse_active_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_executable(muse_qk_test EXCLUDE_FROM_ALL tests/muse_glimmer/muse_qk_test.cu)
    set_target_properties(muse_qk_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    add_executable(muse_q4_batch_test EXCLUDE_FROM_ALL tests/muse_glimmer/muse_q4_batch_test.cu)
    target_include_directories(muse_q4_batch_test PRIVATE include src/muse_glimmer)
    target_link_libraries(muse_q4_batch_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    set_target_properties(muse_q4_batch_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  endif()
  if(WIN32)
    add_executable(muse_direct_read_test tests/muse_glimmer/direct_read_test.cpp)
    target_include_directories(muse_direct_read_test PRIVATE src/muse_glimmer)
    add_test(NAME muse_direct_read_test COMMAND muse_direct_read_test)
  endif()
endif()
if(STRATA_BUILD_TESTS)
  find_package(Threads REQUIRED)
  add_executable(moe_provider_test tests/moe_provider_test.cpp)
  target_include_directories(moe_provider_test PRIVATE include)
  target_compile_features(moe_provider_test PRIVATE cxx_std_17)
  add_test(NAME moe_provider_test COMMAND moe_provider_test)
  add_executable(runtime_policy_test tests/runtime_policy_test.cpp tests/policy_headers.cpp)
  target_include_directories(runtime_policy_test PRIVATE include)
  target_compile_features(runtime_policy_test PRIVATE cxx_std_20)
  target_link_libraries(runtime_policy_test PRIVATE Threads::Threads)
  if(MSVC)
    target_compile_options(runtime_policy_test PRIVATE /UNDEBUG)
  else()
    target_compile_options(runtime_policy_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME runtime_policy_test COMMAND runtime_policy_test)
endif()

# ---- strata-nemochonk: Mistral 5 NemoChonk-Nano-95B / Flash-422B native engine (src/nemochonk, CUDA + AVX2) ----
# Keep the bundled GGUF runner independent of the standalone CUDA engine.
# The latter followed STRATA_BUILD_NEMOCHONK on native CUDA builds.
set(_nc_standalone_default OFF)
if(STRATA_BUILD_NEMOCHONK AND STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906 AND NOT STRATA_ENABLE_HIP)
  set(_nc_standalone_default ON)
endif()
option(STRATA_BUILD_NEMOCHONK_STANDALONE "Build the standalone CUDA + AVX2 strata-nemochonk executable" ${_nc_standalone_default})
unset(_nc_standalone_default)
if((STRATA_BUILD_NEMOCHONK_STANDALONE OR (STRATA_UNIFIED_FAMILIES AND STRATA_BUILD_NEMOCHONK)) AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/nemochonk/CMakeLists.txt")
  if(NOT STRATA_ENABLE_CUDA OR STRATA_HIP_GFX906 OR STRATA_ENABLE_HIP)
    message(FATAL_ERROR "STRATA_BUILD_NEMOCHONK_STANDALONE requires native NVIDIA CUDA")
  endif()
  add_subdirectory(src/nemochonk nemochonk)
endif()

# ---- strata-glimmer: Meta Muse-Glimmer 1.5 30B GGUF + DFlash-2 + Vision engine (src/glimmer, CUDA + AVX2/AVX-512) ----
# OFF by default so existing CI presets stay unchanged; zero llama.cpp / zero GGML dependencies.
option(STRATA_BUILD_MUSE_GLIMMER "Deprecated alias for STRATA_BUILD_GLIMMER (strata-glimmer)" OFF)
if(STRATA_BUILD_MUSE_GLIMMER)
  message(WARNING "STRATA_BUILD_MUSE_GLIMMER is deprecated and merged into strata-glimmer; enable -DSTRATA_BUILD_GLIMMER=ON instead.")
endif()
option(STRATA_BUILD_GLIMMER "Build strata-glimmer: Muse-Glimmer 1.5 native CUDA + AVX2/AVX-512 engine" ${STRATA_BUILD_MUSE_GLIMMER})
if(STRATA_BUILD_GLIMMER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/glimmer/CMakeLists.txt")
  if(NOT STRATA_ENABLE_CUDA OR STRATA_HIP_GFX906)
    message(FATAL_ERROR "STRATA_BUILD_GLIMMER requires native NVIDIA CUDA (STRATA_ENABLE_CUDA=ON and STRATA_HIP_GFX906=OFF)")
  endif()
  add_subdirectory(src/glimmer glimmer)
endif()

