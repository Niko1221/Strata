# strata-q4-lite: the Qwen4-35B-A3B (.strata v1.1, Compact / Balanced / Ultra) CUDA engine.  Standalone like src/ling32:
#
#   cmake -S engine/src/q4lite -B build-q4lite -DQ4LITE_CUDA_ARCH="86" [-G Ninja]
#   cmake --build build-q4lite -j
#
# Compiles Ling's generic S_K kernels (src/ling32, not edited) and the Flash-Next kernels at the q4_lite geometry into its own target; the shape
# component is `strata-q4-lite`.  strata-engine and strata-ling32 are not touched.
cmake_minimum_required(VERSION 3.24)
project(strata_q4lite LANGUAGES C CXX)

get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# the model shape the shared kernels are compiled for: q4_lite (include/strata/core/geometries/q4_lite.hpp)
set(STRATA_GEOMETRY "q4_lite" CACHE STRING "")
include(${engine_root}/cmake/strata_geometry.cmake)

# The ONE version: engine/CMakeLists.txt (like Ling)
set(Q4LITE_VERSION "" CACHE STRING "override of the engine version (empty: read engine/CMakeLists.txt)")
if(NOT Q4LITE_VERSION)
  file(READ "${engine_root}/CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(Q4LITE_VERSION "${CMAKE_MATCH_1}")
endif()
message(STATUS "strata-q4-lite version ${Q4LITE_VERSION}")

set(Q4LITE_CUDA_ARCH "86" CACHE STRING "CUDA architectures (semicolon list)")
option(Q4LITE_HIP "Build for AMD (HIP, wave32 RDNA2 / RDNA3 / RDNA4) instead of CUDA" OFF)
option(Q4LITE_BW_Q4 "NVIDIA multi-gen Engine B paths (STRATA_NV_Q4 / STRATA_BW_Q4, sm_70..sm_120a): OFF = the switch is ignored and every card runs the stock path (q4_bw.hpp)" OFF)
set(Q4LITE_HIP_ARCH "gfx1201" CACHE STRING "HIP architectures (semicolon list)")
if(Q4LITE_HIP)
  set(CMAKE_HIP_ARCHITECTURES ${Q4LITE_HIP_ARCH})   # before the first target
endif()
option(Q4LITE_VENDORED_ZSTD "Link the bundled zstd decoder even when the system has libzstd (release packages)" OFF)
find_package(Threads REQUIRED)

# --- zstd (the reader only decompresses) ---
find_library(ZSTD_LIBRARY NAMES zstd libzstd zstd_static)
find_path(ZSTD_INCLUDE_DIR zstd.h)
if(NOT Q4LITE_VENDORED_ZSTD AND ZSTD_LIBRARY AND ZSTD_INCLUDE_DIR)
  set(_zstd_link "${ZSTD_LIBRARY}")
  set(_zstd_inc "${ZSTD_INCLUDE_DIR}")
else()
  set(_zd "${engine_root}/third_party/zstd-dec")
  add_library(strata_zstd_dec STATIC
    ${_zd}/common/debug.c ${_zd}/common/entropy_common.c ${_zd}/common/error_private.c ${_zd}/common/fse_decompress.c
    ${_zd}/common/xxhash.c ${_zd}/common/zstd_common.c ${_zd}/decompress/huf_decompress.c ${_zd}/decompress/zstd_ddict.c
    ${_zd}/decompress/zstd_decompress.c ${_zd}/decompress/zstd_decompress_block.c)
  target_include_directories(strata_zstd_dec PUBLIC ${_zd} ${_zd}/common ${_zd}/decompress)
  target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
  set(_zstd_link strata_zstd_dec)
  set(_zstd_inc "")
endif()

# gguf_reader.cpp is the `strata-gguf` CLI's main(): here it only supplies the header-only reader's out-of-line symbols.  Without this define the linker pulls the object out of the archive
# for any weak std::string symbol it happens to define and the executable gets a second main().
set_source_files_properties(${engine_root}/src/artifact/gguf_reader.cpp PROPERTIES COMPILE_DEFINITIONS STRATA_GGUF_MAIN_DISABLED)

option(Q4LITE_RDNA23_AVX512 "Build AVX-512 hybrid MoE worker for STRATA_RDNA23" ON)

# --- the CPU core: container reader, S_K codecs, manifest, PLE hash and table reader ---
add_library(q4lite_core STATIC
  ${engine_root}/src/artifact/strata_reader.cpp
  ${engine_root}/src/artifact/gguf_reader.cpp
  ${engine_root}/src/artifact/dequant.cpp
  ${engine_root}/src/platform/direct_file.cpp
  ${engine_root}/src/platform/memory.cpp
  ${engine_root}/src/kernels/ngram.cpp
  ${engine_root}/src/ngram/ple_reader.cpp
  ${engine_root}/src/ling32/ling32_vision.cpp
  q4_file.cpp
  q4_ple.cpp
  q4_moe_cpu.cpp
  q4_moe_cpu_rdna23.cpp
  q4_tier.cpp q4_draft.cpp
  ${engine_root}/src/spec/suffix_drafter.cpp)
target_include_directories(q4lite_core PUBLIC ${engine_root}/include ${_zstd_inc})
target_link_libraries(q4lite_core PUBLIC ${_zstd_link} Threads::Threads)
set(STRATA_ISA_FLOOR "" CACHE STRING "experimental older-CPU build: empty (AVX2 release), avx, or none")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
  set_source_files_properties(q4_moe_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")   # (04bc7e159: the SpecMoEOff pool stays bit-exact; kept under the V100 ISA-floor block)
  if(STRATA_ISA_FLOOR)
    # Runtime dispatch keeps AVX2/FMA instructions behind caps().avx2; the base tier runs on Sandy Bridge (AVX, no AVX2).
    target_sources(q4lite_core PRIVATE ${engine_root}/src/quant/sk_dispatch.cpp ${engine_root}/src/quant/isa.cpp
                                       ${engine_root}/src/quant/sk_codecs_base.cpp ${engine_root}/src/quant/x86/sk_codecs_avx2.cpp
                                       ${engine_root}/src/quant/x86/sk_codecs_avx512.cpp)
    target_compile_definitions(q4lite_core PRIVATE STRATA_SK_X86_TIERS=1)
    set_source_files_properties(${engine_root}/src/quant/sk_codecs_base.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
    set_source_files_properties(${engine_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(${engine_root}/src/quant/x86/sk_codecs_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  else()
    target_sources(q4lite_core PRIVATE ${engine_root}/src/quant/sk_codecs.cpp)
    set_source_files_properties(${engine_root}/src/quant/sk_codecs.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  endif()
  if(Q4LITE_RDNA23_AVX512)
    # #795: only the kernel file gets the AVX-512 flags (no STL, no shared inline code in it); the pool, the CPU check and the self-test
    # (q4_moe_cpu_rdna23.cpp, q4_moe_cpu.cpp) stay on the baseline ISA, because every q4lite build reaches them, CUDA included.
    target_sources(q4lite_core PRIVATE q4_moe_cpu_rdna23_avx512.cpp)
    set_source_files_properties(q4_moe_cpu_rdna23_avx512.cpp PROPERTIES
      COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-mfma;-mf16c;-ffp-contract=off"
      COMPILE_DEFINITIONS "Q4LITE_HAVE_RDNA23_AVX512=1")
    set_source_files_properties(q4_moe_cpu_rdna23.cpp q4_moe_cpu.cpp PROPERTIES COMPILE_DEFINITIONS "Q4LITE_HAVE_RDNA23_AVX512=1")
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND MSVC)
  # cl.exe / clang-cl / icx: no target attribute, so the SpecMoEOff++ pool's AVX2 kernels are their own file (/arch:AVX2) and the AVX-512
  # kernels the same file as above (/arch:AVX512).  The pool and the CPU checks (cpuid) stay on the baseline ISA (#795).  Contraction off
  # on all of them (clang-cl / icx: /fp:precise alone allows it), so every tier is the scalar expert bit for bit.
  if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
    set(_q4_fp "/fp:precise;/clang:-ffp-contract=off")
    set(_q4_avx512_defs "Q4LITE_HAVE_RDNA23_AVX512=1")
  else()
    set(_q4_fp "/fp:precise")
    set(_q4_avx512_defs "Q4LITE_HAVE_RDNA23_AVX512=1;__restrict__=__restrict")   # (cl.exe: that file spells restrict the GCC way)
  endif()
  target_sources(q4lite_core PRIVATE q4_moe_cpu_avx2.cpp)
  set_source_files_properties(q4_moe_cpu_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;${_q4_fp}")
  set_source_files_properties(q4_moe_cpu.cpp q4_moe_cpu_rdna23.cpp PROPERTIES COMPILE_OPTIONS "${_q4_fp}")
  set_property(SOURCE q4_moe_cpu.cpp APPEND PROPERTY COMPILE_DEFINITIONS Q4LITE_HAVE_SPEC_AVX2_TU=1)
  if(Q4LITE_RDNA23_AVX512)
    target_sources(q4lite_core PRIVATE q4_moe_cpu_rdna23_avx512.cpp)
    set_source_files_properties(q4_moe_cpu_rdna23_avx512.cpp PROPERTIES
      COMPILE_OPTIONS "/arch:AVX512;${_q4_fp}" COMPILE_DEFINITIONS "${_q4_avx512_defs}")
    set_property(SOURCE q4_moe_cpu_rdna23.cpp q4_moe_cpu.cpp APPEND PROPERTY COMPILE_DEFINITIONS Q4LITE_HAVE_RDNA23_AVX512=1)
  endif()
endif()

# --- the GPU part ---
set(_ling ${engine_root}/src/ling32)
if(Q4LITE_HIP)
  # AMD wave32 RDNA (gfx1030 .. gfx1201): the same sources through the hip_compat shim, as src/ling32 does (LING32_HIP)
  set(CMAKE_HIP_STANDARD 17)
  enable_language(HIP)
  find_package(hip CONFIG REQUIRED)
  set(_hc "${engine_root}/include/strata/hip_compat")
  file(GLOB _q4_cu_files CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cu" "${_ling}/*.cu")
  set_source_files_properties(${_q4_cu_files} ${engine_root}/src/kernels/cuda/mla_latent_attn.cu ${engine_root}/src/kernels/cuda/dflash2.cu PROPERTIES LANGUAGE HIP)
  add_library(q4lite_hip_rt INTERFACE)
  target_include_directories(q4lite_hip_rt BEFORE INTERFACE "${_hc}" "${engine_root}/include")
  target_compile_definitions(q4lite_hip_rt INTERFACE STRATA_USE_HIP=1 STRATA_WMMA_GFX11=1)
  file(TO_CMAKE_PATH "${_hc}/cuda_runtime.h" _hc_force)
  file(TO_CMAKE_PATH "${_hc}/cuda_fp16.h" _hc_force_fp16)
  target_compile_options(q4lite_hip_rt INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:-include>" "$<$<COMPILE_LANGUAGE:CXX>:${_hc_force}>"
                                              "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_hc_force}>" "$<$<COMPILE_LANGUAGE:HIP>:-w>")
  target_link_libraries(q4lite_hip_rt INTERFACE hip::host)
  set(_q4_rt q4lite_hip_rt)
else()
  set(CMAKE_CUDA_ARCHITECTURES ${Q4LITE_CUDA_ARCH})
  add_compile_definitions(STRATA_RTX30_CUDA=1)   # the RTX 30 code of the shared sources is fenced by it (CUDA builds only)
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(_q4_rt CUDA::cudart)
endif()
add_library(q4lite_gpu STATIC
  # Ling's generic kernels (S_K GEMV / GEMM, FWHT, Q8_1, routed experts, grouped experts), compiled unchanged
  ${_ling}/ling32_kernels.cu ${_ling}/ling32_layers.cu ${_ling}/ling32_moe_tc.cu ${_ling}/ling32_mla_exp.cu ${_ling}/ling32_mla_exp_hip.cu ${_ling}/ling32_vision_gpu.cu
  ${engine_root}/src/kernels/cuda/mla_latent_attn.cu
  ${engine_root}/src/kernels/cuda/dflash2.cu
  # Qwen4
  q4_model.cu q4_glue.cu q4_gemv.cu q4_hc.cu q4_router.cu q4_moe.cu q4_loop.cu q4_engine.cu q4_mtp.cu q4_spec.cu q4_tier.cu q4_rdna23.cu q4_specmoeoff.cu
  q4_vhead_bw.cu q4_lru_bw.cu q4_prefill_bw.cu q4_qsa_bw.cu q4_qsa_tc_bw.cu q4_sealkv_bw.cu q4_mtp_bw.cu q4_tree_bw.cu q4_batch_bw.cu
  q4_verify_bw.cu q4_dflash2_bw.cu
  q4_verify_r9700.cu q4_vhead_r9700.cu q4_qsa_r9700.cu
  # Q4-ELASTIC: the experts and the KV pools in virtual memory (core/vmm.hpp)
  q4_elastic.cu q4_kv_elastic.cu ${engine_root}/src/core/vmm.cpp)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/q4_mixers_fn.cu")
  # the token mixers: Flash-Next kernels at the q4_lite geometry + q4_gdn / q4_attn (q4_mixer_sources.cmake)
  include(${CMAKE_CURRENT_SOURCE_DIR}/q4_mixer_sources.cmake)
  if(Q4LITE_HIP)
    set_source_files_properties(${Q4_MIXER_KERNELS} PROPERTIES LANGUAGE HIP)   # the same files, compiled as HIP through the hip_compat shim
  endif()
  target_sources(q4lite_gpu PRIVATE q4_mixers_fn.cu ${Q4_MIXER_KERNELS})
  target_compile_definitions(q4lite_gpu PUBLIC ${Q4_MIXER_DEFS})
  if(Q4LITE_HIP)
    # clang has no --use_fast_math (left out: the HIP mixers run in plain float math); gdn_chunk.cu takes __half from the shim's cuda_fp16.h
    set_source_files_properties(${engine_root}/src/prefill/gdn_chunk.cu PROPERTIES COMPILE_OPTIONS "-include;${_hc_force_fp16}")
  else()
    set_source_files_properties(${Q4_MIXER_FASTMATH} PROPERTIES COMPILE_OPTIONS "--use_fast_math")
    # a package with an sm_70 image (the cuda12 one): the prompt attention's Volta kernels (m8n8k4) go into that one file; without them a V100 launched the
    # sm_75+ MMA kernel, which is a trap below sm_75, on every prompt of about 40 tokens or more.  Every other file and the sm_75+ code are as before.
    set(_q4_below75 OFF)
    foreach(_a IN LISTS Q4LITE_CUDA_ARCH)
      string(REGEX REPLACE "(a|-.*$)" "" _base "${_a}")
      if(_base MATCHES "^[0-9]+$" AND _base GREATER_EQUAL 70 AND _base LESS 75)
        set(_q4_below75 ON)
      endif()
    endforeach()
    if(_q4_below75)
      set_property(SOURCE ${engine_root}/src/kernels/cuda/qsa_prompt_attn.cu APPEND PROPERTY COMPILE_DEFINITIONS STRATA_PA_VOLTA_KERNELS=1)
    endif()
  endif()
  target_include_directories(q4lite_gpu PRIVATE ${engine_root}/third_party/ggml)
else()
  target_sources(q4lite_gpu PRIVATE q4_mixers_stub.cpp)
endif()
target_include_directories(q4lite_gpu PUBLIC ${engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR} ${_ling})
target_compile_options(q4lite_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>)
if(NOT Q4LITE_HIP AND Q4LITE_BW_Q4)
  target_compile_definitions(q4lite_gpu PUBLIC Q4LITE_BW_Q4_ENABLED=1)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(_q4_has_120 OFF)
    set(_q4_has_120a OFF)
    foreach(_a IN LISTS Q4LITE_CUDA_ARCH)
      if(_a MATCHES "^120a")
        set(_q4_has_120a ON)
      elseif(_a MATCHES "^120($|-)")
        set(_q4_has_120 ON)
      endif()
    endforeach()
    if(_q4_has_120 AND NOT _q4_has_120a)
      target_compile_options(q4lite_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_120a,code=sm_120a>)
    endif()
  endif()
endif()
if(NOT Q4LITE_HIP AND "60" IN_LIST Q4LITE_CUDA_ARCH)
  # Pascal GP100 (sm_60) has no dp4a: Ling's dev header calls it unguarded, so a plain-arithmetic __dp4a is force-included for the sm_60 pass (q4_dp4a_compat.cuh)
  target_compile_options(q4lite_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-include;${CMAKE_CURRENT_SOURCE_DIR}/q4_dp4a_compat.cuh>)
endif()
target_link_libraries(q4lite_gpu PUBLIC q4lite_core ${_q4_rt})
if(NOT Q4LITE_HIP)
  set_target_properties(q4lite_gpu PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

add_executable(strata-q4-lite q4_main.cpp)
target_compile_definitions(strata-q4-lite PRIVATE Q4LITE_VERSION="${Q4LITE_VERSION}")
target_link_libraries(strata-q4-lite PRIVATE q4lite_gpu)
if(NOT Q4LITE_HIP)
  set_target_properties(strata-q4-lite PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

# the prompt side of pictures (placeholder expansion, M-RoPE layout): no GPU, no weights
enable_testing()
add_executable(q4_vision_prompt_test ${engine_root}/tests/q4lite/q4_vision_prompt_test.cpp)
target_link_libraries(q4_vision_prompt_test PRIVATE q4lite_core)
add_test(NAME q4_vision_prompt_test COMMAND q4_vision_prompt_test)

# #795: no AVX-512 outside the kernels of q4_moe_cpu_rdna23_avx512.cpp in the CPU core every q4lite build links (tools/check_isa_guard.py, needs binutils)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME q4lite_isa_guard_check COMMAND ${Python3_EXECUTABLE} ${engine_root}/../tools/check_isa_guard.py $<TARGET_FILE:q4lite_core>)
    set_tests_properties(q4lite_isa_guard_check PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
endif()

# the SpecMoEOff++ CPU expert pool: every SIMD tier of this CPU and build against its scalar tier, 0 ULP, codes 1..8 (no GPU)
add_executable(q4_specmoeoff_cpu_test ${engine_root}/tests/q4lite/q4_specmoeoff_cpu_test.cpp)
target_include_directories(q4_specmoeoff_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(q4_specmoeoff_cpu_test PRIVATE q4lite_core)
add_test(NAME q4_specmoeoff_cpu_test COMMAND q4_specmoeoff_cpu_test)

# scratch invalidation for graph windows (header only, no GPU)
add_executable(q4_graph_epoch_test ${engine_root}/tests/q4lite/q4_graph_epoch_test.cpp)
target_include_directories(q4_graph_epoch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME q4_graph_epoch_test COMMAND q4_graph_epoch_test)

# the CUDA reserve of a start with the MTP drafter follows the chunk and the context (header only, no GPU)
add_executable(q4_mtp_reserve_test ${engine_root}/tests/q4lite/q4_mtp_reserve_test.cpp)
target_include_directories(q4_mtp_reserve_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME q4_mtp_reserve_test COMMAND q4_mtp_reserve_test)

# the lane term of the Q4_G64 MTP GEMV (header only, no GPU)
add_executable(q4_mtp_q4math_test ${engine_root}/tests/q4lite/q4_mtp_q4math_test.cpp)
target_include_directories(q4_mtp_q4math_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME q4_mtp_q4math_test COMMAND q4_mtp_q4math_test)

# Phase 2 PR 2.3: SpecMoEOff++ CPU SIMD parity (all 8 S_K codecs), PLE hash (EOS + image_tok), 72-B IQ4_NL GPU dequant, k(s) solver
add_executable(q4_specmoeoff_test ${engine_root}/tests/q4lite/q4_specmoeoff_test.cpp)
target_link_libraries(q4_specmoeoff_test PRIVATE q4lite_gpu)
if(NOT Q4LITE_HIP)
  set_target_properties(q4_specmoeoff_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
add_test(NAME q4_specmoeoff_test COMMAND q4_specmoeoff_test)

if(NOT Q4LITE_HIP)
  add_executable(test_monomoe_swapab ${engine_root}/tests/q4lite/test_monomoe_swapab.cu)
  target_link_libraries(test_monomoe_swapab PRIVATE q4lite_gpu)
  set_target_properties(test_monomoe_swapab PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_test(NAME test_monomoe_swapab COMMAND test_monomoe_swapab)

  add_executable(test_pr24_prefill ${engine_root}/tests/q4lite/test_pr24_prefill.cu)
  target_link_libraries(test_pr24_prefill PRIVATE q4lite_gpu)
  set_target_properties(test_pr24_prefill PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_test(NAME test_pr24_prefill COMMAND test_pr24_prefill)
endif()
