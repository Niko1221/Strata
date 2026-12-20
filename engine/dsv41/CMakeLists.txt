# DeepSeek-V4.1-Flash (dsv41 / GSQ-RCO) CUDA engine target with Hakua mHC + Light-Cone v2.3.
# Reuses existing ds4_iq.cu (kIQ2_XXS/kIQ2_XS/kIQ3_S), ds4_pcie.cuh, and ds4_hp_lightcone_mhc.cuh.

if(NOT STRATA_ENABLE_CUDA)
  message(STATUS "strata-dsv41: CUDA not enabled, skipping CUDA executable.")
  return()
endif()

set(DS4_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(DS4_VENDOR "${DS4_SRC}/vendor")

set(STRATA_DSV41_SOURCES
  "${DS4_SRC}/ds4_main.cpp"
  "${DS4_SRC}/ds4_model.cu"
  "${DS4_SRC}/ds4_gguf.cu"
  "${DS4_SRC}/ds4_iq.cu"
  "${DS4_SRC}/ds4_kernels.cu"
  "${DS4_SRC}/ds4_tq.cu"
  "${DS4_SRC}/ds4_vision.cu"
  "${DS4_VENDOR}/exl3.cu"
  "${DS4_VENDOR}/exl3_cpu.cpp"
  "${DS4_VENDOR}/exl3_legacy.cu"
  "${DS4_VENDOR}/moe_win.cu"
  "${DS4_VENDOR}/sampler.cu"
  "${DS4_SRC}/ds4_gg_cpu.cpp"
  "${DS4_SRC}/ds4_gguf_cpu.cpp"
  "${DS4_SRC}/ds4_gguf_cpu_avx512.cpp"
  "${DS4_SRC}/ds4_iq_cpu.cpp"
  "${DS4_SRC}/ds4_tq_cpu.cpp"
  "${DS4_SRC}/ds4_packinfo.cpp"
  "${CMAKE_SOURCE_DIR}/src/platform/io_priority.cpp"
)

add_library(strata_dsv41 STATIC ${STRATA_DSV41_SOURCES})
add_executable(strata-dsv41 EXCLUDE_FROM_ALL "${DS4_SRC}/ds4_cli.cpp")
target_link_libraries(strata-dsv41 PRIVATE strata_dsv41)
target_compile_features(strata-dsv41 PRIVATE cxx_std_20)

set_source_files_properties(
  "${DS4_SRC}/ds4_gg_cpu.cpp"
  PROPERTIES COMPILE_DEFINITIONS "STRATA_DSV41_TQ_CPU=1;STRATA_OWN_CPU_QUANT=1"
)
set_source_files_properties(
  "${DS4_SRC}/ds4_tq_cpu.cpp"
  PROPERTIES COMPILE_DEFINITIONS "STRATA_DSV41_TQ_CPU=1;STRATA_OWN_CPU_QUANT=1"
)

# Portable CPU SIMD dispatch: baseline TUs stay pure x86-64 (no forced /arch:AVX2),
# while the dedicated AVX-512 TU is compiled with /arch:AVX512 (MSVC) or -mavx512* (GCC/Clang)
# and invoked only after runtime CPUID + OSXSAVE + XCR0[7:5,2:1] verification.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64|x64|i[3-6]86)$")
  if(MSVC)
    set_source_files_properties(
      "${DS4_SRC}/ds4_gguf_cpu_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX512"
    )
  else()
    set_source_files_properties(
      "${DS4_SRC}/ds4_gguf_cpu_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "-O3;-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl"
    )
  endif()
endif()

option(STRATA_PORTABLE_CUDA_ARCHS "Build portable CUDA 13.5 multi-arch SASS (sm_75..sm_107 Vera Rubin..sm_120) + PTX" ON)
if(STRATA_PORTABLE_CUDA_ARCHS AND NOT CMAKE_CUDA_ARCHITECTURES)
  set_target_properties(strata_dsv41 PROPERTIES
    CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90-real;100-real;103-real;107-real;107-virtual;120-real;120-virtual"
  )
endif()

if(NOT STRATA_BUILD_ID)
  execute_process(
    COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse --short=9 HEAD
    OUTPUT_VARIABLE STRATA_BUILD_ID
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
endif()
if(NOT STRATA_BUILD_ID)
  set(STRATA_BUILD_ID "hakua-0125")
endif()

set_source_files_properties(
  "${DS4_SRC}/ds4_main.cpp"
  PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\";STRATA_VERSION=\"0.12.6\""
)

target_include_directories(strata_dsv41 PRIVATE
  "${CMAKE_SOURCE_DIR}/q38/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${DS4_SRC}"
  "${DS4_VENDOR}"
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/third_party/ggml"
)

set_target_properties(strata_dsv41 PROPERTIES
  CXX_STANDARD 20
  CUDA_STANDARD 20
  CUDA_SEPARABLE_COMPILATION OFF
)

if(MSVC)
  target_compile_options(strata_dsv41 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/O2;/Ob3;/Oi;/Ot;/Gw;/Gy;/GS;/guard:cf;/wd4819;/wd4244;/wd4267>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--extra-device-vectorization;-Xptxas=-O3;-Xcompiler=/O2,/Ob3,/Oi,/Ot,/Gw,/Gy,/GS,/guard:cf,/wd4819>
  )
  target_link_options(strata-dsv41 PRIVATE /OPT:REF /OPT:ICF /DYNAMICBASE /HIGHENTROPYVA /NXCOMPAT /GUARD:CF /CETCOMPAT)
endif()

target_link_libraries(strata_dsv41 PRIVATE
  strata_quant
  strata_kernels_cpu
  CUDA::cudart
  CUDA::cublas
  CUDA::cuda_driver
)
if(WIN32)
  target_link_libraries(strata_dsv41 PRIVATE psapi)
endif()

# A small on-device A/B check with no external weights. Run explicitly.
if(STRATA_BUILD_TESTS AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  add_executable(ds4_greedy_1214 EXCLUDE_FROM_ALL tests/greedy_1214.cu)
  target_include_directories(ds4_greedy_1214 PRIVATE include "${CMAKE_SOURCE_DIR}/include")
  set_target_properties(ds4_greedy_1214 PROPERTIES CUDA_STANDARD 20)
  if(WIN32 AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    add_executable(ds4_relay_1214 EXCLUDE_FROM_ALL tests/batch_relay_1214.cu)
    target_include_directories(ds4_relay_1214 PRIVATE src)
    set_target_properties(ds4_relay_1214 PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  endif()
endif()
