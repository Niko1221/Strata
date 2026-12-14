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
  "${DS4_SRC}/ds4_iq_cpu.cpp"
  "${DS4_SRC}/ds4_tq_cpu.cpp"
  "${DS4_SRC}/ds4_packinfo.cpp"
  "${CMAKE_SOURCE_DIR}/src/platform/io_priority.cpp"
)

add_executable(strata-dsv41 ${STRATA_DSV41_SOURCES})

set_source_files_properties(
  "${DS4_SRC}/ds4_gg_cpu.cpp"
  PROPERTIES COMPILE_DEFINITIONS "STRATA_DSV41_TQ_CPU=1;STRATA_OWN_CPU_QUANT=1"
)
set_source_files_properties(
  "${DS4_SRC}/ds4_tq_cpu.cpp"
  PROPERTIES COMPILE_DEFINITIONS "STRATA_DSV41_TQ_CPU=1;STRATA_OWN_CPU_QUANT=1"
)

if(MSVC)
  # AVX2 optimization for Ryzen 5 4500 (Zen 2) CPU expert lanes (ggml-cpu itself keeps BMI2 OFF).
  set_source_files_properties(
    "${DS4_SRC}/ds4_gg_cpu.cpp"
    "${DS4_SRC}/ds4_gguf_cpu.cpp"
    "${DS4_SRC}/ds4_iq_cpu.cpp"
    "${DS4_SRC}/ds4_tq_cpu.cpp"
    PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX2"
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
  set(STRATA_BUILD_ID "hakua-0124")
endif()

set_source_files_properties(
  "${DS4_SRC}/ds4_main.cpp"
  PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\";STRATA_VERSION=\"0.12.4\""
)

target_include_directories(strata-dsv41 PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${DS4_SRC}"
  "${DS4_VENDOR}"
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/third_party/ggml"
)

set_target_properties(strata-dsv41 PROPERTIES
  CXX_STANDARD 20
  CUDA_STANDARD 20
  CUDA_SEPARABLE_COMPILATION OFF
)

if(MSVC)
  target_compile_options(strata-dsv41 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/O2;/wd4819;/wd4244;/wd4267>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xcompiler=/wd4819>
  )
endif()

target_link_libraries(strata-dsv41 PRIVATE
  strata_quant
  strata_kernels_cpu
  CUDA::cudart
  CUDA::cublas
  CUDA::cuda_driver
)
if(WIN32)
  target_link_libraries(strata-dsv41 PRIVATE psapi)
endif()
