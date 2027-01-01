# engine/src/dsv41/sycl/CMakeLists.txt
# Standalone or parent-compatible Intel Arc SYCL backend + full strata-dsv41 engine.
# Tuned for Intel Xe2 Battlemage (bmg-g31 Arc Pro B70 32 GiB / bmg-g21 B580) + portable spir64.
# 100% Cleanroom: zero external runtime or quantization framework dependencies.

cmake_minimum_required(VERSION 3.24)
get_filename_component(_ds4_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
get_filename_component(_ds4_src_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

set(STRATA_SYCL_AOT "bmg-g31,bmg-g21" CACHE STRING "SYCL AOT targets (empty for SPIR-V JIT)")
set(STRATA_SYCL_LINK_JOBS "8" CACHE STRING "Parallel AOT link jobs")

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_dsv41_version "0.1.90")
  if(EXISTS "${_ds4_engine_root}/CMakeLists.txt")
    file(STRINGS "${_ds4_engine_root}/CMakeLists.txt" _dsv41_ver_lines
      REGEX "^project\\(strata VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
    if(_dsv41_ver_lines)
      list(GET _dsv41_ver_lines 0 _dsv41_ver_line)
      if(_dsv41_ver_line MATCHES "VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(_dsv41_version "${CMAKE_MATCH_1}")
      endif()
    endif()
  endif()
  project(strata-dsv41-sycl VERSION ${_dsv41_version} LANGUAGES CXX)
  add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  option(STRATA_BUILD_TESTS "Build strata-dsv41 SYCL tests" ON)
  if(NOT CMAKE_SYSTEM_PROCESSOR OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$")
    set(STRATA_CPU_X86 ON)
  else()
    set(STRATA_CPU_X86 OFF)
  endif()
  find_package(Threads REQUIRED)
endif()

set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)
set(_ds4_sycl_compile -fsycl -fsycl-device-code-split=per_kernel)
set(_ds4_sycl_link -fsycl -fsycl-device-code-split=per_kernel)

set(_ds4_aot_devs "${STRATA_SYCL_AOT}")
set(_ds4_with_spir64 OFF)
if(_ds4_aot_devs MATCHES "(^|,)spir64(,|$)")
  set(_ds4_with_spir64 ON)
  string(REGEX REPLACE "(^|,)spir64" "" _ds4_aot_devs "${_ds4_aot_devs}")
  string(REGEX REPLACE "^,|,+$" "" _ds4_aot_devs "${_ds4_aot_devs}")
endif()

if(_ds4_aot_devs)
  if(_ds4_with_spir64)
    list(APPEND _ds4_sycl_compile -fsycl-targets=spir64_gen,spir64)
    list(APPEND _ds4_sycl_link -fsycl-targets=spir64_gen,spir64
      -Xsycl-target-backend=spir64_gen "-device ${_ds4_aot_devs} -options -cl-fp32-correctly-rounded-divide-sqrt"
      -Xsycl-target-backend=spir64 "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
  else()
    list(APPEND _ds4_sycl_compile -fsycl-targets=spir64_gen)
    list(APPEND _ds4_sycl_link -fsycl-targets=spir64_gen
      -Xsycl-target-backend=spir64_gen "-device ${_ds4_aot_devs} -options -cl-fp32-correctly-rounded-divide-sqrt")
  endif()
  if(STRATA_SYCL_LINK_JOBS GREATER 1)
    list(APPEND _ds4_sycl_link -fsycl-max-parallel-link-jobs=${STRATA_SYCL_LINK_JOBS})
  endif()
else()
  list(APPEND _ds4_sycl_link -Xsycl-target-backend=spir64
    "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
endif()

if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set(_ds4_sycl_fp /fp:precise)
  set(_ds4_msvc_frontend ON)
else()
  set(_ds4_sycl_fp -fp-model=precise)
  set(_ds4_msvc_frontend OFF)
endif()

# ---- Cleanroom strata_quant CPU library (if not already defined by parent) ----
if(NOT TARGET strata_quant)
  set(_sq "${_ds4_engine_root}")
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
  if(_ds4_msvc_frontend)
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
      "${_sq}/src/quant/x86/sk_codecs_avx2.cpp" "${_sq}/src/quant/x86/sk_codecs_avxvnni.cpp" "${_sq}/src/quant/x86/sk_codecs_avx512.cpp"
    )
    target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_X86_TIERS=1 STRATA_SK_X86_TIERS=1)
    if(_ds4_msvc_frontend)
      set_source_files_properties("${_sq}/src/quant/sk_codecs_base.cpp"
        PROPERTIES COMPILE_OPTIONS "/fp:precise;/clang:-ffp-contract=off")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx2.cpp" "${_sq}/src/quant/x86/dot_avx2.cpp" "${_sq}/src/quant/x86/act_avx2.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avxvnni.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/clang:-mavxvnni;/clang:-ffp-contract=off")
      set_source_files_properties("${_sq}/src/quant/x86/dot_avx.cpp" "${_sq}/src/quant/x86/act_avx.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx512.cpp" "${_sq}/src/quant/x86/dot_avx512.cpp" "${_sq}/src/quant/x86/act_avx512.cpp"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni")
    else()
      set_source_files_properties("${_sq}/src/quant/sk_codecs_base.cpp"
        PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avx2.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
      set_source_files_properties("${_sq}/src/quant/x86/sk_codecs_avxvnni.cpp"
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavxvnni;-ffp-contract=off")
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

# ---- Host CPU lane + Direct-GGUF + PackInfo library ----
set(_dsv41_q10_cpu_srcs
  "${_ds4_src_root}/ds4_q10_cpu.cpp"
  "${_ds4_src_root}/ds4_q10_cpu_avx2.cpp"
  "${_ds4_src_root}/ds4_q10_cpu_avx512.cpp"
)
if(STRATA_CPU_X86)
  if(_ds4_msvc_frontend)
    set_source_files_properties("${_ds4_src_root}/ds4_q10_cpu.cpp"
      PROPERTIES COMPILE_OPTIONS "/fp:precise;/clang:-ffp-contract=off")
    set_source_files_properties("${_ds4_src_root}/ds4_q10_cpu_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/clang:-ffp-contract=off")
    set_source_files_properties("${_ds4_src_root}/ds4_q10_cpu_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-ffp-contract=off")
  else()
    set_source_files_properties("${_ds4_src_root}/ds4_q10_cpu.cpp"
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties("${_ds4_src_root}/ds4_q10_cpu_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties("${_ds4_src_root}/ds4_q10_cpu_avx512.cpp"
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()

add_library(strata_dsv41_sycl_host STATIC
  ${_dsv41_q10_cpu_srcs}
  "${_ds4_src_root}/ds4_gg_cpu.cpp"
  "${_ds4_src_root}/ds4_gguf_cpu.cpp"
  "${_ds4_src_root}/ds4_iq_cpu.cpp"
  "${_ds4_src_root}/ds4_direct_gguf.cpp"
  "${_ds4_src_root}/ds4_packinfo.cpp"
  "${_ds4_engine_root}/src/platform/io_priority.cpp"
)
target_include_directories(strata_dsv41_sycl_host PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/compat"
  "${_ds4_src_root}"
  "${_ds4_engine_root}/include"
)
target_link_libraries(strata_dsv41_sycl_host PUBLIC strata_quant Threads::Threads)
if(_ds4_msvc_frontend)
  target_compile_options(strata_dsv41_sycl_host PRIVATE /utf-8 -Wno-deprecated-declarations)
else()
  target_compile_options(strata_dsv41_sycl_host PRIVATE -Wno-deprecated-declarations)
endif()

# ---- SYCL GPU runtime + kernels library ----
add_library(strata_dsv41_sycl STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sycl_rt.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sycl_xmx.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sycl_q10_esimd.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sycl_w2_esimd.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sycl_w3_esimd.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sycl_w4_esimd.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/xe2_w3/xe2_replay.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sycl_kernels.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sycl_engine.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sycl_gguf.dp.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_sycl_vision.dp.cpp"
)
target_include_directories(strata_dsv41_sycl PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/compat"
  "${_ds4_src_root}"
  "${_ds4_engine_root}/include"
)
target_compile_options(strata_dsv41_sycl PRIVATE ${_ds4_sycl_compile} ${_ds4_sycl_fp} -Wno-deprecated-declarations -Wno-ignored-attributes)
target_link_options(strata_dsv41_sycl INTERFACE ${_ds4_sycl_link})
target_link_libraries(strata_dsv41_sycl PUBLIC Threads::Threads)
if(NOT WIN32 AND CMAKE_DL_LIBS)
  target_link_libraries(strata_dsv41_sycl PUBLIC ${CMAKE_DL_LIBS})
endif()

# ---- Full End-to-End strata-dsv41 SYCL Engine Executable ----
if(NOT STRATA_BUILD_ID AND EXISTS "${_ds4_engine_root}/BUILD_ID")
  file(STRINGS "${_ds4_engine_root}/BUILD_ID" STRATA_BUILD_ID LIMIT_COUNT 1)
endif()
if(NOT STRATA_BUILD_ID)
  execute_process(COMMAND git -C "${_ds4_engine_root}" rev-parse --short=9 HEAD
    OUTPUT_VARIABLE STRATA_BUILD_ID OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT STRATA_BUILD_ID)
  set(STRATA_BUILD_ID "dsv41-sycl")
endif()

set(_ds4_model_src "${_ds4_src_root}/ds4_model.cu")
set_source_files_properties("${_ds4_model_src}" PROPERTIES LANGUAGE CXX)
if(_ds4_msvc_frontend)
  set_source_files_properties("${_ds4_model_src}" PROPERTIES
    COMPILE_OPTIONS "/FI${CMAKE_CURRENT_SOURCE_DIR}/compat/sycl_preinclude.h;/utf-8;-Wno-deprecated-declarations;-Wno-unused-function")
else()
  set_source_files_properties("${_ds4_model_src}" PROPERTIES
    COMPILE_OPTIONS "-include;${CMAKE_CURRENT_SOURCE_DIR}/compat/sycl_preinclude.h;-Wno-deprecated-declarations;-Wno-unused-function")
endif()

add_executable(strata-dsv41
  "${_ds4_src_root}/ds4_main.cpp"
  "${_ds4_model_src}"
)
set_source_files_properties("${_ds4_src_root}/ds4_main.cpp"
  PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\"")
target_include_directories(strata-dsv41 PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/compat"
  "${_ds4_src_root}"
  "${_ds4_engine_root}/include"
)
if(_ds4_msvc_frontend)
  target_compile_options(strata-dsv41 PRIVATE /utf-8 -Wno-deprecated-declarations)
else()
  target_compile_options(strata-dsv41 PRIVATE -Wno-deprecated-declarations)
endif()
target_link_libraries(strata-dsv41 PRIVATE
  strata_dsv41_sycl
  strata_dsv41_sycl_host
  strata_quant
  Threads::Threads
)
target_link_options(strata-dsv41 PRIVATE ${_ds4_sycl_link})
set_target_properties(strata-dsv41 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# ---- Unit & Microbenchmark Test Executable ----
if(STRATA_BUILD_TESTS AND EXISTS "${_ds4_engine_root}/tests/dsv41/ds4_sycl_test.dp.cpp")
  enable_testing()
  add_executable(ds4_sycl_test "${_ds4_engine_root}/tests/dsv41/ds4_sycl_test.dp.cpp")
  target_link_libraries(ds4_sycl_test PRIVATE strata_dsv41_sycl strata_dsv41_sycl_host)
  target_compile_options(ds4_sycl_test PRIVATE ${_ds4_sycl_compile} ${_ds4_sycl_fp} -Wno-deprecated-declarations)
  target_link_options(ds4_sycl_test PRIVATE ${_ds4_sycl_link})
  set_target_properties(ds4_sycl_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_sycl_test COMMAND ds4_sycl_test)
endif()

if(STRATA_BUILD_TESTS AND EXISTS "${_ds4_engine_root}/tests/dsv41/ds4_sycl_w3_test.dp.cpp")
  add_executable(ds4_sycl_w3_test "${_ds4_engine_root}/tests/dsv41/ds4_sycl_w3_test.dp.cpp")
  target_link_libraries(ds4_sycl_w3_test PRIVATE strata_dsv41_sycl strata_dsv41_sycl_host)
  target_compile_options(ds4_sycl_w3_test PRIVATE ${_ds4_sycl_compile} ${_ds4_sycl_fp} -Wno-deprecated-declarations)
  target_link_options(ds4_sycl_w3_test PRIVATE ${_ds4_sycl_link})
  set_target_properties(ds4_sycl_w3_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME ds4_sycl_w3_test COMMAND ds4_sycl_w3_test)
endif()
