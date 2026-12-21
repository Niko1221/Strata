# engine/src/glimmer/CMakeLists.txt - Unified Muse-Glimmer 1.5 GGUF + DFlash-2 engine (strata-glimmer)
# HIP RDNA2 helper modules from PR #55 and nc_elastic_hip.hpp are staged in hip/.
if((NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP) OR STRATA_HIP_GFX906)
  return()
endif()

if(STRATA_ENABLE_HIP)
  set(_glimmer_sources hip/glimmer_hip.cu)
  set_source_files_properties(hip/glimmer_hip.cu PROPERTIES LANGUAGE HIP)
else()
  set(_glimmer_sources glimmer_engine.cu nc_kquant_kernels.cu)
endif()

# The engine as a library: the standalone strata-glimmer executable and the single `strata` binary link
# the same object, so there is one implementation of this engine, not one per program.
add_library(strata_glimmer STATIC
  glimmer_main.cpp
  glimmer_vision.cpp
  ${_glimmer_sources}
)
target_compile_definitions(strata_glimmer PUBLIC STRATA_GLIMMER_LIB=1)
if(NOT STRATA_ENABLE_HIP)
  # CUDA builds run the vision encoder's projector on the card; the HIP path keeps it on the CPU.
  set_source_files_properties(glimmer_vision.cpp PROPERTIES LANGUAGE CUDA)
  target_compile_definitions(strata_glimmer PRIVATE STRATA_VISION_CUDA=1)
endif()
target_include_directories(strata_glimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_executable(strata-glimmer glimmer_exe_main.cpp)
strata_utf8_manifest(strata-glimmer)
target_include_directories(strata-glimmer PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
)

if(STRATA_ENABLE_CUDA)
  target_compile_options(strata_glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  target_compile_options(strata-glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
endif()
set(_strata_glimmer_avx2_default OFF)
# glimmer_vision.cpp compiles through nvcc in CUDA builds (STRATA_VISION_CUDA), and nvcc's
# frontend cannot parse gcc-13's AMX intrinsics headers that <immintrin.h> pulls in under
# -mavx2, so the AVX2 flags apply only where the file is plain host C++ (the HIP build).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64)$"
   AND NOT CMAKE_VS_PLATFORM_NAME MATCHES "^(ARM|ARM64|arm64|Win32)$"
   AND NOT STRATA_ISA_FLOOR
   AND STRATA_ENABLE_HIP)
  set(_strata_glimmer_avx2_default ON)
endif()
option(STRATA_GLIMMER_AVX2 "Enable AVX2/FMA for glimmer_vision.cpp on x86-64" ${_strata_glimmer_avx2_default})
if(STRATA_GLIMMER_AVX2)
  if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64)$"
     OR CMAKE_VS_PLATFORM_NAME MATCHES "^(ARM|ARM64|arm64|Win32)$")
    message(STATUS "STRATA_GLIMMER_AVX2 ignored on non-x86-64 target (${CMAKE_SYSTEM_PROCESSOR})")
  elseif(STRATA_ISA_FLOOR)
    message(STATUS "STRATA_GLIMMER_AVX2 ignored for STRATA_ISA_FLOOR=${STRATA_ISA_FLOOR}")
  elseif(MSVC)
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  elseif(NOT STRATA_ENABLE_HIP)
    message(STATUS "STRATA_GLIMMER_AVX2 ignored: glimmer_vision.cpp compiles through nvcc in CUDA builds")
  else()
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()

target_link_libraries(strata_glimmer PRIVATE strata_quant strata_artifact Threads::Threads)
set(_strata_muse_cpu_ffn_active OFF)
if(STRATA_ENABLE_HIP)
  target_link_libraries(strata_glimmer PRIVATE strata_hip_runtime)
  target_compile_definitions(strata_glimmer PRIVATE STRATA_GLIMMER_HIP STRATA_USE_HIP)
  option(STRATA_MUSE_CPU_FFN "Enable AVX2/FMA/F16C/OpenMP Muse decode on Linux x86-64" OFF)
  if(STRATA_MUSE_CPU_FFN)
    include(CheckCXXCompilerFlag)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"
       OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64)$")
      message(FATAL_ERROR "STRATA_MUSE_CPU_FFN requires Linux x86-64 (got ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR})")
    endif()
    if(STRATA_ISA_FLOOR)
      message(FATAL_ERROR "STRATA_MUSE_CPU_FFN cannot be enabled with STRATA_ISA_FLOOR=${STRATA_ISA_FLOOR}")
    endif()
    check_cxx_compiler_flag("-mavx2" STRATA_MUSE_HAS_AVX2)
    check_cxx_compiler_flag("-mfma" STRATA_MUSE_HAS_FMA)
    check_cxx_compiler_flag("-mf16c" STRATA_MUSE_HAS_F16C)
    if(NOT STRATA_MUSE_HAS_AVX2 OR NOT STRATA_MUSE_HAS_FMA OR NOT STRATA_MUSE_HAS_F16C)
      message(FATAL_ERROR "STRATA_MUSE_CPU_FFN requires compiler support for -mavx2, -mfma, and -mf16c")
    endif()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    add_library(glimmer_cpu_ffn STATIC hip/muse_cpu.cpp)
    target_compile_options(glimmer_cpu_ffn PRIVATE -mavx2 -mfma -mf16c)
    target_link_libraries(glimmer_cpu_ffn PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(strata_glimmer PRIVATE glimmer_cpu_ffn)
    target_compile_definitions(strata_glimmer PRIVATE STRATA_MUSE_CPU_FFN)
    set(_strata_muse_cpu_ffn_active ON)
  endif()
else()
  target_link_libraries(strata_glimmer PRIVATE
    strata_kernels
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    CUDA::cublasLt
  )
endif()

target_link_libraries(strata-glimmer PRIVATE strata_glimmer strata_quant strata_artifact Threads::Threads)
if(STRATA_ENABLE_HIP)
  target_link_libraries(strata-glimmer PRIVATE strata_hip_runtime)
  target_compile_definitions(strata-glimmer PRIVATE STRATA_GLIMMER_HIP STRATA_USE_HIP)
  if(_strata_muse_cpu_ffn_active)
    target_link_libraries(strata-glimmer PRIVATE glimmer_cpu_ffn)
    target_compile_definitions(strata-glimmer PRIVATE STRATA_MUSE_CPU_FFN)
  endif()
else()
  target_link_libraries(strata-glimmer PRIVATE
    strata_kernels
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    CUDA::cublasLt
  )
endif()
if(MSVC)
  target_link_options(strata-glimmer PRIVATE /STACK:33554432)
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# The CUDA kernel suite (glimmer_unit_tests) is wired in engine/CMakeLists.txt beside muse_unit_tests
# (STRATA_BUILD_UNIT_TESTS); a copy here would double-define the target and the ctest name.
# HIP host tests follow the PR #96 registration.
if(STRATA_ENABLE_HIP AND STRATA_BUILD_TESTS)
  set(_glimmer_tests sampling prefix tier protocol)
  if(_strata_muse_cpu_ffn_active)
    list(APPEND _glimmer_tests cpu_ffn)
  endif()
  foreach(test IN LISTS _glimmer_tests)
    set(target "glimmer_${test}_test")
    add_executable(${target} "${CMAKE_SOURCE_DIR}/tests/muse_${test}.cpp")
    target_include_directories(${target} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_SOURCE_DIR}/include
    )
    if(NOT MSVC)
      target_compile_options(${target} PRIVATE -UNDEBUG)
    endif()
    if(test STREQUAL "cpu_ffn")
      target_compile_options(${target} PRIVATE -mavx2 -mfma -mf16c)
      target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME ${target} COMMAND ${target})
  endforeach()
  # The shared test pins the live museglimmer header by default (muse_prefix_test in engine/CMakeLists.txt);
  # this target selects the hip/ fork that the HIP engine actually calls.
  target_compile_definitions(glimmer_prefix_test PRIVATE MUSE_PREFIX_HEADER="../src/glimmer/hip/muse_prefix.hpp")
  set_tests_properties(glimmer_protocol_test PROPERTIES
    PASS_REGULAR_EXPRESSION "^DONE 16 32 125\\.0 500\\.0 length 7 11 19 0 0 0 0 0\\.0 13 0\r?\n$")
endif()
