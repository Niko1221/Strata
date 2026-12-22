# engine/src/glimmer/CMakeLists.txt - Unified Muse-Glimmer 1.5 GGUF + DFlash-2 engine (strata-glimmer)
if((NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP) OR STRATA_HIP_GFX906)
  return()
endif()

if(STRATA_ENABLE_HIP)
  set(_glimmer_sources hip/glimmer_hip.cu)
  set_source_files_properties(hip/glimmer_hip.cu PROPERTIES LANGUAGE HIP)
else()
  set(_glimmer_sources glimmer_engine.cu nc_kquant_kernels.cu glimmer_vision_cuda.cu)
endif()

# Single static library compiled once and linked by both `strata-glimmer` (via glimmer_exe_main.cpp)
# and the unified `strata` binary. glimmer_vision.cpp stays host C++ (never LANGUAGE CUDA) so the
# AVX2 zero-VRAM vision encoder remains intact.
add_library(strata_glimmer STATIC
  glimmer_main.cpp
  glimmer_vision.cpp
  ${_glimmer_sources}
)
target_include_directories(strata_glimmer PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
)
if(STRATA_ENABLE_CUDA)
  target_compile_options(strata_glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  target_compile_definitions(strata_glimmer PRIVATE STRATA_GLIMMER_VISION_CUDA=1)
endif()
set(_strata_glimmer_avx2_default OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64)$"
   AND NOT CMAKE_VS_PLATFORM_NAME MATCHES "^(ARM|ARM64|arm64|Win32)$"
   AND NOT STRATA_ISA_FLOOR)
  set(_strata_glimmer_avx2_default ON)
endif()
option(STRATA_GLIMMER_AVX2 "Enable AVX2/FMA for glimmer_vision.cpp on x86-64" ${_strata_glimmer_avx2_default})
get_source_file_property(_glimmer_vision_lang glimmer_vision.cpp LANGUAGE)
if(STRATA_GLIMMER_AVX2)
  if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64)$"
     OR CMAKE_VS_PLATFORM_NAME MATCHES "^(ARM|ARM64|arm64|Win32)$")
    message(STATUS "STRATA_GLIMMER_AVX2 ignored on non-x86-64 target (${CMAKE_SYSTEM_PROCESSOR})")
  elseif(STRATA_ISA_FLOOR)
    message(STATUS "STRATA_GLIMMER_AVX2 ignored for STRATA_ISA_FLOOR=${STRATA_ISA_FLOOR}")
  elseif(_glimmer_vision_lang STREQUAL "CUDA")
    message(STATUS "STRATA_GLIMMER_AVX2 ignored: glimmer_vision.cpp is compiled with CUDA")
  elseif(MSVC)
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>")
  else()
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CXX>:-mavx2>;$<$<COMPILE_LANGUAGE:CXX>:-mfma>")
  endif()
endif()
target_link_libraries(strata_glimmer PUBLIC
  strata_quant
  strata_artifact
  Threads::Threads
)
set(_strata_muse_cpu_ffn_active OFF)
if(STRATA_ENABLE_HIP)
  target_link_libraries(strata_glimmer PUBLIC strata_hip_runtime)
  target_compile_definitions(strata_glimmer PUBLIC STRATA_USE_HIP=1)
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
    target_link_libraries(strata_glimmer PUBLIC glimmer_cpu_ffn)
    target_compile_definitions(strata_glimmer PUBLIC STRATA_MUSE_CPU_FFN)
    set(_strata_muse_cpu_ffn_active ON)
  endif()
else()
  target_link_libraries(strata_glimmer PUBLIC
    strata_kernels
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    CUDA::cublasLt
  )
endif()

add_executable(strata-glimmer glimmer_exe_main.cpp)
strata_utf8_manifest(strata-glimmer)
target_link_libraries(strata-glimmer PRIVATE strata_glimmer)
if(MSVC)
  target_link_options(strata-glimmer PRIVATE "LINKER:/STACK:33554432")
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS)
  add_executable(glimmer_unit_tests
    tests/glimmer_unit_tests.cu
    glimmer_vision.cpp
    glimmer_vision_cuda.cu
    nc_kquant_kernels.cu
  )
  target_compile_definitions(glimmer_unit_tests PRIVATE STRATA_GLIMMER_VISION_CUDA=1)
  strata_utf8_manifest(glimmer_unit_tests)
  target_include_directories(glimmer_unit_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
  )
  target_compile_options(glimmer_unit_tests PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  target_link_libraries(glimmer_unit_tests PRIVATE
    strata_kernels
    strata_quant
    strata_artifact
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    CUDA::cublasLt
    Threads::Threads
  )
  if(MSVC)
    target_link_options(glimmer_unit_tests PRIVATE "LINKER:/STACK:33554432")
  endif()
  set_target_properties(glimmer_unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME glimmer_unit_tests COMMAND glimmer_unit_tests)
  set_tests_properties(glimmer_unit_tests PROPERTIES SKIP_RETURN_CODE 77)
endif()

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
    if(MSVC)
      target_compile_options(${target} PRIVATE /UNDEBUG)
    else()
      target_compile_options(${target} PRIVATE -UNDEBUG)
    endif()
    if(test STREQUAL "cpu_ffn")
      target_compile_options(${target} PRIVATE -mavx2 -mfma -mf16c)
      target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME ${target} COMMAND ${target})
  endforeach()
  set_tests_properties(glimmer_protocol_test PROPERTIES
    PASS_REGULAR_EXPRESSION "^DONE 16 32 125\\.0 500\\.0 length 7 11 19 0 0 0 0 0\\.0 13 0\r?\n$")
endif()

if(STRATA_BUILD_TESTS)
  add_executable(glimmer_vision_ref_test
    "${CMAKE_SOURCE_DIR}/tests/glimmer_vision_ref_test.cpp"
    glimmer_vision.cpp
  )
  target_include_directories(glimmer_vision_ref_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
  )
  target_link_libraries(glimmer_vision_ref_test PRIVATE
    strata_artifact
    Threads::Threads
  )
  if(MSVC)
    target_compile_options(glimmer_vision_ref_test PRIVATE /UNDEBUG)
  else()
    target_compile_options(glimmer_vision_ref_test PRIVATE -UNDEBUG)
  endif()
  add_test(NAME glimmer_vision_ref_test COMMAND glimmer_vision_ref_test)
endif()
