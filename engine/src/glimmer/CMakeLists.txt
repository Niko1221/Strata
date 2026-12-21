# engine/src/glimmer/CMakeLists.txt - Unified Muse-Glimmer 1.5 GGUF + DFlash-2 engine (strata-glimmer)
# HIP RDNA2 helper modules from PR #55 and nc_elastic_hip.hpp are staged in hip/.
if(NOT STRATA_ENABLE_CUDA OR STRATA_HIP_GFX906)
  return()
endif()

add_executable(strata-glimmer
  glimmer_main.cpp
  glimmer_engine.cu
  glimmer_vision.cpp
  nc_kquant_kernels.cu
)
strata_utf8_manifest(strata-glimmer)
target_include_directories(strata-glimmer PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
)
target_compile_options(strata-glimmer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
set(_strata_glimmer_avx2_default OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64)$"
   AND NOT CMAKE_VS_PLATFORM_NAME MATCHES "^(ARM|ARM64|arm64|Win32)$"
   AND NOT STRATA_ISA_FLOOR)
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
  else()
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()
target_link_libraries(strata-glimmer PRIVATE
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
  target_link_options(strata-glimmer PRIVATE /STACK:33554432)
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(STRATA_BUILD_TESTS)
  add_executable(glimmer_unit_tests
    tests/glimmer_unit_tests.cu
    glimmer_vision.cpp
    nc_kquant_kernels.cu
  )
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
    target_link_options(glimmer_unit_tests PRIVATE /STACK:33554432)
  endif()
  set_target_properties(glimmer_unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME glimmer_unit_tests COMMAND glimmer_unit_tests)
  set_tests_properties(glimmer_unit_tests PROPERTIES SKIP_RETURN_CODE 77)
endif()
