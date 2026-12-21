# engine/src/glimmer/CMakeLists.txt - Unified Muse-Glimmer 1.5 GGUF + DFlash-2 engine (strata-glimmer)
# HIP RDNA2 helper modules from PR #55 and nc_elastic_hip.hpp are staged in hip/.
if(NOT STRATA_ENABLE_CUDA OR STRATA_HIP_GFX906)
  return()
endif()

# The engine as a library: the standalone strata-glimmer executable and the single `strata` binary link
# the same object, so there is one implementation of this engine, not one per program.
add_library(strata_glimmer STATIC
  glimmer_main.cpp
  glimmer_engine.cu
  glimmer_vision.cpp
  nc_kquant_kernels.cu
)
target_compile_definitions(strata_glimmer PUBLIC STRATA_GLIMMER_LIB=1)
set_source_files_properties(glimmer_vision.cpp PROPERTIES LANGUAGE CUDA)
target_compile_definitions(strata_glimmer PRIVATE STRATA_VISION_CUDA=1)
target_include_directories(strata_glimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include)
add_executable(strata-glimmer glimmer_exe_main.cpp)
strata_utf8_manifest(strata-glimmer)

target_compile_options(strata-glimmer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
option(STRATA_GLIMMER_AVX2 "Enable AVX2/FMA for glimmer_vision.cpp on x86-64" ON)
if(STRATA_GLIMMER_AVX2 AND NOT TRUE)
  if(MSVC)
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()
target_link_libraries(strata_glimmer PRIVATE strata_kernels strata_quant strata_artifact CUDA::cudart CUDA::cuda_driver CUDA::cublas CUDA::cublasLt Threads::Threads)
target_link_libraries(strata-glimmer PRIVATE strata_glimmer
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
