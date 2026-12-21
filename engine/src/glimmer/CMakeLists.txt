# engine/src/glimmer/CMakeLists.txt - Unified Muse-Glimmer 1.5 GGUF + DFlash-2 engine (strata-glimmer)
# HIP RDNA2 helper modules from PR #55 and nc_elastic_hip.hpp are staged in hip/.
# PR #60 (@aiordanescu): the engine builds for CUDA (default) or HIP; a HIP build selects the
# single-device wave32 implementation (hip/glimmer_hip.cu + the hip/ kernel stack) of the same
# GlimmerEngine interface, sharing glimmer_main.cpp, the CPU GlimmerVision and the protocol.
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
if(STRATA_ENABLE_HIP)
  target_compile_definitions(strata_glimmer PRIVATE STRATA_GLIMMER_HIP)
else()
  set_source_files_properties(glimmer_vision.cpp PROPERTIES LANGUAGE CUDA)
  target_compile_definitions(strata_glimmer PRIVATE STRATA_VISION_CUDA=1)
endif()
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

# PR #60: STRATA_MUSE_CPU_FFN moves the tiered layers' Q4_K FFNs to AVX2/OpenMP host work on
# thermal-limited cards (MUSE_CPU_FFN=1 at run time opts in; the tensors must stay pinned).
option(STRATA_MUSE_CPU_FFN "Enable AVX2/OpenMP Muse decode on Linux x86-64" OFF)
if(STRATA_ENABLE_HIP AND STRATA_MUSE_CPU_FFN)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  add_library(glimmer_cpu_ffn STATIC hip/muse_cpu.cpp)
  target_compile_options(glimmer_cpu_ffn PRIVATE -mavx2 -mfma -mf16c)
  target_link_libraries(glimmer_cpu_ffn PRIVATE OpenMP::OpenMP_CXX)
  target_link_libraries(strata_glimmer PRIVATE glimmer_cpu_ffn)
  target_compile_definitions(strata_glimmer PRIVATE STRATA_MUSE_CPU_FFN)
endif()

if(STRATA_ENABLE_HIP)
  target_link_libraries(strata_glimmer PRIVATE strata_quant strata_artifact strata_hip_runtime Threads::Threads)
else()
  target_link_libraries(strata_glimmer PRIVATE strata_kernels strata_quant strata_artifact
    CUDA::cudart CUDA::cuda_driver CUDA::cublas CUDA::cublasLt Threads::Threads)
endif()
target_link_libraries(strata-glimmer PRIVATE strata_glimmer)
if(MSVC)
  target_link_options(strata-glimmer PRIVATE /STACK:33554432)
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# PR #60 host tests: sampling, prefix, tier, protocol (and cpu_ffn with STRATA_MUSE_CPU_FFN).
# Assertions stay enabled in Release (-UNDEBUG after the toolchain's -DNDEBUG).
if(STRATA_ENABLE_HIP AND STRATA_BUILD_TESTS)
  set(_glimmer_tests sampling prefix tier protocol)
  if(STRATA_MUSE_CPU_FFN)
    list(APPEND _glimmer_tests cpu_ffn)
  endif()
  foreach(test IN LISTS _glimmer_tests)
    add_executable(glimmer_${test}_test ../../tests/muse_${test}.cpp)
    target_include_directories(glimmer_${test}_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_features(glimmer_${test}_test PRIVATE cxx_std_17)
    target_compile_options(glimmer_${test}_test PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>)
    add_test(NAME glimmer_${test} COMMAND glimmer_${test}_test)
  endforeach()
  set_tests_properties(glimmer_protocol PROPERTIES
    PASS_REGULAR_EXPRESSION "DONE 16 32 125[.]0 500[.]0 length 7 11 19")
  if(STRATA_MUSE_CPU_FFN)
    target_compile_options(glimmer_cpu_ffn_test PRIVATE -mavx2 -mfma -mf16c)
    target_link_libraries(glimmer_cpu_ffn_test PRIVATE OpenMP::OpenMP_CXX)
    set_tests_properties(glimmer_cpu_ffn PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  endif()
endif()
