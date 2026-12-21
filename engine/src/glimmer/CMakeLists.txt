# engine/src/glimmer/CMakeLists.txt - Unified Muse-Glimmer 1.5 GGUF + DFlash-2 engine (strata-glimmer)
# HIP RDNA2 helper modules from PR #55 and nc_elastic_hip.hpp are staged in hip/.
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
target_compile_options(strata_glimmer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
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

target_link_libraries(strata_glimmer PRIVATE strata_quant strata_artifact Threads::Threads)
if(STRATA_ENABLE_HIP)
  target_link_libraries(strata_glimmer PRIVATE strata_hip_runtime)
  target_compile_definitions(strata_glimmer PRIVATE STRATA_GLIMMER_HIP)
  option(STRATA_MUSE_CPU_FFN "Enable AVX2/OpenMP Muse decode on Linux x86-64" OFF)
  if(STRATA_MUSE_CPU_FFN)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    add_library(glimmer_cpu_ffn STATIC hip/muse_cpu.cpp)
    target_compile_options(glimmer_cpu_ffn PRIVATE -mavx2 -mfma -mf16c)
    target_link_libraries(glimmer_cpu_ffn PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(strata_glimmer PRIVATE glimmer_cpu_ffn)
    target_compile_definitions(strata_glimmer PRIVATE STRATA_MUSE_CPU_FFN)
  endif()
else()
  target_link_libraries(strata_glimmer PRIVATE strata_kernels CUDA::cudart CUDA::cuda_driver CUDA::cublas CUDA::cublasLt)
endif()

target_link_libraries(strata-glimmer PRIVATE strata_glimmer strata_quant strata_artifact Threads::Threads)
if(STRATA_ENABLE_HIP)
  target_link_libraries(strata-glimmer PRIVATE strata_hip_runtime)
  if(STRATA_MUSE_CPU_FFN)
    target_link_libraries(strata-glimmer PRIVATE glimmer_cpu_ffn)
    target_compile_definitions(strata-glimmer PRIVATE STRATA_MUSE_CPU_FFN)
  endif()
else()
  target_link_libraries(strata-glimmer PRIVATE strata_kernels CUDA::cudart CUDA::cuda_driver CUDA::cublas CUDA::cublasLt)
endif()
if(MSVC)
  target_link_options(strata-glimmer PRIVATE /STACK:33554432)
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# The CUDA kernel suite (glimmer_unit_tests) is wired in engine/CMakeLists.txt beside muse_unit_tests
# (STRATA_BUILD_UNIT_TESTS); the PR's copy of it here would double-define the target and the ctest name.
# HIP host tests below follow the PR #60 wiring.
if(STRATA_ENABLE_HIP AND STRATA_BUILD_TESTS)
  set(_glimmer_tests sampling prefix tier protocol)
  if(STRATA_MUSE_CPU_FFN)
    list(APPEND _glimmer_tests cpu_ffn)
  endif()
  foreach(test IN LISTS _glimmer_tests)
    add_executable(glimmer_${test}_test ../../tests/muse_${test}.cpp)
    target_include_directories(glimmer_${test}_test PRIVATE ../../include)
    target_compile_options(glimmer_${test}_test PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>)
    add_test(NAME glimmer_${test} COMMAND glimmer_${test}_test)
  endforeach()
  # The shared test pins the live museglimmer header by default (muse_prefix_test in engine/CMakeLists.txt);
  # this target selects the hip/ fork that the HIP engine actually calls.
  target_compile_definitions(glimmer_prefix_test PRIVATE MUSE_PREFIX_HEADER="../src/glimmer/hip/muse_prefix.hpp")
  set_tests_properties(glimmer_protocol PROPERTIES
    PASS_REGULAR_EXPRESSION "DONE 16 32 125[.]0 500[.]0 length 7 11 19")
  if(STRATA_MUSE_CPU_FFN)
    target_compile_options(glimmer_cpu_ffn_test PRIVATE -mavx2 -mfma -mf16c)
    target_link_libraries(glimmer_cpu_ffn_test PRIVATE OpenMP::OpenMP_CXX)
    set_tests_properties(glimmer_cpu_ffn PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  endif()
endif()
