# Standalone test build of the Qwen4 token mixers (q4_gdn / q4_attn on the Flash-Next kernels at the q4_lite geometry).  Not part of the main CMake.
#   cmake -S engine/src/q4lite/attn_tests -B build -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build -j
cmake_minimum_required(VERSION 3.18)
project(q4_attn_tests LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(ENGINE ${CMAKE_CURRENT_LIST_DIR}/../../..)

set(STRATA_GEOMETRY "q4_lite" CACHE STRING "" FORCE)
include(${ENGINE}/cmake/strata_geometry.cmake)

set(K ${ENGINE}/src/kernels/cuda)
add_library(q4k STATIC
  ${K}/qsa.cu ${K}/qsa_decode_attn.cu ${K}/qsa_prompt_attn.cu ${K}/qsa_select.cu ${K}/qsa_pattn.cu
  ${K}/fused_gdn.cu ${K}/verify_kernels.cu ${K}/rope.cu ${K}/kv_q8.cu ${K}/kv_q4.cu ${K}/kv_stream.cu
  ${K}/native_rope.cu ${K}/native_qsa.cu ${K}/native_qsa_indexer.cu ${K}/native_qsa_score.cu
  ${ENGINE}/src/prefill/gdn_chunk.cu
  ${ENGINE}/src/q4lite/q4_gdn.cu ${ENGINE}/src/q4lite/q4_attn.cu)
target_include_directories(q4k PUBLIC ${ENGINE}/include ${ENGINE}/third_party/ggml)
target_compile_definitions(q4k PUBLIC STRATA_GDN_PAIR_GROUPED=1)
# the pinned-arithmetic adapters are built with fast math in the engine (strata_gpu_engine.cmake)
set_source_files_properties(${K}/native_rope.cu ${K}/native_qsa.cu ${K}/native_qsa_indexer.cu ${K}/native_qsa_score.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")

add_executable(q4_attn_test ${ENGINE}/tests/q4lite/q4_attn_test.cu)
target_link_libraries(q4_attn_test PRIVATE q4k)
