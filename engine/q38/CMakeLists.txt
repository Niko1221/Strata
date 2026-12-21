# Standalone companion for Control's qwen38_dense runner. The integrated
# engine still uses the library target when this directory is added below it.
cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(strata_q38_runner LANGUAGES C CXX CUDA)
  set(Q38_STANDALONE ON)
endif()
# Dense Q38 CUDA engine in the fork's dedicated area of the official engine
# tree.  Built only when STRATA_ENABLE_Q38 is on and linked into `strata`'s
# family switch (engine/src/program/generate.cpp).
enable_language(C)
set(Q38_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(Q38_SRC ${Q38_DIR}/src)
set(Q38_ENGINE ${Q38_DIR}/..)
# Q38 uses C++20 nested namespaces (`namespace strata::qwen38`) in CUDA and
# host sources; the stock engine build leaves the standard unset, so set it
# explicitly here (this is what the fork's standalone Q38 CMake did).
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# The official cuda.cmake creates CUDA::* imported targets inside a function
# scope, so they are not visible here; import them in this directory as well.
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
set(Q38_HOST_LIBS Threads::Threads)
if(WIN32)
  list(APPEND Q38_HOST_LIBS psapi)
endif()
set(Q38_CUDA_LIBS CUDA::cudart CUDA::cublas)
if(TARGET CUDA::cublasLt)
  list(APPEND Q38_CUDA_LIBS CUDA::cublasLt)
elseif(TARGET CUDA::cublas_lt)
  list(APPEND Q38_CUDA_LIBS CUDA::cublas_lt)
endif()

# The spin8 reference profile moved with the fork data into terminal/data.
file(READ ${Q38_ENGINE}/../terminal/data/spin8/reference.profile Q38_PROFILE_HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," Q38_PROFILE_BYTES "${Q38_PROFILE_HEX}")
configure_file(${Q38_SRC}/reference_profile.hpp.in ${CMAKE_CURRENT_BINARY_DIR}/reference_profile.hpp @ONLY)

add_library(q38_spin8 STATIC
  ${Q38_SRC}/spin8/src/spin8.cpp
  ${Q38_SRC}/spin8/third_party/sha256/sha256.c)
target_include_directories(q38_spin8 PUBLIC
  ${Q38_SRC}/spin8/include ${Q38_SRC}/spin8/third_party/sha256)
target_compile_options(q38_spin8 PRIVATE $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/std:c++20>)

if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
  set(Q38_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
else()
  set(Q38_CUDA_ARCHS "86-real;120-real;120-virtual")
endif()
if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.5)
  set(Q38_CUDA135_NATIVE_DEF STRATA_Q38_CUDA135_NATIVE=1)
else()
  set(Q38_CUDA135_NATIVE_DEF STRATA_Q38_CUDA135_NATIVE=0)
endif()

add_library(strata_q38_ops STATIC
  ${Q38_SRC}/ops.cu
  ${Q38_SRC}/prefill_gemm.cu
  ${Q38_ENGINE}/src/kernels/cuda/fused_gdn.cu)
target_include_directories(strata_q38_ops PUBLIC
  ${Q38_DIR}/include ${Q38_SRC} ${Q38_ENGINE}/include)
target_compile_definitions(strata_q38_ops PUBLIC NOMINMAX ${Q38_CUDA135_NATIVE_DEF})
target_link_libraries(strata_q38_ops PUBLIC ${Q38_CUDA_LIBS})
set_target_properties(strata_q38_ops PROPERTIES CUDA_ARCHITECTURES "${Q38_CUDA_ARCHS}")
# MSVC host + nvcc: CMake's CUDA_STANDARD does not emit -std; pass it
# explicitly so C++20 nested namespaces (strata::qwen38) compile.
target_compile_options(strata_q38_ops PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-std=c++20>
  $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/std:c++20>)

add_library(strata_q38_kv STATIC
  ${Q38_SRC}/kv.cu
  ${Q38_SRC}/kv_config.cpp
  ${Q38_SRC}/adapters/upstream/native_attention_bridge.cpp)
target_include_directories(strata_q38_kv PRIVATE
  ${Q38_SRC}/tqcodec/include ${Q38_SRC}/tqcodec/src ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(strata_q38_kv PUBLIC strata_q38_ops q38_spin8)
set_target_properties(strata_q38_kv PROPERTIES CUDA_ARCHITECTURES "${Q38_CUDA_ARCHS}")
target_compile_options(strata_q38_kv PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-std=c++20;--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>
  $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/std:c++20>)

# The entry point itself: strata::qwen38::run(int,char**).
if(Q38_STANDALONE)
  add_executable(strata_q38 src/engine.cu)
  set_target_properties(strata_q38 PROPERTIES OUTPUT_NAME "strata-q38")
  target_compile_definitions(strata_q38 PRIVATE STRATA_Q38_STANDALONE=1)
  add_executable(q38_hardware_test EXCLUDE_FROM_ALL src/hardware_test.cu)
  target_link_libraries(q38_hardware_test PRIVATE strata_q38_kv ${Q38_HOST_LIBS})
  set_target_properties(q38_hardware_test PROPERTIES CUDA_ARCHITECTURES "${Q38_CUDA_ARCHS}")
else()
  add_library(strata_q38 STATIC src/engine.cu)
endif()
target_link_libraries(strata_q38 PUBLIC strata_q38_kv ${Q38_HOST_LIBS})
set_target_properties(strata_q38 PROPERTIES CUDA_ARCHITECTURES "${Q38_CUDA_ARCHS}")
target_compile_definitions(strata_q38 PUBLIC STRATA_ENABLE_Q38=1)
# Attach to the main engine: its family switch includes qwen38/engine.hpp and calls run()
# under STRATA_ENABLE_Q38, so the header directory, the definition and the symbol must reach it.
if(TARGET strata)
  target_include_directories(strata PRIVATE ${Q38_DIR}/include)
  target_link_libraries(strata PRIVATE strata_q38)
endif()
target_compile_options(strata_q38 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-std=c++20>
  $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/std:c++20>)
if(Q38_STANDALONE)
  if(NOT CMAKE_CUDA_COMPILER_VERSION MATCHES "^13[.]5[.]" OR NOT CUDAToolkit_VERSION MATCHES "^13[.]5[.]")
    message(FATAL_ERROR "Standalone Q38 requires CUDA 13.5 compiler and toolkit")
  endif()
  enable_testing()
  add_library(q38_dialect_reference STATIC src/tqcodec/src/dialects.cpp)
  target_include_directories(q38_dialect_reference PUBLIC src/tqcodec/include)
  if(MSVC)
    target_compile_options(q38_dialect_reference PRIVATE /fp:strict)
  else()
    target_compile_options(q38_dialect_reference PRIVATE -fno-fast-math -ffp-contract=off)
  endif()
  foreach(test IN ITEMS kv_numerics prefill_wmma_test prefill_gemm_test)
    add_executable(q38_${test} src/${test}.cu)
    target_compile_options(q38_${test} PRIVATE -std=c++20)
    target_link_libraries(q38_${test} PRIVATE strata_q38_ops)
    add_test(NAME ${test} COMMAND q38_${test})
  endforeach()
  target_include_directories(q38_kv_numerics PRIVATE src/tqcodec/src)
  target_compile_options(q38_kv_numerics PRIVATE --fmad=false --ftz=false --prec-div=true --prec-sqrt=true)
  target_link_libraries(q38_kv_numerics PRIVATE strata_q38_kv q38_dialect_reference ${Q38_HOST_LIBS})
endif()

# No CUDA device or model is needed for the input, framing and host-limit checks.
if(Q38_STANDALONE OR STRATA_BUILD_TESTS)
  foreach(_check IN ITEMS input_reader protocol resources)
    add_executable(q38_${_check}_test src/${_check}_test.cpp)
    target_include_directories(q38_${_check}_test PRIVATE ${Q38_ENGINE}/include)
    target_link_libraries(q38_${_check}_test PRIVATE ${Q38_HOST_LIBS})
    add_test(NAME q38_${_check} COMMAND q38_${_check}_test)
    set_tests_properties(q38_${_check} PROPERTIES TIMEOUT 30)
  endforeach()
endif()
