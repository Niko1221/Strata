cmake_minimum_required(VERSION 3.20)
project(strata_glimmer15 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(GLIMMER_CUDA "Build CUDA 13 objects without running any CUDA program" ON)
set(MODELS "" CACHE PATH "Root with packed-int4{,-assistant}")
set(JSON_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
find_package(OpenSSL REQUIRED)
find_package(OpenMP REQUIRED)
add_library(glimmer_weights glimmer/weights/loader.cpp glimmer/weights/repack.cpp)
target_include_directories(glimmer_weights PUBLIC . PRIVATE ${JSON_INCLUDE})
target_link_libraries(glimmer_weights PRIVATE OpenSSL::Crypto PUBLIC OpenMP::OpenMP_CXX)
target_compile_options(glimmer_weights PRIVATE -Wall -Wextra -Wpedantic)
add_executable(check_weights tests/reference/check.cpp)
target_link_libraries(check_weights PRIVATE glimmer_weights)
target_compile_options(check_weights PRIVATE -Wall -Wextra -ffp-contract=off)
add_executable(check_layout tests/reference/layout.cpp)
target_link_libraries(check_layout PRIVATE glimmer_weights)
enable_testing()
add_library(glimmer_host runner/control.cpp runner/request.cpp)
target_include_directories(glimmer_host PUBLIC . PRIVATE ${JSON_INCLUDE})
add_executable(test_requests tests/test_requests.cpp)
target_link_libraries(test_requests PRIVATE glimmer_host)
add_test(NAME requests COMMAND test_requests)
add_test(NAME layout COMMAND check_layout)
set_tests_properties(layout PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;CUDA_VISIBLE_DEVICES=")
if(MODELS)
  add_test(NAME weights COMMAND check_weights ${MODELS})
  set_tests_properties(weights PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=8;CUDA_VISIBLE_DEVICES=")
endif()
if(GLIMMER_CUDA)
  find_program(NVCC nvcc REQUIRED)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Target GPU (86 for Ampere sm_86, 89 for Ada sm_89)")
  if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "86" AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "89")
    message(FATAL_ERROR "This backend targets sm_86 or sm_89")
  endif()
  execute_process(COMMAND ${NVCC} --version OUTPUT_VARIABLE version COMMAND_ERROR_IS_FATAL ANY)
  if(NOT version MATCHES "release 13[.]")
    message(FATAL_ERROR "Expected CUDA 13")
  endif()
  get_filename_component(bin ${NVCC} DIRECTORY)
  file(GLOB attn_headers CONFIGURE_DEPENDS glimmer/kernels/attn*.cuh)
  set(flags -arch=sm_${CMAKE_CUDA_ARCHITECTURES} -std=c++17 -I${bin}/../include/cccl -I${CMAKE_CURRENT_SOURCE_DIR} -Xptxas=-v)
  add_custom_command(OUTPUT runtime.o COMMAND ${NVCC} ${flags} -c ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/runtime/base.cu -o runtime.o
    DEPENDS glimmer/runtime/base.cu glimmer/runtime/graph.cuh glimmer/runtime/transport.cuh glimmer/draft/conv.cuh glimmer/weights/layout.hpp)
  add_custom_command(OUTPUT glimmer_probe COMMAND ${NVCC} ${flags} -L${bin}/../lib ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/runtime/probe.cu -o glimmer_probe
    DEPENDS glimmer/runtime/probe.cu)
  add_custom_target(sm86 ALL DEPENDS runtime.o glimmer_probe)
endif()
if(GLIMMER_CUDA)
  add_custom_command(OUTPUT linear.o
    COMMAND ${NVCC} ${flags} -O3 -c ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/kernels/linear.cu -o linear.o
    DEPENDS glimmer/kernels/linear.cu glimmer/kernels/linear_turbo.cuh glimmer/kernels/linear_narrow.cuh glimmer/kernels/linear_prefill.cuh glimmer/kernels/linear.cuh glimmer/weights/layout.hpp)
  add_custom_command(OUTPUT test_block_b_linear
    COMMAND ${NVCC} ${flags} -O3 -I${JSON_INCLUDE} -Xcompiler=-ffp-contract=off -L${bin}/../lib
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_block_b_linear.cu linear.o $<TARGET_FILE:glimmer_weights>
      -lgomp -lcrypto -o test_block_b_linear
    DEPENDS tests/test_block_b_linear.cu tests/parity/dense_replay.cuh glimmer/kernels/linear.cuh linear.o glimmer_weights)
  add_custom_target(block_b ALL DEPENDS test_block_b_linear)
endif()

if(GLIMMER_CUDA)
  set(c_objects)
  foreach(unit kernels/attn_prep kernels/attn_sm86 kernels/norm_quant_sm86 prefill/attention target/target_engine)
    get_filename_component(name ${unit} NAME)
    add_custom_command(OUTPUT ${name}.o
      COMMAND ${NVCC} ${flags} -c ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/${unit}.cu -o ${name}.o
      DEPENDS glimmer/${unit}.cu ${attn_headers} glimmer/kernels/attn_prep.cuh glimmer/kernels/norm_internal.cuh glimmer/target/target_engine.hpp)
    list(APPEND c_objects ${name}.o)
  endforeach()
  add_custom_command(OUTPUT test_block_c_target
    COMMAND ${NVCC} ${flags} -O3 -I${JSON_INCLUDE} -L${bin}/../lib ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_block_c_target.cu ${c_objects} -o test_block_c_target
    DEPENDS tests/test_block_c_target.cu tests/parity/fast_control.cuh ${c_objects})
  add_custom_target(block_c ALL DEPENDS test_block_c_target)
endif()

if(GLIMMER_CUDA)
  set(de_objects)
  file(GLOB de_headers CONFIGURE_DEPENDS glimmer/draft/*.hpp glimmer/tp/*.hpp)
  foreach(src glimmer/draft/dflash_engine glimmer/draft/spec_commit glimmer/selector/selector_sm86 glimmer/tp/tp_collectives tests/test_block_de)
    get_filename_component(obj ${src} NAME)
    add_custom_command(OUTPUT ${obj}.o COMMAND ${NVCC} ${flags} -O3 -I${JSON_INCLUDE} -c ${CMAKE_CURRENT_SOURCE_DIR}/${src}.cu -o ${obj}.o DEPENDS ${src}.cu ${de_headers} ${attn_headers} glimmer/kernels/linear.cuh glimmer/runtime/graph.cuh)
    list(APPEND de_objects ${obj}.o)
  endforeach()
  add_custom_command(OUTPUT tp_probe COMMAND ${NVCC} ${flags} -L${bin}/../lib ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/tp/tp_probe.cu -o tp_probe DEPENDS glimmer/tp/tp_probe.cu)
  add_custom_command(OUTPUT test_block_de COMMAND ${NVCC} ${flags} -L${bin}/../lib ${de_objects} -o test_block_de DEPENDS ${de_objects})
  add_custom_target(block_de ALL DEPENDS test_block_de tp_probe)
endif()

if(GLIMMER_CUDA)
  set(GLIMMER_LT_ROOT "" CACHE PATH "Optional CUDA 13 cuBLASLt root for prefill comparisons")
  if(GLIMMER_LT_ROOT)
    unset(lt_library CACHE)
    find_library(lt_library NAMES libcublasLt.so.13 libcublasLt.so.12 cublasLt
      PATHS "${GLIMMER_LT_ROOT}/lib" "${GLIMMER_LT_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
    get_filename_component(lt_dir "${lt_library}" DIRECTORY)
    # A separate Lt toolkit must not override nvcc's own runtime headers.
    set(lt_flags -DGLIMMER_USE_LT -I${bin}/../include -I${GLIMMER_LT_ROOT}/include)
    set(lt_link -Xlinker=${lt_library} -Xlinker=-rpath -Xlinker=${lt_dir})
  endif()
  file(GLOB pp_headers CONFIGURE_DEPENDS glimmer/prefill/*.hpp)
  add_custom_command(OUTPUT pp_linear.o
    COMMAND ${NVCC} ${flags} ${lt_flags} -O3 -c ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/prefill/linear.cu -o pp_linear.o
    DEPENDS glimmer/prefill/linear.cu ${pp_headers} glimmer/kernels/linear.cuh glimmer/weights/layout.hpp)
  add_custom_command(OUTPUT pp_transport.o
    COMMAND ${NVCC} ${flags} -O3 -c ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/prefill/transport.cu -o pp_transport.o
    DEPENDS glimmer/prefill/transport.cu glimmer/prefill/transport.hpp)
  set(inference_objects ${de_objects} pp_linear.o pp_transport.o)
  list(REMOVE_ITEM inference_objects test_block_de.o)
  add_custom_command(OUTPUT glimmer_runner
    COMMAND ${NVCC} ${flags} -O3 -Xcompiler=-fopenmp -L${bin}/../lib ${CMAKE_CURRENT_SOURCE_DIR}/runner/glimmer_runner.cu
      linear.o ${c_objects} ${inference_objects} $<TARGET_FILE:glimmer_weights> $<TARGET_FILE:glimmer_host> -lgomp -lcrypto ${lt_link} -o glimmer_runner
    DEPENDS glimmer_host runner/control.hpp runner/request.hpp runner/glimmer_runner.cu runner/prefill_bench.cuh ${pp_headers} glimmer/kernels/linear.cuh glimmer/weights/weights.hpp
      ${de_headers} glimmer/target/target_engine.hpp linear.o ${c_objects} ${inference_objects} glimmer_weights)
  add_custom_target(runner ALL DEPENDS glimmer_runner tp_probe)
  add_dependencies(runner block_b block_c block_de)
endif()
