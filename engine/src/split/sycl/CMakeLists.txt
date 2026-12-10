# strata-split-sycl-2: the SYCL build of the all-cards split engine (sFNX, MIT, Copyright (c) 2026 John Fink; third_party/sfnx/NOTICE.md) for
# Intel Arc Pro cards, two cards, every layer split across both (the same engine as ../src, built for Level Zero GPUs).  Adapted from Intel's
# migration (pull request #7103, glorysdj) of the CUDA sources onto this tree: the shipping SYCL engine (engine/sycl) is not touched and does not
# depend on anything here.
#
# OFF by default and standalone: nothing in the root build refers to this directory.  Configure it by itself with the oneAPI compiler:
#
#   cmake -S engine/src/split/sycl -B build-split-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx
#   cmake --build build-split-sycl
#
# README.md beside this file says how to run it with one or two cards.  Linux uses oneMKL for the dense prompt products (-qmkl=sequential);
# Windows, which has no oneMKL in the toolchain, uses the engine's own XMX GEMM (engine/sycl/src/prefill/xmx_dense_gemm.dp.cpp, compiled in
# unchanged) and a plain tiled f32 kernel (STRATA_SPLIT_SYCL_NO_ONEMKL; ON by default there).
#
# The quantized dot products are Strata's own (src/qdot.dp.hpp, from the block formats in strata-quant-common.h); no ggml header is on the include path.
cmake_minimum_required(VERSION 3.20)
project(strata_split_sycl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)
enable_testing()

get_filename_component(_ss ${CMAKE_CURRENT_SOURCE_DIR} ABSOLUTE)
get_filename_component(_sp "${_ss}/.." ABSOLUTE)                  # engine/src/split: the CUDA sources, the data files, the host code both builds share
get_filename_component(_eng "${_ss}/../../.." ABSOLUTE)           # engine/
set(_quant_inc ${_eng}/include)                                   # strata/quant/strata-quant-common.h, strata/quant/dot.hpp
set(_sycl_inc ${_eng}/sycl/include)                               # dpct/, strata/kprof.hpp, strata/sycl_doorbell.hpp, strata/ze_abi.hpp, ...
if(NOT EXISTS ${_quant_inc}/strata/quant/strata-quant-common.h OR NOT EXISTS ${_sycl_inc}/dpct/dpct.hpp)
  message(FATAL_ERROR "strata_split_sycl: build from a Strata source tree (engine/include and engine/sycl/include were not found next to engine/src/split)")
endif()

if(WIN32)
  set(_no_mkl_default ON)
else()
  set(_no_mkl_default OFF)
endif()
option(STRATA_SPLIT_SYCL_NO_ONEMKL "Build without oneMKL (dense prompt products on the engine's own XMX / tiled kernels)" ${_no_mkl_default})

# -------------------------------------------------------------- compile flags
set(_dev_flags -fsycl -fsycl-device-code-split=per_kernel -Wno-deprecated-declarations -Wno-unused-command-line-argument)
set(_defs FNX_NCARD=2 FNX_27B=0 FNX_HOSTRING=1 FNX_HIP=0 FNX_SYCL=1 FNX_ARCH=86 FNX_DIR="${_sp}")
if(STRATA_SPLIT_SYCL_NO_ONEMKL)
  list(APPEND _defs FNX_ONEMKL=0)
else()
  list(APPEND _defs FNX_ONEMKL=1)
endif()
set(_incs ${_ss}/src ${_ss}/tools ${_sp}/src ${_sp}/tools ${_quant_inc} ${_sycl_inc})

# the engine's kernels, nine parts so the build runs in parallel (as ../CMakeLists.txt does for kernels.cu)
set(_kparts "")
foreach(_p RANGE 0 8)
  set(_f ${CMAKE_CURRENT_BINARY_DIR}/kernels_p${_p}.dp.cpp)
  file(GENERATE OUTPUT ${_f} CONTENT "#define FNX_KPART ${_p}\n#include \"${_ss}/src/kernels.dp.cpp\"\n")
  set_source_files_properties(${_f} PROPERTIES GENERATED TRUE)
  list(APPEND _kparts ${_f})
endforeach()

set(_engine_src
    ${_sp}/src/gguf.cpp ${_ss}/src/batch.cpp
    ${_ss}/src/model.dp.cpp ${_ss}/src/store_sycl.cpp ${_ss}/src/df2_sycl.cpp ${_ss}/src/session.cpp
    ${_ss}/src/moe_mma.dp.cpp ${_ss}/src/engine.dp.cpp ${_ss}/src/engine_common.dp.cpp ${_ss}/src/prefill.dp.cpp
    ${_kparts})
if(STRATA_SPLIT_SYCL_NO_ONEMKL)
  list(APPEND _engine_src ${_eng}/sycl/src/prefill/xmx_dense_gemm.dp.cpp)
endif()

add_library(strata_split_sycl_engine OBJECT ${_engine_src})
target_include_directories(strata_split_sycl_engine PUBLIC ${_incs})
target_compile_definitions(strata_split_sycl_engine PUBLIC ${_defs})
target_compile_options(strata_split_sycl_engine PUBLIC ${_dev_flags} -O1)
if(NOT STRATA_SPLIT_SYCL_NO_ONEMKL)
  target_compile_options(strata_split_sycl_engine PUBLIC -qmkl=sequential)
  target_link_options(strata_split_sycl_engine PUBLIC -qmkl=sequential)
endif()
target_link_options(strata_split_sycl_engine PUBLIC -fsycl -fsycl-device-code-split=per_kernel)
if(NOT WIN32)
  target_link_options(strata_split_sycl_engine PUBLIC -Wl,--gc-sections)
endif()
target_link_libraries(strata_split_sycl_engine PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

# the engine process (the line protocol serve/server.py speaks), two cards
add_executable(strata-split-sycl-2 ${_ss}/tools/sfnx.cpp $<TARGET_OBJECTS:strata_split_sycl_engine>)
target_link_libraries(strata-split-sycl-2 PRIVATE strata_split_sycl_engine)

# -------------------------------------------------------------- tests (one or two cards; none needs a model unless it says so)
function(strata_split_sycl_test name src)
  add_executable(${name} ${src} $<TARGET_OBJECTS:strata_split_sycl_engine> ${ARGN})
  target_link_libraries(${name} PRIVATE strata_split_sycl_engine)
endfunction()

# the quantized decode dots against the quant layer's references: one card, no model.  The reference is the existing strata_quant sources, compiled
# here as they are (dot_ref and dequant_row; no ggml header is involved on this side either)
set(_quant_ref ${_eng}/src/quant/types.cpp ${_eng}/src/quant/isa.cpp ${_eng}/src/quant/dispatch.cpp ${_eng}/src/quant/selfcheck.cpp
               ${_eng}/src/quant/act_ref.cpp ${_eng}/src/quant/dot_generic.cpp ${_eng}/src/quant/dequant.cpp)
add_executable(split_sycl_qdot_test ${_ss}/tools/sycl_qdot_test.cpp ${_quant_ref})
target_include_directories(split_sycl_qdot_test PRIVATE ${_incs} ${_eng}/src/quant)
target_compile_definitions(split_sycl_qdot_test PRIVATE ${_defs})
# the SYCL flags and the force-included port header are for the test's own source only; the quant layer's files stay plain C++
set_source_files_properties(${_ss}/tools/sycl_qdot_test.cpp PROPERTIES COMPILE_OPTIONS "${_dev_flags};-O2")
target_link_options(split_sycl_qdot_test PRIVATE -fsycl -fsycl-device-code-split=per_kernel)
if(NOT MSVC AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set_source_files_properties(${_eng}/src/quant/dot_generic.cpp ${_eng}/src/quant/act_ref.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
target_link_libraries(split_sycl_qdot_test PRIVATE Threads::Threads)
add_test(NAME split_sycl_qdot_test COMMAND split_sycl_qdot_test)
set_tests_properties(split_sycl_qdot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

# the engine's own launchers of the quantized products, and its small kernels (router, Q8_0 dense, the int8 attention MMA), on one card (two when there are
# two), against the quant layer / a CPU reference: no model
strata_split_sycl_test(split_sycl_kernel_test ${_ss}/tools/sycl_kernel_test.cpp)
strata_split_sycl_test(split_sycl_launch_test ${_ss}/tools/sycl_launch_test.cpp ${_quant_ref})
target_include_directories(split_sycl_launch_test PRIVATE ${_eng}/src/quant)
if(NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set_source_files_properties(${_eng}/src/quant/dot_generic.cpp ${_eng}/src/quant/act_ref.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
# which tensor types a GGUF holds and whether the engine's reader knows them (header only, plain C++)
add_executable(split_sycl_gguf_types ${_ss}/tools/sycl_gguf_types.cpp)

# Intel's two-card checks (built here, run on two cards, not ctest): the cross-card copy / event latencies of the host ring, and the per-card model load probe
strata_split_sycl_test(split_sycl_ring_test ${_ss}/tools/sycl_ring_test.cpp)
strata_split_sycl_test(split_sycl_model_probe ${_ss}/tools/sycl_model_probe.cpp)
add_test(NAME split_sycl_kernel_test COMMAND split_sycl_kernel_test)
add_test(NAME split_sycl_launch_test COMMAND split_sycl_launch_test)

# the INT8 prompt ring (FNX_PF_RING_Q8) and the cross-queue event handshake, on one card, no model
add_executable(split_sycl_ring_q8_test ${_ss}/tools/sycl_ring_q8_test.cpp)
target_include_directories(split_sycl_ring_q8_test PRIVATE ${_incs})
target_compile_definitions(split_sycl_ring_q8_test PRIVATE ${_defs})
target_compile_options(split_sycl_ring_q8_test PRIVATE ${_dev_flags} -O1)
target_link_options(split_sycl_ring_q8_test PRIVATE -fsycl -fsycl-device-code-split=per_kernel)
target_link_libraries(split_sycl_ring_q8_test PRIVATE Threads::Threads)
add_test(NAME split_sycl_ring_q8_test COMMAND split_sycl_ring_q8_test)
set_tests_properties(split_sycl_ring_q8_test PROPERTIES TIMEOUT 600)
