# q4lite HIP tests (Q4-HIP lane): the KEXP routed-expert kernels (src/q4lite/q4_moe.cu), compiled as HIP through Ling's hip_compat shim (wave32 RDNA, gfx1030 .. gfx1201), their CPU
# reference and tests.  Standalone like kexp_tests:
#
#   cmake -S engine/src/q4lite/hip_tests -B build-q4h -G Ninja -DQ4H_HIP_ARCH="gfx1201" -DCMAKE_HIP_COMPILER=<rocm>/llvm/bin/clang++ ...
#   cmake --build build-q4h -j && ctest --test-dir build-q4h --output-on-failure
cmake_minimum_required(VERSION 3.24)
project(q4_hip LANGUAGES C CXX)

set(Q4H_HIP_ARCH "gfx1201" CACHE STRING "HIP architectures (semicolon list)")
set(CMAKE_HIP_ARCHITECTURES ${Q4H_HIP_ARCH})
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(q4_src "${engine_root}/src/q4lite")
set(l32_src "${engine_root}/src/ling32")
set(tests_dir "${engine_root}/tests/q4lite")

set(_zd "${engine_root}/third_party/zstd-dec")
add_library(strata_zstd_dec STATIC
  ${_zd}/common/debug.c ${_zd}/common/entropy_common.c ${_zd}/common/error_private.c ${_zd}/common/fse_decompress.c
  ${_zd}/common/xxhash.c ${_zd}/common/zstd_common.c ${_zd}/decompress/huf_decompress.c ${_zd}/decompress/zstd_ddict.c
  ${_zd}/decompress/zstd_decompress.c ${_zd}/decompress/zstd_decompress_block.c)
target_include_directories(strata_zstd_dec PUBLIC ${_zd} ${_zd}/common ${_zd}/decompress)
target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)

add_library(q4k_core STATIC ${engine_root}/src/artifact/strata_reader.cpp ${engine_root}/src/platform/direct_file.cpp ${q4_src}/q4_moe_cpu.cpp ${l32_src}/ling32_cpu_expert.cpp)
target_include_directories(q4k_core PUBLIC ${engine_root}/include ${q4_src} ${l32_src})
target_link_libraries(q4k_core PUBLIC strata_zstd_dec Threads::Threads)
set_source_files_properties(${l32_src}/ling32_cpu_expert.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties(${q4_src}/q4_moe_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mfma;-ffp-contract=off")

enable_testing()
add_executable(q4_codec_test ${tests_dir}/q4_codec_test.cpp)
target_link_libraries(q4_codec_test PRIVATE q4k_core)
add_test(NAME q4_codec_test COMMAND q4_codec_test ${tests_dir}/data/golden_codec.bin $ENV{Q4_COMPACT_FILE})

set(CMAKE_HIP_STANDARD 17)
enable_language(HIP)
find_package(hip CONFIG REQUIRED)
set(_hc "${engine_root}/include/strata/hip_compat")
# q4_moe.cu's HIP dense path calls the STRATA_RDNA23 guards (q4_rdna23.cu) and the Engine-B prefill release
# (q4_prefill_bw.cu, fail-soft under STRATA_USE_HIP); the full q4lite lane compiles both (q4lite/CMakeLists.txt), the standalone one must too.
set_source_files_properties(${q4_src}/q4_moe.cu ${q4_src}/q4_rdna23.cu ${q4_src}/q4_prefill_bw.cu PROPERTIES LANGUAGE HIP)
add_library(q4h_hip_rt INTERFACE)
target_include_directories(q4h_hip_rt BEFORE INTERFACE "${_hc}" "${engine_root}/include")
target_compile_definitions(q4h_hip_rt INTERFACE STRATA_USE_HIP=1 STRATA_WMMA_GFX11=1)
file(TO_CMAKE_PATH "${_hc}/cuda_runtime.h" _hc_force)
target_compile_options(q4h_hip_rt INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:-include>" "$<$<COMPILE_LANGUAGE:CXX>:${_hc_force}>"
                                            "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_hc_force}>" "$<$<COMPILE_LANGUAGE:HIP>:-w>")
target_link_libraries(q4h_hip_rt INTERFACE hip::host)
add_library(q4k_gpu STATIC ${q4_src}/q4_moe.cu ${q4_src}/q4_rdna23.cu ${q4_src}/q4_prefill_bw.cu)
target_include_directories(q4k_gpu PUBLIC ${engine_root}/include ${q4_src} ${l32_src})
target_link_libraries(q4k_gpu PUBLIC q4k_core q4h_hip_rt)
foreach(_t q4_moe_test q4_moe_bench)
  if(EXISTS ${tests_dir}/${_t}.cpp)
    add_executable(${_t} ${tests_dir}/${_t}.cpp)
    target_link_libraries(${_t} PRIVATE q4k_gpu)
  endif()
endforeach()
if(EXISTS ${tests_dir}/q4_moe_test.cpp)
  add_test(NAME q4_moe_test COMMAND q4_moe_test ${tests_dir}/data/golden_codec.bin $ENV{Q4_COMPACT_FILE})
endif()
