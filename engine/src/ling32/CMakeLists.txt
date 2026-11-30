# strata-ling32: the Ling-3.2-Air (bailing_moe_v3, .strata v1.1) engine.  Standalone like src/hy4flash/run:
#
#   cmake -S engine/src/ling32 -B build-ling32 [-DLING32_CUDA=ON] [-DLING32_CUDA_ARCH=86]
#   cmake --build build-ling32 -j && ctest --test-dir build-ling32 --output-on-failure
#
# LING32_CUDA=OFF builds the CPU parts only (reader, codecs, FWHT, chat template, lookahead ranking, the unit tests); ON adds strata-ling32
# and the kernel tests.  Reuses src/artifact/strata_reader.cpp (the .strata v1.0 / v1.1 reader) and src/quant/sk_codecs.cpp (the S_K codecs).
cmake_minimum_required(VERSION 3.24)
project(strata_ling32 LANGUAGES C CXX)

option(LING32_CUDA "Build the CUDA engine and its kernel tests" OFF)
set(LING32_CUDA_ARCH "86" CACHE STRING "CUDA architectures (semicolon list)")
get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

# --- zstd: the system one, else the bundled decoder (the reader only decompresses) ---
find_library(ZSTD_LIBRARY NAMES zstd libzstd zstd_static)
find_path(ZSTD_INCLUDE_DIR zstd.h)
if(ZSTD_LIBRARY AND ZSTD_INCLUDE_DIR)
  set(_zstd_link "${ZSTD_LIBRARY}")
  set(_zstd_inc "${ZSTD_INCLUDE_DIR}")
else()
  set(_zd "${engine_root}/third_party/zstd-dec")
  if(NOT TARGET strata_zstd_dec)
  add_library(strata_zstd_dec STATIC
    ${_zd}/common/debug.c ${_zd}/common/entropy_common.c ${_zd}/common/error_private.c ${_zd}/common/fse_decompress.c
    ${_zd}/common/xxhash.c ${_zd}/common/zstd_common.c ${_zd}/decompress/huf_decompress.c ${_zd}/decompress/zstd_ddict.c
    ${_zd}/decompress/zstd_decompress.c ${_zd}/decompress/zstd_decompress_block.c)
  target_include_directories(strata_zstd_dec PUBLIC ${_zd} ${_zd}/common ${_zd}/decompress)
  target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
  endif()
  set(_zstd_link strata_zstd_dec)
  set(_zstd_inc "")
endif()

# --- the shared CPU core ---
add_library(ling32_core STATIC
  ${engine_root}/src/artifact/strata_reader.cpp
  ${engine_root}/src/quant/sk_codecs.cpp
  ling32_file.cpp
  ling32_selfcheck.cpp
  ling32_vision.cpp)
target_include_directories(ling32_core PUBLIC ${engine_root}/include ${_zstd_inc})
target_link_libraries(ling32_core PUBLIC ${_zstd_link} Threads::Threads)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
  set_source_files_properties(${engine_root}/src/quant/sk_codecs.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()

add_executable(strata-ling32 ling32_main.cpp)
target_link_libraries(strata-ling32 PRIVATE ling32_core)

enable_testing()
find_package(Python3 COMPONENTS Interpreter)
set(_tests_dir "${engine_root}/tests/ling32")
set(_fixture "${CMAKE_BINARY_DIR}/ling32_fixture.strata")
if(Python3_FOUND)
  add_test(NAME ling32_make_fixture COMMAND ${Python3_EXECUTABLE} -I ${_tests_dir}/ling32_pyref.py make-fixture ${_fixture})
  set_tests_properties(ling32_make_fixture PROPERTIES FIXTURES_SETUP ling32_fixture)
  add_test(NAME ling32_make_codec_vectors COMMAND ${Python3_EXECUTABLE} -I ${_tests_dir}/ling32_pyref.py codec-vectors ${CMAKE_BINARY_DIR}/codec_vectors)
  set_tests_properties(ling32_make_codec_vectors PROPERTIES FIXTURES_SETUP ling32_codec_vectors)
endif()

function(ling32_cpu_test name)
  add_executable(${name} ${_tests_dir}/${name}.cpp)
  target_link_libraries(${name} PRIVATE ling32_core)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME ${name} COMMAND ${name} ${ARGN})
endfunction()

ling32_cpu_test(ling32_reader_test ${_fixture})
ling32_cpu_test(ling32_codec_test ${_tests_dir}/data ${_fixture} ${CMAKE_BINARY_DIR}/codec_vectors)
# picture path: needs Ling-3.2-Air-Vision.strata and the golden set of phaseA-tests/ling32/vision, so it is not a ctest entry; run it by hand (see the test's header)
add_executable(ling32_vision_cpu_test ${_tests_dir}/ling32_vision_cpu_test.cpp)
target_link_libraries(ling32_vision_cpu_test PRIVATE ling32_core)
target_include_directories(ling32_vision_cpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(Python3_FOUND)
  set_tests_properties(ling32_reader_test PROPERTIES FIXTURES_REQUIRED ling32_fixture)
  set_tests_properties(ling32_codec_test PROPERTIES FIXTURES_REQUIRED "ling32_fixture;ling32_codec_vectors")
endif()

if(LING32_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES ${LING32_CUDA_ARCH})
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(ling32_gpu STATIC ling32_kernels.cu ling32_layers.cu ling32_moe_tc.cu ling32_model.cu ling32_engine.cu ling32_vision_gpu.cu ${engine_root}/src/kernels/cuda/mla_latent_attn.cu)
  target_include_directories(ling32_gpu PUBLIC ${engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(ling32_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>)
  target_link_libraries(ling32_gpu PUBLIC ling32_core CUDA::cudart)
  set_target_properties(ling32_gpu PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  target_compile_definitions(strata-ling32 PRIVATE LING32_HAVE_CUDA=1)
  target_link_libraries(strata-ling32 PRIVATE ling32_gpu)
  set_target_properties(strata-ling32 PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_executable(ling32_kernel_test ${_tests_dir}/ling32_kernel_test.cu)
  target_link_libraries(ling32_kernel_test PRIVATE ling32_gpu)
  set_target_properties(ling32_kernel_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_test(NAME ling32_kernel_test COMMAND ling32_kernel_test ${_tests_dir}/data ${_fixture})
  add_executable(ling32_bench ${_tests_dir}/ling32_bench.cu)
  target_link_libraries(ling32_bench PRIVATE ling32_gpu)
  set_target_properties(ling32_bench PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  # Strata's own MLA latent-attention kernel: tests against a float64 reference, and its speed against the original mla_attn
  add_executable(mla_latent_attn_test ${engine_root}/tests/kernels/mla_latent_attn_test.cu)
  target_link_libraries(mla_latent_attn_test PRIVATE ling32_gpu)
  set_target_properties(mla_latent_attn_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_executable(mla_latent_attn_bench ${engine_root}/tests/kernels/mla_latent_attn_bench.cu)
  target_link_libraries(mla_latent_attn_bench PRIVATE ling32_gpu)
  target_include_directories(mla_latent_attn_bench PRIVATE ${engine_root}/src)
  set_target_properties(mla_latent_attn_bench PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_executable(ling32_model_test ${_tests_dir}/ling32_model_test.cu)
  target_link_libraries(ling32_model_test PRIVATE ling32_gpu)
  set_target_properties(ling32_model_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_test(NAME ling32_model_test COMMAND ling32_model_test ${_fixture})
  add_executable(ling32_vision_gpu_test ${_tests_dir}/ling32_vision_gpu_test.cu)
  target_link_libraries(ling32_vision_gpu_test PRIVATE ling32_gpu)
  set_target_properties(ling32_vision_gpu_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_executable(ling32_mm_test ${_tests_dir}/ling32_mm_test.cu)
  target_link_libraries(ling32_mm_test PRIVATE ling32_gpu)
  set_target_properties(ling32_mm_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  add_executable(ling32_forward_test ${_tests_dir}/ling32_forward_test.cu)
  target_link_libraries(ling32_forward_test PRIVATE ling32_gpu)
  set_target_properties(ling32_forward_test PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  set(_ids "5,17,100,42,7,300,12,9,33,2,64,201")
  if(Python3_FOUND)
    add_test(NAME ling32_make_ref COMMAND ${Python3_EXECUTABLE} -I ${_tests_dir}/ling32_pyref.py ref ${_fixture} --ids ${_ids} --out ${CMAKE_BINARY_DIR}/ref)
    set_tests_properties(ling32_make_ref PROPERTIES FIXTURES_REQUIRED ling32_fixture FIXTURES_SETUP ling32_ref)
    add_test(NAME ling32_forward_test_f32 COMMAND ling32_forward_test ${_fixture} ${CMAKE_BINARY_DIR}/ref ${_ids})
    add_test(NAME ling32_forward_test_q8 COMMAND ling32_forward_test ${_fixture} ${CMAKE_BINARY_DIR}/ref ${_ids} --q8)
    set_tests_properties(ling32_forward_test_f32 ling32_forward_test_q8 PROPERTIES FIXTURES_REQUIRED ling32_ref)
    # the real model's head geometry (KDA head dim 128, 512-wide latent) on 2 heads
    set(_wide "${CMAKE_BINARY_DIR}/ling32_wide.strata")
    add_test(NAME ling32_make_wide COMMAND ${Python3_EXECUTABLE} -I ${_tests_dir}/ling32_pyref.py make-fixture ${_wide} --wide)
    add_test(NAME ling32_make_wide_ref COMMAND ${Python3_EXECUTABLE} -I ${_tests_dir}/ling32_pyref.py ref ${_wide} --ids ${_ids} --out ${CMAKE_BINARY_DIR}/ref_wide)
    set_tests_properties(ling32_make_wide PROPERTIES FIXTURES_SETUP ling32_wide)
    set_tests_properties(ling32_make_wide_ref PROPERTIES FIXTURES_REQUIRED ling32_wide FIXTURES_SETUP ling32_wide_ref)
    add_test(NAME ling32_forward_test_wide COMMAND ling32_forward_test ${_wide} ${CMAKE_BINARY_DIR}/ref_wide ${_ids})
    set_tests_properties(ling32_forward_test_wide PROPERTIES FIXTURES_REQUIRED ling32_wide_ref)
  endif()
  if(Python3_FOUND)
    set_tests_properties(ling32_kernel_test ling32_model_test PROPERTIES FIXTURES_REQUIRED ling32_fixture)
  endif()
endif()
