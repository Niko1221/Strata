# q4lite KEXP tests: the Qwen4 routed-expert kernels (src/q4lite/q4_moe.cu), their CPU reference and the codec tests.  Standalone like src/ling32:
#
#   cmake -S engine/src/q4lite/kexp_tests -B build-q4k [-DQ4K_CUDA=ON] [-DQ4K_CUDA_ARCH="60;61;70;75;80;86;89"]
#   cmake --build build-q4k -j && ctest --test-dir build-q4k --output-on-failure
#
# Q4K_CUDA=OFF builds the CPU parts only (q4_codec_test, q4_file_test).  Environment for the file tests: Q4_COMPACT_FILE=<Qwen4-35B-A3B-Compact.strata> (skipped when unset).
cmake_minimum_required(VERSION 3.24)
project(q4_kexp LANGUAGES C CXX)

option(Q4K_CUDA "Build the CUDA kernels and their tests" OFF)
set(Q4K_CUDA_ARCH "86" CACHE STRING "CUDA architectures (semicolon list)")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(q4_src "${engine_root}/src/q4lite")
set(l32_src "${engine_root}/src/ling32")
set(tests_dir "${engine_root}/tests/q4lite")

# --- zstd: the system one, else the bundled decoder (the reader only decompresses) ---
find_library(ZSTD_LIBRARY NAMES zstd libzstd zstd_static)
find_path(ZSTD_INCLUDE_DIR zstd.h)
if(ZSTD_LIBRARY AND ZSTD_INCLUDE_DIR)
  set(_zstd_link "${ZSTD_LIBRARY}")
  set(_zstd_inc "${ZSTD_INCLUDE_DIR}")
else()
  set(_zd "${engine_root}/third_party/zstd-dec")
  add_library(strata_zstd_dec STATIC
    ${_zd}/common/debug.c ${_zd}/common/entropy_common.c ${_zd}/common/error_private.c ${_zd}/common/fse_decompress.c
    ${_zd}/common/xxhash.c ${_zd}/common/zstd_common.c ${_zd}/decompress/huf_decompress.c ${_zd}/decompress/zstd_ddict.c
    ${_zd}/decompress/zstd_decompress.c ${_zd}/decompress/zstd_decompress_block.c)
  target_include_directories(strata_zstd_dec PUBLIC ${_zd} ${_zd}/common ${_zd}/decompress)
  target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
  set(_zstd_link strata_zstd_dec)
  set(_zstd_inc "")
endif()

# --- CPU core: the .strata reader, the CPU reference of the experts, Ling's CPU expert kernel (cross-check of codes 4 / 5 / 6 / 8) ---
add_library(q4k_core STATIC ${engine_root}/src/artifact/strata_reader.cpp ${engine_root}/src/platform/direct_file.cpp ${q4_src}/q4_moe_cpu.cpp ${l32_src}/ling32_cpu_expert.cpp)
target_include_directories(q4k_core PUBLIC ${engine_root}/include ${q4_src} ${l32_src} ${_zstd_inc})
target_link_libraries(q4k_core PUBLIC ${_zstd_link} Threads::Threads)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
  set_source_files_properties(${l32_src}/ling32_cpu_expert.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
  set_source_files_properties(${q4_src}/q4_moe_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mfma;-ffp-contract=off")
elseif(NOT MSVC)
  set_source_files_properties(${q4_src}/q4_moe_cpu.cpp ${l32_src}/ling32_cpu_expert.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
else()
  target_compile_options(q4k_core PRIVATE /fp:precise)
endif()

enable_testing()
add_executable(q4_codec_test ${tests_dir}/q4_codec_test.cpp)
target_link_libraries(q4_codec_test PRIVATE q4k_core)
if(MSVC)
  target_compile_options(q4_codec_test PRIVATE /fp:precise)
endif()
add_test(NAME q4_codec_test COMMAND q4_codec_test ${tests_dir}/data/golden_codec.bin $ENV{Q4_COMPACT_FILE})

# Q4File (src/q4lite/q4_file.cpp) and the .strata reader on a file the test writes: what a malformed manifest may not make
# them read or allocate (no model)
add_executable(q4_file_test ${tests_dir}/q4_file_test.cpp ${q4_src}/q4_file.cpp ${engine_root}/src/quant/sk_codecs.cpp)
target_link_libraries(q4_file_test PRIVATE q4k_core)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
  set_source_files_properties(${engine_root}/src/quant/sk_codecs.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
add_test(NAME q4_file_test COMMAND q4_file_test)

if(Q4K_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES ${Q4K_CUDA_ARCH})
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(q4k_gpu STATIC ${q4_src}/q4_moe.cu)
  target_include_directories(q4k_gpu PUBLIC ${engine_root}/include ${q4_src} ${l32_src})
  target_compile_options(q4k_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>)
  target_link_libraries(q4k_gpu PUBLIC q4k_core CUDA::cudart)
  set_target_properties(q4k_gpu PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  foreach(_t q4_moe_test q4_moe_bench)
    add_executable(${_t} ${tests_dir}/${_t}.cpp)
    target_link_libraries(${_t} PRIVATE q4k_gpu)
    set_target_properties(${_t} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    if(MSVC)
      target_compile_options(${_t} PRIVATE /fp:precise)
    endif()
  endforeach()
  add_test(NAME q4_moe_test COMMAND q4_moe_test ${tests_dir}/data/golden_codec.bin $ENV{Q4_COMPACT_FILE})
endif()
