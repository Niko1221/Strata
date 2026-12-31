# ncsy: Intel SYCL engine for NemoChonk-Nano-95B-A7B (.strata v3.1), built as strata-nemochonk.  Standalone build:
#   cmake -S engine/src/nemochonk/sycl/ncsy -B build -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx -DNCSY_TARGETS=intel_gpu_bmg_g31
# NCSY_WITH_PACK_KERNELS=ON also compiles + links the pack's own SYCL kernel files (../nemochonk_sy_*.cpp) so that `ncsy --spills`
# reports the spill size of every kernel of both sets.
cmake_minimum_required(VERSION 3.24)
project(ncsy LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(NCSY_TARGETS "intel_gpu_bmg_g31" CACHE STRING "SYCL AOT device targets")
set(NCSY_EXTRA_FLAGS "" CACHE STRING "extra compile+link flags")
set(NCSY_VERSION "0.1.85" CACHE STRING "version printed by --version")
# OFF by default: the pack's own SYCL kernel files (sycl/nemochonk_sy_*.cpp) are not called by the forward pass; the shipped binary must not carry them (nemochonk_sy_k_moe_xmx.cpp adds 0.5 to the E8P magnitudes, the wire spec says 0)
option(NCSY_WITH_PACK_KERNELS "also build the pack's own SYCL kernels into the binary (spill report only)" OFF)
get_filename_component(_ncroot "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)  # engine/

# the bundled zstd decoder (the pack manifest, Section 0, is a zstd frame)
set(_zd "${_ncroot}/third_party/zstd-dec")
add_library(ncsy_zstd STATIC
  ${_zd}/common/debug.c ${_zd}/common/entropy_common.c ${_zd}/common/error_private.c ${_zd}/common/fse_decompress.c
  ${_zd}/common/xxhash.c ${_zd}/common/zstd_common.c ${_zd}/decompress/huf_decompress.c ${_zd}/decompress/zstd_ddict.c
  ${_zd}/decompress/zstd_decompress.c ${_zd}/decompress/zstd_decompress_block.c)
target_include_directories(ncsy_zstd PUBLIC ${_zd} ${_zd}/common ${_zd}/decompress)
target_compile_definitions(ncsy_zstd PRIVATE ZSTD_DISABLE_ASM=1)

find_package(Threads REQUIRED)

# Host-only AVX2+FMA+F16C CPU MoE miss-compute library (no -fsycl; runtime CPUID dispatch with scalar fallback)
add_library(ncsy_cpu_moe STATIC ncsy_cpu_moe_avx2.cpp ncsy_iq_tables.cpp)
target_include_directories(ncsy_cpu_moe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${_ncroot}/include)
if(WIN32)
  target_compile_definitions(ncsy_cpu_moe PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  target_compile_options(ncsy_cpu_moe PRIVATE /O2 /arch:AVX2)
else()
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
    target_compile_options(ncsy_cpu_moe PRIVATE -O3 -mavx2 -mfma -mf16c)
  else()
    target_compile_options(ncsy_cpu_moe PRIVATE -O3)
  endif()
endif()

# Host-only Pixtral CPU vision encoder (the ncx CPU path, shared sources, no CUDA):
# AVX2/FMA runtime-dispatched, weights RAM-resident. Used by --vision PACK --vision-mode cpu.
add_library(ncsy_vision_cpu STATIC
  ${CMAKE_CURRENT_SOURCE_DIR}/../../ncx/ncx_vision_cpu.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../ncx/ncx_vision_img.cpp)
target_include_directories(ncsy_vision_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../ncx ${_ncroot}/third_party/stb)
target_link_libraries(ncsy_vision_cpu PRIVATE Threads::Threads)
if(WIN32)
  target_compile_definitions(ncsy_vision_cpu PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  target_compile_options(ncsy_vision_cpu PRIVATE /O2 /arch:AVX2)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
  target_compile_options(ncsy_vision_cpu PRIVATE -O3 -mavx2 -mfma)
else()
  target_compile_options(ncsy_vision_cpu PRIVATE -O3)
endif()

set(_srcs ncsy_main.cpp ncsy_engine.cpp ncsy_moe.cpp ncsy_mtp.cpp ncsy_serve.cpp ncsy_iq_esimd.cpp
  ncsy_xe2_iqx.cpp ncsy_xe2_router.cpp xe2/xe2_norm3.dp.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../ncx/ncx_pack.cpp)
if(NCSY_WITH_PACK_KERNELS)
  foreach(k core k_gdp k_dsa k_moe_xmx k_spec)
    list(APPEND _srcs ${CMAKE_CURRENT_SOURCE_DIR}/../nemochonk_sy_${k}.cpp)
  endforeach()
endif()
add_executable(ncsy ${_srcs})
set_target_properties(ncsy PROPERTIES OUTPUT_NAME strata-nemochonk)
target_link_libraries(ncsy PRIVATE ncsy_zstd ncsy_cpu_moe ncsy_vision_cpu Threads::Threads)
target_include_directories(ncsy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/xe2 ${_ncroot}/include/strata/sycl_compat ${_ncroot}/include ${_ncroot}/src/nemochonk)
target_compile_definitions(ncsy PRIVATE STRATA_USE_SYCL=1 NCSY_VERSION="${NCSY_VERSION}")
if(WIN32)
  target_compile_definitions(ncsy PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  target_compile_options(ncsy PRIVATE /fsycl /O2 /fp:precise -fsycl-device-code-split=per_kernel)
  target_link_options(ncsy PRIVATE /fsycl -fsycl-device-code-split=per_kernel)
  if(NCSY_TARGETS)
    target_compile_options(ncsy PRIVATE "-fsycl-targets=${NCSY_TARGETS}")
    target_link_options(ncsy PRIVATE "-fsycl-targets=${NCSY_TARGETS}")
  endif()
else()
  target_compile_options(ncsy PRIVATE -fsycl -O3 -ffp-model=precise -fsycl-device-code-split=per_kernel)
  target_link_options(ncsy PRIVATE -fsycl -fsycl-device-code-split=per_kernel)
  if(NCSY_TARGETS)
    target_compile_options(ncsy PRIVATE "-fsycl-targets=${NCSY_TARGETS}")
    target_link_options(ncsy PRIVATE "-fsycl-targets=${NCSY_TARGETS}")
  endif()
  target_link_libraries(ncsy PRIVATE ${CMAKE_DL_LIBS})
endif()
if(NCSY_EXTRA_FLAGS)
  separate_arguments(_x NATIVE_COMMAND "${NCSY_EXTRA_FLAGS}")
  target_compile_options(ncsy PRIVATE ${_x})
  target_link_options(ncsy PRIVATE ${_x})
endif()

option(NCSY_DG2 "Build a dedicated Intel Arc Alchemist (DG2) engine" OFF)
if(NCSY_DG2)
  target_compile_definitions(ncsy PRIVATE NCSY_DG2=1)
endif()
