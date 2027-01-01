# engine/src/nemochonk/hip/CMakeLists.txt - standalone AMD HIP build of the native NemoChonk engine (nc_*.cu / nc_*.cpp).
#
#   cmake -G Ninja -S engine/src/nemochonk/hip -B build-hip -DNC_HIP_ARCH="gfx1151;gfx1201" ...
#
# The same .cu sources as the CUDA build, compiled as HIP through include/strata/hip_compat (cuda_runtime.h, cublas_v2.h, cuda_fp16.h,
# cuda_bf16.h shims). Windows (clang from the ROCm SDK + MSVC headers) and Linux (hipcc/clang) use the same file.
cmake_minimum_required(VERSION 3.24)
project(strata_nemochonk_hip LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(NC_HIP_ARCH "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201" CACHE STRING "HIP architectures (semicolon list)")
set(CMAKE_HIP_ARCHITECTURES ${NC_HIP_ARCH})
set(CMAKE_HIP_STANDARD 20)
enable_language(HIP)
find_package(hip CONFIG REQUIRED)
find_package(hipblas CONFIG REQUIRED)
find_package(Threads REQUIRED)

get_filename_component(_nc_dir "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(_hc "${_engine_root}/include/strata/hip_compat")

set(NEMOCHONK_VERSION "" CACHE STRING "override engine version")
if(NOT NEMOCHONK_VERSION)
  file(READ "${_engine_root}/CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(NEMOCHONK_VERSION "${CMAKE_MATCH_1}")
endif()
if(NOT NEMOCHONK_VERSION)
  set(NEMOCHONK_VERSION "0.0.0")
endif()

set(_nc_cu ${_nc_dir}/nc_kernels.cu ${_nc_dir}/nc_kquant_kernels.cu ${_nc_dir}/nc_engine.cu)
set_source_files_properties(${_nc_cu} PROPERTIES LANGUAGE HIP)

set(_nc_cpp ${_nc_dir}/nc_cpu_mxfp4.cpp ${_engine_root}/src/spec/suffix_drafter.cpp)
set(_nc_is_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  set(_nc_is_x86 ON)
endif()
if(_nc_is_x86)
  list(APPEND _nc_cpp ${_nc_dir}/nc_cpu_mxfp4_avx2.cpp ${_nc_dir}/nc_sk_dispatch.cpp
       ${_engine_root}/src/quant/sk_codecs_base.cpp ${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp)
  set_source_files_properties(${_nc_dir}/nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
  set_source_files_properties(${_engine_root}/src/quant/sk_codecs_base.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
  set_source_files_properties(${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
else()
  list(APPEND _nc_cpp ${_engine_root}/src/quant/sk_codecs.cpp)
endif()

if(WIN32)
  # Windows: cudaMemGetInfo is routed through the main engine's WDDM-budget helper (DXGI QueryVideoMemoryInfo), the Windows
  # counterpart of the Linux sysfs VRAM cap: free VRAM is counted inside what Windows budgets for this process.
  set(_nc_cu ${_nc_cu} ${_engine_root}/src/core/device.cu)
  set_source_files_properties(${_engine_root}/src/core/device.cu PROPERTIES LANGUAGE HIP)
  string(REPLACE ";" "," NC_HIP_ARCHS_STR "${NC_HIP_ARCH}")
  set_source_files_properties(${_engine_root}/src/core/device.cu PROPERTIES COMPILE_DEFINITIONS "STRATA_HIP_ARCHS=\"${NC_HIP_ARCHS_STR}\"")
endif()
add_library(nemochonk_core STATIC ${_nc_cu} ${_nc_cpp})
target_include_directories(nemochonk_core BEFORE PUBLIC "${_hc}")
target_include_directories(nemochonk_core PUBLIC ${_nc_dir} ${_engine_root}/include ${_engine_root} PRIVATE ${_engine_root}/src/quant)
target_compile_definitions(nemochonk_core PUBLIC STRATA_USE_HIP=1 STRATA_WMMA_GFX11=1 NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
if(WIN32)
  # Avoid MSVC 14.40+ std::mutex constexpr ABI crash (0xC0000005 in _Mtx_lock) against older System32\msvcp140.dll
  target_compile_definitions(nemochonk_core PUBLIC _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()
if(_nc_is_x86)
  target_compile_definitions(nemochonk_core PRIVATE NC_HAVE_AVX2_TU=1 STRATA_SK_X86_TIERS=1)
endif()
file(TO_CMAKE_PATH "${_hc}/cuda_runtime.h" _hc_force)
target_compile_options(nemochonk_core PUBLIC
  "$<$<COMPILE_LANGUAGE:CXX>:-include>" "$<$<COMPILE_LANGUAGE:CXX>:${_hc_force}>"
  "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_hc_force}>"
  "$<$<COMPILE_LANGUAGE:HIP>:-w>"
  "$<$<COMPILE_LANGUAGE:HIP>:-O3>"
  # nvcc --use_fast_math minus its finite-math assumption (PR #10138 flags): the fused Q8_1 epilogues are bit-exact with the standalone
  # quantizer only when x / 127.0f becomes x * (1 / 127.0f), as under nvcc
  "$<$<COMPILE_LANGUAGE:HIP>:-freciprocal-math>" "$<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=fast>" "$<$<COMPILE_LANGUAGE:HIP>:-fno-math-errno>" "$<$<COMPILE_LANGUAGE:HIP>:-fgpu-flush-denormals-to-zero>")
target_link_libraries(nemochonk_core PUBLIC hip::host roc::hipblas Threads::Threads)

add_executable(strata-nemochonk ${_nc_dir}/nc_main.cpp)
target_compile_definitions(strata-nemochonk PRIVATE NEMOCHONK_VERSION="${NEMOCHONK_VERSION}")
target_link_libraries(strata-nemochonk PRIVATE nemochonk_core)
if(WIN32)
  target_link_libraries(strata-nemochonk PRIVATE ws2_32)
endif()

add_executable(nc_unit_test ${_nc_dir}/nc_unit_test.cpp)
target_link_libraries(nc_unit_test PRIVATE nemochonk_core)

add_executable(nc_dbg ${CMAKE_CURRENT_SOURCE_DIR}/nc_dbg.cpp)
target_link_libraries(nc_dbg PRIVATE nemochonk_core)

# ---- ncx: the .strata v3.1 pack runtime (nc-cuda lane) on the same HIP core ----
enable_language(C)
set(_ncx_zd "${_engine_root}/third_party/zstd-dec")
add_library(ncx_zstd STATIC
  ${_ncx_zd}/common/debug.c ${_ncx_zd}/common/entropy_common.c ${_ncx_zd}/common/error_private.c
  ${_ncx_zd}/common/fse_decompress.c ${_ncx_zd}/common/xxhash.c ${_ncx_zd}/common/zstd_common.c
  ${_ncx_zd}/decompress/huf_decompress.c ${_ncx_zd}/decompress/zstd_ddict.c
  ${_ncx_zd}/decompress/zstd_decompress.c ${_ncx_zd}/decompress/zstd_decompress_block.c)
target_include_directories(ncx_zstd PUBLIC ${_ncx_zd} ${_ncx_zd}/common ${_ncx_zd}/decompress)
target_compile_definitions(ncx_zstd PRIVATE ZSTD_DISABLE_ASM=1)
set(_ncx_cu ${_nc_dir}/ncx/ncx_main.cu ${_nc_dir}/ncx/ncx_kernels.cu ${_nc_dir}/ncx/ncx_peer.cu ${_nc_dir}/ncx/ncx_df2.cpp)
set_source_files_properties(${_ncx_cu} PROPERTIES LANGUAGE HIP)

# Reusable DF2 kernels plus the small NCX-only capture-safe adapters.  Keep this
# separate from the monolithic generic Dflash2Drafter host object.
set(_ncx_df2_kernels ${_engine_root}/src/kernels/cuda/dflash2.cu ${_nc_dir}/ncx/ncx_df2_kernels.cu ${_nc_dir}/ncx/ncx_df2_tlwu_kernels.cu)
set_source_files_properties(${_ncx_df2_kernels} PROPERTIES LANGUAGE HIP)
add_library(ncx_df2_kernels STATIC ${_ncx_df2_kernels})
target_include_directories(ncx_df2_kernels BEFORE PUBLIC "${_hc}")
target_include_directories(ncx_df2_kernels PRIVATE ${_nc_dir}/ncx ${_engine_root}/include ${_engine_root})
target_compile_definitions(ncx_df2_kernels PUBLIC STRATA_USE_HIP=1 STRATA_WMMA_GFX11=1 NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
target_compile_options(ncx_df2_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-include> $<$<COMPILE_LANGUAGE:HIP>:${_hc_force}>
  $<$<COMPILE_LANGUAGE:HIP>:-w> $<$<COMPILE_LANGUAGE:HIP>:-O3>
  $<$<COMPILE_LANGUAGE:HIP>:-freciprocal-math> $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=fast>
  $<$<COMPILE_LANGUAGE:HIP>:-fno-math-errno> $<$<COMPILE_LANGUAGE:HIP>:-fgpu-flush-denormals-to-zero>)
target_link_libraries(ncx_df2_kernels PUBLIC hip::host)
set(_ncx_vis ${_nc_dir}/ncx/ncx_vision.cu)
set_source_files_properties(${_ncx_vis} PROPERTIES LANGUAGE HIP)
add_executable(ncx ${_ncx_cu} ${_ncx_vis} ${_nc_dir}/ncx/ncx_pack.cpp ${_nc_dir}/ncx/ncx_sm120_stub.cpp ${_nc_dir}/ncx/ncx_vision_cpu.cpp ${_nc_dir}/ncx/ncx_vision_img.cpp)
target_include_directories(ncx PRIVATE ${_engine_root}/third_party/stb)
target_include_directories(ncx PRIVATE ${_nc_dir}/ncx)
target_link_libraries(ncx PRIVATE nemochonk_core ncx_zstd ncx_df2_kernels)
add_executable(ncx_df2_host_test ${_nc_dir}/ncx/ncx_df2_host_test.cpp)
target_include_directories(ncx_df2_host_test PRIVATE ${_nc_dir}/ncx)
if(STRATA_BUILD_TESTS)
  enable_testing()
  add_test(NAME ncx_df2_host COMMAND ncx_df2_host_test)
endif()
if(WIN32)
  target_link_libraries(ncx PRIVATE ws2_32)
endif()

enable_testing()

# the register lane exchanges of ncx_hip_dpp.cuh against HIP's own shuffle (77 = no GPU)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/ncx_hip_dpp_test.cu PROPERTIES LANGUAGE HIP)
add_executable(ncx_hip_dpp_test ${CMAKE_CURRENT_SOURCE_DIR}/ncx_hip_dpp_test.cu)
target_include_directories(ncx_hip_dpp_test PRIVATE ${_nc_dir}/ncx)
target_link_libraries(ncx_hip_dpp_test PRIVATE nemochonk_core)
add_test(NAME ncx_hip_dpp COMMAND ncx_hip_dpp_test)
set_tests_properties(ncx_hip_dpp PROPERTIES SKIP_RETURN_CODE 77)

add_executable(ncx_vision_test ${_nc_dir}/ncx/ncx_vision_test.cpp ${_ncx_vis} ${_nc_dir}/ncx/ncx_kernels.cu ${_nc_dir}/ncx/ncx_pack.cpp ${_nc_dir}/ncx/ncx_vision_cpu.cpp ${_nc_dir}/ncx/ncx_vision_img.cpp)
target_include_directories(ncx_vision_test PRIVATE ${_engine_root}/third_party/stb ${_nc_dir}/ncx)
target_link_libraries(ncx_vision_test PRIVATE nemochonk_core ncx_zstd)
add_test(NAME ncx_image_cap COMMAND ncx_vision_test --cap-test)
add_test(NAME ncx_vision_gpu_attention COMMAND ncx_vision_test --gpu-attention-test)
set_tests_properties(ncx_vision_gpu_attention PROPERTIES SKIP_RETURN_CODE 77)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/nc_lbench.cu PROPERTIES LANGUAGE HIP)
add_executable(nc_lbench ${CMAKE_CURRENT_SOURCE_DIR}/nc_lbench.cu)
target_link_libraries(nc_lbench PRIVATE nemochonk_core)

set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/nc_vmm_probe.cu PROPERTIES LANGUAGE HIP)
add_executable(nc_vmm_probe ${CMAKE_CURRENT_SOURCE_DIR}/nc_vmm_probe.cu)
target_link_libraries(nc_vmm_probe PRIVATE nemochonk_core)

# ---- ncx CPU routed experts (nc-cuda lane): baseline TU + AVX2 / AVX-512 TUs with per-file flags, chosen at runtime ----
set(_ncx_cpuexp_srcs ${_nc_dir}/ncx/ncx_cpu_expert.cpp)
if(_nc_is_x86)
  list(APPEND _ncx_cpuexp_srcs ${_nc_dir}/ncx/ncx_cpu_expert_avx2.cpp ${_nc_dir}/ncx/ncx_cpu_expert_avx2q.cpp ${_nc_dir}/ncx/ncx_cpu_expert_avx512.cpp ${_nc_dir}/ncx/ncx_cpu_expert_avx512vnni.cpp
       ${_nc_dir}/ncx/ncx_cpu_expert_iq_avx2.cpp ${_nc_dir}/ncx/ncx_cpu_expert_iq_r4_avx2.cpp ${_nc_dir}/ncx/ncx_cpu_expert_iq_avx512.cpp)
  set_source_files_properties(${_nc_dir}/ncx/ncx_cpu_expert_avx512vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c;-mbmi2")
  set_source_files_properties(${_nc_dir}/ncx/ncx_cpu_expert_avx2.cpp ${_nc_dir}/ncx/ncx_cpu_expert_avx2q.cpp ${_nc_dir}/ncx/ncx_cpu_expert_iq_avx2.cpp ${_nc_dir}/ncx/ncx_cpu_expert_iq_r4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(${_nc_dir}/ncx/ncx_cpu_expert_avx512.cpp ${_nc_dir}/ncx/ncx_cpu_expert_iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-mbmi2")
endif()
add_library(ncx_cpuexp STATIC ${_ncx_cpuexp_srcs})
target_include_directories(ncx_cpuexp PUBLIC ${_nc_dir}/ncx ${_engine_root}/include)
target_compile_features(ncx_cpuexp PUBLIC cxx_std_20)
target_compile_options(ncx_cpuexp PRIVATE -O3)
if(_nc_is_x86)
  target_compile_definitions(ncx_cpuexp PRIVATE NCX_CPUX_HAVE_X86=1)
endif()
if(WIN32)
  target_compile_definitions(ncx_cpuexp PRIVATE _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()
target_link_libraries(ncx_cpuexp PUBLIC Threads::Threads)
target_link_libraries(ncx PRIVATE ncx_cpuexp)

# naming: the ncx runtime ships as strata-nemochonk (--serve / --version / --info entry points); the PR #10138 engine exe is built as strata-nemochonk-pr
set_target_properties(ncx PROPERTIES OUTPUT_NAME strata-nemochonk)
set_target_properties(strata-nemochonk PROPERTIES OUTPUT_NAME strata-nemochonk-pr)
# The HIP runtime libraries ship beside the program (tools/packaging/nemochonk/build.py stages them in the package
# folder): resolve them from the program's own directory, never from a folder of the build machine. BUILD_WITH_INSTALL_RPATH
# puts the same $ORIGIN RUNPATH in the build-tree binary, so a local build runs without patchelf or LD_LIBRARY_PATH.
if(NOT WIN32 AND NOT APPLE)
  set_target_properties(ncx strata-nemochonk PROPERTIES BUILD_WITH_INSTALL_RPATH ON
    BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH OFF)
endif()
target_compile_definitions(ncx PRIVATE NCX_VERSION="${NEMOCHONK_VERSION}")

# ---- ncx_cpu_expert_test: accuracy + speed test for CPU routed experts + optional GPU parity (PR #10429) ----
add_executable(ncx_cpu_expert_test ${_nc_dir}/ncx/ncx_cpu_expert_test.cpp ${_nc_dir}/ncx/ncx_pack.cpp ${_nc_dir}/ncx/ncx_kernels.cu)
target_include_directories(ncx_cpu_expert_test PRIVATE ${_nc_dir}/ncx)
target_link_libraries(ncx_cpu_expert_test PRIVATE nemochonk_core ncx_zstd ncx_cpuexp)
