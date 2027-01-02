# engine/src/glimmer/CMakeLists.txt - Standalone & parent-compatible Muse-Glimmer 1.5 GGUF + DFlash-2 engine

cmake_minimum_required(VERSION 3.24)

get_filename_component(_glimmer_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

# Single-source-of-truth engine version from engine/CMakeLists.txt (matching nemochonk/CMakeLists.txt).
if(NOT DEFINED GLIMMER_VERSION OR GLIMMER_VERSION STREQUAL "")
  set(GLIMMER_VERSION "0.1.90")
  if(EXISTS "${_glimmer_engine_root}/CMakeLists.txt")
    file(STRINGS "${_glimmer_engine_root}/CMakeLists.txt" _glimmer_ver_lines
      REGEX "^project\\(strata VERSION [0-9]+\\.[0-9]+\\.[0-9]+")
    if(_glimmer_ver_lines)
      list(GET _glimmer_ver_lines 0 _glimmer_ver_line)
      if(_glimmer_ver_line MATCHES "VERSION ([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(GLIMMER_VERSION "${CMAKE_MATCH_1}")
      endif()
    endif()
  endif()
endif()

set(_glimmer_standalone OFF)
option(STRATA_ENABLE_SYCL "Enable Intel Arc SYCL backend for strata-glimmer" OFF)
set(STRATA_SYCL_AOT "bmg-g31,bmg-g21" CACHE STRING "SYCL AOT targets (e.g. bmg-g31,bmg-g21 or empty for SPIR-V JIT)")
set(STRATA_SYCL_LINK_JOBS "8" CACHE STRING "Parallel AOT ocloc link jobs (-fsycl-max-parallel-link-jobs)")
option(STRATA_BUILD_TESTS "Build strata-glimmer unit tests" OFF)

# #11140: Standalone builds (tools/packaging/glimmer/build.py) configure engine/src/glimmer
# directly without engine/CMakeLists.txt, so strata_utf8_manifest() is not defined.
# Fall back to the shared engine/cmake/strata-utf8.manifest so Windows binaries receive UTF-8 paths.
function(_glimmer_utf8_manifest target)
  if(COMMAND strata_utf8_manifest)
    strata_utf8_manifest(${target})
  elseif(EXISTS "${_glimmer_engine_root}/cmake/strata-utf8.manifest")
    if(MSVC AND NOT STRATA_ENABLE_HIP)
      target_sources(${target} PRIVATE "${_glimmer_engine_root}/cmake/strata-utf8.manifest")
    elseif(WIN32 AND (STRATA_ENABLE_HIP OR STRATA_ENABLE_SYCL))
      target_link_options(${target} PRIVATE
        "LINKER:/MANIFEST:EMBED"
        "LINKER:/MANIFESTINPUT:${_glimmer_engine_root}/cmake/strata-utf8.manifest")
    endif()
  endif()
endfunction()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_glimmer_standalone ON)
  if(APPLE)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum macOS deployment target for Apple Silicon Metal")
    project(strata-glimmer LANGUAGES CXX OBJCXX)
  else()
    project(strata-glimmer LANGUAGES CXX)
  endif()
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(APPLE)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  endif()
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  if(APPLE)
    find_package(Threads REQUIRED)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    option(STRATA_ENABLE_METAL "Enable Apple Silicon Metal backend" ON)
  else()
    option(STRATA_ENABLE_HIP "Enable AMD HIP backend" OFF)
    option(STRATA_ENABLE_CUDA "Enable CUDA backend" ON)

    if(STRATA_ENABLE_SYCL)
      set(STRATA_ENABLE_CUDA OFF CACHE BOOL "Enable CUDA backend" FORCE)
      set(STRATA_ENABLE_HIP OFF CACHE BOOL "Enable AMD HIP backend" FORCE)
      find_package(Threads REQUIRED)
    elseif(STRATA_ENABLE_HIP)
      set(STRATA_ENABLE_CUDA OFF CACHE BOOL "Enable CUDA backend" FORCE)
      if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
        set(CMAKE_HIP_ARCHITECTURES "gfx1031;gfx1100;gfx1151;gfx1201" CACHE STRING "HIP architectures" FORCE)
      endif()
      enable_language(HIP)
      set(CMAKE_HIP_STANDARD 20)
      set(CMAKE_HIP_STANDARD_REQUIRED ON)
      find_package(hip CONFIG REQUIRED)
      find_package(Threads REQUIRED)
    else()
      # #585: Link shared CUDA runtime consistently on MSVC to avoid duplicate cudart symbols.
      if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
        set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
      endif()

      # #4023: Snapshot whether the caller supplied CMAKE_CUDA_ARCHITECTURES or CUDAARCHS
      # BEFORE enable_language(CUDA), because CMake populates CMAKE_CUDA_ARCHITECTURES inside it.
      set(_glimmer_cuda_arch_defaulted OFF)
      if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
        set(_glimmer_cuda_arch_defaulted ON)
      endif()

      enable_language(CUDA)
      set(CMAKE_CUDA_STANDARD 20)
      set(CMAKE_CUDA_STANDARD_REQUIRED ON)

      if(_glimmer_cuda_arch_defaulted)
        if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
          set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120a;121a" CACHE STRING "CUDA architectures" FORCE)
        else()
          set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89;90" CACHE STRING "CUDA architectures" FORCE)
        endif()
        message(STATUS "strata-glimmer: auto-selected CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} (CUDA ${CMAKE_CUDA_COMPILER_VERSION})")
      endif()

      find_package(CUDAToolkit REQUIRED)
      find_package(Threads REQUIRED)
    endif()
  endif()
else()
  if(APPLE)
    enable_language(OBJCXX)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
  elseif((NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_SYCL) OR STRATA_HIP_GFX906)
    return()
  endif()
endif()

# ---- Apple Silicon Metal 3/4 Build Branch (M1..M5, ZERO +i8mm flags for M1 safety!) ----
if(APPLE)
  option(STRATA_GLIMMER_METAL_FORCE_SOURCE "Force runtime MSL 3.1 source loader instead of offline xcrun metallib" OFF)

  set(_glimmer_osx_deploy "${CMAKE_OSX_DEPLOYMENT_TARGET}")
  if(NOT _glimmer_osx_deploy OR _glimmer_osx_deploy STREQUAL "")
    set(_glimmer_osx_deploy "15.0")
  endif()

  set(_glimmer_metal_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/metal_gen")
  file(MAKE_DIRECTORY "${_glimmer_metal_gen_dir}")

  set(_glimmer_metal_quant_air "${_glimmer_metal_gen_dir}/glimmer_quant.air")
  set(_glimmer_metal_ops_air   "${_glimmer_metal_gen_dir}/glimmer_ops.air")
  set(_glimmer_metallib        "${_glimmer_metal_gen_dir}/glimmer_kernels.metallib")
  set(_glimmer_metallib_hdr    "${_glimmer_metal_gen_dir}/glimmer_metallib_embedded.h")

  set(_glimmer_has_offline_metal OFF)
  if(NOT STRATA_GLIMMER_METAL_FORCE_SOURCE)
    execute_process(
      COMMAND xcrun -sdk macosx -f metal
      RESULT_VARIABLE _glimmer_metal_rc
      OUTPUT_VARIABLE _glimmer_metal_bin
      ERROR_QUIET
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    execute_process(
      COMMAND xcrun -sdk macosx -f metallib
      RESULT_VARIABLE _glimmer_metallib_rc
      OUTPUT_VARIABLE _glimmer_metallib_bin
      ERROR_QUIET
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_glimmer_metal_rc EQUAL 0 AND _glimmer_metallib_rc EQUAL 0
       AND EXISTS "${_glimmer_metal_bin}" AND EXISTS "${_glimmer_metallib_bin}")
      execute_process(
        COMMAND xcrun -sdk macosx metal --version
        RESULT_VARIABLE _glimmer_metal_ver_rc
        OUTPUT_QUIET
        ERROR_QUIET
      )
      if(_glimmer_metal_ver_rc EQUAL 0)
        set(_glimmer_has_offline_metal ON)
      endif()
    endif()
  endif()

  if(_glimmer_has_offline_metal)
    message(STATUS "strata-glimmer Metal: using offline xcrun metallib (macosx${_glimmer_osx_deploy})")
    add_custom_command(
      OUTPUT "${_glimmer_metal_quant_air}"
      COMMAND xcrun -sdk macosx metal -std=metal3.1 -mmacosx-version-min=${_glimmer_osx_deploy} -O3
              -I "${_glimmer_engine_root}/include"
              -c "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders/glimmer_quant.metal"
              -o "${_glimmer_metal_quant_air}"
      DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders/glimmer_quant.metal"
        "${_glimmer_engine_root}/include/strata/quant/strata-quant-common.h"
      COMMENT "Compiling Metal shader glimmer_quant.metal (macosx${_glimmer_osx_deploy})"
      VERBATIM
    )

    add_custom_command(
      OUTPUT "${_glimmer_metal_ops_air}"
      COMMAND xcrun -sdk macosx metal -std=metal3.1 -mmacosx-version-min=${_glimmer_osx_deploy} -O3
              -c "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders/glimmer_ops.metal"
              -o "${_glimmer_metal_ops_air}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders/glimmer_ops.metal"
      COMMENT "Compiling Metal shader glimmer_ops.metal (macosx${_glimmer_osx_deploy})"
      VERBATIM
    )

    add_custom_command(
      OUTPUT "${_glimmer_metallib}"
      COMMAND xcrun -sdk macosx metallib "${_glimmer_metal_quant_air}" "${_glimmer_metal_ops_air}" -o "${_glimmer_metallib}"
      DEPENDS "${_glimmer_metal_quant_air}" "${_glimmer_metal_ops_air}"
      COMMENT "Linking glimmer_kernels.metallib"
      VERBATIM
    )

    add_custom_command(
      OUTPUT "${_glimmer_metallib_hdr}"
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/metal/tools/embed_metallib.py"
              "${_glimmer_metallib}" "${_glimmer_metallib_hdr}"
      DEPENDS "${_glimmer_metallib}" "${CMAKE_CURRENT_SOURCE_DIR}/metal/tools/embed_metallib.py"
      COMMENT "Embedding glimmer_kernels.metallib into C++ header"
      VERBATIM
    )
  else()
    message(STATUS "strata-glimmer Metal: xcrun metal unavailable; using embedded MSL 3.1 runtime source loader")
    add_custom_command(
      OUTPUT "${_glimmer_metallib_hdr}"
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/metal/tools/embed_metal_src.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders/glimmer_quant.metal"
              "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders/glimmer_ops.metal"
              "${_glimmer_metallib_hdr}"
              --include-dir "${_glimmer_engine_root}/include"
              --include-dir "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders"
      DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders/glimmer_quant.metal"
        "${CMAKE_CURRENT_SOURCE_DIR}/metal/shaders/glimmer_ops.metal"
        "${CMAKE_CURRENT_SOURCE_DIR}/metal/tools/embed_metal_src.py"
      COMMENT "Embedding Metal MSL shader sources into C++ header (runtime MSL 3.1 fallback)"
      VERBATIM
    )
  endif()

  set(_glimmer_metal_includes
    "${CMAKE_CURRENT_SOURCE_DIR}/metal/shim"
    "${CMAKE_CURRENT_SOURCE_DIR}/metal"
    "${_glimmer_metal_gen_dir}"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_glimmer_engine_root}/third_party/stb"
    "${_glimmer_engine_root}/include"
  )

  add_executable(strata-glimmer
    glimmer_main.cpp
    glimmer_vision.cpp
    metal/glimmer_metal_ctx.mm
    metal/glimmer_metal_engine.mm
    metal/glimmer_vision_metal.mm
    "${_glimmer_metallib_hdr}"
  )
  target_include_directories(strata-glimmer PRIVATE ${_glimmer_metal_includes})
  target_compile_definitions(strata-glimmer PRIVATE
    GLIMMER_VERSION="${GLIMMER_VERSION}"
    STRATA_GLIMMER_METAL=1
  )
  # Baseline arm64 ONLY (no +i8mm / -mcpu=apple-m2+) so M1 never hits SIGILL!
  target_compile_options(strata-glimmer PRIVATE
    -O2
    -ffp-contract=off
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
  )
  target_link_libraries(strata-glimmer PRIVATE
    "-framework Metal"
    "-framework MetalPerformanceShaders"
    "-framework Foundation"
    Threads::Threads
  )
  set_target_properties(strata-glimmer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  if(STRATA_BUILD_TESTS)
    add_executable(glimmer_metal_tests
      metal/tests/glimmer_metal_tests.mm
      metal/glimmer_metal_ctx.mm
      "${_glimmer_metallib_hdr}"
    )
    target_include_directories(glimmer_metal_tests PRIVATE ${_glimmer_metal_includes})
    target_compile_definitions(glimmer_metal_tests PRIVATE STRATA_GLIMMER_METAL=1)
    target_compile_options(glimmer_metal_tests PRIVATE
      -O2
      -ffp-contract=off
      $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
    )
    target_link_libraries(glimmer_metal_tests PRIVATE
      "-framework Metal"
      "-framework MetalPerformanceShaders"
      "-framework Foundation"
      Threads::Threads
    )
    set_target_properties(glimmer_metal_tests PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    enable_testing()
    add_test(NAME glimmer_metal_tests COMMAND glimmer_metal_tests)

    add_executable(glimmer_protocol_tests
      tests/glimmer_protocol_tests.cpp
    )
    target_include_directories(glimmer_protocol_tests PRIVATE ${_glimmer_metal_includes})
    set_target_properties(glimmer_protocol_tests PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    add_test(NAME glimmer_protocol_tests COMMAND glimmer_protocol_tests)
  endif()

  return()
endif()

option(STRATA_GLIMMER_AVX2 "Enable AVX2/FMA compile flag for glimmer_vision.cpp on MSVC x86-64" OFF)

set(_glimmer_cpu_ffn_srcs
  glimmer_cpu_ffn_base.cpp
  glimmer_cpu_ffn_avx2.cpp
  glimmer_cpu_ffn_avx512.cpp
  glimmer_vision_avx2.cpp
  glimmer_vision_avx512.cpp
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  if(MSVC)
    set_source_files_properties(glimmer_cpu_ffn_avx2.cpp glimmer_vision_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
      set_source_files_properties(glimmer_cpu_ffn_avx512.cpp glimmer_vision_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni;/clang:-ffp-contract=off")
    else()
      set_source_files_properties(glimmer_cpu_ffn_avx512.cpp glimmer_vision_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif()
  else()
    set_source_files_properties(glimmer_cpu_ffn_base.cpp glimmer_vision.cpp glimmer_main.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=off")
    set_source_files_properties(glimmer_cpu_ffn_avx2.cpp glimmer_vision_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(glimmer_cpu_ffn_avx512.cpp glimmer_vision_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()

# ---- Intel Arc SYCL Backend Branch (Xe2 bmg-g31 B70 / bmg-g21 B580 + Linux/Windows portable) ----
if(STRATA_ENABLE_SYCL)
  set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)
  set(_glimmer_sycl_compile -fsycl -fsycl-device-code-split=per_kernel)
  set(_glimmer_sycl_link -fsycl -fsycl-device-code-split=per_kernel)

  set(_sycl_aot_devs "${STRATA_SYCL_AOT}")
  set(_sycl_with_spir64 OFF)
  if(_sycl_aot_devs MATCHES "(^|,)spir64(,|$)")
    set(_sycl_with_spir64 ON)
    string(REGEX REPLACE "(^|,)spir64" "" _sycl_aot_devs "${_sycl_aot_devs}")
    string(REGEX REPLACE "^,|,+$" "" _sycl_aot_devs "${_sycl_aot_devs}")
  endif()

  if(_sycl_aot_devs)
    if(_sycl_with_spir64)
      list(APPEND _glimmer_sycl_compile -fsycl-targets=spir64_gen,spir64)
      list(APPEND _glimmer_sycl_link -fsycl-targets=spir64_gen,spir64
        -Xsycl-target-backend=spir64_gen "-device ${_sycl_aot_devs} -options -cl-fp32-correctly-rounded-divide-sqrt"
        -Xsycl-target-backend=spir64 "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
    else()
      list(APPEND _glimmer_sycl_compile -fsycl-targets=spir64_gen)
      list(APPEND _glimmer_sycl_link -fsycl-targets=spir64_gen
        -Xsycl-target-backend=spir64_gen "-device ${_sycl_aot_devs} -options -cl-fp32-correctly-rounded-divide-sqrt")
    endif()
    if(STRATA_SYCL_LINK_JOBS GREATER 1)
      list(APPEND _glimmer_sycl_link -fsycl-max-parallel-link-jobs=${STRATA_SYCL_LINK_JOBS})
    endif()
    if(_sycl_aot_devs MATCHES "(bmg|lnl)")
      add_compile_definitions(STRATA_GLIMMER_XE2_ESIMD=1)
    endif()
    message(STATUS "strata-glimmer SYCL: AOT targets='${_sycl_aot_devs}' spir64=${_sycl_with_spir64}")
  else()
    list(APPEND _glimmer_sycl_link -Xsycl-target-backend=spir64
      "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
    add_compile_definitions(STRATA_GLIMMER_XE2_ESIMD=1)
    message(STATUS "strata-glimmer SYCL: universal SPIR-V JIT build")
  endif()

  if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(_glimmer_sycl_fp /fp:precise)
  else()
    set(_glimmer_sycl_fp -fp-model=precise)
  endif()

  set(_glimmer_sycl_srcs
    sycl/glimmer_sycl_rt.dp.cpp
    sycl/glimmer_sycl_kernels.dp.cpp
    sycl/glimmer_sycl_kquant.dp.cpp
    sycl/glimmer_sycl_xmx_esimd.dp.cpp
    sycl/glimmer_sycl_bitplane_esimd.dp.cpp
    sycl/w3/xe2_kv_q4_0_attn.dp.cpp
    sycl/w3/xe2_kvpack.dp.cpp
    sycl/glimmer_sycl_w3_bridge.dp.cpp
    sycl/glimmer_sycl_engine.dp.cpp
  )
  set_source_files_properties(${_glimmer_sycl_srcs} PROPERTIES
    COMPILE_OPTIONS "${_glimmer_sycl_compile};${_glimmer_sycl_fp};-Wno-unused-parameter;-Wno-unused-variable;-Wno-deprecated-declarations;-Wno-ignored-attributes"
  )

  set(_glimmer_sycl_includes
    ${CMAKE_CURRENT_SOURCE_DIR}/sycl
    ${CMAKE_CURRENT_SOURCE_DIR}/sycl/w3
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${_glimmer_engine_root}/third_party/stb
    ${_glimmer_engine_root}/include
  )
  set(_glimmer_sycl_libs Threads::Threads)
  if(UNIX AND NOT APPLE)
    list(APPEND _glimmer_sycl_libs ${CMAKE_DL_LIBS})
  endif()
  if(WIN32)
    get_filename_component(_icx_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(_icx_root "${_icx_bin_dir}" DIRECTORY)
    file(GLOB _icx_rt_builtins "${_icx_root}/lib/clang/*/lib/windows/clang_rt.builtins-x86_64.lib")
    if(_icx_rt_builtins)
      list(GET _icx_rt_builtins 0 _icx_rt_builtins_lib)
      list(APPEND _glimmer_sycl_libs "${_icx_rt_builtins_lib}")
    endif()
  endif()

  add_executable(strata-glimmer
    glimmer_main.cpp
    glimmer_vision.cpp
    ${_glimmer_cpu_ffn_srcs}
    ${_glimmer_sycl_srcs}
  )
  _glimmer_utf8_manifest(strata-glimmer)
  target_include_directories(strata-glimmer PRIVATE ${_glimmer_sycl_includes})
  target_compile_definitions(strata-glimmer PRIVATE GLIMMER_VERSION="${GLIMMER_VERSION}" STRATA_GLIMMER_SYCL=1)
  if(STRATA_GLIMMER_AVX2 AND MSVC)
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  endif()
  target_link_libraries(strata-glimmer PRIVATE ${_glimmer_sycl_libs})
  target_link_options(strata-glimmer PRIVATE ${_glimmer_sycl_link})
  if(MSVC OR WIN32)
    target_link_options(strata-glimmer PRIVATE -Xlinker /STACK:33554432)
  endif()
  set_target_properties(strata-glimmer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  if(STRATA_BUILD_TESTS)
    set(_glimmer_sycl_test_srcs
      sycl/glimmer_sycl_tests.dp.cpp
      sycl/glimmer_sycl_rt.dp.cpp
      sycl/glimmer_sycl_kernels.dp.cpp
      sycl/glimmer_sycl_kquant.dp.cpp
      sycl/glimmer_sycl_xmx_esimd.dp.cpp
      sycl/glimmer_sycl_bitplane_esimd.dp.cpp
      sycl/w3/xe2_kv_q4_0_attn.dp.cpp
      sycl/w3/xe2_kvpack.dp.cpp
      sycl/glimmer_sycl_w3_bridge.dp.cpp
    )
    set_source_files_properties(sycl/glimmer_sycl_tests.dp.cpp PROPERTIES
      COMPILE_OPTIONS "${_glimmer_sycl_compile};${_glimmer_sycl_fp};-Wno-unused-parameter;-Wno-unused-variable;-Wno-deprecated-declarations"
    )
    add_executable(glimmer_unit_tests
      ${_glimmer_sycl_test_srcs}
      glimmer_vision.cpp
      ${_glimmer_cpu_ffn_srcs}
    )
    _glimmer_utf8_manifest(glimmer_unit_tests)
    target_include_directories(glimmer_unit_tests PRIVATE ${_glimmer_sycl_includes})
    target_compile_definitions(glimmer_unit_tests PRIVATE GLIMMER_VERSION="${GLIMMER_VERSION}" STRATA_GLIMMER_SYCL=1)
    target_link_libraries(glimmer_unit_tests PRIVATE ${_glimmer_sycl_libs})
    target_link_options(glimmer_unit_tests PRIVATE ${_glimmer_sycl_link})
    if(MSVC OR WIN32)
      target_link_options(glimmer_unit_tests PRIVATE -Xlinker /STACK:33554432)
    endif()
    set_target_properties(glimmer_unit_tests PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    enable_testing()
    add_test(NAME glimmer_unit_tests COMMAND glimmer_unit_tests)
    set_tests_properties(glimmer_unit_tests PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  return()
endif()

set(_glimmer_includes
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_glimmer_engine_root}/third_party/stb
  ${_glimmer_engine_root}/include
)

if(STRATA_ENABLE_HIP)
  # Cleanroom AMD HIP backend uses native Wave32 WMMA + tiled dense GEMMs (zero hipBLAS/rocBLAS/hipBLASLt!).
  set(_glimmer_libs
    hip::host
    Threads::Threads
  )
  set(_glimmer_hipblaslt_def "STRATA_GLIMMER_HAS_HIPBLASLT=0")
  set(_glimmer_gpu_srcs
    hip/glimmer_hip_engine.cu
    hip/glimmer_hip_quant.cu
    hip/glimmer_vision_hip.cu
    # Host-only: session-hash / identity primitives for --conversation-spill-persist
    # (hip/glimmer_conversation_spill.hpp); the payload format itself is glimmer-specific.
    ${_glimmer_engine_root}/src/core/conversation_file.cpp
  )
  set_source_files_properties(${_glimmer_gpu_srcs} PROPERTIES LANGUAGE HIP)
else()
  set(_glimmer_libs
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    Threads::Threads
  )
  set(_glimmer_volta_srcs
    glimmer_v70.cu
    glimmer_tiles70.cu
  )
  set(_glimmer_gpu_srcs
    glimmer_engine.cu
    nc_kquant_kernels.cu
    glimmer_vision_cuda.cu
    ${_glimmer_volta_srcs}
  )

  # Blackwell Wave-2 kernel bridge: compiled strictly for whichever of {120a, 121a} are requested
  # so sm_61..sm_90 never compile Blackwell PTX (TMA / PDL / block-scaled MMA) while keeping
  # sm_120 (BW_BIG/BW_SMALL) and sm_121 (DGX Spark GB10) cleanly separated at runtime.
  set(_glimmer_has_sm120_wave2 OFF)
  set(_glimmer_w2_archs "")
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
    string(JOIN ";" _glimmer_arch_str ${CMAKE_CUDA_ARCHITECTURES})
    if(_glimmer_arch_str MATCHES "(^|;)120a?($|;)")
      list(APPEND _glimmer_w2_archs "120a")
    endif()
    if(_glimmer_arch_str MATCHES "(^|;)121a?($|;)")
      list(APPEND _glimmer_w2_archs "121a")
    endif()
    if(_glimmer_w2_archs)
      set(_glimmer_has_sm120_wave2 ON)
    endif()
  endif()
  if(_glimmer_has_sm120_wave2)
    string(JOIN ";" _glimmer_w2_archs_str ${_glimmer_w2_archs})
    add_library(glimmer_sm120_wave2_obj OBJECT glimmer_sm120_wave2.cu)
    set_target_properties(glimmer_sm120_wave2_obj PROPERTIES
      CUDA_ARCHITECTURES "${_glimmer_w2_archs_str}"
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
    )
    target_include_directories(glimmer_sm120_wave2_obj PRIVATE ${_glimmer_includes})
    target_compile_definitions(glimmer_sm120_wave2_obj PRIVATE STRATA_GLIMMER_HAS_SM120_WAVE2=1)
    target_compile_options(glimmer_sm120_wave2_obj PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>
    )
    if(WIN32 AND MSVC)
      set_target_properties(glimmer_sm120_wave2_obj PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    endif()
    list(APPEND _glimmer_gpu_srcs $<TARGET_OBJECTS:glimmer_sm120_wave2_obj>)
    message(STATUS "strata-glimmer: enabled Blackwell Wave-2 kernel bridge (archs=${_glimmer_w2_archs_str})")
  endif()
endif()
if(UNIX AND NOT APPLE)
  list(APPEND _glimmer_libs ${CMAKE_DL_LIBS})
endif()

add_executable(strata-glimmer
  glimmer_main.cpp
  glimmer_vision.cpp
  ${_glimmer_gpu_srcs}
  ${_glimmer_cpu_ffn_srcs}
)
_glimmer_utf8_manifest(strata-glimmer)
if(_glimmer_standalone)
  if(STRATA_ENABLE_HIP)
    set_target_properties(strata-glimmer PROPERTIES HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
  else()
    set_target_properties(strata-glimmer PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
endif()
target_include_directories(strata-glimmer PRIVATE ${_glimmer_includes})
target_compile_definitions(strata-glimmer PRIVATE GLIMMER_VERSION="${GLIMMER_VERSION}")
if(STRATA_ENABLE_HIP)
  target_compile_definitions(strata-glimmer PRIVATE
    STRATA_GLIMMER_HIP=1
    STRATA_VISION_CUDA=1
    $<$<COMPILE_LANGUAGE:HIP>:STRATA_USE_HIP=1>
    ${_glimmer_hipblaslt_def}
    $<$<BOOL:${WIN32}>:_CRT_SECURE_NO_WARNINGS>
  )
  target_compile_options(strata-glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-value>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off;-Wno-unused-value>
  )
  if(WIN32)
    list(APPEND _glimmer_libs dxgi)
  endif()
else()
  target_compile_definitions(strata-glimmer PRIVATE
    STRATA_VISION_CUDA=1
    $<$<BOOL:${_glimmer_has_sm120_wave2}>:STRATA_GLIMMER_HAS_SM120_WAVE2=1>
  )
  target_compile_options(strata-glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off>
  )
endif()
# GCC/Clang x86-64 uses per-function runtime CPUID dispatch in glimmer_vision.cpp with no file-level AVX2 flag.
# MSVC opt-in stays OFF by default so baseline TUs are never tainted with AVX2.
if(STRATA_GLIMMER_AVX2 AND MSVC)
  set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
endif()
target_link_libraries(strata-glimmer PRIVATE ${_glimmer_libs})
if(WIN32)
  if(MSVC)
    target_link_options(strata-glimmer PRIVATE /STACK:33554432)
    if(NOT STRATA_ENABLE_HIP)
      set_target_properties(strata-glimmer PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
    endif()
  elseif(STRATA_ENABLE_HIP)
    target_link_options(strata-glimmer PRIVATE "LINKER:/STACK:33554432")
  endif()
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(STRATA_BUILD_TESTS)
  add_executable(glimmer_protocol_tests
    tests/glimmer_protocol_tests.cpp
  )
  target_include_directories(glimmer_protocol_tests PRIVATE ${_glimmer_includes})
  set_target_properties(glimmer_protocol_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  enable_testing()
  add_test(NAME glimmer_protocol_tests COMMAND glimmer_protocol_tests)

  add_executable(glimmer_planner_test
    tests/glimmer_planner_test.cpp
  )
  target_include_directories(glimmer_planner_test PRIVATE ${_glimmer_includes})
  set_target_properties(glimmer_planner_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME glimmer_planner_test COMMAND glimmer_planner_test)

  # HIP-only conversation-spill file format (hip/glimmer_conversation_spill.hpp): host-only,
  # reuses the main engine's session-hash/identity primitives.
  add_executable(glimmer_conversation_spill_test
    tests/glimmer_conversation_spill_test.cpp
    ${_glimmer_engine_root}/src/core/conversation_file.cpp
  )
  target_include_directories(glimmer_conversation_spill_test PRIVATE ${_glimmer_includes})
  target_compile_features(glimmer_conversation_spill_test PRIVATE cxx_std_20)
  set_target_properties(glimmer_conversation_spill_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME glimmer_conversation_spill_test COMMAND glimmer_conversation_spill_test)
endif()

if(STRATA_BUILD_TESTS AND NOT STRATA_ENABLE_HIP)
  set(_glimmer_unit_test_srcs
    tests/glimmer_unit_tests.cu
    glimmer_vision.cpp
    glimmer_vision_cuda.cu
    nc_kquant_kernels.cu
    ${_glimmer_volta_srcs}
    ${_glimmer_cpu_ffn_srcs}
  )
  if(_glimmer_has_sm120_wave2)
    list(APPEND _glimmer_unit_test_srcs $<TARGET_OBJECTS:glimmer_sm120_wave2_obj>)
  endif()
  add_executable(glimmer_unit_tests ${_glimmer_unit_test_srcs})
  _glimmer_utf8_manifest(glimmer_unit_tests)
  if(_glimmer_standalone)
    set_target_properties(glimmer_unit_tests PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  target_include_directories(glimmer_unit_tests PRIVATE ${_glimmer_includes})
  target_compile_definitions(glimmer_unit_tests PRIVATE
    GLIMMER_VERSION="${GLIMMER_VERSION}"
    STRATA_VISION_CUDA=1
    $<$<BOOL:${_glimmer_has_sm120_wave2}>:STRATA_GLIMMER_HAS_SM120_WAVE2=1>
  )
  target_compile_options(glimmer_unit_tests PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-ffp-contract=off>
  )
  target_link_libraries(glimmer_unit_tests PRIVATE ${_glimmer_libs})
  if(MSVC)
    target_link_options(glimmer_unit_tests PRIVATE /STACK:33554432)
    set_target_properties(glimmer_unit_tests PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  endif()
  set_target_properties(glimmer_unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  enable_testing()
  add_test(NAME glimmer_unit_tests COMMAND glimmer_unit_tests)
  set_tests_properties(glimmer_unit_tests PROPERTIES SKIP_RETURN_CODE 77)
endif()
