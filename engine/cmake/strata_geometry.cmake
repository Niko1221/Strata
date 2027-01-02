# cmake/strata_geometry.cmake - choose the model shape the kernels are compiled for (include/strata/core/geometry.hpp).
#
#   -DSTRATA_GEOMETRY=<name>        include/strata/core/geometries/<name>.hpp   (default: flash_next)
#   -DSTRATA_GEOMETRY_FILE=<path>   any geometry header, for a shape that is not in the tree yet (day one of a new model)
#
# With neither set (or STRATA_GEOMETRY=flash_next) nothing is added: no include directory, no definition, so the compile
# commands are the ones the build had before shapes were selectable.  Otherwise a one-line header
# <build>/strata_geometry/strata/core/geometry_selected.hpp names the chosen file and its directory goes first on the include
# path (geometry.hpp picks it up with __has_include).  Included by CMakeLists.txt, metal/CMakeLists.txt and sycl/CMakeLists.txt
# before any target is declared.
set(STRATA_GEOMETRY "flash_next" CACHE STRING "model shape the kernels are compiled for: a header in include/strata/core/geometries")
set(STRATA_GEOMETRY_FILE "" CACHE FILEPATH "a geometry header outside the tree (overrides STRATA_GEOMETRY)")

get_filename_component(_strata_geo_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(_strata_geo_dir "${_strata_geo_root}/include/strata/core/geometries")
file(GLOB _strata_geo_all RELATIVE "${_strata_geo_dir}" "${_strata_geo_dir}/*.hpp")
string(REGEX REPLACE "\.hpp" "" _strata_geo_names "${_strata_geo_all}")
list(SORT _strata_geo_names)

set(_strata_geo_header "")
if(STRATA_GEOMETRY_FILE)
  if(NOT EXISTS "${STRATA_GEOMETRY_FILE}")
    message(FATAL_ERROR "STRATA_GEOMETRY_FILE=${STRATA_GEOMETRY_FILE} does not exist")
  endif()
  get_filename_component(_strata_geo_header "${STRATA_GEOMETRY_FILE}" ABSOLUTE)
  get_filename_component(_strata_geo_label "${STRATA_GEOMETRY_FILE}" NAME_WE)
elseif(NOT STRATA_GEOMETRY STREQUAL "flash_next")
  if(NOT EXISTS "${_strata_geo_dir}/${STRATA_GEOMETRY}.hpp")
    string(REPLACE ";" ", " _strata_geo_list "${_strata_geo_names}")
    message(FATAL_ERROR "STRATA_GEOMETRY=${STRATA_GEOMETRY}: no include/strata/core/geometries/${STRATA_GEOMETRY}.hpp (have: ${_strata_geo_list})")
  endif()
  set(_strata_geo_header "${_strata_geo_dir}/${STRATA_GEOMETRY}.hpp")
  set(_strata_geo_label "${STRATA_GEOMETRY}")
endif()

# The Qwen4-35B-A3B row widths: q4_lite (40 layers) and agnes31 (Agnes 3.1 Flash, 48 layers).  The two differ in the
# layer count only, so both compile the same sources and definitions below.
set(STRATA_QWEN4_35B_SHAPE OFF)
if(NOT STRATA_GEOMETRY_FILE AND (STRATA_GEOMETRY STREQUAL "q4_lite" OR STRATA_GEOMETRY STREQUAL "agnes31"))
  set(STRATA_QWEN4_35B_SHAPE ON)
endif()

# Qwen4-35B-A3B geometry fence (STRATA_Q4_LITE=1): defined ONLY for the two shapes above (and not
# STRATA_GEOMETRY_FILE), so mature STRATA_GEOMETRY=flash_next (Qwen3.8-Flash-Next) compiles identically to v0.2.46
# with zero functional changes when shared core/program/prefill/CUDA files carry Qwen4 v0.2.47+ paths.
if(STRATA_QWEN4_35B_SHAPE)
  add_compile_definitions(STRATA_Q4_LITE=1)
endif()

# The looped-core adapter (--loop-adapter, the owner's Qwen4-35B-A3B-Loop.safetensors, community #7673) is compiled into the q4_lite shape only:
# every other build (Flash-Next, Qwen3.6, Ling, Hy4, Inkling, SYCL ...) compiles the text it had before the adapter (STRATA_WITH_LOOP undefined).
set(STRATA_WITH_LOOP_BUILD OFF)
if(STRATA_QWEN4_35B_SHAPE)
  set(STRATA_WITH_LOOP_BUILD ON)
  add_compile_definitions(STRATA_WITH_LOOP=1)
  message(STATUS "strata: looped-core adapter compiled in (STRATA_WITH_LOOP)")
endif()

# The Qwen4-35B-A3B decode / prefill speed-ups (include/strata/core/q4_opt.hpp, ported from alesha-pro/Strata qwen4-opt): the q4_lite shape only,
# every other build compiles the text it had before (STRATA_Q4_OPT undefined).  STRATA_Q4_OPT=0 in the environment switches them off at run time.
# Enabled on CUDA and HIP builds.  On HIP the macro is there only for the STRATA_RDNA23 cards: q4_opt_enabled() is rdna23_active() there (an RX 7900 XT /
# RX 6700 XT with STRATA_RDNA23=1), and the compile-time-only 2048-wide reads (native_bf16.cu, verify_kernels.cu) ask it through their `fast` bits, so
# every other AMD card runs the text a build without the macro ran (0.1.75.1).  Metal / SYCL / CPU-only q4_lite builds keep it off
# (native_router.cu is CUDA/HIP-only: a Metal q4_lite build with the macro on failed to link, found by the final pass on 507f1b34b2).
if(STRATA_QWEN4_35B_SHAPE AND (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP))
  add_compile_definitions(STRATA_Q4_OPT=1)
endif()
# SpecMoEOff++ PLE batch reads (PleTable::issue_batch_raw / collect_batch_raw, the 256-row stack path of PleReader::issue): the q4_lite shape only,
# on every backend.  Every other build (Flash-Next, Hy4-Flash GGUF, Ling, Inkling ...) compiles ngram.cpp, ngram.hpp and ple_reader.cpp as they were
# before (STRATA_Q4_PLE_BATCH_BUILD undefined: PleReader keeps its 64-row stack path).
if(STRATA_QWEN4_35B_SHAPE)
  add_compile_definitions(STRATA_Q4_PLE_BATCH_BUILD=1)
endif()
# Strix Halo (owner/gpu-strixhalo-q4): -DSTRATA_HALO_Q4_BUILD=ON lets q4_opt_enabled() ask the Strix Halo switch (include/strata/core/halo_q4.hpp) on a HIP q4_lite build
# (STRATA_Q4_OPT itself is already defined for every HIP q4_lite build above).  OFF by default: every build without it compiles the text it had.  With it ON nothing
# changes at run time either until STRATA_HALO_Q4=1 is set on a Strix Halo (gfx1151, 40 CUs, integrated); every other card refuses the switch, and the
# compile-time-only 2048-wide reads of native_bf16.cu / verify_kernels.cu stay off on it (the fast bit comes from q4_opt_enabled()).
option(STRATA_HALO_Q4_BUILD "HIP q4_lite: compile the Strix Halo (gfx1151) Qwen4 speed paths (run-time switch STRATA_HALO_Q4=1, off by default)" OFF)
if(STRATA_HALO_Q4_BUILD AND STRATA_QWEN4_35B_SHAPE AND STRATA_ENABLE_HIP)
  add_compile_definitions(STRATA_HALO_Q4_BUILD=1)
  message(STATUS "strata: Strix Halo Qwen4 paths compiled in (STRATA_HALO_Q4_BUILD; run-time switch STRATA_HALO_Q4=1)")
elseif(STRATA_HALO_Q4_BUILD)
  message(STATUS "strata: STRATA_HALO_Q4_BUILD ignored (it applies to -DSTRATA_ENABLE_HIP=ON -DSTRATA_GEOMETRY=q4_lite only)")
endif()

# Qwen4 .strata experts on the main engine (Q4S: Q4sExpertSource, the q4s_* GPU kernels, the Q4S CPU rows, layout v6, MTP.strata), the q4_lite
# shape of the CUDA and HIP engines only (STRATA_HAVE_Q4S).  Every other build - Flash-Next and the other shapes, Metal, CPU-only - compiles the
# text it had before: no q4lite sources, no zstd, no .strata reader, no q4s_expert.cu, and the shared files' Q4S code is compiled out.
# engine/sycl sets the same definition from its own STRATA_SYCL_Q4S (sycl/CMakeLists.txt).  -DSTRATA_Q4S=OFF leaves it out of a q4_lite build.
option(STRATA_Q4S "CUDA / HIP q4_lite builds: compile the Qwen4 .strata (Q4S) expert route of the main engine" ON)
set(STRATA_HAVE_Q4S_BUILD OFF)
if(STRATA_Q4S AND STRATA_QWEN4_35B_SHAPE AND
   (STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP OR STRATA_HIP_GFX906))
  set(STRATA_HAVE_Q4S_BUILD ON)
  add_compile_definitions(STRATA_HAVE_Q4S=1)
  message(STATUS "strata: Qwen4 .strata (Q4S) expert route compiled in (STRATA_HAVE_Q4S)")
endif()

# Blackwell sm_120 Qwen4-35B-A3B wide-step / fill-the-card kernel pack (STRATA_Q4_SM120_FILL=1):
# compiled ONLY into CUDA q4_lite builds (NOT flash_next, NOT HIP/gfx906, NOT Metal/SYCL, NOT CPU-only)
# so mature Qwen3.8-Flash-Next (strata-engine) and all non-CUDA backends stay 100% untouched.
set(STRATA_Q4_SM120_FILL_BUILD OFF)
if(STRATA_QWEN4_35B_SHAPE AND
   STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
  set(STRATA_Q4_SM120_FILL_BUILD ON)
  add_compile_definitions(STRATA_Q4_SM120_FILL=1)
  message(STATUS "strata: Qwen4 sm_120 wide-step kernel pack compiled in (STRATA_Q4_SM120_FILL)")
endif()

if(_strata_geo_header)
  set(_strata_geo_out "${CMAKE_BINARY_DIR}/strata_geometry")
  file(MAKE_DIRECTORY "${_strata_geo_out}/strata/core")
  file(WRITE "${_strata_geo_out}/strata/core/geometry_selected.hpp.tmp"
       "// written by cmake/strata_geometry.cmake: the shape this build is compiled for\n#pragma once\n#include \"${_strata_geo_header}\"\n")
  configure_file("${_strata_geo_out}/strata/core/geometry_selected.hpp.tmp" "${_strata_geo_out}/strata/core/geometry_selected.hpp" COPYONLY)
  include_directories(BEFORE "${_strata_geo_out}")
  # --kv fp8 (include/strata/kernels/kv_fp8.hpp) is compiled into the non-default geometries only: the Flash-Next kernels stay the text they were
  add_compile_definitions(STRATA_KV_FP8=1)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_strata_geo_header}")
  message(STATUS "strata: compiled geometry ${_strata_geo_label} (${_strata_geo_header})")
else()
  message(STATUS "strata: compiled geometry flash_next (default)")
endif()
