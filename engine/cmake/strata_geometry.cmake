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

# The looped-core adapter (--loop-adapter, the owner's Qwen4-35B-A3B-Loop.safetensors, community #7673) is compiled into the q4_lite shape only:
# every other build (Flash-Next, Qwen3.6, Ling, Hy4, Inkling, SYCL ...) compiles the text it had before the adapter (STRATA_WITH_LOOP undefined).
set(STRATA_WITH_LOOP_BUILD OFF)
if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite")
  set(STRATA_WITH_LOOP_BUILD ON)
  add_compile_definitions(STRATA_WITH_LOOP=1)
  message(STATUS "strata: looped-core adapter compiled in (STRATA_WITH_LOOP)")
endif()

# The Qwen4-35B-A3B decode / prefill speed-ups (include/strata/core/q4_opt.hpp, ported from alesha-pro/Strata qwen4-opt): the q4_lite shape only,
# every other build compiles the text it had before (STRATA_Q4_OPT undefined).  STRATA_Q4_OPT=0 in the environment switches them off at run time.
# The CUDA build only (-DSTRATA_ENABLE_CUDA=ON): a HIP q4_lite build (measured on no AMD card) and a Metal / SYCL / CPU-only q4_lite build compile the text they had (the fused router kernel
# native_router_topk_logits exists in kernels/cuda/native_router.cu only: a Metal q4_lite build with the macro on failed to link, found by the final pass on 507f1b34b2).
if(NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite" AND STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)
  add_compile_definitions(STRATA_Q4_OPT=1)
endif()
# Strix Halo (owner/gpu-strixhalo-q4): -DSTRATA_HALO_Q4_BUILD=ON compiles the same speed-ups into the HIP q4_lite build, plus the Strix Halo paths of
# include/strata/core/halo_q4.hpp.  OFF by default: every build without it (the released HIP engines included) compiles the text it had.  With it ON
# nothing changes at run time either until STRATA_HALO_Q4=1 is set on a Strix Halo (gfx1151, 40 CUs, integrated); every other card refuses the switch.
option(STRATA_HALO_Q4_BUILD "HIP q4_lite: compile the Strix Halo (gfx1151) Qwen4 speed paths (run-time switch STRATA_HALO_Q4=1, off by default)" OFF)
if(STRATA_HALO_Q4_BUILD AND NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite" AND STRATA_ENABLE_HIP)
  add_compile_definitions(STRATA_Q4_OPT=1 STRATA_HALO_Q4_BUILD=1)
  message(STATUS "strata: Strix Halo Qwen4 paths compiled in (STRATA_HALO_Q4_BUILD; run-time switch STRATA_HALO_Q4=1)")
elseif(STRATA_HALO_Q4_BUILD)
  message(STATUS "strata: STRATA_HALO_Q4_BUILD ignored (it applies to -DSTRATA_ENABLE_HIP=ON -DSTRATA_GEOMETRY=q4_lite only)")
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
