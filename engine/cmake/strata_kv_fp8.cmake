# cmake/strata_kv_fp8.cmake - does this build compile the `--kv fp8` code (the STRATA_KV_FP8 definition)?  Pure function, usable in cmake -P
# (cmake/strata_kv_fp8_test.cmake; no compiler, no GPU).
#
#   strata_kv_fp8_decide(<mode> <geometry> <hip> <archs> <out_on> <out_why>)
#     mode      ON | AUTO | OFF  (-DSTRATA_KV_FP8_BUILD=; the default is ON = the definition everywhere, as upstream; AUTO is opt-in)
#     geometry  the STRATA_GEOMETRY name ("" for a STRATA_GEOMETRY_FILE build)
#     hip       true when the build is a HIP build (STRATA_ENABLE_HIP, or Q4LITE_HIP of the standalone strata-q4-lite)
#     archs     the HIP architecture list (";" or " " separated; "" = the build's own default)
#     out_on    ON / OFF; out_why  a short sentence for the configure log (and the engine's startup line)
#
# AUTO = what the build always did (definition ON), except a HIP q4_lite build whose every architecture is RDNA3 (gfx1100 / gfx1101 / gfx1102):
# RDNA3 has no FP8 matrix cores, and the compiled-in fp8 branches of the INT8 KV kernels (a uniform runtime test per K/V load, one more kernel
# parameter) cost the Qwen4 decode 16 % / 22 % on a gfx1100 card (q4dfp8, n = 3: short decode 103.0 -> 122.4 tok/s, edit decode 134.8 -> 173.6;
# both arms ran --kv int8, so the fp8 branches never executed: a code-generation cost).  Every other architecture (gfx12, CUDA, CPU-only,
# a mixed list such as gfx1100;gfx1201) and every other geometry keeps the definition.
function(strata_kv_fp8_decide mode geometry hip archs out_on out_why)
  string(TOUPPER "${mode}" _mode)
  if(NOT _mode STREQUAL "AUTO" AND NOT _mode STREQUAL "ON" AND NOT _mode STREQUAL "OFF")
    message(FATAL_ERROR "STRATA_KV_FP8_BUILD must be AUTO, ON or OFF (got '${mode}')")
  endif()
  if(_mode STREQUAL "ON")
    set(${out_on} ON PARENT_SCOPE)
    set(${out_why} "STRATA_KV_FP8_BUILD=ON" PARENT_SCOPE)
    return()
  endif()
  if(_mode STREQUAL "OFF")
    set(${out_on} OFF PARENT_SCOPE)
    set(${out_why} "STRATA_KV_FP8_BUILD=OFF" PARENT_SCOPE)
    return()
  endif()
  set(${out_on} ON PARENT_SCOPE)
  set(${out_why} "AUTO: unchanged" PARENT_SCOPE)
  if(NOT hip OR NOT geometry STREQUAL "q4_lite")
    return()
  endif()
  string(REPLACE " " ";" _list "${archs}")
  set(_n 0)
  set(_rdna3 TRUE)
  foreach(_a IN LISTS _list)
    if(_a STREQUAL "")
      continue()
    endif()
    math(EXPR _n "${_n} + 1")
    string(REGEX REPLACE ":.*$" "" _base "${_a}")   # gfx1100:xnack- -> gfx1100
    if(NOT _base MATCHES "^gfx110[012]$")
      set(_rdna3 FALSE)
    endif()
  endforeach()
  if(_n GREATER 0 AND _rdna3)
    set(${out_on} OFF PARENT_SCOPE)
    set(${out_why} "AUTO: gfx11 (RDNA3, ${archs}) q4_lite: fp8 route off (RDNA3 has no FP8 matrix cores; -DSTRATA_KV_FP8_BUILD=ON restores --kv fp8)" PARENT_SCOPE)
  endif()
endfunction()
