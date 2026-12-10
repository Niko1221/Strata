# cmake -P cmake/strata_kv_fp8_test.cmake   (no compiler, no GPU: the default of the STRATA_KV_FP8 definition, cmake/strata_kv_fp8.cmake)
include("${CMAKE_CURRENT_LIST_DIR}/strata_kv_fp8.cmake")
function(expect mode geometry hip archs want)
  strata_kv_fp8_decide("${mode}" "${geometry}" "${hip}" "${archs}" got why)
  if(NOT "${got}" STREQUAL "${want}")
    message(FATAL_ERROR "mode=${mode} geometry=${geometry} hip=${hip} archs='${archs}': got ${got} (${why}) want ${want}")
  endif()
endfunction()
# the default of the option (cmake/strata_geometry.cmake) is ON: the definition everywhere, as before; AUTO is opt-in
file(READ "${CMAKE_CURRENT_LIST_DIR}/strata_geometry.cmake" _geo)
string(REGEX MATCH "set\\(STRATA_KV_FP8_BUILD \"([A-Za-z]+)\" CACHE" _m "${_geo}")
if(NOT CMAKE_MATCH_1 STREQUAL "ON")
  message(FATAL_ERROR "STRATA_KV_FP8_BUILD default is '${CMAKE_MATCH_1}', want ON (the upstream behaviour)")
endif()
foreach(_g q4_lite qwen36 inkling "")
  foreach(_a "gfx1100" "gfx1101;gfx1102" "gfx1201" "")
    expect(ON "${_g}" TRUE "${_a}" ON)              # the default value compiles --kv fp8 into every HIP build
  endforeach()
  expect(ON "${_g}" FALSE "" ON)                    # and into every CUDA / CPU-only build
endforeach()
# opt-in AUTO on the measured case: q4_lite on RDNA3
expect(AUTO q4_lite TRUE "gfx1100" OFF)
expect(AUTO q4_lite TRUE "gfx1101" OFF)
expect(AUTO q4_lite TRUE "gfx1102" OFF)
expect(AUTO q4_lite TRUE "gfx1100:xnack-" OFF)
expect(AUTO q4_lite TRUE "gfx1100;gfx1101" OFF)
expect(AUTO q4_lite TRUE "gfx1100 gfx1102" OFF)
expect(auto q4_lite TRUE "gfx1100" OFF)
# AUTO everywhere else: what the build did before (ON)
expect(AUTO q4_lite TRUE "gfx1201" ON)
expect(AUTO q4_lite TRUE "gfx1200" ON)
expect(AUTO q4_lite TRUE "gfx1100;gfx1201" ON)      # a mixed fat binary keeps the code
expect(AUTO q4_lite TRUE "gfx1030" ON)
expect(AUTO q4_lite TRUE "gfx1103" ON)              # not measured
expect(AUTO q4_lite TRUE "gfx1151" ON)
expect(AUTO q4_lite TRUE "gfx906" ON)
expect(AUTO q4_lite TRUE "" ON)                     # no architecture given: no decision
expect(AUTO q4_lite FALSE "gfx1100" ON)             # CUDA / CPU-only / Metal build: HIP off
expect(AUTO q4_lite FALSE "" ON)
expect(AUTO qwen36 TRUE "gfx1100" ON)               # other geometries (not measured)
expect(AUTO "" TRUE "gfx1100" ON)                   # STRATA_GEOMETRY_FILE
expect(AUTO inkling TRUE "gfx1100" ON)
# explicit switch wins
expect(ON q4_lite TRUE "gfx1100" ON)
expect(OFF q4_lite TRUE "gfx1201" OFF)
expect(OFF q4_lite FALSE "" OFF)
expect(on q4_lite FALSE "" ON)
# a bad value stops the configure
file(WRITE "${CMAKE_CURRENT_LIST_DIR}/.kvfp8_bad.cmake" "include(\"${CMAKE_CURRENT_LIST_DIR}/strata_kv_fp8.cmake\")\nstrata_kv_fp8_decide(maybe q4_lite TRUE gfx1100 a b)\n")
execute_process(COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_LIST_DIR}/.kvfp8_bad.cmake" RESULT_VARIABLE _r OUTPUT_QUIET ERROR_QUIET)
file(REMOVE "${CMAKE_CURRENT_LIST_DIR}/.kvfp8_bad.cmake")
if(_r EQUAL 0)
  message(FATAL_ERROR "STRATA_KV_FP8_BUILD=maybe was accepted")
endif()
message(STATUS "strata_kv_fp8_test: ok")
