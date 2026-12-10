# #7754: `strata --help` must print the whole help and exit 0.
#
# The help is one format string handed to fprintf with no arguments (engine/src/program/generate.cpp, usage()), so
# every literal percent in it has to be written %%.  An unescaped "%" made fprintf read a string argument that was
# never passed: a release build segfaulted partway through the help, and anything that reads the help - an updater's
# sanity check, `strata tune`'s candidate table - saw a truncated or crashed run instead of the options.
#
# Run as:  cmake -DSTRATA_EXECUTABLE=<path to strata> -P engine/tests/cmake/engine_help_test.cmake
execute_process(
  COMMAND "${STRATA_EXECUTABLE}" --help
  RESULT_VARIABLE result
  OUTPUT_VARIABLE out
  ERROR_VARIABLE err
  TIMEOUT 60)
if(NOT result STREQUAL "0")
  message(FATAL_ERROR "strata --help exited with ${result}\n${out}${err}")
endif()
# usage() writes the help to stderr; the line that carried the unescaped percent must now be intact.
string(FIND "${out}${err}" "Decode about 3% slower" percent)
if(percent EQUAL -1)
  message(FATAL_ERROR "strata --help did not print the deterministic-mode percentage intact\n${out}${err}")
endif()
message(STATUS "ok   strata --help exits 0 and prints the deterministic-mode line")
