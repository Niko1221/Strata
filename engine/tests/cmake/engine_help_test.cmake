execute_process(
  COMMAND "${STRATA_EXECUTABLE}" --help
  RESULT_VARIABLE result
  OUTPUT_VARIABLE out
  ERROR_VARIABLE err
  TIMEOUT 20)
if(NOT result STREQUAL "0")
  message(FATAL_ERROR "strata --help exited with ${result}\n${out}${err}")
endif()
string(FIND "${out}${err}" "Decode about 3% slower" percent)
if(percent EQUAL -1)
  message(FATAL_ERROR "strata --help did not print the deterministic-mode percentage\n${out}${err}")
endif()
