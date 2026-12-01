# The clean-room round (P2): unit tests of the rewritten pieces, built from the spec vectors in tests/data/clean_p2 and, while the
# old implementation still exists, compared bit for bit with it as a compiled black box (the "oracle_cmp" tests: delete them with the
# old file).  Every test here is CPU-only and needs no model.
if(STRATA_BUILD_TESTS)
  set(_cp2_dir ${CMAKE_CURRENT_SOURCE_DIR}/tests/clean_p2)
  set(_cp2_data ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/clean_p2)

  function(strata_clean_p2_test name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_cp2_dir})
    target_compile_definitions(${name} PRIVATE STRATA_CLEAN_P2_DATA="${_cp2_data}")
    if(NOT MSVC)
      target_compile_options(${name} PRIVATE -ffp-contract=off)
    else()
      target_compile_options(${name} PRIVATE /fp:precise)
    endif()
    add_test(NAME ${name} COMMAND ${name})
  endfunction()

  # P-3: artifact/dequant_clean.hpp (to become dequant.hpp)
  strata_clean_p2_test(dequant_vectors_test ${_cp2_dir}/dequant_vectors_test.cpp)
  # P-2: kernels/rope_yarn_math.hpp
  strata_clean_p2_test(rope_yarn_golden_test ${_cp2_dir}/rope_yarn_golden_test.cpp)
  # P-1: hip_compat/dp4a_rdna1.hpp, host emulation of the RDNA1 form
  strata_clean_p2_test(dp4a_rdna1_host_test ${_cp2_dir}/dp4a_rdna1_host_test.cpp)
  # P-5: src/kernels/cpu/expert_oracle_parts.hpp
  strata_clean_p2_test(expert_oracle_parts_test ${_cp2_dir}/expert_oracle_parts_test.cpp)
  # TRANSITION (delete with the old artifact/dequant.hpp): the clean dequantisers against the old header, bit for bit
  strata_clean_p2_test(dequant_oracle_cmp_test ${_cp2_dir}/dequant_oracle_cmp_test.cpp ${_cp2_dir}/dequant_oracle_tu.cpp)
endif()
