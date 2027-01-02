# cmake/backends/comm.cmake - src/comm: expert-parallel dispatch with one copy per destination card (STRATA_UNIEP_MULTICAST),
# the fixed-slot combine and the comm -> comp task cursor (STRATA_UNIEP_COMM_COMP).  Nothing here is linked into an engine
# binary: the engine includes the header-only planner (src/comm/uniep.hpp) behind its switch, and these targets are its tests.
#
#   test_uniep_multicast_determinism  CPU only: the Stirling arithmetic, measured dispatch plans, combine determinism, task order
#   strata_comm_gpu                   CUDA: src/comm/uniep_kernels.cu
#   test_uniep_multicast_gpu          CUDA: one or two cards; exit 77 (a stated skip) without a device
#
# Called from CMakeLists.txt after strata_mgpu().
macro(strata_comm)
  if(STRATA_BUILD_TESTS)
    add_executable(test_uniep_multicast_determinism tests/comm/test_uniep_multicast_determinism.cpp)
    target_include_directories(test_uniep_multicast_determinism PRIVATE include)
    target_compile_features(test_uniep_multicast_determinism PRIVATE cxx_std_20)
    add_test(NAME test_uniep_multicast_determinism COMMAND test_uniep_multicast_determinism)
    set_tests_properties(test_uniep_multicast_determinism PROPERTIES TIMEOUT 300)
  endif()
  if(STRATA_ENABLE_CUDA AND NOT STRATA_HIP_GFX906)
    add_library(strata_comm_gpu STATIC src/comm/uniep_kernels.cu)
    target_include_directories(strata_comm_gpu PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(strata_comm_gpu PUBLIC ${_strata_gpu_runtime_target})
    if(STRATA_BUILD_TESTS)
      add_executable(test_uniep_multicast_gpu tests/comm/test_uniep_multicast_gpu.cu)
      target_include_directories(test_uniep_multicast_gpu PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(test_uniep_multicast_gpu PRIVATE strata_comm_gpu)
      add_test(NAME test_uniep_multicast_gpu COMMAND test_uniep_multicast_gpu)
      set_tests_properties(test_uniep_multicast_gpu PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    endif()
  endif()
endmacro()
