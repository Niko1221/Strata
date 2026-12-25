# cmake/backends/mgpu.cmake - strata_mgpu, the shared multi-GPU layer (PLAN-MULTIGPU.md section 3), phase P0: nothing in the engine calls it yet.
#
#   strata_mgpu_core   CPU only, no GPU header: the topology data model (DeviceSet, JSON), the placement planner, the transport choice, PCIe/sysfs reading.
#                      Built wherever tests are built or a GPU backend is on; its unit tests need no GPU and run on any CPU runner.
#   strata_mgpu        GPU builds (CUDA, and HIP through the hip_compat shim): DeviceGuard, the topology probe, the peer-copy and host-staged transports.
#   strata-topo        the probe as a program (`strata topo --json` in the Terminal runs it).
#
# Called from CMakeLists.txt after strata_cpu_tests(); `_strata_gpu_runtime_target` / `_strata_gpu_include_directories` are set by then.
macro(strata_mgpu)
  if(STRATA_BUILD_TESTS OR STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    add_library(strata_mgpu_core STATIC
      src/mgpu/device_set.cpp src/mgpu/placement.cpp src/mgpu/transport_choice.cpp src/mgpu/pcie_link.cpp)
    target_include_directories(strata_mgpu_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_features(strata_mgpu_core PUBLIC cxx_std_20)
    target_link_libraries(strata_mgpu_core PUBLIC strata_warnings ${CMAKE_DL_LIBS})
  endif()

  if(STRATA_BUILD_TESTS)
    foreach(_t device_set_test placement_test transport_choice_test pcie_link_test)
      add_executable(mgpu_${_t} tests/mgpu/${_t}.cpp)
      target_link_libraries(mgpu_${_t} PRIVATE strata_mgpu_core)
      add_test(NAME mgpu_${_t} COMMAND mgpu_${_t})
      set_tests_properties(mgpu_${_t} PROPERTIES TIMEOUT 120)
    endforeach()
  endif()

  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    add_library(strata_mgpu STATIC
      src/mgpu/device_guard.cpp src/mgpu/probe.cpp src/mgpu/probe_kernels.cu src/mgpu/transport_rt.cpp)
    target_include_directories(strata_mgpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(strata_mgpu PUBLIC strata_mgpu_core ${_strata_gpu_runtime_target})
    if(STRATA_ENABLE_HIP)
      # On HIP cudaMemGetInfo is strata::hip_compat::mem_get_info (strata_core, src/core/device.cu), and strata_core
      # refers to expert_layout() in strata_kernels_cpu: mgpu_probe_test did not link without both.
      target_link_libraries(strata_mgpu PUBLIC strata_core strata_kernels_cpu)
    endif()

    add_executable(strata-topo src/mgpu/topo_main.cpp)
    strata_utf8_manifest(strata-topo)
    target_link_libraries(strata-topo PRIVATE strata_mgpu)

    # GPU tests: a stated skip (exit 77) on a machine with too few devices, never a silent pass
    if(STRATA_BUILD_TESTS)
      foreach(_t device_guard_test probe_test transport_test)
        add_executable(mgpu_${_t} tests/mgpu/${_t}.cpp)
        target_include_directories(mgpu_${_t} PRIVATE ${_strata_gpu_include_directories})
        target_link_libraries(mgpu_${_t} PRIVATE strata_mgpu)
        add_test(NAME mgpu_${_t} COMMAND mgpu_${_t})
        set_tests_properties(mgpu_${_t} PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
      endforeach()
    endif()
  endif()
endmacro()
