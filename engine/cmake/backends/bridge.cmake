# cmake/backends/bridge.cmake - strata_bridge: Strata Cache Bridge (include/strata/bridge/q4_cache_bridge.hpp), the hybrid
# KV / GDN / QSA-indexer cache translator between two model geometries, and its `.strata-bridge` weight container.
#
#   strata_bridge           portable C++20 library, no GPU dependency; with CUDA on (and not HIP) it also compiles
#                           src/bridge/q4_cache_bridge_cuda.cu (the batched GDN-state GEMMs) and defines
#                           STRATA_BRIDGE_HAVE_CUDA for its users.  Opt-in: no engine binary links it.
#   test_q4_cache_bridge    unit tests (container, head pairing, RoPE, identity, GDN timing, needle retention,
#                           multi-turn segments); registered with ctest when STRATA_BUILD_TESTS is on.
#
# Built when STRATA_BUILD_TESTS or STRATA_BUILD_BRIDGE is on.  Call strata_bridge() after the CUDA toolchain is set up
# (next to strata_mgpu()).  The paths are taken from this file's location, so the macro also works from a harness
# project that includes this file directly.
set(_strata_bridge_root "${CMAKE_CURRENT_LIST_DIR}/../..")
option(STRATA_BUILD_BRIDGE "Build strata_bridge (hybrid cache translator) without the tests" OFF)

macro(strata_bridge)
  if(STRATA_BUILD_TESTS OR STRATA_BUILD_BRIDGE)
    add_library(strata_bridge STATIC ${_strata_bridge_root}/src/bridge/q4_cache_bridge.cpp)
    target_include_directories(strata_bridge PUBLIC ${_strata_bridge_root}/include)
    target_compile_features(strata_bridge PUBLIC cxx_std_20)
    if(TARGET strata_warnings)
      target_link_libraries(strata_bridge PRIVATE strata_warnings)
    endif()
    find_package(Threads)
    if(Threads_FOUND)
      target_link_libraries(strata_bridge PUBLIC Threads::Threads)
    endif()
    set(_strata_bridge_cuda OFF)
    if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906 AND CMAKE_CUDA_COMPILER)
      if(NOT TARGET CUDA::cudart)
        find_package(CUDAToolkit QUIET)
      endif()
      if(TARGET CUDA::cudart)
        set(_strata_bridge_cuda ON)
      endif()
    endif()
    if(_strata_bridge_cuda)
      target_sources(strata_bridge PRIVATE ${_strata_bridge_root}/src/bridge/q4_cache_bridge_cuda.cu)
      set_source_files_properties(${_strata_bridge_root}/src/bridge/q4_cache_bridge_cuda.cu PROPERTIES LANGUAGE CUDA)
      set_target_properties(strata_bridge PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
      target_compile_definitions(strata_bridge PUBLIC STRATA_BRIDGE_HAVE_CUDA=1)
      target_link_libraries(strata_bridge PUBLIC CUDA::cudart)
    endif()
  endif()

  if(STRATA_BUILD_TESTS)
    add_executable(test_q4_cache_bridge ${_strata_bridge_root}/tests/bridge/test_q4_cache_bridge.cpp)
    target_link_libraries(test_q4_cache_bridge PRIVATE strata_bridge)
    if(TARGET strata_warnings)
      target_link_libraries(test_q4_cache_bridge PRIVATE strata_warnings)
    endif()
    add_test(NAME test_q4_cache_bridge COMMAND test_q4_cache_bridge)
    set_tests_properties(test_q4_cache_bridge PROPERTIES TIMEOUT 600)
  endif()
endmacro()
