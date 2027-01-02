# engine/src/dsv41/dsv41_multivendor.cmake
# Cleanroom multi-vendor backend hook (Apple Metal + AMD HIP + Intel SYCL) for strata-dsv41.
# Designed to be included from engine/src/dsv41/CMakeLists.txt or built standalone per vendor.
# Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

if(APPLE)
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/metal/CMakeLists.txt")
    add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/metal" dsv41_metal)
  endif()
elseif(STRATA_ENABLE_SYCL)
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/sycl/CMakeLists.txt")
    add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/sycl" dsv41_sycl)
  endif()
elseif(STRATA_ENABLE_HIP)
  if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/hip/CMakeLists.txt")
    add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/hip" dsv41_hip)
  endif()
endif()
