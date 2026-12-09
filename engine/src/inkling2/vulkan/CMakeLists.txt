# engine/src/inkling2/vulkan/CMakeLists.txt - Linux Vulkan backend plugin for
# strata-inkling (Apple Silicon asahi first). Mirrors sycl/CMakeLists.txt's
# plug-in shape: static lib + INKLING_ENABLE_VULKAN + link into strata-inkling.
# MIT License - Copyright (c) 2026 Strata contributors

set(_ink_eng_root "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

if(NOT TARGET vk_rt)
  add_subdirectory("${_ink_eng_root}/vulkan" "${CMAKE_BINARY_DIR}/vulkan_rt")
endif()

add_library(strata_inkling_vulkan STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_vk_backend.cpp"
)
target_include_directories(strata_inkling_vulkan PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ink_eng_root}/include"
  "${_ink_eng_root}/src/hy4flash/run"
  "${_ink_eng_root}/third_party/zstd-dec"
  "${_ink_eng_root}/vulkan/src"
)
find_package(ZSTD QUIET)
if(NOT ZSTD_FOUND)
  find_library(ZSTD_LIB zstd)
  if(ZSTD_LIB)
    target_link_libraries(strata_inkling_vulkan PRIVATE ${ZSTD_LIB})
  endif()
else()
  target_link_libraries(strata_inkling_vulkan PRIVATE ZSTD::ZSTD)
endif()
target_link_libraries(strata_inkling_vulkan PUBLIC strata_inkling_core vk_rt)
target_compile_definitions(strata_inkling_core PUBLIC INKLING_ENABLE_VULKAN=1)
target_link_libraries(strata-inkling PRIVATE strata_inkling_vulkan)
