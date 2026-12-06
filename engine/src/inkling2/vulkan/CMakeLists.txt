# engine/src/inkling2/vulkan/CMakeLists.txt - Linux Vulkan backend plugin for
# strata-inkling (Apple Silicon asahi first). Mirrors sycl/CMakeLists.txt's
# plug-in shape: static lib + INKLING_ENABLE_VULKAN + link into strata-inkling.
# MIT License - Copyright (c) 2026 Strata contributors

set(_ink_eng_root "${CMAKE_CURRENT_SOURCE_DIR}/../../..")

add_library(strata_inkling_vulkan STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_vk_backend.cpp"
)
target_include_directories(strata_inkling_vulkan PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ink_eng_root}/include"
)
target_link_libraries(strata_inkling_vulkan PUBLIC strata_inkling_core vk_rt)
target_compile_definitions(strata_inkling_core PUBLIC INKLING_ENABLE_VULKAN=1)
target_link_libraries(strata-inkling PRIVATE strata_inkling_vulkan)
