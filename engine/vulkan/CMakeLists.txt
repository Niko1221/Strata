# vulkan/ - Strata on Linux Vulkan (Apple Silicon asahi first, then any
# conforming compute device). Own CMake project like metal/ and sycl/, never
# part of the CUDA / HIP / SYCL builds. See docs/PORT_PLAN.md.
#
# Layout mirrors metal/: vk_rt is the runtime face (the mtl_rt equivalent);
# strata_vulkan_host / strata_vulkan_kernels land with the Phase-2 model
# runner (src/inkling2/vulkan/).
cmake_minimum_required(VERSION 3.24)
project(strata_vulkan LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)

# Runtime GLSL->SPIR-V via shaderc when present; otherwise kernels must be
# precompiled to .spv at build time (glslangValidator) and compile() loads them.
find_library(SHADERC_COMBINED shaderc_combined)
find_library(SHADERC_SHARED shaderc_shared shaderc)
if(SHADERC_SHARED)
  set(VK_SHADERC_LIB ${SHADERC_SHARED})
elseif(SHADERC_COMBINED)
  find_library(SPIRV_TOOLS_LIB SPIRV-Tools)
  find_library(SPIRV_TOOLS_OPT_LIB SPIRV-Tools-opt)
  set(VK_SHADERC_LIB ${SHADERC_COMBINED} ${SPIRV_TOOLS_OPT_LIB} ${SPIRV_TOOLS_LIB})
endif()

add_library(vk_rt STATIC src/vk_rt.cpp)
target_include_directories(vk_rt PUBLIC ${Vulkan_INCLUDE_DIRS})
target_link_libraries(vk_rt PUBLIC Vulkan::Vulkan)
if(VK_SHADERC_LIB)
  target_compile_definitions(vk_rt PRIVATE STRATA_VK_SHADERC=1)
  target_link_libraries(vk_rt PRIVATE ${VK_SHADERC_LIB})
endif()

add_executable(vk_hello tests/vk_hello.cpp)
target_link_libraries(vk_hello PRIVATE vk_rt)
add_executable(vk_transfer_test tests/vk_transfer_test.cpp)
target_link_libraries(vk_transfer_test PRIVATE vk_rt)
add_executable(vk_drain_budget_test tests/vk_drain_budget_test.cpp)
target_link_libraries(vk_drain_budget_test PRIVATE vk_rt)

# Phase 2+: strata_vulkan_host (shared engine core from ../src compiled as
# CXX) + strata_vulkan_kernels (src/engine/*.cpp Vulkan impls + generated
# stubs via tools/gen_stubs.py --vulkan).
