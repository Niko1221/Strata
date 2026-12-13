cmake_minimum_required(VERSION 3.24)
project(strata_dense LANGUAGES C CXX)
option(SD_CUDA "Run dense decoder steps on NVIDIA GPUs" OFF)
if(SD_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "86-real;120-real")
    endif()
    enable_language(CUDA)
endif()

add_library(strata_dense SHARED dense.cpp cpu.cpp layout.c)
target_compile_definitions(strata_dense PRIVATE SD_BUILD=1)
target_compile_features(strata_dense PRIVATE c_std_11 cxx_std_17)
set_target_properties(strata_dense PROPERTIES
    C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES)
if(SD_CUDA)
    target_sources(strata_dense PRIVATE cuda.cu)
    target_compile_definitions(strata_dense PRIVATE SD_CUDA=1)
    set_target_properties(strata_dense PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
        CUDA_RUNTIME_LIBRARY Static CUDA_VISIBILITY_PRESET hidden)
endif()
if(MSVC)
    set_property(TARGET strata_dense PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(dense_test test.cpp layout.c)
    target_compile_features(dense_test PRIVATE c_std_11 cxx_std_17)
    target_link_libraries(dense_test PRIVATE strata_dense)
    add_test(NAME dense_cpu COMMAND dense_test)
endif()
