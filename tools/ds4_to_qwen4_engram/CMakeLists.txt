cmake_minimum_required(VERSION 3.24)
project(strata_ds4_to_qwen4_engram LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(STRATA_ENGRAM_ENABLE_CUDA "Build CUDA 13.5 (sm_120) fused Q8_0 VRAM kernel" ON)

function(strata_apply_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /O2 /EHsc /wd4819)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -O3)
    endif()
endfunction()

add_executable(test_d4q4_loader test_d4q4_loader.cpp)
strata_apply_warnings(test_d4q4_loader)

add_executable(test_d4q4_nvme_cache test_d4q4_nvme_cache.cpp)
strata_apply_warnings(test_d4q4_nvme_cache)

add_executable(test_d4q4_online_residual test_d4q4_online_residual.cpp)
strata_apply_warnings(test_d4q4_online_residual)

if(STRATA_ENGRAM_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 120)
        endif()

        add_executable(test_d4q4_cuda135 d4q4_vram_q8_kernel.cu)
        target_link_libraries(test_d4q4_cuda135 PRIVATE CUDA::cublas CUDA::cudart)
        if(MSVC)
            target_compile_options(test_d4q4_cuda135 PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=/std:c++20,/O2,/EHsc,/W3,/wd4819>)
        else()
            target_compile_options(test_d4q4_cuda135 PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
        endif()
    else()
        message(STATUS "CUDA compiler not found; skipping test_d4q4_cuda135")
    endif()
endif()
