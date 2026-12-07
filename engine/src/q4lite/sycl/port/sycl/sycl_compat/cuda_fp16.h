// src/q4lite/sycl/sycl_compat/cuda_fp16.h - fp16 device types on SYCL
#pragma once

#include <sycl/sycl.hpp>

using __half = sycl::half;
using half = sycl::half;
