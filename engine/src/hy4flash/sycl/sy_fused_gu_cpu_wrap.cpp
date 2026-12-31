// SPDX-License-Identifier: MIT
// sy_fused_gu_cpu_wrap.cpp - Cleanroom IntelLLVM (`icx` MSVC-frontend) wrapper for fused_gu_cpu.cpp.
//
// On Windows `icx`, both `_MSC_VER` and `__clang__` are defined. `fused_gu_cpu.cpp` selects MSVC's
// empty `FUSED_AVX2_ATTR`/`FUSED_VNNI_ATTR` branch when `_MSC_VER` is defined, whereas Clang/icx
// requires per-function `__attribute__((target(...)))` to inline AVX2/AVX-512 VNNI intrinsics while
// keeping the top-level runtime dispatcher at portable x86-64. Pre-including all headers with
// `_MSC_VER` intact and undefining `_MSC_VER` strictly across the body enables full Clang target
// attributes cleanly without modifying shared `hy4flash_gguf` sources.
#include "cpu/fused_gu_cpu.hpp"
#include "own/swiglu_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_MSC_VER) && defined(__clang__)
#pragma push_macro("_MSC_VER")
#undef _MSC_VER
#define HY4S_POP_MSC_VER 1
#endif

#include "../../hy4flash_gguf/cpu/fused_gu_cpu.cpp"

#if defined(HY4S_POP_MSC_VER)
#pragma pop_macro("_MSC_VER")
#undef HY4S_POP_MSC_VER
#endif
