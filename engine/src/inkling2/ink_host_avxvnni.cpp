// engine/src/inkling2/ink_host_avxvnni.cpp - Per-TU 256-bit AVX-VNNI host S_K dot kernels for InkHybridEngine
// Compiled ONLY with -mavx2 -mfma -mf16c -mavxvnni (MSVC /arch:AVX2); guarded at runtime by strata::quant::caps().avx_vnni.
// MIT License - Copyright (c) 2026 Strata contributors
#define INK_HOST_AVXVNNI_TU 1
#include "ink_host_avx2.cpp"
