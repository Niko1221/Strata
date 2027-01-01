// engine/src/hy4flash_gguf/cpu/fused_gu_cpu_avxvnni.cpp
// 256-bit AVX-VNNI (VEX vpdpbusd) tier of Hy4.1-Flash fused CPU Gate+Up+SwiGLU+Q8_1 and 2-row
// Down kernels. Compiled in its own translation unit with -mavx2 -mf16c -mfma -mavxvnni
// (MSVC: /arch:AVX2; clang-cl/icx: /arch:AVX2 /clang:-mavxvnni), contraction off, and only
// called behind own_rows::available(Tier::AvxVnni).
#if defined(_MSC_VER)
#pragma fp_contract(off)
#endif
#define STRATA_FUSED_AVXVNNI_TU 1
#include "fused_gu_cpu.cpp"
