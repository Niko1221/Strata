// engine/src/glimmer/glimmer_cpu_ffn_avxvnni.cpp
// 256-bit AVX-VNNI (VEX vpdpbusd / vpdpwssd) cleanroom quantized dot-product kernels.
// Compiled in its own translation unit with -mavx2 -mfma -mf16c -mavxvnni -ffp-contract=off
// (MSVC: /arch:AVX2; clang-cl/icx: /arch:AVX2 /clang:-mavxvnni /clang:-ffp-contract=off)
// and reached only behind cpu_ffn_detect_simd() == CpuSimdLevel::AvxVnni.
// STRICTLY NO AVX-512 INSTRUCTIONS. NO STATIC INITIALIZERS.
#define GLIMMER_CPU_FFN_AVXVNNI_TU 1
#include "glimmer_cpu_ffn_avx2.cpp"
