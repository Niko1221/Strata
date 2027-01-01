// src/quant/x86/dot_avxvnni.cpp - the 256-bit AVX-VNNI tier of the quant layer's dot kernels (Arith::Avx2, Isa::AvxVnni).
// Compiled with AVX2 + FMA + F16C + AVX-VNNI (MSVC /arch:AVX2) and reached only behind caps().avx_vnni.
#define STRATA_QUANT_AVXVNNI_TU 1
#include "dot_avx2.cpp"
