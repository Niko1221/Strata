// src/kernels/cpu/tq_avxvnni.cpp - the 256-bit AVX-VNNI tier of the trellis expert rows (tq_cpu.hpp).
// Compiled with AVX2 + FMA + F16C + AVX-VNNI (MSVC /arch:AVX2) and reached only behind cpu_avxvnni_ok().
#define STRATA_TQ_AVXVNNI 1
#include "tq_avx2.cpp"
