// engine/src/nemochonk/nc_cpu_mxfp4_avxvnni.cpp - Isolated 256-bit AVX-VNNI TU for K-quant and Q8_0 CPU experts.
// Compiled ONLY on x86_64 with -mavx2 -mfma -mf16c -mavxvnni (MSVC /arch:AVX2), guarded by nc_cpu_has_avxvnni().
#define NC_CPU_MXFP4_AVXVNNI_TU 1
#include "nc_cpu_mxfp4_avx2.cpp"
