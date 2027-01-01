// src/quant/x86/sk_codecs_avxvnni.cpp - sk_codecs.cpp as the 256-bit AVX-VNNI tier (strata::quant::sk::avxvnni),
// compiled with -mavx2 -mfma -mf16c -mavxvnni -ffp-contract=off (MSVC /arch:AVX2).
// Called only after strata::quant::caps().avx_vnni (sk_dispatch.cpp).
#define STRATA_SK_TIER_AVXVNNI 1
#define STRATA_SK_TIER_NS avxvnni
#include "../sk_codecs.cpp"
