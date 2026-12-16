// metal/kernels/moe_mtp.metal - routed-expert kernels for the MTP draft layer's expert formats that the decode window's
// moe.metal sets do not instantiate.
//
// The draft layer reads its experts through moe_gu / moe_down (moe.metal) on its own GGUF (tools/mtp_pack.py), whose
// expert format is a choice of the setup: Q2_0 / Q8_0 were the only ones with kernels, so a Q4_0 head stopped the engine
// ("mtl: no function moe_gu_2_32_1_4").  The bodies are moe.metal's templates with the formats' generic decoders
// (quant.metal deq<F>, units.metal Dec / X): the offset formats (Q4_0 code - 8, Q5_0 code - 16) and IQ4_NL's table decode
// in place, so h and x need no prepared planes (the raw kind, xkind 0); Q5_1's X<T_Q5_1> forms its per-16 sums from the raw
// x; BF16 widens the bits; the K-quant downs are moe_down_k (their sums formed from h).
//
// Two ways in:
//   * the engine (msl_libs.h lib_mtp_moe, compiled by Window::mtp_load only for a head whose experts the window's library
//     cannot run): STRATA_MOE_NO_SETS (moe.metal's own sets left out) and the head's kernels only -
//       MTP_GU_TYPE                    the gate/up type          -> moe_gu_<t>_32_1_4
//       MTP_DN_TYPE, MTP_DN_L, MTP_DN_R the down type and tile   -> moe_down_<t>_<L>_<R>_4  (MTP_DN_K: through moe_down_k)
//     so the library is a few kernels (moe.metal's full sets take minutes in the compiler);
//   * the parity / bench program (tests/expert_parity, tests/mtp_moe_parity.sh): after the full moe.metal, these sets -
//       gate/up  Q4_0  IQ4_NL  Q5_0  Q5_1  BF16
//       down     Q4_0  BF16; without STRATA_KQ_DOWN also Q2_K..Q6_K (moe_down_k) and IQ4_XS
// Needs moe.metal before it (GU / DN macros, moe_down_k).

#define MTP_DNK_(F, L, R, S) template [[host_name("moe_down_" #F "_" #L "_" #R "_" #S)]] kernel decltype(moe_down_k<F, L, R, S>) moe_down_k<F, L, R, S>;
#define MTP_DNK(F, L, R, S) MTP_DNK_(F, L, R, S)   // F, L, R expanded to their numbers before the name is made
#define MTP_GU(F, L, R, S) GU(F, L, R, S)
#define MTP_DN(F, L, R, S) DN(F, L, R, S)

#ifdef STRATA_MOE_NO_SETS
#ifdef MTP_GU_TYPE
MTP_GU(MTP_GU_TYPE, 32, 1, 4)
#endif
#ifdef MTP_DN_TYPE
#ifdef MTP_DN_K
MTP_DNK(MTP_DN_TYPE, MTP_DN_L, MTP_DN_R, 4)
#else
MTP_DN(MTP_DN_TYPE, MTP_DN_L, MTP_DN_R, 4)
#endif
#endif

#else   // the test library: moe.metal's sets are there, these are added

#define MTP_GU_SET(F) GU(F, 32, 1, 4) GU(F, 32, 2, 4) GU(F, 16, 1, 4) GU(F, 16, 2, 4) GU(F, 8, 1, 4)
#define MTP_DN_SET(F) DN(F, 8, 1, 4) DN(F, 8, 2, 4) DN(F, 4, 1, 4) DN(F, 4, 2, 4) DN(F, 16, 1, 4) DN(F, 2, 2, 4)
MTP_GU_SET(T_Q4_0) MTP_GU_SET(T_IQ4_NL) MTP_GU_SET(T_Q5_0) MTP_GU_SET(T_Q5_1) MTP_GU_SET(T_BF16)
MTP_DN_SET(T_Q4_0) MTP_DN_SET(T_BF16)
#ifndef STRATA_KQ_DOWN   // (with it, moe.metal has these already)
#define MTP_DNK_SET(F) MTP_DNK(F, 8, 1, 4) MTP_DNK(F, 8, 2, 4) MTP_DNK(F, 4, 1, 4) MTP_DNK(F, 4, 2, 4) MTP_DNK(F, 16, 1, 4) MTP_DNK(F, 2, 2, 4)
MTP_DNK_SET(T_Q2_K) MTP_DNK_SET(T_Q3_K) MTP_DNK_SET(T_Q4_K) MTP_DNK_SET(T_Q5_K) MTP_DNK_SET(T_Q6_K)
MTP_DN_SET(T_IQ4_XS)
#endif

#endif   // STRATA_MOE_NO_SETS
