// Direct-from-sW MoE prefill (0 spills sm_80/86): gpre4_w3_seg (4w 30.5 KiB) & gpre8_w3_seg (8w 43.5 KiB).
#pragma once
#include "fitq_rf_pre.cuh"
#include "fitq_w3_dec.cuh"

namespace tf_fitq {

FQ_DEV void w3_cp_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }

struct Pre4W3 {
    static constexpr int TOK = 64, CK = 64, BROW = 64, STAGES = 3;
    static constexpr int W_MAX_T6 = 12 * 512;   // 6144 B (t2..t6)
    static constexpr int W_MAX_ALL = 16 * 512;  // 8192 B (t2..plain8)
    static constexpr int B_BYTES = TOK * BROW;  // 4096 B
    static constexpr int STAGE_T6 = W_MAX_T6 + B_BYTES;    // 10240 B
    static constexpr int STAGE_ALL = W_MAX_ALL + B_BYTES;  // 12288 B
    static constexpr int TOK_OFF_T6 = STAGES * STAGE_T6;   // 30720 B
    static constexpr int TOK_OFF_ALL = STAGES * STAGE_ALL; // 36864 B
    static constexpr int SMEM_T6 = TOK_OFF_T6 + TOK * 8 + 16;   // 31248 B (30.5 KiB -> occ=3 sm_86, occ=4 sm_80)
    static constexpr int SMEM_ALL = TOK_OFF_ALL + TOK * 8 + 16; // 37392 B (36.5 KiB -> occ=2 sm_86, occ=4 sm_80)
};

struct Pre8W3 {
    static constexpr int TOK = 128, CK = 64, BROW = 64, STAGES = 3;
    static constexpr int W_MAX_T6 = 12 * 512;   // 6144 B
    static constexpr int W_MAX_ALL = 16 * 512;  // 8192 B
    static constexpr int B_BYTES = TOK * BROW;  // 8192 B
    static constexpr int STAGE_T6 = W_MAX_T6 + B_BYTES;    // 14336 B
    static constexpr int STAGE_ALL = W_MAX_ALL + B_BYTES;  // 16384 B
    static constexpr int TOK_OFF_T6 = STAGES * STAGE_T6;   // 43008 B
    static constexpr int TOK_OFF_ALL = STAGES * STAGE_ALL; // 49152 B
    static constexpr int SMEM_T6 = TOK_OFF_T6 + TOK * 12;  // 44544 B (43.5 KiB -> occ=2 sm_86, occ=3 sm_80)
    static constexpr int SMEM_ALL = TOK_OFF_ALL + TOK * 12;// 50688 B (49.5 KiB -> occ=2 sm_86/sm_80)
};

FQ_DEV int w3_bf_ucol(int ucol) {
    return ucol ^ ((ucol & 32) >> 3);
}

// Per-code traits for direct-from-sW MoE prefill (strict 0 spills on sm_80 & sm_86).
template <class Dec> struct W3PrefillTraits {
    static constexpr bool USE_LDS128_MN8 = false;
    static constexpr bool USE_UNROLL3_PRE4 = false;
    static constexpr bool USE_UNROLL3_TOK16 = false;
};
template <> struct W3PrefillTraits<T8> {
    static constexpr bool USE_LDS128_MN8 = true;
    static constexpr bool USE_UNROLL3_PRE4 = true;
    static constexpr bool USE_UNROLL3_TOK16 = false;
};
template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA, bool P1, int U4V_NT4, bool U4V_R2, bool GX_U4>
struct W3PrefillTraits<FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>> {
    // t6 (KS_C==8, F_BITS==4) & t4/t3p5 (F_BITS==2): LDS.128 + W3SplitDec fits cleanly with 0 spills.
    // t5 (F_BITS==3): 2-half f=0/1 LDS.64 stays at 0 spills & 134+ TOPS (LDS.128 spills 24B on t5).
    static constexpr bool USE_LDS128_MN8 = (KS_C == 8 && F_BITS == 4);
    static constexpr bool USE_UNROLL3_PRE4 = (KS_C == 8 && F_BITS == 4);
    static constexpr bool USE_UNROLL3_TOK16 = false;
};

// Low-register dj-split warp decoder: loads fine weights per dj (saves 4-8 GPRs vs W3Slice),
// enabling 0-bank-conflict LDS.128 (uint4) for MN=8 on t6/t4/t3p5/T8 with strict 0 spills on sm_80 & sm_86.
template <class Dec> struct W3SplitDec {
    FQ_DEV static void decode_all(const uint4* __restrict__ sw4, int wr, int lane,
                                  uint32_t (&a00)[4], uint32_t (&a10)[4],
                                  uint32_t (&a01)[4], uint32_t (&a11)[4]) {
        W3Slice<Dec> ws;
        ws.load(sw4, wr, lane);
        ws.decode(0, 0, a00);
        ws.decode(1, 0, a10);
        ws.decode(0, 1, a01);
        ws.decode(1, 1, a11);
    }
};

template <> struct W3SplitDec<T8> {
    FQ_DEV static void decode_all(const uint4* __restrict__ sw4, int wr, int lane,
                                  uint32_t (&a00)[4], uint32_t (&a10)[4],
                                  uint32_t (&a01)[4], uint32_t (&a11)[4]) {
        {
            const uint4 u0 = sw4[(4 * wr + 0) * 32 + lane];
            const uint4 u1 = sw4[(4 * wr + 1) * 32 + lane];
            a00[0] = u0.x; a00[1] = u1.x; a00[2] = u0.y; a00[3] = u1.y;
            a01[0] = u0.z; a01[1] = u1.z; a01[2] = u0.w; a01[3] = u1.w;
        }
        {
            const uint4 u2 = sw4[(4 * wr + 2) * 32 + lane];
            const uint4 u3 = sw4[(4 * wr + 3) * 32 + lane];
            a10[0] = u2.x; a10[1] = u3.x; a10[2] = u2.y; a10[3] = u3.y;
            a11[0] = u2.z; a11[1] = u3.z; a11[2] = u2.w; a11[3] = u3.w;
        }
    }
};

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA, bool P1, int U4V_NT4, bool U4V_R2, bool GX_U4>
struct W3SplitDec<FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>> {
    using Dec = FQ10Code<L_BITS, KS_C, F_BITS, N_NIBBLES, SC, DELTA, P1, U4V_NT4, U4V_R2, GX_U4>;
    static constexpr int NC = (KS_C == 6) ? 4 : 5;
    static constexpr int C_CH = Dec::W_C / 4;

    FQ_DEV static void load_c(const uint4* __restrict__ sw4, int wr, int lane, uint32_t (&wc)[NC]) {
        if constexpr (KS_C == 6) {
            if (wr == 0) {
                const uint4 p = sw4[2 * 32 + lane], c = sw4[0 * 32 + lane];
                wc[0] = p.w; wc[1] = c.x; wc[2] = c.y; wc[3] = c.z;
            } else if (wr == 1) {
                const uint4 p = sw4[0 * 32 + lane], c = sw4[1 * 32 + lane];
                wc[0] = p.z; wc[1] = p.w; wc[2] = c.x; wc[3] = c.y;
            } else if (wr == 2) {
                const uint4 p = sw4[1 * 32 + lane], c = sw4[2 * 32 + lane];
                wc[0] = p.y; wc[1] = p.z; wc[2] = p.w; wc[3] = c.x;
            } else {
                const uint4 c = sw4[2 * 32 + lane];
                wc[0] = c.x; wc[1] = c.y; wc[2] = c.z; wc[3] = c.w;
            }
        } else {
            const uint4 p = sw4[((wr + 3) & 3) * 32 + lane];
            const uint4 c = sw4[wr * 32 + lane];
            wc[0] = p.w; wc[1] = c.x; wc[2] = c.y; wc[3] = c.z; wc[4] = c.w;
        }
    }

    template <int DJ, int F>
    FQ_DEV static void dec_one(const uint32_t (&wc)[NC], const uint32_t* wf, uint32_t (&a)[4]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tl = REG(DJ, F, i);
            uint32_t x;
            if constexpr (KS_C == 8) {
                const int k_off = (tl + 1) >> 2;
                const int r8 = (tl + 1) & 3;
                x = (r8 == 0) ? wc[k_off] : __byte_perm(wc[k_off + 1], wc[k_off], r8 == 1 ? 0x6543 : r8 == 2 ? 0x5432 : 0x4321);
            } else {
                const int bb = (tl + 1) * KS_C;
                const int idx = bb >> 5, r = bb & 31;
                x = (r == 0) ? wc[idx] : __funnelshift_l(wc[idx + 1], wc[idx], r);
            }
            if constexpr (L_BITS < 32) x &= ((1u << L_BITS) - 1u);
            const uint32_t A = x * fq10_k0(tl & 3);
            uint32_t c = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
            if constexpr (N_NIBBLES == 3) c += (x * fq10_k1(tl & 3)) & 0x0F0F0F0Fu;
            if constexpr (F_BITS == 2 && DELTA == 4 && SC == 1) {
                const uint32_t wfv = wf[(tl - 8 * DJ) >> 2];
                const int sh = tl & 3;
                uint32_t dfv;
                if (sh == 0) dfv = (wfv << 2) & 0x0C0C0C0Cu;
                else if (sh == 1) dfv = wfv & 0x0C0C0C0Cu;
                else if (sh == 2) dfv = (wfv >> 2) & 0x0C0C0C0Cu;
                else dfv = (wfv >> 4) & 0x0C0C0C0Cu;
                a[i] = c + dfv;
            } else {
                uint32_t fv;
                if constexpr (F_BITS == 2) {
                    const uint32_t wfv = wf[(tl - 8 * DJ) >> 2];
                    const int sh = tl & 3;
                    fv = (sh == 0) ? (wfv & 0x03030303u) : ((wfv >> (2 * sh)) & 0x03030303u);
                } else if constexpr (F_BITS == 3) {
                    const int sh = tl & 7;
                    const uint32_t u0 = wf[0], u1 = wf[1], u2 = wf[2];
                    if (sh == 0) fv = u0 & 0x07070707u;
                    else if (sh == 1) fv = (u0 >> 3) & 0x07070707u;
                    else if (sh == 2) fv = u1 & 0x07070707u;
                    else if (sh == 3) fv = (u1 >> 3) & 0x07070707u;
                    else if (sh == 4) fv = u2 & 0x07070707u;
                    else if (sh == 5) fv = (u2 >> 3) & 0x07070707u;
                    else if (sh == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                    else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                } else {
                    const uint32_t wfv = wf[(tl - 8 * DJ) >> 1];
                    fv = (tl & 1) ? ((wfv >> 4) & 0x0F0F0F0Fu) : (wfv & 0x0F0F0F0Fu);
                }
                if constexpr (SC == 1) a[i] = c + DELTA * fv;
                else if constexpr (SC == 4) a[i] = (c << 2) + DELTA * fv;
                else a[i] = SC * c + DELTA * fv;
            }
        }
    }

    FQ_DEV static void decode_all(const uint4* __restrict__ sw4, int wr, int lane,
                                  uint32_t (&a00)[4], uint32_t (&a10)[4],
                                  uint32_t (&a01)[4], uint32_t (&a11)[4]) {
        if constexpr (KS_C == 8 && F_BITS == 4) {
            uint32_t wc[5];
            uint32_t wf[4];
            {
                const uint4 p = sw4[((wr + 3) & 3) * 32 + lane];
                const uint4 c = sw4[wr * 32 + lane];
                const uint4 f0 = sw4[(C_CH + 2 * wr) * 32 + lane];
                wc[0] = p.w; wc[1] = c.x; wc[2] = c.y; wc[3] = 0u; wc[4] = 0u;
                wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z; wf[3] = f0.w;
                dec_one<0, 0>(wc, wf, a00);
                dec_one<0, 1>(wc, wf, a01);
            }
            {
                const uint4 c = sw4[wr * 32 + lane];
                const uint4 f1 = sw4[(C_CH + 2 * wr + 1) * 32 + lane];
                wc[0] = 0u; wc[1] = 0u; wc[2] = c.y; wc[3] = c.z; wc[4] = c.w;
                wf[0] = f1.x; wf[1] = f1.y; wf[2] = f1.z; wf[3] = f1.w;
                dec_one<1, 0>(wc, wf, a10);
                dec_one<1, 1>(wc, wf, a11);
            }
            return;
        }
        uint32_t wc[NC];
        load_c(sw4, wr, lane, wc);
        if constexpr (F_BITS == 3) {
            const int bch = C_CH + ((3 * wr) >> 1);
            const uint4 f0 = sw4[bch * 32 + lane], f1 = sw4[(bch + 1) * 32 + lane];
            uint32_t wf[3];
            if ((wr & 1) == 0) {
                wf[0] = f0.x; wf[1] = f0.y; wf[2] = f0.z;
                dec_one<0, 0>(wc, wf, a00); dec_one<0, 1>(wc, wf, a01);
                wf[0] = f0.w; wf[1] = f1.x; wf[2] = f1.y;
                dec_one<1, 0>(wc, wf, a10); dec_one<1, 1>(wc, wf, a11);
            } else {
                wf[0] = f0.z; wf[1] = f0.w; wf[2] = f1.x;
                dec_one<0, 0>(wc, wf, a00); dec_one<0, 1>(wc, wf, a01);
                wf[0] = f1.y; wf[1] = f1.z; wf[2] = f1.w;
                dec_one<1, 0>(wc, wf, a10); dec_one<1, 1>(wc, wf, a11);
            }
        } else {
            const uint4 f0 = sw4[(C_CH + wr) * 32 + lane];
            uint32_t wf[2];
            wf[0] = f0.x; wf[1] = f0.y;
            dec_one<0, 0>(wc, wf, a00); dec_one<0, 1>(wc, wf, a01);
            wf[0] = f0.z; wf[1] = f0.w;
            dec_one<1, 0>(wc, wf, a10); dec_one<1, 1>(wc, wf, a11);
        }
    }
};

// Code-aware MMA step for 2x(MN) tile: 0-bank-conflict LDS.128 on t6/t4/t3p5/T8, 0-spill 2-half LDS.64 on t5/SyAv MN>4.
template <class Dec, int MN, int BROW, int MIN_WN = 1>
FQ_DEV void w3_mma_step_2x(const uint4* __restrict__ sw, int wr, int lane,
                           const uint8_t* __restrict__ sb_c, int wn, int (&acc)[2][8][4]) {
    if constexpr (MN > 4) {
        if constexpr (W3PrefillTraits<Dec>::USE_LDS128_MN8) {
            uint32_t a00[4], a10[4], a01[4], a11[4];
            W3SplitDec<Dec>::decode_all(sw, wr, lane, a00, a10, a01, a11);
#pragma unroll
            for (int k0 = 0; k0 < MN; ++k0) {
                if (k0 < MIN_WN || k0 < wn) {
                    const uint4 b = *reinterpret_cast<const uint4*>(sb_c + 8 * k0 * BROW);
                    mma_u8(acc[0][k0], a00, b.x, b.y);
                    mma_u8(acc[1][k0], a10, b.x, b.y);
                    mma_u8(acc[0][k0], a01, b.z, b.w);
                    mma_u8(acc[1][k0], a11, b.z, b.w);
                }
            }
        } else {
            W3Slice<Dec> ws;
            ws.load(sw, wr, lane);
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                uint32_t a0[4], a1[4];
                ws.decode(0, f, a0);
                ws.decode(1, f, a1);
#pragma unroll
                for (int k0 = 0; k0 < MN; ++k0) {
                    if (k0 < MIN_WN || k0 < wn) {
                        const uint2 b = *reinterpret_cast<const uint2*>(sb_c + 8 * k0 * BROW + 8 * f);
                        mma_u8(acc[0][k0], a0, b.x, b.y);
                        mma_u8(acc[1][k0], a1, b.x, b.y);
                    }
                }
            }
        }
        return;
    }
    uint32_t a00[4], a10[4], a01[4], a11[4];
    W3SplitDec<Dec>::decode_all(sw, wr, lane, a00, a10, a01, a11);
    constexpr int NCH = (MN + 1) / 2;
#pragma unroll
    for (int ch = 0; ch < NCH; ++ch) {
        const int k0 = 2 * ch;
        const int k1 = (k0 + 1 < MN) ? (k0 + 1) : -1;
        uint4 b0 = (ch == 0 || k0 < wn) ? *reinterpret_cast<const uint4*>(sb_c + 8 * k0 * BROW) : make_uint4(0u, 0u, 0u, 0u);
        uint4 b1 = (k1 >= 0 && k1 < wn) ? *reinterpret_cast<const uint4*>(sb_c + 8 * k1 * BROW) : make_uint4(0u, 0u, 0u, 0u);
        if (ch == 0 || k0 < wn) {
            mma_u8(acc[0][k0], a00, b0.x, b0.y);
            mma_u8(acc[1][k0], a10, b0.x, b0.y);
            mma_u8(acc[0][k0], a01, b0.z, b0.w);
            mma_u8(acc[1][k0], a11, b0.z, b0.w);
        }
        if (k1 >= 0 && k1 < wn) {
            mma_u8(acc[0][k1], a00, b1.x, b1.y);
            mma_u8(acc[1][k1], a10, b1.x, b1.y);
            mma_u8(acc[0][k1], a01, b1.z, b1.w);
            mma_u8(acc[1][k1], a11, b1.z, b1.w);
        }
    }
}

// Direct-from-sW 4x1 MoE prefill (128t, nth <= 64, 0 sA SMEM, 0 spills sm_80/86; reloads Seg after K-loop).
template <class Dec, bool SCATTER, int W_MAX = Pre4W3::W_MAX_T6>
FQ_DEV void gpre4_w3_seg(const Seg* __restrict__ segs, int per_u, int nth, float* __restrict__ y_f32, int ldy,
                         const int* __restrict__ members, const uint16_t* __restrict__ hdn_base) {
    constexpr int TOK = 64, BROW = 64, STAGES = 3;
    constexpr int B_BYTES = TOK * BROW;
    constexpr int STAGE = W_MAX + B_BYTES;
    constexpr int TOK_OFF = STAGES * STAGE;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const uint32_t wn_cp = uint32_t((nth + 7) >> 3) |
                           (((tid >> 2) < nth ? 16u : 0u) << 4) |
                           ((((tid >> 2) + 32) < nth ? 16u : 0u) << 12);
    int nh;
    const uint4* wbase;
    const uint8_t* gsrc0;
    const uint8_t* gsrc1;
    {
        float2* sTok = reinterpret_cast<float2*>(sbase + TOK_OFF);
        int2* sMeta = reinterpret_cast<int2*>(sbase + TOK_OFF + TOK * 8);
        const int si = int(blockIdx.x) / per_u;
        const int blk = int(blockIdx.x) - si * per_u;
        if (tid == 0) sMeta[0] = make_int2(si, blk);
        const Seg* sp = segs + si;
        nh = sp->kt;
        if (tid < nth) {
            const int* tok_in = sp->tok_in;
            const int xr = tok_in ? tok_in[tid] : tid;
            sTok[tid] = make_float2(fmul(sp->c, i2f(sp->xsum[xr])), fmul(sp->xamax[xr], sp->g));
        } else if (tid < TOK) {
            sTok[tid] = make_float2(0.0f, 0.0f);
        }
        constexpr int WCH = Dec::WORDS / 4;
        wbase = reinterpret_cast<const uint4*>(sp->w) + size_t(blk) * nh * WCH * 32;
        const int r0 = tid >> 2, c16 = tid & 3;
        const int* tok_in = sp->tok_in;
        const int ldx = sp->ldx;
        const uint8_t* xq = reinterpret_cast<const uint8_t*>(sp->xq) + 16 * c16;
        const int xr0 = r0 < nth ? (tok_in ? tok_in[r0] : r0) : 0;
        const int xr1 = (r0 + 32) < nth ? (tok_in ? tok_in[r0 + 32] : (r0 + 32)) : 0;
        gsrc0 = xq + size_t(xr0) * ldx;
        gsrc1 = xq + size_t(xr1) * ldx;
    }

    auto stage_off = [&](int h, int st_off, auto mn_tag) {
        constexpr int MN = decltype(mn_tag)::value;
        const int r0 = int(threadIdx.x) >> 2, c16 = int(threadIdx.x) & 3;
        w3_stage_w<Dec, 128>(wbase, h, reinterpret_cast<uint4*>(sbase + st_off));
        uint8_t* b = sbase + st_off + W_MAX + r0 * BROW + 16 * c16;
        const int wn = int(wn_cp & 15u);
        if constexpr (MN > 4) {
            cp_async16(b, gsrc0 + 64 * h, 16);
            cp_async16(b + 32 * BROW, gsrc1 + 64 * h, int((wn_cp >> 12) & 31u));
        } else {
            if (r0 < 8 * wn) cp_async16(b, gsrc0 + 64 * h, int((wn_cp >> 4) & 31u));
        }
    };

    int acc[2][8][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;

    auto step_off = [&](int st_off, auto mn_tag) {
        constexpr int MN = decltype(mn_tag)::value;
        constexpr int MIN_WN = (MN > 4) ? 5 : 1;
        w3_mma_step_2x<Dec, MN, BROW, MIN_WN>(reinterpret_cast<const uint4*>(sbase + st_off), w, lane,
                                              sbase + st_off + W_MAX + g * BROW + 16 * t, int(wn_cp & 15u), acc);
    };

    auto run_loop = [&](auto max_n_tag) {
        if (0 < nh) stage_off(0, 0 * STAGE, max_n_tag);
        cp_async_commit();
        if (1 < nh) stage_off(1, 1 * STAGE, max_n_tag);
        cp_async_commit();
        constexpr int MN_LOOP = decltype(max_n_tag)::value;
        if constexpr (MN_LOOP > 4 && W3PrefillTraits<Dec>::USE_UNROLL3_PRE4) {
            int h = 0;
#pragma unroll 1
            for (; h + 2 < nh; h += 3) {
                w3_cp_wait1(); __syncthreads();
                stage_off(h + 2, 2 * STAGE, max_n_tag); cp_async_commit();
                step_off(0 * STAGE, max_n_tag);

                w3_cp_wait1(); __syncthreads();
                if (h + 3 < nh) stage_off(h + 3, 0 * STAGE, max_n_tag);
                cp_async_commit();
                step_off(1 * STAGE, max_n_tag);

                w3_cp_wait1(); __syncthreads();
                if (h + 4 < nh) stage_off(h + 4, 1 * STAGE, max_n_tag);
                cp_async_commit();
                step_off(2 * STAGE, max_n_tag);
            }
            if (h < nh) {
                w3_cp_wait1(); __syncthreads();
                if (h + 2 < nh) stage_off(h + 2, 2 * STAGE, max_n_tag);
                cp_async_commit();
                step_off(0 * STAGE, max_n_tag);
                ++h;
            }
            if (h < nh) {
                w3_cp_wait1(); __syncthreads();
                cp_async_commit();
                step_off(1 * STAGE, max_n_tag);
            }
        } else {
            int st = 0;
#pragma unroll 1
            for (int h = 0; h < nh; ++h) {
                w3_cp_wait1();
                __syncthreads();
                const int nf = h + STAGES - 1;
                const int nxt = (st == 0) ? 2 : (st - 1);
                if (nf < nh) stage_off(nf, nxt * STAGE, max_n_tag);
                cp_async_commit();
                step_off(st * STAGE, max_n_tag);
                st = (st == 2) ? 0 : (st + 1);
            }
        }
    };

    const int wn0 = int(wn_cp & 15u);
    if (wn0 == 1) run_loop(std::integral_constant<int, 1>{});
    else if (wn0 == 2) run_loop(std::integral_constant<int, 2>{});
    else if (wn0 <= 4) run_loop(std::integral_constant<int, 4>{});
    else run_loop(std::integral_constant<int, 8>{});

    cp_async_wait0();
    __syncthreads();

    const float2* sTok = reinterpret_cast<const float2*>(sbase + TOK_OFF);
    const int2 meta = *reinterpret_cast<const int2*>(sbase + TOK_OFF + TOK * 8);
    const int si = meta.x, blk = meta.y;
    const Seg s = segs[si];
    const int nth_e = min(TOK, s.ntok);
    const size_t first = SCATTER ? (size_t(s.out - hdn_base) / size_t(s.ldo)) : 0;

    int4* sI4 = reinterpret_cast<int4*>(smem);
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = epi_scales(s, row0);
    const uint32_t sb = epi_signs(s, row0);
    const int c4_wr = 4 * g + w;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int btok = 32 * half;
        if (btok < nth_e) {
#pragma unroll
            for (int dn = 0; dn < 4; ++dn) {
                const int n_idx = 4 * half + dn;
                const int lt0 = 8 * dn + 2 * t;
                if (btok + lt0 < nth_e) {
                    const int sw0 = (lt0 & 6) >> 1;
                    sI4[lt0 * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n_idx][0], acc[0][n_idx][2], acc[1][n_idx][0], acc[1][n_idx][2]);
                    if (btok + lt0 + 1 < nth_e) {
                        sI4[(lt0 + 1) * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n_idx][1], acc[0][n_idx][3], acc[1][n_idx][1], acc[1][n_idx][3]);
                    }
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int tt = 0; tt < 8; ++tt) {
                const int lt = w + 4 * tt;
                const int tok = btok + lt;
                if (tok >= nth_e) break;
                const int4 v = sI4[lt * 32 + (lane ^ ((lt & 6) >> 1))];
                const float2 tk = sTok[tok];
                epi_a8_rf_out<SCATTER>(s, tok, row0, sv, sb, tk.x, tk.y, lane, v, s.bo <= 1, y_f32, ldy,
                                       SCATTER ? members[first + tok] : 0);
            }
            if (half == 0 && 32 < nth_e) __syncthreads();
        }
    }
}

// Direct-from-sW 4x2 Balanced MoE prefill (256 threads, 8 warps, nth <= 128, 0 sA SMEM, 0 spills, 0 stack frame).
template <class Dec, bool SCATTER, int W_MAX = Pre8W3::W_MAX_T6>
FQ_DEV void gpre8_w3_seg(const Seg* __restrict__ sp, int blk, int nth, float* __restrict__ y_f32, int ldy,
                         const int* __restrict__ members, const uint16_t* __restrict__ hdn_base) {
    constexpr int TOK = 128, BROW = 64, STAGES = 3;
    constexpr int B_BYTES = TOK * BROW;
    constexpr int STAGE = W_MAX + B_BYTES;
    constexpr int TOK_OFF = STAGES * STAGE;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    float2* sTok = reinterpret_cast<float2*>(sbase + TOK_OFF);
    uint32_t* sOff = reinterpret_cast<uint32_t*>(sbase + TOK_OFF + TOK * 8);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int wr = w & 3, wc = w >> 2;
    const int g = lane >> 2, t = lane & 3;
    const int nh = sp->kt;

    const int tok_split = min(64, ((nth + 15) >> 4) << 3);
    const int wc_tok0 = wc ? tok_split : 0;
    const int wc_ntok = wc ? max(0, nth - tok_split) : min(nth, tok_split);
    const int wn = (wc_ntok + 7) >> 3;

    if (tid < TOK) {
        const int* tok_in = sp->tok_in;
        const int xr = tid < nth ? (tok_in ? tok_in[tid] : tid) : 0;
        sOff[tid] = uint32_t(xr) * uint32_t(sp->ldx);
        if (tid < nth) sTok[tid] = make_float2(fmul(sp->c, i2f(sp->xsum[xr])), fmul(sp->xamax[xr], sp->g));
        else sTok[tid] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    auto sW = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + W_MAX; };

    constexpr int WCH = Dec::WORDS / 4;
    const uint4* wbase = reinterpret_cast<const uint4*>(sp->w) + size_t(blk) * nh * WCH * 32;

    const int r0 = tid >> 2, c16 = tid & 3;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(sp->xq) + 16 * c16;
    const uint8_t* gsrc0 = xb + sOff[r0];
    const uint8_t* gsrc1 = xb + sOff[r0 + 64];
    const bool rv0 = (r0 < nth), rv1 = (r0 + 64 < nth);

    auto stage = [&](int h, int st) {
        w3_stage_w<Dec, 256>(wbase, h, sW(st));
        uint8_t* b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h, rv0 ? 16 : 0);
        if (64 < nth) cp_async16(b + 64 * BROW, gsrc1 + 64 * h, rv1 ? 16 : 0);
    };

    int acc[2][8][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;

#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < nh) stage(i, i);
        cp_async_commit();
    }

    const int max_wn = (tok_split + 7) >> 3;
    auto run_loop = [&](auto max_n_tag) {
        constexpr int MN = decltype(max_n_tag)::value;
        int st = 0;
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            w3_cp_wait1();
            __syncthreads();
            const int nf = h + STAGES - 1;
            const int nxt = (st == 0) ? 2 : (st - 1);
            if (nf < nh) stage(nf, nxt);
            cp_async_commit();
            if (wn > 0) w3_mma_step_2x<Dec, MN, BROW>(sW(st), wr, lane, sB(st) + (wc_tok0 + g) * BROW + 16 * t, wn, acc);
            st = (st == 2) ? 0 : (st + 1);
        }
    };

    if (max_wn <= 4) run_loop(std::integral_constant<int, 4>{});
    else if (max_wn <= 6) run_loop(std::integral_constant<int, 6>{});
    else run_loop(std::integral_constant<int, 8>{});

    cp_async_wait0();
    __syncthreads();

    const Seg s = *sp;
    const size_t first = SCATTER ? (size_t(s.out - hdn_base) / size_t(s.ldo)) : 0;

    int4* sI4 = reinterpret_cast<int4*>(smem);
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = epi_scales(s, row0);
    const uint32_t sb = epi_signs(s, row0);
    const int c4_wr = 4 * g + wr;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int btok = half ? tok_split : 0;
        const int hntok = half ? max(0, nth - tok_split) : min(nth, tok_split);
        if (hntok > 0) {
            if (wc == half && wn > 0) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int lt0 = 8 * n + 2 * t;
                    if (lt0 < hntok) {
                        const int sw0 = (lt0 & 6) >> 1;
                        sI4[lt0 * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n][0], acc[0][n][2], acc[1][n][0], acc[1][n][2]);
                        if (lt0 + 1 < hntok) {
                            sI4[(lt0 + 1) * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n][1], acc[0][n][3], acc[1][n][1], acc[1][n][3]);
                        }
                    }
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int tt = 0; tt < 8; ++tt) {
                const int lt = w + 8 * tt;
                if (lt >= hntok) break;
                const int4 v = sI4[lt * 32 + (lane ^ ((lt & 6) >> 1))];
                const float2 tk = sTok[btok + lt];
                epi_a8_rf_out<SCATTER>(s, btok + lt, row0, sv, sb, tk.x, tk.y, lane, v, s.bo <= 1, y_f32, ldy,
                                       SCATTER ? members[first + btok + lt] : 0);
            }
            if (half == 0) __syncthreads();
        }
    }
}

// Compact TOK=16 direct-from-sW MoE kernel (128t, 21.1 KiB SMEM -> occ=6 sm_80 / occ=4 sm_86, 80 regs, 0 spills).
struct Pre4Tok16 {
    static constexpr int TOK = 16, CK = 64, BROW = 64, STAGES = 3;
    static constexpr int W_MAX_T6 = 12 * 512;              // 6144 B (t2..t6)
    static constexpr int B_BYTES = TOK * BROW;             // 1024 B
    static constexpr int STAGE_T6 = W_MAX_T6 + B_BYTES;    // 7168 B
    static constexpr int TOK_OFF_T6 = STAGES * STAGE_T6;   // 21504 B
    static constexpr int SMEM_T6 = TOK_OFF_T6 + TOK * 8 + 16;  // 21648 B
};

template <class Dec, int MN, int BROW>
FQ_DEV void w3_mma_step_tok16(const uint4* __restrict__ sw, int wr, int lane,
                              const uint8_t* __restrict__ sb_c, int wn, int (&acc)[2][2][4]) {
    uint32_t a00[4], a10[4], a01[4], a11[4];
    W3SplitDec<Dec>::decode_all(sw, wr, lane, a00, a10, a01, a11);
    const uint4 b0 = *reinterpret_cast<const uint4*>(sb_c);
    uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (MN >= 2) {
        if (wn > 1) b1 = *reinterpret_cast<const uint4*>(sb_c + 8 * BROW);
    }
    mma_u8(acc[0][0], a00, b0.x, b0.y);
    mma_u8(acc[1][0], a10, b0.x, b0.y);
    mma_u8(acc[0][0], a01, b0.z, b0.w);
    mma_u8(acc[1][0], a11, b0.z, b0.w);
    if constexpr (MN >= 2) {
        if (wn > 1) {
            mma_u8(acc[0][1], a00, b1.x, b1.y);
            mma_u8(acc[1][1], a10, b1.x, b1.y);
            mma_u8(acc[0][1], a01, b1.z, b1.w);
            mma_u8(acc[1][1], a11, b1.z, b1.w);
        }
    }
}

template <class Dec, bool SCATTER, int W_MAX = Pre4Tok16::W_MAX_T6, int STAGES = 3>
FQ_DEV void gpre4_tok16_seg(const Seg* __restrict__ segs, int per_u, int nth, float* __restrict__ y_f32, int ldy,
                            const int* __restrict__ members, const uint16_t* __restrict__ hdn_base) {
    constexpr int TOK = 16, BROW = 64;
    constexpr int B_BYTES = TOK * BROW;
    constexpr int STAGE = W_MAX + B_BYTES;
    constexpr int TOK_OFF = STAGES * STAGE;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int wn = (nth + 7) >> 3;
    int nh;
    const uint4* wbase;
    const uint8_t* gsrc0;
    {
        float2* sTok = reinterpret_cast<float2*>(sbase + TOK_OFF);
        int2* sMeta = reinterpret_cast<int2*>(sbase + TOK_OFF + TOK * 8);
        const int si = int(blockIdx.x) / per_u;
        const int blk = int(blockIdx.x) - si * per_u;
        if (tid == 0) sMeta[0] = make_int2(si, blk);
        const Seg* sp = segs + si;
        nh = sp->kt;
        if (tid < nth) {
            const int* tok_in = sp->tok_in;
            const int xr = tok_in ? tok_in[tid] : tid;
            sTok[tid] = make_float2(fmul(sp->c, i2f(sp->xsum[xr])), fmul(sp->xamax[xr], sp->g));
        } else if (tid < TOK) {
            sTok[tid] = make_float2(0.0f, 0.0f);
        }
        constexpr int WCH = Dec::WORDS / 4;
        wbase = reinterpret_cast<const uint4*>(sp->w) + size_t(blk) * nh * WCH * 32;
        const int r0 = tid >> 2, c16 = tid & 3;
        const int* tok_in = sp->tok_in;
        const int ldx = sp->ldx;
        const uint8_t* xq = reinterpret_cast<const uint8_t*>(sp->xq) + 16 * c16;
        const int xr0 = r0 < nth ? (tok_in ? tok_in[r0] : r0) : 0;
        gsrc0 = xq + size_t(xr0) * ldx;
    }

    auto stage_off = [&](int h, int st_off) {
        const int r0 = int(threadIdx.x) >> 2, c16 = int(threadIdx.x) & 3;
        w3_stage_w<Dec, 128>(wbase, h, reinterpret_cast<uint4*>(sbase + st_off));
        if (r0 < 8 * wn) cp_async16(sbase + st_off + W_MAX + r0 * BROW + 16 * c16, gsrc0 + 64 * h, (r0 < nth) ? 16 : 0);
    };

    int acc[2][2][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj)
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;

    auto step_off = [&](int st_off, auto mn_tag) {
        constexpr int MN = decltype(mn_tag)::value;
        w3_mma_step_tok16<Dec, MN, BROW>(reinterpret_cast<const uint4*>(sbase + st_off), w, lane,
                                         sbase + st_off + W_MAX + g * BROW + 16 * t, wn, acc);
    };

    auto run_loop = [&](auto max_n_tag) {
#pragma unroll
        for (int i = 0; i < STAGES - 1; ++i) {
            if (i < nh) stage_off(i, i * STAGE);
            cp_async_commit();
        }
        if constexpr (STAGES == 3 && W3PrefillTraits<Dec>::USE_UNROLL3_TOK16) {
            int h = 0;
#pragma unroll 1
            for (; h + 2 < nh; h += 3) {
                w3_cp_wait1(); __syncthreads();
                stage_off(h + 2, 2 * STAGE); cp_async_commit();
                step_off(0 * STAGE, max_n_tag);

                w3_cp_wait1(); __syncthreads();
                if (h + 3 < nh) stage_off(h + 3, 0 * STAGE);
                cp_async_commit();
                step_off(1 * STAGE, max_n_tag);

                w3_cp_wait1(); __syncthreads();
                if (h + 4 < nh) stage_off(h + 4, 1 * STAGE);
                cp_async_commit();
                step_off(2 * STAGE, max_n_tag);
            }
            if (h < nh) {
                w3_cp_wait1(); __syncthreads();
                if (h + 2 < nh) stage_off(h + 2, 2 * STAGE);
                cp_async_commit();
                step_off(0 * STAGE, max_n_tag);
                ++h;
            }
            if (h < nh) {
                w3_cp_wait1(); __syncthreads();
                cp_async_commit();
                step_off(1 * STAGE, max_n_tag);
            }
        } else {
            int st = 0;
#pragma unroll 1
            for (int h = 0; h < nh; ++h) {
                if constexpr (STAGES == 3) w3_cp_wait1();
                else cp_async_wait0();
                __syncthreads();
                const int nf = h + STAGES - 1;
                const int nxt = (STAGES == 3) ? ((st == 0) ? 2 : (st - 1)) : (st ^ 1);
                if (nf < nh) stage_off(nf, nxt * STAGE);
                cp_async_commit();
                step_off(st * STAGE, max_n_tag);
                st = (STAGES == 3) ? ((st == 2) ? 0 : (st + 1)) : (st ^ 1);
            }
        }
    };

    if (wn <= 1) run_loop(std::integral_constant<int, 1>{});
    else run_loop(std::integral_constant<int, 2>{});

    cp_async_wait0();
    __syncthreads();

    const float2* sTok = reinterpret_cast<const float2*>(sbase + TOK_OFF);
    const int2 meta = *reinterpret_cast<const int2*>(sbase + TOK_OFF + TOK * 8);
    const int si = meta.x, blk = meta.y;
    const Seg s = segs[si];
    const size_t first = SCATTER ? (size_t(s.out - hdn_base) / size_t(s.ldo)) : 0;

    int4* sI4 = reinterpret_cast<int4*>(smem);
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = epi_scales(s, row0);
    const uint32_t sb = epi_signs(s, row0);
    const int c4_wr = 4 * g + w;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int lt0 = 8 * n + 2 * t;
        if (lt0 < nth) {
            const int sw0 = (lt0 & 6) >> 1;
            sI4[lt0 * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n][0], acc[0][n][2], acc[1][n][0], acc[1][n][2]);
            if (lt0 + 1 < nth) {
                sI4[(lt0 + 1) * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n][1], acc[0][n][3], acc[1][n][1], acc[1][n][3]);
            }
        }
    }
    __syncthreads();
#pragma unroll 4
    for (int tt = 0; tt < 4; ++tt) {
        const int tok = w + 4 * tt;
        if (tok >= nth) break;
        const int4 v = sI4[tok * 32 + (lane ^ ((tok & 6) >> 1))];
        const float2 tk = sTok[tok];
        float z[4] = {epi_z(v.x, tk.x, tk.y, uint16_t(sv.x)), epi_z(v.y, tk.x, tk.y, uint16_t(sv.x >> 16)),
                      epi_z(v.z, tk.x, tk.y, uint16_t(sv.y)), epi_z(v.w, tk.x, tk.y, uint16_t(sv.y >> 16))};
        if (s.bo > 1) fwht_out(z, lane, s.bo);
        if (row0 < s.N) {
#pragma unroll
            for (int q = 0; q < 4; ++q) z[q] = fneg_if(z[q], (sb >> q) & 1u);
            if constexpr (SCATTER) {
                const int dst_p = members[first + tok];
                st_cs4(reinterpret_cast<uint4*>(y_f32 + size_t(dst_p) * ldy + row0),
                       make_uint4(f2u(bf2f_bits(f2bf_bits(z[0]))), f2u(bf2f_bits(f2bf_bits(z[1]))),
                                  f2u(bf2f_bits(f2bf_bits(z[2]))), f2u(bf2f_bits(f2bf_bits(z[3])))));
            } else {
                *reinterpret_cast<uint2*>(s.out + size_t(tok) * s.ldo + row0) = make_uint2(
                    uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                    uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
            }
        }
    }
}

}  // namespace tf_fitq
