// Direct-from-sW FITQ prefill kernel entrypoints (<= 49.5 KiB SMEM, occ >= 2 sm_80/86, 0 spills sm_80/86).
#pragma once
#include "fitq_dense_w3.cuh"

// ===== Dense Prefill: Upgraded 8w 2x4 (1-pass st_cs4 BF16 epilogue + L2 CTA swizzle, 48 KiB, occ=2) =====
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre1c_w3(
    const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_FULL, false>(segs, nseg, rows, tab, nch2);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre1c_w3_sums(
    const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_ACC, false>(segs, nseg, rows, tab, nch2);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_plain8_direct_w3(
    const tf_fitq::Seg* segs, int nseg, int rows) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_FULL, true>(segs, nseg, rows, nullptr, 0);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_plain8_direct_w3_sums(
    const tf_fitq::Seg* segs, int nseg, int rows) {
    tf_fitq::gpre_dense_w3_2x4_body<tf_fitq::V_ACC, true>(segs, nseg, rows, nullptr, 0);
}

// ===== Dense Narrow-N / Large-K Split-K (non-atomic int4 slices, 48 KiB, occ=2) =====
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre1c_sk_w3(
    const tf_fitq::Seg* segs, int nseg, int rows, const uint4* tab, int nch2,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_splitk_2x4_body<false>(segs, nseg, rows, tab, nch2, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_plain8_sk_w3(
    const tf_fitq::Seg* segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_splitk_2x4_body<true>(segs, nseg, rows, nullptr, 0, nsplits, sk_buf, sk_cnt);
}

// ===== MoE Prefill: 4-warp 4x1 direct-from-sW (30.75 KiB t2..t6 / 36.75 KiB all8, occ=4 sm_80 / occ=3 sm_86) =====
#define TF_W3_PRE4_CASE(ID, DEC, SC, WMAX) \
    case ID: tf_fitq::gpre4_w3_seg<tf_fitq::DEC, SC, WMAX>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;

#define TF_W3_PRE4_SW_L3(SC) \
    TF_W3_PRE4_CASE(0, SyAv4f4,  SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(1, SyAvT2p5, SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(2, SyAvT3,   SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(3, Fq10T3p5, SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(4, Fq10T4,   SC, tf_fitq::Pre4W3::W_MAX_T6) \
    TF_W3_PRE4_CASE(5, Fq10T5,   SC, tf_fitq::Pre4W3::W_MAX_T6)

#define TF_W3_PRE4_SW_T6(SC) \
    TF_W3_PRE4_SW_L3(SC) \
    TF_W3_PRE4_CASE(6, Fq10T6,   SC, tf_fitq::Pre4W3::W_MAX_T6)

#define TF_W3_PRE4_SW_ALL(SC) \
    TF_W3_PRE4_CASE(0, SyAv4f4,  SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(1, SyAvT2p5, SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(2, SyAvT3,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(3, Fq10T3p5, SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(4, Fq10T4,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(5, Fq10T5,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(6, Fq10T6,   SC, tf_fitq::Pre4W3::W_MAX_ALL) \
    TF_W3_PRE4_CASE(7, T8,       SC, tf_fitq::Pre4W3::W_MAX_ALL)

#define TF_W3_PRE4_KERN(NAME, MB, SW) \
    extern "C" __global__ void __launch_bounds__(128, MB) NAME##_rf( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si = int(blockIdx.x) / per_u; \
        if (si >= nseg) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int nth = min(tf_fitq::Pre4W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        float* y_f32 = nullptr; int ldy = 0; const int* members = nullptr; const uint16_t* hdn_base = nullptr; \
        switch (codes[si]) { SW(false) default: break; } \
    } \
    extern "C" __global__ void __launch_bounds__(128, MB) NAME##_out( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u, \
        float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si = int(blockIdx.x) / per_u; \
        if (si >= nseg) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int nth = min(tf_fitq::Pre4W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        switch (codes[si]) { SW(true) default: break; } \
    }

TF_W3_PRE4_KERN(tf_fitq_pre4_mix_l3_w3, 4, TF_W3_PRE4_SW_L3)
TF_W3_PRE4_KERN(tf_fitq_pre4_mix_t6_w3, 4, TF_W3_PRE4_SW_T6)
TF_W3_PRE4_KERN(tf_fitq_pre4_mix_w3,    4, TF_W3_PRE4_SW_ALL)

// ===== MoE Prefill: 8-warp 4x2 balanced tok_split direct-from-sW (43.5 KiB t2..t6 / 49.5 KiB all8, occ=2) =====
#define TF_W3_PRE8_CASE(ID, DEC, SC, WMAX) \
    case ID: tf_fitq::gpre8_w3_seg<tf_fitq::DEC, SC, WMAX>(sp, blk, nth, y_f32, ldy, members, hdn_base); break;

#define TF_W3_PRE8_SW_T6(SC) \
    TF_W3_PRE8_CASE(0, SyAv4f4,  SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(1, SyAvT2p5, SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(2, SyAvT3,   SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(3, Fq10T3p5, SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(4, Fq10T4,   SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(5, Fq10T5,   SC, tf_fitq::Pre8W3::W_MAX_T6) \
    TF_W3_PRE8_CASE(6, Fq10T6,   SC, tf_fitq::Pre8W3::W_MAX_T6)

#define TF_W3_PRE8_SW_ALL(SC) \
    TF_W3_PRE8_CASE(0, SyAv4f4,  SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(1, SyAvT2p5, SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(2, SyAvT3,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(3, Fq10T3p5, SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(4, Fq10T4,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(5, Fq10T5,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(6, Fq10T6,   SC, tf_fitq::Pre8W3::W_MAX_ALL) \
    TF_W3_PRE8_CASE(7, T8,       SC, tf_fitq::Pre8W3::W_MAX_ALL)

#define TF_W3_PRE8_KERN(NAME, SW) \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME##_rf( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, const int* off_p, int per_u) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si_l = int(blockIdx.x) / per_u; \
        if (si_l >= nseg) return; \
        const int si = (off_p ? *off_p : 0) + si_l; \
        const tf_fitq::Seg* sp = segs + si; \
        const int blk = int(blockIdx.x) - si_l * per_u, nth = min(tf_fitq::Pre8W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        float* y_f32 = nullptr; int ldy = 0; const int* members = nullptr; const uint16_t* hdn_base = nullptr; \
        switch (codes[si]) { SW(false) default: break; } \
    } \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME##_out( \
        const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, const int* off_p, int per_u, \
        float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si_l = int(blockIdx.x) / per_u; \
        if (si_l >= nseg) return; \
        const int si = (off_p ? *off_p : 0) + si_l; \
        const tf_fitq::Seg* sp = segs + si; \
        const int blk = int(blockIdx.x) - si_l * per_u, nth = min(tf_fitq::Pre8W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        switch (codes[si]) { SW(true) default: break; } \
    }

TF_W3_PRE8_KERN(tf_fitq_pre8_mix_t6_w3, TF_W3_PRE8_SW_T6)
TF_W3_PRE8_KERN(tf_fitq_pre8_mix_w3,    TF_W3_PRE8_SW_ALL)

namespace tf_fitq {

FQ_DEV int seg_at_tab(const SegTab& segs, int nseg, int gb) {
    int lo = 0, hi = nseg - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (segs.s[mid].b0 <= gb) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

template <int VAR>
FQ_DEV void w4_sI_epi_4x2(const Seg& s, uint8_t* sbase, int blk, int tb0, int nth, int tid, int lane, int w, int g, int t,
                          int wr, int wc, bool wact, const int (&acc)[2][8][4], int half0 = 64) {
    int* sI = reinterpret_cast<int*>(sbase);
    const int row0 = blk * 128 + 4 * lane;
    uint2 sv = make_uint2(0u, 0u);
    uint32_t sb = 0;
    float2* sTok = nullptr;
    if constexpr (VAR == V_FULL) {
        sv = epi_scales(s, row0);
        sb = epi_signs(s, row0);
        sTok = reinterpret_cast<float2*>(sbase + 33792);
        if (tid < 128) {
            float2 tk = make_float2(0.0f, 0.0f);
            if (tid < nth) {
                const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
                tk = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
            }
            sTok[tid] = tk;
        }
        __syncthreads();
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int base_tok = half ? half0 : 0;
        const int half_end = half ? nth : min(half0, nth);
        if (base_tok < half_end) {
            if (wc == half && wact) {
#pragma unroll
                for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < 8; ++n) for (int r = 0; r < 4; ++r) {
                    const int R = mrow(2 * wr + dj, g, r >> 1), ltok = 8 * n + 2 * t + (r & 1);
                    if (base_tok + ltok < half_end) sI[ltok * 132 + R] = acc[dj][n][r];
                }
            }
            __syncthreads();
#pragma unroll 4
            for (int tt = 0; tt < 8; ++tt) {
                const int ltok = 8 * w + tt, tok = base_tok + ltok;
                if (tok >= half_end) break;
                const int4 v = *reinterpret_cast<const int4*>(sI + ltok * 132 + 4 * lane);
                if constexpr (VAR == V_ACC) *reinterpret_cast<int4*>(s.acc + size_t(tb0 + tok) * s.n128 + blk * 128 + 4 * lane) = v;
                else epi_a8_rows_sb_cs(s, tb0 + tok, row0, sv, sb, sTok[tok].x, sTok[tok].y, lane, v);
            }
            if (half == 0) __syncthreads();
        }
    }
}

// Direct-from-sW 8-warp (256t) 4x2 dense prefill for any packed code (t2..t6) & T8, by-value SegTab (100% graph-safe).
// 4x2 halves W3Slice decode ALU/LDS vs 2x4 and achieves strict 0 spills at occ=2 on both sm_80 & sm_86 (<= 48 KiB SMEM).
template <class Dec, int VAR>
FQ_DEV void gpre_dense_w3_direct_body(const SegTab& segs, int nseg, int rows) {
    if constexpr (std::is_same_v<Dec, T8>) {
        // T8 (plain8): proven 0-spill 2x4 1-pass st_cs4 body reading SegTab from constant bank.
        constexpr int CK = 64, BROW = 64, TT = 128, STAGES = 3;
        constexpr int A_BYTES = 128 * CK, B_BYTES = TT * BROW, STAGE = A_BYTES + B_BYTES;
        extern __shared__ uint4 smem[];
        uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
        const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
        const int wr = w & 1, wc = w >> 1;
        if (nseg <= 0 || rows <= 0) return;
        const int nblocks = segs.s[nseg - 1].b0 + segs.s[nseg - 1].n128 / 128;
        const int ntb = (rows + TT - 1) / TT;
        if (int(blockIdx.x) >= nblocks * ntb) return;
        int gb, tb;
        w3_raster_2d<8>(int(blockIdx.x), nblocks, ntb, gb, tb);
        const int si = seg_at_tab(segs, nseg, gb);
        const Seg s = segs.s[si];
        const int blk = gb - s.b0, tb0 = tb * TT, nth = min(TT, rows - tb0), nh = s.kt;
        const bool wact = 32 * wc < nth;
        auto sA = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
        auto sB = [&](int st) { return sbase + st * STAGE + A_BYTES; };
        const uint4* atab = reinterpret_cast<const uint4*>(s.w) + size_t(blk) * nh * 512;
        const int r0 = tid >> 2, c16 = tid & 3;
        const uint8_t* xq = reinterpret_cast<const uint8_t*>(s.xq) + 16 * c16;
        const int xr0 = r0 < nth ? (s.tok_in ? s.tok_in[tb0 + r0] : tb0 + r0) : 0;
        const int xr1 = (r0 + 64) < nth ? (s.tok_in ? s.tok_in[tb0 + r0 + 64] : tb0 + r0 + 64) : 0;
        const uint8_t* gsrc0 = xq + size_t(xr0) * s.ldx;
        const uint8_t* gsrc1 = xq + size_t(xr1) * s.ldx;
        const bool rv0 = (r0 < nth), rv1 = (r0 + 64 < nth);
        auto stage = [&](int h, int st) {
            const uint4* a = atab + size_t(h) * 512 + tid;
            uint4* d = sA(st) + tid;
            cp_async16(d, a, 16);
            cp_async16(d + 256, a + 256, 16);
            uint8_t* b = sB(st) + r0 * BROW + 16 * c16;
            cp_async16(b, gsrc0 + 64 * h, rv0 ? 16 : 0);
            cp_async16(b + 64 * BROW, gsrc1 + 64 * h, rv1 ? 16 : 0);
        };
        int acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) for (int n = 0; n < 4; ++n) for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
#pragma unroll
        for (int i = 0; i < STAGES - 1; ++i) { if (i < nh) stage(i, i); cp_async_commit(); }
        int st = 0;
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            w3_cp_wait1();
            __syncthreads();
            const int nf = h + STAGES - 1, nxt = st == 0 ? 2 : st - 1;
            if (nf < nh) stage(nf, nxt);
            cp_async_commit();
            if (wact) {
                const uint4* a4 = sA(st) + (8 * wr) * 32 + lane;
                const uint8_t* sb_c = sB(st) + (32 * wc + g) * BROW + 16 * t;
                uint4 bb[4];
#pragma unroll
                for (int n = 0; n < 4; ++n) bb[n] = *reinterpret_cast<const uint4*>(sb_c + 8 * n * BROW);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 u0 = a4[(2 * i) * 32], u1 = a4[(2 * i + 1) * 32];
                    const uint32_t a0[4] = {u0.x, u1.x, u0.y, u1.y};
                    const uint32_t a1[4] = {u0.z, u1.z, u0.w, u1.w};
#pragma unroll
                    for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
#pragma unroll
                    for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
                }
            }
            st = st == 2 ? 0 : st + 1;
        }
        cp_async_wait0();
        __syncthreads();
        if constexpr (VAR == V_FULL) {
            if (s.bo <= 1) {
                float2* sTok = reinterpret_cast<float2*>(sbase + 33792);
                if (tid < TT) {
                    float2 tk = make_float2(0.0f, 0.0f);
                    if (tid < nth) {
                        const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
                        tk = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
                    }
                    sTok[tid] = tk;
                }
                __syncthreads();
                const int r_base = blk * 128 + 16 * g + 8 * wr;
                const uint2 sv0 = epi_scales(s, r_base), sv1 = epi_scales(s, r_base + 4);
                const float sc[8] = {
                    h2f_bits(uint16_t(sv0.x)), h2f_bits(uint16_t(sv0.x >> 16)),
                    h2f_bits(uint16_t(sv0.y)), h2f_bits(uint16_t(sv0.y >> 16)),
                    h2f_bits(uint16_t(sv1.x)), h2f_bits(uint16_t(sv1.x >> 16)),
                    h2f_bits(uint16_t(sv1.y)), h2f_bits(uint16_t(sv1.y >> 16))
                };
                const uint32_t osb = s.osign ? ((s.osign[r_base >> 5] >> (r_base & 31)) & 0xFFu) : 0u;
                uint32_t* sBF = reinterpret_cast<uint32_t*>(smem);
                const int ucol[4] = {w3_bf_ucol(8 * g + 4 * wr + 0), w3_bf_ucol(8 * g + 4 * wr + 1),
                                     w3_bf_ucol(8 * g + 4 * wr + 2), w3_bf_ucol(8 * g + 4 * wr + 3)};
                auto pack2 = [&](int v0, int v1, float cx, float mg, int idx) -> uint32_t {
                    const float f0 = fneg_if(fmul(fsub(i2f(v0), cx), fmul(mg, sc[idx])), (osb >> idx) & 1u);
                    const float f1 = fneg_if(fmul(fsub(i2f(v1), cx), fmul(mg, sc[idx + 1])), (osb >> (idx + 1)) & 1u);
                    return uint32_t(f2bf_bits(f0)) | (uint32_t(f2bf_bits(f1)) << 16);
                };
                if (wact) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const int lt = 32 * wc + 8 * n + 2 * t;
                        if (lt < nth) {
                            const float2 tk0 = sTok[lt];
#pragma unroll
                            for (int i = 0; i < 4; ++i) sBF[lt * 64 + ucol[i]] = pack2(acc[i][n][0], acc[i][n][2], tk0.x, tk0.y, 2 * i);
                            if (lt + 1 < nth) {
                                const float2 tk1 = sTok[lt + 1];
#pragma unroll
                                for (int i = 0; i < 4; ++i) sBF[(lt + 1) * 64 + ucol[i]] = pack2(acc[i][n][1], acc[i][n][3], tk1.x, tk1.y, 2 * i);
                            }
                        }
                    }
                }
                __syncthreads();
                const bool aligned16 = ((s.ldo & 7) == 0) && ((reinterpret_cast<uintptr_t>(s.out) & 15) == 0) && ((blk * 128 + 128) <= s.N);
                if (aligned16) {
                    const int lt0 = tid >> 4, c4 = tid & 15;
                    const int sc4 = c4 ^ (c4 >> 3);
                    const int out_col = blk * 128 + 8 * c4;
#pragma unroll 4
                    for (int it = 0; it < 8; ++it) {
                        const int tok = lt0 + 16 * it;
                        if (tok >= nth) break;
                        const uint4 v = reinterpret_cast<const uint4*>(sBF + tok * 64)[sc4];
                        st_cs4(reinterpret_cast<uint4*>(s.out + size_t(tb0 + tok) * s.ldo + out_col), v);
                    }
                } else {
                    const int row0 = blk * 128 + 4 * lane;
                    const int u2s = w3_bf_ucol(lane * 2);
                    for (int it = 0; it < 16; ++it) {
                        const int tok = w + 8 * it;
                        if (tok >= nth) break;
                        if (row0 < s.N) {
                            const uint2 v = *reinterpret_cast<const uint2*>(sBF + tok * 64 + u2s);
                            w3_st_cs2(reinterpret_cast<uint2*>(s.out + size_t(tb0 + tok) * s.ldo + row0), v);
                        }
                    }
                }
                return;
            }
            const bool aligned16 = ((s.ldo & 7) == 0) && ((reinterpret_cast<uintptr_t>(s.out) & 15) == 0) && ((blk * 128 + 128) <= s.N);
            if (aligned16) {
                float2* sTok = reinterpret_cast<float2*>(sbase + 33792);
                if (tid < TT) {
                    float2 tk = make_float2(0.0f, 0.0f);
                    if (tid < nth) {
                        const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
                        tk = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
                    }
                    sTok[tid] = tk;
                }
                __syncthreads();
                const int r_base = blk * 128 + 16 * g + 8 * wr;
                const uint2 sv0 = epi_scales(s, r_base), sv1 = epi_scales(s, r_base + 4);
                const float sc[8] = {
                    h2f_bits(uint16_t(sv0.x)), h2f_bits(uint16_t(sv0.x >> 16)),
                    h2f_bits(uint16_t(sv0.y)), h2f_bits(uint16_t(sv0.y >> 16)),
                    h2f_bits(uint16_t(sv1.x)), h2f_bits(uint16_t(sv1.x >> 16)),
                    h2f_bits(uint16_t(sv1.y)), h2f_bits(uint16_t(sv1.y >> 16))
                };
                const int lt0 = tid >> 4, c4 = tid & 15, out_col = blk * 128 + 8 * c4;
                const uint32_t osb = s.osign ? ((s.osign[out_col >> 5] >> (out_col & 31)) & 0xFFu) : 0u;
                float* sF = reinterpret_cast<float*>(smem);
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    if (wact) {
#pragma unroll
                        for (int dn = 0; dn < 2; ++dn) {
                            const int n = 2 * pass + dn;
#pragma unroll
                            for (int odd = 0; odd < 2; ++odd) {
                                const int tok = 32 * wc + 8 * n + 2 * t + odd;
                                const int ltok = 16 * wc + 8 * dn + 2 * t + odd;
                                if (tok < nth) {
                                    const float2 tk = sTok[tok];
                                    float z[8];
#pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        z[2 * i]     = fmul(fsub(i2f(acc[i][n][0 + odd]), tk.x), fmul(tk.y, sc[2 * i]));
                                        z[2 * i + 1] = fmul(fsub(i2f(acc[i][n][2 + odd]), tk.x), fmul(tk.y, sc[2 * i + 1]));
                                    }
                                    w4_fwht8_reg(z, s.bo);
                                    float* dst = sF + ltok * 132 + 16 * g + 8 * wr;
                                    *reinterpret_cast<float4*>(dst)     = make_float4(z[0], z[1], z[2], z[3]);
                                    *reinterpret_cast<float4*>(dst + 4) = make_float4(z[4], z[5], z[6], z[7]);
                                }
                            }
                        }
                    }
                    __syncthreads();
#pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int ltok = lt0 + 16 * it;
                        const int tok = 32 * (ltok >> 4) + 16 * pass + (ltok & 15);
                        float z[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        if (tok < nth) {
                            const float* row = sF + ltok * 132 + 8 * c4;
                            const float4 f0 = *reinterpret_cast<const float4*>(row);
                            const float4 f1 = *reinterpret_cast<const float4*>(row + 4);
                            z[0]=f0.x; z[1]=f0.y; z[2]=f0.z; z[3]=f0.w; z[4]=f1.x; z[5]=f1.y; z[6]=f1.z; z[7]=f1.w;
                        }
#pragma unroll
                        for (int dl = 1; dl < 16; dl <<= 1) {
                            if (8 * dl >= s.bo) break;
                            const uint32_t up = (c4 & dl) ? 1u : 0u;
#pragma unroll
                            for (int q = 0; q < 8; ++q) {
                                const float y = __shfl_xor_sync(0xffffffffu, z[q], dl);
                                z[q] = fadd(y, fneg_if(z[q], up));
                            }
                        }
                        if (tok < nth) {
#pragma unroll
                            for (int q = 0; q < 8; ++q) z[q] = fneg_if(z[q], (osb >> q) & 1u);
                            const uint4 pk = make_uint4(
                                uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                                uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16),
                                uint32_t(f2bf_bits(z[4])) | (uint32_t(f2bf_bits(z[5])) << 16),
                                uint32_t(f2bf_bits(z[6])) | (uint32_t(f2bf_bits(z[7])) << 16));
                            st_cs4(reinterpret_cast<uint4*>(s.out + size_t(tb0 + tok) * s.ldo + out_col), pk);
                        }
                    }
                    if (pass == 0) __syncthreads();
                }
                return;
            }
        }
        w4_sI_epi<VAR>(s, sbase, blk, tb0, nth, tid, lane, w, g, t, wr, wc, wact, acc);
        return;
    }

    // Packed codes (t2..t6): 4x2 warp layout (wr=0..3, wc=0..1) -> 1 W3Slice per warp, 42 KiB SMEM, 0 spills sm_80/sm_86!
    constexpr int BROW = 64, TT = 128, STAGES = 3;
    constexpr int W_BYTES = 6144, B_BYTES = TT * BROW, STAGE = W_BYTES + B_BYTES;
    constexpr int WCH = Dec::WORDS / 4;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 3, wc = w >> 2;
    if (nseg <= 0 || rows <= 0) return;
    const int nblocks = segs.s[nseg - 1].b0 + segs.s[nseg - 1].n128 / 128;
    const int ntb = (rows + TT - 1) / TT;
    if (int(blockIdx.x) >= nblocks * ntb) return;
    int nh, wn;
    bool rv0, rv1;
    const uint4* wbase;
    const uint8_t* gsrc0;
    const uint8_t* gsrc1;
    const int r0 = tid >> 2, c16 = tid & 3;
    {
        int gb, tb;
        w3_raster_2d<8>(int(blockIdx.x), nblocks, ntb, gb, tb);
        const int si = seg_at_tab(segs, nseg, gb);
        const int blk = gb - segs.s[si].b0, tb0 = tb * TT, nth = min(TT, rows - tb0);
        nh = segs.s[si].kt;
        const int half_toks = max(0, min(64, nth - 64 * wc));
        wn = (half_toks + 7) >> 3;
        wbase = reinterpret_cast<const uint4*>(segs.s[si].w) + size_t(blk) * nh * WCH * 32;
        const int* tok_in = segs.s[si].tok_in;
        const int ldx = segs.s[si].ldx;
        const uint8_t* xq = reinterpret_cast<const uint8_t*>(segs.s[si].xq) + 16 * c16;
        const int xr0 = r0 < nth ? (tok_in ? tok_in[tb0 + r0] : tb0 + r0) : 0;
        const int xr1 = (r0 + 64) < nth ? (tok_in ? tok_in[tb0 + r0 + 64] : tb0 + r0 + 64) : 0;
        gsrc0 = xq + size_t(xr0) * ldx;
        gsrc1 = xq + size_t(xr1) * ldx;
        rv0 = (r0 < nth);
        rv1 = (r0 + 64 < nth);
    }
    auto sW = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + W_BYTES; };
    auto stage = [&](int h, int st) {
        w3_stage_w<Dec, 256>(wbase, h, sW(st));
        uint8_t* b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h, rv0 ? 16 : 0);
        cp_async16(b + 64 * BROW, gsrc1 + 64 * h, rv1 ? 16 : 0);
    };
    int acc[2][8][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < 8; ++n) for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) { if (i < nh) stage(i, i); cp_async_commit(); }
    int st = 0;
#pragma unroll 1
    for (int h = 0; h < nh; ++h) {
        w3_cp_wait1();
        __syncthreads();
        const int nf = h + STAGES - 1, nxt = st == 0 ? 2 : st - 1;
        if (nf < nh) stage(nf, nxt);
        cp_async_commit();
        if (wn > 0) {
            w3_mma_step_2x<Dec, 8, BROW>(sW(st), wr, lane, sB(st) + (64 * wc + g) * BROW + 16 * t, wn, acc);
        }
        st = st == 2 ? 0 : st + 1;
    }
    cp_async_wait0();
    __syncthreads();
    int gb, tb;
    w3_raster_2d<8>(int(blockIdx.x), nblocks, ntb, gb, tb);
    const int si = seg_at_tab(segs, nseg, gb);
    const Seg s = segs.s[si];
    const int blk = gb - s.b0, tb0 = tb * TT, nth = min(TT, rows - tb0);
    w4_sI_epi_4x2<VAR>(s, sbase, blk, tb0, nth, tid, lane, w, g, t, wr, wc, wn > 0, acc);
}

// Direct-from-sW Split-K 8w (4x2 for t2..t6, 2x4 for T8), by-value SegTab (100% CUDA-graph safe, nh_tot >= 16, 0 spills).
template <class Dec>
FQ_DEV void gpre_dense_w3_direct_sk_body(const SegTab& segs, int nseg, int rows,
                                         int nsplits, int* __restrict__ sk_buf, unsigned* __restrict__ sk_cnt) {
    constexpr int BROW = 64, TT = 128, STAGES = 3;
    constexpr int W_BYTES = std::is_same_v<Dec, T8> ? 8192 : 6144;
    constexpr int B_BYTES = TT * BROW, STAGE = W_BYTES + B_BYTES;
    constexpr int WCH = Dec::WORDS / 4;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 3, wc = w >> 2;
    if (nseg <= 0 || rows <= 0 || nsplits <= 0) return;
    const int nblocks = segs.s[nseg - 1].b0 + segs.s[nseg - 1].n128 / 128;
    const int ntb = (rows + TT - 1) / TT;
    const int ntiles = nblocks * ntb;
    const int tile_id = int(blockIdx.x) / nsplits;
    if (tile_id >= ntiles) return;
    int h0, nh, wn, wc_tok0, max_wn;
    bool rv0, rv1;
    const uint4* wbase;
    const uint8_t* gsrc0;
    const uint8_t* gsrc1;
    const int r0 = tid >> 2, c16 = tid & 3;
    {
        const int sp = int(blockIdx.x) - tile_id * nsplits;
        const int gb = tile_id / ntb, tb = tile_id - gb * ntb;
        const int si = seg_at_tab(segs, nseg, gb);
        const int blk = gb - segs.s[si].b0, tb0 = tb * TT, nth = min(TT, rows - tb0);
        const int nh_tot = segs.s[si].kt;
        const bool do_sk = (nsplits > 1) && (nh_tot >= 16);
        if (!do_sk && sp != 0) return;
        const int eff_sp = do_sk ? nsplits : 1;
        h0 = (sp * nh_tot) / eff_sp;
        const int h1 = ((sp + 1) * nh_tot) / eff_sp;
        nh = max(0, h1 - h0);
        const int half0 = min(64, ((nth + 15) >> 4) << 3);
        wc_tok0 = wc ? half0 : 0;
        const int half_toks = wc ? max(0, nth - half0) : min(half0, nth);
        wn = (half_toks + 7) >> 3;
        max_wn = (max(min(half0, nth), max(0, nth - half0)) + 7) >> 3;
        wbase = reinterpret_cast<const uint4*>(segs.s[si].w) + size_t(blk) * nh_tot * WCH * 32;
        const int* tok_in = segs.s[si].tok_in;
        const int ldx = segs.s[si].ldx;
        const uint8_t* xq = reinterpret_cast<const uint8_t*>(segs.s[si].xq) + 16 * c16;
        const int xr0 = r0 < nth ? (tok_in ? tok_in[tb0 + r0] : tb0 + r0) : 0;
        const int xr1 = (r0 + 64) < nth ? (tok_in ? tok_in[tb0 + r0 + 64] : tb0 + r0 + 64) : 0;
        gsrc0 = xq + size_t(xr0) * ldx;
        gsrc1 = xq + size_t(xr1) * ldx;
        rv0 = (r0 < nth);
        rv1 = (r0 + 64 < nth);
    }
    auto sW = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + W_BYTES; };
    auto stage = [&](int h_abs, int st) {
        w3_stage_w<Dec, 256>(wbase, h_abs, sW(st));
        uint8_t* b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h_abs, rv0 ? 16 : 0);
        cp_async16(b + 64 * BROW, gsrc1 + 64 * h_abs, rv1 ? 16 : 0);
    };
    int acc[2][8][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < 8; ++n) for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) { if (i < nh) stage(h0 + i, i); cp_async_commit(); }
    auto run_sk_loop = [&](auto max_n_tag) {
        constexpr int MN = decltype(max_n_tag)::value;
        int st = 0;
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            w3_cp_wait1();
            __syncthreads();
            const int nf = h + STAGES - 1, nxt = st == 0 ? 2 : st - 1;
            if (nf < nh) stage(h0 + nf, nxt);
            cp_async_commit();
            if (wn > 0) {
                w3_mma_step_2x<Dec, MN, BROW>(sW(st), wr, lane, sB(st) + (wc_tok0 + g) * BROW + 16 * t, wn, acc);
            }
            st = st == 2 ? 0 : st + 1;
        }
    };
    if (max_wn <= 4) run_sk_loop(std::integral_constant<int, 4>{});
    else if (max_wn <= 6) run_sk_loop(std::integral_constant<int, 6>{});
    else run_sk_loop(std::integral_constant<int, 8>{});
    cp_async_wait0();
    __syncthreads();

    const int sp = int(blockIdx.x) - tile_id * nsplits;
    const int gb = tile_id / ntb, tb = tile_id - gb * ntb;
    const int si = seg_at_tab(segs, nseg, gb);
    const int blk = gb - segs.s[si].b0, tb0 = tb * TT, nth = min(TT, rows - tb0);
    const bool do_sk = (nsplits > 1) && (segs.s[si].kt >= 16);
    const int eff_sp = do_sk ? nsplits : 1;
    const int half0 = min(64, ((nth + 15) >> 4) << 3);
    if (!do_sk) {
        w4_sI_epi_4x2<V_FULL>(segs.s[si], sbase, blk, tb0, nth, tid, lane, w, g, t, wr, wc, wn > 0, acc, half0);
        return;
    }
    int* sI = reinterpret_cast<int*>(smem);
    int* tile_base = sk_buf + size_t(tile_id) * eff_sp * 16384;
    int* my_slice = tile_base + size_t(sp) * 16384;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int base_tok = half ? half0 : 0;
        const int half_end = half ? nth : min(half0, nth);
        if (base_tok < half_end) {
            if (wc == half && wn > 0) {
#pragma unroll
                for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < 8; ++n) for (int r = 0; r < 4; ++r) {
                    const int R = mrow(2 * wr + dj, g, r >> 1), ltok = 8 * n + 2 * t + (r & 1);
                    if (base_tok + ltok < half_end) sI[ltok * 132 + R] = acc[dj][n][r];
                }
            }
            __syncthreads();
#pragma unroll 4
            for (int tt = 0; tt < 8; ++tt) {
                const int ltok = 8 * w + tt, tok = base_tok + ltok;
                if (tok >= half_end) break;
                const int4 v = *reinterpret_cast<const int4*>(sI + ltok * 132 + 4 * lane);
                st_cg4(my_slice + size_t(tok) * 128 + 4 * lane, v);
            }
            if (half == 0) __syncthreads();
        }
    }
    __syncthreads();
    unsigned* sflag = reinterpret_cast<unsigned*>(sbase + 33792);
    if (tid == 0) {
        *sflag = (arrive_acq_rel(sk_cnt + tile_id, 1u) + 1u == unsigned(eff_sp)) ? 1u : 0u;
    }
    __syncthreads();
    if (*sflag) {
        const Seg s = segs.s[si];
        const int row0 = blk * 128 + 4 * lane;
        const uint2 sv = epi_scales(s, row0);
        const uint32_t sb = epi_signs(s, row0);
        float2* sTok = reinterpret_cast<float2*>(sbase);
        if (tid < nth) {
            const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
            sTok[tid] = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
        }
        __syncthreads();
        for (int tg = 0; tg < 16; tg += 4) {
            int4 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = 16 * w + tg + u;
                v[u] = tok < nth ? ld_cg4(tile_base + size_t(tok) * 128 + 4 * lane) : make_int4(0, 0, 0, 0);
            }
            for (int k = 1; k < eff_sp; ++k) {
                int4 p[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int tok = 16 * w + tg + u;
                    p[u] = tok < nth ? ld_cg4(tile_base + size_t(k) * 16384 + size_t(tok) * 128 + 4 * lane) : make_int4(0, 0, 0, 0);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) { v[u].x += p[u].x; v[u].y += p[u].y; v[u].z += p[u].z; v[u].w += p[u].w; }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = 16 * w + tg + u;
                if (tok < nth) {
                    const float2 tk = sTok[tok];
                    epi_a8_rows_sb_cs(s, tb0 + tok, row0, sv, sb, tk.x, tk.y, lane, v[u]);
                }
            }
        }
        if (tid == 0) sk_cnt[tile_id] = 0u;
    }
}

}  // namespace tf_fitq

#define TF_W3_DENSE_DIRECT(NAME, DEC) \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_w3_direct_##NAME( \
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gpre_dense_w3_direct_body<tf_fitq::DEC, tf_fitq::V_FULL>(segs, nseg, rows); \
    } \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_w3_direct_##NAME##_sums( \
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows) { \
        tf_fitq::gpre_dense_w3_direct_body<tf_fitq::DEC, tf_fitq::V_ACC>(segs, nseg, rows); \
    } \
    extern "C" __global__ void __launch_bounds__(256, 2) tf_fitq_pre_w3_sk_##NAME( \
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows, \
        int nsplits, int* sk_buf, unsigned* sk_cnt) { \
        tf_fitq::gpre_dense_w3_direct_sk_body<tf_fitq::DEC>(segs, nseg, rows, nsplits, sk_buf, sk_cnt); \
    }

TF_W3_DENSE_DIRECT(t2, SyAv4f4)
TF_W3_DENSE_DIRECT(t2p5, SyAvT2p5)
TF_W3_DENSE_DIRECT(t3, SyAvT3)
TF_W3_DENSE_DIRECT(t3p5, Fq10T3p5)
TF_W3_DENSE_DIRECT(t4, Fq10T4)
TF_W3_DENSE_DIRECT(t5, Fq10T5)
TF_W3_DENSE_DIRECT(t6, Fq10T6)
TF_W3_DENSE_DIRECT(plain8, T8)

// ===== Uniform-code MoE Prefill: 4-warp 4x1 direct-from-sW (30.5 KiB t2..t6 / 36.5 KiB all8, fused scatter) =====
#define TF_W3_PRE4_UNI_KERN(NAME, MB, SW) \
    extern "C" __global__ void __launch_bounds__(128, MB) NAME##_rf( \
        const tf_fitq::Seg* segs, int code_id, const int* live, int per_u) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si = int(blockIdx.x) / per_u; \
        if (si >= nseg) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int nth = min(tf_fitq::Pre4W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        float* y_f32 = nullptr; int ldy = 0; const int* members = nullptr; const uint16_t* hdn_base = nullptr; \
        switch (code_id) { SW(false) default: break; } \
    } \
    extern "C" __global__ void __launch_bounds__(128, MB) NAME##_out( \
        const tf_fitq::Seg* segs, int code_id, const int* live, int per_u, \
        float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) { \
        if (per_u <= 0) return; \
        const int nseg = *live, si = int(blockIdx.x) / per_u; \
        if (si >= nseg) return; \
        const tf_fitq::Seg* sp = segs + si; \
        const int nth = min(tf_fitq::Pre4W3::TOK, sp->ntok); \
        if (nth <= 0) return; \
        switch (code_id) { SW(true) default: break; } \
    }

TF_W3_PRE4_UNI_KERN(tf_fitq_pre4_uni_t6_w3, 4, TF_W3_PRE4_SW_T6)
TF_W3_PRE4_UNI_KERN(tf_fitq_pre4_uni_w3,    4, TF_W3_PRE4_SW_ALL)

namespace tf_fitq {

// LDS.128 (0-bank-conflict) + upfront W3Slice decode + 2-register B-prefetch for 4w64 (TT=64) and 4w_dyn (TT=16/32).
template <class Dec, int MAX_NT, int BROW, bool FULL_N>
FQ_DEV void w3_mma_step_4w_v2(const uint4* __restrict__ sw, int wr, int lane,
                              const uint8_t* __restrict__ sb_c, int wn, int (&acc)[2][8][4]) {
    uint32_t a00[4], a10[4], a01[4], a11[4];
    if constexpr (std::is_same_v<Dec, T8>) {
        const uint4 u0 = sw[(4 * wr + 0) * 32 + lane];
        const uint4 u1 = sw[(4 * wr + 1) * 32 + lane];
        const uint4 u2 = sw[(4 * wr + 2) * 32 + lane];
        const uint4 u3 = sw[(4 * wr + 3) * 32 + lane];
        a00[0] = u0.x; a00[1] = u1.x; a00[2] = u0.y; a00[3] = u1.y;
        a01[0] = u0.z; a01[1] = u1.z; a01[2] = u0.w; a01[3] = u1.w;
        a10[0] = u2.x; a10[1] = u3.x; a10[2] = u2.y; a10[3] = u3.y;
        a11[0] = u2.z; a11[1] = u3.z; a11[2] = u2.w; a11[3] = u3.w;
    } else {
        W3Slice<Dec> ws;
        ws.load(sw, wr, lane);
        ws.decode(0, 0, a00);
        ws.decode(1, 0, a10);
        ws.decode(0, 1, a01);
        ws.decode(1, 1, a11);
    }
    uint4 b0 = *reinterpret_cast<const uint4*>(sb_c);
#pragma unroll
    for (int k0 = 0; k0 < MAX_NT; ++k0) {
        uint4 bn = make_uint4(0u, 0u, 0u, 0u);
        if (k0 + 1 < MAX_NT && (FULL_N || (k0 + 1) < wn)) {
            bn = *reinterpret_cast<const uint4*>(sb_c + 8 * (k0 + 1) * BROW);
        }
        if (FULL_N || k0 == 0 || k0 < wn) {
            mma_u8(acc[0][k0], a00, b0.x, b0.y);
            mma_u8(acc[1][k0], a10, b0.x, b0.y);
            mma_u8(acc[0][k0], a01, b0.z, b0.w);
            mma_u8(acc[1][k0], a11, b0.z, b0.w);
        }
        b0 = bn;
    }
}

// 4-warp 128x64 (TT=64) Direct & Split-K dense prefill/verify (<= 36 KiB SMEM, 0 spills sm_80/sm_86, 1.13x-1.72x faster at M=128).
template <class Dec>
FQ_DEV void gpre_dense_w3_4w64_body(const SegTab& segs, int nseg, int rows,
                                    int nsplits, int* __restrict__ sk_buf, unsigned* __restrict__ sk_cnt) {
    constexpr int BROW = 64, TT = 64, STAGES = 3;
    constexpr int W_BYTES = std::is_same_v<Dec, T8> ? 8192 : 6144;
    constexpr int B_BYTES = TT * BROW, STAGE = W_BYTES + B_BYTES;
    constexpr int WCH = Dec::WORDS / 4;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, wr = tid >> 5, g = lane >> 2, t = lane & 3;
    if (nseg <= 0 || rows <= 0 || nsplits <= 0) return;
    const int nblocks = segs.s[nseg - 1].b0 + segs.s[nseg - 1].n128 / 128;
    const int ntb = (rows + TT - 1) / TT;
    const int ntiles = nblocks * ntb;
    const int tile_id = int(blockIdx.x) / nsplits;
    if (tile_id >= ntiles) return;
    const int sp = int(blockIdx.x) - tile_id * nsplits;
    int gb, tb;
    if (nsplits == 1) {
        w3_raster_2d<8>(tile_id, nblocks, ntb, gb, tb);
    } else {
        gb = tile_id / ntb; tb = tile_id - gb * ntb;
    }
    const int si = seg_at_tab(segs, nseg, gb);
    const int blk = gb - segs.s[si].b0, tb0 = tb * TT, nth = min(TT, rows - tb0);
    const int nh_tot = segs.s[si].kt;
    const bool do_sk = (nsplits > 1) && (nh_tot >= 16);
    if (!do_sk && sp != 0) return;
    const int eff_sp = do_sk ? nsplits : 1;
    const int h0 = (sp * nh_tot) / eff_sp;
    const int h1 = ((sp + 1) * nh_tot) / eff_sp;
    const int nh = max(0, h1 - h0);
    const int wn = (nth + 7) >> 3;
    const uint4* wbase = reinterpret_cast<const uint4*>(segs.s[si].w) + size_t(blk) * nh_tot * WCH * 32;
    const int r0 = tid >> 2, c16 = tid & 3;
    const int* tok_in = segs.s[si].tok_in;
    const int ldx = segs.s[si].ldx;
    const uint8_t* xq = reinterpret_cast<const uint8_t*>(segs.s[si].xq) + 16 * c16;
    const int xr0 = r0 < nth ? (tok_in ? tok_in[tb0 + r0] : tb0 + r0) : 0;
    const int xr1 = (r0 + 32) < nth ? (tok_in ? tok_in[tb0 + r0 + 32] : tb0 + r0 + 32) : 0;
    const uint8_t* gsrc0 = xq + size_t(xr0) * ldx;
    const uint8_t* gsrc1 = xq + size_t(xr1) * ldx;
    const bool rv0 = (r0 < nth), rv1 = (r0 + 32 < nth);

    auto sW = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + W_BYTES; };
    auto stage = [&](int h_abs, int st) {
        w3_stage_w<Dec, 128>(wbase, h_abs, sW(st));
        uint8_t* b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h_abs, rv0 ? 16 : 0);
        cp_async16(b + 32 * BROW, gsrc1 + 64 * h_abs, rv1 ? 16 : 0);
    };
    int acc[2][8][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < 8; ++n) for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) { if (i < nh) stage(h0 + i, i); cp_async_commit(); }
    int st = 0;
    if (wn == 8) {
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            w3_cp_wait1();
            __syncthreads();
            const int nf = h + STAGES - 1, nxt = st == 0 ? 2 : st - 1;
            if (nf < nh) stage(h0 + nf, nxt);
            cp_async_commit();
            w3_mma_step_4w_v2<Dec, 8, BROW, true>(sW(st), wr, lane, sB(st) + g * BROW + 16 * t, 8, acc);
            st = st == 2 ? 0 : st + 1;
        }
    } else {
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            w3_cp_wait1();
            __syncthreads();
            const int nf = h + STAGES - 1, nxt = st == 0 ? 2 : st - 1;
            if (nf < nh) stage(h0 + nf, nxt);
            cp_async_commit();
            w3_mma_step_4w_v2<Dec, 8, BROW, false>(sW(st), wr, lane, sB(st) + g * BROW + 16 * t, wn, acc);
            st = st == 2 ? 0 : st + 1;
        }
    }
    cp_async_wait0();
    __syncthreads();

    const Seg s = segs.s[si];
    if (!do_sk) {
        const bool aligned16 = ((s.ldo & 7) == 0) && ((reinterpret_cast<uintptr_t>(s.out) & 15) == 0) && ((blk * 128 + 128) <= s.N);
        float2* sTok = reinterpret_cast<float2*>(sbase + 32768);
        if (tid < 64) {
            float2 tk = make_float2(0.0f, 0.0f);
            if (tid < nth) {
                const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
                tk = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
            }
            sTok[tid] = tk;
        }
        __syncthreads();
        if (s.bo <= 1 && aligned16) {
            const int r_base = blk * 128 + 16 * g + 4 * wr;
            const uint2 sv = epi_scales(s, r_base);
            const uint32_t sb = epi_signs(s, r_base);
            const float sc[4] = { h2f_bits(uint16_t(sv.x)), h2f_bits(uint16_t(sv.x >> 16)), h2f_bits(uint16_t(sv.y)), h2f_bits(uint16_t(sv.y >> 16)) };
            uint32_t* sBF = reinterpret_cast<uint32_t*>(smem);
            const int ucol0 = w3_bf_ucol(8 * g + 2 * wr), ucol1 = w3_bf_ucol(8 * g + 2 * wr + 1);
            auto pack2 = [&](int v0, int v1, float cx, float mg, int ri) -> uint32_t {
                float z0 = fneg_if(fmul(fsub(i2f(v0), cx), fmul(mg, sc[ri])), (sb >> ri) & 1u);
                float z1 = fneg_if(fmul(fsub(i2f(v1), cx), fmul(mg, sc[ri + 1])), (sb >> (ri + 1)) & 1u);
                return uint32_t(f2bf_bits(z0)) | (uint32_t(f2bf_bits(z1)) << 16);
            };
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int lt = 8 * n + 2 * t;
                if (lt < nth) {
                    const float2 tk0 = sTok[lt];
                    sBF[lt * 64 + ucol0] = pack2(acc[0][n][0], acc[0][n][2], tk0.x, tk0.y, 0);
                    sBF[lt * 64 + ucol1] = pack2(acc[1][n][0], acc[1][n][2], tk0.x, tk0.y, 2);
                    if (lt + 1 < nth) {
                        const float2 tk1 = sTok[lt + 1];
                        sBF[(lt + 1) * 64 + ucol0] = pack2(acc[0][n][1], acc[0][n][3], tk1.x, tk1.y, 0);
                        sBF[(lt + 1) * 64 + ucol1] = pack2(acc[1][n][1], acc[1][n][3], tk1.x, tk1.y, 2);
                    }
                }
            }
            __syncthreads();
            const int lt0 = tid >> 4, c4 = tid & 15, sc4 = c4 ^ (c4 >> 3), out_col = blk * 128 + 8 * c4;
#pragma unroll 4
            for (int it = 0; it < 8; ++it) {
                const int tok = lt0 + 8 * it;
                if (tok >= nth) break;
                const uint4 v = reinterpret_cast<const uint4*>(sBF + tok * 64)[sc4];
                st_cs4(reinterpret_cast<uint4*>(s.out + size_t(tb0 + tok) * s.ldo + out_col), v);
            }
            return;
        }
        if (s.bo > 1 && aligned16) {
            const int r_base = blk * 128 + 16 * g + 4 * wr;
            const uint2 sv = epi_scales(s, r_base);
            const float sc[4] = { h2f_bits(uint16_t(sv.x)), h2f_bits(uint16_t(sv.x >> 16)), h2f_bits(uint16_t(sv.y)), h2f_bits(uint16_t(sv.y >> 16)) };
            float4* sF4 = reinterpret_cast<float4*>(smem);
            auto swz4 = [](int row, int col4) -> int { return col4 ^ ((row & 7) << 1); };
            const int col4 = 4 * g + wr;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int odd = 0; odd < 2; ++odd) {
                    const int tok = 8 * n + 2 * t + odd;
                    if (tok < nth) {
                        const float2 tk = sTok[tok];
                        float z[4];
                        z[0] = fmul(fsub(i2f(acc[0][n][0 + odd]), tk.x), fmul(tk.y, sc[0]));
                        z[1] = fmul(fsub(i2f(acc[0][n][2 + odd]), tk.x), fmul(tk.y, sc[1]));
                        z[2] = fmul(fsub(i2f(acc[1][n][0 + odd]), tk.x), fmul(tk.y, sc[2]));
                        z[3] = fmul(fsub(i2f(acc[1][n][2 + odd]), tk.x), fmul(tk.y, sc[3]));
                        if (s.bo >= 2) { float a = z[0], b = z[1]; z[0] = fadd(a, b); z[1] = fsub(a, b); a = z[2]; b = z[3]; z[2] = fadd(a, b); z[3] = fsub(a, b); }
                        if (s.bo >= 4) { float a = z[0], b = z[2]; z[0] = fadd(a, b); z[2] = fsub(a, b); a = z[1]; b = z[3]; z[1] = fadd(a, b); z[3] = fsub(a, b); }
                        sF4[tok * 32 + swz4(tok, col4)] = make_float4(z[0], z[1], z[2], z[3]);
                    }
                }
            }
            __syncthreads();
            const int lt0 = tid >> 4, c4 = tid & 15, out_col = blk * 128 + 8 * c4;
            const uint32_t osb = s.osign ? ((s.osign[out_col >> 5] >> (out_col & 31)) & 0xFFu) : 0u;
#pragma unroll 4
            for (int it = 0; it < 8; ++it) {
                const int tok = lt0 + 8 * it;
                float z[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (tok < nth) {
                    const float4 f0 = sF4[tok * 32 + swz4(tok, 2 * c4)];
                    const float4 f1 = sF4[tok * 32 + swz4(tok, 2 * c4 + 1)];
                    z[0]=f0.x; z[1]=f0.y; z[2]=f0.z; z[3]=f0.w; z[4]=f1.x; z[5]=f1.y; z[6]=f1.z; z[7]=f1.w;
                    if (s.bo >= 8) {
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float a = z[q], b = z[q + 4];
                            z[q] = fadd(b, a);
                            z[q + 4] = fadd(a, fneg_if(b, 1u));
                        }
                    }
                }
#pragma unroll
                for (int dl = 1; dl < 16; dl <<= 1) {
                    if (8 * dl >= s.bo) break;
                    const uint32_t up = (c4 & dl) ? 1u : 0u;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float y = __shfl_xor_sync(0xffffffffu, z[q], dl);
                        z[q] = fadd(y, fneg_if(z[q], up));
                    }
                }
                if (tok < nth) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) z[q] = fneg_if(z[q], (osb >> q) & 1u);
                    const uint4 pk = make_uint4(
                        uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                        uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16),
                        uint32_t(f2bf_bits(z[4])) | (uint32_t(f2bf_bits(z[5])) << 16),
                        uint32_t(f2bf_bits(z[6])) | (uint32_t(f2bf_bits(z[7])) << 16));
                    st_cs4(reinterpret_cast<uint4*>(s.out + size_t(tb0 + tok) * s.ldo + out_col), pk);
                }
            }
            return;
        }
        int* sI = reinterpret_cast<int*>(smem);
        const int row0 = blk * 128 + 4 * lane;
        const uint2 sv = epi_scales(s, row0);
        const uint32_t sb = epi_signs(s, row0);
#pragma unroll
        for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < 8; ++n) for (int r = 0; r < 4; ++r) {
            const int R = mrow(2 * wr + dj, g, r >> 1), ltok = 8 * n + 2 * t + (r & 1);
            if (ltok < nth) sI[ltok * 132 + R] = acc[dj][n][r];
        }
        __syncthreads();
#pragma unroll 4
        for (int tt = 0; tt < 16; ++tt) {
            const int ltok = 16 * wr + tt;
            if (ltok >= nth) break;
            const int4 v = *reinterpret_cast<const int4*>(sI + ltok * 132 + 4 * lane);
            epi_a8_rows_sb_cs(s, tb0 + ltok, row0, sv, sb, sTok[ltok].x, sTok[ltok].y, lane, v);
        }
        return;
    }
    int* sI = reinterpret_cast<int*>(smem);
    int* tile_base = sk_buf + size_t(tile_id) * eff_sp * 8192;
    int* my_slice = tile_base + size_t(sp) * 8192;
#pragma unroll
    for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < 8; ++n) for (int r = 0; r < 4; ++r) {
        const int R = mrow(2 * wr + dj, g, r >> 1), ltok = 8 * n + 2 * t + (r & 1);
        if (ltok < nth) sI[ltok * 132 + R] = acc[dj][n][r];
    }
    __syncthreads();
#pragma unroll 4
    for (int tt = 0; tt < 16; ++tt) {
        const int ltok = 16 * wr + tt;
        if (ltok >= nth) break;
        const int4 v = *reinterpret_cast<const int4*>(sI + ltok * 132 + 4 * lane);
        st_cg4(my_slice + size_t(ltok) * 128 + 4 * lane, v);
    }
    __syncthreads();
    unsigned* sflag = reinterpret_cast<unsigned*>(sbase + 33792);
    if (tid == 0) *sflag = (arrive_acq_rel(sk_cnt + tile_id, 1u) + 1u == unsigned(eff_sp)) ? 1u : 0u;
    __syncthreads();
    if (*sflag) {
        const int row0 = blk * 128 + 4 * lane;
        const uint2 sv = epi_scales(s, row0);
        const uint32_t sb = epi_signs(s, row0);
        float2* sTok = reinterpret_cast<float2*>(sbase);
        if (tid < nth) {
            const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
            sTok[tid] = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
        }
        __syncthreads();
        for (int tg = 0; tg < 16; tg += 4) {
            int4 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = 16 * wr + tg + u;
                v[u] = tok < nth ? ld_cg4(tile_base + size_t(tok) * 128 + 4 * lane) : make_int4(0, 0, 0, 0);
            }
            for (int k = 1; k < eff_sp; ++k) {
                int4 p[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int tok = 16 * wr + tg + u;
                    p[u] = tok < nth ? ld_cg4(tile_base + size_t(k) * 8192 + size_t(tok) * 128 + 4 * lane) : make_int4(0, 0, 0, 0);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) { v[u].x += p[u].x; v[u].y += p[u].y; v[u].z += p[u].z; v[u].w += p[u].w; }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = 16 * wr + tg + u;
                if (tok < nth) {
                    const float2 tk = sTok[tok];
                    epi_a8_rows_sb_cs(s, tb0 + tok, row0, sv, sb, tk.x, tk.y, lane, v[u]);
                }
            }
        }
        if (tid == 0) sk_cnt[tile_id] = 0u;
    }
}

}  // namespace tf_fitq
#define TF_W3_DENSE_4W64(NAME, DEC) \
    extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w64_##NAME( \
        const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows, \
        int nsplits, int* sk_buf, unsigned* sk_cnt) { \
        tf_fitq::gpre_dense_w3_4w64_body<tf_fitq::DEC>(segs, nseg, rows, nsplits, sk_buf, sk_cnt); \
    }

TF_W3_DENSE_4W64(t2, SyAv4f4)
TF_W3_DENSE_4W64(t2p5, SyAvT2p5)
TF_W3_DENSE_4W64(t3, SyAvT3)
TF_W3_DENSE_4W64(t3p5, Fq10T3p5)
TF_W3_DENSE_4W64(t4, Fq10T4)
TF_W3_DENSE_4W64(t5, Fq10T5)
TF_W3_DENSE_4W64(t6, Fq10T6)
TF_W3_DENSE_4W64(plain8, T8)

namespace tf_fitq {

// 4-warp 128 x (8*MAX_NT) Direct & Split-K W3Slice kernel for M=2..32 (MAX_NT=2: 2..16, MAX_NT=4: 17..32).
// Dynamic SMEM: 3 * (W_BYTES + 8*MAX_NT*64) <= 30,720 B (0 spills, occ=3-4 on sm_80 & sm_86).
template <class Dec, int MAX_NT>
FQ_DEV void gpre_dense_w3_4w_dyn_body(
    const SegTab& segs, int nseg, int rows,
    int nsplits, int* __restrict__ sk_buf, unsigned* __restrict__ sk_cnt)
{
    constexpr int BROW = 64, TT = 8 * MAX_NT, STAGES = 3;
    constexpr int W_BYTES = std::is_same_v<Dec, T8> ? 8192 : 6144;
    constexpr int B_BYTES = TT * BROW, STAGE = W_BYTES + B_BYTES;
    constexpr int WCH = Dec::WORDS / 4;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    __shared__ unsigned sflag;
    const int tid = int(threadIdx.x), lane = tid & 31, wr = tid >> 5, g = lane >> 2, t = lane & 3;
    if (nseg <= 0 || rows <= 0 || nsplits <= 0) return;

    const int nblocks = segs.s[nseg - 1].b0 + segs.s[nseg - 1].n128 / 128;
    const int ntb = (rows + TT - 1) / TT;
    const int ntiles = nblocks * ntb;
    const int tile_id = int(blockIdx.x) / nsplits;
    if (tile_id >= ntiles) return;

    const int sp = int(blockIdx.x) - tile_id * nsplits;
    const int gb = tile_id / ntb, tb = tile_id - gb * ntb;
    const int si = seg_at_tab(segs, nseg, gb);
    const Seg s = segs.s[si];
    const int blk = gb - s.b0, tb0 = tb * TT, nth = min(TT, rows - tb0);
    const int nh_tot = s.kt;
    const bool do_sk = (nsplits > 1) && (nh_tot >= 8);
    if (!do_sk && sp != 0) return;

    const int eff_sp = do_sk ? nsplits : 1;
    const int h0 = (sp * nh_tot) / eff_sp;
    const int h1 = ((sp + 1) * nh_tot) / eff_sp;
    const int nh = max(0, h1 - h0);
    const int wn = (nth + 7) >> 3;

    const uint4* wbase = reinterpret_cast<const uint4*>(s.w) + size_t(blk) * nh_tot * WCH * 32;
    auto sW = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + W_BYTES; };

    const int r0 = tid >> 2, c16 = tid & 3;
    const uint8_t* xq_base = reinterpret_cast<const uint8_t*>(s.xq) + 16 * c16;
    const bool rv0 = (r0 < nth);
    const int xr0 = rv0 ? (s.tok_in ? s.tok_in[tb0 + r0] : tb0 + r0) : 0;
    const uint8_t* gsrc0 = xq_base + size_t(xr0) * s.ldx;

    auto stage = [&](int h_abs, int st) {
        w3_stage_w<Dec, 128>(wbase, h_abs, sW(st));
        if (r0 < TT) cp_async16(sB(st) + r0 * BROW + 16 * c16, gsrc0 + 64 * h_abs, rv0 ? 16 : 0);
    };

    int acc[2][8][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < MAX_NT; ++n) for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) { if (i < nh) stage(h0 + i, i); cp_async_commit(); }
    int st = 0;
    if (wn == MAX_NT) {
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            w3_cp_wait1();
            __syncthreads();
            const int nf = h + STAGES - 1, nxt = st == 0 ? 2 : st - 1;
            if (nf < nh) stage(h0 + nf, nxt);
            cp_async_commit();
            w3_mma_step_4w_v2<Dec, MAX_NT, BROW, true>(sW(st), wr, lane, sB(st) + g * BROW + 16 * t, MAX_NT, acc);
            st = st == 2 ? 0 : st + 1;
        }
    } else {
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            w3_cp_wait1();
            __syncthreads();
            const int nf = h + STAGES - 1, nxt = st == 0 ? 2 : st - 1;
            if (nf < nh) stage(h0 + nf, nxt);
            cp_async_commit();
            w3_mma_step_4w_v2<Dec, MAX_NT, BROW, false>(sW(st), wr, lane, sB(st) + g * BROW + 16 * t, wn, acc);
            st = st == 2 ? 0 : st + 1;
        }
    }
    cp_async_wait0();
    __syncthreads();

    int* sI = reinterpret_cast<int*>(smem);
    if (!do_sk) {
        float2* sTok = reinterpret_cast<float2*>(sbase + TT * 132 * 4);
        if (tid < nth) {
            const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
            sTok[tid] = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
        }
#pragma unroll
        for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < MAX_NT; ++n) for (int r = 0; r < 4; ++r) {
            const int R = mrow(2 * wr + dj, g, r >> 1), ltok = 8 * n + 2 * t + (r & 1);
            if (ltok < nth) sI[ltok * 132 + R] = acc[dj][n][r];
        }
        __syncthreads();
        const int row0 = blk * 128 + 4 * lane;
        const uint2 sv = epi_scales(s, row0);
        const uint32_t sb = epi_signs(s, row0);
        for (int ltok = wr; ltok < nth; ltok += 4) {
            const int4 v = *reinterpret_cast<const int4*>(sI + ltok * 132 + 4 * lane);
            epi_a8_rows_sb_cs(s, tb0 + ltok, row0, sv, sb, sTok[ltok].x, sTok[ltok].y, lane, v);
        }
    } else {
        constexpr int SLICE_INTS = TT * 128;
        int* tile_base = sk_buf + size_t(tile_id) * eff_sp * SLICE_INTS;
        int* my_slice = tile_base + size_t(sp) * SLICE_INTS;
#pragma unroll
        for (int dj = 0; dj < 2; ++dj) for (int n = 0; n < MAX_NT; ++n) for (int r = 0; r < 4; ++r) {
            const int R = mrow(2 * wr + dj, g, r >> 1), ltok = 8 * n + 2 * t + (r & 1);
            if (ltok < nth) sI[ltok * 132 + R] = acc[dj][n][r];
        }
        __syncthreads();
        for (int ltok = wr; ltok < nth; ltok += 4) {
            const int4 v = *reinterpret_cast<const int4*>(sI + ltok * 132 + 4 * lane);
            st_cg4(my_slice + size_t(ltok) * 128 + 4 * lane, v);
        }
        __syncthreads();
        if (tid == 0) sflag = (arrive_acq_rel(sk_cnt + tile_id, 1u) + 1u == unsigned(eff_sp)) ? 1u : 0u;
        __syncthreads();
        if (sflag) {
            const int row0 = blk * 128 + 4 * lane;
            const uint2 sv = epi_scales(s, row0);
            const uint32_t sb = epi_signs(s, row0);
            float2* sTok = reinterpret_cast<float2*>(sbase);
            if (tid < nth) {
                const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
                sTok[tid] = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
            }
            __syncthreads();
            for (int tok = wr; tok < nth; tok += 4) {
                int4 v = ld_cg4(tile_base + size_t(tok) * 128 + 4 * lane);
                for (int k = 1; k < eff_sp; ++k) {
                    const int4 p = ld_cg4(tile_base + size_t(k) * SLICE_INTS + size_t(tok) * 128 + 4 * lane);
                    v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
                }
                epi_a8_rows_sb_cs(s, tb0 + tok, row0, sv, sb, sTok[tok].x, sTok[tok].y, lane, v);
            }
            if (tid == 0) sk_cnt[tile_id] = 0u;
        }
    }
}

}  // namespace tf_fitq

extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w16_t5(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::Fq10T5, 2>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w16_t6(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::Fq10T6, 2>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w32_t5(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::Fq10T5, 4>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w32_t6(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::Fq10T6, 4>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_fitq_pre_w3_4w32_plain8(
    const __grid_constant__ tf_fitq::SegTab segs, int nseg, int rows,
    int nsplits, int* sk_buf, unsigned* sk_cnt) {
    tf_fitq::gpre_dense_w3_4w_dyn_body<tf_fitq::T8, 4>(segs, nseg, rows, nsplits, sk_buf, sk_cnt);
}
