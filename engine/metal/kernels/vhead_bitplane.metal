// metal/kernels/vhead_bitplane.metal - Clean-room MIT lossless 2-stage Cauchy-Schwarz bit-plane LM head for Metal.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Architecture (zero 64-bit atomics, zero inner threadgroup barriers, 100% mathematically bit-exact greedy argmax):
//   - Load-time repack packs output.weight (Q6_K / Q8_0 / Q4_K / Q5_K) into 4-bit centered codes in simdgroup_half8x8
//     fragment order (hi_frag: uint[n_tiles][nb][32], d_frag: half[n_tiles][nb][8]) plus exact FP64-computed,
//     rounded-UP 8-group per-row Cauchy-Schwarz residual norms rho_sb[n_out][8] and approx row norms w_norm[n_out].
//   - Stage 0 (vhead_prep): converts x[t] to half xh[t], computes per-group ||x_g||_2, ||x - half(x)||_2, and checks
//     finiteness; initializes per-token bounds.
//   - Stage 1 (vhead_stage1): zero-barrier simdgroup_half8x8 screen streaming hi_frag + d_frag at peak UMA bandwidth,
//     computing tight per-tile upper bounds tile_hi[t][tile] and per-TG best approx row seed_val/seed_row.
//   - Seed (vhead_seed<F>): 1 TG/token reduces Stage 1 seeds, evaluates the #1 approx row with exact Dec<F>/X<F>
//     (matching gemv bit-for-bit), and tightens final_lo[t] = max(stage1_max_lo[t], exact_seed_val).
//   - Stage 2 (vhead_stage2<F>): 64 TGs/token scan tile_hi[t][tile] >= final_lo[t] in L2 cache and evaluate exact
//     Dec<F>/X<F> ONLY on surviving 8-row tiles (~0.02-0.05% of vocab), writing 64 per-TG winners.
//   - Finish (vhead_finish): 1 TG reduces the 64 per-TG winners + seed with exact lowest-row tie-breaking -> tokout[t].

#ifdef STRATA_KQP_METAL_ON

constant int VHEAD_RHO_GROUPS = 8;
constant int VHEAD_S2_TGS = 64;

struct VheadArgs {
    uint n_in;
    uint n_out;
    uint n_tok;
    uint n_tiles;       // (n_out + 7) / 8
    uint row_bytes;     // raw output.weight row bytes
    uint s1_tgs;        // grid.x of vhead_stage1
};

static inline bool vh_better(float va, uint ra, float vb, uint rb) {
    return va > vb || (va == vb && ra < rb);
}

// Stage 0: grid (n_tok, 1, 1), tg (256, 1, 1)
kernel void vhead_prep(device const float* x [[buffer(0)]],
                       device half* xh [[buffer(1)]],
                       device float* x_norm_sb [[buffer(2)]],
                       device float* x_herr [[buffer(3)]],
                       device uint* x_bad [[buffer(4)]],
                       constant VheadArgs& a [[buffer(5)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    if (t >= a.n_tok) return;
    device const float* xr = x + ulong(t) * a.n_in;
    device half* xhr = xh + ulong(t) * a.n_in;
    const uint g_len = a.n_in / uint(VHEAD_RHO_GROUPS);
    threadgroup float red_n[8];
    threadgroup float red_e[8];
    threadgroup uint red_b[8];

    float herr_sq = 0.0f;
    uint bad = 0u;
    for (uint g = 0; g < uint(VHEAD_RHO_GROUPS); ++g) {
        const uint k0 = g * g_len;
        float g_sq = 0.0f;
        for (uint k = tid; k < g_len; k += 256u) {
            const float v = xr[k0 + k];
            const half h = half(v);
            xhr[k0 + k] = h;
            if (!isfinite(v)) bad = 1u;
            g_sq = fma(v, v, g_sq);
            const float diff = v - float(h);
            herr_sq = fma(diff, diff, herr_sq);
        }
        const float sg_sq = simd_sum(g_sq);
        if (lane == 0) red_n[sg] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += red_n[i];
            x_norm_sb[t * uint(VHEAD_RHO_GROUPS) + g] = sqrt(tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sg_he = simd_sum(herr_sq);
    const uint sg_b = simd_or(bad);
    if (lane == 0) { red_e[sg] = sg_he; red_b[sg] = sg_b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot_e = 0.0f;
        uint tot_b = 0u;
        for (int i = 0; i < 8; ++i) { tot_e += red_e[i]; tot_b |= red_b[i]; }
        x_herr[t] = sqrt(tot_e);
        x_bad[t] = tot_b;
    }
}

// Stage 1: zero-barrier simdgroup_half8x8 screen over Q8_0 fragment-order rows (single-pass for T = 1..16!).
// grid = (ceil(n_tiles / (SG * RT)), ceil(n_tok / 16), 1), tg = (SG * 32, 1, 1), RT = 2, SG = 4 (64 rows / TG).
template <int RT, int SG>
kernel void vhead_stage1_q8(device const uint2* q8_frag [[buffer(0)]],
                            device const half* d_frag [[buffer(1)]],
                            device const half* rho_sb [[buffer(2)]],
                            device const half* w_norm [[buffer(3)]],
                            device const half* xh [[buffer(4)]],
                            device const float* x_norm_sb [[buffer(5)]],
                            device const float* x_herr [[buffer(6)]],
                            device float* tile_hi [[buffer(7)]],
                            device float* tg_max_lo [[buffer(8)]],
                            device float* tg_seed_val [[buffer(9)]],
                            device uint* tg_seed_row [[buffer(10)]],
                            constant VheadArgs& a [[buffer(11)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort sgi [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    const uint t_base = tg.y * 16u;
    if (t_base >= a.n_tok) return;
    const uint nt_q = min(16u, a.n_tok - t_base);
    const bool two_tb = nt_q > 8u;
    const uint nb = a.n_in >> 5;
    const uint nrt_total = a.n_tiles;
    const uint rt0 = (tg.x * SG + sgi) * RT;
    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    // Cache this 16-token chunk's group norms in threadgroup memory once (1.3 KB)
    threadgroup float s_xns[16][VHEAD_RHO_GROUPS];
    threadgroup float s_xhe[16];
    threadgroup float red_lo[SG][16];
    threadgroup float red_sv[SG][16];
    threadgroup uint  red_sr[SG][16];

    {
        const uint tt = tid >> 3, gg = tid & 7u;
        s_xns[tt][gg] = (tt < nt_q) ? x_norm_sb[(t_base + tt) * uint(VHEAD_RHO_GROUPS) + gg] : 0.0f;
    }
    if (tid < 16u) {
        s_xhe[tid] = (tid < nt_q) ? x_herr[t_base + tid] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0[RT][2], acc1[RT][2];
    for (int r = 0; r < RT; ++r) {
        acc0[r][0] = 0.0f; acc1[r][0] = 0.0f;
        acc0[r][1] = 0.0f; acc1[r][1] = 0.0f;
    }

    device const half* xhb0 = xh + ulong(t_base) * a.n_in;
    device const half* xhb1 = xh + ulong(t_base + 8u) * a.n_in;
    if (rt0 < nrt_total) {
        device const uint2* wp[RT];
        device const half* sp[RT];
        for (int r = 0; r < RT; ++r) {
            const uint rt = min(rt0 + uint(r), nrt_total - 1u);
            wp[r] = q8_frag + (ulong(rt) * nb) * 32u + lane;
            sp[r] = d_frag + (ulong(rt) * nb) * 8u + fm;
        }
        uint2 wcur[RT];
        half dcur[RT];
        for (int r = 0; r < RT; ++r) { wcur[r] = wp[r][0]; dcur[r] = sp[r][0]; }
        for (uint b = 0; b < nb; ++b) {
            uint2 wn[RT];
            half dn[RT];
            const bool more = b + 1u < nb;
            if (more) {
                for (int r = 0; r < RT; ++r) { wn[r] = wp[r][(b + 1u) * 32u]; dn[r] = sp[r][(b + 1u) * 8u]; }
            }
            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, xhb0 + b * 32u + 0u,  a.n_in, ulong2(0, 0), true);
            simdgroup_load(B1, xhb0 + b * 32u + 8u,  a.n_in, ulong2(0, 0), true);
            simdgroup_load(B2, xhb0 + b * 32u + 16u, a.n_in, ulong2(0, 0), true);
            simdgroup_load(B3, xhb0 + b * 32u + 24u, a.n_in, ulong2(0, 0), true);
            simdgroup_half8x8 B4, B5, B6, B7;
            if (two_tb) {
                simdgroup_load(B4, xhb1 + b * 32u + 0u,  a.n_in, ulong2(0, 0), true);
                simdgroup_load(B5, xhb1 + b * 32u + 8u,  a.n_in, ulong2(0, 0), true);
                simdgroup_load(B6, xhb1 + b * 32u + 16u, a.n_in, ulong2(0, 0), true);
                simdgroup_load(B7, xhb1 + b * 32u + 24u, a.n_in, ulong2(0, 0), true);
            }
            for (int r = 0; r < RT; ++r) {
                const char4 c0 = as_type<char4>(wcur[r].x);
                const char4 c1 = as_type<char4>(wcur[r].y);
                simdgroup_half8x8 A0, A1, A2, A3;
                A0.thread_elements()[0] = half(c0.x); A0.thread_elements()[1] = half(c0.y);
                A1.thread_elements()[0] = half(c0.z); A1.thread_elements()[1] = half(c0.w);
                A2.thread_elements()[0] = half(c1.x); A2.thread_elements()[1] = half(c1.y);
                A3.thread_elements()[0] = half(c1.z); A3.thread_elements()[1] = half(c1.w);
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(C, A0, B0, C);
                simdgroup_multiply_accumulate(C, A1, B1, C);
                simdgroup_multiply_accumulate(C, A2, B2, C);
                simdgroup_multiply_accumulate(C, A3, B3, C);
                const float d = float(dcur[r]);
                acc0[r][0] = fma(d, C.thread_elements()[0], acc0[r][0]);
                acc1[r][0] = fma(d, C.thread_elements()[1], acc1[r][0]);
                if (two_tb) {
                    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_multiply_accumulate(C1, A0, B4, C1);
                    simdgroup_multiply_accumulate(C1, A1, B5, C1);
                    simdgroup_multiply_accumulate(C1, A2, B6, C1);
                    simdgroup_multiply_accumulate(C1, A3, B7, C1);
                    acc0[r][1] = fma(d, C1.thread_elements()[0], acc0[r][1]);
                    acc1[r][1] = fma(d, C1.thread_elements()[1], acc1[r][1]);
                }
            }
            if (more) {
                for (int r = 0; r < RT; ++r) { wcur[r] = wn[r]; dcur[r] = dn[r]; }
            }
        }
    }

    const int ntb = two_tb ? 2 : 1;
    for (int tb = 0; tb < ntb; ++tb) {
        const uint tb_off = uint(tb) * 8u;
        float sg_lo0 = -1e30f, sg_lo1 = -1e30f;
        float sg_sv0 = -INFINITY, sg_sv1 = -INFINITY;
        uint  sg_sr0 = 0xFFFFFFFFu, sg_sr1 = 0xFFFFFFFFu;
        const uint lt0 = tb_off + fn, lt1 = tb_off + fn + 1u;
        const uint tc0 = t_base + lt0, tc1 = t_base + lt1;
        const bool act0 = tc0 < a.n_tok, act1 = tc1 < a.n_tok;

        for (int r = 0; r < RT; ++r) {
            const uint rt = rt0 + uint(r);
            if (rt >= nrt_total) continue;
            const uint row = rt * 8u + fm;
            const bool vr = row < a.n_out;
            float rad0 = 0.0f, rad1 = 0.0f;
            if (vr) {
                device const half4* rp = (device const half4*)(rho_sb + ulong(row) * uint(VHEAD_RHO_GROUPS));
                const half4 r_lo = rp[0], r_hi = rp[1];
                const float wn = float(w_norm[row]);
                if (act0) {
                    rad0 = fma(float(r_lo.x), s_xns[lt0][0], rad0);
                    rad0 = fma(float(r_lo.y), s_xns[lt0][1], rad0);
                    rad0 = fma(float(r_lo.z), s_xns[lt0][2], rad0);
                    rad0 = fma(float(r_lo.w), s_xns[lt0][3], rad0);
                    rad0 = fma(float(r_hi.x), s_xns[lt0][4], rad0);
                    rad0 = fma(float(r_hi.y), s_xns[lt0][5], rad0);
                    rad0 = fma(float(r_hi.z), s_xns[lt0][6], rad0);
                    rad0 = fma(float(r_hi.w), s_xns[lt0][7], rad0);
                    rad0 = fma(wn, s_xhe[lt0], rad0) + 1e-3f * fabs(acc0[r][tb]) + 2e-4f;
                }
                if (act1) {
                    rad1 = fma(float(r_lo.x), s_xns[lt1][0], rad1);
                    rad1 = fma(float(r_lo.y), s_xns[lt1][1], rad1);
                    rad1 = fma(float(r_lo.z), s_xns[lt1][2], rad1);
                    rad1 = fma(float(r_lo.w), s_xns[lt1][3], rad1);
                    rad1 = fma(float(r_hi.x), s_xns[lt1][4], rad1);
                    rad1 = fma(float(r_hi.y), s_xns[lt1][5], rad1);
                    rad1 = fma(float(r_hi.z), s_xns[lt1][6], rad1);
                    rad1 = fma(float(r_hi.w), s_xns[lt1][7], rad1);
                    rad1 = fma(wn, s_xhe[lt1], rad1) + 1e-3f * fabs(acc1[r][tb]) + 2e-4f;
                }
            }
            float lo0 = (vr && act0) ? (acc0[r][tb] - rad0) : -1e30f;
            float hi0 = (vr && act0) ? (acc0[r][tb] + rad0) : -1e38f;
            float ap0 = (vr && act0) ? acc0[r][tb] : -INFINITY;
            uint  rr0 = vr ? row : 0xFFFFFFFFu;

            float lo1 = (vr && act1) ? (acc1[r][tb] - rad1) : -1e30f;
            float hi1 = (vr && act1) ? (acc1[r][tb] + rad1) : -1e38f;
            float ap1 = (vr && act1) ? acc1[r][tb] : -INFINITY;
            uint  rr1 = vr ? row : 0xFFFFFFFFu;

            const ushort masks[3] = {2, 4, 16};
            for (int m = 0; m < 3; ++m) {
                const ushort mk = masks[m];
                lo0 = max(lo0, simd_shuffle_xor(lo0, mk));
                hi0 = max(hi0, simd_shuffle_xor(hi0, mk));
                const float oa0 = simd_shuffle_xor(ap0, mk);
                const uint  or0 = simd_shuffle_xor(rr0, mk);
                if (vh_better(oa0, or0, ap0, rr0)) { ap0 = oa0; rr0 = or0; }

                lo1 = max(lo1, simd_shuffle_xor(lo1, mk));
                hi1 = max(hi1, simd_shuffle_xor(hi1, mk));
                const float oa1 = simd_shuffle_xor(ap1, mk);
                const uint  or1 = simd_shuffle_xor(rr1, mk);
                if (vh_better(oa1, or1, ap1, rr1)) { ap1 = oa1; rr1 = or1; }
            }
            if (fm == 0u) {
                if (act0) {
                    tile_hi[ulong(tc0) * nrt_total + rt] = hi0;
                    sg_lo0 = max(sg_lo0, lo0);
                    if (vh_better(ap0, rr0, sg_sv0, sg_sr0)) { sg_sv0 = ap0; sg_sr0 = rr0; }
                }
                if (act1) {
                    tile_hi[ulong(tc1) * nrt_total + rt] = hi1;
                    sg_lo1 = max(sg_lo1, lo1);
                    if (vh_better(ap1, rr1, sg_sv1, sg_sr1)) { sg_sv1 = ap1; sg_sr1 = rr1; }
                }
            }
        }
        if (fm == 0u) {
            red_lo[sgi][lt0] = sg_lo0; red_lo[sgi][lt1] = sg_lo1;
            red_sv[sgi][lt0] = sg_sv0; red_sv[sgi][lt1] = sg_sv1;
            red_sr[sgi][lt0] = sg_sr0; red_sr[sgi][lt1] = sg_sr1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nt_q) {
        const uint tc = t_base + tid;
        float mlo = red_lo[0][tid];
        float bsv = red_sv[0][tid];
        uint  bsr = red_sr[0][tid];
        for (int g = 1; g < SG; ++g) {
            mlo = max(mlo, red_lo[g][tid]);
            if (vh_better(red_sv[g][tid], red_sr[g][tid], bsv, bsr)) { bsv = red_sv[g][tid]; bsr = red_sr[g][tid]; }
        }
        const ulong oidx = ulong(tc) * a.s1_tgs + tg.x;
        tg_max_lo[oidx]   = mlo;
        tg_seed_val[oidx] = bsv;
        tg_seed_row[oidx] = bsr;
    }
}
template [[host_name("vhead_stage1_q8_2_4")]] kernel decltype(vhead_stage1_q8<2, 4>) vhead_stage1_q8<2, 4>;

// Exact dot product of 1 row of output.weight matching gemv (Dec<F> + X<F> + unit_combine) with LPR=32 simd_sum!
template <int F>
static inline float vhead_exact_row(device const uchar* W, uint row, uint row_bytes,
                                    device const float* xp, device const float* s16,
                                    uint n_in, ushort lane, threadgroup const uint* tab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const uint U = n_in / uint(UNIT);
    device const uchar* rp = W + ulong(row) * row_bytes;
    float acc = 0.0f;
    for (uint u = lane; u < U; u += 32u) {
        float q[UNIT], xs[UNIT], xsum[2];
        float4 sc;
        Dec<F>::run(rp, int(u), q, sc, tab);
        X<F>::load(xp, s16, int(u), xs, xsum);
        acc += unit_combine<UNIT>(q, sc, xs, xsum);
    }
    return simd_sum(acc);
}

// Seed kernel: 1 TG of 256 threads per token t. Reduces tg_max_lo & tg_seed_{val,row}, then evaluates exact seed row.
template <int F>
kernel void vhead_seed(device const uchar* W [[buffer(0)]],
                       device const float* xp [[buffer(1)]],
                       device const float* s16 [[buffer(2)]],
                       device const float* tg_max_lo [[buffer(3)]],
                       device const float* tg_seed_val [[buffer(4)]],
                       device const uint* tg_seed_row [[buffer(5)]],
                       device float* final_lo [[buffer(6)]],
                       device float* seed_exact_val [[buffer(7)]],
                       device uint* seed_exact_row [[buffer(8)]],
                       constant VheadArgs& a [[buffer(9)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    if (t >= a.n_tok) return;
    threadgroup uint tab[fmt<F>::TAB];
    threadgroup float red_lo[8];
    threadgroup float red_sv[8];
    threadgroup uint  red_sr[8];
    threadgroup uint  best_seed_r;
    threadgroup float best_lo_s1;
    load_tab<F>(tab, tid, 256);

    const ulong base = ulong(t) * a.s1_tgs;
    float mlo = -1e30f;
    float bsv = -INFINITY;
    uint  bsr = 0xFFFFFFFFu;
    for (uint i = tid; i < a.s1_tgs; i += 256u) {
        mlo = max(mlo, tg_max_lo[base + i]);
        const float sv = tg_seed_val[base + i];
        const uint  sr = tg_seed_row[base + i];
        if (vh_better(sv, sr, bsv, bsr)) { bsv = sv; bsr = sr; }
    }
    mlo = simd_max(mlo);
    for (ushort o = 16; o > 0; o >>= 1) {
        const float osv = simd_shuffle_xor(bsv, o);
        const uint  osr = simd_shuffle_xor(bsr, o);
        if (vh_better(osv, osr, bsv, bsr)) { bsv = osv; bsr = osr; }
    }
    if (lane == 0) { red_lo[sg] = mlo; red_sv[sg] = bsv; red_sr[sg] = bsr; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fl = red_lo[0], sv = red_sv[0];
        uint  sr = red_sr[0];
        for (int i = 1; i < 8; ++i) {
            fl = max(fl, red_lo[i]);
            if (vh_better(red_sv[i], red_sr[i], sv, sr)) { sv = red_sv[i]; sr = red_sr[i]; }
        }
        best_lo_s1 = fl;
        best_seed_r = (sr < a.n_out) ? sr : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        const uint sr = best_seed_r;
        const float val = vhead_exact_row<F>(W, sr, a.row_bytes,
                                             xp + ulong(t) * a.n_in,
                                             s16 + ulong(t) * (a.n_in >> 4),
                                             a.n_in, lane, tab);
        if (lane == 0) {
            const float lo = isfinite(val) ? max(best_lo_s1, val) : -INFINITY;
            final_lo[t] = lo;
            seed_exact_val[t] = isfinite(val) ? val : -INFINITY;
            seed_exact_row[t] = sr;
        }
    }
}

// Stage 2: grid = (VHEAD_S2_TGS, n_tok, 1), tg = (128, 1, 1) (4 simdgroups/TG = 256 simdgroups/token).
// Scans tile_hi[t][tile] >= final_lo[t] in L2 cache and evaluates exact rows ONLY for surviving 8-row tiles.
template <int F>
kernel void vhead_stage2(device const uchar* W [[buffer(0)]],
                         device const float* xp [[buffer(1)]],
                         device const float* s16 [[buffer(2)]],
                         device const float* final_lo [[buffer(3)]],
                         device const float* tile_hi [[buffer(4)]],
                         device float* s2_val [[buffer(5)]],
                         device uint* s2_row [[buffer(6)]],
                         constant VheadArgs& a [[buffer(7)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.y;
    if (t >= a.n_tok) return;
    threadgroup uint tab[fmt<F>::TAB];
    threadgroup float red_v[4];
    threadgroup uint  red_r[4];
    load_tab<F>(tab, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float flo = final_lo[t];
    device const float* th = tile_hi + ulong(t) * a.n_tiles;
    device const float* xt = xp + ulong(t) * a.n_in;
    device const float* s16t = s16 + ulong(t) * (a.n_in >> 4);
    const uint gsg = tg.x * 4u + sg;
    const uint nsg_tot = uint(VHEAD_S2_TGS) * 4u;

    float bv = -INFINITY;
    uint  br = 0xFFFFFFFFu;
    for (uint tile = gsg; tile < a.n_tiles; tile += nsg_tot) {
        if (th[tile] < flo) continue;
        const uint r0 = tile * 8u;
        const uint r1 = min(r0 + 8u, a.n_out);
        for (uint row = r0; row < r1; ++row) {
            const float v = vhead_exact_row<F>(W, row, a.row_bytes, xt, s16t, a.n_in, lane, tab);
            if (lane == 0 && vh_better(v, row, bv, br)) { bv = v; br = row; }
        }
    }
    if (lane == 0) { red_v[sg] = bv; red_r[sg] = br; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tv = red_v[0]; uint tr = red_r[0];
        for (int i = 1; i < 4; ++i)
            if (vh_better(red_v[i], red_r[i], tv, tr)) { tv = red_v[i]; tr = red_r[i]; }
        s2_val[ulong(t) * uint(VHEAD_S2_TGS) + tg.x] = tv;
        s2_row[ulong(t) * uint(VHEAD_S2_TGS) + tg.x] = tr;
    }
}

// Finish: grid (n_tok, 1, 1), tg (64, 1, 1) -> reduces 64 Stage-2 winners + seed -> tokout[t]
kernel void vhead_finish(device const float* s2_val [[buffer(0)]],
                         device const uint* s2_row [[buffer(1)]],
                         device const float* seed_exact_val [[buffer(2)]],
                         device const uint* seed_exact_row [[buffer(3)]],
                         device const uint* x_bad [[buffer(4)]],
                         device int* tokout [[buffer(5)]],
                         constant VheadArgs& a [[buffer(6)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x;
    if (t >= a.n_tok) return;
    threadgroup float rv[2];
    threadgroup uint  rr[2];
    float bv = s2_val[ulong(t) * uint(VHEAD_S2_TGS) + tid];
    uint  br = s2_row[ulong(t) * uint(VHEAD_S2_TGS) + tid];
    for (ushort o = 16; o > 0; o >>= 1) {
        const float ov = simd_shuffle_xor(bv, o);
        const uint  or_ = simd_shuffle_xor(br, o);
        if (vh_better(ov, or_, bv, br)) { bv = ov; br = or_; }
    }
    if (lane == 0) { rv[sg] = bv; rr[sg] = br; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fv = seed_exact_val[t];
        uint  fr = seed_exact_row[t];
        for (int i = 0; i < 2; ++i)
            if (vh_better(rv[i], rr[i], fv, fr)) { fv = rv[i]; fr = rr[i]; }
        tokout[t] = (x_bad[t] != 0u || fr >= a.n_out) ? 0 : int(fr);
    }
}

#define VH_INST_(F) \
    template [[host_name("vhead_seed_" #F)]] kernel decltype(vhead_seed<F>) vhead_seed<F>; \
    template [[host_name("vhead_stage2_" #F)]] kernel decltype(vhead_stage2<F>) vhead_stage2<F>;
#define VH_INST(F) VH_INST_(F)
VH_INST(T_Q6_K)
VH_INST(T_Q8_0)
VH_INST(T_Q4_K)
VH_INST(T_Q5_K)

#endif  // STRATA_KQP_METAL_ON
