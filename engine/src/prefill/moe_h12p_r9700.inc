// engine/src/prefill/moe_h12p_r9700.inc
// Included inside moe_fused_iq.cu (inside anonymous namespace, under #if defined(__HIPCC__)).
// RDNA 4 (gfx1201, Radeon AI PRO R9700, STRATA_R9700_Q4=1) 128-token-pair FP16 WMMA fused MoE kernels:
//   1. native_h12p_bk32_kernel<WT, GU, D16>: Phase 9 2-CTA/CU kernel:
//      - W64=true (IQ3_S, IQ3_XXS, IQ1_M, IQ2_XXS, IQ2_XS, K-quants): wt[128][64] (16 KiB) + bt[128][32] (8 KiB)
//        <= 32,260 B LDS -> 2 CTAs/CU, ONLY 3 barriers per 64-K stage, ZERO hw[16] register buffer,
//        prefetched h=1 bt loads, branchless n_nt==4 fast path!
//      - W64=false (IQ2_S): wt[128][32] + bt[128][32] <= 30,224 B LDS -> STILL 2 CTAs/CU!
//   2. native_h12p_kernel<WT, GU, D16>: 1-CTA/CU BK=64 fallback (STRATA_R9700_Q4_PF_H12P_BK32=0).

typedef _Float16 nh12_h8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ nh_f8 nh12_wmma(nh12_h8 a, nh12_h8 b, nh_f8 c) {
#if STRATA_NAT_W12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ nh12_h8 nh12_ld(const _Float16* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    return __builtin_bit_cast(nh12_h8, v);
}

// ---- 1. RDNA 4 Phase 9 2-CTA/CU 128x128 FP16 WMMA fused MoE kernel ----
template <int WT, bool GU, bool D16 = false, bool EXACT_UNPACK = false>
__global__ void __launch_bounds__(NW_THREADS)
native_h12p_bk32_kernel(const Batch b, const NativeGeom geo, const Tables tb, const _Float16* __restrict__ act,
                        const int32_t* __restrict__ src, _Float16* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_W12
    constexpr bool W64 = (grid_bytes(WT) <= 4096);  // true for IQ3_S/IQ3_XXS/IQ1_M/IQ2_XXS/IQ2_XS/K-quants (<= 32,260 B -> 2 CTAs/CU!)
    constexpr int WT_LD = W64 ? 64 : 32;
    constexpr int BT_LD = 32;
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int TP = 2 * kTileRows;
    constexpr int NTH = NW_THREADS;
    __shared__ __align__(32) _Float16 wt[NW_ROWS][WT_LD];
    __shared__ __align__(32) _Float16 bt[TP][BT_LD];
    constexpr bool HG = !EXACT_UNPACK && STRATA_NH_HGRID && grid_bytes(WT) > 0 && grid_bytes(WT) <= 2048;
    __shared__ __align__(16) uint8_t sgrid[HG ? 2 * GB : GB];
    constexpr bool SS = HG && sign_entries(WT) == 256;
    constexpr int SGN = SS ? 8 : (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[TP];
    __shared__ int spp[kMaxBatch + 1];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        if constexpr (HG) {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) {
                const uint32_t g = gs[i];
                const nh_h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
                const nh_h2 hi2 = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
                ((uint2*) sgrid)[i] = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi2));
            }
        } else {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) ((uint32_t*) sgrid)[i] = gs[i];
        }
    }
    if constexpr (SGN > 1) {
        if constexpr (SS) {
            uint2* t = reinterpret_cast<uint2*>(ssign);
            for (int i = tid; i < 16; i += NTH)
                t[i] = make_uint2((i & 1) * 0x8000u | ((i >> 1) & 1) * 0x80000000u,
                                  ((i >> 2) & 1) * 0x8000u | ((i >> 3) & 1) * 0x80000000u);
        } else if constexpr (HG) {
            for (int i = tid; i < SGN; i += NTH) {
                uint32_t bb = (uint32_t) i;
                if (SGN == 128) bb ^= (__popc(bb) & 1) << 7;
                uint32_t m[4];
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    m[p] = ((bb >> (2 * p)) & 1) * 0x8000u | ((bb >> (2 * p + 1)) & 1) * 0x80000000u;
                ssign[i] = make_uint4(m[0], m[1], m[2], m[3]);
            }
        } else {
            for (int i = tid; i < SGN; i += NTH) ssign[i] = sign_entry(i, SGN == 128);
        }
    }
    const int ne = b.e1 - b.e0;
    if (tid < ne) spp[tid + 1] = (tb.ts[b.e0 + tid + 1] - tb.ts[b.e0 + tid] + 1) >> 1;
    nw_barrier();
    if (tid == 0) {
        spp[0] = 0;
        for (int i = 1; i <= ne; ++i) spp[i] += spp[i - 1];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    nw_barrier();

    const int ur = tid >> 1, uj = tid & 1;
    const int ur_bt_swz = (ur >> 1) & 3;
    const int l16_bt_swz = (l16 >> 1) & 3;
    const int ur_wt_swz = W64 ? (ur & 7) : ((ur >> 1) & 3);
    const int l16_wt_swz = W64 ? (l16 & 7) : ((l16 >> 1) & 3);
    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int nwork = spp[ne] * NFB;
    constexpr bool KQD256 = !GU && (WT == T_Q2_K || WT == T_Q3_K || WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K || WT == T_IQ4_XS || WT == T_IQ1_M || iq_down_format(WT)) && (D_ROWS_K % 256 == 0);
    constexpr bool GU256 = (GU && WT != T_Q2_0 && WT != T_Q8_0 && WT != T_NVFP4) || KQD256;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int p = w / NFB, fb = w % NFB;
        int lo = 0, hi2 = ne - 1;
        while (lo < hi2) {
            const int mid = (lo + hi2 + 1) >> 1;
            if (spp[mid] <= p) lo = mid; else hi2 = mid - 1;
        }
        const int t = tb.ts[b.e0 + lo] + 2 * (p - spp[lo]);
        const int2 tl = tb.tiles[t];
        const int e = tl.x, row0 = tl.y, nrows = min(TP, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if constexpr (GU256) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_0 || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU256 ? 2 * (s & 3) + uj : uj; };
        auto decode_reg = [&](const uint32_t (&raw)[raw_words(WT)], uint32_t (&hw)[16]) {
            if constexpr (EXACT_UNPACK) {
                uint32_t q[8];
                float s0, s1;
                convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
                const float m0 = has_min16(WT) ? q2k_min0<WT>(raw) : (has_min(WT) ? s1 : 0.0f);
                const float m1 = has_min16(WT) ? q2k_min1<WT>(raw) : (has_min(WT) ? s1 : 0.0f);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float sc = (K16 && k >= 4) ? s1 : s0;
                    const float mn = (has_min16(WT) && k >= 4) ? m1 : m0;
                    const uint32_t u = q[k];
                    const float f0 = (float) (int8_t) (u & 0xffu);
                    const float f1 = (float) (int8_t) ((u >> 8) & 0xffu);
                    const float f2 = (float) (int8_t) ((u >> 16) & 0xffu);
                    const float f3 = (float) (int8_t) ((u >> 24) & 0xffu);
                    if constexpr (has_min(WT) || has_min16(WT)) {
                        hw[2 * k]     = nh_pack(f0 * sc + mn, f1 * sc + mn);
                        hw[2 * k + 1] = nh_pack(f2 * sc + mn, f3 * sc + mn);
                    } else {
                        hw[2 * k]     = nh_pack(f0 * sc, f1 * sc);
                        hw[2 * k + 1] = nh_pack(f2 * sc, f3 * sc);
                    }
                }
                return;
            }
            if constexpr (HG || (STRATA_NH_Q2FAST && WT == T_Q2_0)) {
                nh_put_fast<WT, SS>(raw, sgrid, ssign, hw);
                return;
            }
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            const nh_h2 sa = {(_Float16) s0, (_Float16) s0};
            const nh_h2 sb = {(_Float16) (K16 ? s1 : s0), (_Float16) (K16 ? s1 : s0)};
            const _Float16 m0h = (_Float16) (has_min16(WT) ? q2k_min0<WT>(raw) : (has_min(WT) ? s1 : 0.0f));
            const _Float16 m1h = (_Float16) (has_min16(WT) ? q2k_min1<WT>(raw) : (has_min(WT) ? s1 : 0.0f));
            const nh_h2 mna = {m0h, m0h}, mnb = {m1h, m1h};
            const nh_h2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t u = q[k] ^ 0x80808080u;
                const uint32_t lo_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u);
                const uint32_t hi_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u);
                const nh_h2 sc = (K16 && k >= 4) ? sb : sa;
                const nh_h2 mn2 = (has_min16(WT) && k >= 4) ? mnb : mna;
                const nh_h2 a0 = __builtin_bit_cast(nh_h2, lo_p) + off, a1 = __builtin_bit_cast(nh_h2, hi_p) + off;
                hw[2 * k] = __builtin_bit_cast(uint32_t, a0 * sc + mn2);
                hw[2 * k + 1] = __builtin_bit_cast(uint32_t, a1 * sc + mn2);
            }
        };
        auto put_wt64 = [&](const uint32_t (&raw)[raw_words(WT)]) {
            uint32_t hw[16];
            decode_reg(raw, hw);
            const int c0 = 4 * uj;
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 0) ^ ur_wt_swz) * 8]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 1) ^ ur_wt_swz) * 8]) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 2) ^ ur_wt_swz) * 8]) = make_uint4(hw[8], hw[9], hw[10], hw[11]);
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 3) ^ ur_wt_swz) * 8]) = make_uint4(hw[12], hw[13], hw[14], hw[15]);
        };
        auto store_wt32 = [&](const uint32_t (&hw)[16]) {
            *reinterpret_cast<uint4*>(&wt[ur][(0 ^ ur_wt_swz) * 8]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            *reinterpret_cast<uint4*>(&wt[ur][(1 ^ ur_wt_swz) * 8]) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
            *reinterpret_cast<uint4*>(&wt[ur][(2 ^ ur_wt_swz) * 8]) = make_uint4(hw[8], hw[9], hw[10], hw[11]);
            *reinterpret_cast<uint4*>(&wt[ur][(3 ^ ur_wt_swz) * 8]) = make_uint4(hw[12], hw[13], hw[14], hw[15]);
        };

        nw_barrier();
        if (tid < TP) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        nw_barrier();
        const uint4* bsrc = reinterpret_cast<const uint4*>(act + (size_t) srow[ur] * KD + 16 * uj);

        const bool on = 64 * wn < nrows;
        const int n_nt = on ? min(4, (nrows - 64 * wn + 15) >> 4) : 0;
        const int br0 = 64 * wn + l16;
        nh_f8 acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = nh_f8{0, 0, 0, 0, 0, 0, 0, 0};

        auto run_half = [&](int half_idx) {
            if (!on) return;
            if (n_nt == 4) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int kw = W64 ? (((4 * half_idx + 2 * q + hi) ^ l16_wt_swz) * 8)
                                       : (((2 * q + hi) ^ l16_wt_swz) * 8);
                    const int kb = ((2 * q + hi) ^ l16_bt_swz) * 8;
                    const nh12_h8 A0 = nh12_ld(&wt[ar0][kw]);
                    const nh12_h8 A1 = nh12_ld(&wt[ar1][kw]);
                    const nh12_h8 B0 = nh12_ld(&bt[br0 + 0][kb]);
                    const nh12_h8 B1 = nh12_ld(&bt[br0 + 16][kb]);
                    const nh12_h8 B2 = nh12_ld(&bt[br0 + 32][kb]);
                    const nh12_h8 B3 = nh12_ld(&bt[br0 + 48][kb]);
                    acc[0][0] = nh12_wmma(A0, B0, acc[0][0]);
                    acc[1][0] = nh12_wmma(A1, B0, acc[1][0]);
                    acc[0][1] = nh12_wmma(A0, B1, acc[0][1]);
                    acc[1][1] = nh12_wmma(A1, B1, acc[1][1]);
                    acc[0][2] = nh12_wmma(A0, B2, acc[0][2]);
                    acc[1][2] = nh12_wmma(A1, B2, acc[1][2]);
                    acc[0][3] = nh12_wmma(A0, B3, acc[0][3]);
                    acc[1][3] = nh12_wmma(A1, B3, acc[1][3]);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int kw = W64 ? (((4 * half_idx + 2 * q + hi) ^ l16_wt_swz) * 8)
                                       : (((2 * q + hi) ^ l16_wt_swz) * 8);
                    const int kb = ((2 * q + hi) ^ l16_bt_swz) * 8;
                    const nh12_h8 A0 = nh12_ld(&wt[ar0][kw]);
                    const nh12_h8 A1 = nh12_ld(&wt[ar1][kw]);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (nt >= n_nt) continue;
                        const nh12_h8 B = nh12_ld(&bt[br0 + 16 * nt][kb]);
                        acc[0][nt] = nh12_wmma(A0, B, acc[0][nt]);
                        acc[1][nt] = nh12_wmma(A1, B, acc[1][nt]);
                    }
                }
            }
        };

        if constexpr (W64) {
            // 3 barriers per 64-K stage, ZERO hw[16] register buffer, prefetched h=1 bt & s+1 raw!
            uint4 b0 = bsrc[0], b1 = bsrc[1];
            put_wt64(raw);
            *reinterpret_cast<uint4*>(&bt[ur][((2 * uj + 0) ^ ur_bt_swz) * 8]) = b0;
            *reinterpret_cast<uint4*>(&bt[ur][((2 * uj + 1) ^ ur_bt_swz) * 8]) = b1;
            if (NS > 1) load_unit<WT>(unit(1), sub(1), raw);
#pragma unroll 1
            for (int s = 0; s < NS; ++s) {
                const uint4 b2 = bsrc[8 * s + 4], b3 = bsrc[8 * s + 5];
                nw_barrier();
                run_half(0);
                nw_barrier();
                *reinterpret_cast<uint4*>(&bt[ur][((2 * uj + 0) ^ ur_bt_swz) * 8]) = b2;
                *reinterpret_cast<uint4*>(&bt[ur][((2 * uj + 1) ^ ur_bt_swz) * 8]) = b3;
                if (s + 1 < NS) {
                    b0 = bsrc[8 * (s + 1)];
                    b1 = bsrc[8 * (s + 1) + 1];
                }
                nw_barrier();
                run_half(1);
                if (s + 1 < NS) {
                    nw_barrier();
                    put_wt64(raw);
                    *reinterpret_cast<uint4*>(&bt[ur][((2 * uj + 0) ^ ur_bt_swz) * 8]) = b0;
                    *reinterpret_cast<uint4*>(&bt[ur][((2 * uj + 1) ^ ur_bt_swz) * 8]) = b1;
                    if (s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                }
            }
        } else {
            uint32_t hw[16];
            decode_reg(raw, hw);
#pragma unroll 1
            for (int s = 0; s < NS; ++s) {
                const uint4 b0 = bsrc[8 * s], b1 = bsrc[8 * s + 1];
                const uint4 b2 = bsrc[8 * s + 4], b3 = bsrc[8 * s + 5];
                if (s > 0) nw_barrier();
                if (uj == 0) store_wt32(hw);
                *reinterpret_cast<uint4*>(&bt[ur][((2 * uj + 0) ^ ur_bt_swz) * 8]) = b0;
                *reinterpret_cast<uint4*>(&bt[ur][((2 * uj + 1) ^ ur_bt_swz) * 8]) = b1;
                nw_barrier();
                run_half(0);
                nw_barrier();
                if (uj == 1) store_wt32(hw);
                *reinterpret_cast<uint4*>(&bt[ur][((2 * uj + 0) ^ ur_bt_swz) * 8]) = b2;
                *reinterpret_cast<uint4*>(&bt[ur][((2 * uj + 1) ^ ur_bt_swz) * 8]) = b3;
                if (s + 1 < NS) load_unit<WT>(unit(s + 1), sub(s + 1), raw);
                nw_barrier();
                run_half(1);
                if (s + 1 < NS) decode_reg(raw, hw);
            }
        }

        if constexpr (GU) {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int r = 64 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            float hv[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float gt = acc[mt][nt][2 * j], up = acc[mt][nt][2 * j + 1];
                                const float v = EXACT_UNPACK ? (gt / (1.0f + __expf(-gt)) * up) : __fdividef(gt * up, 1.0f + __expf(-gt));
                                hv[j] = fminf(fmaxf(v, -65504.0f), 65504.0f);
                            }
                            const uint2 pk = make_uint2(nh_pack(hv[0], hv[1]), nh_pack(hv[2], hv[3]));
                            *reinterpret_cast<uint2*>(out + (size_t) (row0 + r) * kMoeFF + fb * 64 + 16 * wm + 8 * mt + 4 * hi) = pk;
                        }
                    }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int r = 64 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            const size_t col = (size_t) rbase + 32 * wm + 16 * mt + 8 * hi;
                            if constexpr (D16) {
                                uint32_t hw_o[4];
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float v0 = fminf(fmaxf(acc[mt][nt][2 * j], -65504.0f), 65504.0f);
                                    const float v1 = fminf(fmaxf(acc[mt][nt][2 * j + 1], -65504.0f), 65504.0f);
                                    hw_o[j] = nh_pack(v0, v1);
                                }
                                *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + col) =
                                    make_uint4(hw_o[0], hw_o[1], hw_o[2], hw_o[3]);
                            } else {
                                float4* d4 = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col);
                                d4[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                                d4[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
                            }
                        }
                    }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}

template <int T, bool GU, bool D16 = false>
int nh12_bk32_blocks_wgp() {
    static const int v = [] {
        hipFuncAttributes fa{};
        if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_h12p_bk32_kernel<T, GU, D16>)) != hipSuccess || fa.numRegs <= 0) {
            (void) hipGetLastError();
            return 2;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_h12p_bk32_kernel<T, GU, D16>, NW_THREADS, 0) != hipSuccess || o < 1) {
            (void) hipGetLastError();
            o = 1;
        }
        return std::min(6, std::max(2, o * 2));
    }();
    return v;
}


// ---- 1b. RDNA 4 Phase 15 128x64 BK=64 2-CTA/CU FP16 WMMA fused MoE kernel ----
// 256 threads (4 M-waves x 2 N-waves, 2x2 WMMA acc -> <=128 VGPRs), wt[128][64] (16 KiB) + bt[64][64] (8 KiB)
// + sgrid (<=4 KiB) <= 30.2 KiB -> 2 CTAs/CU (8 waves/SIMD!), ONLY 2 barriers per 64-K stage, O(1) tile indexing!
template <int WT, bool GU, bool D16 = false>
__global__ void __launch_bounds__(NW_THREADS)
native_h12p_t64_kernel(const Batch b, const NativeGeom geo, const Tables tb, const _Float16* __restrict__ act,
                       const int32_t* __restrict__ src, _Float16* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_W12
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int TP = kTileRows;  // 64 tokens per tile
    constexpr int NTH = NW_THREADS;
    __shared__ __align__(32) _Float16 wt[NW_ROWS][64];   // 16,384 B
    __shared__ __align__(32) _Float16 bt[TP][64];        //  8,192 B
    constexpr bool HG = STRATA_NH_HGRID && grid_bytes(WT) > 0 && grid_bytes(WT) <= 2048;
    __shared__ __align__(16) uint8_t sgrid[HG ? 2 * GB : GB];
    constexpr bool SS = HG && sign_entries(WT) == 256;
    constexpr int SGN = SS ? 8 : (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[TP];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        if constexpr (HG) {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) {
                const uint32_t g = gs[i];
                const nh_h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
                const nh_h2 hi2 = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
                ((uint2*) sgrid)[i] = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi2));
            }
        } else {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) ((uint32_t*) sgrid)[i] = gs[i];
        }
    }
    if constexpr (SGN > 1) {
        if constexpr (SS) {
            uint2* t = reinterpret_cast<uint2*>(ssign);
            for (int i = tid; i < 16; i += NTH)
                t[i] = make_uint2((i & 1) * 0x8000u | ((i >> 1) & 1) * 0x80000000u,
                                  ((i >> 2) & 1) * 0x8000u | ((i >> 3) & 1) * 0x80000000u);
        } else if constexpr (HG) {
            for (int i = tid; i < SGN; i += NTH) {
                uint32_t bb = (uint32_t) i;
                if (SGN == 128) bb ^= (__popc(bb) & 1) << 7;
                uint32_t m[4];
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    m[p] = ((bb >> (2 * p)) & 1) * 0x8000u | ((bb >> (2 * p + 1)) & 1) * 0x80000000u;
                ssign[i] = make_uint4(m[0], m[1], m[2], m[3]);
            }
        } else {
            for (int i = tid; i < SGN; i += NTH) ssign[i] = sign_entry(i, SGN == 128);
        }
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }

    const int t_start = tb.ts[b.e0], t_end = tb.ts[b.e1];
    const int nwork = (t_end - t_start) * NFB;
    const int ur = tid >> 1, uj = tid & 1;
    const int br = tid >> 2, bj = tid & 3;
    const int ur_swz = ur & 7;
    const int br_swz = br & 7;
    const int l16_swz = l16 & 7;
    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int b_row0 = 32 * wn + l16, b_row1 = b_row0 + 16;
    constexpr bool KQD256 = !GU && (WT == T_Q2_K || WT == T_Q3_K || WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K || WT == T_IQ4_XS || WT == T_IQ1_M || iq_down_format(WT)) && (D_ROWS_K % 256 == 0);
    constexpr bool GU256 = (GU && WT != T_Q2_0 && WT != T_Q8_0 && WT != T_NVFP4) || KQD256;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int t = t_start + (w / NFB), fb = w % NFB;
        const int2 tl = tb.tiles[t];
        const int e = tl.x, row0 = tl.y, nrows = min(TP, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if constexpr (GU256) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_0 || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU256 ? 2 * (s & 3) + uj : uj; };
        auto put_wt64 = [&](const uint32_t (&raw)[raw_words(WT)]) {
            uint32_t hw[16];
            if constexpr (HG || (STRATA_NH_Q2FAST && WT == T_Q2_0)) {
                nh_put_fast<WT, SS>(raw, sgrid, ssign, hw);
            } else {
                uint32_t q[8];
                float s0, s1;
                convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
                const nh_h2 sa = {(_Float16) s0, (_Float16) s0};
                const nh_h2 sb = {(_Float16) (K16 ? s1 : s0), (_Float16) (K16 ? s1 : s0)};
                const _Float16 m0h = (_Float16) (has_min16(WT) ? q2k_min0<WT>(raw) : (has_min(WT) ? s1 : 0.0f));
                const _Float16 m1h = (_Float16) (has_min16(WT) ? q2k_min1<WT>(raw) : (has_min(WT) ? s1 : 0.0f));
                const nh_h2 mna = {m0h, m0h}, mnb = {m1h, m1h};
                const nh_h2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t u = q[k] ^ 0x80808080u;
                    const uint32_t lo_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u);
                    const uint32_t hi_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u);
                    const nh_h2 sc = (K16 && k >= 4) ? sb : sa;
                    const nh_h2 mn2 = (has_min16(WT) && k >= 4) ? mnb : mna;
                    const nh_h2 a0 = __builtin_bit_cast(nh_h2, lo_p) + off, a1 = __builtin_bit_cast(nh_h2, hi_p) + off;
                    hw[2 * k] = __builtin_bit_cast(uint32_t, a0 * sc + mn2);
                    hw[2 * k + 1] = __builtin_bit_cast(uint32_t, a1 * sc + mn2);
                }
            }
            const int c0 = 4 * uj;
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 0) ^ ur_swz) * 8]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 1) ^ ur_swz) * 8]) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 2) ^ ur_swz) * 8]) = make_uint4(hw[8], hw[9], hw[10], hw[11]);
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 3) ^ ur_swz) * 8]) = make_uint4(hw[12], hw[13], hw[14], hw[15]);
        };

        nw_barrier();
        if (tid < TP) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        nw_barrier();
        const uint4* bsrc = reinterpret_cast<const uint4*>(act + (size_t) srow[br] * KD + 16 * bj);
        uint4 b0 = bsrc[0], b1 = bsrc[1];
        put_wt64(raw);
        *reinterpret_cast<uint4*>(&bt[br][((2 * bj + 0) ^ br_swz) * 8]) = b0;
        *reinterpret_cast<uint4*>(&bt[br][((2 * bj + 1) ^ br_swz) * 8]) = b1;
        if (NS > 1) {
            load_unit<WT>(unit(1), sub(1), raw);
            b0 = bsrc[8]; b1 = bsrc[9];
        }

        const bool on = 32 * wn < nrows;
        const int n_nt = on ? min(2, (nrows - 32 * wn + 15) >> 4) : 0;
        nh_f8 acc[2][2];
        acc[0][0] = acc[1][0] = acc[0][1] = acc[1][1] = nh_f8{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            nw_barrier();
            if (on) {
                if (n_nt == 2) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int kswz = ((2 * q + hi) ^ l16_swz) * 8;
                        const nh12_h8 A0 = nh12_ld(&wt[ar0][kswz]);
                        const nh12_h8 A1 = nh12_ld(&wt[ar1][kswz]);
                        const nh12_h8 B0 = nh12_ld(&bt[b_row0][kswz]);
                        const nh12_h8 B1 = nh12_ld(&bt[b_row1][kswz]);
                        acc[0][0] = nh12_wmma(A0, B0, acc[0][0]);
                        acc[1][0] = nh12_wmma(A1, B0, acc[1][0]);
                        acc[0][1] = nh12_wmma(A0, B1, acc[0][1]);
                        acc[1][1] = nh12_wmma(A1, B1, acc[1][1]);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int kswz = ((2 * q + hi) ^ l16_swz) * 8;
                        const nh12_h8 A0 = nh12_ld(&wt[ar0][kswz]);
                        const nh12_h8 A1 = nh12_ld(&wt[ar1][kswz]);
                        const nh12_h8 B0 = nh12_ld(&bt[b_row0][kswz]);
                        acc[0][0] = nh12_wmma(A0, B0, acc[0][0]);
                        acc[1][0] = nh12_wmma(A1, B0, acc[1][0]);
                    }
                }
            }
            if (s + 1 < NS) {
                nw_barrier();
                put_wt64(raw);
                *reinterpret_cast<uint4*>(&bt[br][((2 * bj + 0) ^ br_swz) * 8]) = b0;
                *reinterpret_cast<uint4*>(&bt[br][((2 * bj + 1) ^ br_swz) * 8]) = b1;
                if (s + 2 < NS) {
                    load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                    b0 = bsrc[8 * (s + 2)];
                    b1 = bsrc[8 * (s + 2) + 1];
                }
            }
        }

        if constexpr (GU) {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r = 32 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            float hv[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float gt = acc[mt][nt][2 * j], up = acc[mt][nt][2 * j + 1];
                                const float v = __fdividef(gt * up, 1.0f + __expf(-gt));
                                hv[j] = fminf(fmaxf(v, -65504.0f), 65504.0f);
                            }
                            const uint2 pk = make_uint2(nh_pack(hv[0], hv[1]), nh_pack(hv[2], hv[3]));
                            *reinterpret_cast<uint2*>(out + (size_t) (row0 + r) * kMoeFF + fb * 64 + 16 * wm + 8 * mt + 4 * hi) = pk;
                        }
                    }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r = 32 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            const size_t col = (size_t) rbase + 32 * wm + 16 * mt + 8 * hi;
                            if constexpr (D16) {
                                uint32_t hw_o[4];
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float v0 = fminf(fmaxf(acc[mt][nt][2 * j], -65504.0f), 65504.0f);
                                    const float v1 = fminf(fmaxf(acc[mt][nt][2 * j + 1], -65504.0f), 65504.0f);
                                    hw_o[j] = nh_pack(v0, v1);
                                }
                                *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + col) =
                                    make_uint4(hw_o[0], hw_o[1], hw_o[2], hw_o[3]);
                            } else {
                                float4* d4 = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col);
                                d4[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                                d4[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
                            }
                        }
                    }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}

template <int T, bool GU, bool D16 = false>
int nh12_t64_blocks_wgp() {
    static const int v = [] {
        hipFuncAttributes fa{};
        if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_h12p_t64_kernel<T, GU, D16>)) != hipSuccess || fa.numRegs <= 0) {
            (void) hipGetLastError();
            return 2;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_h12p_t64_kernel<T, GU, D16>, NW_THREADS, 0) != hipSuccess || o < 1) {
            (void) hipGetLastError();
            o = 1;
        }
        return std::min(6, std::max(2, o * 2));
    }();
    return v;
}


// ---- 1c. RDNA 4 Phase 17 128x128 BK=64 Direct-L1-B FP16 WMMA fused MoE kernel ----
// Eliminates bt LDS (-8 KiB -> 22.1 KiB IQ3_S, 20.1 KiB IQ3_XXS = 3 CTAs/CU!, 26.2 KiB IQ2_S = full W64!),
// cuts barriers from 4 -> 2 per 64-K stage, and eliminates store_bt + b0..b3 VGPR pressure!
template <int WT, bool GU, bool D16 = false>
__global__ void __launch_bounds__(NW_THREADS)
native_h12p_dirb_kernel(const Batch b, const NativeGeom geo, const Tables tb, const _Float16* __restrict__ act,
                        const int32_t* __restrict__ src, _Float16* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_W12
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int TP = 2 * kTileRows;
    constexpr int NTH = NW_THREADS;
    __shared__ __align__(32) _Float16 wt[NW_ROWS][64];   // 16,384 B (full BK=64 for ALL types including IQ2_S!)
    constexpr bool HG = STRATA_NH_HGRID && grid_bytes(WT) > 0 && grid_bytes(WT) <= 2048;
    __shared__ __align__(16) uint8_t sgrid[HG ? 2 * GB : GB];
    constexpr bool SS = HG && sign_entries(WT) == 256;
    constexpr int SGN = SS ? 8 : (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[TP];
    __shared__ int spp[kMaxBatch + 1];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        if constexpr (HG) {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) {
                const uint32_t g = gs[i];
                const nh_h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
                const nh_h2 hi2 = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
                ((uint2*) sgrid)[i] = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi2));
            }
        } else {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) ((uint32_t*) sgrid)[i] = gs[i];
        }
    }
    if constexpr (SGN > 1) {
        if constexpr (SS) {
            uint2* t = reinterpret_cast<uint2*>(ssign);
            for (int i = tid; i < 16; i += NTH)
                t[i] = make_uint2((i & 1) * 0x8000u | ((i >> 1) & 1) * 0x80000000u,
                                  ((i >> 2) & 1) * 0x8000u | ((i >> 3) & 1) * 0x80000000u);
        } else if constexpr (HG) {
            for (int i = tid; i < SGN; i += NTH) {
                uint32_t bb = (uint32_t) i;
                if (SGN == 128) bb ^= (__popc(bb) & 1) << 7;
                uint32_t m[4];
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    m[p] = ((bb >> (2 * p)) & 1) * 0x8000u | ((bb >> (2 * p + 1)) & 1) * 0x80000000u;
                ssign[i] = make_uint4(m[0], m[1], m[2], m[3]);
            }
        } else {
            for (int i = tid; i < SGN; i += NTH) ssign[i] = sign_entry(i, SGN == 128);
        }
    }
    const int ne = b.e1 - b.e0;
    if (tid < ne) spp[tid + 1] = (tb.ts[b.e0 + tid + 1] - tb.ts[b.e0 + tid] + 1) >> 1;
    nw_barrier();
    if (tid == 0) {
        spp[0] = 0;
        for (int i = 1; i <= ne; ++i) spp[i] += spp[i - 1];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    nw_barrier();

    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int l16_swz = l16 & 7;
    const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
    const int nwork = spp[ne] * NFB;
    constexpr bool KQD256 = !GU && (WT == T_Q2_K || WT == T_Q3_K || WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K || WT == T_IQ4_XS || WT == T_IQ1_M || iq_down_format(WT)) && (D_ROWS_K % 256 == 0);
    constexpr bool GU256 = (GU && WT != T_Q2_0 && WT != T_Q8_0 && WT != T_NVFP4) || KQD256;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int p = w / NFB, fb = w % NFB;
        int lo = 0, hi2 = ne - 1;
        while (lo < hi2) {
            const int mid = (lo + hi2 + 1) >> 1;
            if (spp[mid] <= p) lo = mid; else hi2 = mid - 1;
        }
        const int t = tb.ts[b.e0 + lo] + 2 * (p - spp[lo]);
        const int2 tl = tb.tiles[t];
        const int e = tl.x, row0 = tl.y, nrows = min(TP, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if constexpr (GU256) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_0 || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU256 ? 2 * (s & 3) + uj : uj; };
        auto put_wt64 = [&](const uint32_t (&raw)[raw_words(WT)]) {
            uint32_t hw[16];
            if constexpr (HG || (STRATA_NH_Q2FAST && WT == T_Q2_0)) {
                nh_put_fast<WT, SS>(raw, sgrid, ssign, hw);
            } else {
                uint32_t q[8];
                float s0, s1;
                convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
                const nh_h2 sa = {(_Float16) s0, (_Float16) s0};
                const nh_h2 sb = {(_Float16) (K16 ? s1 : s0), (_Float16) (K16 ? s1 : s0)};
                const _Float16 m0h = (_Float16) (has_min16(WT) ? q2k_min0<WT>(raw) : (has_min(WT) ? s1 : 0.0f));
                const _Float16 m1h = (_Float16) (has_min16(WT) ? q2k_min1<WT>(raw) : (has_min(WT) ? s1 : 0.0f));
                const nh_h2 mna = {m0h, m0h}, mnb = {m1h, m1h};
                const nh_h2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t u = q[k] ^ 0x80808080u;
                    const uint32_t lo_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u);
                    const uint32_t hi_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u);
                    const nh_h2 sc = (K16 && k >= 4) ? sb : sa;
                    const nh_h2 mn2 = (has_min16(WT) && k >= 4) ? mnb : mna;
                    const nh_h2 a0 = __builtin_bit_cast(nh_h2, lo_p) + off, a1 = __builtin_bit_cast(nh_h2, hi_p) + off;
                    hw[2 * k] = __builtin_bit_cast(uint32_t, a0 * sc + mn2);
                    hw[2 * k + 1] = __builtin_bit_cast(uint32_t, a1 * sc + mn2);
                }
            }
            const int c0 = 4 * uj;
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 0) ^ ur_swz) * 8]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 1) ^ ur_swz) * 8]) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 2) ^ ur_swz) * 8]) = make_uint4(hw[8], hw[9], hw[10], hw[11]);
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 3) ^ ur_swz) * 8]) = make_uint4(hw[12], hw[13], hw[14], hw[15]);
        };

        nw_barrier();
        if (tid < TP) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        nw_barrier();
        put_wt64(raw);
        if (NS > 1) load_unit<WT>(unit(1), sub(1), raw);

        const bool on = 64 * wn < nrows;
        const int n_nt = on ? min(4, (nrows - 64 * wn + 15) >> 4) : 0;
        const uint4* bp[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            bp[nt] = reinterpret_cast<const uint4*>(act + (size_t) srow[64 * wn + 16 * nt + l16] * KD + 8 * hi);
        }
        nh_f8 acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = nh_f8{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            nw_barrier();
            if (on) {
                if (n_nt == 4) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int kw = ((2 * q + hi) ^ l16_swz) * 8;
                        const nh12_h8 A0 = nh12_ld(&wt[ar0][kw]);
                        const nh12_h8 A1 = nh12_ld(&wt[ar1][kw]);
                        const int boff = 8 * s + 2 * q;
                        const nh12_h8 B0 = __builtin_bit_cast(nh12_h8, __ldg(bp[0] + boff));
                        const nh12_h8 B1 = __builtin_bit_cast(nh12_h8, __ldg(bp[1] + boff));
                        const nh12_h8 B2 = __builtin_bit_cast(nh12_h8, __ldg(bp[2] + boff));
                        const nh12_h8 B3 = __builtin_bit_cast(nh12_h8, __ldg(bp[3] + boff));
                        acc[0][0] = nh12_wmma(A0, B0, acc[0][0]);
                        acc[1][0] = nh12_wmma(A1, B0, acc[1][0]);
                        acc[0][1] = nh12_wmma(A0, B1, acc[0][1]);
                        acc[1][1] = nh12_wmma(A1, B1, acc[1][1]);
                        acc[0][2] = nh12_wmma(A0, B2, acc[0][2]);
                        acc[1][2] = nh12_wmma(A1, B2, acc[1][2]);
                        acc[0][3] = nh12_wmma(A0, B3, acc[0][3]);
                        acc[1][3] = nh12_wmma(A1, B3, acc[1][3]);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int kw = ((2 * q + hi) ^ l16_swz) * 8;
                        const nh12_h8 A0 = nh12_ld(&wt[ar0][kw]);
                        const nh12_h8 A1 = nh12_ld(&wt[ar1][kw]);
                        const int boff = 8 * s + 2 * q;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            if (nt >= n_nt) continue;
                            const nh12_h8 B = __builtin_bit_cast(nh12_h8, __ldg(bp[nt] + boff));
                            acc[0][nt] = nh12_wmma(A0, B, acc[0][nt]);
                            acc[1][nt] = nh12_wmma(A1, B, acc[1][nt]);
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                nw_barrier();
                put_wt64(raw);
                if (s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
            }
        }

        if constexpr (GU) {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int r = 64 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            float hv[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float gt = acc[mt][nt][2 * j], up = acc[mt][nt][2 * j + 1];
                                const float v = __fdividef(gt * up, 1.0f + __expf(-gt));
                                hv[j] = fminf(fmaxf(v, -65504.0f), 65504.0f);
                            }
                            const uint2 pk = make_uint2(nh_pack(hv[0], hv[1]), nh_pack(hv[2], hv[3]));
                            *reinterpret_cast<uint2*>(out + (size_t) (row0 + r) * kMoeFF + fb * 64 + 16 * wm + 8 * mt + 4 * hi) = pk;
                        }
                    }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int r = 64 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            const size_t col = (size_t) rbase + 32 * wm + 16 * mt + 8 * hi;
                            if constexpr (D16) {
                                uint32_t hw_o[4];
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float v0 = fminf(fmaxf(acc[mt][nt][2 * j], -65504.0f), 65504.0f);
                                    const float v1 = fminf(fmaxf(acc[mt][nt][2 * j + 1], -65504.0f), 65504.0f);
                                    hw_o[j] = nh_pack(v0, v1);
                                }
                                *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + col) =
                                    make_uint4(hw_o[0], hw_o[1], hw_o[2], hw_o[3]);
                            } else {
                                float4* d4 = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col);
                                d4[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                                d4[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
                            }
                        }
                    }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}

template <int T, bool GU, bool D16 = false>
int nh12_dirb_blocks_wgp() {
    static const int v = [] {
        hipFuncAttributes fa{};
        if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_h12p_dirb_kernel<T, GU, D16>)) != hipSuccess || fa.numRegs <= 0) {
            (void) hipGetLastError();
            return 2;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_h12p_dirb_kernel<T, GU, D16>, NW_THREADS, 0) != hipSuccess || o < 1) {
            (void) hipGetLastError();
            o = 1;
        }
        return std::min(6, std::max(2, o * 2));
    }();
    return v;
}

// ---- 2. RDNA 4 BK=64 128x128 FP16 WMMA fallback (STRATA_R9700_Q4_PF_H12P_BK32=0) ----
template <int WT, bool GU, bool D16 = false>
__global__ void __launch_bounds__(NW_THREADS)
native_h12p_kernel(const Batch b, const NativeGeom geo, const Tables tb, const _Float16* __restrict__ act,
                   const int32_t* __restrict__ src, _Float16* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_W12
    constexpr int H12_LD = 64;
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int TP = 2 * kTileRows;
    constexpr int NTH = NW_THREADS;
    __shared__ __align__(32) _Float16 smem[(NW_ROWS + TP) * H12_LD];
    _Float16(*wt)[H12_LD] = reinterpret_cast<_Float16(*)[H12_LD]>(smem);
    _Float16(*bt)[H12_LD] = reinterpret_cast<_Float16(*)[H12_LD]>(smem + NW_ROWS * H12_LD);
    constexpr bool HG = STRATA_NH_HGRID && grid_bytes(WT) > 0 && grid_bytes(WT) <= 2048;
    __shared__ __align__(16) uint8_t sgrid[HG ? 2 * GB : GB];
    constexpr bool SS = HG && sign_entries(WT) == 256;
    constexpr int SGN = SS ? 8 : (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[TP];
    __shared__ int spp[kMaxBatch + 1];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        if constexpr (HG) {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) {
                const uint32_t g = gs[i];
                const nh_h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
                const nh_h2 hi2 = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
                ((uint2*) sgrid)[i] = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi2));
            }
        } else {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) ((uint32_t*) sgrid)[i] = gs[i];
        }
    }
    if constexpr (SGN > 1) {
        if constexpr (SS) {
            uint2* t = reinterpret_cast<uint2*>(ssign);
            for (int i = tid; i < 16; i += NTH)
                t[i] = make_uint2((i & 1) * 0x8000u | ((i >> 1) & 1) * 0x80000000u,
                                  ((i >> 2) & 1) * 0x8000u | ((i >> 3) & 1) * 0x80000000u);
        } else if constexpr (HG) {
            for (int i = tid; i < SGN; i += NTH) {
                uint32_t bb = (uint32_t) i;
                if (SGN == 128) bb ^= (__popc(bb) & 1) << 7;
                uint32_t m[4];
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    m[p] = ((bb >> (2 * p)) & 1) * 0x8000u | ((bb >> (2 * p + 1)) & 1) * 0x80000000u;
                ssign[i] = make_uint4(m[0], m[1], m[2], m[3]);
            }
        } else {
            for (int i = tid; i < SGN; i += NTH) ssign[i] = sign_entry(i, SGN == 128);
        }
    }
    const int ne = b.e1 - b.e0;
    if (tid < ne) spp[tid + 1] = (tb.ts[b.e0 + tid + 1] - tb.ts[b.e0 + tid] + 1) >> 1;
    nw_barrier();
    if (tid == 0) {
        spp[0] = 0;
        for (int i = 1; i <= ne; ++i) spp[i] += spp[i - 1];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    nw_barrier();
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int nwork = spp[ne] * NFB;
    constexpr bool KQD256 = !GU && (WT == T_Q2_K || WT == T_Q3_K || WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K || WT == T_IQ4_XS || WT == T_IQ1_M || iq_down_format(WT)) && (D_ROWS_K % 256 == 0);
    constexpr bool GU256 = (GU && WT != T_Q2_0 && WT != T_Q8_0 && WT != T_NVFP4) || KQD256;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int p = w / NFB, fb = w % NFB;
        int lo = 0, hi2 = ne - 1;
        while (lo < hi2) {
            const int mid = (lo + hi2 + 1) >> 1;
            if (spp[mid] <= p) lo = mid; else hi2 = mid - 1;
        }
        const int t = tb.ts[b.e0 + lo] + 2 * (p - spp[lo]);
        const int2 tl = tb.tiles[t];
        const int e = tl.x, row0 = tl.y, nrows = min(TP, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if constexpr (GU256) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_0 || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU256 ? 2 * (s & 3) + uj : uj; };
        auto store_wt4 = [&](const uint4 v0, const uint4 v1, const uint4 v2, const uint4 v3) {
            const int c0 = 4 * uj;
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 0) ^ ur_swz) * 8]) = v0;
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 1) ^ ur_swz) * 8]) = v1;
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 2) ^ ur_swz) * 8]) = v2;
            *reinterpret_cast<uint4*>(&wt[ur][((c0 + 3) ^ ur_swz) * 8]) = v3;
        };
        auto store_bt4 = [&](const uint4 v0, const uint4 v1, const uint4 v2, const uint4 v3) {
            const int c0 = 4 * uj;
            *reinterpret_cast<uint4*>(&bt[ur][((c0 + 0) ^ ur_swz) * 8]) = v0;
            *reinterpret_cast<uint4*>(&bt[ur][((c0 + 1) ^ ur_swz) * 8]) = v1;
            *reinterpret_cast<uint4*>(&bt[ur][((c0 + 2) ^ ur_swz) * 8]) = v2;
            *reinterpret_cast<uint4*>(&bt[ur][((c0 + 3) ^ ur_swz) * 8]) = v3;
        };
        auto put = [&](const uint32_t (&raw)[raw_words(WT)]) {
            if constexpr (HG || (STRATA_NH_Q2FAST && WT == T_Q2_0)) {
                uint32_t hw[16];
                nh_put_fast<WT, SS>(raw, sgrid, ssign, hw);
                store_wt4(make_uint4(hw[0], hw[1], hw[2], hw[3]),
                          make_uint4(hw[4], hw[5], hw[6], hw[7]),
                          make_uint4(hw[8], hw[9], hw[10], hw[11]),
                          make_uint4(hw[12], hw[13], hw[14], hw[15]));
                return;
            }
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            const nh_h2 sa = {(_Float16) s0, (_Float16) s0};
            const nh_h2 sb = {(_Float16) (K16 ? s1 : s0), (_Float16) (K16 ? s1 : s0)};
            const _Float16 m0h = (_Float16) (has_min16(WT) ? q2k_min0<WT>(raw) : (has_min(WT) ? s1 : 0.0f));
            const _Float16 m1h = (_Float16) (has_min16(WT) ? q2k_min1<WT>(raw) : (has_min(WT) ? s1 : 0.0f));
            const nh_h2 mna = {m0h, m0h}, mnb = {m1h, m1h};
            const nh_h2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
            uint32_t hw[16];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t u = q[k] ^ 0x80808080u;
                const uint32_t lo_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u);
                const uint32_t hi_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u);
                const nh_h2 sc = (K16 && k >= 4) ? sb : sa;
                const nh_h2 mn2 = (has_min16(WT) && k >= 4) ? mnb : mna;
                const nh_h2 a0 = __builtin_bit_cast(nh_h2, lo_p) + off, a1 = __builtin_bit_cast(nh_h2, hi_p) + off;
                hw[2 * k] = __builtin_bit_cast(uint32_t, a0 * sc + mn2);
                hw[2 * k + 1] = __builtin_bit_cast(uint32_t, a1 * sc + mn2);
            }
            store_wt4(make_uint4(hw[0], hw[1], hw[2], hw[3]),
                      make_uint4(hw[4], hw[5], hw[6], hw[7]),
                      make_uint4(hw[8], hw[9], hw[10], hw[11]),
                      make_uint4(hw[12], hw[13], hw[14], hw[15]));
        };
        nw_barrier();
        if (tid < TP) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        nw_barrier();
        const uint4* bsrc = reinterpret_cast<const uint4*>(act + (size_t) srow[ur] * KD + 32 * uj);
        uint4 b0 = bsrc[0], b1 = bsrc[1], b2 = bsrc[2], b3 = bsrc[3];
        put(raw);
        store_bt4(b0, b1, b2, b3);
        if (NS > 1) {
            load_unit<WT>(unit(1), sub(1), raw);
            b0 = bsrc[8]; b1 = bsrc[9]; b2 = bsrc[10]; b3 = bsrc[11];
        }
        const bool on = 64 * wn < nrows;
        const int n_nt = on ? min(4, (nrows - 64 * wn + 15) >> 4) : 0;
        nh_f8 acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = nh_f8{0, 0, 0, 0, 0, 0, 0, 0};
        const int l16_swz = l16 & 7;
        const int ar0 = 32 * wm + l16, ar1 = ar0 + 16;
#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            nw_barrier();
            if (on) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int kswz = ((2 * q + hi) ^ l16_swz) * 8;
                    const nh12_h8 A0 = nh12_ld(&wt[ar0][kswz]);
                    const nh12_h8 A1 = nh12_ld(&wt[ar1][kswz]);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (nt >= n_nt) continue;
                        const nh12_h8 B = nh12_ld(&bt[64 * wn + 16 * nt + l16][kswz]);
                        acc[0][nt] = nh12_wmma(A0, B, acc[0][nt]);
                        acc[1][nt] = nh12_wmma(A1, B, acc[1][nt]);
                    }
                }
            }
            if (s + 1 < NS) {
                nw_barrier();
                put(raw);
                store_bt4(b0, b1, b2, b3);
                if (s + 2 < NS) {
                    load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                    b0 = bsrc[8 * (s + 2)]; b1 = bsrc[8 * (s + 2) + 1]; b2 = bsrc[8 * (s + 2) + 2]; b3 = bsrc[8 * (s + 2) + 3];
                }
            }
        }
        if constexpr (GU) {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int r = 64 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            float hv[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float gt = acc[mt][nt][2 * j], up = acc[mt][nt][2 * j + 1];
                                const float v = __fdividef(gt * up, 1.0f + __expf(-gt));
                                hv[j] = fminf(fmaxf(v, -65504.0f), 65504.0f);
                            }
                            const uint2 pk = make_uint2(nh_pack(hv[0], hv[1]), nh_pack(hv[2], hv[3]));
                            *reinterpret_cast<uint2*>(out + (size_t) (row0 + r) * kMoeFF + fb * 64 + 16 * wm + 8 * mt + 4 * hi) = pk;
                        }
                    }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int r = 64 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            const size_t col = (size_t) rbase + 32 * wm + 16 * mt + 8 * hi;
                            if constexpr (D16) {
                                uint32_t hw[4];
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float v0 = fminf(fmaxf(acc[mt][nt][2 * j], -65504.0f), 65504.0f);
                                    const float v1 = fminf(fmaxf(acc[mt][nt][2 * j + 1], -65504.0f), 65504.0f);
                                    hw[j] = nh_pack(v0, v1);
                                }
                                *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + col) =
                                    make_uint4(hw[0], hw[1], hw[2], hw[3]);
                            } else {
                                float4* d4 = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col);
                                d4[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                                d4[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
                            }
                        }
                    }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}

template <int T, bool GU, bool D16 = false>
int nh12_blocks_wgp() {
    static const int v = [] {
        hipFuncAttributes fa{};
        if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_h12p_kernel<T, GU, D16>)) != hipSuccess || fa.numRegs <= 0) {
            (void) hipGetLastError();
            return 2;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_h12p_kernel<T, GU, D16>, NW_THREADS, 0) != hipSuccess || o < 1) {
            (void) hipGetLastError();
            o = 1;
        }
        return std::min(6, std::max(2, o * 2));
    }();
    return v;
}

// ---- 3. RDNA 4 Phase 16 382-TOPS 128x128 BK=64 2-CTA/CU INT8 WMMA fused MoE kernel ----
template <int WT, bool GU, bool D16 = false>
__global__ void __launch_bounds__(NW_THREADS)
native_w12p_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                   const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_W12
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;
    constexpr int ACT_LD = NS * AB;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int TP = 2 * kTileRows;  // 128 tokens per pai
    constexpr int NTH = NW_THREADS;
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    union SmemW12P {
        struct {
            uint8_t wt[NW_ROWS][64];    //  8,192 B
            uint8_t bt[TP][64];         //  8,192 B
            float   ws[NW_ROWS][4];     //  2,048 B
            float   wm[has_min16(WT) ? NW_ROWS : 1][4];   // Q2_K per-16 mins (+2,048 B only for Q2_K)
        } m;                            // 18,432 B (20,480 B for Q2_K -> still 2 CTAs/CU)
        float hs[kTileRows][65];        // 16,640 B (fits inside m!)
    };
    __shared__ __align__(32) SmemW12P sm;
    __shared__ __align__(16) float2 sbx[TP];
    __shared__ __align__(16) float2 sbsum[has_min(WT) ? TP : 1];
    __shared__ __align__(16) uint8_t sgrid[GB];
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[TP];
    __shared__ int spp[kMaxBatch + 1];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += NTH) ssign[i] = sign_entry(i, SGN == 128);
    }
    const int ne = b.e1 - b.e0;
    if (tid < ne) spp[tid + 1] = (tb.ts[b.e0 + tid + 1] - tb.ts[b.e0 + tid] + 1) >> 1;
    nw_barrier();
    if (tid == 0) {
        spp[0] = 0;
        for (int i = 1; i <= ne; ++i) spp[i] += spp[i - 1];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    nw_barrier();

    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int l16_swz = l16 & 7;
    const int rb0 = 32 * wm, rb1 = 32 * wm + 16;
    const int ar0 = rb0 + l16, ar1 = rb1 + l16;
    const int nwork = spp[ne] * NFB;
    constexpr bool KQD256 = !GU && (WT == T_Q2_K || WT == T_Q3_K || WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K || WT == T_IQ4_XS || WT == T_IQ1_M || iq_down_format(WT)) && (D_ROWS_K % 256 == 0);
    constexpr bool GU256 = (GU && WT != T_Q2_0 && WT != T_Q8_0 && WT != T_NVFP4) || KQD256;

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int p = w / NFB, fb = w % NFB;
        int lo = 0, hi2 = ne - 1;
        while (lo < hi2) {
            const int mid = (lo + hi2 + 1) >> 1;
            if (spp[mid] <= p) lo = mid; else hi2 = mid - 1;
        }
        const int t = tb.ts[b.e0 + lo] + 2 * (p - spp[lo]);
        const int2 tl = tb.tiles[t];
        const int e = tl.x, row0 = tl.y, nrows = min(TP, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if constexpr (GU256) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_0 || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU256 ? 2 * (s & 3) + uj : uj; };
        auto put_wt = [&](const uint32_t (&raw)[raw_words(WT)]) {
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            const int c0 = 4 * uj;
            *reinterpret_cast<uint2*>(&sm.m.wt[ur][((c0 + 0) ^ ur_swz) * 8]) = make_uint2(q[0], q[1]);
            *reinterpret_cast<uint2*>(&sm.m.wt[ur][((c0 + 1) ^ ur_swz) * 8]) = make_uint2(q[2], q[3]);
            *reinterpret_cast<uint2*>(&sm.m.wt[ur][((c0 + 2) ^ ur_swz) * 8]) = make_uint2(q[4], q[5]);
            *reinterpret_cast<uint2*>(&sm.m.wt[ur][((c0 + 3) ^ ur_swz) * 8]) = make_uint2(q[6], q[7]);
            *reinterpret_cast<float2*>(&sm.m.ws[ur][2 * uj]) = make_float2(s0, s1);
            if constexpr (has_min16(WT)) {
                *reinterpret_cast<float2*>(&sm.m.wm[ur][2 * uj]) = make_float2(q2k_min0<WT>(raw), q2k_min1<WT>(raw));
            }
        };
        auto store_bt = [&](uint4 b0, uint4 b1, float2 bx, float2 bs) {
            const int c0 = 4 * uj;
            *reinterpret_cast<uint2*>(&sm.m.bt[ur][((c0 + 0) ^ ur_swz) * 8]) = make_uint2(b0.x, b0.y);
            *reinterpret_cast<uint2*>(&sm.m.bt[ur][((c0 + 1) ^ ur_swz) * 8]) = make_uint2(b0.z, b0.w);
            *reinterpret_cast<uint2*>(&sm.m.bt[ur][((c0 + 2) ^ ur_swz) * 8]) = make_uint2(b1.x, b1.y);
            *reinterpret_cast<uint2*>(&sm.m.bt[ur][((c0 + 3) ^ ur_swz) * 8]) = make_uint2(b1.z, b1.w);
            if (uj == 0) {
                sbx[ur] = bx;
                if constexpr (has_min(WT)) sbsum[ur] = bs;
            }
        };

        nw_barrier();
        if (tid < TP) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        nw_barrier();

        const uint8_t* brow = act + (size_t) srow[ur] * ACT_LD;
        auto load_b = [&](int s, uint4& b0, uint4& b1, float2& bx, float2& bs) {
            const uint8_t* bp = brow + (size_t) s * AB;
            const uint4* bq4 = reinterpret_cast<const uint4*>(bp + 32 * uj);
            b0 = bq4[0]; b1 = bq4[1];
            if (uj == 0) {
                bx = *reinterpret_cast<const float2*>(bp + 64);
                if constexpr (has_min(WT)) bs = *reinterpret_cast<const float2*>(bp + 72);
                else bs = make_float2(0.0f, 0.0f);
            }
        };
        uint4 b0, b1;
        float2 bx = make_float2(0.0f, 0.0f), bs = make_float2(0.0f, 0.0f);
        load_b(0, b0, b1, bx, bs);
        put_wt(raw);
        store_bt(b0, b1, bx, bs);
        if (NS > 1) {
            load_unit<WT>(unit(1), sub(1), raw);
            load_b(1, b0, b1, bx, bs);
        }

        const bool on = 64 * wn < nrows;
        const int n_nt = on ? min(4, (nrows - 64 * wn + 15) >> 4) : 0;
        const int br_base = 64 * wn + l16;
        float acc[2][4][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = 0.0f;

        const nw_i8 magic_v = nw_i8{MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC};
#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            nw_barrier();
            if (on) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k0 = ((4 * h + hi) ^ l16_swz) * 8;
                    const int k1 = ((4 * h + 2 + hi) ^ l16_swz) * 8;
                    const nw_ab A0_0 = nw_v(*reinterpret_cast<const uint2*>(&sm.m.wt[ar0][k0]));
                    const nw_ab A1_0 = nw_v(*reinterpret_cast<const uint2*>(&sm.m.wt[ar0][k1]));
                    const nw_ab A0_1 = nw_v(*reinterpret_cast<const uint2*>(&sm.m.wt[ar1][k0]));
                    const nw_ab A1_1 = nw_v(*reinterpret_cast<const uint2*>(&sm.m.wt[ar1][k1]));
                    float w0_0[8], w1_0[8], w0_1[8], w1_1[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float2 sw0 = *reinterpret_cast<const float2*>(&sm.m.ws[rb0 + NW_DROW(i, hi)][2 * h]);
                        const float2 sw1 = *reinterpret_cast<const float2*>(&sm.m.ws[rb1 + NW_DROW(i, hi)][2 * h]);
                        w0_0[i] = sw0.x; w1_0[i] = sw0.y;
                        w0_1[i] = sw1.x; w1_1[i] = sw1.y;
                    }
                    float wm0_0[8], wm1_0[8], wm0_1[8], wm1_1[8];
                    if constexpr (has_min16(WT)) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 sm0 = *reinterpret_cast<const float2*>(&sm.m.wm[rb0 + NW_DROW(i, hi)][2 * h]);
                            const float2 sm1 = *reinterpret_cast<const float2*>(&sm.m.wm[rb1 + NW_DROW(i, hi)][2 * h]);
                            wm0_0[i] = sm0.x; wm1_0[i] = sm0.y;
                            wm0_1[i] = sm1.x; wm1_1[i] = sm1.y;
                        }
                    }
                    auto do_nt = [&](int nt) {
                        const int br = br_base + 16 * nt;
                        const nw_ab B0 = nw_v(*reinterpret_cast<const uint2*>(&sm.m.bt[br][k0]));
                        const nw_ab B1 = nw_v(*reinterpret_cast<const uint2*>(&sm.m.bt[br][k1]));
                        const float2 bxf = sbx[br];
                        const float dx = h ? bxf.y : bxf.x;
                        const float bsm = has_min(WT) ? (h ? sbsum[br].y : sbsum[br].x) : 0.0f;
                        if constexpr (K16) {
                            const nw_i8 d0_0 = nw_wmma(A0_0, B0, magic_v), d1_0 = nw_wmma(A1_0, B1, magic_v);
                            const nw_i8 d0_1 = nw_wmma(A0_1, B0, magic_v), d1_1 = nw_wmma(A1_1, B1, magic_v);
                            float bu0 = 0.0f, bu1 = 0.0f;
                            if constexpr (has_min16(WT)) {
                                int s0i = __dp4a(B0[0], 0x01010101, __dp4a(B0[1], 0x01010101, 0));
                                int s1i = __dp4a(B1[0], 0x01010101, __dp4a(B1[1], 0x01010101, 0));
                                s0i += __shfl_xor_sync(0xffffffffu, s0i, 16);
                                s1i += __shfl_xor_sync(0xffffffffu, s1i, 16);
                                bu0 = (float) s0i;
                                bu1 = (float) s1i;
                            }
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                float v0 = fmaf(w1_0[i], dotf(d1_0[i]), w0_0[i] * dotf(d0_0[i]));
                                float v1 = fmaf(w1_1[i], dotf(d1_1[i]), w0_1[i] * dotf(d0_1[i]));
                                if constexpr (has_min16(WT)) {
                                    v0 = fmaf(wm1_0[i], bu1, fmaf(wm0_0[i], bu0, v0));
                                    v1 = fmaf(wm1_1[i], bu1, fmaf(wm0_1[i], bu0, v1));
                                }
                                acc[0][nt][i] = fmaf(dx, v0, acc[0][nt][i]);
                                acc[1][nt][i] = fmaf(dx, v1, acc[1][nt][i]);
                            }
                        } else {
                            const nw_i8 d0 = nw_wmma(A1_0, B1, nw_wmma(A0_0, B0, magic_v));
                            const nw_i8 d1 = nw_wmma(A1_1, B1, nw_wmma(A0_1, B0, magic_v));
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                acc[0][nt][i] = fmaf(w0_0[i] * dx, dotf(d0[i]), acc[0][nt][i]);
                                acc[1][nt][i] = fmaf(w0_1[i] * dx, dotf(d1[i]), acc[1][nt][i]);
                                if constexpr (has_min(WT)) {
                                    acc[0][nt][i] = fmaf(w1_0[i] * dx, bsm, acc[0][nt][i]);
                                    acc[1][nt][i] = fmaf(w1_1[i] * dx, bsm, acc[1][nt][i]);
                                }
                            }
                        }
                    };
                    if (n_nt == 4) {
                        do_nt(0); do_nt(1); do_nt(2); do_nt(3);
                    } else {
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            if (nt < n_nt) do_nt(nt);
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                nw_barrier();
                put_wt(raw);
                store_bt(b0, b1, bx, bs);
                if (s + 2 < NS) {
                    load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                    load_b(s + 2, b0, b1, bx, bs);
                }
            }
        }

        if constexpr (GU) {
            for (int hr = 0; hr < 2; ++hr) {
                const int rbase_h = 64 * hr;
                if (rbase_h >= nrows) break;
                const int nrh = min(kTileRows, nrows - rbase_h);
                nw_barrier();
                if (wn == hr) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int r = 16 * nt + l16;
                            if (r < nrh) {
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float gt = acc[mt][nt][2 * j], up = acc[mt][nt][2 * j + 1];
                                    sm.hs[r][16 * wm + 8 * mt + 4 * hi + j] = gt / (1.0f + __expf(-gt)) * up;
                                }
                            }
                        }
                }
                nw_barrier();
                if (tid < 2 * kTileRows) {
                    const int r = tid >> 1, hh = tid & 1;
                    if (r < nrh) {
                        float am = 0.0f;
#pragma unroll 8
                        for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(sm.hs[r][32 * hh + j]));
                        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                        uint8_t* o = out + (size_t) (row0 + rbase_h + r) * H_ROW_BYTES + (size_t) fb * AB;
                        uint32_t wd[8] = {};
                        int csum = 0;
#pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            const int c = __float2int_rn(sm.hs[r][32 * hh + j] * inv);
                            csum += c;
                            wd[j >> 2] |= (uint32_t) (uint8_t) (int8_t) c << (8 * (j & 3));
                        }
                        uint4* o4 = reinterpret_cast<uint4*>(o + 32 * hh);
                        o4[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                        o4[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                        *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f;
                        *reinterpret_cast<float*>(o + 72 + 4 * hh) = (float) csum;
                    }
                }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int r = 64 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            const size_t col = (size_t) rbase + 32 * wm + 16 * mt + 8 * hi;
                            if constexpr (D16) {
                                uint32_t hw_o[4];
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const float v0 = fminf(fmaxf(acc[mt][nt][2 * j], -65504.0f), 65504.0f);
                                    const float v1 = fminf(fmaxf(acc[mt][nt][2 * j + 1], -65504.0f), 65504.0f);
                                    hw_o[j] = nh_pack(v0, v1);
                                }
                                *reinterpret_cast<uint4*>(reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + col) =
                                    make_uint4(hw_o[0], hw_o[1], hw_o[2], hw_o[3]);
                            } else {
                                float4* d4 = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col);
                                d4[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                                d4[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
                            }
                        }
                    }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}

template <int T, bool GU, bool D16 = false>
int nw12_blocks_wgp() {
    static const int v = [] {
        hipFuncAttributes fa{};
        if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_w12p_kernel<T, GU, D16>)) != hipSuccess || fa.numRegs <= 0) {
            (void) hipGetLastError();
            return 2;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_w12p_kernel<T, GU, D16>, NW_THREADS, 0) != hipSuccess || o < 1) {
            (void) hipGetLastError();
            o = 1;
        }
        return std::min(6, std::max(2, o * 2));
    }();
    return v;
}
