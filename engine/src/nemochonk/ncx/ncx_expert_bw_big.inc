// ncx_expert_bw_big.inc - sm_120 block-scaled prefill experts for BIG chunks (sp-basalt-pp lane).
//
// k_bw_mm (ncx_expert_bw.inc) works on items of up to 16 pairs of one expert: with a 4096-token chunk an expert has ~80 pairs, so its weights are decoded
// (and, for S3_K / E8P, looked up in the tables) five times over, and the activation tile is reloaded for every 256 weight rows. The big variant here
// takes up to 64 pairs of one expert per CTA (8 token tiles of n8): a warp decodes its 16 weight rows of one k32 block ONCE and feeds them to all 8 token
// tiles, so the decode work and the LUT traffic per MMA drop 4x and the accumulators (8 tiles x 4 floats) stay in registers.
//   CTA = 128 weight rows x up to 64 pairs, 8 warps, one 16-row tile per warp, K walked in tiles of TK (384 for w1, 256 for w2) staged in shared memory
//   with a register prefetch of the next tile; the same mma (kind::mxf8f6f4, UE8M0 scales, e2m1 / e4m3 weights) and the same fragment layout, codec
//   decode, scale handling and activation planes as k_bw_mm, so the result of a pair is the same as the small kernel's up to the fp32 summation order.
//   Experts with fewer than NCX_BIG_MIN pairs keep the small kernel (their own, smaller item list; both lists come from k_group_pairs_big).
// Design reference (ideas only, no code): Basalt v0.9.0 src/prefill/moe_mxfp8.cu, which runs one 128-token x 128-row tile per CTA over the whole chunk's
// rows of an expert (MIT, jesdga95/basalt, see THIRD_PARTY_LICENSES).
// NCX_BW_BIG=0 turns it off (small kernel only).

#define NCX_BIG_NTT 8
#define NCX_BIG_PAIRS (8 * NCX_BIG_NTT)
#ifndef NCX_BIG_MIN
#define NCX_BIG_MIN 24
#endif

// Two item lists from the same counting sort as k_group_pairs (start[e] is the same prefix sum, so `order` is shared): experts with >= NCX_BIG_MIN pairs
// in items of up to 64 pairs (big list), the others in items of up to 16 (small list, for k_bw_mm). Each list: expert, first slot in order, count.
__global__ void k_group_pairs_big(const int* __restrict__ ids, const int* __restrict__ pl, int np, int* __restrict__ bl_e, int* __restrict__ bl_s, int* __restrict__ bl_c,
                                  int* __restrict__ sl_e, int* __restrict__ sl_s, int* __restrict__ sl_c, int* __restrict__ nbs) {
    __shared__ int cnt[512], start[512], bst[512], sst[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) atomicAdd(&cnt[ids[pl ? pl[i] : i]], 1);
    __syncthreads();
    if (tid == 0) {
        int s = 0, nb = 0, ns = 0;
        for (int e = 0; e < 512; ++e) {
            start[e] = s;
            s += cnt[e];
            if (cnt[e] >= NCX_BIG_MIN) { bst[e] = nb; nb += (cnt[e] + NCX_BIG_PAIRS - 1) / NCX_BIG_PAIRS; }
            else { sst[e] = ns; ns += (cnt[e] + NCX_GPC - 1) / NCX_GPC; }
        }
        nbs[0] = nb;
        nbs[1] = ns;
    }
    __syncthreads();
    for (int e = tid; e < 512; e += blockDim.x) {
        const int c = cnt[e];
        if (c >= NCX_BIG_MIN) {
            for (int k = 0; k * NCX_BIG_PAIRS < c; ++k) {
                bl_e[bst[e] + k] = e;
                bl_s[bst[e] + k] = start[e] + k * NCX_BIG_PAIRS;
                bl_c[bst[e] + k] = min(NCX_BIG_PAIRS, c - k * NCX_BIG_PAIRS);
            }
        } else {
            for (int k = 0; k * NCX_GPC < c; ++k) {
                sl_e[sst[e] + k] = e;
                sl_s[sst[e] + k] = start[e] + k * NCX_GPC;
                sl_c[sst[e] + k] = min(NCX_GPC, c - k * NCX_GPC);
            }
        }
    }
}

template <int CODEC, bool W2>
struct BwBigShape {
    static constexpr int ROWS = W2 ? 768 : 4096, COLS = W2 ? 4096 : 768;
    static constexpr int TK = W2 ? 256 : 384, NKT = COLS / TK, KBT = TK / 32, XP = TK + 32;
    static constexpr int SBB = CODEC == DC_E8P ? 70 : 102;
    static constexpr int NV = TK / 64;  // 16-byte activation vectors a thread moves per k tile: 64 tokens x TK / 16 / 256
    static constexpr int XA_BYTES = NCX_BIG_PAIRS * XP, XS_BYTES = NCX_BIG_PAIRS * 16;  // scale bytes of one k tile: KBT <= 12 per token, 16 reserved
    static constexpr int TAB_BYTES = CODEC == DC_S3 ? 16384 : (CODEC == DC_E8P ? 2048 : 0);
    static constexpr int SMEM = XA_BYTES + XS_BYTES + TAB_BYTES;
};

// W1 (W2 = false): h[p][r] = dot(row r of w1 (4096 x 768), x_p); W2: y[p][r] = dot(row r of w2 (768 x 4096), a_p) for up to 64 pairs p of one expert.
// grid (ROWS / 128, items), 256 threads, dynamic shared memory BwBigShape::SMEM.
template <int CODEC, bool W2>
__global__ void __launch_bounds__(256, 2) k_bw_mm_big(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                      const int* __restrict__ wl_c, const int* __restrict__ ng, const uint8_t* __restrict__ aq, const uint8_t* __restrict__ asb,
                                                      float* __restrict__ out) {
    using S = BwBigShape<CODEC, W2>;
    constexpr int NTT = NCX_BIG_NTT, NTOK = NCX_BIG_PAIRS, ROWS = S::ROWS, COLS = S::COLS, TK = S::TK, NKT = S::NKT, KBT = S::KBT, XP = S::XP, SBB = S::SBB, NV = S::NV;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr || (W2 ? d.c2 : d.c1) != CODEC || !ncx_bw_ok(d)) return;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* xa = smem;
    uint8_t* xsm = smem + S::XA_BYTES;
    uint32_t* tabs = reinterpret_cast<uint32_t*>(smem + S::XA_BYTES + S::XS_BYTES);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if constexpr (CODEC == DC_S3) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) reinterpret_cast<uint4*>(tabs)[tid + 256 * i] = reinterpret_cast<const uint4*>(g_bw_s3lut)[tid + 256 * i];
    } else if constexpr (CODEC == DC_E8P) {
        reinterpret_cast<uint2*>(tabs)[tid] = g_bw_e8t[tid];
    }
    const uint8_t* base = d.base + (W2 ? d.w2off : 0);
    const int rowA = blockIdx.x * 128 + warp * 16 + g, rowB = rowA + 8;
    const uint8_t *wA, *wB, *srow = nullptr;
    if constexpr (CODEC == DC_MX) {
        wA = base + (size_t)rowA * (COLS / 2) + 4 * t;
        wB = base + (size_t)rowB * (COLS / 2) + 4 * t;
        srow = base + (size_t)ROWS * (COLS / 2) + (size_t)((t & 1) ? rowB : rowA) * (COLS / 32);
    } else {
        wA = base + (size_t)rowA * (COLS / 256) * SBB;
        wB = base + (size_t)rowB * (COLS / 256) * SBB;
    }
    // the activation rows this thread moves: vector v of tile kt is token (tid + 256 v) / (TK / 16), 16-byte column (tid + 256 v) % (TK / 16)
    int pv[NV];
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        const int q = (tid + 256 * v) / (TK / 16);
        pv[v] = q < cnt ? order[s0 + q] : -1;
    }
    int ps = -1;  // the scale bytes this thread moves (threads 0..63: token tid)
    if (tid < NTOK) ps = tid < cnt ? order[s0 + tid] : -1;
    uint4 pf[NV];
    uint32_t pfs[KBT / 4];
    auto fetch = [&](int kt) {
        #pragma unroll
        for (int v = 0; v < NV; ++v) {
            const int c4 = (tid + 256 * v) % (TK / 16);
            pf[v] = pv[v] >= 0 ? *reinterpret_cast<const uint4*>(aq + (size_t)pv[v] * 8192 + kt * TK + c4 * 16) : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int j = 0; j < KBT / 4; ++j)
            pfs[j] = (tid < NTOK && ps >= 0) ? *reinterpret_cast<const uint32_t*>(asb + (size_t)ps * 128 + kt * KBT + 4 * j) : 0x7f7f7f7fu;
    };
    float c[NTT][4];
    #pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
        #pragma unroll
        for (int e = 0; e < 4; ++e) c[nt][e] = 0.f;
    const int nta = (cnt + 7) >> 3;  // active n8 tiles (uniform in the CTA)
    fetch(0);
    #pragma unroll 1
    for (int kt = 0; kt < NKT; ++kt) {
        __syncthreads();
        #pragma unroll
        for (int v = 0; v < NV; ++v) {
            const int i = tid + 256 * v;
            *reinterpret_cast<uint4*>(xa + (i / (TK / 16)) * XP + (i % (TK / 16)) * 16) = pf[v];
        }
        if (tid < NTOK) {
            #pragma unroll
            for (int j = 0; j < KBT / 4; ++j) *reinterpret_cast<uint32_t*>(xsm + tid * 16 + 4 * j) = pfs[j];
        }
        if (kt + 1 < NKT) fetch(kt + 1);
        __syncthreads();
        if constexpr (CODEC == DC_MX) {
            #pragma unroll 1
            for (int k4 = 0; k4 < KBT / 4; ++k4) {
                const int kbg = kt * KBT + k4 * 4;
                uint32_t wa[4], wb[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wa[j] = *reinterpret_cast<const uint32_t*>(wA + (kbg + j) * 16);
                    wb[j] = *reinterpret_cast<const uint32_t*>(wB + (kbg + j) * 16);
                }
                const uint32_t sw = bw_fix_scales(*reinterpret_cast<const uint32_t*>(srow + kbg));
                uint32_t sbw[NTT];
                #pragma unroll
                for (int nt = 0; nt < NTT; ++nt) sbw[nt] = nt < nta ? *reinterpret_cast<const uint32_t*>(xsm + (nt * 8 + g) * 16 + k4 * 4) : 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int kb = k4 * 4 + j;
                    const uint32_t a0 = bw_fp4x4(wa[j] & 0xFFFFu), a1 = bw_fp4x4(wb[j] & 0xFFFFu), a2 = bw_fp4x4(wa[j] >> 16), a3 = bw_fp4x4(wb[j] >> 16);
                    const uint32_t sa = (sw >> (8 * j)) & 255u;
                    #pragma unroll
                    for (int nt = 0; nt < NTT; ++nt) {
                        if (nt < nta) {
                            const uint2 x = *reinterpret_cast<const uint2*>(xa + (nt * 8 + g) * XP + kb * 32 + 8 * t);
                            bw_mma<true>(c[nt], a0, a1, a2, a3, x.x, x.y, sa, (sbw[nt] >> (8 * j)) & 255u);
                        }
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int grp = 0; grp < KBT / 2; ++grp) {  // 64 weights = 2 blocks of 32 = one sub-scale of the superblock
                const int kbg = kt * KBT + grp * 2;
                const int sbi = kbg >> 3, kbl = kbg & 7;
                const uint8_t* sA = wA + (size_t)sbi * SBB;
                const uint8_t* sB = wB + (size_t)sbi * SBB;
                const float sc = CODEC == DC_S3 ? (0.5f / 255.0f) : (1.0f / 255.0f);
                const float effA = ld_half_le(sA) * (float)sA[2 + (kbl >> 1)] * sc;
                const float effB = ld_half_le(sB) * (float)sB[2 + (kbl >> 1)] * sc;
                float tmp[NTT][4];
                #pragma unroll
                for (int nt = 0; nt < NTT; ++nt)
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) tmp[nt][e] = 0.f;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int kb = grp * 2 + j;
                    const int ch = (kbl + j) * 4 + t;  // 8-weight chunk of the superblock
                    const uint32_t ra = *reinterpret_cast<const uint16_t*>(sA + 6 + 2 * ch);
                    const uint32_t rb = *reinterpret_cast<const uint16_t*>(sB + 6 + 2 * ch);
                    uint32_t a0, a1, a2, a3;
                    if constexpr (CODEC == DC_S3) {
                        const uint32_t ha = sA[70 + ch], hb = sB[70 + ch];
                        a0 = tabs[(ra & 0xFFu) | ((ha & 0xFu) << 8)];
                        a2 = tabs[((ra >> 8) & 0xFFu) | ((ha >> 4) << 8)];
                        a1 = tabs[(rb & 0xFFu) | ((hb & 0xFu) << 8)];
                        a3 = tabs[((rb >> 8) & 0xFFu) | ((hb >> 4) << 8)];
                    } else {
                        const uint2 ma = *reinterpret_cast<const uint2*>(&tabs[2 * (ra & 255u)]), mb = *reinterpret_cast<const uint2*>(&tabs[2 * (rb & 255u)]);
                        const uint32_t sga = ra >> 8, sgb = rb >> 8;
                        a0 = ma.x | ((((sga & 15u) * 0x00204081u) & 0x01010101u) << 7);
                        a2 = ma.y | (((((sga >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 7);
                        a1 = mb.x | ((((sgb & 15u) * 0x00204081u) & 0x01010101u) << 7);
                        a3 = mb.y | (((((sgb >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 7);
                    }
                    #pragma unroll
                    for (int nt = 0; nt < NTT; ++nt) {
                        if (nt < nta) {
                            const uint2 x = *reinterpret_cast<const uint2*>(xa + (nt * 8 + g) * XP + kb * 32 + 8 * t);
                            const uint32_t sb = xsm[(nt * 8 + g) * 16 + kb];
                            bw_mma<false>(tmp[nt], a0, a1, a2, a3, x.x, x.y, 0x7f7f7f7fu, sb);
                        }
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < NTT; ++nt) {
                    c[nt][0] = fmaf(tmp[nt][0], effA, c[nt][0]);
                    c[nt][1] = fmaf(tmp[nt][1], effA, c[nt][1]);
                    c[nt][2] = fmaf(tmp[nt][2], effB, c[nt][2]);
                    c[nt][3] = fmaf(tmp[nt][3], effB, c[nt][3]);
                }
            }
        }
    }
    // C: c[nt][0,1] = weight row rowA, tokens nt*8 + 2t, +1; c[nt][2,3] = weight row rowB
    #pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int slot = nt * 8 + 2 * t + e;
            if (slot < cnt) {
                float* o = out + (size_t)order[s0 + slot] * ROWS;
                o[rowA] = c[nt][e];
                o[rowB] = c[nt][2 + e];
            }
        }
}

struct BwBigScratch {
    int* lists = nullptr;  // bl_e | bl_s | bl_c | sl_e | sl_s | sl_c, each cap2 ints; then nb, ns
    int cap2 = 0;
};
static BwBigScratch g_bwb;
static int g_bw_big_env = -1;  // NCX_BW_BIG: 0 off (default on)
static bool g_bw_big_attr[16] = {};

// Builds the two item lists of a launch (the order array comes from k_group_pairs, which ran before). false: no scratch / disabled -> small kernel only.
static bool ncx_bw_big_prepare(const int* d_ids, const int* d_pairs, int np, cudaStream_t st) {
    if (g_bw_big_env < 0) { const char* v = std::getenv("NCX_BW_BIG"); g_bw_big_env = (v && std::atoi(v) == 0) ? 0 : 1; }
    if (!g_bw_big_env || np < 2 * NCX_BIG_MIN) return false;
    const int cap2 = 512 + (np + NCX_GPC - 1) / NCX_GPC;
    if (cap2 > g_bwb.cap2) {
        if (g_bwb.lists) cudaFree(g_bwb.lists);
        g_bwb = BwBigScratch{};
        const int c2 = std::max(cap2, 512 + (1 << 15) / NCX_GPC);
        if (cudaMalloc(&g_bwb.lists, ((size_t)6 * c2 + 2) * 4) != cudaSuccess) { (void)cudaGetLastError(); g_bwb = BwBigScratch{}; return false; }
        g_bwb.cap2 = c2;
    }
    int bbdev = 0;
    cudaGetDevice(&bbdev);
    bbdev &= 15;
    if (!g_bw_big_attr[bbdev]) {
        cudaFuncSetAttribute(k_bw_mm_big<DC_MX, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_MX, false>::SMEM);
        cudaFuncSetAttribute(k_bw_mm_big<DC_S3, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_S3, false>::SMEM);
        cudaFuncSetAttribute(k_bw_mm_big<DC_E8P, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_E8P, false>::SMEM);
        cudaFuncSetAttribute(k_bw_mm_big<DC_MX, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_MX, true>::SMEM);
        cudaFuncSetAttribute(k_bw_mm_big<DC_S3, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_S3, true>::SMEM);
        cudaFuncSetAttribute(k_bw_mm_big<DC_E8P, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_E8P, true>::SMEM);
        g_bw_big_attr[bbdev] = true;
    }
    int* L = g_bwb.lists;
    const int c2 = g_bwb.cap2;
    k_group_pairs_big<<<1, 1024, 0, st>>>(d_ids, d_pairs, np, L, L + c2, L + 2 * c2, L + 3 * c2, L + 4 * c2, L + 5 * c2, L + 6 * c2);
    return true;
}

// One matrix (W2 false: w1, true: w2) for all three codecs: the big items on k_bw_mm_big, the rest (or everything when `big` is false) on k_bw_mm.
static void ncx_bw_mm_all(bool big, bool W2, const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c, const int* ng, int need2, int np,
                          const uint8_t* aq8, const uint8_t* as8, float* out, cudaStream_t st) {
    const int rows = W2 ? 768 : 4096;
    const int* se = wl_e; const int* ss = wl_s; const int* sc = wl_c; const int* sn = ng;
    if (big) {
        const int c2 = g_bwb.cap2;
        const int* L = g_bwb.lists;
        const int* bn = L + 6 * c2;
        se = L + 3 * c2; ss = L + 4 * c2; sc = L + 5 * c2; sn = L + 6 * c2 + 1;
        const int needb = 512 + (np + NCX_BIG_PAIRS - 1) / NCX_BIG_PAIRS;
        const dim3 gb(rows / 128, needb);
        if (W2) {
            k_bw_mm_big<DC_MX, true><<<gb, 256, BwBigShape<DC_MX, true>::SMEM, st>>>(tab, order, L, L + c2, L + 2 * c2, bn, aq8, as8, out);
            k_bw_mm_big<DC_S3, true><<<gb, 256, BwBigShape<DC_S3, true>::SMEM, st>>>(tab, order, L, L + c2, L + 2 * c2, bn, aq8, as8, out);
            k_bw_mm_big<DC_E8P, true><<<gb, 256, BwBigShape<DC_E8P, true>::SMEM, st>>>(tab, order, L, L + c2, L + 2 * c2, bn, aq8, as8, out);
        } else {
            k_bw_mm_big<DC_MX, false><<<gb, 256, BwBigShape<DC_MX, false>::SMEM, st>>>(tab, order, L, L + c2, L + 2 * c2, bn, aq8, as8, out);
            k_bw_mm_big<DC_S3, false><<<gb, 256, BwBigShape<DC_S3, false>::SMEM, st>>>(tab, order, L, L + c2, L + 2 * c2, bn, aq8, as8, out);
            k_bw_mm_big<DC_E8P, false><<<gb, 256, BwBigShape<DC_E8P, false>::SMEM, st>>>(tab, order, L, L + c2, L + 2 * c2, bn, aq8, as8, out);
        }
    }
    const dim3 gs(rows / NCX_BW_ROWS_PER_BLOCK, need2);
    if (W2) {
        k_bw_mm<DC_MX, true><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, aq8, as8, out);
        k_bw_mm<DC_S3, true><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, aq8, as8, out);
        k_bw_mm<DC_E8P, true><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, aq8, as8, out);
    } else {
        k_bw_mm<DC_MX, false><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, aq8, as8, out);
        k_bw_mm<DC_S3, false><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, aq8, as8, out);
        k_bw_mm<DC_E8P, false><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, aq8, as8, out);
    }
}
