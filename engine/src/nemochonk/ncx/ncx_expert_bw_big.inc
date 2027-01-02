// ncx_expert_bw_big.inc - sm_120 block-scaled prefill experts for BIG chunks (M2: BT4=96 / 2 CTAs/SM, 1D expert-major grid, compile-time LiveMT, fused W1 epilogue).
//
// Shape:
//   - X2 = false: NTT = 12 (BT4 = 96 pairs/CTA), TK = 256 (NKT = 3 for W1, 16 for W2), XP = 272 (bank-conflict-free uint2 loads).
//     SMEM = 96*272 + 96*8 + TAB = 26.25 KiB (MX), 28.25 KiB (E8P), 42.25 KiB (S3) -> <= 44 KiB = 2 CTAs/SM on sm_120 (100 KiB SMEM)!
//   - X2 = true:  NTT = 6  (48 pairs/CTA x 2 planes = 96 SMEM rows), TK = 256, XP = 272 -> identical <= 44 KiB SMEM = 2 CTAs/SM!
//   - W1 fuses clamped relu^2 + optional FWHT128 + 32-col MXFP8 quant directly into the epilogue (zero FP32 h[P, 4096] DRAM round-trip!).
//   - S3_K / E8P decode both 32-k halves of a 64-k sub-scale once and accumulate into a single 4-reg tmp[4] per token tile (saves 44 regs/thread -> 2 CTAs/SM!).
//   - Compile-time FULL_TILE dispatch removes inner `if (nt < nta)` predicates for full tiles.
// NCX_BW_BIG=0 turns it off (small kernel only).

#ifndef NCX_BIG_MIN
#define NCX_BIG_MIN 24
#endif

__global__ void k_group_pairs_big(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np, int bigp, int* __restrict__ bl_e, int* __restrict__ bl_s, int* __restrict__ bl_c,
                                  int* __restrict__ sl_e, int* __restrict__ sl_s, int* __restrict__ sl_c, int* __restrict__ nbs) {
    __shared__ int cnt[512], start[512], bst[512], sst[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[pl ? pl[i] : i];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, nb = 0, ns = 0;
        for (int e = 0; e < 512; ++e) {
            start[e] = s;
            s += cnt[e];
            if (cnt[e] >= NCX_BIG_MIN) { bst[e] = nb; nb += (cnt[e] + bigp - 1) / bigp; }
            else { sst[e] = ns; ns += (cnt[e] + 15) / 16; }
        }
        nbs[0] = nb;
        nbs[1] = ns;
    }
    __syncthreads();
    for (int e = tid; e < 512; e += blockDim.x) {
        const int c = cnt[e];
        if (c >= NCX_BIG_MIN) {
            for (int k = 0; k * bigp < c; ++k) {
                bl_e[bst[e] + k] = e;
                bl_s[bst[e] + k] = start[e] + k * bigp;
                bl_c[bst[e] + k] = min(bigp, c - k * bigp);
            }
        } else {
            for (int k = 0; k * 16 < c; ++k) {
                sl_e[sst[e] + k] = e;
                sl_s[sst[e] + k] = start[e] + k * 16;
                sl_c[sst[e] + k] = min(16, c - k * 16);
            }
        }
    }
}

template <int CODEC, bool W2, bool X2>
struct BwBigShape {
    static constexpr int ROWS = W2 ? 768 : 4096, COLS = W2 ? 4096 : 768;
    static constexpr int NTT = X2 ? 6 : 12, NTOK = 8 * NTT;  // 96 pairs (X2=false) or 48 pairs x 2 planes (X2=true)
    static constexpr int TK = 256, NKT = COLS / TK, KBT = TK / 32, XP = TK + 16;  // 272 B stride -> bank-conflict-free uint2 loads
    static constexpr int SBB = CODEC == DC_E8P ? 70 : 102;
    static constexpr int NV = (96 * (TK / 16)) / 256;  // exact 6 uint4 vectors/thread/k-tile
    static constexpr int XA_BYTES = 96 * XP, XS_BYTES = NTOK * 8;  // KBT == 8 scale bytes per token
    static constexpr int TAB_BYTES = CODEC == DC_S3 ? 16384 : (CODEC == DC_E8P ? 2048 : 0);
    static constexpr int SMEM = XA_BYTES + XS_BYTES + TAB_BYTES;  // <= 43,264 B -> 2 CTAs/SM on sm_120
};

// Compile-time inner K-step helper: FULL_TILE=true eliminates all `nt < nta` runtime branches inside the MMA loop.
template <int CODEC, bool X2, int NTT, int KBT, int XP, int PLANE, int SBB, bool FULL_TILE>
__device__ __forceinline__ void bw_big_kstep(int kt, int nta, int g, int t, const uint8_t* __restrict__ wA, const uint8_t* __restrict__ wB,
                                             const uint8_t* __restrict__ srow, const uint8_t* __restrict__ xa, const uint8_t* __restrict__ xsm,
                                             const uint32_t* __restrict__ tabs, float (&c)[NTT][4]) {
    if constexpr (CODEC == DC_MX) {
        #pragma unroll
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
            for (int nt = 0; nt < NTT; ++nt) {
                if constexpr (FULL_TILE) sbw[nt] = *reinterpret_cast<const uint32_t*>(xsm + (nt * 8 + g) * 8 + k4 * 4);
                else sbw[nt] = (nt < nta) ? *reinterpret_cast<const uint32_t*>(xsm + (nt * 8 + g) * 8 + k4 * 4) : 0u;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb = k4 * 4 + j;
                const uint32_t a0 = bw_fp4x4(wa[j] & 0xFFFFu), a1 = bw_fp4x4(wb[j] & 0xFFFFu), a2 = bw_fp4x4(wa[j] >> 16), a3 = bw_fp4x4(wb[j] >> 16);
                const uint32_t sa = (sw >> (8 * j)) & 255u;
                #pragma unroll
                for (int nt = 0; nt < NTT; ++nt) {
                    if (FULL_TILE || nt < nta) {
                        const uint8_t* xp = xa + (nt * 8 + g) * XP + kb * 32 + 8 * t;
                        const uint32_t sb = (sbw[nt] >> (8 * j)) & 255u;
                        const uint2 x = *reinterpret_cast<const uint2*>(xp);
                        bw_mma<true>(c[nt], a0, a1, a2, a3, x.x, x.y, sa, sb);
                        if constexpr (X2) {
                            const uint2 y = *reinterpret_cast<const uint2*>(xp + PLANE);
                            bw_mma<true>(c[nt], a0, a1, a2, a3, y.x, y.y, sa, sb > 4u ? sb - 4u : 0u);
                        }
                    }
                }
            }
        }
    } else {
        #pragma unroll 1
        for (int grp = 0; grp < KBT / 2; ++grp) {  // 64 weights = 2 blocks of 32 = one sub-scale
            const int kbg = kt * KBT + grp * 2;
            const int sbi = kbg >> 3, kbl = kbg & 7;
            const uint8_t* sA = wA + (size_t)sbi * SBB;
            const uint8_t* sB = wB + (size_t)sbi * SBB;
            const float sc = CODEC == DC_S3 ? (0.5f / 255.0f) : (1.0f / 255.0f);
            const float effA = ld_half_le(sA) * (float)sA[2 + (kbl >> 1)] * sc;
            const float effB = ld_half_le(sB) * (float)sB[2 + (kbl >> 1)] * sc;
            // Decode BOTH 32-k halves once, then sweep NTT using a single 4-reg tmp[4] (saves 44 regs/thread -> 2 CTAs/SM!)
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ch = (kbl + j) * 4 + t;
                const uint32_t ra = *reinterpret_cast<const uint16_t*>(sA + 6 + 2 * ch);
                const uint32_t rb = *reinterpret_cast<const uint16_t*>(sB + 6 + 2 * ch);
                if constexpr (CODEC == DC_S3) {
                    const uint32_t ha = sA[70 + ch], hb = sB[70 + ch];
                    a0[j] = tabs[(ra & 0xFFu) | ((ha & 0xFu) << 8)];
                    a2[j] = tabs[((ra >> 8) & 0xFFu) | ((ha >> 4) << 8)];
                    a1[j] = tabs[(rb & 0xFFu) | ((hb & 0xFu) << 8)];
                    a3[j] = tabs[((rb >> 8) & 0xFFu) | ((hb >> 4) << 8)];
                } else {
                    const uint2 ma = *reinterpret_cast<const uint2*>(&tabs[2 * (ra & 255u)]), mb = *reinterpret_cast<const uint2*>(&tabs[2 * (rb & 255u)]);
                    const uint32_t sga = ra >> 8, sgb = rb >> 8;
                    a0[j] = ma.x | ((((sga & 15u) * 0x00204081u) & 0x01010101u) << 7);
                    a2[j] = ma.y | (((((sga >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 7);
                    a1[j] = mb.x | ((((sgb & 15u) * 0x00204081u) & 0x01010101u) << 7);
                    a3[j] = mb.y | (((((sgb >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 7);
                }
            }
            const int kb0 = grp * 2;
            #pragma unroll
            for (int nt = 0; nt < NTT; ++nt) {
                if (FULL_TILE || nt < nta) {
                    float tmp[4] = {0.f, 0.f, 0.f, 0.f};
                    const uint8_t* xp0 = xa + (nt * 8 + g) * XP + kb0 * 32 + 8 * t;
                    const uint32_t sb0 = xsm[(nt * 8 + g) * 8 + kb0];
                    const uint32_t sb1 = xsm[(nt * 8 + g) * 8 + kb0 + 1];
                    const uint2 x0 = *reinterpret_cast<const uint2*>(xp0);
                    const uint2 x1 = *reinterpret_cast<const uint2*>(xp0 + 32);
                    bw_mma<false>(tmp, a0[0], a1[0], a2[0], a3[0], x0.x, x0.y, 0x7f7f7f7fu, sb0);
                    bw_mma<false>(tmp, a0[1], a1[1], a2[1], a3[1], x1.x, x1.y, 0x7f7f7f7fu, sb1);
                    if constexpr (X2) {
                        const uint2 y0 = *reinterpret_cast<const uint2*>(xp0 + PLANE);
                        const uint2 y1 = *reinterpret_cast<const uint2*>(xp0 + 32 + PLANE);
                        bw_mma<false>(tmp, a0[0], a1[0], a2[0], a3[0], y0.x, y0.y, 0x7f7f7f7fu, sb0 > 4u ? sb0 - 4u : 0u);
                        bw_mma<false>(tmp, a0[1], a1[1], a2[1], a3[1], y1.x, y1.y, 0x7f7f7f7fu, sb1 > 4u ? sb1 - 4u : 0u);
                    }
                    c[nt][0] = fmaf(tmp[0], effA, c[nt][0]);
                    c[nt][1] = fmaf(tmp[1], effA, c[nt][1]);
                    c[nt][2] = fmaf(tmp[2], effB, c[nt][2]);
                    c[nt][3] = fmaf(tmp[3], effB, c[nt][3]);
                }
            }
        }
    }
}

// 1D expert-major grid: (ROWS / 128) * needb blocks, 256 threads (2 CTAs/SM), dynamic smem BwBigShape::SMEM.
template <int CODEC, bool W2, bool X2>
__global__ void __launch_bounds__(256, 2) k_bw_mm_big(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                      const int* __restrict__ wl_c, const int* __restrict__ ng, const uint8_t* __restrict__ in_q, const uint8_t* __restrict__ in_s,
                                                      int K10, float clamp_scale, uint8_t* __restrict__ out_aq, uint8_t* __restrict__ out_as, float* __restrict__ out_y) {
    using S = BwBigShape<CODEC, W2, X2>;
    constexpr int NTT = S::NTT, NTOK = S::NTOK, ROWS = S::ROWS, COLS = S::COLS, TK = S::TK, NKT = S::NKT, KBT = S::KBT, XP = S::XP, NV = S::NV;
    constexpr int PLANE = NTOK * XP;
    constexpr int VP = NTOK * (TK / 16);
    const int it = W2 ? (blockIdx.x / 6) : (blockIdx.x >> 5);
    const int rtile = W2 ? (blockIdx.x - it * 6) : (blockIdx.x & 31);
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr || (W2 ? d.c2 : d.c1) != CODEC || !ncx_bw_ok(d)) return;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* xa = smem;
    uint8_t* xsm = smem + S::XA_BYTES;
    [[maybe_unused]] uint32_t* tabs = reinterpret_cast<uint32_t*>(smem + S::XA_BYTES + S::XS_BYTES);
    const int cnt = wl_c[it], s0 = wl_s[it];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int var = d.flags & 1;
    if constexpr (CODEC == DC_S3) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) reinterpret_cast<uint4*>(tabs)[tid + 256 * i] = reinterpret_cast<const uint4*>(g_bw_s3lut)[tid + 256 * i];
    } else if constexpr (CODEC == DC_E8P) {
        reinterpret_cast<uint2*>(tabs)[tid] = g_bw_e8t[tid];
    }
    const uint8_t* base = d.base + (W2 ? d.w2off : 0);
    const int rowA = rtile * 128 + warp * 16 + g, rowB = rowA + 8;
    [[maybe_unused]] const uint8_t* srow = nullptr;
    const uint8_t *wA, *wB;
    if constexpr (CODEC == DC_MX) {
        wA = base + (size_t)rowA * (COLS / 2) + 4 * t;
        wB = base + (size_t)rowB * (COLS / 2) + 4 * t;
        srow = base + (size_t)ROWS * (COLS / 2) + (size_t)((t & 1) ? rowB : rowA) * (COLS / 32);
    } else {
        wA = base + (size_t)rowA * (COLS / 256) * S::SBB;
        wB = base + (size_t)rowB * (COLS / 256) * S::SBB;
    }
    int pv[NV];
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        const int i = tid + 256 * v;
        const int rem = X2 ? i % VP : i;
        const int q = rem / (TK / 16);
        if (q < cnt) {
            const int p = order[s0 + q];
            pv[v] = W2 ? p : (p / K10);
        } else {
            pv[v] = -1;
        }
    }
    int ps = -1;
    if (tid < NTOK && tid < cnt) {
        const int p = order[s0 + tid];
        ps = W2 ? p : (p / K10);
    }
    uint4 pf[NV];
    uint2 pfs;
    auto fetch = [&](int kt) {
        #pragma unroll
        for (int v = 0; v < NV; ++v) {
            const int i = tid + 256 * v;
            const int pl = X2 ? i / VP : 0, rem = X2 ? i % VP : i;
            const int c4 = rem % (TK / 16);
            if (pv[v] >= 0) {
                if constexpr (!W2) {
                    const size_t tslot = (size_t)pv[v] * 2 + var;
                    pf[v] = *reinterpret_cast<const uint4*>(in_q + tslot * 1536 + pl * 768 + kt * TK + c4 * 16);
                } else {
                    pf[v] = *reinterpret_cast<const uint4*>(in_q + (size_t)pv[v] * 8192 + pl * 4096 + kt * TK + c4 * 16);
                }
            } else {
                pf[v] = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < NTOK && ps >= 0) {
            if constexpr (!W2) {
                const size_t tslot = (size_t)ps * 2 + var;
                pfs = *reinterpret_cast<const uint2*>(in_s + tslot * 32 + kt * KBT);
            } else {
                pfs = *reinterpret_cast<const uint2*>(in_s + (size_t)ps * 128 + kt * KBT);
            }
        } else {
            pfs = make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
        }
    };
    float c[NTT][4];
    #pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
        #pragma unroll
        for (int e = 0; e < 4; ++e) c[nt][e] = 0.f;
    const int nta = (cnt + 7) >> 3;
    const bool full_tile = (nta == NTT);
    fetch(0);
    #pragma unroll 1
    for (int kt = 0; kt < NKT; ++kt) {
        __syncthreads();
        #pragma unroll
        for (int v = 0; v < NV; ++v) {
            const int i = tid + 256 * v;
            const int pl = X2 ? i / VP : 0, rem = X2 ? i % VP : i;
            *reinterpret_cast<uint4*>(xa + pl * PLANE + (rem / (TK / 16)) * XP + (rem % (TK / 16)) * 16) = pf[v];
        }
        if (tid < NTOK) *reinterpret_cast<uint2*>(xsm + tid * 8) = pfs;
        if (kt + 1 < NKT) fetch(kt + 1);
        __syncthreads();
        if (full_tile) {
            bw_big_kstep<CODEC, X2, NTT, KBT, XP, PLANE, S::SBB, true>(kt, nta, g, t, wA, wB, srow, xa, xsm, tabs, c);
        } else {
            bw_big_kstep<CODEC, X2, NTT, KBT, XP, PLANE, S::SBB, false>(kt, nta, g, t, wA, wB, srow, xa, xsm, tabs, c);
        }
    }
    if constexpr (!W2) {
        // Fused W1 epilogue: transpose 8 tokens x 128 rows in smem (now free), clamped relu^2 + optional FWHT128 + 32-col MXFP8 -> out_aq, out_as
        float* sh = reinterpret_cast<float*>(smem);
        const int rA = warp * 16 + g, rB = rA + 8;
        #pragma unroll 1
        for (int nt = 0; nt < NTT; ++nt) {
            if (nt * 8 >= cnt) break;
            __syncthreads();
            sh[(2 * t + 0) * 128 + rA] = c[nt][0];
            sh[(2 * t + 1) * 128 + rA] = c[nt][1];
            sh[(2 * t + 0) * 128 + rB] = c[nt][2];
            sh[(2 * t + 1) * 128 + rB] = c[nt][3];
            __syncthreads();
            const int q = nt * 8 + warp;
            if (q < cnt) {
                const int p = order[s0 + q];
                const float4 hv = *reinterpret_cast<const float4*>(sh + warp * 128 + lane * 4);
                float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
                if (d.flags & 2) warp_fwht128(v, lane);
                uint8_t sb;
                uint32_t qh, ql = 0;
                if constexpr (X2) bw_quant4x(v, lane, sb, qh, ql);
                else qh = bw_quant4(v, lane, sb);
                *reinterpret_cast<uint32_t*>(out_aq + (size_t)p * 8192 + rtile * 128 + lane * 4) = qh;
                if constexpr (X2) *reinterpret_cast<uint32_t*>(out_aq + (size_t)p * 8192 + 4096 + rtile * 128 + lane * 4) = ql;
                if ((lane & 7) == 0) out_as[(size_t)p * 128 + rtile * 4 + (lane >> 3)] = sb;
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < NTT; ++nt)
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int slot = nt * 8 + 2 * t + e;
                if (slot < cnt) {
                    float* o = out_y + (size_t)order[s0 + slot] * ROWS;
                    o[rowA] = c[nt][e];
                    o[rowB] = c[nt][2 + e];
                }
            }
    }
}

struct BwBigScratch {
    int* lists = nullptr;  // bl_e | bl_s | bl_c | sl_e | sl_s | sl_c, each cap2 ints; then nb, ns
    int cap2 = 0;
};
static thread_local BwBigScratch g_bwb[16];
static int g_bw_big_env = -1;  // NCX_BW_BIG: 0 off (default on)
static thread_local bool g_bw_big_attr[16] = {};

template <bool X2>
static void bw_big_set_attr() {
    cudaFuncSetAttribute(k_bw_mm_big<DC_MX, false, X2>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_MX, false, X2>::SMEM);
    cudaFuncSetAttribute(k_bw_mm_big<DC_S3, false, X2>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_S3, false, X2>::SMEM);
    cudaFuncSetAttribute(k_bw_mm_big<DC_E8P, false, X2>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_E8P, false, X2>::SMEM);
    cudaFuncSetAttribute(k_bw_mm_big<DC_MX, true, X2>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_MX, true, X2>::SMEM);
    cudaFuncSetAttribute(k_bw_mm_big<DC_S3, true, X2>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_S3, true, X2>::SMEM);
    cudaFuncSetAttribute(k_bw_mm_big<DC_E8P, true, X2>, cudaFuncAttributeMaxDynamicSharedMemorySize, BwBigShape<DC_E8P, true, X2>::SMEM);
}

static bool ncx_bw_big_prepare(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int x2, cudaStream_t st) {
    if (g_bw_big_env < 0) { const char* v = std::getenv("NCX_BW_BIG"); g_bw_big_env = (v && std::atoi(v) == 0) ? 0 : 1; }
    if (!g_bw_big_env || np < 2 * NCX_BIG_MIN) return false;
    int bbdev = 0;
    cudaGetDevice(&bbdev);
    bbdev &= 15;
    BwBigScratch& bwb = g_bwb[bbdev];
    const int cap2 = 512 + (np + 15) / 16;
    if (cap2 > bwb.cap2) {
        if (bwb.lists) cudaFree(bwb.lists);
        bwb = BwBigScratch{};
        const int c2 = std::max(cap2, 512 + (1 << 15) / 16);
        if (cudaMalloc(&bwb.lists, ((size_t)6 * c2 + 2) * 4) != cudaSuccess) { (void)cudaGetLastError(); bwb = BwBigScratch{}; return false; }
        bwb.cap2 = c2;
    }
    if (!g_bw_big_attr[bbdev]) {
        bw_big_set_attr<false>();
        bw_big_set_attr<true>();
        g_bw_big_attr[bbdev] = true;
    }
    int* L = bwb.lists;
    const int c2 = bwb.cap2;
    const int bigp = x2 ? 48 : 96;
    k_group_pairs_big<<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, bigp, L, L + c2, L + 2 * c2, L + 3 * c2, L + 4 * c2, L + 5 * c2, L + 6 * c2);
    return true;
}

template <bool W2, bool X2>
static void bw_big_launch(const ExpDesc* tab, const int* order, int grid1d, const uint8_t* in_q, const uint8_t* in_s,
                          int K10, float clamp_scale, uint8_t* out_aq, uint8_t* out_as, float* out_y, cudaStream_t st) {
    int bbdev = 0;
    cudaGetDevice(&bbdev);
    bbdev &= 15;
    const int c2 = g_bwb[bbdev].cap2;
    const int* L = g_bwb[bbdev].lists;
    const int* bn = L + 6 * c2;
    k_bw_mm_big<DC_MX, W2, X2><<<grid1d, 256, BwBigShape<DC_MX, W2, X2>::SMEM, st>>>(tab, order, L, L + c2, L + 2 * c2, bn, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y);
    k_bw_mm_big<DC_S3, W2, X2><<<grid1d, 256, BwBigShape<DC_S3, W2, X2>::SMEM, st>>>(tab, order, L, L + c2, L + 2 * c2, bn, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y);
    k_bw_mm_big<DC_E8P, W2, X2><<<grid1d, 256, BwBigShape<DC_E8P, W2, X2>::SMEM, st>>>(tab, order, L, L + c2, L + 2 * c2, bn, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y);
}

static void ncx_bw_mm_all(bool big, bool W2, const ExpDesc* tab, const int* order, const int* wl_e, const int* wl_s, const int* wl_c, const int* ng, int need2, int np,
                          const uint8_t* in_q, const uint8_t* in_s, int K10, float clamp_scale, uint8_t* out_aq, uint8_t* out_as, float* out_y, int x2, cudaStream_t st) {
    const int rows = W2 ? 768 : 4096;
    const int* se = wl_e; const int* ss = wl_s; const int* sc = wl_c; const int* sn = ng;
    if (big) {
        int bbdev = 0;
        cudaGetDevice(&bbdev);
        bbdev &= 15;
        const int c2 = g_bwb[bbdev].cap2;
        const int* L = g_bwb[bbdev].lists;
        se = L + 3 * c2; ss = L + 4 * c2; sc = L + 5 * c2; sn = L + 6 * c2 + 1;
        const int bigp = x2 ? 48 : 96;
        const int needb = 512 + (np + bigp - 1) / bigp;
        const int gb = (rows / 128) * needb;
        if (W2) {
            if (x2) bw_big_launch<true, true>(tab, order, gb, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y, st);
            else    bw_big_launch<true, false>(tab, order, gb, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y, st);
        } else {
            if (x2) bw_big_launch<false, true>(tab, order, gb, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y, st);
            else    bw_big_launch<false, false>(tab, order, gb, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y, st);
        }
    }
    const int gs = (rows / NCX_BW_ROWS_PER_BLOCK) * need2;
    if (W2) {
        k_bw_mm<DC_MX, true><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y, x2);
        k_bw_mm<DC_S3, true><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y, x2);
        k_bw_mm<DC_E8P, true><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y, x2);
    } else {
        k_bw_mm<DC_MX, false><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y, x2);
        k_bw_mm<DC_S3, false><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y, x2);
        k_bw_mm<DC_E8P, false><<<gs, 256, 0, st>>>(tab, order, se, ss, sc, sn, in_q, in_s, K10, clamp_scale, out_aq, out_as, out_y, x2);
    }
}
