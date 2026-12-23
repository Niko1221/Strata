// ncx_expert_bw.inc - Blackwell sm_120 (RTX 50 / PRO 6000) prefill experts on the block-scaled tensor cores (sp-pp-bw + M2 fused epilogue).
//
// Included by ncx_expert_grouped.inc and used by its launcher.
//   - Token-once latent prep (k_bw_prep_tok) quantises each token's 768-dim latent ONCE (plain + FWHT128) to MXFP8 (e4m3 + UE8M0 per 32 cols).
//   - W1 (k_bw_mm<CODEC, false> / k_bw_mm_big<CODEC, false, X2>) fuses clamped relu^2 + optional FWHT128 + 32-col MXFP8 quantisation directly
//     into the epilogue, writing into sc.aq / sc.as with ZERO FP32 h[P, 4096] DRAM round-trip and ZERO k_bw_act launch.
//   - W2 (k_bw_mm<CODEC, true> / k_bw_mm_big<CODEC, true, X2>) reads MXFP8 from sc.aq / sc.as and writes FP32 y[P, 768].
//   - 1D expert-major grids keep consecutive CTAs on the same expert for L2 weight reuse.
#include <cuda_fp8.h>

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define NCX_BW_ARCH 1
#endif

__global__ void k_bw_feat(int* out) {
#if defined(NCX_BW_ARCH)
    out[0] = 1;
#else
    out[0] = 0;
#endif
}

template <bool W4A>  // true: A = e2m1 (MXFP4 weights), false: A = e4m3; B = e4m3 in both
__device__ __forceinline__ void bw_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
#if defined(NCX_BW_ARCH)
    if constexpr (W4A) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e2m1.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
    }
#endif
}

// 4 packed nibbles (low 16 bits of w, nibble 0 lowest) -> 4 bytes holding the e2m1 as nibble << 2
__device__ __forceinline__ uint32_t bw_fp4x4(uint32_t w) {
    const uint32_t y = __byte_perm(w, 0u, 0x1100);  // bytes b0 b0 b1 b1
    return ((y << 2) & 0x003C003Cu) | ((y >> 2) & 0x3C003C00u);
}

// UE8M0 weight scales: 255 -> 0 per byte
__device__ __forceinline__ uint32_t bw_fix_scales(uint32_t s) {
    uint32_t t = s & (s >> 4);
    t &= t >> 2;
    t &= t >> 1;
    t &= 0x01010101u;
    return s & ~(t * 255u);
}

// 4 floats per lane (one 8-lane group = one 32-block): scale byte (UE8M0) + 4 e4m3 bytes. Returns the packed fp8.
__device__ __forceinline__ uint32_t bw_quant4(const float (&v)[4], int lane, uint8_t& sbyte) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    int e = 0;
    if (m > 0.f) {
        const uint32_t bits = __float_as_uint(m * (1.0f / 448.0f));
        e = (int)((bits >> 23) & 255u) - 127;
        if (bits & 0x7FFFFFu) ++e;
        e = max(-126, min(126, e));
    }
    sbyte = (uint8_t)(127 + e);
    const float inv = __uint_as_float((uint32_t)(127 - e) << 23);  // 2^-e
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
    return (lo & 0xFFFFu) | (hi << 16);
}

// same, plus the residual plane: lo = x - dequant(hi), quantised with scale 2^(e-4). Scale byte of lo = sbyte - 4.
__device__ __forceinline__ void bw_quant4x(const float (&v)[4], int lane, uint8_t& sbyte, uint32_t& hi, uint32_t& lo) {
    hi = bw_quant4(v, lane, sbyte);
    const float inv = __uint_as_float((uint32_t)(127 - ((int)sbyte - 127)) << 23);  // 2^-e
    float r[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((hi >> (8 * i)) & 255u), __NV_E4M3);
        r[i] = (v[i] * inv - __half2float(*reinterpret_cast<const __half*>(&hr))) * 16.0f;
    }
    const uint32_t a = __nv_cvt_float2_to_fp8x2(make_float2(r[0], r[1]), __NV_SATFINITE, __NV_E4M3);
    const uint32_t b = __nv_cvt_float2_to_fp8x2(make_float2(r[2], r[3]), __NV_SATFINITE, __NV_E4M3);
    lo = (a & 0xFFFFu) | (b << 16);
}

// Token-once latent quantisation: variant 0 plain, variant 1 FWHT128 (expert flag bit 0 picks).
// zq[tok][var][plane][768] (stride 1536 bytes per (tok,var)), zs[tok][var][32] (24 bytes used, padded to 32).
// grid: ntok blocks, 192 threads (6 warps = 6 chunks of 128).
__global__ void __launch_bounds__(192) k_bw_prep_tok(const __nv_bfloat16* __restrict__ zb, uint8_t* __restrict__ zq, uint8_t* __restrict__ zs, int x2) {
    const int tok = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v0[4];
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v0[i] = __bfloat162float(zr[i]);
    #pragma unroll
    for (int var = 0; var < 2; ++var) {
        float v[4] = {v0[0], v0[1], v0[2], v0[3]};
        if (var) warp_fwht128(v, lane);
        uint8_t sb;
        uint32_t q, ql = 0;
        if (x2) bw_quant4x(v, lane, sb, q, ql);
        else q = bw_quant4(v, lane, sb);
        uint8_t* oq = zq + ((size_t)tok * 2 + var) * 1536;
        *reinterpret_cast<uint32_t*>(oq + warp * 128 + lane * 4) = q;
        if (x2) *reinterpret_cast<uint32_t*>(oq + 768 + warp * 128 + lane * 4) = ql;
        if ((lane & 7) == 0) zs[((size_t)tok * 2 + var) * 32 + warp * 4 + (lane >> 3)] = sb;
    }
}

static uint8_t* g_bw_zq[16] = {};
static uint8_t* g_bw_zs[16] = {};
static int g_bw_zq_cap[16] = {};

// e4m3 bytes of 2q-7 for q = 0..7 (S3_K weights x 2: odd integers -7..7, exact)
#define NCX_BW_S3_LO 0xB8C4CACEu  // q 0..3: -7 -5 -3 -1
#define NCX_BW_S3_HI 0x4E4A4438u  // q 4..7: +1 +3 +5 +7

// decode tables in global memory (built once per pack by k_bw_tabs_init, copied to shared memory by the blocks that need them)
__device__ uint32_t g_bw_s3lut[4096];  // 12-bit index (4 two-bit fields, 4 high bits) -> 4 e4m3 bytes of 2q-7
__device__ uint2 g_bw_e8t[256];        // E8P index -> its 8 lattice magnitudes as e4m3 bytes (small integers, exact)
__global__ void k_bw_tabs_init(const uint8_t* __restrict__ e8p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 4096) {
        const uint32_t sel = (uint32_t)(((i & 3) | (((i >> 8) & 1) << 2)) | ((((i >> 2) & 3) | (((i >> 9) & 1) << 2)) << 4) | ((((i >> 4) & 3) | (((i >> 10) & 1) << 2)) << 8) |
                                        ((((i >> 6) & 3) | (((i >> 11) & 1) << 2)) << 12));
        g_bw_s3lut[i] = __byte_perm(NCX_BW_S3_LO, NCX_BW_S3_HI, sel);
    }
    if (i < 256) {
        uint2 r = make_uint2(0, 0);
        if (e8p != nullptr) {
            const uint2 m = *reinterpret_cast<const uint2*>(e8p + (size_t)i * 8);
            uint32_t w[2] = {m.x, m.y}, o[2] = {0, 0};
            #pragma unroll
            for (int h2 = 0; h2 < 2; ++h2)
                #pragma unroll
                for (int j = 0; j < 4; ++j) o[h2] |= (uint32_t)(__nv_cvt_float_to_fp8((float)((w[h2] >> (8 * j)) & 255u), __NV_SATFINITE, __NV_E4M3) & 255) << (8 * j);
            r = make_uint2(o[0], o[1]);
        }
        g_bw_e8t[i] = r;
    }
}

constexpr int NCX_BW_RT = 2;  // 16-row weight tiles per warp (2 x 8 x 16 = 256 weight rows per CTA)
constexpr int NCX_BW_ROWS_PER_BLOCK = 8 * 16 * NCX_BW_RT;

// Small-item kernel (<= 16 pairs/expert):
//   W2 = false: reads token-once MXFP8 latents (in_q/in_s), computes W1, fuses clamped relu^2 + optional FWHT128 + MXFP8 quant into out_aq/out_as.
//   W2 = true : reads MXFP8 from in_q/in_s (sc.aq/sc.as), computes W2, writes FP32 out_y.
// 1D expert-major grid: (ROWS / 256) * need_items blocks, 256 threads.
template <int CODEC, bool W2>
__global__ void __launch_bounds__(256) k_bw_mm(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                               const int* __restrict__ wl_c, const int* __restrict__ ng, const uint8_t* __restrict__ in_q, const uint8_t* __restrict__ in_s,
                                               int K10, float clamp_scale, uint8_t* __restrict__ out_aq, uint8_t* __restrict__ out_as, float* __restrict__ out_y, int x2) {
    constexpr int RT = NCX_BW_RT;
    constexpr int ROWS = W2 ? 768 : 4096, COLS = W2 ? 4096 : 768, TK = W2 ? 512 : 768, NKT = COLS / TK, KBT = TK / 32, XP = TK + 32;
    constexpr int RTILES = ROWS / NCX_BW_ROWS_PER_BLOCK;  // 16 for W1, 3 for W2
    constexpr int SBB = CODEC == DC_E8P ? 70 : 102;
    const int it = W2 ? (blockIdx.x / RTILES) : (blockIdx.x >> 4);
    const int rtile = W2 ? (blockIdx.x - it * RTILES) : (blockIdx.x & 15);
    if (it >= *ng) return;
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr || (W2 ? d.c2 : d.c1) != CODEC || !ncx_bw_ok(d)) return;
    __shared__ __align__(16) uint8_t xa[2 * 16 * XP];  // hi plane, then residual plane (x2); reused for fused W1 epilogue
    __shared__ __align__(16) uint8_t xsm[16 * 32];
    __shared__ __align__(16) uint32_t tabs[CODEC == DC_S3 ? 4096 : (CODEC == DC_E8P ? 512 : 4)];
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
    int rowA[RT], rowB[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        rowA[r] = rtile * NCX_BW_ROWS_PER_BLOCK + r * 128 + warp * 16 + g;
        rowB[r] = rowA[r] + 8;
    }
    const uint8_t *wA[RT], *wB[RT], *srow[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        if constexpr (CODEC == DC_MX) {
            wA[r] = base + (size_t)rowA[r] * (COLS / 2) + 4 * t;
            wB[r] = base + (size_t)rowB[r] * (COLS / 2) + 4 * t;
            srow[r] = base + (size_t)ROWS * (COLS / 2) + (size_t)((t & 1) ? rowB[r] : rowA[r]) * (COLS / 32);
        } else {
            wA[r] = base + (size_t)rowA[r] * (COLS / 256) * SBB;
            wB[r] = base + (size_t)rowB[r] * (COLS / 256) * SBB;
            srow[r] = nullptr;
        }
    }
    const uint8_t* xr0 = xa + g * XP + 8 * t;
    const uint8_t* xr1 = xa + (g + 8) * XP + 8 * t;
    const uint8_t* xl0 = xr0 + 16 * XP;
    const uint8_t* xl1 = xr1 + 16 * XP;
    float c[RT][2][4];
    #pragma unroll
    for (int r = 0; r < RT; ++r)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int e = 0; e < 4; ++e) c[r][nt][e] = 0.f;
    const bool two = cnt > 8;
    #pragma unroll 1
    for (int kt = 0; kt < NKT; ++kt) {
        __syncthreads();
        for (int i = tid; i < 16 * (TK / 16); i += 256) {
            const int q = i / (TK / 16), c4 = i % (TK / 16);
            uint4 v = make_uint4(0, 0, 0, 0);
            uint4 vl = make_uint4(0, 0, 0, 0);
            if (q < cnt) {
                if constexpr (!W2) {
                    const size_t tslot = (size_t)(order[s0 + q] / K10) * 2 + var;
                    const uint8_t* ap = in_q + tslot * 1536 + c4 * 16;
                    v = *reinterpret_cast<const uint4*>(ap);
                    if (x2) vl = *reinterpret_cast<const uint4*>(ap + 768);
                } else {
                    const uint8_t* ap = in_q + (size_t)order[s0 + q] * 8192 + kt * TK + c4 * 16;
                    v = *reinterpret_cast<const uint4*>(ap);
                    if (x2) vl = *reinterpret_cast<const uint4*>(ap + 4096);
                }
            }
            *reinterpret_cast<uint4*>(xa + q * XP + c4 * 16) = v;
            if (x2) *reinterpret_cast<uint4*>(xa + (16 + q) * XP + c4 * 16) = vl;
        }
        if (tid < 32) {
            const int q = tid >> 1, c2 = tid & 1;
            uint4 v = make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
            if (q < cnt) {
                if constexpr (!W2) {
                    const size_t tslot = (size_t)(order[s0 + q] / K10) * 2 + var;
                    v = *reinterpret_cast<const uint4*>(in_s + tslot * 32 + c2 * 16);
                } else if (c2 == 0) {
                    v = *reinterpret_cast<const uint4*>(in_s + (size_t)order[s0 + q] * 128 + kt * KBT);
                }
            }
            *reinterpret_cast<uint4*>(xsm + q * 32 + c2 * 16) = v;
        }
        __syncthreads();
        if constexpr (CODEC == DC_MX) {
            #pragma unroll 1
            for (int k4 = 0; k4 < KBT / 4; ++k4) {
                const int kbg = kt * KBT + k4 * 4;
                uint32_t wa[RT][4], wb[RT][4], sw[RT];
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        wa[r][j] = *reinterpret_cast<const uint32_t*>(wA[r] + (kbg + j) * 16);
                        wb[r][j] = *reinterpret_cast<const uint32_t*>(wB[r] + (kbg + j) * 16);
                    }
                    sw[r] = bw_fix_scales(*reinterpret_cast<const uint32_t*>(srow[r] + kbg));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int kb = k4 * 4 + j;
                    const uint2 x0 = *reinterpret_cast<const uint2*>(xr0 + kb * 32);
                    const uint32_t sb0 = xsm[g * 32 + kb];
                    uint2 x1 = make_uint2(0, 0), y0 = make_uint2(0, 0), y1 = make_uint2(0, 0);
                    uint32_t sb1 = 0x7f;
                    if (two) {
                        x1 = *reinterpret_cast<const uint2*>(xr1 + kb * 32);
                        sb1 = xsm[(g + 8) * 32 + kb];
                    }
                    if (x2) {
                        y0 = *reinterpret_cast<const uint2*>(xl0 + kb * 32);
                        if (two) y1 = *reinterpret_cast<const uint2*>(xl1 + kb * 32);
                    }
                    const uint32_t tl0 = sb0 > 4u ? sb0 - 4u : 0u, tl1 = sb1 > 4u ? sb1 - 4u : 0u;
                    #pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        const uint32_t a0 = bw_fp4x4(wa[r][j] & 0xFFFFu), a1 = bw_fp4x4(wb[r][j] & 0xFFFFu), a2 = bw_fp4x4(wa[r][j] >> 16), a3 = bw_fp4x4(wb[r][j] >> 16);
                        const uint32_t sa = (sw[r] >> (8 * j)) & 255u;
                        bw_mma<true>(c[r][0], a0, a1, a2, a3, x0.x, x0.y, sa, sb0);
                        if (two) bw_mma<true>(c[r][1], a0, a1, a2, a3, x1.x, x1.y, sa, sb1);
                        if (x2) {
                            bw_mma<true>(c[r][0], a0, a1, a2, a3, y0.x, y0.y, sa, tl0);
                            if (two) bw_mma<true>(c[r][1], a0, a1, a2, a3, y1.x, y1.y, sa, tl1);
                        }
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int grp = 0; grp < KBT / 2; ++grp) {
                const int kbg = kt * KBT + grp * 2;
                const int sbi = kbg >> 3, kbl = kbg & 7;
                float effA[RT], effB[RT];
                const uint8_t *sA[RT], *sB[RT];
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    sA[r] = wA[r] + (size_t)sbi * SBB;
                    sB[r] = wB[r] + (size_t)sbi * SBB;
                    const float sc = CODEC == DC_S3 ? (0.5f / 255.0f) : (1.0f / 255.0f);
                    effA[r] = ld_half_le(sA[r]) * (float)sA[r][2 + (kbl >> 1)] * sc;
                    effB[r] = ld_half_le(sB[r]) * (float)sB[r][2 + (kbl >> 1)] * sc;
                }
                float tmp[RT][2][4];
                #pragma unroll
                for (int r = 0; r < RT; ++r)
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) tmp[r][nt][e] = 0.f;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int kb = grp * 2 + j;
                    const int ch = (kbl + j) * 4 + t;
                    uint32_t ra[RT], ha[RT], rb[RT], hb[RT];
                    #pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        ra[r] = *reinterpret_cast<const uint16_t*>(sA[r] + 6 + 2 * ch);
                        rb[r] = *reinterpret_cast<const uint16_t*>(sB[r] + 6 + 2 * ch);
                        if constexpr (CODEC == DC_S3) {
                            ha[r] = sA[r][70 + ch];
                            hb[r] = sB[r][70 + ch];
                        }
                    }
                    const uint2 x0 = *reinterpret_cast<const uint2*>(xr0 + kb * 32);
                    const uint32_t sb0 = xsm[g * 32 + kb];
                    uint2 x1 = make_uint2(0, 0), y0 = make_uint2(0, 0), y1 = make_uint2(0, 0);
                    uint32_t sb1 = 0x7f;
                    if (two) {
                        x1 = *reinterpret_cast<const uint2*>(xr1 + kb * 32);
                        sb1 = xsm[(g + 8) * 32 + kb];
                    }
                    if (x2) {
                        y0 = *reinterpret_cast<const uint2*>(xl0 + kb * 32);
                        if (two) y1 = *reinterpret_cast<const uint2*>(xl1 + kb * 32);
                    }
                    const uint32_t tl0 = sb0 > 4u ? sb0 - 4u : 0u, tl1 = sb1 > 4u ? sb1 - 4u : 0u;
                    #pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        uint32_t a0, a1, a2, a3;
                        if constexpr (CODEC == DC_S3) {
                            a0 = tabs[(ra[r] & 0xFFu) | ((ha[r] & 0xFu) << 8)];
                            a2 = tabs[((ra[r] >> 8) & 0xFFu) | ((ha[r] >> 4) << 8)];
                            a1 = tabs[(rb[r] & 0xFFu) | ((hb[r] & 0xFu) << 8)];
                            a3 = tabs[((rb[r] >> 8) & 0xFFu) | ((hb[r] >> 4) << 8)];
                        } else {
                            const uint2 ma = *reinterpret_cast<const uint2*>(&tabs[2 * (ra[r] & 255u)]), mb = *reinterpret_cast<const uint2*>(&tabs[2 * (rb[r] & 255u)]);
                            const uint32_t sga = ra[r] >> 8, sgb = rb[r] >> 8;
                            a0 = ma.x | ((((sga & 15u) * 0x00204081u) & 0x01010101u) << 7);
                            a2 = ma.y | (((((sga >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 7);
                            a1 = mb.x | ((((sgb & 15u) * 0x00204081u) & 0x01010101u) << 7);
                            a3 = mb.y | (((((sgb >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 7);
                        }
                        bw_mma<false>(tmp[r][0], a0, a1, a2, a3, x0.x, x0.y, 0x7f7f7f7fu, sb0);
                        if (two) bw_mma<false>(tmp[r][1], a0, a1, a2, a3, x1.x, x1.y, 0x7f7f7f7fu, sb1);
                        if (x2) {
                            bw_mma<false>(tmp[r][0], a0, a1, a2, a3, y0.x, y0.y, 0x7f7f7f7fu, tl0);
                            if (two) bw_mma<false>(tmp[r][1], a0, a1, a2, a3, y1.x, y1.y, 0x7f7f7f7fu, tl1);
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < RT; ++r)
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        c[r][nt][0] = fmaf(tmp[r][nt][0], effA[r], c[r][nt][0]);
                        c[r][nt][1] = fmaf(tmp[r][nt][1], effA[r], c[r][nt][1]);
                        c[r][nt][2] = fmaf(tmp[r][nt][2], effB[r], c[r][nt][2]);
                        c[r][nt][3] = fmaf(tmp[r][nt][3], effB[r], c[r][nt][3]);
                    }
            }
        }
    }
    if constexpr (!W2) {
        // Fused W1 epilogue: transpose 8 tokens x 128 rows in xa (now free), apply clamped relu^2 + optional FWHT128 + 32-col MXFP8 -> out_aq, out_as
        float* sh = reinterpret_cast<float*>(xa);
        const int rA = warp * 16 + g, rB = rA + 8;
        #pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int chunk = rtile * RT + r;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                if (nt * 8 >= cnt) break;
                __syncthreads();
                sh[(2 * t + 0) * 128 + rA] = c[r][nt][0];
                sh[(2 * t + 1) * 128 + rA] = c[r][nt][1];
                sh[(2 * t + 0) * 128 + rB] = c[r][nt][2];
                sh[(2 * t + 1) * 128 + rB] = c[r][nt][3];
                __syncthreads();
                const int q = nt * 8 + warp;
                if (q < cnt) {
                    const int p = order[s0 + q];
                    const float4 hv = *reinterpret_cast<const float4*>(sh + warp * 128 + lane * 4);
                    float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
                    if (d.flags & 2) warp_fwht128(v, lane);
                    uint8_t sb;
                    uint32_t qh, ql = 0;
                    if (x2) bw_quant4x(v, lane, sb, qh, ql);
                    else qh = bw_quant4(v, lane, sb);
                    *reinterpret_cast<uint32_t*>(out_aq + (size_t)p * 8192 + chunk * 128 + lane * 4) = qh;
                    if (x2) *reinterpret_cast<uint32_t*>(out_aq + (size_t)p * 8192 + 4096 + chunk * 128 + lane * 4) = ql;
                    if ((lane & 7) == 0) out_as[(size_t)p * 128 + chunk * 4 + (lane >> 3)] = sb;
                }
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int slot = nt * 8 + 2 * t + e;
                if (slot < cnt) {
                    float* o = out_y + (size_t)order[s0 + slot] * ROWS;
                    #pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        o[rowA[r]] = c[r][nt][e];
                        o[rowB[r]] = c[r][nt][2 + e];
                    }
                }
            }
    }
}
