// sk_cmp_moe_cuda.hip.h - opt-in (STRATA_HY4_CMP=1, compute capability 8.0) tensor-core expert kernels for the decode / verify path (M <= 8).
// Included by skmoe.hip.h inside namespace hy4::skd (uses ExpertDev, MOE_D, the routing workspace, and the tile core of sk_cmp_core_cuda.hip.h).
//
// Same work as k_moe_gu_dec* / k_moe_dn_dec* (all active experts of the routing pass, any token count per expert), on tensor cores:
//   gate/up: block = 8 gate rows (A rows g) + the 8 matching up rows (A rows g + 8) of one expert, so SwiGLU and / sq_xd_dn happen in registers;
//            B = the expert's tokens (fp16 latent; an fp32 latent is converted once per call by k_cmp_f2h)
//   down:    block = 16 output rows of one expert, B = the expert's h2 rows, y[pair] = v * topk_w
// Expert codes S4 / S5 / S6 / S8 (cmp_moe_codes_ok). K = 1536 = 6 super-blocks, split over 3 warps (fixed: a (token, expert) result does not depend on M).

constexpr int CMP_MOE_NW = 3;
constexpr int CMP_MOE_MINB = 8;  // register cap: the switch over 4 formats would otherwise take ~128 registers and halve the occupancy

// fp32 latent -> fp16 once per call (same rounding as h2_pack / k_f2h), instead of in every gate/up block
__global__ void __launch_bounds__(256) k_cmp_f2h(const float* __restrict__ x, __half* __restrict__ y, int n2) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n2) {
        const float2 v = reinterpret_cast<const float2*>(x)[i];
        reinterpret_cast<uint32_t*>(y)[i] = h2_pack(v.x, v.y);
    }
}

template <int FMT>
__device__ __forceinline__ void cmp_moe_gu_tile(const uint8_t* body, int r, int n, int base, const int* pairs, const __half* z, __half* h2, float* red) {
    constexpr int SB = cmp_sb_bytes(FMT);
    const int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const uint8_t* gu = body + 3072;
    const uint8_t* pa = gu + (size_t)(r + g) * 6 * SB;          // gate row
    const uint8_t* pb = gu + (size_t)(MOE_D + r + g) * 6 * SB;  // up row
    const int tok = pairs[base + (g < n ? g : 0)] >> 4;
    float acc[1][4];
    cmp_tile_dot_sb<FMT, CMP_MOE_NW>(pa, pb, MOE_D >> 8, z + (size_t)tok * MOE_D, g < n, acc[0]);
    if (!cmp_tile_reduce<1, CMP_MOE_NW>(acc, red)) return;
    const float sq = __half2float(((const __half*)body)[r + g]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m = 2 * c + i;
        if (m < n) {
            const float gv = acc[0][i], uv = acc[0][2 + i];
            const float sg = gv / (1.0f + expf(-gv));
            const float hh = fminf(sg, 10.0f) * fminf(fmaxf(uv, -10.0f), 10.0f);
            h2[(size_t)(base + m) * MOE_D + r + g] = __float2half(hh / sq);
        }
    }
}

// grid (MOE_D / 8, eb): blockIdx.y = index into the active expert list
__global__ void __launch_bounds__(CMP_MOE_NW * 32, CMP_MOE_MINB) k_cmp_moe_gu(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const __half* __restrict__ z,
                                                                             const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                                             const int* __restrict__ active, const int* __restrict__ nact, __half* __restrict__ h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if ((int)blockIdx.y >= *nact) return;
    __shared__ float red[(CMP_MOE_NW - 1) * 32 * 4];
    const int e = active[blockIdx.y];
    const int n = cnt[e], base = off[e];
    const ExpertDev ed = ex[e];
    const uint8_t* body = sec4 + ed.body_off;
    const int r = blockIdx.x * 8;
    switch (ed.gu_code) {
        case FMT_S4: cmp_moe_gu_tile<FMT_S4>(body, r, n, base, pairs, z, h2, red); break;
        case FMT_S5: cmp_moe_gu_tile<FMT_S5>(body, r, n, base, pairs, z, h2, red); break;
        case FMT_S6: cmp_moe_gu_tile<FMT_S6>(body, r, n, base, pairs, z, h2, red); break;
        default: cmp_moe_gu_tile<FMT_S8>(body, r, n, base, pairs, z, h2, red); break;
    }
#else
    __trap();
#endif
}

template <int FMT>
__device__ __forceinline__ void cmp_moe_dn_tile(const uint8_t* dn, int r0, int n, int base, const int* pairs, const float* topk_w, const __half* h2, float* y, float* red) {
    constexpr int SB = cmp_sb_bytes(FMT);
    const int lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const uint8_t* pa = dn + (size_t)(r0 + g) * 6 * SB;
    const uint8_t* pb = dn + (size_t)(r0 + g + 8) * 6 * SB;
    float acc[1][4];
    cmp_tile_dot_sb<FMT, CMP_MOE_NW>(pa, pb, MOE_D >> 8, h2 + (size_t)(base + (g < n ? g : 0)) * MOE_D, g < n, acc[0]);
    if (!cmp_tile_reduce<1, CMP_MOE_NW>(acc, red)) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int m = 2 * c + i;
        if (m < n) {
            const int pid = pairs[base + m];
            const float w = topk_w[pid];
            y[(size_t)pid * MOE_D + r0 + g] = acc[0][i] * w;
            y[(size_t)pid * MOE_D + r0 + g + 8] = acc[0][2 + i] * w;
        }
    }
}

// grid (MOE_D / 16, eb)
__global__ void __launch_bounds__(CMP_MOE_NW * 32, CMP_MOE_MINB) k_cmp_moe_dn(const uint8_t* __restrict__ sec4, const ExpertDev* __restrict__ ex, const float* __restrict__ topk_w,
                                                                             const int* __restrict__ cnt, const int* __restrict__ off, const int* __restrict__ pairs,
                                                                             const int* __restrict__ active, const int* __restrict__ nact, const __half* __restrict__ h2,
                                                                             float* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if ((int)blockIdx.y >= *nact) return;
    __shared__ float red[(CMP_MOE_NW - 1) * 32 * 4];
    const int e = active[blockIdx.y];
    const int n = cnt[e], base = off[e];
    const ExpertDev ed = ex[e];
    const uint8_t* dn = sec4 + ed.body_off + ed.dn_off;
    const int r0 = blockIdx.x * 16;
    switch (ed.dn_code) {
        case FMT_S4: cmp_moe_dn_tile<FMT_S4>(dn, r0, n, base, pairs, topk_w, h2, y, red); break;
        case FMT_S5: cmp_moe_dn_tile<FMT_S5>(dn, r0, n, base, pairs, topk_w, h2, y, red); break;
        case FMT_S6: cmp_moe_dn_tile<FMT_S6>(dn, r0, n, base, pairs, topk_w, h2, y, red); break;
        default: cmp_moe_dn_tile<FMT_S8>(dn, r0, n, base, pairs, topk_w, h2, y, red); break;
    }
#else
    __trap();
#endif
}
