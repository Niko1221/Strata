// ncx_hip_experts_dedup.cuh - Cleanroom deduplicated Wave32 dp4a verify-window routed expert kernels (ncx/hip-multiarch).
// Included by ncx_kernels.cu on HIP after ncx_sm86_experts.cuh (inside namespace ncx).
//
// In a T = 2..8 speculative verify window (20..80 token-expert pairs), hot experts are selected by 2..8 tokens in the
// same window. Grouping pairs by expert_id on-device (zero host sync, 100% hipGraph-capturable) lets each unique expert
// load and decode its weight slab ONCE across up to 4 tokens, cutting T=2..8 verify expert bandwidth by 25-45% while
// preserving bit-exact row-invariant arithmetic (identical K-order, fmaf chain, and warp reduction as sm86q::k_w1q/k_w2q).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace hipdedup {

constexpr int MAX_VP = 80;  // max T=8 * TOPK=10

struct VerifyScratch {
    int* it_exp = nullptr;  // [MAX_VP]
    int* it_cnt = nullptr;  // [MAX_VP]
    int* it_p = nullptr;    // [MAX_VP * 4]
    int* n_it = nullptr;    // [1]
    bool ready = false;
};
static thread_local VerifyScratch g_vs[16];

inline VerifyScratch* ensure_scratch() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { (void)cudaGetLastError(); return nullptr; }
    VerifyScratch& v = g_vs[dev];
    if (v.ready) return &v;
    if (cudaMalloc(&v.it_exp, MAX_VP * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&v.it_cnt, MAX_VP * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&v.it_p, MAX_VP * 4 * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&v.n_it, sizeof(int)) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    v.ready = true;
    return &v;
}

inline VerifyScratch* current_scratch() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { (void)cudaGetLastError(); return nullptr; }
    return g_vs[dev].ready ? &g_vs[dev] : nullptr;
}

// Carry-free SWAR unpack of 4 S3_K weights -> 4 packed signed int8 (2q - 7); zero LDS LUT required.
__device__ __forceinline__ int s3_unpack4(uint32_t lo_b, uint32_t hi_n) {
    const uint32_t e = lo_b & 0x33u;
    const uint32_t o = lo_b & 0xCCu;
    const uint32_t lo2 = ((e * 0x00002002u) & 0x00060006u) | ((o * 0x00080080u) & 0x06000600u);
    const uint32_t hi2 = ((hi_n & 0xFu) * 0x01020408u) & 0x08080808u;
    return (int)(((lo2 | hi2) + 0x79797979u) ^ 0x80808080u);
}

template <int C, bool X16>
__device__ __forceinline__ float sk_unit_val(const SbRaw& r, int2 xh, int2 xlo) {
    int w0, w1;
    float sc;
    if constexpr (C == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        w0 = (int)neg_bytes(r.b, sign_mask4(sg & 0xFu));
        w1 = (int)neg_bytes(r.c, sign_mask4((sg >> 4) & 0xFu));
        sc = r.eff;
    } else {  // DC_S3
        w0 = s3_unpack4(r.a & 0xFFu, r.b & 0xFu);
        w1 = s3_unpack4((r.a >> 8) & 0xFFu, (r.b >> 4) & 0xFu);
        sc = 0.5f * r.eff;
    }
    int sh = __dp4a(w0, xh.x, 0);
    sh = __dp4a(w1, xh.y, sh);
    if constexpr (X16) {
        int sl = __dp4a(w0, xlo.x, 0);
        sl = __dp4a(w1, xlo.y, sl);
        return (float)(sh * 256 + sl) * sc;
    }
    return (float)sh * sc;
}

// Deterministic single-block grouping of np <= 80 pairs into work items of up to 4 pairs sharing an expert.
__global__ void __launch_bounds__(128) k_group_verify_hip(
    const int* __restrict__ ids, const int* __restrict__ pl, int np,
    int* __restrict__ it_exp, int* __restrict__ it_cnt, int* __restrict__ it_p, int* __restrict__ n_it) {
    __shared__ int s_e[MAX_VP], s_p[MAX_VP], s_rank[MAX_VP], s_grp[MAX_VP];
    __shared__ int s_n;
    const int tid = threadIdx.x;
    if (tid < np) {
        const int p = pl ? pl[tid] : tid;
        s_p[tid] = p;
        s_e[tid] = ids[p];
    }
    if (tid == 0) s_n = 0;
    __syncthreads();
    if (tid < np) {
        const int e = s_e[tid];
        int occ = 0;
        for (int j = 0; j < tid; ++j) if (s_e[j] == e) ++occ;
        s_rank[tid] = occ;
        if ((occ & 3) == 0) s_grp[tid] = atomicAdd(&s_n, 1);
        else s_grp[tid] = -1;
    }
    __syncthreads();
    const int n = s_n;
    if (tid == 0) *n_it = n;
    if (tid < n) it_cnt[tid] = 0;
    __syncthreads();
    if (tid < np) {
        const int e = s_e[tid];
        const int occ = s_rank[tid];
        const int lead_occ = occ & ~3;
        int g = s_grp[tid];
        if (g < 0) {
            for (int j = 0; j < tid; ++j) {
                if (s_e[j] == e && s_rank[j] == lead_occ) { g = s_grp[j]; break; }
            }
        }
        const int slot = occ & 3;
        if (slot == 0) it_exp[g] = e;
        it_p[g * 4 + slot] = s_p[tid];
        atomicMax(&it_cnt[g], slot + 1);
    }
}

// Deduplicated W1 + clamped relu^2 + optional FWHT128 + int8 quantize for 1..4 pairs sharing one expert.
// Grid: (4096 / 128 = 32, np), Block: 256 (8 warps x 16 output rows).
template <bool X16>
__global__ void __launch_bounds__(256) k_w1q_dedup(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10, float clamp_scale,
    int8_t* __restrict__ aq, float* __restrict__ asc) {
    const int it = (int)blockIdx.y;
    if (it >= *n_it) return;
    const ExpDesc d = tab[it_exp[it]];
    if (d.base == nullptr) return;
    const int cnt = it_cnt[it];

    constexpr int ROWS = 4096, COLS = 768;
    alignas(16) __shared__ int8_t xq[4][COLS];
    alignas(16) __shared__ int8_t xr[X16 ? 4 : 1][X16 ? COLS : 16];
    __shared__ float xsc[4][6];
    alignas(16) __shared__ float hs[4][128];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = (int)blockIdx.x;

    // Prologue: 6 warps quantize all cnt (1..4) token latent vectors into LDS
    if (warp < COLS / 128) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int tok = it_p[it * 4 + q] / K10;
            float v[4];
            const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
            if (d.flags & 1) warp_fwht128(v, lane);
            float sc;
            uint32_t wh, wl;
            sm86q::quant128<X16>(v, sc, wh, wl);
            *reinterpret_cast<uint32_t*>(&xq[q][warp * 128 + lane * 4]) = wh;
            if constexpr (X16) *reinterpret_cast<uint32_t*>(&xr[q][warp * 128 + lane * 4]) = wl;
            if (lane == 0) xsc[q][warp] = sc;
        }
    }
    __syncthreads();

    const bool mx = (d.c1 == DC_MX);
    if (mx) {
        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int r0 = chunk * 128 + warp * 16 + g * 4;
            uint32_t wv[4][3], ev[4][3];
            sm86q::w1_mx_load(d, r0, lane, wv, ev);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                int2 xh[3], xlo[3];
                float xl[3];
                #pragma unroll
                for (int sbi = 0; sbi < 3; ++sbi) {
                    xh[sbi] = *reinterpret_cast<const int2*>(&xq[q][sbi * 256 + lane * 8]);
                    if constexpr (X16) xlo[sbi] = *reinterpret_cast<const int2*>(&xr[q][sbi * 256 + lane * 8]);
                    else xlo[sbi] = make_int2(0, 0);
                    xl[sbi] = xsc[q][sbi * 2 + (lane >> 4)];
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a = 0.f;
                    #pragma unroll
                    for (int sbi = 0; sbi < 3; ++sbi) a = fmaf(sm86q::mx_val<X16>(wv[j][sbi], xh[sbi], xlo[sbi], ev[j][sbi]), xl[sbi], a);
                    const float v = sm86q::warp_sum(a);
                    if (lane == 0) hs[q][warp * 16 + g * 4 + j] = v;
                }
            }
        }
    } else if (d.c1 == DC_E8P) {
        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int r0 = chunk * 128 + warp * 16 + g * 4;
            SbRaw rr[4][3];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int sbi = 0; sbi < 3; ++sbi) sb_load1(DC_E8P, d.base, ROWS, COLS, r0 + j, sbi, lane, rr[j][sbi]);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int sbi = 0; sbi < 3; ++sbi) sb_load2(DC_E8P, rr[j][sbi], e8p);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                int2 xh[3], xlo[3];
                float xl[3];
                #pragma unroll
                for (int sbi = 0; sbi < 3; ++sbi) {
                    xh[sbi] = *reinterpret_cast<const int2*>(&xq[q][sbi * 256 + lane * 8]);
                    if constexpr (X16) xlo[sbi] = *reinterpret_cast<const int2*>(&xr[q][sbi * 256 + lane * 8]);
                    else xlo[sbi] = make_int2(0, 0);
                    xl[sbi] = xsc[q][sbi * 2 + (lane >> 4)];
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a = 0.f;
                    #pragma unroll
                    for (int sbi = 0; sbi < 3; ++sbi) a = fmaf(sk_unit_val<DC_E8P, X16>(rr[j][sbi], xh[sbi], xlo[sbi]), xl[sbi], a);
                    const float v = sm86q::warp_sum(a);
                    if (lane == 0) hs[q][warp * 16 + g * 4 + j] = v;
                }
            }
        }
    } else {  // DC_S3
        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int r0 = chunk * 128 + warp * 16 + g * 4;
            SbRaw rr[4][3];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int sbi = 0; sbi < 3; ++sbi) sb_load1(DC_S3, d.base, ROWS, COLS, r0 + j, sbi, lane, rr[j][sbi]);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                int2 xh[3], xlo[3];
                float xl[3];
                #pragma unroll
                for (int sbi = 0; sbi < 3; ++sbi) {
                    xh[sbi] = *reinterpret_cast<const int2*>(&xq[q][sbi * 256 + lane * 8]);
                    if constexpr (X16) xlo[sbi] = *reinterpret_cast<const int2*>(&xr[q][sbi * 256 + lane * 8]);
                    else xlo[sbi] = make_int2(0, 0);
                    xl[sbi] = xsc[q][sbi * 2 + (lane >> 4)];
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a = 0.f;
                    #pragma unroll
                    for (int sbi = 0; sbi < 3; ++sbi) a = fmaf(sk_unit_val<DC_S3, X16>(rr[j][sbi], xh[sbi], xlo[sbi]), xl[sbi], a);
                    const float v = sm86q::warp_sum(a);
                    if (lane == 0) hs[q][warp * 16 + g * 4 + j] = v;
                }
            }
        }
    }
    __syncthreads();

    // Epilogue: warps 0..cnt-1 concurrently apply relu^2 + optional FWHT128 + quant128 for each pair
    if (warp < cnt) {
        const int p = it_p[it * 4 + warp];
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = act_relu2(hs[warp][lane * 4 + i], clamp_scale);
        if (d.flags & 2) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        sm86q::quant128<X16>(v, sc, wh, wl);
        int8_t* ap = aq + (size_t)p * (X16 ? 8192 : 4096);
        *reinterpret_cast<uint32_t*>(ap + chunk * 128 + lane * 4) = wh;
        if constexpr (X16) *reinterpret_cast<uint32_t*>(ap + 4096 + chunk * 128 + lane * 4) = wl;
        if (lane == 0) asc[(size_t)p * 32 + chunk] = sc;
    }
}

// Deduplicated W2 for 1..4 pairs sharing one expert (K=4096 tiled in 4 x 1024 stages).
// Grid: (768 / 16 = 48, np), Block: 256 (8 warps x 2 output rows).
template <bool X16>
__global__ void __launch_bounds__(256) k_w2q_dedup(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, const uint8_t* __restrict__ e8p,
    float* __restrict__ y) {
    const int it = (int)blockIdx.y;
    if (it >= *n_it) return;
    const ExpDesc d = tab[it_exp[it]];
    if (d.base == nullptr) return;
    const int cnt = it_cnt[it];

    constexpr int ROWS = 768, COLS = 4096, KT = 1024, RW = 2;
    alignas(16) __shared__ int8_t xq[4][KT];
    alignas(16) __shared__ int8_t xr[X16 ? 4 : 1][X16 ? KT : 16];
    __shared__ float xsc[4][8];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = (int)blockIdx.x * (8 * RW) + warp * RW;
    const uint8_t* base = d.base + d.w2off;

    int ps[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) ps[q] = (q < cnt) ? it_p[it * 4 + q] : 0;

    float acc[RW][4];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < 4; ++q) acc[j][q] = 0.f;

    #pragma unroll 1
    for (int st4 = 0; st4 < COLS / KT; ++st4) {
        const int k0 = st4 * KT;
        const int sb0 = st4 * 4;
        // 256 threads load cnt * 64 uint4 chunks (<= 256 total -> 1 load/thread!)
        if (tid < cnt * 64) {
            const int q = tid >> 6, c16 = tid & 63;
            const int8_t* ap = aq + (size_t)ps[q] * (X16 ? 8192 : 4096);
            *reinterpret_cast<uint4*>(&xq[q][c16 * 16]) = *reinterpret_cast<const uint4*>(ap + k0 + c16 * 16);
            if constexpr (X16) *reinterpret_cast<uint4*>(&xr[q][c16 * 16]) = *reinterpret_cast<const uint4*>(ap + 4096 + k0 + c16 * 16);
        }
        if (tid < cnt * 8) {
            const int q = tid >> 3, sub = tid & 7;
            xsc[q][sub] = asc[(size_t)ps[q] * 32 + st4 * 8 + sub];
        }
        __syncthreads();

        if (d.c2 == DC_MX) {
            const uint8_t* sb = base + (size_t)ROWS * (COLS >> 1);
            uint32_t wv[RW][4], ev[RW][4];
            #pragma unroll
            for (int j = 0; j < RW; ++j)
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int sbi = sb0 + u;
                    wv[j][u] = *reinterpret_cast<const uint32_t*>(base + (size_t)(r0 + j) * (COLS >> 1) + sbi * 128 + lane * 4);
                    ev[j][u] = sb[(size_t)(r0 + j) * (COLS >> 5) + sbi * 8 + (lane >> 2)];
                }
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int2 xh = *reinterpret_cast<const int2*>(&xq[q][u * 256 + lane * 8]);
                    int2 xlo = make_int2(0, 0);
                    if constexpr (X16) xlo = *reinterpret_cast<const int2*>(&xr[q][u * 256 + lane * 8]);
                    const float xl = xsc[q][u * 2 + (lane >> 4)];
                    #pragma unroll
                    for (int j = 0; j < RW; ++j) acc[j][q] = fmaf(sm86q::mx_val<X16>(wv[j][u], xh, xlo, ev[j][u]), xl, acc[j][q]);
                }
            }
        } else if (d.c2 == DC_E8P) {
            SbRaw rr[RW][4];
            #pragma unroll
            for (int j = 0; j < RW; ++j)
                #pragma unroll
                for (int u = 0; u < 4; ++u) sb_load1(DC_E8P, base, ROWS, COLS, r0 + j, sb0 + u, lane, rr[j][u]);
            #pragma unroll
            for (int j = 0; j < RW; ++j)
                #pragma unroll
                for (int u = 0; u < 4; ++u) sb_load2(DC_E8P, rr[j][u], e8p);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int2 xh = *reinterpret_cast<const int2*>(&xq[q][u * 256 + lane * 8]);
                    int2 xlo = make_int2(0, 0);
                    if constexpr (X16) xlo = *reinterpret_cast<const int2*>(&xr[q][u * 256 + lane * 8]);
                    const float xl = xsc[q][u * 2 + (lane >> 4)];
                    #pragma unroll
                    for (int j = 0; j < RW; ++j) acc[j][q] = fmaf(sk_unit_val<DC_E8P, X16>(rr[j][u], xh, xlo), xl, acc[j][q]);
                }
            }
        } else {  // DC_S3
            SbRaw rr[RW][4];
            #pragma unroll
            for (int j = 0; j < RW; ++j)
                #pragma unroll
                for (int u = 0; u < 4; ++u) sb_load1(DC_S3, base, ROWS, COLS, r0 + j, sb0 + u, lane, rr[j][u]);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int2 xh = *reinterpret_cast<const int2*>(&xq[q][u * 256 + lane * 8]);
                    int2 xlo = make_int2(0, 0);
                    if constexpr (X16) xlo = *reinterpret_cast<const int2*>(&xr[q][u * 256 + lane * 8]);
                    const float xl = xsc[q][u * 2 + (lane >> 4)];
                    #pragma unroll
                    for (int j = 0; j < RW; ++j) acc[j][q] = fmaf(sk_unit_val<DC_S3, X16>(rr[j][u], xh, xlo), xl, acc[j][q]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = sm86q::warp_sum(acc[j][q]);
            if (lane == 0) y[(size_t)ps[q] * ROWS + r0 + j] = v;
        }
    }
}

inline bool try_launch_dedup(
    const ExpDesc* tab, const int* ids, const int* pl, int np, int K10, float clamp_scale,
    const uint8_t* e8p, ExpertScratch& sc, cudaStream_t st, int mode, int i8) {
    // Hardware A/B: wins in FULL/direct mode (pl==nullptr, e.g. Strix Halo Ultra 42.3 -> 43.2 tok/s) where all T*10 pairs
    // arrive in one call; in POOL mode (pl!=nullptr, partial subsets) per-group launch overhead regresses R9700 & 7900 XT.
    // Default (-1): auto-enable for pl==nullptr only; NCX_HIP_DEDUP=1 forces on, NCX_HIP_DEDUP=0 forces off.
    static const int env_on = std::getenv("NCX_HIP_DEDUP") ? std::atoi(std::getenv("NCX_HIP_DEDUP")) : -1;
    if (env_on == 0 || (env_on < 0 && pl != nullptr)) return false;
    VerifyScratch* vs = ensure_scratch();
    if (np < 2 || np > MAX_VP || !vs) return false;
    k_group_verify_hip<<<1, 128, 0, st>>>(ids, pl, np, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it);
    if (mode != 2) {
        if (i8 >= 2) k_w1q_dedup<true><<<dim3(4096 / 128, np), 256, 0, st>>>(tab, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it, sc.z, e8p, K10, clamp_scale, sc.aq, sc.as);
        else k_w1q_dedup<false><<<dim3(4096 / 128, np), 256, 0, st>>>(tab, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it, sc.z, e8p, K10, clamp_scale, sc.aq, sc.as);
    }
    if (g_probe) g_probe("x_w1");
    if (mode != 1) {
        if (i8 >= 2) k_w2q_dedup<true><<<dim3(768 / 16, np), 256, 0, st>>>(tab, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it, sc.aq, sc.as, e8p, sc.y);
        else k_w2q_dedup<false><<<dim3(768 / 16, np), 256, 0, st>>>(tab, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it, sc.aq, sc.as, e8p, sc.y);
    }
    return true;
}

}  // namespace hipdedup
