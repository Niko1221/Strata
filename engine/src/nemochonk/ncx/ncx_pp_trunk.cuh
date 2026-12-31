// ncx_pp_trunk.cuh - INT8 tensor-core prefill GEMM for the S8_K trunk (sp-pp-trunk + M2 kGrpM=8 swizzle + Ampere 64x128x64 2-stage + zero-I2F).
// Included by ncx_kernels.cu after ncx_hip_trunk.cuh.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#if !defined(STRATA_USE_HIP)
namespace pptrunk {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Turing: no cp.async; the copy is a plain load + store (the stage is complete when the call returns)
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool pred) {
    uint4 v = make_uint4(0, 0, 0, 0);
    if (pred) v = *reinterpret_cast<const uint4*>(src);
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, bool pred) {
    const unsigned v = pred ? *reinterpret_cast<const unsigned*>(src) : 0u;
    asm volatile("st.shared.u32 [%0], %1;" ::"r"(dst), "r"(v) : "memory");
}
__device__ __forceinline__ void cp_commit() {}
template <int N>
__device__ __forceinline__ void cp_wait() {}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
// sm_75: only m8n8k16. The m16n8k32 tile = 4 of them: rows 0-7 / 8-15 (a0,a2 / a1,a3) x k 0-15 / 16-31 (b0 / b1)
__device__ __forceinline__ void mma8_s8(int& d0, int& d1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma8_s8(d[0], d[1], a[0], b0);
    mma8_s8(d[0], d[1], a[2], b1);
    mma8_s8(d[2], d[3], a[1], b0);
    mma8_s8(d[2], d[3], a[3], b1);
}
#endif
#endif

constexpr int PP_BM = 128, PP_BN = 128, PP_THREADS = 256;
constexpr int PP_TILE = 128 * 64;  // bytes of one int8 operand tile (128 rows x 64 K)
constexpr int PP_GRP_M = 8;        // CTA L2 swizzle group size along M

// Fast int32->float for 1-plane (!X16): |t| <= 64 * 127 * 127 = 1,032,256 < 2^22 -> IEEE-754 0x4B400000 zero-I2F bias is exact.
// For X16 (t <<= 8), |t| can reach 264M > 2^22, so fall back to exact (float)t.
template <bool X16>
__device__ __forceinline__ float pp_i2f(int v) {
    if constexpr (X16) return (float)v;
    else return sm86q::i2f_fast(v);
}

// ---- activation prep: one warp per (row, 128-column block) ----
template <bool X16, bool ACT>
__global__ void __launch_bounds__(256) k_pp_xq(const __nv_bfloat16* __restrict__ x, int M, int K, int fwht, float cs, int8_t* __restrict__ ah,
                                               int8_t* __restrict__ al, float* __restrict__ xs) {
    const int lane = threadIdx.x & 31;
    const long long nch = K >> 7;
    const long long total = (long long)M * nch;
    for (long long it = (long long)blockIdx.x * 8 + (threadIdx.x >> 5); it < total; it += (long long)gridDim.x * 8) {
        const long long m = it / nch, ch = it - m * nch;
        const size_t off = (size_t)m * K + (size_t)ch * 128 + lane * 4;
        const uint2 raw = *reinterpret_cast<const uint2*>(x + off);
        float v[4];
        v[0] = __uint_as_float(raw.x << 16);
        v[1] = __uint_as_float(raw.x & 0xffff0000u);
        v[2] = __uint_as_float(raw.y << 16);
        v[3] = __uint_as_float(raw.y & 0xffff0000u);
        if (ACT) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = act_relu2(v[i], cs);
        }
        if (fwht) warp_fwht128(v, lane);
        float s;
        uint32_t wh, wl;
        sm86q::quant128<X16>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(ah + off) = wh;
        if (X16) *reinterpret_cast<uint32_t*>(al + off) = wl;
        if (lane == 0) xs[it] = s;
    }
}

// ---- GEMM (128x128x64, kGrpM=8 CTA L2 swizzle): y[M,N] (bf16) = (planes x) . (q * sc)^T ----
template <bool X16, int PP_STAGES>
__global__ void __launch_bounds__(PP_THREADS, PP_STAGES == 1 ? 2 : 1)
    k_pp_gemm(const int8_t* __restrict__ ah, const int8_t* __restrict__ al, const float* __restrict__ xs, const int8_t* __restrict__ wq,
              const float* __restrict__ wsc, int M, int N, int K, __nv_bfloat16* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int NA = X16 ? 2 : 1;
    constexpr int STAGE_BYTES = (NA + 1) * PP_TILE + 2 * 128 * 4;
    extern __shared__ __align__(128) uint8_t pp_smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int g = lane >> 2, t4 = lane & 3;
    // kGrpM=8 CTA swizzle: 8 consecutive M-tiles share each N-tile weight block in L2 while keeping their A-strip hot
    const int num_m = (M + PP_BM - 1) / PP_BM;
    const int num_n = (N + PP_BN - 1) / PP_BN;
    const int grp_sz = PP_GRP_M * num_n;
    const int grp_id = blockIdx.x / grp_sz;
    const int first_m = grp_id * PP_GRP_M;
    const int cur_m = min(PP_GRP_M, num_m - first_m);
    const int in_grp = blockIdx.x - grp_id * grp_sz;
    const int bm = first_m + (in_grp % cur_m);
    const int bn = in_grp / cur_m;
    const int m0 = bm * PP_BM, n0 = bn * PP_BN;
    const int KB = K >> 6, ldsx = K >> 7;
    const uint32_t sbase0 = smem_u32(pp_smem);

    auto load_stage = [&](int s, int kb) {
        const uint32_t sb = sbase0 + s * STAGE_BYTES;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * PP_THREADS, row = idx >> 2, c = idx & 3;
            const uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
            const int gm = m0 + row;
            const bool okm = gm < M;
            const size_t ao = (size_t)(okm ? gm : 0) * K + (size_t)kb * 64 + c * 16;
            cp16(sb + so, ah + ao, okm);
            if (X16) cp16(sb + PP_TILE + so, al + ao, okm);
            const int gn = n0 + row;
            const bool okn = gn < N;
            cp16(sb + NA * PP_TILE + so, wq + (size_t)(okn ? gn : 0) * K + (size_t)kb * 64 + c * 16, okn);
        }
        const uint32_t sc_base = sb + (NA + 1) * PP_TILE;
        if (tid < 128) {
            const int gm = m0 + tid;
            const bool ok = gm < M;
            cp4(sc_base + tid * 4, xs + (size_t)(ok ? gm : 0) * ldsx + (kb >> 1), ok);
        } else {
            const int r = tid - 128, gn = n0 + r;
            const bool ok = gn < N;
            cp4(sc_base + 512 + r * 4, wsc + (size_t)(ok ? gn : 0) * KB + kb, ok);
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    if constexpr (PP_STAGES > 1) {
        #pragma unroll
        for (int s = 0; s < PP_STAGES - 1; ++s) {
            if (s < KB) load_stage(s, s);
            cp_commit();
        }
    }

    const int lr = lane & 7, lmi = lane >> 3;
    for (int kb = 0; kb < KB; ++kb) {
        if constexpr (PP_STAGES == 1) {
            load_stage(0, kb);
            __syncthreads();
        } else {
            cp_wait<PP_STAGES - 2>();
            __syncthreads();
            {
                const int nk = kb + PP_STAGES - 1;
                if (nk < KB) load_stage(nk % PP_STAGES, nk);
                cp_commit();
            }
        }
        const int stg = (PP_STAGES == 1) ? 0 : (kb % PP_STAGES);
        const uint32_t sb = sbase0 + stg * STAGE_BYTES;
        const float* sxs = reinterpret_cast<const float*>(pp_smem + stg * STAGE_BYTES + (NA + 1) * PP_TILE);
        const float* sws = sxs + 128;

        int t[4][4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int e = 0; e < 4; ++e) t[i][j][e] = 0;

        uint32_t b[2][4][2];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int row = wn * 32 + np * 16 + (lmi >> 1) * 8 + lr;
                const int c = ks * 2 + (lmi & 1);
                const uint32_t addr = sb + NA * PP_TILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
                ldsm_x4(addr, b[ks][2 * np][0], b[ks][2 * np][1], b[ks][2 * np + 1][0], b[ks][2 * np + 1][1]);
            }
        #pragma unroll
        for (int p = 0; p < NA; ++p) {
            if (p == 1) {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) t[i][j][e] <<= 8;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    const int row = wm * 64 + i * 16 + (lmi & 1) * 8 + lr;
                    const int c = ks * 2 + (lmi >> 1);
                    ldsm_x4(sb + p * PP_TILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4), a[0], a[1], a[2], a[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) mma_s8(t[i][j], a, b[ks][j][0], b[ks][j][1]);
                }
        }
        float swc[4][2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = wn * 32 + j * 8 + 2 * t4;
            swc[j][0] = sws[c];
            swc[j][1] = sws[c + 1];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = wm * 64 + i * 16 + g;
            const float s0 = sxs[r], s1 = sxs[r + 8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j][0] = fmaf(pp_i2f<X16>(t[i][j][0]), s0 * swc[j][0], acc[i][j][0]);
                acc[i][j][1] = fmaf(pp_i2f<X16>(t[i][j][1]), s0 * swc[j][1], acc[i][j][1]);
                acc[i][j][2] = fmaf(pp_i2f<X16>(t[i][j][2]), s1 * swc[j][0], acc[i][j][2]);
                acc[i][j][3] = fmaf(pp_i2f<X16>(t[i][j][3]), s1 * swc[j][1], acc[i][j][3]);
            }
        }
        if constexpr (PP_STAGES == 1) __syncthreads();
    }
    if constexpr (PP_STAGES > 1) cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 64 + i * 16 + g + h * 8;
                if (row < M && col < N) {
                    __nv_bfloat162 o;
                    o.x = __float2bfloat16_rn(acc[i][j][2 * h]);
                    o.y = __float2bfloat16_rn(acc[i][j][2 * h + 1]);
                    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)row * N + col) = o;
                }
            }
        }
#endif
}

// ---- Ampere sm_80/86 high-occupancy 64x128x64 2-stage GEMM (25.5-33.5 KiB SMEM -> 2-3 CTAs/SM, 32 acc regs, kGrpM=8 swizzle) ----
constexpr int PP86_BM = 64, PP86_BN = 128;
constexpr int PP86_ATILE = 64 * 64, PP86_BTILE = 128 * 64;

template <bool X16>
__global__ void __launch_bounds__(PP_THREADS, 2)
    k_pp_gemm_sm86(const int8_t* __restrict__ ah, const int8_t* __restrict__ al, const float* __restrict__ xs, const int8_t* __restrict__ wq,
                   const float* __restrict__ wsc, int M, int N, int K, __nv_bfloat16* __restrict__ y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NA = X16 ? 2 : 1;
    constexpr int STAGE_BYTES = NA * PP86_ATILE + PP86_BTILE + (64 + 128) * 4;
    extern __shared__ __align__(128) uint8_t pp_smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;  // 2 warps along M (32 each), 4 warps along N (32 each)
    const int g = lane >> 2, t4 = lane & 3;
    const int num_m = (M + PP86_BM - 1) / PP86_BM;
    const int num_n = (N + PP86_BN - 1) / PP86_BN;
    const int grp_sz = PP_GRP_M * num_n;
    const int grp_id = blockIdx.x / grp_sz;
    const int first_m = grp_id * PP_GRP_M;
    const int cur_m = min(PP_GRP_M, num_m - first_m);
    const int in_grp = blockIdx.x - grp_id * grp_sz;
    const int bm = first_m + (in_grp % cur_m);
    const int bn = in_grp / cur_m;
    const int m0 = bm * PP86_BM, n0 = bn * PP86_BN;
    const int KB = K >> 6, ldsx = K >> 7;
    const uint32_t sbase0 = smem_u32(pp_smem);

    auto load_stage = [&](int s, int kb) {
        const uint32_t sb = sbase0 + s * STAGE_BYTES;
        // A: 64 rows x 4 uint4 = 256 vectors (1 per thread)
        {
            const int row = tid >> 2, c = tid & 3;
            const uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
            const int gm = m0 + row;
            const bool okm = gm < M;
            const size_t ao = (size_t)(okm ? gm : 0) * K + (size_t)kb * 64 + c * 16;
            cp16(sb + so, ah + ao, okm);
            if constexpr (X16) cp16(sb + PP86_ATILE + so, al + ao, okm);
        }
        // B: 128 rows x 4 uint4 = 512 vectors (2 per thread)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * PP_THREADS, row = idx >> 2, c = idx & 3;
            const uint32_t so = row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
            const int gn = n0 + row;
            const bool okn = gn < N;
            cp16(sb + NA * PP86_ATILE + so, wq + (size_t)(okn ? gn : 0) * K + (size_t)kb * 64 + c * 16, okn);
        }
        const uint32_t sc_base = sb + NA * PP86_ATILE + PP86_BTILE;
        if (tid < 64) {
            const int gm = m0 + tid;
            const bool ok = gm < M;
            cp4(sc_base + tid * 4, xs + (size_t)(ok ? gm : 0) * ldsx + (kb >> 1), ok);
        } else if (tid >= 128) {
            const int r = tid - 128, gn = n0 + r;
            const bool ok = gn < N;
            cp4(sc_base + 256 + r * 4, wsc + (size_t)(ok ? gn : 0) * KB + kb, ok);
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    if (KB > 0) load_stage(0, 0);
    cp_commit();

    const int lr = lane & 7, lmi = lane >> 3;
    for (int kb = 0; kb < KB; ++kb) {
        cp_wait<0>();
        __syncthreads();
        if (kb + 1 < KB) load_stage((kb + 1) & 1, kb + 1);
        cp_commit();
        const uint32_t sb = sbase0 + (kb & 1) * STAGE_BYTES;
        const float* sxs = reinterpret_cast<const float*>(pp_smem + (kb & 1) * STAGE_BYTES + NA * PP86_ATILE + PP86_BTILE);
        const float* sws = sxs + 64;

        int t[2][4][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int e = 0; e < 4; ++e) t[i][j][e] = 0;

        uint32_t b[2][4][2];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int row = wn * 32 + np * 16 + (lmi >> 1) * 8 + lr;
                const int c = ks * 2 + (lmi & 1);
                const uint32_t addr = sb + NA * PP86_ATILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4);
                ldsm_x4(addr, b[ks][2 * np][0], b[ks][2 * np][1], b[ks][2 * np + 1][0], b[ks][2 * np + 1][1]);
            }
        #pragma unroll
        for (int p = 0; p < NA; ++p) {
            if (p == 1) {
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) t[i][j][e] <<= 8;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint32_t a[4];
                    const int row = wm * 32 + i * 16 + (lmi & 1) * 8 + lr;
                    const int c = ks * 2 + (lmi >> 1);
                    ldsm_x4(sb + p * PP86_ATILE + row * 64 + ((c ^ ((row >> 1) & 3)) << 4), a[0], a[1], a[2], a[3]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) mma_s8(t[i][j], a, b[ks][j][0], b[ks][j][1]);
                }
        }
        float swc[4][2];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = wn * 32 + j * 8 + 2 * t4;
            swc[j][0] = sws[c];
            swc[j][1] = sws[c + 1];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = wm * 32 + i * 16 + g;
            const float s0 = sxs[r], s1 = sxs[r + 8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j][0] = fmaf(pp_i2f<X16>(t[i][j][0]), s0 * swc[j][0], acc[i][j][0]);
                acc[i][j][1] = fmaf(pp_i2f<X16>(t[i][j][1]), s0 * swc[j][1], acc[i][j][1]);
                acc[i][j][2] = fmaf(pp_i2f<X16>(t[i][j][2]), s1 * swc[j][0], acc[i][j][2]);
                acc[i][j][3] = fmaf(pp_i2f<X16>(t[i][j][3]), s1 * swc[j][1], acc[i][j][3]);
            }
        }
    }
    cp_wait<0>();

    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 32 + i * 16 + g + h * 8;
                if (row < M && col < N) {
                    __nv_bfloat162 o;
                    o.x = __float2bfloat16_rn(acc[i][j][2 * h]);
                    o.y = __float2bfloat16_rn(acc[i][j][2 * h + 1]);
                    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)row * N + col) = o;
                }
            }
        }
#endif
}

}  // namespace pptrunk

static thread_local int8_t* g_pp_ah = nullptr;
static thread_local int8_t* g_pp_al = nullptr;
static thread_local float* g_pp_xs = nullptr;
static thread_local size_t g_pp_rows = 0, g_pp_k = 0;
static thread_local int8_t* g_pp_ah_saved = nullptr;
static thread_local int8_t* g_pp_al_saved = nullptr;
static thread_local float* g_pp_xs_saved = nullptr;
static thread_local size_t g_pp_rows_saved = 0, g_pp_k_saved = 0;
static thread_local bool g_pp_borrowed = false;
static thread_local int g_pp_x16 = 1;
static thread_local int g_pp_major = 0;
static thread_local int g_pp_minor = 0;

bool pp_trunk_init(int max_rows, int max_k, int x16) {
    pp_trunk_pop_borrowed();
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major < 7) return false;
    if (major == 7 && minor < 5) return false;  // sm_70 has no int8 MMA
    g_pp_major = major;
    g_pp_minor = minor;
    g_pp_x16 = x16 ? 1 : 0;
    if (g_pp_ah && g_pp_rows >= (size_t)max_rows && g_pp_k >= (size_t)max_k) return true;
    if (g_pp_ah) { cudaFree(g_pp_ah); g_pp_ah = nullptr; }
    if (g_pp_al) { cudaFree(g_pp_al); g_pp_al = nullptr; }
    if (g_pp_xs) { cudaFree(g_pp_xs); g_pp_xs = nullptr; }
    const size_t n = (size_t)max_rows * max_k;
    const bool ok = cudaMalloc(&g_pp_ah, n) == cudaSuccess &&
                    (!g_pp_x16 || cudaMalloc(&g_pp_al, n) == cudaSuccess) &&
                    cudaMalloc(&g_pp_xs, n / 128 * 4) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        if (g_pp_ah) cudaFree(g_pp_ah);
        if (g_pp_al) cudaFree(g_pp_al);
        if (g_pp_xs) cudaFree(g_pp_xs);
        g_pp_ah = g_pp_al = nullptr;
        g_pp_xs = nullptr;
        return false;
    }
    g_pp_rows = (size_t)max_rows;
    g_pp_k = (size_t)max_k;
    return true;
}
bool pp_trunk_ready(int M, int K) { return g_pp_ah && M >= 9 && (size_t)M <= g_pp_rows && (size_t)K <= g_pp_k && (K % 128) == 0; }
int pp_trunk_tile_rows(int M, int K) {
    return g_pp_ah && (size_t)M > g_pp_rows && (size_t)K <= g_pp_k && (K % 128) == 0 ? (int)g_pp_rows : 0;
}
size_t pp_trunk_borrow_bytes(int max_rows, int max_k) {
    if (g_pp_major < 7 || (g_pp_major == 7 && g_pp_minor < 5) || max_rows <= 0 || max_k <= 0) return 0;
    const size_t n = (size_t)max_rows * (size_t)max_k;
    const size_t n_al = (n + 255) & ~(size_t)255;
    const size_t xs_bytes = (n / 128 * sizeof(float) + 255) & ~(size_t)255;
    return (g_pp_x16 ? 2 * n_al : n_al) + xs_bytes;
}
void pp_trunk_push_borrowed(void* buf, int max_rows, int max_k) {
    if (!buf || max_rows <= 0 || max_k <= 0 || g_pp_borrowed) return;
    g_pp_ah_saved = g_pp_ah; g_pp_al_saved = g_pp_al; g_pp_xs_saved = g_pp_xs;
    g_pp_rows_saved = g_pp_rows; g_pp_k_saved = g_pp_k;
    uint8_t* p = static_cast<uint8_t*>(buf);
    const size_t n = (size_t)max_rows * (size_t)max_k;
    const size_t n_al = (n + 255) & ~(size_t)255;
    g_pp_ah = reinterpret_cast<int8_t*>(p); p += n_al;
    if (g_pp_x16) { g_pp_al = reinterpret_cast<int8_t*>(p); p += n_al; }
    else g_pp_al = nullptr;
    g_pp_xs = reinterpret_cast<float*>(p);
    g_pp_rows = (size_t)max_rows; g_pp_k = (size_t)max_k; g_pp_borrowed = true;
}
void pp_trunk_pop_borrowed() {
    if (!g_pp_borrowed) return;
    g_pp_ah = g_pp_ah_saved; g_pp_al = g_pp_al_saved; g_pp_xs = g_pp_xs_saved;
    g_pp_rows = g_pp_rows_saved; g_pp_k = g_pp_k_saved;
    g_pp_ah_saved = nullptr; g_pp_al_saved = nullptr; g_pp_xs_saved = nullptr;
    g_pp_rows_saved = 0; g_pp_k_saved = 0; g_pp_borrowed = false;
}

template <bool X16, int NS>
static void pp_gemm_launch_ns(const int8_t* q, const float* sc, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st) {
    constexpr int NA = X16 ? 2 : 1;
    constexpr int SMEM = NS * ((NA + 1) * pptrunk::PP_TILE + 2 * 128 * 4);
    static thread_local bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(pptrunk::k_pp_gemm<X16, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        attr = true;
    }
    const int nblk = ((M + 127) / 128) * ((N + 127) / 128);
    pptrunk::k_pp_gemm<X16, NS><<<nblk, pptrunk::PP_THREADS, SMEM, st>>>(g_pp_ah, g_pp_al, g_pp_xs, q, sc, M, N, K, y);
}

template <bool X16>
static void pp_gemm_launch_sm86(const int8_t* q, const float* sc, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st) {
    constexpr int NA = X16 ? 2 : 1;
    constexpr int SMEM = 2 * (NA * pptrunk::PP86_ATILE + pptrunk::PP86_BTILE + (64 + 128) * 4);
    static thread_local bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(pptrunk::k_pp_gemm_sm86<X16>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        attr = true;
    }
    const int nblk = ((M + 63) / 64) * ((N + 127) / 128);
    pptrunk::k_pp_gemm_sm86<X16><<<nblk, pptrunk::PP_THREADS, SMEM, st>>>(g_pp_ah, g_pp_al, g_pp_xs, q, sc, M, N, K, y);
}

template <bool X16>
static void pp_gemm_launch(const int8_t* q, const float* sc, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st) {
    static const int sm86_env = std::getenv("NCX_PP_SM86") ? std::atoi(std::getenv("NCX_PP_SM86")) : -1;
    const bool use_sm86 = (sm86_env >= 0) ? (sm86_env != 0) : (g_pp_major == 8 && g_pp_minor < 9);
    if (use_sm86) pp_gemm_launch_sm86<X16>(q, sc, M, N, K, y, st);
    else if (g_pp_major >= 8) pp_gemm_launch_ns<X16, 3>(q, sc, M, N, K, y, st);
    else pp_gemm_launch_ns<X16, 1>(q, sc, M, N, K, y, st);  // Turing sm_75: no cp.async -> NS=1 halves SMEM (25 KiB X16 / 17 KiB X8) for 2x occupancy
}

void launch_pp_gemm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs,
                         __nv_bfloat16* y, cudaStream_t st) {
    if (!g_pp_ah || g_pp_rows == 0) return;
    const int step = (int)g_pp_rows;
    for (int m0 = 0; m0 < M; m0 += step) {
        const int mc = std::min(step, M - m0);
        const __nv_bfloat16* xm = x + (size_t)m0 * K;
        __nv_bfloat16* ym = y + (size_t)m0 * N;
        const long long items = (long long)mc * (K / 128);
        const unsigned blocks = (unsigned)std::min<long long>((items + 7) / 8, 1 << 20);
        if (g_pp_x16) {
            if (act) pptrunk::k_pp_xq<true, true><<<blocks, 256, 0, st>>>(xm, mc, K, fwht ? 1 : 0, cs, g_pp_ah, g_pp_al, g_pp_xs);
            else pptrunk::k_pp_xq<true, false><<<blocks, 256, 0, st>>>(xm, mc, K, fwht ? 1 : 0, cs, g_pp_ah, g_pp_al, g_pp_xs);
            pp_gemm_launch<true>(q, sc, mc, N, K, ym, st);
        } else {
            if (act) pptrunk::k_pp_xq<false, true><<<blocks, 256, 0, st>>>(xm, mc, K, fwht ? 1 : 0, cs, g_pp_ah, g_pp_al, g_pp_xs);
            else pptrunk::k_pp_xq<false, false><<<blocks, 256, 0, st>>>(xm, mc, K, fwht ? 1 : 0, cs, g_pp_ah, g_pp_al, g_pp_xs);
            pp_gemm_launch<false>(q, sc, mc, N, K, ym, st);
        }
    }
}
#else
bool pp_trunk_init(int, int, int) { return false; }
bool pp_trunk_ready(int, int) { return false; }
int pp_trunk_tile_rows(int, int) { return 0; }
size_t pp_trunk_borrow_bytes(int, int) { return 0; }
void pp_trunk_push_borrowed(void*, int, int) {}
void pp_trunk_pop_borrowed() {}
void launch_pp_gemm_bf16(const int8_t*, const float*, const __nv_bfloat16*, int, int, int, bool, bool, float, __nv_bfloat16*, cudaStream_t) {}
#endif
