// ncx_expert_grouped_hip.inc - Cleanroom AMD HIP grouped prefill routed-expert kernels (ncx/hip-multiarch).
// Included by ncx_expert_grouped.inc (inside namespace ncx).
//
// Paths:
//   1. Native Wave32 INT8 WMMA (RDNA4 gfx120x & RDNA3/3.5 gfx11xx):
//      - Work items of 32 (NT_M=2) or 64 (NT_M=4) pairs per expert sharing every weight load & decode.
//      - XOR-swizzled int8 activation LDS (zero bank conflicts on uint2/ds_read_b64 on gfx12 & uint4/ds_read_b128 on gfx11).
//      - Direct register decode to packed int8 (MXFP4 via mx4_i8, S3_K via carry-free SWAR with zero LDS LUT, E8P via neg_bytes).
//      - __builtin_amdgcn_s_setprio(1/0) on gfx12; #pragma unroll 1/2 on gfx11 to keep VGPRs <= 128 (zero spills).
//   2. Legacy FP16 WMMA fallback (gfx11/gfx12, selected when NCX_GROUPED_I8=0 for A/B).
//   3. Zero-spill RDNA2 (gfx1030/1031/1032) grouped prefill using __builtin_amdgcn_fdot2 (v_dot2_f32_f16), 64x16 tile, 4 acc/thread.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

static int g_grouped_i8 = 0;
static int g_r2_sdot4 = 0;

// Bucketed work-item builder for HIP INT8 WMMA grouped prefill:
// routes small experts (<=16 pairs) -> bucket 0 (NT_M=1), medium (17..32) -> bucket 1 (NT_M=2),
// and large (>32, split in chunks of 64 with tail routed to its tightest bucket) -> bucket 2 (NT_M=4).
__global__ void k_group_pairs_bucket_hip(
    const ExpDesc* __restrict__ tab,
    const int* __restrict__ ids, const int* __restrict__ pl, int np,
    int* __restrict__ order,
    int* __restrict__ wl_e, int* __restrict__ wl_s, int* __restrict__ wl_c,
    int stride, int* __restrict__ ng3) {
    __shared__ int cnt[512], start[512], fill[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[pl ? pl[i] : i];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        int n0 = 0, n1 = 0, n2 = 0;
        for (int e = 0; e < 512; ++e) {
            const int c = cnt[e];
            start[e] = s;
            int off = s;
            int rem = c;
            while (rem > 32) {
                const int take = min(64, rem);
                const int idx = 2 * stride + n2++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = take;
                off += take; rem -= take;
            }
            if (rem > 16) {
                const int idx = stride + n1++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = rem;
            } else if (rem > 0) {
                const int idx = n0++;
                wl_e[idx] = e; wl_s[idx] = off; wl_c[idx] = rem;
            }
            s += c;
        }
        ng3[0] = n0;
        ng3[1] = n1;
        ng3[2] = n2;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
}

static int hip_grouped_arch_gen() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    const int idx = dev & 15;
    static int gens[16] = {};
    if (gens[idx] != 0) return gens[idx];
    cudaDeviceProp p{};
    int gval = -1;
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        const char* g = p.gcnArchName;
        if (std::strncmp(g, "gfx120", 6) == 0) gval = 12;
        else if (std::strncmp(g, "gfx11", 5) == 0) gval = 11;
        else if (std::strncmp(g, "gfx1030", 7) == 0 || std::strncmp(g, "gfx1031", 7) == 0 || std::strncmp(g, "gfx1032", 7) == 0) gval = 10;
    }
    gens[idx] = gval;
    return gval;
}

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX12__) || defined(__GFX11__))
#define NCX_HAVE_WMMA 1
typedef _Float16 ncx_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 ncx_h16 __attribute__((ext_vector_type(16)));
typedef float ncx_f8 __attribute__((ext_vector_type(8)));
typedef int32_t ncx_i2 __attribute__((ext_vector_type(2)));
typedef int32_t ncx_i4 __attribute__((ext_vector_type(4)));
typedef int32_t ncx_i8 __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
typedef ncx_h8 ncx_frag;
typedef ncx_i2 ncx_ifrag;
constexpr int NCX_CPT = 1;  // codec chunks (8 weights) a lane supplies per 16 x 16 tile
__device__ __forceinline__ ncx_f8 ncx_wmma(const ncx_frag& a, const ncx_frag& b, const ncx_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
__device__ __forceinline__ ncx_i8 ncx_wmma_i8(const ncx_ifrag& a, const ncx_ifrag& b, const ncx_i8& c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
__device__ __forceinline__ int ncx_tok(int i, int h) { return 8 * h + i; }
#else
typedef ncx_h16 ncx_frag;
typedef ncx_i4 ncx_ifrag;
constexpr int NCX_CPT = 2;
__device__ __forceinline__ ncx_f8 ncx_wmma(const ncx_frag& a, const ncx_frag& b, const ncx_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ ncx_i8 ncx_wmma_i8(const ncx_ifrag& a, const ncx_ifrag& b, const ncx_i8& c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
__device__ __forceinline__ int ncx_tok(int i, int h) { return 2 * i + h; }
#endif
#endif

constexpr int NCX_WXS1 = 768 + 8;    // halves per activation row in shared memory (f16 w1)
constexpr int NCX_WXS2 = 1024 + 8;   // halves per activation row in shared memory (f16 w2)

// Carry-free SWAR unpack of 4 S3_K weights: lo_b = 4 x 2-bit low fields, hi_n = 4 x 1-bit high bits -> 4 signed int8 (2q - 7)
__device__ __forceinline__ int ncx_s3_unpack4(uint32_t lo_b, uint32_t hi_n) {
    const uint32_t e = lo_b & 0x33u;
    const uint32_t o = lo_b & 0xCCu;
    const uint32_t lo2 = ((e * 0x00002002u) & 0x00060006u) | ((o * 0x00080080u) & 0x06000600u);
    const uint32_t hi2 = ((hi_n & 0xFu) * 0x01020408u) & 0x08080808u;
    return (int)(((lo2 | hi2) + 0x79797979u) ^ 0x80808080u);
}

#if defined(NCX_HAVE_WMMA)
__device__ __forceinline__ ncx_frag ncx_load_a(const _Float16* xs, int stride, int m, int k0, int h) {
#if defined(__GFX12__)
    return *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0 + 8 * h);
#else
    (void)h;
    const ncx_h8 lo = *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0), hi = *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0 + 8);
    ncx_frag f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { f[j] = lo[j]; f[8 + j] = hi[j]; }
    return f;
#endif
}
__device__ __forceinline__ void ncx_pack8(ncx_frag& b, int off, const float (&w)[8]) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) b[off + j] = (_Float16)w[j];
}

// XOR-swizzled LDS indexing for int8 activation rows of width STRIDE (multiple of 256):
//   gfx12: 8-byte (uint2) chunks, swz = c8 ^ (row & 15) -> zero bank conflicts on ds_read_b64 across 16 rows
//   gfx11: 16-byte (uint4) chunks, swz = c16 ^ (row & 7) -> zero bank conflicts on ds_read_b128 across 8 rows
__device__ __forceinline__ int ncx_swz_u32_off(int row, int byte_col) {
#if defined(__GFX12__)
    const int c8 = byte_col >> 3;
    return ((c8 ^ (row & 15)) << 3) | (byte_col & 4);
#else
    const int c16 = byte_col >> 4;
    return ((c16 ^ (row & 7)) << 4) | (byte_col & 12);
#endif
}

__device__ __forceinline__ ncx_ifrag ncx_load_a_i8_swz(const int8_t* xs, int row_stride, int row, int k_tile_off, int hh) {
#if defined(__GFX12__)
    const int c8 = (k_tile_off + 8 * hh) >> 3;
    return *reinterpret_cast<const ncx_i2*>(xs + row * row_stride + ((c8 ^ (row & 15)) << 3));
#else
    (void)hh;
    const int c16 = k_tile_off >> 4;
    return *reinterpret_cast<const ncx_i4*>(xs + row * row_stride + ((c16 ^ (row & 7)) << 4));
#endif
}

// Decode one 8-weight codec chunk (E8P or S3_K) directly into 2 packed signed int32 words (8 int8 weights)
__device__ __forceinline__ void ncx_dec8_i8_sk(int code, const SbRaw& r, int& w0, int& w1) {
    if (code == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        w0 = (int)neg_bytes(r.b, sign_mask4(sg & 0xFu));
        w1 = (int)neg_bytes(r.c, sign_mask4((sg >> 4) & 0xFu));
    } else {
        w0 = ncx_s3_unpack4(r.a & 0xFFu, r.b & 0xFu);
        w1 = ncx_s3_unpack4((r.a >> 8) & 0xFFu, (r.b >> 4) & 0xFu);
    }
}

// Decode 16 (gfx11) or 8 (gfx12) MXFP4 weights into ncx_ifrag directly from packed nibble bytes
__device__ __forceinline__ ncx_ifrag ncx_load_mx_ifrag(const uint8_t* wb, int cols, int row, int k_off, int hh) {
#if defined(__GFX12__)
    const uint32_t w = *reinterpret_cast<const uint32_t*>(wb + (size_t)row * (cols >> 1) + ((k_off + 8 * hh) >> 1));
    return ncx_i2{sm86q::mx4_i8(w & 0xFFFFu), sm86q::mx4_i8(w >> 16)};
#else
    (void)hh;
    const uint2 w = *reinterpret_cast<const uint2*>(wb + (size_t)row * (cols >> 1) + (k_off >> 1));
    return ncx_i4{sm86q::mx4_i8(w.x & 0xFFFFu), sm86q::mx4_i8(w.x >> 16),
                  sm86q::mx4_i8(w.y & 0xFFFFu), sm86q::mx4_i8(w.y >> 16)};
#endif
}
#endif

// ------------------------------------------------------------------------------------------------
// 1. Native Wave32 INT8 WMMA Grouped Prefill W1: NT_M in {1, 2, 4} (16, 32, or 64 pairs per expert item)
//    Grid: (4096 / 128, work_items), Block: 256 (8 warps x 16 weight rows).
// ------------------------------------------------------------------------------------------------
template <int NT_M>
__global__ void __launch_bounds__(256) k_expert_w1_i8w(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
    float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768, GM = 16 * NT_M;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * COLS];
    __shared__ float xsc[GM * (COLS / 128)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;

    // Prologue: 6 warps quantize the 6 x 128 latent chunks of all GM token rows into XOR-swizzled int8 LDS
    if (warp < COLS / 128) {
        const int col0 = warp * 128 + lane * 4;
        #pragma unroll 1
        for (int q = 0; q < GM; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            float sc = 0.f;
            uint32_t wh = 0u, wl = 0u;
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + col0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
                sm86q::quant128<false>(v, sc, wh, wl);
            }
            *reinterpret_cast<uint32_t*>(xs + q * COLS + ncx_swz_u32_off(q, col0)) = wh;
            if (lane == 0) xsc[q * 6 + warp] = sc;
        }
    }
    __syncthreads();

    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    if (d.c1 == DC_MX) {
        const uint8_t* wb = d.base;
        const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
        #pragma unroll 1
        for (int k32 = 0; k32 < COLS; k32 += 32) {
            const uint32_t e = sb[(size_t)row * (COLS >> 5) + (k32 >> 5)];
            const float wsc = (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
            ncx_i8 itile[NT_M];
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};

            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int k_off = k32 + 16 * t;
                const ncx_ifrag b = ncx_load_mx_ifrag(wb, COLS, row, k_off, hh);
#if defined(__GFX12__)
                __builtin_amdgcn_s_setprio(1);
#endif
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                    itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                }
#if defined(__GFX12__)
                __builtin_amdgcn_s_setprio(0);
#endif
            }
            const int ch = k32 >> 7;
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q = mi * 16 + ncx_tok(i, hh);
                    facc[mi][i] = fmaf((float)itile[mi][i], wsc * xsc[q * 6 + ch], facc[mi][i]);
                }
            }
        }
    } else {
        // E8P / S3_K: 1 scale per 64 weights (4 WMMA k-steps of 16)
        const int code = d.c1;
        #pragma unroll 1
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
            #pragma unroll 1
            for (int sb64 = 0; sb64 < 4; ++sb64) {
                const int k64 = sbi * 256 + sb64 * 64;
                SbRaw rr[4 * NCX_CPT];
                #pragma unroll
                for (int t = 0; t < 4; ++t)
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u)
                        sb_load1(code, d.base, ROWS, COLS, row, sbi, sb64 * 8 + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                if (code == DC_E8P) {
                    #pragma unroll
                    for (int i = 0; i < 4 * NCX_CPT; ++i) sb_load2(DC_E8P, rr[i], e8p);
                }
                const float wsc = (code == DC_S3) ? (0.5f * rr[0].eff) : rr[0].eff;
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};

#if defined(__GFX11__)
                #pragma unroll 2
#else
                #pragma unroll
#endif
                for (int t = 0; t < 4; ++t) {
                    const int k_off = k64 + 16 * t;
#if defined(__GFX12__)
                    int w0, w1;
                    ncx_dec8_i8_sk(code, rr[t], w0, w1);
                    const ncx_ifrag b = {w0, w1};
                    __builtin_amdgcn_s_setprio(1);
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
                    __builtin_amdgcn_s_setprio(0);
#else
                    int w0, w1, w2, w3;
                    ncx_dec8_i8_sk(code, rr[2 * t], w0, w1);
                    ncx_dec8_i8_sk(code, rr[2 * t + 1], w2, w3);
                    const ncx_ifrag b = {w0, w1, w2, w3};
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, COLS, mi * 16 + n, k_off, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
#endif
                }
                const int ch = k64 >> 7;
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = mi * 16 + ncx_tok(i, hh);
                        facc[mi][i] = fmaf((float)itile[mi][i], wsc * xsc[q * 6 + ch], facc[mi][i]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = facc[mi][i];
        }
    }
#endif
}

// Fused activation + optional FWHT128 + symmetric int8 quantize for INT8 WMMA grouped W2:
// reads float h[p][4096], writes int8 aq[p][4096] (stride 4096 or 8192 via aq_stride) + float asc[p][32].
// Grid: (4096 / 1024 = 4, np), Block: 256 (8 warps x 128 elements). Zero shared memory.
__global__ void __launch_bounds__(256) k_expert_act_q8_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const float* __restrict__ h, float clamp_scale, int8_t* __restrict__ aq, float* __restrict__ asc) {
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ch = blockIdx.x * 8 + warp;  // 0..31
    const bool fw = (tab[ids[p]].flags & 2) != 0;
    const float4 hv = *reinterpret_cast<const float4*>(h + (size_t)p * 4096 + ch * 128 + lane * 4);
    float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
    if (fw) warp_fwht128(v, lane);
    float sc;
    uint32_t wh, wl;
    sm86q::quant128<false>(v, sc, wh, wl);
    *reinterpret_cast<uint32_t*>(aq + (size_t)p * 4096 + ch * 128 + lane * 4) = wh;
    if (lane == 0) asc[(size_t)p * 32 + ch] = sc;
}

// ------------------------------------------------------------------------------------------------
// 2. Native Wave32 INT8 WMMA Grouped Prefill W2: NT_M in {1, 2, 4} (16, 32, or 64 pairs per expert item)
//    K = 4096 tiled in 8 stages of 512 bytes -> 16 KiB (NT_M=2) or 32 KiB (NT_M=4) XOR-swizzled LDS!
//    Grid: (768 / 128 = 6, work_items), Block: 256 (8 warps x 16 weight rows).
// ------------------------------------------------------------------------------------------------
template <int NT_M>
__global__ void __launch_bounds__(256) k_expert_w2_i8w(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, const uint8_t* __restrict__ e8p,
    float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 16 * NT_M;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * KT];
    __shared__ float xsc[GM * (KT / 128)];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;

    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        __syncthreads();
        // 256 threads load GM * 512 bytes = GM * 32 uint4 chunks into XOR-swizzled xs
        for (int idx = tid; idx < GM * (KT / 16); idx += 256) {
            const int q = idx >> 5;            // 0..GM-1
            const int c16 = idx & 31;          // 0..31 (16-byte chunks)
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (q < cnt) v = *reinterpret_cast<const uint4*>(aq + (size_t)order[s0 + q] * COLS + kt * KT + c16 * 16);
#if defined(__GFX12__)
            const int c8_0 = c16 * 2, c8_1 = c16 * 2 + 1;
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_0 ^ (q & 15)) << 3)) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_1 ^ (q & 15)) << 3)) = make_uint2(v.z, v.w);
#else
            *reinterpret_cast<uint4*>(xs + q * KT + ((c16 ^ (q & 7)) << 4)) = v;
#endif
        }
        for (int idx = tid; idx < GM * 4; idx += 256) {
            const int q = idx >> 2, c4 = idx & 3;
            xsc[q * 4 + c4] = (q < cnt) ? asc[(size_t)order[s0 + q] * 32 + kt * 4 + c4] : 0.f;
        }
        __syncthreads();

        if (d.c2 == DC_MX) {
            const uint8_t* wb = base;
            const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
            #pragma unroll 1
            for (int lk32 = 0; lk32 < KT; lk32 += 32) {
                const int gk32 = kt * KT + lk32;
                const uint32_t e = sb[(size_t)row * (COLS >> 5) + (gk32 >> 5)];
                const float wsc = (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};

                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const ncx_ifrag b = ncx_load_mx_ifrag(wb, COLS, row, gk32 + 16 * t, hh);
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(1);
#endif
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk32 + 16 * t, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
#if defined(__GFX12__)
                    __builtin_amdgcn_s_setprio(0);
#endif
                }
                const int c4 = lk32 >> 7;
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int q = mi * 16 + ncx_tok(i, hh);
                        facc[mi][i] = fmaf((float)itile[mi][i], wsc * xsc[q * 4 + c4], facc[mi][i]);
                    }
                }
            }
        } else {
            const int code = d.c2;
            #pragma unroll 1
            for (int sl = 0; sl < 2; ++sl) {
                const int sbi = kt * 2 + sl;
                #pragma unroll 1
                for (int sb64 = 0; sb64 < 4; ++sb64) {
                    const int lk64 = sl * 256 + sb64 * 64;
                    SbRaw rr[4 * NCX_CPT];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        #pragma unroll
                        for (int u = 0; u < NCX_CPT; ++u)
                            sb_load1(code, base, ROWS, COLS, row, sbi, sb64 * 8 + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                    if (code == DC_E8P) {
                        #pragma unroll
                        for (int i = 0; i < 4 * NCX_CPT; ++i) sb_load2(DC_E8P, rr[i], e8p);
                    }
                    const float wsc = (code == DC_S3) ? (0.5f * rr[0].eff) : rr[0].eff;
                    ncx_i8 itile[NT_M];
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};

#if defined(__GFX11__)
                    #pragma unroll 2
#else
                    #pragma unroll
#endif
                    for (int t = 0; t < 4; ++t) {
                        const int lk_off = lk64 + 16 * t;
#if defined(__GFX12__)
                        int w0, w1;
                        ncx_dec8_i8_sk(code, rr[t], w0, w1);
                        const ncx_ifrag b = {w0, w1};
                        __builtin_amdgcn_s_setprio(1);
                        #pragma unroll
                        for (int mi = 0; mi < NT_M; ++mi) {
                            const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk_off, hh);
                            itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                        }
                        __builtin_amdgcn_s_setprio(0);
#else
                        int w0, w1, w2, w3;
                        ncx_dec8_i8_sk(code, rr[2 * t], w0, w1);
                        ncx_dec8_i8_sk(code, rr[2 * t + 1], w2, w3);
                        const ncx_ifrag b = {w0, w1, w2, w3};
                        #pragma unroll
                        for (int mi = 0; mi < NT_M; ++mi) {
                            const ncx_ifrag a = ncx_load_a_i8_swz(xs, KT, mi * 16 + n, lk_off, hh);
                            itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                        }
#endif
                    }
                    const int c4 = lk64 >> 7;
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int q = mi * 16 + ncx_tok(i, hh);
                            facc[mi][i] = fmaf((float)itile[mi][i], wsc * xsc[q * 4 + c4], facc[mi][i]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = facc[mi][i];
        }
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 3. Legacy FP16 WMMA Grouped Prefill (kept for NCX_GROUPED_I8=0 A/B comparison)
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_expert_w1_w(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
                                                      float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) _Float16 xs[NCX_GPC * NCX_WXS1];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    if (warp < COLS / 128) {
        for (int q = 0; q < NCX_GPC; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
            }
            _Float16* xp = &xs[q * NCX_WXS1 + warp * 128 + lane * 4];
            xp[0] = (_Float16)v[0]; xp[1] = (_Float16)v[1]; xp[2] = (_Float16)v[2]; xp[3] = (_Float16)v[3];
        }
    }
    __syncthreads();
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    ncx_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        #pragma unroll 1
        for (int kg = 0; kg < 2; ++kg) {
            SbRaw rr[8 * NCX_CPT];
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
            #pragma unroll
            for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c1, rr[i], e8p);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                ncx_frag b;
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) { float w[8]; sb_decode8(d.c1, rr[t * NCX_CPT + u], w); ncx_pack8(b, 8 * u, w); }
                const ncx_frag a = ncx_load_a(xs, NCX_WXS1, n, sbi * 256 + kg * 128 + 16 * t, hh);
                c = ncx_wmma(a, b, c);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = ncx_tok(i, hh);
        if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = c[i];
    }
#endif
}

__global__ void __launch_bounds__(256) k_expert_w2_w(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) _Float16 xs[NCX_GPC * NCX_WXS2];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    ncx_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < NCX_GPC * 256; i += 256) {
            const int q = i >> 8, c4 = i & 255;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * 1024 + c4 * 4);
            _Float16* xp = &xs[q * NCX_WXS2 + c4 * 4];
            xp[0] = (_Float16)v.x; xp[1] = (_Float16)v.y; xp[2] = (_Float16)v.z; xp[3] = (_Float16)v.w;
        }
        __syncthreads();
        #pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
            #pragma unroll 1
            for (int kg = 0; kg < 2; ++kg) {
                SbRaw rr[8 * NCX_CPT];
                #pragma unroll
                for (int t = 0; t < 8; ++t)
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                #pragma unroll
                for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c2, rr[i], e8p);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    ncx_frag b;
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) { float w[8]; sb_decode8(d.c2, rr[t * NCX_CPT + u], w); ncx_pack8(b, 8 * u, w); }
                    const ncx_frag a = ncx_load_a(xs, NCX_WXS2, n, sl * 256 + kg * 128 + 16 * t, hh);
                    c = ncx_wmma(a, b, c);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = ncx_tok(i, hh);
        if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = c[i];
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 4. RDNA2 (gfx1030/1031/1032) Zero-Spill Grouped Prefill Experts using v_dot2_f32_f16
//    Work items of 16 pairs per expert (GM=16), block = 256 threads (16 tokens x 16 row groups of 4 rows -> 64x16 tile).
//    Only 4 FP32 accumulators per thread -> zero VGPR spills, high occupancy!
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) k_expert_w1_r2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
    float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ uint32_t xa[16][COLS / 2 + 4];   // [16 tokens][384 v2f16] = 24.8 KiB
    alignas(16) __shared__ uint32_t xw[64][16 + 4];          // [64 rows][16 v2f16 = 32 weights] = 5.1 KiB
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (warp < COLS / 128) {
        #pragma unroll 1
        for (int q = 0; q < 16; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
            }
            v2f16 h0 = {(_Float16)v[0], (_Float16)v[1]};
            v2f16 h1 = {(_Float16)v[2], (_Float16)v[3]};
            uint32_t u0, u1;
            __builtin_memcpy(&u0, &h0, 4);
            __builtin_memcpy(&u1, &h1, 4);
            xa[q][warp * 64 + lane * 2 + 0] = u0;
            xa[q][warp * 64 + lane * 2 + 1] = u1;
        }
    }
    __syncthreads();

    const int r0 = blockIdx.x * 64;
    const int tm = tid & 15;   // 0..15 token
    const int tn = tid >> 4;   // 0..15 (owns rows 4*tn .. 4*tn+3)
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    // 256 threads decode 64 rows x 32 weights per k32 tile (each thread decodes 1 chunk of 8 weights: lr = tid >> 2, lc = tid & 3)
    const int lr = tid >> 2, lc = tid & 3;
    #pragma unroll 1
    for (int k32 = 0; k32 < COLS; k32 += 32) {
        SbRaw rr;
        const int sbi = k32 >> 8;
        const int chunk = ((k32 & 255) >> 3) + lc;
        sb_load1(d.c1, d.base, ROWS, COLS, r0 + lr, sbi, chunk, rr);
        sb_load2(d.c1, rr, e8p);
        float w[8];
        sb_decode8(d.c1, rr, w);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            v2f16 hp = {(_Float16)w[2 * p], (_Float16)w[2 * p + 1]};
            uint32_t up;
            __builtin_memcpy(&up, &hp, 4);
            xw[lr][lc * 4 + p] = up;
        }
        __syncthreads();

        #pragma unroll 2
        for (int kp = 0; kp < 16; ++kp) {
            const uint32_t ua = xa[tm][(k32 >> 1) + kp];
            v2f16 va;
            __builtin_memcpy(&va, &ua, 4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t ub = xw[tn * 4 + j][kp];
                v2f16 vb;
                __builtin_memcpy(&vb, &ub, 4);
                acc[j] = __builtin_amdgcn_fdot2(va, vb, acc[j], false);
            }
        }
        __syncthreads();
    }

    if (tm < cnt) {
        const int p = order[s0 + tm];
        #pragma unroll
        for (int j = 0; j < 4; ++j) h[(size_t)p * ROWS + r0 + tn * 4 + j] = acc[j];
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_expert_w2_r2(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    using v2f16 = _Float16 __attribute__((ext_vector_type(2)));
    constexpr int ROWS = 768, COLS = 4096, KT = 512;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ uint32_t xa[16][KT / 2 + 4];   // [16 tokens][256 v2f16] = 16.6 KiB
    alignas(16) __shared__ uint32_t xw[64][16 + 4];       // [64 rows][16 v2f16] = 5.1 KiB
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x;
    const int r0 = blockIdx.x * 64;
    const int tm = tid & 15;
    const int tn = tid >> 4;
    const int lr = tid >> 2, lc = tid & 3;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        for (int i = tid; i < 16 * (KT / 4); i += 256) {
            const int q = i >> 7, c4 = i & 127;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * KT + c4 * 4);
            v2f16 h0 = {(_Float16)v.x, (_Float16)v.y};
            v2f16 h1 = {(_Float16)v.z, (_Float16)v.w};
            uint32_t u0, u1;
            __builtin_memcpy(&u0, &h0, 4);
            __builtin_memcpy(&u1, &h1, 4);
            xa[q][c4 * 2 + 0] = u0;
            xa[q][c4 * 2 + 1] = u1;
        }
        __syncthreads();

        #pragma unroll 1
        for (int lk32 = 0; lk32 < KT; lk32 += 32) {
            const int gk32 = kt * KT + lk32;
            SbRaw rr;
            sb_load1(d.c2, base, ROWS, COLS, r0 + lr, gk32 >> 8, ((gk32 & 255) >> 3) + lc, rr);
            sb_load2(d.c2, rr, e8p);
            float w[8];
            sb_decode8(d.c2, rr, w);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                v2f16 hp = {(_Float16)w[2 * p], (_Float16)w[2 * p + 1]};
                uint32_t up;
                __builtin_memcpy(&up, &hp, 4);
                xw[lr][lc * 4 + p] = up;
            }
            __syncthreads();

            #pragma unroll 2
            for (int kp = 0; kp < 16; ++kp) {
                const uint32_t ua = xa[tm][(lk32 >> 1) + kp];
                v2f16 va;
                __builtin_memcpy(&va, &ua, 4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t ub = xw[tn * 4 + j][kp];
                    v2f16 vb;
                    __builtin_memcpy(&vb, &ub, 4);
                    acc[j] = __builtin_amdgcn_fdot2(va, vb, acc[j], false);
                }
            }
            __syncthreads();
        }
    }

    if (tm < cnt) {
        const int p = order[s0 + tm];
        #pragma unroll
        for (int j = 0; j < 4; ++j) y[(size_t)p * ROWS + r0 + tn * 4 + j] = acc[j];
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 5. RDNA2 (gfx1030/1031/1032) Zero-Spill v_dot4_i32_i8 (sdot4) 8-Row Grouped Prefill
//    4 MACs/instr (2x MAC throughput vs fdot2), direct register decode (MXFP4/S3_K/E8P -> int8),
//    2 rows/warp x 8 tokens = 16 FP32 accumulators -> zero VGPR spills, <= 6 KiB LDS!
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) k_expert_w1_r2_sdot4(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
    float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 4096, COLS = 768, GM = 8, RW = 2;
    const int it = (int)blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][COLS];
    __shared__ float xsc[GM][6];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (warp < COLS / 128) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int tok = order[s0 + q] / K10;
            float v[4];
            const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
            if (d.flags & 1) warp_fwht128(v, lane);
            float sc;
            uint32_t wh, wl;
            sm86q::quant128<false>(v, sc, wh, wl);
            *reinterpret_cast<uint32_t*>(&xs[q][warp * 128 + lane * 4]) = wh;
            if (lane == 0) xsc[q][warp] = sc;
        }
    }
    __syncthreads();

    const int r0 = (int)blockIdx.x * (8 * RW) + warp * RW;
    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.f;

    if (d.c1 == DC_MX) {
        const uint8_t* wb = d.base;
        const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
        #pragma unroll 1
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                const uint32_t nb = *reinterpret_cast<const uint32_t*>(wb + (size_t)(r0 + j) * (COLS >> 1) + sbi * 128 + lane * 4);
                const uint32_t e = sb[(size_t)(r0 + j) * (COLS >> 5) + sbi * 8 + (lane >> 2)];
                w0[j] = sm86q::mx4_i8(nb & 0xFFFFu);
                w1[j] = sm86q::mx4_i8(nb >> 16);
                wsc[j] = (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
            }
            const int ch = sbi * 2 + (lane >> 4);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                const int2 xh = *reinterpret_cast<const int2*>(&xs[q][sbi * 256 + lane * 8]);
                const float xl = xsc[q][ch];
                #pragma unroll
                for (int j = 0; j < RW; ++j) {
                    int s = __dp4a(w0[j], xh.x, 0);
                    s = __dp4a(w1[j], xh.y, s);
                    acc[j][q] = fmaf((float)s, wsc[j] * xl, acc[j][q]);
                }
            }
        }
    } else {
        const int code = d.c1;
        #pragma unroll 1
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW];
            #pragma unroll
            for (int j = 0; j < RW; ++j) {
                SbRaw rr;
                sb_load1(code, d.base, ROWS, COLS, r0 + j, sbi, lane, rr);
                if (code == DC_E8P) {
                    sb_load2(DC_E8P, rr, e8p);
                    const uint32_t sg = rr.a >> 8;
                    w0[j] = (int)neg_bytes(rr.b, sign_mask4(sg & 0xFu));
                    w1[j] = (int)neg_bytes(rr.c, sign_mask4((sg >> 4) & 0xFu));
                    wsc[j] = rr.eff;
                } else {
                    w0[j] = ncx_s3_unpack4(rr.a & 0xFFu, rr.b & 0xFu);
                    w1[j] = ncx_s3_unpack4((rr.a >> 8) & 0xFFu, (rr.b >> 4) & 0xFu);
                    wsc[j] = 0.5f * rr.eff;
                }
            }
            const int ch = sbi * 2 + (lane >> 4);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                const int2 xh = *reinterpret_cast<const int2*>(&xs[q][sbi * 256 + lane * 8]);
                const float xl = xsc[q][ch];
                #pragma unroll
                for (int j = 0; j < RW; ++j) {
                    int s = __dp4a(w0[j], xh.x, 0);
                    s = __dp4a(w1[j], xh.y, s);
                    acc[j][q] = fmaf((float)s, wsc[j] * xl, acc[j][q]);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < RW; ++j) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v = sm86q::warp_sum(acc[j][q]);
            if (lane == 0) h[(size_t)order[s0 + q] * ROWS + r0 + j] = v;
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_expert_w2_r2_sdot4(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, const uint8_t* __restrict__ e8p,
    float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 8, RW = 2;
    const int it = (int)blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM][KT];
    __shared__ float xsc[GM][4];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = (int)blockIdx.x * (8 * RW) + warp * RW;

    float acc[RW][GM];
    #pragma unroll
    for (int j = 0; j < RW; ++j)
        #pragma unroll
        for (int q = 0; q < GM; ++q) acc[j][q] = 0.f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        // 256 threads load cnt * 32 uint4 chunks (<= 256 total -> 1 load/thread!)
        if (tid < cnt * 32) {
            const int q = tid >> 5, c16 = tid & 31;
            *reinterpret_cast<uint4*>(&xs[q][c16 * 16]) =
                *reinterpret_cast<const uint4*>(aq + (size_t)order[s0 + q] * COLS + kt * KT + c16 * 16);
        }
        if (tid < cnt * 4) {
            const int q = tid >> 2, c4 = tid & 3;
            xsc[q][c4] = asc[(size_t)order[s0 + q] * 32 + kt * 4 + c4];
        }
        __syncthreads();

        if (d.c2 == DC_MX) {
            const uint8_t* sb = base + (size_t)ROWS * (COLS >> 1);
            #pragma unroll 1
            for (int sl = 0; sl < 2; ++sl) {
                const int sbi = kt * 2 + sl;
                int w0[RW], w1[RW];
                float wsc[RW];
                #pragma unroll
                for (int j = 0; j < RW; ++j) {
                    const uint32_t nb = *reinterpret_cast<const uint32_t*>(base + (size_t)(r0 + j) * (COLS >> 1) + sbi * 128 + lane * 4);
                    const uint32_t e = sb[(size_t)(r0 + j) * (COLS >> 5) + sbi * 8 + (lane >> 2)];
                    w0[j] = sm86q::mx4_i8(nb & 0xFFFFu);
                    w1[j] = sm86q::mx4_i8(nb >> 16);
                    wsc[j] = (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
                }
                const int c4 = sl * 2 + (lane >> 4);
                #pragma unroll 1
                for (int q = 0; q < cnt; ++q) {
                    const int2 xh = *reinterpret_cast<const int2*>(&xs[q][sl * 256 + lane * 8]);
                    const float xl = xsc[q][c4];
                    #pragma unroll
                    for (int j = 0; j < RW; ++j) {
                        int s = __dp4a(w0[j], xh.x, 0);
                        s = __dp4a(w1[j], xh.y, s);
                        acc[j][q] = fmaf((float)s, wsc[j] * xl, acc[j][q]);
                    }
                }
            }
        } else {
            const int code = d.c2;
            #pragma unroll 1
            for (int sl = 0; sl < 2; ++sl) {
                const int sbi = kt * 2 + sl;
                int w0[RW], w1[RW];
                float wsc[RW];
                #pragma unroll
                for (int j = 0; j < RW; ++j) {
                    SbRaw rr;
                    sb_load1(code, base, ROWS, COLS, r0 + j, sbi, lane, rr);
                    if (code == DC_E8P) {
                        sb_load2(DC_E8P, rr, e8p);
                        const uint32_t sg = rr.a >> 8;
                        w0[j] = (int)neg_bytes(rr.b, sign_mask4(sg & 0xFu));
                        w1[j] = (int)neg_bytes(rr.c, sign_mask4((sg >> 4) & 0xFu));
                        wsc[j] = rr.eff;
                    } else {
                        w0[j] = ncx_s3_unpack4(rr.a & 0xFFu, rr.b & 0xFu);
                        w1[j] = ncx_s3_unpack4((rr.a >> 8) & 0xFFu, (rr.b >> 4) & 0xFu);
                        wsc[j] = 0.5f * rr.eff;
                    }
                }
                const int c4 = sl * 2 + (lane >> 4);
                #pragma unroll 1
                for (int q = 0; q < cnt; ++q) {
                    const int2 xh = *reinterpret_cast<const int2*>(&xs[q][sl * 256 + lane * 8]);
                    const float xl = xsc[q][c4];
                    #pragma unroll
                    for (int j = 0; j < RW; ++j) {
                        int s = __dp4a(w0[j], xh.x, 0);
                        s = __dp4a(w1[j], xh.y, s);
                        acc[j][q] = fmaf((float)s, wsc[j] * xl, acc[j][q]);
                    }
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
            if (lane == 0) y[(size_t)order[s0 + q] * ROWS + r0 + j] = v;
        }
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 6. RDNA2 (gfx1030/1031/1032) Zero-Spill 2D-Tiled v_dot4_i32_i8 (sdot4) Grouped Prefill Experts
//    64x16 (GM=16, NT=1) and 64x32 (GM=32, NT=2) tiles with double-buffered transposed weight LDS
//    (1 __syncthreads per K=32 tile, conflict-free ds_read_b128 on weights, direct int8 codec decode,
//    no warp reductions, ReLU^2 128-elem block zero-skip in W2).
// ------------------------------------------------------------------------------------------------
template <int GM>
__global__ void __launch_bounds__(256, 2) k_expert_w1_r2_sdot4_2d(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
    float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 4096, COLS = 768, NT = GM / 16;
    const int it = (int)blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ uint32_t xa[GM][193];   // [GM][COLS/4 + 1]: odd stride = zero bank conflicts
    __shared__ float xsc[GM][6];
    alignas(16) __shared__ uint32_t xw[2][8][68];  // double-buffered [buf][k4][row]: 4.25 KiB
    alignas(16) __shared__ float xw_sc[2][64];

    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;

    if (warp < COLS / 128) {
        #pragma unroll 1
        for (int q = 0; q < GM; ++q) {
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                float v[4];
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
                float sc;
                uint32_t wh, wl;
                sm86q::quant128<false>(v, sc, wh, wl);
                xa[q][warp * 32 + lane] = wh;
                if (lane == 0) xsc[q][warp] = sc;
            } else {
                xa[q][warp * 32 + lane] = 0u;
                if (lane == 0) xsc[q][warp] = 0.f;
            }
        }
    }

    const int r0 = (int)blockIdx.x * 64;
    const int tm = tid & 15;   // 0..15 token
    const int tn = tid >> 4;   // 0..15 (rows 4*tn .. 4*tn+3)
    const int lr = tid >> 2;   // 0..63 weight row
    const int lc = tid & 3;    // 0..3 (8 weights = 2 uint32)

    const uint8_t* wb = d.base;
    const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
    const int code = d.c1;

    auto load_w = [&](int k32, uint32_t& w0, uint32_t& w1, float& sc_v) {
        if (code == DC_MX) {
            const uint32_t nb = *reinterpret_cast<const uint32_t*>(wb + (size_t)(r0 + lr) * (COLS >> 1) + (k32 >> 1) + lc * 4);
            w0 = (uint32_t)sm86q::mx4_i8(nb & 0xFFFFu);
            w1 = (uint32_t)sm86q::mx4_i8(nb >> 16);
            if (lc == 0) {
                const uint32_t e = sb[(size_t)(r0 + lr) * (COLS >> 5) + (k32 >> 5)];
                sc_v = 0.5f * ue8m0_f((int)e);
            }
        } else {
            SbRaw rr;
            sb_load1(code, wb, ROWS, COLS, r0 + lr, k32 >> 8, ((k32 & 255) >> 3) + lc, rr);
            if (code == DC_E8P) {
                sb_load2(DC_E8P, rr, e8p);
                const uint32_t sg = rr.a >> 8;
                w0 = neg_bytes(rr.b, sign_mask4(sg & 0xFu));
                w1 = neg_bytes(rr.c, sign_mask4((sg >> 4) & 0xFu));
                if (lc == 0) sc_v = rr.eff;
            } else {
                w0 = (uint32_t)ncx_s3_unpack4(rr.a & 0xFFu, rr.b & 0xFu);
                w1 = (uint32_t)ncx_s3_unpack4((rr.a >> 8) & 0xFFu, (rr.b >> 4) & 0xFu);
                if (lc == 0) sc_v = 0.5f * rr.eff;
            }
        }
    };
    auto store_w = [&](uint32_t w0, uint32_t w1, float sc_v, int b) {
        xw[b][lc * 2 + 0][lr] = w0;
        xw[b][lc * 2 + 1][lr] = w1;
        if (lc == 0) xw_sc[b][lr] = sc_v;
    };

    float facc[4][NT];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int m = 0; m < NT; ++m) facc[j][m] = 0.f;

    uint32_t w0_n = 0, w1_n = 0;
    float sc_n = 0.f;
    load_w(0, w0_n, w1_n, sc_n);
    store_w(w0_n, w1_n, sc_n, 0);
    __syncthreads();

    int buf = 0;
    #pragma unroll 1
    for (int k32 = 0; k32 < COLS; k32 += 32, buf ^= 1) {
        const bool has_nxt = (k32 + 32 < COLS);
        if (has_nxt) load_w(k32 + 32, w0_n, w1_n, sc_n);

        int32_t iacc[4][NT];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int m = 0; m < NT; ++m) iacc[j][m] = 0;

        const int k4 = k32 >> 2;
        #pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            const uint4 b4 = *reinterpret_cast<const uint4*>(&xw[buf][kp][tn * 4]);
            const int vb[4] = {(int)b4.x, (int)b4.y, (int)b4.z, (int)b4.w};
            #pragma unroll
            for (int m = 0; m < NT; ++m) {
                const int va = (int)xa[tm + m * 16][k4 + kp];
                #pragma unroll
                for (int j = 0; j < 4; ++j) iacc[j][m] = __dp4a(vb[j], va, iacc[j][m]);
            }
        }
        const float4 ws4 = *reinterpret_cast<const float4*>(&xw_sc[buf][tn * 4]);
        const float ws[4] = {ws4.x, ws4.y, ws4.z, ws4.w};
        const int ch = k32 >> 7;
        #pragma unroll
        for (int m = 0; m < NT; ++m) {
            const float as = xsc[tm + m * 16][ch];
            #pragma unroll
            for (int j = 0; j < 4; ++j) facc[j][m] = fmaf((float)iacc[j][m], ws[j] * as, facc[j][m]);
        }

        if (has_nxt) {
            store_w(w0_n, w1_n, sc_n, buf ^ 1);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        const int q = tm + m * 16;
        if (q < cnt) {
            const int p = order[s0 + q];
            #pragma unroll
            for (int j = 0; j < 4; ++j) h[(size_t)p * ROWS + r0 + tn * 4 + j] = facc[j][m];
        }
    }
#endif
}

template <int GM>
__global__ void __launch_bounds__(256, 2) k_expert_w2_r2_sdot4_2d(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, const uint8_t* __restrict__ e8p,
    float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768, COLS = 4096, KT = 256, NT = GM / 16;
    const int it = (int)blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ uint32_t xa[GM][65];    // [GM][KT/4 + 1]: odd stride = zero bank conflicts
    __shared__ float xsc[GM][2];
    alignas(16) __shared__ uint32_t xw[2][8][68];  // double-buffered [buf][k4][row]: 4.25 KiB
    alignas(16) __shared__ float xw_sc[2][64];

    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* wb = d.base + d.w2off;
    const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
    const int code = d.c2;

    const int tid = (int)threadIdx.x;
    const int r0 = (int)blockIdx.x * 64;
    const int tm = tid & 15;
    const int tn = tid >> 4;
    const int lr = tid >> 2;
    const int lc = tid & 3;

    auto load_w = [&](int k32, uint32_t& w0, uint32_t& w1, float& sc_v) {
        if (code == DC_MX) {
            const uint32_t nb = *reinterpret_cast<const uint32_t*>(wb + (size_t)(r0 + lr) * (COLS >> 1) + (k32 >> 1) + lc * 4);
            w0 = (uint32_t)sm86q::mx4_i8(nb & 0xFFFFu);
            w1 = (uint32_t)sm86q::mx4_i8(nb >> 16);
            if (lc == 0) {
                const uint32_t e = sb[(size_t)(r0 + lr) * (COLS >> 5) + (k32 >> 5)];
                sc_v = 0.5f * ue8m0_f((int)e);
            }
        } else {
            SbRaw rr;
            sb_load1(code, wb, ROWS, COLS, r0 + lr, k32 >> 8, ((k32 & 255) >> 3) + lc, rr);
            if (code == DC_E8P) {
                sb_load2(DC_E8P, rr, e8p);
                const uint32_t sg = rr.a >> 8;
                w0 = neg_bytes(rr.b, sign_mask4(sg & 0xFu));
                w1 = neg_bytes(rr.c, sign_mask4((sg >> 4) & 0xFu));
                if (lc == 0) sc_v = rr.eff;
            } else {
                w0 = (uint32_t)ncx_s3_unpack4(rr.a & 0xFFu, rr.b & 0xFu);
                w1 = (uint32_t)ncx_s3_unpack4((rr.a >> 8) & 0xFFu, (rr.b >> 4) & 0xFu);
                if (lc == 0) sc_v = 0.5f * rr.eff;
            }
        }
    };
    auto store_w = [&](uint32_t w0, uint32_t w1, float sc_v, int b) {
        xw[b][lc * 2 + 0][lr] = w0;
        xw[b][lc * 2 + 1][lr] = w1;
        if (lc == 0) xw_sc[b][lr] = sc_v;
    };

    float facc[4][NT];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int m = 0; m < NT; ++m) facc[j][m] = 0.f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        // Stage GM * 256 int8s = GM * 16 uint4 loads (GM=16 -> 1/thr, GM=32 -> 2/thr)
        for (int i = tid; i < GM * 16; i += 256) {
            const int q = i >> 4, c16 = i & 15;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (q < cnt) v = *reinterpret_cast<const uint4*>(aq + (size_t)order[s0 + q] * COLS + kt * KT + c16 * 16);
            xa[q][c16 * 4 + 0] = v.x;
            xa[q][c16 * 4 + 1] = v.y;
            xa[q][c16 * 4 + 2] = v.z;
            xa[q][c16 * 4 + 3] = v.w;
        }
        if (tid < GM * 2) {
            const int q = tid >> 1, c2 = tid & 1;
            xsc[q][c2] = (q < cnt) ? asc[(size_t)order[s0 + q] * 32 + kt * 2 + c2] : 0.f;
        }
        __syncthreads();

        #pragma unroll 1
        for (int h2 = 0; h2 < 2; ++h2) {
            const int base_k = kt * KT + h2 * 128;
            uint32_t w0_n = 0, w1_n = 0;
            float sc_n = 0.f;
            load_w(base_k, w0_n, w1_n, sc_n);
            store_w(w0_n, w1_n, sc_n, 0);
            __syncthreads();

            int buf = 0;
            #pragma unroll 1
            for (int s = 0; s < 4; ++s, buf ^= 1) {
                const bool has_nxt = (s + 1 < 4);
                if (has_nxt) load_w(base_k + (s + 1) * 32, w0_n, w1_n, sc_n);

                int32_t iacc[4][NT];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    #pragma unroll
                    for (int m = 0; m < NT; ++m) iacc[j][m] = 0;

                const int lk4 = h2 * 32 + s * 8;
                #pragma unroll
                for (int kp = 0; kp < 8; ++kp) {
                    const uint4 b4 = *reinterpret_cast<const uint4*>(&xw[buf][kp][tn * 4]);
                    const int vb[4] = {(int)b4.x, (int)b4.y, (int)b4.z, (int)b4.w};
                    #pragma unroll
                    for (int m = 0; m < NT; ++m) {
                        const int va = (int)xa[tm + m * 16][lk4 + kp];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) iacc[j][m] = __dp4a(vb[j], va, iacc[j][m]);
                    }
                }
                const float4 ws4 = *reinterpret_cast<const float4*>(&xw_sc[buf][tn * 4]);
                const float ws[4] = {ws4.x, ws4.y, ws4.z, ws4.w};
                #pragma unroll
                for (int m = 0; m < NT; ++m) {
                    const float as = xsc[tm + m * 16][h2];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) facc[j][m] = fmaf((float)iacc[j][m], ws[j] * as, facc[j][m]);
                }

                if (has_nxt) {
                    store_w(w0_n, w1_n, sc_n, buf ^ 1);
                    __syncthreads();
                }
            }
        }
        if (kt + 1 < COLS / KT) __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < NT; ++m) {
        const int q = tm + m * 16;
        if (q < cnt) {
            const int p = order[s0 + q];
            #pragma unroll
            for (int j = 0; j < 4; ++j) y[(size_t)p * ROWS + r0 + tn * 4 + j] = facc[j][m];
        }
    }
#endif
}

// ------------------------------------------------------------------------------------------------
// 7. RDNA2 (gfx1030/1031/1032) Zero-Spill 64x64 Transposed ds_read_b128 sdot4 Grouped Prefill
//    GM=64 (4x4 register tile per thread = 16 FP32 + 16 INT32 acc -> zero VGPR spills!).
//    Both A (xa[64][68]) and W (xw[2][8][68]) are read via single conflict-free uint4 ds_read_b128,
//    giving 64 MACs per 2 LDS loads and 2x fewer weight decodes than GM=32 (4x fewer than fdot2).
//    Total LDS: 22.25 KiB -> 2 blocks/CU.
// ------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) k_expert_w1_r2_sdot4_64(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
    float* __restrict__ h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 4096, COLS = 768, KT = 256;
    const int it = (int)blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ uint32_t xa[64][68];    // [k4=0..63][m=0..63]: 17.0 KiB
    alignas(16) __shared__ float xsc[2][64];       // [h2=0..1][m=0..63]: 512 B
    alignas(16) __shared__ uint32_t xw[2][8][68];  // [buf][kp=0..7][n=0..63]: 4.25 KiB
    alignas(16) __shared__ float xw_sc[2][64];     // 512 B

    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* wb = d.base;
    const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
    const int code = d.c1;

    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = (int)blockIdx.x * 64;
    const int tm = tid >> 4;   // 0..15 (tokens 4*tm .. 4*tm+3)
    const int tn = tid & 15;   // 0..15 (rows 4*tn .. 4*tn+3)
    const int lr = tid >> 2;   // 0..63 weight row
    const int lc = tid & 3;    // 0..3 (8 weights = 2 uint32)

    auto load_w = [&](int k32, uint32_t& w0, uint32_t& w1, float& sc_v) {
        if (code == DC_MX) {
            const uint32_t nb = *reinterpret_cast<const uint32_t*>(wb + (size_t)(r0 + lr) * (COLS >> 1) + (k32 >> 1) + lc * 4);
            w0 = (uint32_t)sm86q::mx4_i8(nb & 0xFFFFu);
            w1 = (uint32_t)sm86q::mx4_i8(nb >> 16);
            if (lc == 0) {
                const uint32_t e = sb[(size_t)(r0 + lr) * (COLS >> 5) + (k32 >> 5)];
                sc_v = 0.5f * ue8m0_f((int)e);
            }
        } else {
            SbRaw rr;
            sb_load1(code, wb, ROWS, COLS, r0 + lr, k32 >> 8, ((k32 & 255) >> 3) + lc, rr);
            if (code == DC_E8P) {
                sb_load2(DC_E8P, rr, e8p);
                const uint32_t sg = rr.a >> 8;
                w0 = neg_bytes(rr.b, sign_mask4(sg & 0xFu));
                w1 = neg_bytes(rr.c, sign_mask4((sg >> 4) & 0xFu));
                if (lc == 0) sc_v = rr.eff;
            } else {
                w0 = (uint32_t)ncx_s3_unpack4(rr.a & 0xFFu, rr.b & 0xFu);
                w1 = (uint32_t)ncx_s3_unpack4((rr.a >> 8) & 0xFFu, (rr.b >> 4) & 0xFu);
                if (lc == 0) sc_v = 0.5f * rr.eff;
            }
        }
    };
    auto store_w = [&](uint32_t w0, uint32_t w1, float sc_v, int b) {
        xw[b][lc * 2 + 0][lr] = w0;
        xw[b][lc * 2 + 1][lr] = w1;
        if (lc == 0) xw_sc[b][lr] = sc_v;
    };

    float facc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) facc[i][j] = 0.f;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        // All 8 warps quantize 64 tokens x 2 blocks of 128 into transposed xa[64][68]
        #pragma unroll 1
        for (int idx = warp; idx < 128; idx += 8) {
            const int q = idx >> 1, h2 = idx & 1;
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                float v[4];
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + (kt * 2 + h2) * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
                float sc;
                uint32_t wh, wl;
                sm86q::quant128<false>(v, sc, wh, wl);
                xa[h2 * 32 + lane][q] = wh;
                if (lane == 0) xsc[h2][q] = sc;
            } else {
                xa[h2 * 32 + lane][q] = 0u;
                if (lane == 0) xsc[h2][q] = 0.f;
            }
        }
        uint32_t w0_n = 0, w1_n = 0;
        float sc_n = 0.f;
        load_w(kt * KT, w0_n, w1_n, sc_n);
        store_w(w0_n, w1_n, sc_n, 0);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int s = 0; s < 8; ++s, buf ^= 1) {
            const bool has_nxt = (s + 1 < 8);
            if (has_nxt) load_w(kt * KT + (s + 1) * 32, w0_n, w1_n, sc_n);

            int32_t iacc[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) iacc[i][j] = 0;

            const int lk4 = s * 8;
            #pragma unroll 2
            for (int kp = 0; kp < 8; ++kp) {
                const uint4 a4 = *reinterpret_cast<const uint4*>(&xa[lk4 + kp][tm * 4]);
                const uint4 b4 = *reinterpret_cast<const uint4*>(&xw[buf][kp][tn * 4]);
                const int va[4] = {(int)a4.x, (int)a4.y, (int)a4.z, (int)a4.w};
                const int vb[4] = {(int)b4.x, (int)b4.y, (int)b4.z, (int)b4.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) iacc[i][j] = __dp4a(va[i], vb[j], iacc[i][j]);
            }
            const float4 as4 = *reinterpret_cast<const float4*>(&xsc[s >> 2][tm * 4]);
            const float4 ws4 = *reinterpret_cast<const float4*>(&xw_sc[buf][tn * 4]);
            const float as[4] = {as4.x, as4.y, as4.z, as4.w};
            const float ws[4] = {ws4.x, ws4.y, ws4.z, ws4.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) facc[i][j] = fmaf((float)iacc[i][j], as[i] * ws[j], facc[i][j]);

            if (has_nxt) {
                store_w(w0_n, w1_n, sc_n, buf ^ 1);
                __syncthreads();
            }
        }
        if (kt + 1 < COLS / KT) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = tm * 4 + i;
        if (q >= cnt) continue;
        const int p = order[s0 + q];
        #pragma unroll
        for (int j = 0; j < 4; ++j) h[(size_t)p * ROWS + r0 + tn * 4 + j] = facc[i][j];
    }
#endif
}

__global__ void __launch_bounds__(256, 2) k_expert_w2_r2_sdot4_64(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, const uint8_t* __restrict__ e8p,
    float* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
    constexpr int ROWS = 768, COLS = 4096, KT = 256;
    const int it = (int)blockIdx.y;
    if (it >= *ng) return;
    alignas(16) __shared__ uint32_t xa[64][68];    // [k4=0..63][m=0..63]: 17.0 KiB
    alignas(16) __shared__ float xsc[2][64];       // [h2=0..1][m=0..63]: 512 B
    alignas(16) __shared__ uint32_t xw[2][8][68];  // [buf][kp=0..7][n=0..63]: 4.25 KiB
    alignas(16) __shared__ float xw_sc[2][64];     // 512 B

    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* wb = d.base + d.w2off;
    const uint8_t* sb = wb + (size_t)ROWS * (COLS >> 1);
    const int code = d.c2;

    const int tid = (int)threadIdx.x;
    const int r0 = (int)blockIdx.x * 64;
    const int tm = tid >> 4;   // 0..15 (tokens 4*tm .. 4*tm+3)
    const int tn = tid & 15;   // 0..15 (rows 4*tn .. 4*tn+3)
    const int lr = tid >> 2;   // 0..63 weight row / token row for staging
    const int lc = tid & 3;    // 0..3

    auto load_w = [&](int k32, uint32_t& w0, uint32_t& w1, float& sc_v) {
        if (code == DC_MX) {
            const uint32_t nb = *reinterpret_cast<const uint32_t*>(wb + (size_t)(r0 + lr) * (COLS >> 1) + (k32 >> 1) + lc * 4);
            w0 = (uint32_t)sm86q::mx4_i8(nb & 0xFFFFu);
            w1 = (uint32_t)sm86q::mx4_i8(nb >> 16);
            if (lc == 0) {
                const uint32_t e = sb[(size_t)(r0 + lr) * (COLS >> 5) + (k32 >> 5)];
                sc_v = 0.5f * ue8m0_f((int)e);
            }
        } else {
            SbRaw rr;
            sb_load1(code, wb, ROWS, COLS, r0 + lr, k32 >> 8, ((k32 & 255) >> 3) + lc, rr);
            if (code == DC_E8P) {
                sb_load2(DC_E8P, rr, e8p);
                const uint32_t sg = rr.a >> 8;
                w0 = neg_bytes(rr.b, sign_mask4(sg & 0xFu));
                w1 = neg_bytes(rr.c, sign_mask4((sg >> 4) & 0xFu));
                if (lc == 0) sc_v = rr.eff;
            } else {
                w0 = (uint32_t)ncx_s3_unpack4(rr.a & 0xFFu, rr.b & 0xFu);
                w1 = (uint32_t)ncx_s3_unpack4((rr.a >> 8) & 0xFFu, (rr.b >> 4) & 0xFu);
                if (lc == 0) sc_v = 0.5f * rr.eff;
            }
        }
    };
    auto store_w = [&](uint32_t w0, uint32_t w1, float sc_v, int b) {
        xw[b][lc * 2 + 0][lr] = w0;
        xw[b][lc * 2 + 1][lr] = w1;
        if (lc == 0) xw_sc[b][lr] = sc_v;
    };

    float facc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) facc[i][j] = 0.f;

    // Cache token pair index once per thread for staging (lr = 0..63)
    const int stg_p = (lr < cnt) ? order[s0 + lr] : -1;

    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        // Stage 64 tokens x 256 int8s into transposed xa[64][68] (4 uint4 loads per thread)
        const int8_t* src_row = (stg_p >= 0) ? (aq + (size_t)stg_p * COLS + kt * KT) : nullptr;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int c16 = p * 4 + lc;
            const uint4 v = src_row ? *reinterpret_cast<const uint4*>(src_row + c16 * 16) : make_uint4(0u, 0u, 0u, 0u);
            xa[c16 * 4 + 0][lr] = v.x;
            xa[c16 * 4 + 1][lr] = v.y;
            xa[c16 * 4 + 2][lr] = v.z;
            xa[c16 * 4 + 3][lr] = v.w;
        }
        if (lc < 2) {
            xsc[lc][lr] = (stg_p >= 0) ? asc[(size_t)stg_p * 32 + kt * 2 + lc] : 0.f;
        }
        uint32_t w0_n = 0, w1_n = 0;
        float sc_n = 0.f;
        load_w(kt * KT, w0_n, w1_n, sc_n);
        store_w(w0_n, w1_n, sc_n, 0);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int s = 0; s < 8; ++s, buf ^= 1) {
            const bool has_nxt = (s + 1 < 8);
            if (has_nxt) load_w(kt * KT + (s + 1) * 32, w0_n, w1_n, sc_n);

            int32_t iacc[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) iacc[i][j] = 0;

            const int lk4 = s * 8;
            #pragma unroll 2
            for (int kp = 0; kp < 8; ++kp) {
                const uint4 a4 = *reinterpret_cast<const uint4*>(&xa[lk4 + kp][tm * 4]);
                const uint4 b4 = *reinterpret_cast<const uint4*>(&xw[buf][kp][tn * 4]);
                const int va[4] = {(int)a4.x, (int)a4.y, (int)a4.z, (int)a4.w};
                const int vb[4] = {(int)b4.x, (int)b4.y, (int)b4.z, (int)b4.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) iacc[i][j] = __dp4a(va[i], vb[j], iacc[i][j]);
            }
            const float4 as4 = *reinterpret_cast<const float4*>(&xsc[s >> 2][tm * 4]);
            const float4 ws4 = *reinterpret_cast<const float4*>(&xw_sc[buf][tn * 4]);
            const float as[4] = {as4.x, as4.y, as4.z, as4.w};
            const float ws[4] = {ws4.x, ws4.y, ws4.z, ws4.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) facc[i][j] = fmaf((float)iacc[i][j], as[i] * ws[j], facc[i][j]);

            if (has_nxt) {
                store_w(w0_n, w1_n, sc_n, buf ^ 1);
                __syncthreads();
            }
        }
        if (kt + 1 < COLS / KT) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = tm * 4 + i;
        if (q >= cnt) continue;
        const int p = order[s0 + q];
        #pragma unroll
        for (int j = 0; j < 4; ++j) y[(size_t)p * ROWS + r0 + tn * 4 + j] = facc[i][j];
    }
#endif
}
