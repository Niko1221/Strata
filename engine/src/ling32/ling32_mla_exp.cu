// src/ling32/ling32_mla_exp.cu - EXPANDED-form MLA attention for long prefill chunks (CUDA, sm_80+).
//
// The absorbed form the engine uses everywhere (q_abs . c with 576-deep scores and a 512-wide value) costs 2 x (576 + 512) = 2176 flops per (query, key, head).  For a prompt chunk of
// hundreds of tokens the expanded form is much cheaper: project the latent cache ONCE per chunk into per-head keys K_nope = c . wk_b^T (128 wide) and values V = c . wv_b^T (128 wide),
// then run ordinary attention with 192-deep scores (128 nope + 64 rope, the rope part is the shared k_pe) and a 128-wide value: 2 x (192 + 128) = 640 flops per pair (3.4x fewer),
// plus the projection (about 10 % of the attention work for a 4096-token chunk).  The result is the same function of the same inputs.
//
// Precision: every product of two fp32 numbers is the three-term fp16 split of the exact tensor-core path of mla_latent_attn (x = hi + lo / 2048, hi = fp16(x), lo = fp16((x - hi) 2048); a b =
// hi_a hi_b + (hi_a lo_b + lo_a hi_b) / 2048, accumulated in fp32), i.e. the same ~2^-22 relative error per product as an fp32 FMA chain.  The BF16 projection weights are converted once to
// fp16 x 256 (exact: 7-bit mantissas, power-of-two scale), so a projection term has two products only (c_hi w, c_lo w / 2048).
//
// Memory: the projected keys / values live in a fixed-size slab buffer (slab = 1024..4096 keys, [H][slab][192] and [H][slab][128] in hi / lo fp16 planes) that is refilled for every slab of
// the context; the attention state (unnormalised output, running max and sum) of the chunk's rows is kept in global memory between the slabs (flash attention with the key loop cut in slabs).
// Nothing grows with the context length.  A row's arithmetic depends only on its own keys in 32-key tiles counted from key 0, so the result does not depend on the chunking of the prompt.
#include "ling32_kernels.hpp"

#if !defined(STRATA_USE_HIP)

#include <cuda_fp16.h>
#include <mma.h>

// Volta (sm_70) runs the same split arithmetic on the WMMA API (16x16x16 fp16 -> fp32, the L32_VOLTA_PATH of
// ling32_dev.cuh): no mma.sync m16n8k8/k16 and no ldmatrix there.  Every fragment here goes in and out through
// load_matrix_sync / store_matrix_sync on the tiles the kernels already stage -- no fragment .x layout is assumed
// anywhere -- and the accumulators are handed back in the per-lane m16n8 layout the write-out code already reads.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define L32_MLA_VOLTA 1
#endif
#if defined(L32_MLA_VOLTA)
// per warp: acc##_cw points at two 16x16-float tiles (one per n-tile pair); the m-loop stores land in them and
// the existing write-out reads row g (+8) / pair 2tq (+1) out of them -- same indices, no layout assumed.
#define MLA_GET(acc, m, nt, i) acc##_cw[((nt) >> 1) * 256 + (g + ((i) & 2) * 4) * 16 + 8 * ((nt) & 1) + 2 * tq + ((i) & 1)]
#else
#define MLA_GET(acc, m, nt, i) (acc)[m][nt][i]
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {
namespace {

constexpr int kNope = 128, kRope = 64, kQK = 192, kVD = 128, kR = 512;
constexpr int kBK = 32;                 // keys per attention tile
constexpr int kKS = kQK + 8, kVS = kVD + 8;   // smem row strides (halves): 400 B / 272 B rows, conflict-free for ldmatrix
constexpr float kInv2048 = 1.0f / 2048.0f;
constexpr int kPBM = 64, kPS = 72;      // projection: keys per block, smem row stride (halves)

__device__ __forceinline__ uint32_t h2bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 hf = __half22float2(h);
    hi = h2bits(h);
    lo = h2bits(__floats2half2_rn((x0 - hf.x) * 2048.0f, (x1 - hf.y) * 2048.0f));
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750   // Turing: two m16n8k8 steps on the same fp32 accumulators
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
#endif
}

__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
#endif
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
#else   // Volta / Turing: no cp.async, the 16 bytes go through registers (the wait / commit below are no-ops)
    *static_cast<uint4*>(smem) = *static_cast<const uint4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// ---------------------------------------------------------------------------------------------------------------- weights: BF16 -> fp16 x 256
__global__ void mla_exp_cvt_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = __uint_as_float(static_cast<uint32_t>(in[i]) << 16) * 256.0f;
    const __half h = __float2half_rn(f);
    out[i] = *reinterpret_cast<const uint16_t*>(&h);
}

// ---------------------------------------------------------------------------------------------------------------- projection of a slab of keys
// grid (S / 64, H), 256 threads.  C[key][n] = sum_k c[key][k] W[n][k], n < 128 -> K_nope, n >= 128 -> V, k = 512.  The latent rows are split into hi / lo planes once per k chunk in shared
// memory; the fp16 weights are exact, so a product takes two mma (c_hi W, c_lo W / 2048).  The result is written as hi / lo planes of fp16 (lo scaled by 2048), the form the attention reads.
__global__ void __launch_bounds__(256, 1) mla_exp_proj_kernel(const float* __restrict__ cache, int lat_stride, const uint16_t* __restrict__ wk16, const uint16_t* __restrict__ wv16,
                                                              __half* __restrict__ Khi, __half* __restrict__ Klo, __half* __restrict__ Vhi, __half* __restrict__ Vlo, int S, int k0, int nvalid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Ah = reinterpret_cast<__half*>(smem_raw);   // [64][72]
    __half* Al = Ah + kPBM * kPS;
    __half* Ws = Al + kPBM * kPS;                       // [256][72]
    const int h = blockIdx.y, kb = blockIdx.x * kPBM;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3;
#if defined(L32_MLA_VOLTA)
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> accA[4][2], accX[4][2];
    // the m-loop stores each m's two 16x16 accumulators here and the write-out below reads them back with its
    // existing (g, 2tq) indices; the tiles alias Ah/Al/Ws, which are dead once every mma_sync has run
    float* accA_cw = reinterpret_cast<float*>(smem_raw) + w * 1024;
    float* accX_cw = accA_cw + 512;
#pragma unroll
    for (int m = 0; m < 4; ++m) { nvcuda::wmma::fill_fragment(accA[m][0], 0.f); nvcuda::wmma::fill_fragment(accA[m][1], 0.f);
                                  nvcuda::wmma::fill_fragment(accX[m][0], 0.f); nvcuda::wmma::fill_fragment(accX[m][1], 0.f); }
#else
    float accA[4][4][4], accX[4][4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) { accA[m][n][i] = 0.f; accX[m][n][i] = 0.f; }
#endif
    for (int kc = 0; kc < kR / 64; ++kc) {
        __syncthreads();
        for (int u = tid; u < kPBM * 16; u += 256) {   // 64 keys x 64 floats
            const int key = u >> 4, c4 = u & 15;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (kb + key < nvalid) v = *reinterpret_cast<const float4*>(cache + static_cast<size_t>(k0 + kb + key) * lat_stride + kc * 64 + c4 * 4);
            uint32_t h01, l01, h23, l23;
            split2(v.x, v.y, h01, l01);
            split2(v.z, v.w, h23, l23);
            *reinterpret_cast<uint2*>(Ah + key * kPS + c4 * 4) = make_uint2(h01, h23);
            *reinterpret_cast<uint2*>(Al + key * kPS + c4 * 4) = make_uint2(l01, l23);
        }
        for (int u = tid; u < 256 * 8; u += 256) {     // 256 weight rows x 64 halves
            const int n = u >> 3, c8 = u & 7;
            const uint16_t* src = (n < kNope ? wk16 + (static_cast<size_t>(h) * kNope + n) * kR : wv16 + (static_cast<size_t>(h) * kVD + (n - kNope)) * kR) + kc * 64 + c8 * 8;
            *reinterpret_cast<uint4*>(Ws + n * kPS + c8 * 8) = __ldg(reinterpret_cast<const uint4*>(src));
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t b[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const __half* p = Ws + (32 * w + 8 * nt + g) * kPS + 16 * ks + 2 * tq;
                b[nt][0] = *reinterpret_cast<const uint32_t*>(p);
                b[nt][1] = *reinterpret_cast<const uint32_t*>(p + 8);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
#if defined(L32_MLA_VOLTA)
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa, fl;
                nvcuda::wmma::load_matrix_sync(fa, Ah + (16 * m) * kPS + 16 * ks, kPS);
                nvcuda::wmma::load_matrix_sync(fl, Al + (16 * m) * kPS + 16 * ks, kPS);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fb;
                    nvcuda::wmma::load_matrix_sync(fb, Ws + (32 * w + 16 * q) * kPS + 16 * ks, kPS);
                    nvcuda::wmma::mma_sync(accA[m][q], fa, fb, accA[m][q]);
                    nvcuda::wmma::mma_sync(accX[m][q], fl, fb, accX[m][q]);
                }
#else
                uint32_t ah[4], al[4];
                const int off = (16 * m + (lane & 15)) * kPS + 16 * ks + 8 * (lane >> 4);
                ldsm4(ah, Ah + off);
                ldsm4(al, Al + off);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma16816(accA[m][nt], ah, b[nt][0], b[nt][1]);
                    mma16816(accX[m][nt], al, b[nt][0], b[nt][1]);
                }
#endif
            }
        }
    }
    constexpr float kUnscale = 1.0f / 256.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#if defined(L32_MLA_VOLTA)
        __syncwarp();
        nvcuda::wmma::store_matrix_sync(accA_cw, accA[m][0], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(accA_cw + 256, accA[m][1], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(accX_cw, accX[m][0], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(accX_cw + 256, accX[m][1], 16, nvcuda::wmma::mem_row_major);
        __syncwarp();
#endif
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int row = kb + 16 * m + g + 8 * rr, col = 32 * w + 8 * nt + 2 * tq;
                const float v0 = (MLA_GET(accA, m, nt, 2 * rr) + MLA_GET(accX, m, nt, 2 * rr) * kInv2048) * kUnscale;
                const float v1 = (MLA_GET(accA, m, nt, 2 * rr + 1) + MLA_GET(accX, m, nt, 2 * rr + 1) * kInv2048) * kUnscale;
                uint32_t hi, lo;
                split2(v0, v1, hi, lo);
                if (col < kNope) {
                    const size_t o = (static_cast<size_t>(h) * S + row) * kQK + col;
                    *reinterpret_cast<uint32_t*>(Khi + o) = hi;
                    *reinterpret_cast<uint32_t*>(Klo + o) = lo;
                } else {
                    const size_t o = (static_cast<size_t>(h) * S + row) * kVD + (col - kNope);
                    *reinterpret_cast<uint32_t*>(Vhi + o) = hi;
                    *reinterpret_cast<uint32_t*>(Vlo + o) = lo;
                }
            }
    }
#endif
}

// the rope part of the keys: k_pe (shared by all heads) split into the planes at columns 128..191.  grid (S / 32, H), 256 threads
__global__ void mla_exp_rope_kernel(const float* __restrict__ cache, int lat_stride, __half* __restrict__ Khi, __half* __restrict__ Klo, int S, int k0, int nvalid) {
    const int h = blockIdx.y, key = blockIdx.x * 32 + (threadIdx.x >> 3), jp = threadIdx.x & 7;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
    if (key < nvalid) {
        const float* src = cache + static_cast<size_t>(k0 + key) * lat_stride + kR + jp * 8;
        a = *reinterpret_cast<const float4*>(src);
        b = *reinterpret_cast<const float4*>(src + 4);
    }
    uint32_t hh[4], ll[4];
    a.x *= 1.f / 256.f; a.y *= 1.f / 256.f; a.z *= 1.f / 256.f; a.w *= 1.f / 256.f;   // the planes keep the proj kernel's 1/256 plane scale everywhere, rope included
    b.x *= 1.f / 256.f; b.y *= 1.f / 256.f; b.z *= 1.f / 256.f; b.w *= 1.f / 256.f;
    split2(a.x, a.y, hh[0], ll[0]);
    split2(a.z, a.w, hh[1], ll[1]);
    split2(b.x, b.y, hh[2], ll[2]);
    split2(b.z, b.w, hh[3], ll[3]);
    const size_t o = (static_cast<size_t>(h) * S + key) * kQK + kNope + jp * 8;
    *reinterpret_cast<uint4*>(Khi + o) = make_uint4(hh[0], hh[1], hh[2], hh[3]);
    *reinterpret_cast<uint4*>(Klo + o) = make_uint4(ll[0], ll[1], ll[2], ll[3]);
}

// ---------------------------------------------------------------------------------------------------------------- attention over one slab
// grid (ceil(N / (16 WARPS)), H), 32 WARPS threads.  A warp owns 16 query rows (tokens) of one head; Q (192 deep, hi + lo) stays in registers, S = Q K^T by 3 mma per product, the online softmax
// runs in registers (a row's 32 scores of a tile sit in the 4 lanes of a quad), P is split into hi / lo A fragments straight from the accumulators, O += P V with the V fragments read by ldmatrix.trans.
// The state (O, m, l) of the rows is read from / written to global memory at the slab boundaries.
constexpr size_t kStageBytes = (2 * kBK * kKS + 2 * kBK * kVS) * sizeof(__half);
// sm_70 only: the WMMA path stages Q (16 rows/warp x 192 dims x 2 planes x 4 warps) in shared memory, so load_matrix_sync
// can take it as an operand (WMMA reads operands from memory, unlike the m16n8k16 kernels that keep Q in registers).
constexpr size_t kQBytes = 4 * 16 * kQK * 2 * sizeof(__half);

template <int WARPS>
__global__ void __launch_bounds__(32 * WARPS, 1) mla_exp_attn_kernel(const float* __restrict__ q, const __half* __restrict__ Khi, const __half* __restrict__ Klo, const __half* __restrict__ Vhi,
                                                                     const __half* __restrict__ Vlo, float* __restrict__ Oacc, float* __restrict__ ML, int N, int H, int pos0, int k0, int S,
                                                                     int nk_valid, int first, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    extern __shared__ __align__(16) unsigned char smem_raw[];
#if defined(L32_MLA_VOLTA)
    // sm_70 region map: Q tiles (hi+lo, 16 rows/warp) up top; below them the single stage [Ks|Kl] doubles during the
    // tile's lifetime as [Psh|Psl (from softmax)] then [TcwA|TcwX (frag accumulator tiles)]; [Vs|Vl] doubles as the
    // score tiles c1/cx until V is actually needed.
    __half* Qs = reinterpret_cast<__half*>(smem_raw);
    __half* Ql = Qs + WARPS * 16 * kQK;
    unsigned char* stage = smem_raw + kQBytes;
    __half* Ksh[2] = {reinterpret_cast<__half*>(stage), reinterpret_cast<__half*>(stage + kStageBytes)};
    float* c1_cw = reinterpret_cast<float*>(stage + 2 * kBK * kKS * sizeof(__half));   // c1/cx tiles live where Vs/Vl will
    float* cx_cw = c1_cw + WARPS * 512;
    __half* Psh = reinterpret_cast<__half*>(stage);                                      // P tiles land on the dead Ks/Kl
    __half* Psl = Psh + WARPS * 16 * kBK;
    float* TcwA_cw = reinterpret_cast<float*>(Psl + WARPS * 16 * kBK);              // the f-th dim pair's output tiles alias Ks/Kl too
    float* TcwX_cw = TcwA_cw + WARPS * 512;                                         // (P 8 KB + TcwA 8 KB + TcwX 8 KB = 24 KB ≤ the 25 KB of [Ks|Kl])
#else
    __half* Ksh[2] = {reinterpret_cast<__half*>(smem_raw), reinterpret_cast<__half*>(smem_raw + kStageBytes)};
#endif
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, tq = lane & 3;
    const int h = blockIdx.y, row0 = blockIdx.x * 16 * WARPS;
    if (row0 >= N) return;
    const int t_last = min(N - 1, row0 + 16 * WARPS - 1);
    const int nvis = min(nk_valid, pos0 + t_last + 1 - k0);   // slab keys that any row of the block can see
    const int ntiles = nvis > 0 ? (nvis + kBK - 1) / kBK : 0;
    if (ntiles == 0 && !first) return;
    const int ta = row0 + w * 16 + g, tb = ta + 8;
    const int qa_pos = pos0 + ta, qb_pos = pos0 + tb;
    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));

    // query (hi / lo): the m16n8k16 path keeps its 12 k-steps of 16 in registers; sm_70 stages them in the Q tiles instead
#if defined(L32_MLA_VOLTA)
#pragma unroll
    for (int ks = 0; ks < 12; ++ks)
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int t = (part & 1) ? tb : ta, d = 16 * ks + 2 * tq + ((part & 2) ? 8 : 0);
            float2 v = make_float2(0.f, 0.f);
            if (t < N) v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * H + h) * kQK + d);
            v.x *= 256.f; v.y *= 256.f;   // the planes are stored x1/256 (kUnscale); Q carries the inverse so the score read-back yields the true score
            uint32_t hi, lo;
            split2(v.x, v.y, hi, lo);
            const int rl = 8 * (part & 1) + g;   // the warp's row the pair belongs to
            *reinterpret_cast<uint32_t*>(Qs + (w * 16 + rl) * kQK + 16 * ks + ((part & 2) ? 8 : 0) + 2 * tq) = hi;
            *reinterpret_cast<uint32_t*>(Ql + (w * 16 + rl) * kQK + 16 * ks + ((part & 2) ? 8 : 0) + 2 * tq) = lo;
        }
#else
    uint32_t qh[12][4], ql[12][4];
#pragma unroll
    for (int ks = 0; ks < 12; ++ks)
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int t = (part & 1) ? tb : ta, d = 16 * ks + 2 * tq + ((part & 2) ? 8 : 0);
            float2 v = make_float2(0.f, 0.f);
            if (t < N) v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * H + h) * kQK + d);
            split2(v.x, v.y, qh[ks][part], ql[ks][part]);
        }
#endif

    float acc[16][4];
    float m_a = neg_inf, m_b = neg_inf, l_a = 0.f, l_b = 0.f;   // l: this lane's partial sum (the quad's sum is the row's)
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    if (!first) {
        if (ta < N) {
            const size_t ra = static_cast<size_t>(ta) * H + h;
            m_a = ML[ra * 2];
            l_a = tq == 0 ? ML[ra * 2 + 1] : 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) { const float2 v = *reinterpret_cast<const float2*>(Oacc + ra * kVD + 8 * i + 2 * tq); acc[i][0] = v.x; acc[i][1] = v.y; }
        }
        if (tb < N) {
            const size_t rb = static_cast<size_t>(tb) * H + h;
            m_b = ML[rb * 2];
            l_b = tq == 0 ? ML[rb * 2 + 1] : 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) { const float2 v = *reinterpret_cast<const float2*>(Oacc + rb * kVD + 8 * i + 2 * tq); acc[i][2] = v.x; acc[i][3] = v.y; }
        }
    }

    auto load_tile = [&](int j, int stage) {
        __half* Ks = Ksh[stage];
        __half* Kl = Ks + kBK * kKS;
        __half* Vs = Kl + kBK * kKS;
        __half* Vl = Vs + kBK * kVS;
        const size_t kbase = (static_cast<size_t>(h) * S + kBK * j) * kQK, vbase = (static_cast<size_t>(h) * S + kBK * j) * kVD;
        for (int u = tid; u < kBK * 24; u += 32 * WARPS) {   // 32 rows x 24 chunks of 8 halves
            const int r = u / 24, c = u - r * 24;
            cp_async16(Ks + r * kKS + c * 8, Khi + kbase + static_cast<size_t>(r) * kQK + c * 8);
            cp_async16(Kl + r * kKS + c * 8, Klo + kbase + static_cast<size_t>(r) * kQK + c * 8);
        }
#if !defined(L32_MLA_VOLTA)
        for (int u = tid; u < kBK * 16; u += 32 * WARPS) {   // 32 rows x 16 chunks (sm_70 loads V only after the scores, the region holds the score tiles until then)
            const int r = u >> 4, c = u & 15;
            cp_async16(Vs + r * kVS + c * 8, Vhi + vbase + static_cast<size_t>(r) * kVD + c * 8);
            cp_async16(Vl + r * kVS + c * 8, Vlo + vbase + static_cast<size_t>(r) * kVD + c * 8);
        }
#endif
    };

#if __CUDA_ARCH__ >= 800
    constexpr int kNS = 2;   // two stages: the next tile is copied (cp.async) while this one is computed
#else
    constexpr int kNS = 1;   // Turing: no cp.async and 64 KB of shared memory per block: one stage, the tile is loaded right before it is used (the loop's closing __syncthreads frees it)
#endif
#if defined(L32_MLA_VOLTA)
    // sm_70 has no cp.async: V's bytes ride into shared memory through registers one phase ahead of when they are read,
    // so the global latency of tile j + 1 hides behind the mma work of tile j instead of stalling the (1 block / SM) warp
    // right before use.  (K stays a plain load_tile: pipelining K through registers measurably changed results here.)
    uint4 rv_[4], rw_[4];
    auto ldg_v = [&](int j) {
        const size_t b = (static_cast<size_t>(h) * S + kBK * j) * kVD;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int u = tid + 32 * WARPS * k, r = u >> 4, c = u & 15;
            rv_[k] = *reinterpret_cast<const uint4*>(Vhi + b + static_cast<size_t>(r) * kVD + c * 8);
            rw_[k] = *reinterpret_cast<const uint4*>(Vlo + b + static_cast<size_t>(r) * kVD + c * 8);
        }
    };
    auto sts_v = [&](void) {
        __half* Ks = Ksh[0]; __half* Kl = Ks + kBK * kKS; __half* Vs = Kl + kBK * kKS; __half* Vl = Vs + kBK * kVS;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int u = tid + 32 * WARPS * k, r = u >> 4, c = u & 15;
            *reinterpret_cast<uint4*>(Vs + r * kVS + c * 8) = rv_[k];
            *reinterpret_cast<uint4*>(Vl + r * kVS + c * 8) = rw_[k];
        }
    };
    if (ntiles > 0) { ldg_v(0); }
#endif
    if (kNS == 2) {
        if (ntiles > 0) load_tile(0, 0);
        cp_async_commit();
    }
    for (int j = 0; j < ntiles; ++j) {
#if defined(L32_MLA_VOLTA)
        load_tile(j, 0);   // K direct (one warp-group-wide copy); V already arrived through rv_ / rw_
#else
        if (kNS == 2) {
            if (j + 1 < ntiles) load_tile(j + 1, (j + 1) & 1);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            load_tile(j, 0);
        }
#endif
        __syncthreads();
        const __half* Ks = Ksh[kNS == 2 ? (j & 1) : 0];
        const __half* Kl = Ks + kBK * kKS;
        const __half* Vs = Kl + kBK * kKS;
        const __half* Vl = Vs + kBK * kVS;

        // ---- scores of the warp's 16 rows against 32 keys
        float c1[4][4], cx[4][4];
#if defined(L32_MLA_VOLTA)
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wc1[2], wcx[2];
        nvcuda::wmma::fill_fragment(wc1[0], 0.f); nvcuda::wmma::fill_fragment(wc1[1], 0.f);
        nvcuda::wmma::fill_fragment(wcx[0], 0.f); nvcuda::wmma::fill_fragment(wcx[1], 0.f);
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa, fl;
            nvcuda::wmma::load_matrix_sync(fa, Qs + (w * 16) * kQK + 16 * ks, kQK);
            nvcuda::wmma::load_matrix_sync(fl, Ql + (w * 16) * kQK + 16 * ks, kQK);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bh, bl;
                nvcuda::wmma::load_matrix_sync(bh, Ks + 16 * q * kKS + 16 * ks, kKS);
                nvcuda::wmma::load_matrix_sync(bl, Kl + 16 * q * kKS + 16 * ks, kKS);
                nvcuda::wmma::mma_sync(wc1[q], fa, bh, wc1[q]);
                nvcuda::wmma::mma_sync(wcx[q], fa, bl, wcx[q]);
                nvcuda::wmma::mma_sync(wcx[q], fl, bh, wcx[q]);
            }
        }
        __syncwarp();
        nvcuda::wmma::store_matrix_sync(c1_cw + w * 512, wc1[0], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(c1_cw + w * 512 + 256, wc1[1], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(cx_cw + w * 512, wcx[0], 16, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(cx_cw + w * 512 + 256, wcx[1], 16, nvcuda::wmma::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tl = g + 4 * (i & 2);   // the pair's query row inside the warp's 16
                c1[n][i] = c1_cw[w * 512 + (n >> 1) * 256 + tl * 16 + 8 * (n & 1) + 2 * tq + (i & 1)];
                cx[n][i] = cx_cw[w * 512 + (n >> 1) * 256 + tl * 16 + 8 * (n & 1) + 2 * tq + (i & 1)];
            }
#else
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) { c1[n][i] = 0.f; cx[n][i] = 0.f; }
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
            uint32_t bh[4][2], bl[4][2];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int mt = lane >> 3, key = 16 * p + 8 * (mt >> 1) + (lane & 7), dim = 16 * ks + 8 * (mt & 1);
                uint32_t r[4];
                ldsm4(r, Ks + key * kKS + dim);
                bh[2 * p][0] = r[0]; bh[2 * p][1] = r[1]; bh[2 * p + 1][0] = r[2]; bh[2 * p + 1][1] = r[3];
                ldsm4(r, Kl + key * kKS + dim);
                bl[2 * p][0] = r[0]; bl[2 * p][1] = r[1]; bl[2 * p + 1][0] = r[2]; bl[2 * p + 1][1] = r[3];
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                mma16816(c1[n], qh[ks], bh[n][0], bh[n][1]);
                mma16816(cx[n], qh[ks], bl[n][0], bl[n][1]);
                mma16816(cx[n], ql[ks], bh[n][0], bh[n][1]);
            }
        }
#endif

        // ---- online softmax (rows a: elements 0, 1 of every n-tile; rows b: 2, 3)
        float s[4][4];
        float mx_a = neg_inf, mx_b = neg_inf;
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int key_local = kBK * j + 8 * n + 2 * tq + (i & 1);
                const int qpos = (i & 2) ? qb_pos : qa_pos;
                const bool vis = key_local < nk_valid && k0 + key_local <= qpos && ((i & 2) ? tb : ta) < N;
                const float v = vis ? (c1[n][i] + cx[n][i] * kInv2048) * scale : neg_inf;
                s[n][i] = v;
                if (i & 2) mx_b = fmaxf(mx_b, v); else mx_a = fmaxf(mx_a, v);
            }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        float corr_a, corr_b;
        if (mn_a == neg_inf) corr_a = 1.0f; else corr_a = (m_a == neg_inf) ? 0.0f : expf(m_a - mn_a);
        if (mn_b == neg_inf) corr_b = 1.0f; else corr_b = (m_b == neg_inf) ? 0.0f : expf(m_b - mn_b);
        float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float mn = (i & 2) ? mn_b : mn_a;
                const float p = (mn == neg_inf || s[n][i] == neg_inf) ? 0.0f : expf(s[n][i] - mn);
                s[n][i] = p;
                if (i & 2) ps_b += p; else ps_a += p;
            }
        l_a = l_a * corr_a + ps_a;
        l_b = l_b * corr_b + ps_b;
        m_a = mn_a;
        m_b = mn_b;

        // ---- O = O corr + P V
#pragma unroll
        for (int i = 0; i < 16; ++i) { acc[i][0] *= corr_a; acc[i][1] *= corr_a; acc[i][2] *= corr_b; acc[i][3] *= corr_b; }
#if defined(L32_MLA_VOLTA)
        __syncthreads();   // every warp has its scores in registers now: V may take the region that held them
        sts_v();
        if (j + 1 < ntiles) ldg_v(j + 1);
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {   // P tiles (hi / lo): the warp's 16 rows x 32 keys, rows g and g+8 per lane
            uint32_t h2, l2;
            split2(s[n][0], s[n][1], h2, l2);
            *reinterpret_cast<uint32_t*>(Psh + (w * 16 + g) * kBK + 8 * n + 2 * tq) = h2;
            *reinterpret_cast<uint32_t*>(Psl + (w * 16 + g) * kBK + 8 * n + 2 * tq) = l2;
            split2(s[n][2], s[n][3], h2, l2);
            *reinterpret_cast<uint32_t*>(Psh + (w * 16 + g + 8) * kBK + 8 * n + 2 * tq) = h2;
            *reinterpret_cast<uint32_t*>(Psl + (w * 16 + g + 8) * kBK + 8 * n + 2 * tq) = l2;
        }
#pragma unroll
        for (int f = 0; f < 4; ++f) {   // dim-block pairs (16 dim x 16): acc rows 2f and 2f + 1
            nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> wacc[2], wtmp[2];
            nvcuda::wmma::fill_fragment(wacc[0], 0.f); nvcuda::wmma::fill_fragment(wacc[1], 0.f);
            nvcuda::wmma::fill_fragment(wtmp[0], 0.f); nvcuda::wmma::fill_fragment(wtmp[1], 0.f);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::col_major> fa, fl;
                    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bp, bq;
                    nvcuda::wmma::load_matrix_sync(fa, Vs + (16 * kk) * kVS + 16 * (2 * f + e), kVS);   // (rows = 16 dims, cols = 16 keys)
                    nvcuda::wmma::load_matrix_sync(fl, Vl + (16 * kk) * kVS + 16 * (2 * f + e), kVS);
                    nvcuda::wmma::load_matrix_sync(bp, Psh + w * 512 + 16 * kk, kBK);                    // (rows = 16 keys, cols = 16 tokens)
                    nvcuda::wmma::load_matrix_sync(bq, Psl + w * 512 + 16 * kk, kBK);
                    nvcuda::wmma::mma_sync(wacc[e], fa, bp, wacc[e]);
                    nvcuda::wmma::mma_sync(wtmp[e], fa, bq, wtmp[e]);
                    nvcuda::wmma::mma_sync(wtmp[e], fl, bp, wtmp[e]);
                }
            }
            __syncwarp();
            nvcuda::wmma::store_matrix_sync(TcwA_cw + w * 512, wacc[0], 16, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(TcwA_cw + w * 512 + 256, wacc[1], 16, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(TcwX_cw + w * 512, wtmp[0], 16, nvcuda::wmma::mem_row_major);
            nvcuda::wmma::store_matrix_sync(TcwX_cw + w * 512 + 256, wtmp[1], 16, nvcuda::wmma::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int i = 4 * f; i < 4 * f + 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int k = ((i >> 1) & 1) * 256 + (8 * (i & 1) + 2 * tq + (j & 1)) * 16 + g + ((j & 2) ? 8 : 0);
                    acc[i][j] += TcwA_cw[w * 512 + k] + kInv2048 * TcwX_cw[w * 512 + k];
                }
        }
#else
        uint32_t ph[2][4], pl[2][4];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {   // 16-key halves of the tile: n-tiles 2 kk and 2 kk + 1
            split2(s[2 * kk][0], s[2 * kk][1], ph[kk][0], pl[kk][0]);
            split2(s[2 * kk][2], s[2 * kk][3], ph[kk][1], pl[kk][1]);
            split2(s[2 * kk + 1][0], s[2 * kk + 1][1], ph[kk][2], pl[kk][2]);
            split2(s[2 * kk + 1][2], s[2 * kk + 1][3], ph[kk][3], pl[kk][3]);
        }
#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {   // pairs of 8-wide d-tiles
            float tmp[2][4];
#pragma unroll
            for (int e = 0; e < 2; ++e)
#pragma unroll
                for (int i = 0; i < 4; ++i) tmp[e][i] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int mt = lane >> 3, key = 16 * kk + 8 * (mt & 1) + (lane & 7), dim = 16 * dp + 8 * (mt >> 1);
                uint32_t rh[4], rl[4];
                ldsm4t(rh, Vs + key * kVS + dim);
                ldsm4t(rl, Vl + key * kVS + dim);
                mma16816(acc[2 * dp], ph[kk], rh[0], rh[1]);
                mma16816(tmp[0], ph[kk], rl[0], rl[1]);
                mma16816(tmp[0], pl[kk], rh[0], rh[1]);
                mma16816(acc[2 * dp + 1], ph[kk], rh[2], rh[3]);
                mma16816(tmp[1], ph[kk], rl[2], rl[3]);
                mma16816(tmp[1], pl[kk], rh[2], rh[3]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[2 * dp][i] += tmp[0][i] * kInv2048; acc[2 * dp + 1][i] += tmp[1][i] * kInv2048; }
        }
#endif
        __syncthreads();   // the stage is free for the load of tile j + 2
    }

    // ---- state out
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    if (ta < N) {
        const size_t ra = static_cast<size_t>(ta) * H + h;
#pragma unroll
        for (int i = 0; i < 16; ++i) *reinterpret_cast<float2*>(Oacc + ra * kVD + 8 * i + 2 * tq) = make_float2(acc[i][0], acc[i][1]);
        if (tq == 0) { ML[ra * 2] = m_a; ML[ra * 2 + 1] = l_a; }
    }
    if (tb < N) {
        const size_t rb = static_cast<size_t>(tb) * H + h;
#pragma unroll
        for (int i = 0; i < 16; ++i) *reinterpret_cast<float2*>(Oacc + rb * kVD + 8 * i + 2 * tq) = make_float2(acc[i][2], acc[i][3]);
        if (tq == 0) { ML[rb * 2] = m_b; ML[rb * 2 + 1] = l_b; }
    }
#endif
}

// out[t][h][v] = O / l * sigmoid(gate[t][h]).  grid (N, H), 128 threads
__global__ void mla_exp_final_kernel(const float* __restrict__ Oacc, const float* __restrict__ ML, const float* __restrict__ gate, float* __restrict__ out, int H) {
    const size_t th = static_cast<size_t>(blockIdx.x) * H + blockIdx.y;
    const float l = ML[th * 2 + 1];
    const float mult = l > 0.0f ? 1.0f / l : 0.0f;
    const float gv = 1.0f / (1.0f + expf(-gate[th]));
    out[th * kVD + threadIdx.x] = Oacc[th * kVD + threadIdx.x] * mult * gv * 256.f;   // planes carry the 1/256 plane scale; undo it at the single point where the true output is produced
}

template <typename K>
void set_smem_attr(K kern, size_t bytes, const char* name) { set_dyn_smem(kern, bytes, 0, name); }

}  // namespace

bool mla_exp_ok(int nope, int rope, int vhead, int kv_lora) { return nope == kNope && rope == kRope && vhead == kVD && kv_lora == kR; }

// bytes of the workspace for chunks of up to nmax tokens, H heads, slab keys per slab
size_t mla_exp_workspace_bytes(int nmax, int H, int slab) {
    const size_t kv = static_cast<size_t>(H) * slab * (2 * kQK + 2 * kVD) * sizeof(__half);
    const size_t st = static_cast<size_t>(nmax) * H * (kVD + 2) * sizeof(float);
    return kv + st + 256;
}

void mla_exp_convert_weights(const uint16_t* bf16_in, size_t n, uint16_t* fp16_out, cudaStream_t s) {
    mla_exp_cvt_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(bf16_in, fp16_out, n);
    check_cuda(cudaGetLastError(), "mla_exp_cvt_kernel launch");
}

// q [N][H][192] (nope then rope), cache fp32 [kv][lat_stride] (c 512 then k_pe 64), out [N][H][128] (already times sigmoid(gate)).  pos0 = cache position of token 0; the keys are 0 .. pos0 + N - 1.
void mla_exp_prefill(const float* q, const float* cache, int lat_stride, const uint16_t* wk16, const uint16_t* wv16, const float* gate, float* out, int N, int H, int pos0, float scale, void* ws,
                     size_t ws_bytes, int slab, cudaStream_t s) {
    if (slab <= 0 || (slab % 64) != 0 || (slab % kBK) != 0) { std::fprintf(stderr, "ling32: expanded MLA slab must be a multiple of 64\n"); std::abort(); }
    char* p = static_cast<char*>(ws);
    const size_t kpl = static_cast<size_t>(H) * slab * kQK, vpl = static_cast<size_t>(H) * slab * kVD;
    __half* Khi = reinterpret_cast<__half*>(p);
    __half* Klo = Khi + kpl;
    __half* Vhi = Klo + kpl;
    __half* Vlo = Vhi + vpl;
    float* Oacc = reinterpret_cast<float*>(Vlo + vpl);
    float* ML = Oacc + static_cast<size_t>(N) * H * kVD;
    if (static_cast<size_t>(reinterpret_cast<char*>(ML + static_cast<size_t>(N) * H * 2) - p) > ws_bytes) { std::fprintf(stderr, "ling32: expanded MLA workspace too small\n"); std::abort(); }
    const size_t proj_smem = (2 * kPBM * kPS + 256 * kPS) * sizeof(__half);
    int ccmaj = 0, ccmin = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&ccmaj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&ccmin, cudaDevAttrComputeCapabilityMinor, dev);
    const bool v70 = (ccmaj == 7 && ccmin < 5);   // Volta: 4 warps (the Q tiles + one stage must fit its 96 KB)
    const size_t attn_smem = v70 ? kQBytes + kStageBytes : (ccmaj >= 8 ? 2 : 1) * kStageBytes;   // Turing: one stage (43 KB; two would not fit its 64 KB)
    set_smem_attr(mla_exp_proj_kernel, proj_smem, "mla_exp_proj_kernel");
    if (v70) set_smem_attr(mla_exp_attn_kernel<4>, attn_smem, "mla_exp_attn_kernel");
    else set_smem_attr(mla_exp_attn_kernel<8>, attn_smem, "mla_exp_attn_kernel");
    const int total = pos0 + N;
    for (int k0 = 0; k0 < total; k0 += slab) {
        const int nvalid = std::min(slab, total - k0);
        mla_exp_proj_kernel<<<dim3(slab / kPBM, H), 256, proj_smem, s>>>(cache, lat_stride, wk16, wv16, Khi, Klo, Vhi, Vlo, slab, k0, nvalid);
        mla_exp_rope_kernel<<<dim3(slab / 32, H), 256, 0, s>>>(cache, lat_stride, Khi, Klo, slab, k0, nvalid);
        if (v70)
            mla_exp_attn_kernel<4><<<dim3((N + 63) / 64, H), 128, attn_smem, s>>>(q, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale);
        else
            mla_exp_attn_kernel<8><<<dim3((N + 127) / 128, H), 256, attn_smem, s>>>(q, Khi, Klo, Vhi, Vlo, Oacc, ML, N, H, pos0, k0, slab, nvalid, k0 == 0 ? 1 : 0, scale);
        check_cuda(cudaGetLastError(), "mla_exp slab launch");
    }
    mla_exp_final_kernel<<<dim3(N, H), kVD, 0, s>>>(Oacc, ML, gate, out, H);
    check_cuda(cudaGetLastError(), "mla_exp_final_kernel launch");
}

}  // namespace strata::ling32::gpu

#endif  // !STRATA_USE_HIP
