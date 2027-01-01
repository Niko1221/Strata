// src/kernels/cuda/dflash2.cu - the small kernels of the DFlash2 drafter.  See include/strata/kernels/dflash2.hpp.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dflash2_mask.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/r9700_q4_draft.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "s26_tsum.cuh"

#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#ifdef STRATA_Q4_LITE
#include <atomic>
#endif
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int HD = kDf2Hd;
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
inline constexpr bool kDf2PdlPrefetch = true;
#define DF2_PDL_RESTRICT
#else
inline constexpr bool kDf2PdlPrefetch = false;
#define DF2_PDL_RESTRICT __restrict__
#endif
int g_gemm_variant = 0;   // bench only (df2_gemm_variant)
int g_attn_variant = 0;   // bench only (df2_attention_variant)

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2 kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2 kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

// Bit-exact Wave32 register-only butterfly reductions via s26ts::xmov (v_permlanex16_b32 + DPP row_xmask on gfx10+,
// __shfl_xor_sync on CUDA / gfx906), eliminating ds_bpermute LDS round-trips across all DFlash2 drafter kernels.
__device__ __forceinline__ float df2_wave_sum(float v) { return s26ts::tplain<16>(v); }

__device__ __forceinline__ float df2_wave_max(float v) {
    v = fmaxf(v, s26ts::xmov<16>(v));
    v = fmaxf(v, s26ts::xmov<8>(v));
    v = fmaxf(v, s26ts::xmov<4>(v));
    v = fmaxf(v, s26ts::xmov<2>(v));
    v = fmaxf(v, s26ts::xmov<1>(v));
    return v;
}

template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + O, 0xf, 0xf, false);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

// Keep the score, token and removal slot on the same lane permutation (#11328).
// On RDNA2 (gfx103x) the DPP path can repeat the winner instead of retiring it.
template <int O, typename T>
__device__ __forceinline__ T df2_topk_peer(T v) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
    return __shfl_xor(v, O, 32);
#else
    if constexpr (std::is_same_v<T, float>) return s26ts::xmov<O>(v);
    else return df2_xmov_i32<O>(v);
#endif
}

template <int O>
__device__ __forceinline__ void df2_topk_step(float& bv, int& bi) {
    const float ov = df2_topk_peer<O>(bv);
    const int oi = df2_topk_peer<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <int O>
__device__ __forceinline__ void df2_topk_step3(float& bv, int& bi, int& bp) {
    const float ov = df2_topk_peer<O>(bv);
    const int oi = df2_topk_peer<O>(bi);
    const int op = df2_topk_peer<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
}

template <int R, typename SegT>
__device__ __forceinline__ void df2_reduce_store_cols(float (&acc)[R][8], int lane, int ncols, const SegT& sg, int row_base) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        float vr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vr[r] = acc[r][c];
        const float sum = s26ts::tsum<R>(vr, lane);
        const int r_out = s26ts::tsum_token<R>(lane);
        if (lane == s26ts::tsum_lane<R>(r_out)) sg.y[(size_t) c * sg.n_out + row_base + r_out] = sum;
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
#define STRATA_DF2_WMMA_GFX11 1
#else
#define STRATA_DF2_WMMA_GFX11 0
#endif
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_DF2_WMMA_GFX12 1
#else
#define STRATA_DF2_WMMA_GFX12 0
#endif

// ---- the grouped dynamic 2-tap convolution over the block's rows
__global__ void conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                            const float* __restrict__ resid, float* __restrict__ out, int rows, int H, int group) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H, c = i % H;
    const int groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
    }
    out[i] = resid ? resid[i] + acc : acc;
}

__global__ void rope_table_kernel(const int32_t* __restrict__ pos, int rows, float theta, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = pow((double) theta, -(double) (2 * i) / (double) HD);
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

__global__ void rope_inv_kernel(float theta, double* __restrict__ inv) {
    const int i = threadIdx.x;   // 64 threads
    inv[i] = pow((double) theta, -(double) (2 * i) / (double) HD);
}

__global__ void iota_pos_kernel(int32_t* __restrict__ pos, int32_t pos0, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i;
}

__global__ void rope_table_inv_kernel(const int32_t* pos_, int rows, const double* inv_tab, float* table_) {
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    float* DF2_PDL_RESTRICT table = table_;
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = inv_tab[i];
    pdl_wait();
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    pdl_trigger();
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

// one block per (row, head), 128 threads: out = rope(rmsnorm(in) * gamma)
__global__ void norm_rope_kernel(const float* __restrict__ in, int in_stride, const float* __restrict__ gamma, const int32_t* __restrict__ pos,
                                 const float* __restrict__ table, float* __restrict__ out, int slot_mod, int heads, float eps) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = in[(size_t) r * in_stride + h * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float tot = red[0] + red[1] + red[2] + red[3];
    const float v = x * rsqrtf(tot / (float) HD + eps) * gamma[d];
    float res = v;
    if (table != nullptr) {
        y[d] = v;
        __syncthreads();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], s = table[(r * 2 + 1) * 64 + i];
        res = d < 64 ? v * c - y[d + 64] * s : v * c + y[d - 64] * s;
    }
    const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
    // a ring (slot_mod > 0) is head-major [head][slot][128], the block's own keys row-major [row][head][128]
    out[slot_mod > 0 ? ((size_t) h * slot_mod + slot) * HD + d : ((size_t) slot * heads + h) * HD + d] = res;
}

__global__ void copy_rows_kernel(const float* __restrict__ in, float* __restrict__ out, const int32_t* __restrict__ pos, int slot_mod, int rows, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int r = i / cols, c = i % cols;
    const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
    out[slot_mod > 0 ? ((size_t) (c / HD) * slot_mod + slot) * HD + c % HD : (size_t) slot * cols + c] = in[i];
}

// ---- attention.  grid (query_heads / 4, kDf2MaxChunks), 128 threads.  The 32 queries (4 heads x 8 rows) of a query group share each key tile;
// S = Q K^T in 4 x 4 register tiles (64 threads), the online softmax per query, O += P V in 4 x 8 register tiles (128 threads).
constexpr int AS = 132;   // smem row stride of the Q / K / V tiles (float4 aligned, conflict-free for the 4 x 4 tiles)
constexpr int PS = 36;    // stride of the transposed probabilities P[key][query]
__global__ void __launch_bounds__(128) attn_part_kernel(const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
                                                       const float* __restrict__ kblk, const float* __restrict__ vblk,
                                                       const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv, float* __restrict__ part, int variant,
                                                       const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
    __shared__ __align__(16) float Qs[32 * AS];
    __shared__ __align__(16) float Ks[32 * AS];   // the K tile, then the V tile
    __shared__ __align__(16) float Ps[32 * PS];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];   // key t of the tile holds the context row it should (ring tags, serve: a ring left by another conversation)
    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {   // Q: 32 queries x 128, float4
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *reinterpret_cast<float4*>(&Qs[a * AS + d4 * 4]) = v;
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;   // PV: queries qg*4 .. +3, dims dg*8 .. +7
    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    // a tile is 32 keys x 128 dims = 1024 float4: eight per thread, loaded into registers ahead of their use
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            reg[u] = v;
        }
    };
    auto put = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            *reinterpret_cast<float4*>(&Ks[t * AS + d4 * 4]) = reg[u];
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();   // Ks free (the last tile's V reads done); Qs / m_s written on the first pass
        put(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);   // this tile's V, hidden behind the S stage and the softmax
        __syncthreads();
        if (tid < 64) {   // S tile: 4 queries x 4 keys per thread
            const int qg = tid >> 3, kg = tid & 7;
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < ((variant & 1) ? 0 : HD); d += 4) {
                float4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS + d]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = qi >> 2;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];   // s + row - j < window, and the slot holds that row
                    else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();
        {   // online softmax: query = tid / 4, 8 keys each, 4 lanes per query
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS + qi] = p;
                psum += p;
            }
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();   // Ps, corr_s complete; every read of Ks (the S tile) done
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);   // the next tile's K, hidden behind the PV stage
        __syncthreads();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
            for (int t = 0; t < ((variant & 2) ? 0 : 32); ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * PS + qg_pv * 4]);
                const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8]);
                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8 + 4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o) = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_Q4_LITE)
// Packed-FP16 (v_pk_fma_f16) DFlash2 attention for RDNA2/3 without WMMA (#11159):
// Stages Q[32][128] and K/V[32][128] in __half2 (~24 KiB LDS -> 2 CTAs/CU vs 42.6 KiB FP32 -> 1 CTA/CU),
// keeps all 128 threads active on both S = Q * K^T (2x4 tile/thread) and O += P * V (4x8 tile/thread),
// preserves exact FP32 online softmax + cross-tile rescaling, and uses dynamic chunking with attn_merge_kernel<true>.
constexpr int AS2_F16 = 68;   // 64 half2 (128 elems) + 4 half2 pad (272 B, 16-byte aligned)
constexpr int PS_F16  = 36;   // 32 half + 4 half pad (72 B, 8-byte aligned)
__global__ void __launch_bounds__(128, 2) attn_part_f16_kernel(
    const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv,
    float* __restrict__ part, const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
    __shared__ __align__(16) __half2 Qs[32 * AS2_F16];
    __shared__ __align__(16) __half2 Ks[32 * AS2_F16];
    __shared__ __align__(16) __half Ps[32 * PS_F16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int eff_chunk = (nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk;
    const int k_begin = chunk * eff_chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;

    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * (HD / 4); i += 128) {
        const int a = i >> 5, d4 = i & 31;
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        const __half2 h0 = __floats2half2_rn(v.x * scale, v.y * scale);
        const __half2 h1 = __floats2half2_rn(v.z * scale, v.w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS2_F16 + d4 * 2]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;

    const int qg_s = tid >> 3, kg_s = tid & 7;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;
    const int k_end = min(k_begin + eff_chunk, nkeys);
    const __half2 zero2 = __float2half2_rn(0.0f);

    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            reg[u] = v;
        }
    };
    auto put_h2 = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            const __half2 h0 = __floats2half2_rn(reg[u].x, reg[u].y);
            const __half2 h1 = __floats2half2_rn(reg[u].z, reg[u].w);
            *reinterpret_cast<uint2*>(&Ks[t * AS2_F16 + d4 * 2]) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
    };

    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_h2(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();

        {
            __half2 acc2[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc2[i][j] = zero2;
#pragma unroll 4
            for (int d2 = 0; d2 < HD / 2; d2 += 4) {
                uint4 qv[2], kv[4];
#pragma unroll
                for (int i = 0; i < 2; ++i) qv[i] = *reinterpret_cast<const uint4*>(&Qs[(qg_s * 2 + i) * AS2_F16 + d2]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const uint4*>(&Ks[(kg_s * 4 + j) * AS2_F16 + d2]);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const __half2 q0 = *reinterpret_cast<const __half2*>(&qv[i].x);
                    const __half2 q1 = *reinterpret_cast<const __half2*>(&qv[i].y);
                    const __half2 q2 = *reinterpret_cast<const __half2*>(&qv[i].z);
                    const __half2 q3 = *reinterpret_cast<const __half2*>(&qv[i].w);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc2[i][j] = __hfma2(q0, *reinterpret_cast<const __half2*>(&kv[j].x), acc2[i][j]);
                        acc2[i][j] = __hfma2(q1, *reinterpret_cast<const __half2*>(&kv[j].y), acc2[i][j]);
                        acc2[i][j] = __hfma2(q2, *reinterpret_cast<const __half2*>(&kv[j].z), acc2[i][j]);
                        acc2[i][j] = __hfma2(q3, *reinterpret_cast<const __half2*>(&kv[j].w), acc2[i][j]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int qi = qg_s * 2 + i, row = qi >> 2;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int t = kg_s * 4 + j, k = k0 + t;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
                    else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                    const float2 f2 = __half22float2(acc2[i][j]);
                    Sc[qi * 33 + t] = ok ? (f2.x + f2.y) : -INFINITY;
                }
            }
        }
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS_F16 + qi] = __float2half(p);
                psum += p;
            }
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        put_h2(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        {
            __half2 ot[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) ot[i][j] = zero2;
#pragma unroll 4
            for (int t = 0; t < 32; ++t) {
                const uint2 p4 = *reinterpret_cast<const uint2*>(&Ps[t * PS_F16 + qg_pv * 4]);
                const __half* ph = reinterpret_cast<const __half*>(&p4);
                const uint4 v4 = *reinterpret_cast<const uint4*>(&Ks[t * AS2_F16 + dg_pv * 4]);
                const __half2 v0 = *reinterpret_cast<const __half2*>(&v4.x);
                const __half2 v1 = *reinterpret_cast<const __half2*>(&v4.y);
                const __half2 v2 = *reinterpret_cast<const __half2*>(&v4.z);
                const __half2 v3 = *reinterpret_cast<const __half2*>(&v4.w);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __half2 pi = __half2half2(ph[i]);
                    ot[i][0] = __hfma2(pi, v0, ot[i][0]);
                    ot[i][1] = __hfma2(pi, v1, ot[i][1]);
                    ot[i][2] = __hfma2(pi, v2, ot[i][2]);
                    ot[i][3] = __hfma2(pi, v3, ot[i][3]);
                }
            }
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f2 = __half22float2(ot[i][j]);
                    O[i][2 * j + 0] = fmaf(O[i][2 * j + 0], cr[i], f2.x);
                    O[i][2 * j + 1] = fmaf(O[i][2 * j + 1], cr[i], f2.y);
                }
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o)     = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}
static bool df2_attn_f16_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_DF2_ATTN_F16");
        if (v != nullptr && v[0] != '\0') return v[0] != '0';
        return !strata::qwen_defaults_026();
    }();
    return on;
}
#endif

#if defined(__HIP_PLATFORM_AMD__)
// Wave32 FP16 WMMA DFlash2 attention (gfx1100..gfx1151, STRATA_DFLASH_WMMA=1):
// Stages Q[32][136] and K[32][136] / V^T[128][36] in _Float16 (~24.4 KiB LDS vs ~42 KiB FP32 -> 2x CTA occupancy).
// All 4 Wave32s stay 100% active on S = Q * K^T (2x2 tiles of 16x16x16) and O += P * V (2x8 tiles of 16x16x16)
// via direct __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 (zero rocWMMA dependency).
typedef _Float16 df2_h16 __attribute__((ext_vector_type(16)));
typedef float df2_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ df2_f8 df2_wmma_f16(df2_h16 a, df2_h16 b, df2_f8 c) {
#if STRATA_DF2_WMMA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ df2_h16 df2_ld_h16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    struct { uint4 x, y; } t{a, b};
    return __builtin_bit_cast(df2_h16, t);
}

constexpr int AS_H = 136;   // 16-byte aligned FP16 Q/K stride (272 B)
constexpr int VS_H = 40;    // 16-byte aligned FP16 transposed V[d][t] stride (80 B = 32 keys + 8 pad)
constexpr int PS_H = 40;    // 16-byte aligned FP16 P[q][t] stride (80 B = 32 keys + 8 pad)

__global__ void __launch_bounds__(128) attn_part_wmma_gfx11_kernel(
    const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv, float* __restrict__ part,
    const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
#if STRATA_DF2_WMMA_GFX11
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[HD * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale), (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    // Each wave covers 16 queries (q_tile = (wave >> 1) * 16) and 64 output dims (d_base = (wave & 1) * 64, 4 tiles of 16)
    const int q_tile = (wave >> 1) * 16;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            reg[u] = v;
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            const float4 v = kreg[u];
            _Float16 h4[4] = {(_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w};
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
        }
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();

        // S = Q * K^T: all 4 Wave32s active on 2x2 grid of 16x16 tiles, 8 K-steps of 16
        df2_f8 sc_acc = df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < HD; d += 16) {
            const df2_h16 qa = df2_ld_h16(&Qs[(q_tile + l16) * AS_H + d]);
            const df2_h16 kb = df2_ld_h16(&KV.Ks[(k_tile + l16) * AS_H + d]);
            sc_acc = df2_wmma_f16(qa, kb, sc_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 2 * i + hi;
            const int t = k_tile + l16;
            const int k = k0 + t;
            const int row = qi >> 2;
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
            Sc[qi * 33 + t] = ok ? sc_acc[i] : -INFINITY;
        }
        __syncthreads();

        // Online softmax: 4 lanes per query, DPP register reduction, writes row-major FP16 Ps[qi][t]
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        // Stage V transposed as Vt[d][t] so both P[q][0..15] and Vt[d][0..15] are contiguous 32B WMMA fragment loads
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            const float4 v = vreg[u];
            KV.Vt[(d4 * 4 + 0) * VS_H + t] = (_Float16) v.x;
            KV.Vt[(d4 * 4 + 1) * VS_H + t] = (_Float16) v.y;
            KV.Vt[(d4 * 4 + 2) * VS_H + t] = (_Float16) v.z;
            KV.Vt[(d4 * 4 + 3) * VS_H + t] = (_Float16) v.w;
        }
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        // Rescale O and accumulate O += P * V via 2 K-steps of 16 keys across 4 dim tiles (64 dims/wave)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = corr_s[q_tile + 2 * i + hi];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) O[dt][i] *= cr;
        }
        const df2_h16 pa0 = df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 0]);
        const df2_h16 pa1 = df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 16]);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const df2_h16 vb0 = df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 0]);
            const df2_h16 vb1 = df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16]);
            O[dt] = df2_wmma_f16(pa0, vb0, O[dt]);
            O[dt] = df2_wmma_f16(pa1, vb1, O[dt]);
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + 2 * i + hi;
            pbase[(size_t) qi * 130 + 2 + col] = O[dt][i];
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) kv_heads; (void) groups_per_kv; (void) ring_slots; (void) window; (void) part; (void) tag; (void) epoch_ptr;
    (void) causal;
    __builtin_trap();
#endif
}

typedef _Float16 df2_h8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ df2_f8 df2_wmma_f16_g12(df2_h8 a, df2_h8 b, df2_f8 c) {
#if STRATA_DF2_WMMA_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ df2_h8 df2_ld_h8(const _Float16* p) {
    return *reinterpret_cast<const df2_h8*>(p);
}

// Native RDNA4 gfx1201 Wave32 FP16 WMMA DFlash2 attention with optional BF16 KV ring (STRATA_R9700_Q4=1)
template <bool BF16_RING>
__global__ void __launch_bounds__(128) attn_part_wmma_gfx12_kernel(
    const float* __restrict__ q, const void* __restrict__ kring, const void* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv, float* __restrict__ part,
    const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
#if STRATA_DF2_WMMA_GFX12
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[HD * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale), (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    const int q_tile = (wave >> 1) * 16;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    auto fetch_f4 = [&](int k0, float4 (&reg)[8], const void* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d4 = idx & 31;
            const int k = k0 + t;
            if (k < nctx) {
                const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
                if constexpr (BF16_RING) {
                    const uint2 b4 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ring) + off);
                    reg[u] = make_float4(__uint_as_float(b4.x << 16), __uint_as_float(b4.x & 0xFFFF0000u),
                                         __uint_as_float(b4.y << 16), __uint_as_float(b4.y & 0xFFFF0000u));
                } else {
                    reg[u] = *reinterpret_cast<const float4*>(static_cast<const float*>(ring) + off);
                }
            } else if (k < nkeys) {
                reg[u] = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            } else {
                reg[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };

    float4 kreg[8], vreg[8];
    fetch_f4(k_begin, kreg, kring, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d4 = idx & 31;
            _Float16 h4[4] = {(_Float16) kreg[u].x, (_Float16) kreg[u].y, (_Float16) kreg[u].z, (_Float16) kreg[u].w};
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
        }
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (!tag || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch_f4(k0, vreg, vring, vblk);
        __syncthreads();

        df2_f8 sc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < HD; d += 16) {
            const df2_h8 a = df2_ld_h8(&Qs[(q_tile + l16) * AS_H + d + 8 * hi]);
            const df2_h8 b = df2_ld_h8(&KV.Ks[(k_tile + l16) * AS_H + d + 8 * hi]);
            sc = df2_wmma_f16_g12(a, b, sc);
        }
        const int kt = k_tile + l16;
        const int k_abs = k0 + kt;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int qi = q_tile + 8 * hi + v;
            const int row = qi >> 2;
            bool ok = (k_abs < nkeys);
            if (ok && k_abs < nctx) ok = (lo + k_abs) > (s + row - window) && kvalid[kt];
            else if (ok && causal) ok = (k_abs - nctx) <= row;
            Sc[qi * 33 + kt] = ok ? sc[v] : -INFINITY;
        }
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d0 = (idx & 31) * 4;
            KV.Vt[(d0 + 0) * VS_H + t] = (_Float16) vreg[u].x;
            KV.Vt[(d0 + 1) * VS_H + t] = (_Float16) vreg[u].y;
            KV.Vt[(d0 + 2) * VS_H + t] = (_Float16) vreg[u].z;
            KV.Vt[(d0 + 3) * VS_H + t] = (_Float16) vreg[u].w;
        }
        if (k0 + 32 < k_end) fetch_f4(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        float cr[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) cr[v] = corr_s[q_tile + 8 * hi + v];
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
            for (int v = 0; v < 8; ++v) O[dt][v] *= cr[v];
        }
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const df2_h8 pa = df2_ld_h8(&Ps[(q_tile + l16) * PS_H + t + 8 * hi]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const df2_h8 vb = df2_ld_h8(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + t + 8 * hi]);
                O[dt] = df2_wmma_f16_g12(pa, vb, O[dt]);
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int d_col = d_base + dt * 16 + l16;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            pbase[(size_t) (q_tile + 8 * hi + v) * 130 + 2 + d_col] = O[dt][v];
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) kv_heads; (void) groups_per_kv; (void) ring_slots; (void) window; (void) part; (void) tag; (void) epoch_ptr;
    (void) causal;
    __builtin_trap();
#endif
}

static bool df2_attn_wmma_g12_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DFLASH_WMMA");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] != '0' ? 1 : 0;
    }();
    if (env == 0) return false;
    static strata::core::PerDeviceFlag<> g12_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    const bool g12 = g12_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
    });
    if (!g12) return false;
    if (env > 0) return true;
    return strata::core::r9700_q4_draft_part("STRATA_R9700_Q4_DF2_WMMA", true);
}

static bool df2_attn_wmma_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DFLASH_WMMA");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] != '0' ? 1 : 0;
    }();
    if (env == 0) return false;
    static strata::core::PerDeviceFlag<> g11_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    const bool g11 = g11_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
    });
    if (!g11) return false;
    if (env > 0) return true;
    const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
    const char* woff11 = std::getenv("STRATA_GFX11_WMMA_DEFAULTS");
    return !(off11 != nullptr && off11[0] == '0') && !(woff11 != nullptr && woff11[0] == '0');
}
#endif  // __HIP_PLATFORM_AMD__

// Clean-room MIT sm_80+ BF16 Tensor Core DFlash2 attention (Ampere RTX 3090 + Blackwell RTX 5090).
// Uses PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for both S = Q * K^T (all 128 threads active)
// and O = O * corr + P * V, keeping exact FP32 online softmax and full FP32 dynamic range via BF16 operands.
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_DF2_TC_SM80 1
#else
#define STRATA_DF2_TC_SM80 0
#endif

#if STRATA_DF2_TC_SM80
__device__ __forceinline__ void df2_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

#if STRATA_DF2_TC_SM80
constexpr int AS16 = 136;   // 128 bf16 + 8 pad (16-byte aligned, bank-conflict-free)
constexpr int VS16 = 36;    // 32 bf16 + 4 pad (8-byte aligned)
#endif
template <bool RING_BF16>
__global__ void __launch_bounds__(128) attn_part_tc_kernel(
    const float* q_, const void* kring_v, const void* vring_v,
    const float* kblk_, const float* vblk_,
    const int32_t* anchor_pos_, int ring_slots, int window, int kv_heads, int groups_per_kv, float* part_, int variant,
    const int64_t* tag_, const int32_t* epoch_ptr_, bool causal) {
#if STRATA_DF2_TC_SM80
    const float* DF2_PDL_RESTRICT q = q_;
    const float* DF2_PDL_RESTRICT kblk = kblk_;
    const float* DF2_PDL_RESTRICT vblk = vblk_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    float* DF2_PDL_RESTRICT part = part_;
    const int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;

    __shared__ __align__(16) uint16_t Qs[32 * AS16];        // 8,704 B
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];                              // 8,704 B: [t][d]
        uint16_t VT[HD * VS16];                             // 9,216 B: [d][t]
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];      // 2,304 B: [qi][t]
    __shared__ float Sc[32 * 33];                           // 4,224 B
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1;      // 0..1: 16 queries each
    const int wk = warp & 1;       // 0..1: 16 keys (S) or 64 dims (PV)
    const int g = lane >> 2;       // 0..7
    const int tig = lane & 3;      // 0..3

    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int eff_chunk = (nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk;
    const int k_begin = chunk * eff_chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;

    auto f2bf16x2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        uint32_t u;
        memcpy(&u, &h, 4);
        return u;
    };

    // Load-before-store Q staging: issue all 8 float4 global loads before dependent scale/convert/store.
    const float scale = rsqrtf((float) HD);
    float4 qreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128;
        const int a = i >> 5, d4 = i & 31;
        const int row = a >> 2, gq = a & 3;
        qreg[u] = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + gq) * HD + d4 * 4);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128;
        const int a = i >> 5, d4 = i & 31;
        const uint32_t p0 = f2bf16x2(qreg[u].x * scale, qreg[u].y * scale);
        const uint32_t p1 = f2bf16x2(qreg[u].z * scale, qreg[u].w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) = make_uint2(p0, p1);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) { O[nd][0] = 0.0f; O[nd][1] = 0.0f; O[nd][2] = 0.0f; O[nd][3] = 0.0f; }

    const int k_end = min(k_begin + eff_chunk, nkeys);
    auto fetch = [&](int k0, uint2 (&reg)[8], const void* ring_v, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
            uint2 v2 = make_uint2(0u, 0u);
            if (k < nctx) {
                const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
                if constexpr (RING_BF16) {
                    const uint16_t* DF2_PDL_RESTRICT r16 = static_cast<const uint16_t*>(ring_v);
                    v2 = *reinterpret_cast<const uint2*>(r16 + off);
                } else {
                    const float* DF2_PDL_RESTRICT r32 = static_cast<const float*>(ring_v);
                    const float4 v = *reinterpret_cast<const float4*>(r32 + off);
                    v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
                }
            } else if (k < nkeys) {
                const float4 v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
                v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
            }
            reg[u] = v2;
        }
    };
    auto put_k = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            *reinterpret_cast<uint2*>(&kv_s.K[t * AS16 + d4 * 4]) = reg[u];
        }
    };
    auto put_vt = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            const int d0 = d4 * 4;
            kv_s.VT[(d0 + 0) * VS16 + t] = (uint16_t) (reg[u].x & 0xffffu);
            kv_s.VT[(d0 + 1) * VS16 + t] = (uint16_t) (reg[u].x >> 16);
            kv_s.VT[(d0 + 2) * VS16 + t] = (uint16_t) (reg[u].y & 0xffffu);
            kv_s.VT[(d0 + 3) * VS16 + t] = (uint16_t) (reg[u].y >> 16);
        }
    };

    uint2 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring_v, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_k(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring_v, vblk);
        __syncthreads();

        // Stage 1: S = Q * K^T (32 x 32 over HD=128) via BF16 Tensor Cores (all 4 warps active!).
        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int q0 = wq * 16;
        const int kb0 = wk * 16;
        if (!(variant & 1)) {
#pragma unroll
            for (int d = 0; d < HD; d += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
            }
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = qi >> 2;
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
            Sc[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g,     kb0 + 2 * tig,     sc0[0]);
        store_sc(q0 + g,     kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig,     sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig,     sc1[0]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig,     sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        __syncthreads();

        // Stage 2: Exact FP32 online softmax -> write Ps16[qi][t] as BF16.
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            float pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
            pdst[0] = f2bf16x2(pf[0], pf[1]);
            pdst[1] = f2bf16x2(pf[2], pf[3]);
            pdst[2] = f2bf16x2(pf[4], pf[5]);
            pdst[3] = f2bf16x2(pf[6], pf[7]);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        // Stage 3: Transpose-store V into kv_s.VT, prefetch next K, run O = O*corr + P * V via BF16 TC!
        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring_v, kblk);
        __syncthreads();

        const float cr0 = corr_s[q0 + g];
        const float cr1 = corr_s[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0; O[nd][1] *= cr0;
            O[nd][2] *= cr1; O[nd][3] *= cr1;
        }
        if (!(variant & 2)) {
            const int d_base = wk * 64;
#pragma unroll
            for (int t = 0; t < 32; t += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    const int d_row = d_base + nd * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
                    df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }

    __syncthreads();
    pdl_trigger();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
    const int q0 = wq * 16;
    const int d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q_; (void) kring_v; (void) vring_v; (void) kblk_; (void) vblk_; (void) anchor_pos_;
    (void) kv_heads; (void) groups_per_kv; (void) ring_slots; (void) window; (void) part_; (void) variant; (void) tag_; (void) epoch_ptr_;
    (void) causal;
#endif
}
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* xq, float* xd);

template <bool DYN_CHUNK = false>
__global__ void attn_merge_kernel(const float* part_, const int32_t* anchor_pos_, int window, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT part = part_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    const int a = blockIdx.x;                      // qgroup * 32 + qi
    const int qgroup = a >> 5, qi = a & 31, d = threadIdx.x;
    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + kDf2Rows;
    const int eff_chunk = DYN_CHUNK ? ((nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk) : kDf2Chunk;
    int nchunks = (nkeys + eff_chunk - 1) / eff_chunk;
    if (nchunks > kDf2MaxChunks) nchunks = kDf2MaxChunks;
    float M = -INFINITY;
    for (int c = 0; c < nchunks; ++c) M = fmaxf(M, part[((size_t) c * gridDim.x + a) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* p = part + ((size_t) c * gridDim.x + a) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = qi >> 2, g = qi & 3;
    const int q_heads = gridDim.x / kDf2Rows;
    pdl_trigger();
    quant_block(L > 0.0f ? o / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq_, xd_);
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// Opt-in STRATA_DF2_ATTN_SPLIT=1 kernels (CUDA sm_80+ BF16 KV ring, STACK:0 LOCAL:0 on sm_86 & sm_120):
//   - attn_part_tc_single32_kernel: specialized loop-free 32-key-tile kernel (up to 65 chunks, 4x SM parallelism on q4_lite NKV<=4).
//   - attn_part_tc_split_kernel<32, 32, 64>: 33-chunk split kernel for higher-NKV packs (Flash-Next NKV>4).
//   - attn_merge_fast_kernel: 0-ULP cooperative SMEM merge (eliminates 128x redundant __expf and partial header reads).
template <int C_LE512, int C_LE1024, int C_GT1024>
__device__ __forceinline__ int df2_pick_eff_chunk(int nkeys) {
    return (nkeys <= 512) ? C_LE512 : (nkeys <= 1024) ? C_LE1024 : C_GT1024;
}

template <int C_LE512, int C_LE1024, int C_GT1024>
__global__ void __launch_bounds__(128)
attn_part_tc_split_kernel(const float* q_, const uint16_t* kring_, const uint16_t* vring_,
                          const float* kblk_, const float* vblk_,
                          const int32_t* anchor_pos_, int ring_slots, int window, int kv_heads, int groups_per_kv,
                          float* part_, const int64_t* tag_, const int32_t* epoch_ptr_, bool causal) {
#if STRATA_DF2_TC_SM80
    const float* DF2_PDL_RESTRICT q = q_;
    const uint16_t* DF2_PDL_RESTRICT kring = kring_;
    const uint16_t* DF2_PDL_RESTRICT vring = vring_;
    const float* DF2_PDL_RESTRICT kblk = kblk_;
    const float* DF2_PDL_RESTRICT vblk = vblk_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    float* DF2_PDL_RESTRICT part = part_;
    const int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;

    __shared__ __align__(16) uint16_t Qs[32 * AS16];
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];
        uint16_t VT[HD * VS16];
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1, wk = warp & 1;
    const int g = lane >> 2, tig = lane & 3;

    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int eff_chunk = df2_pick_eff_chunk<C_LE512, C_LE1024, C_GT1024>(nkeys);
    const int k_begin = chunk * eff_chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) { pdl_trigger(); return; }

    auto f2bf16x2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        uint32_t u;
        memcpy(&u, &h, 4);
        return u;
    };

    const float scale = rsqrtf((float) HD);
    float4 qreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, a = i >> 5, d4 = i & 31;
        const int row = a >> 2, gq = a & 3;
        qreg[u] = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + gq) * HD + d4 * 4);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, a = i >> 5, d4 = i & 31;
        const uint32_t p0 = f2bf16x2(qreg[u].x * scale, qreg[u].y * scale);
        const uint32_t p1 = f2bf16x2(qreg[u].z * scale, qreg[u].w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) = make_uint2(p0, p1);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) O[nd][0] = O[nd][1] = O[nd][2] = O[nd][3] = 0.0f;

    const int k_end = min(k_begin + eff_chunk, nkeys);
    auto fetch = [&](int k0, uint2 (&reg)[8], const uint16_t* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
            uint2 v2 = make_uint2(0u, 0u);
            if (k < nctx) {
                const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
                v2 = *reinterpret_cast<const uint2*>(ring + off);
            } else if (k < nkeys) {
                const float4 v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
                v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
            }
            reg[u] = v2;
        }
    };
    auto put_k = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            *reinterpret_cast<uint2*>(&kv_s.K[t * AS16 + d4 * 4]) = reg[u];
        }
    };
    auto put_vt = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31, d0 = d4 * 4;
            kv_s.VT[(d0 + 0) * VS16 + t] = (uint16_t) (reg[u].x & 0xffffu);
            kv_s.VT[(d0 + 1) * VS16 + t] = (uint16_t) (reg[u].x >> 16);
            kv_s.VT[(d0 + 2) * VS16 + t] = (uint16_t) (reg[u].y & 0xffffu);
            kv_s.VT[(d0 + 3) * VS16 + t] = (uint16_t) (reg[u].y >> 16);
        }
    };

    uint2 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_k(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();

        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int q0 = wq * 16, kb0 = wk * 16;
#pragma unroll
        for (int d = 0; d < HD; d += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = qi >> 2;
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
            Sc[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g,     kb0 + 2 * tig,     sc0[0]);
        store_sc(q0 + g,     kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig,     sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig,     sc1[0]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig,     sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f, pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
            pdst[0] = f2bf16x2(pf[0], pf[1]);
            pdst[1] = f2bf16x2(pf[2], pf[3]);
            pdst[2] = f2bf16x2(pf[4], pf[5]);
            pdst[3] = f2bf16x2(pf[6], pf[7]);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();

        const float cr0 = corr_s[q0 + g], cr1 = corr_s[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0; O[nd][1] *= cr0;
            O[nd][2] *= cr1; O[nd][3] *= cr1;
        }
        const int d_base = wk * 64;
#pragma unroll
        for (int t = 0; t < 32; t += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                const int d_row = d_base + nd * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
            }
        }
    }

    __syncthreads();
    pdl_trigger();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
    const int q0 = wq * 16, d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q_; (void) kring_; (void) vring_; (void) kblk_; (void) vblk_; (void) anchor_pos_;
    (void) ring_slots; (void) window; (void) kv_heads; (void) groups_per_kv; (void) part_;
    (void) tag_; (void) epoch_ptr_; (void) causal;
#endif
}

__global__ void __launch_bounds__(128)
attn_part_tc_single32_kernel(const float* q_, const uint16_t* kring_, const uint16_t* vring_,
                             const float* kblk_, const float* vblk_,
                             const int32_t* anchor_pos_, int ring_slots, int window, int kv_heads, int groups_per_kv,
                             float* part_, const int64_t* tag_, const int32_t* epoch_ptr_, bool causal) {
#if STRATA_DF2_TC_SM80
    const float* DF2_PDL_RESTRICT q = q_;
    const uint16_t* DF2_PDL_RESTRICT kring = kring_;
    const uint16_t* DF2_PDL_RESTRICT vring = vring_;
    const float* DF2_PDL_RESTRICT kblk = kblk_;
    const float* DF2_PDL_RESTRICT vblk = vblk_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    float* DF2_PDL_RESTRICT part = part_;
    const int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;

    __shared__ __align__(16) uint16_t Qs[32 * AS16];
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];
        uint16_t VT[HD * VS16];
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1, wk = warp & 1;
    const int g = lane >> 2, tig = lane & 3;

    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k0 = chunk * 32;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k0 >= nkeys) { pdl_trigger(); return; }

    auto f2bf16x2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        uint32_t u;
        memcpy(&u, &h, 4);
        return u;
    };

    const float scale = rsqrtf((float) HD);
    float4 qreg[8];
    uint2 kreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, a = i >> 5, d4 = i & 31;
        const int row = a >> 2, gq = a & 3;
        qreg[u] = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + gq) * HD + d4 * 4);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
        uint2 v2 = make_uint2(0u, 0u);
        if (k < nctx) {
            const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
            v2 = *reinterpret_cast<const uint2*>(kring + off);
        } else if (k < nkeys) {
            const float4 v = *reinterpret_cast<const float4*>(kblk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
        }
        kreg[u] = v2;
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, a = i >> 5, d4 = i & 31;
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) =
            make_uint2(f2bf16x2(qreg[u].x * scale, qreg[u].y * scale), f2bf16x2(qreg[u].z * scale, qreg[u].w * scale));
        *reinterpret_cast<uint2*>(&kv_s.K[a * AS16 + d4 * 4]) = kreg[u];
    }
    if (tid < 32) {
        const int k = k0 + tid;
        kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
    }
    uint2 vreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
        uint2 v2 = make_uint2(0u, 0u);
        if (k < nctx) {
            const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
            v2 = *reinterpret_cast<const uint2*>(vring + off);
        } else if (k < nkeys) {
            const float4 v = *reinterpret_cast<const float4*>(vblk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
        }
        vreg[u] = v2;
    }
    __syncthreads();

    float sc0[4] = {0.f, 0.f, 0.f, 0.f};
    float sc1[4] = {0.f, 0.f, 0.f, 0.f};
    const int q0 = wq * 16, kb0 = wk * 16;
#pragma unroll
    for (int d = 0; d < HD; d += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
        df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
        const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
        const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
        df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
    }
    auto store_sc = [&](int qi, int t, float val) {
        const int k = k0 + t, row = qi >> 2;
        bool ok = k < nkeys;
        if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
        else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
        Sc[qi * 33 + t] = ok ? val : -INFINITY;
    };
    store_sc(q0 + g,     kb0 + 2 * tig,     sc0[0]);
    store_sc(q0 + g,     kb0 + 2 * tig + 1, sc0[1]);
    store_sc(q0 + g + 8, kb0 + 2 * tig,     sc0[2]);
    store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
    store_sc(q0 + g,     kb0 + 8 + 2 * tig,     sc1[0]);
    store_sc(q0 + g,     kb0 + 8 + 2 * tig + 1, sc1[1]);
    store_sc(q0 + g + 8, kb0 + 8 + 2 * tig,     sc1[2]);
    store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
    __syncthreads();

    {
        const int qi = tid >> 2, sub = tid & 3;
        float v[8], tmax = -INFINITY;
#pragma unroll
        for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
        float psum = 0.0f, pf[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float p = (v[u] == -INFINITY) ? 0.0f : __expf(v[u] - tmax);
            pf[u] = p;
            psum += p;
        }
        uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
        pdst[0] = f2bf16x2(pf[0], pf[1]);
        pdst[1] = f2bf16x2(pf[2], pf[3]);
        pdst[2] = f2bf16x2(pf[4], pf[5]);
        pdst[3] = f2bf16x2(pf[6], pf[7]);
        psum += __shfl_xor_sync(0xffffffffu, psum, 1);
        psum += __shfl_xor_sync(0xffffffffu, psum, 2);
        if (sub == 0) { m_s[qi] = tmax; l_s[qi] = psum; }
    }
    __syncthreads();

#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128, t = i >> 5, d4 = i & 31, d0 = d4 * 4;
        kv_s.VT[(d0 + 0) * VS16 + t] = (uint16_t) (vreg[u].x & 0xffffu);
        kv_s.VT[(d0 + 1) * VS16 + t] = (uint16_t) (vreg[u].x >> 16);
        kv_s.VT[(d0 + 2) * VS16 + t] = (uint16_t) (vreg[u].y & 0xffffu);
        kv_s.VT[(d0 + 3) * VS16 + t] = (uint16_t) (vreg[u].y >> 16);
    }
    __syncthreads();

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) O[nd][0] = O[nd][1] = O[nd][2] = O[nd][3] = 0.0f;
    const int d_base = wk * 64;
#pragma unroll
    for (int t = 0; t < 32; t += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            const int d_row = d_base + nd * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
            df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
        }
    }

    pdl_trigger();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q_; (void) kring_; (void) vring_; (void) kblk_; (void) vblk_; (void) anchor_pos_;
    (void) ring_slots; (void) window; (void) kv_heads; (void) groups_per_kv; (void) part_;
    (void) tag_; (void) epoch_ptr_; (void) causal;
#endif
}

template <int C_LE512, int C_LE1024, int C_GT1024, int MAX_CHUNKS>
__global__ void __launch_bounds__(128)
attn_merge_fast_kernel(const float* part_, const int32_t* anchor_pos_, int window, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT part = part_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    __shared__ float s_mc[MAX_CHUNKS];
    __shared__ float s_lc[MAX_CHUNKS];
    __shared__ float s_w[MAX_CHUNKS];
    __shared__ float s_M;
    __shared__ float s_L;

    const int a = blockIdx.x;
    const int qgroup = a >> 5, qi = a & 31, d = threadIdx.x;
    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + kDf2Rows;
    const int eff_chunk = df2_pick_eff_chunk<C_LE512, C_LE1024, C_GT1024>(nkeys);
    int nchunks = (nkeys + eff_chunk - 1) / eff_chunk;
    if (nchunks > MAX_CHUNKS) nchunks = MAX_CHUNKS;

    if (d < nchunks) {
        const float* p = part + ((size_t) d * gridDim.x + a) * 130;
        s_mc[d] = p[0];
        s_lc[d] = p[1];
    }
    __syncthreads();
    if (d == 0) {
        float M = -INFINITY;
        for (int c = 0; c < nchunks; ++c) M = fmaxf(M, s_mc[c]);
        s_M = M;
    }
    __syncthreads();
    const float M = s_M;
    if (d < nchunks) {
        const float mc = s_mc[d];
        s_w[d] = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
    }
    __syncthreads();
    if (d == 0) {
        float L = 0.0f;
        for (int c = 0; c < nchunks; ++c) L += s_lc[c] * s_w[c];
        s_L = L;
    }
    __syncthreads();

    const float L = s_L;
    float o = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* p = part + ((size_t) c * gridDim.x + a) * 130;
        o = fmaf(p[2 + d], s_w[c], o);
    }
    const int row = qi >> 2, g = qi & 3;
    const int q_heads = gridDim.x / kDf2Rows;
    pdl_trigger();
    quant_block(L > 0.0f ? o / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq_, xd_);
}
#endif

// ---- Q8 GEMM for up to 8 activation columns (the drafter's matrices)
//
// Weights are TILED (df2_q8_tile makes them from GGUF Q8_0 blocks): a group of 8 rows is one unit; per 512 values of the reduction axis (a "step",
// 16 Q8 blocks) the group stores the 8 rows' 512 int8 one after the other (4 KB), so a warp that works on a group reads 4 KB contiguous per step
// (lane = block * 2 + half: one 16-byte load per row).  The fp16 block scales follow all the int8 of the matrix, in the same tile order (8 rows x 16
// blocks = 256 bytes a step).  Activations: x_q (int8 [col][n_in]) and x_d (float [col][n_in / 32]); a column's 512 bytes of a step are contiguous.
struct Df2Seg { const int8_t* q; const __half* d; float* y; int n_out; int row0; };
struct Df2Segs { Df2Seg s[3]; int n; };

// The matrix a warp's rows belong to.  Constant indices only: a loop over segs.s[si] makes the by-value parameter struct live in local memory (STACK 104 in the spill guard).
__device__ __forceinline__ Df2Seg df2_pick(const Df2Segs& segs, int row_g) {
    Df2Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

template <int WARPS, bool COMPUTE, int UNR = 2>
__global__ void __launch_bounds__(WARPS * 32) gemm8_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int R = 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;   // first row of this warp's group, over all the launch's matrices
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* __restrict__ wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1);
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = wq[(size_t) st * 256 + r * 32];
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        if constexpr (!COMPUTE) {
            for (int r = 0; r < R; ++r) acc[r][0] += (float) (w[r].x ^ w[r].y ^ w[r].z ^ w[r].w) * dw[r];
        } else {
            float xs[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r].x, x.x, 0);
                    isum = STRATA_DP4A(w[r].y, x.y, isum);
                    isum = STRATA_DP4A(w[r].z, x.z, isum);
                    isum = STRATA_DP4A(w[r].w, x.w, isum);
                    acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
                }
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0);
}

// The same GEMM with R rows a warp instead of 8 (R = 4, 2, 1): a group of 8 rows is shared by 8 / R warps, each reading only its rows' weights.  Every output keeps
// the arithmetic of gemm8_kernel (lane l's partial sums run over the same steps in the same order, the same shuffle tree), so the result is bitwise the same;
// what changes is the number of warps in flight: the small matrices (fc 2560 rows = 320 groups, the 640-row convolution kernels) fill only a third of the
// card with one warp per group, and a warp that waits for its 4 KB step per row stalls the group.
template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm_rows_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* __restrict__ wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane + sub * R * 32;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
    constexpr int kEffUnr = (WARPS == 1 && R == 1 && UNR > 2) ? 2 : UNR;
#else
    constexpr int kEffUnr = UNR;
#endif
#pragma unroll kEffUnr
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = wq[(size_t) st * 256 + r * 32];
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

// ---- Q4_0 variant of the same GEMM (opt-in drafter pack, dtype "q4_0"; a weight is 4 bits, the activations stay int8)
//
// Same tiling as the Q8 plane: a group of 8 rows is a unit and a step is 512 values of the reduction axis.  A row's 512 values are 256 bytes in the
// step (2 KB for the group), lane = block * 2 + half takes 8 bytes = 16 values as two words.  Word 0 holds values 0-3 in its four low nibbles and
// 4-7 in its four high nibbles, word 1 holds 8-11 and 12-15, so (w & 0x0F0F0F0F) and ((w >> 4) & 0x0F0F0F0F) are the int8 words dp4a wants, as
// unsigned q = 0..15 (value = (q - 8) * d, ggml Q4_0).  sum((q - 8) x) = sum(q x) - 8 sum(x): the sum of the lane's 16 activations is one more dp4a
// per word and column, shared by the 8 rows.  The fp16 block scales follow the nibble plane (n_out * n_in / 2 bytes) in the Q8 plane's order.
template <int WARPS, int UNR = 2>
__global__ void __launch_bounds__(WARPS * 32) gemm4_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int R = 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1);
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];   // 8 rows x 32 lanes x 8 bytes = 2 KB a step
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu), (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int xsum = STRATA_DP4A(0x01010101, x.x, 0);
            xsum = STRATA_DP4A(0x01010101, x.y, xsum);
            xsum = STRATA_DP4A(0x01010101, x.z, xsum);
            xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0);
}

// The Q4_0 GEMM with R rows a warp (R = 4, 2, 1) instead of 8, as gemm_rows_kernel is to gemm8_kernel: a group of 8 rows is shared by 8 / R warps, each reading only its
// rows' nibbles and scales; every output keeps the arithmetic of gemm4_kernel (same steps in the same order per lane, the same xsum and shuffle tree), so the result is bitwise
// the same.  The activations' per-column sum is recomputed by each of the group's warps (4 dp4a a column and step).
template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm4_rows_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu), (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int xsum = STRATA_DP4A(0x01010101, x.x, 0);
            xsum = STRATA_DP4A(0x01010101, x.y, xsum);
            xsum = STRATA_DP4A(0x01010101, x.z, xsum);
            xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}
#if defined(__HIP_PLATFORM_AMD__)
// Persistent Q4_0 GEMMs for the drafter's large matrices (variants 50 / 51: the gfx1030 / 1031 / 1032 table of
// df2_q4_auto, or STRATA_DF2_GEMM4=50 / 51).  The block copies the activations (8 x n_in codes and their scales) into
// LDS once, and its warps walk row groups.  The nibbles are made signed (q - 8), so no per-column code sum is needed.
// Per lane, the same integer products are summed in the same order as gemm4_rows_kernel, and the halving butterfly adds
// the same partners as its shuffle tree, so the outputs are bitwise those of variant 21.  gemm4_lds_pf_kernel also
// loads the next row group's weights into registers before it computes the current one (S = n_in / 512, compile-time).
__device__ __forceinline__ int df2_s8n(uint32_t q) { return (int) ((q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu)); }
template <int R>
__device__ __forceinline__ void df2_g4x_store(float (&acc)[R * 8], int lane, int ncols, const Df2Seg& sg, int row_base) {
    constexpr int N = R * 8, LOG = N >= 32 ? 5 : N == 16 ? 4 : 3;
    int idx = 0, m = N;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        if (m > 1) {
            const int h = m / 2;
            const bool up = (lane & o) != 0;
#pragma unroll
            for (int i = 0; i < N / 2; ++i) {
                if (i < h) {
                    const float send = up ? acc[i] : acc[i + h];
                    const float keep = up ? acc[i + h] : acc[i];
                    acc[i] = keep + __shfl_xor(send, o);
                }
            }
            if (up) idx += h;
            m = h;
        } else {
            acc[0] += __shfl_xor(acc[0], o);
        }
    }
    if ((lane & ((1 << (5 - LOG)) - 1)) == 0) {
        const int r = idx >> 3, c = idx & 7;
        if (c < ncols) sg.y[(size_t) c * sg.n_out + row_base + r] = acc[0];
    }
}
template <int R>
__device__ __forceinline__ void df2_g4x_step(float (&acc)[R * 8], const uint2 (&raw)[R], const __half (&hd)[R], const int4* xl, const float* dl,
                                             int xstride, int dstride, int st, int lane) {
    int4 w[R];
    float dw[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        w[r] = make_int4(df2_s8n(raw[r].x & 0x0F0F0F0Fu), df2_s8n((raw[r].x >> 4) & 0x0F0F0F0Fu),
                         df2_s8n(raw[r].y & 0x0F0F0F0Fu), df2_s8n((raw[r].y >> 4) & 0x0F0F0F0Fu));
        dw[r] = __half2float(hd[r]);
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int4 x = xl[c * xstride + st * 32 + lane];
        const float xs = dl[c * dstride + st * 16 + (lane >> 1)];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int isum = STRATA_DP4A(w[r].x, x.x, 0);
            isum = STRATA_DP4A(w[r].y, x.y, isum);
            isum = STRATA_DP4A(w[r].z, x.z, isum);
            isum = STRATA_DP4A(w[r].w, x.w, isum);
            acc[r * 8 + c] = fmaf(dw[r] * xs, (float) isum, acc[r * 8 + c]);
        }
    }
}
__device__ __forceinline__ void df2_g4x_fill(int4* xl, float* dl, const int8_t* xq, const float* xd, int n_in, int nthr) {
    for (int i = threadIdx.x; i < 8 * (n_in / 16); i += nthr) xl[i] = reinterpret_cast<const int4*>(xq)[i];
    for (int i = threadIdx.x; i < 8 * (n_in / 32); i += nthr) dl[i] = xd[i];
    __syncthreads();
}
template <int W, int R, int U>
__global__ void __launch_bounds__(W * 32) gemm4_lds_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols, int n_work) {
    extern __shared__ int4 df2_g4x_lds[];
    constexpr int SUBS = 8 / R;
    const int nb = n_in / 32, steps = nb / 16;
    int4* xl = df2_g4x_lds;
    float* dl = reinterpret_cast<float*>(df2_g4x_lds + 8 * (n_in / 16));
    df2_g4x_fill(xl, dl, xq, xd, n_in, W * 32);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int wi = blockIdx.x * W + warp; wi < n_work; wi += gridDim.x * W) {
        const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
        const Df2Seg sg = df2_pick(segs, row_g);
        const int row0 = row_g - sg.row0;
        const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
        const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
        float acc[R * 8];
#pragma unroll
        for (int i = 0; i < R * 8; ++i) acc[i] = 0.0f;
#pragma unroll U
        for (int st = 0; st < steps; ++st) {
            uint2 raw[R];
            __half hd[R];
#pragma unroll
            for (int r = 0; r < R; ++r) { raw[r] = wq[(size_t) st * 256 + r * 32]; hd[r] = wd[(size_t) st * 128 + r * 16]; }
            df2_g4x_step<R>(acc, raw, hd, xl, dl, n_in / 16, nb, st, lane);
        }
        df2_g4x_store<R>(acc, lane, ncols, sg, row0 + sub * R);
    }
}
template <int W, int R, int S>
__global__ void __launch_bounds__(W * 32) gemm4_lds_pf_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int ncols, int n_work) {
    extern __shared__ int4 df2_g4x_lds[];
    constexpr int SUBS = 8 / R, NB = S * 16, NI = S * 512;
    int4* xl = df2_g4x_lds;
    float* dl = reinterpret_cast<float*>(df2_g4x_lds + 8 * (NI / 16));
    df2_g4x_fill(xl, dl, xq, xd, NI, W * 32);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int stride = gridDim.x * W;
    auto fetch = [&](int wi, uint2 (&qw)[S][R], __half (&qd)[S][R]) {
        const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
        const Df2Seg sg = df2_pick(segs, row_g);
        const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) (row_g - sg.row0) * (NI / 2)) + lane + sub * R * 32;
        const __half* __restrict__ wd = sg.d + (size_t) (row_g - sg.row0) * NB + (lane >> 1) + sub * R * 16;
#pragma unroll
        for (int st = 0; st < S; ++st)
#pragma unroll
            for (int r = 0; r < R; ++r) { qw[st][r] = wq[st * 256 + r * 32]; qd[st][r] = wd[st * 128 + r * 16]; }
    };
    uint2 cw[S][R];
    __half cd[S][R];
    int wi = blockIdx.x * W + warp;
    if (wi < n_work) fetch(wi, cw, cd);
    for (; wi < n_work; wi += stride) {
        uint2 nw[S][R];
        __half nd[S][R];
        if (wi + stride < n_work) fetch(wi + stride, nw, nd);
        float acc[R * 8];
#pragma unroll
        for (int i = 0; i < R * 8; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int st = 0; st < S; ++st) df2_g4x_step<R>(acc, cw[st], cd[st], xl, dl, NI / 16, NB, st, lane);
        const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
        const Df2Seg sg = df2_pick(segs, row_g);
        df2_g4x_store<R>(acc, lane, ncols, sg, row_g - sg.row0 + sub * R);
#pragma unroll
        for (int st = 0; st < S; ++st)
#pragma unroll
            for (int r = 0; r < R; ++r) { cw[st][r] = nw[st][r]; cd[st][r] = nd[st][r]; }
    }
}
#define STRATA_DF2_G4X 1
#else
#define STRATA_DF2_G4X 0
#endif


// Clean-room MIT sm_80+ INT8 Tensor Core DFlash2 GEMM (Ampere RTX 3090 + Blackwell RTX 5090 / PRO 5000).
// Uses PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 matching DFlash2's exact ncols <= 8 shape:
// each 128-thread CTA owns 16 output rows (two 8-row tiled groups), stages the 512-K activation step in smem (4.5 KB),
// and splits the 16 K-blocks across 4 warps with 16-byte coalesced uint4 loads on Q4_0 weights (exact signed q - 8,
// zero xsum overhead, zero weight smem, zero spills).
#if STRATA_DF2_TC_SM80
__device__ __forceinline__ void df2_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#endif

#if STRATA_DF2_TC_SM80 || STRATA_DF2_WMMA_GFX12
// Exact bit-parallel conversion of four 4-bit unsigned nibbles q in [0..15] (in bytes 0..3) to signed int8 (q - 8) in [-8..7].
__device__ __forceinline__ uint32_t df2_u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}
#endif

#if STRATA_DF2_WMMA_GFX12
using df2_i8x8_t  = int __attribute__((ext_vector_type(2)));
using df2_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ df2_i32x8_t df2_wmma_s8_g12(df2_i8x8_t a, df2_i8x8_t b, df2_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#endif

// Native RDNA4 gfx1201 Wave32 INT8 WMMA DFlash2 GEMM (STRATA_R9700_Q4=1):
// 128-thread CTA (4 waves) owns 16 output rows x ncols <= MAXC columns, splits 16 K-blocks of 32 across 4 waves,
// unpacks Q4_0 weights directly to signed int8 (q - 8) via df2_u4x4_to_s8x4 (zero xsum overhead, 0 spills).
template <bool Q4, int MAXC>
__global__ void __launch_bounds__(128) gemm_tc_gfx12_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                            const float* __restrict__ xd, int n_in, int ncols) {
#if STRATA_DF2_WMMA_GFX12
    constexpr int kNTiles = (MAXC + 15) / 16;
    // Pad LDS strides to eliminate 16-way bank conflicts on RDNA4:
    // 520 B = 130 banks (2 mod 32) -> 16 lanes x ds_read_b64 hit all 32 banks conflict-free (16x faster);
    // 17 floats (gcd(17,32)=1) and MAXC+1 floats eliminate s_xd/s_out bank conflicts.
    __shared__ __align__(8) int8_t s_xq[MAXC][520];
    __shared__ float s_xd[MAXC][17];
    __shared__ float s_out[4][16][MAXC + 1];

    const int c0 = (int) blockIdx.y * MAXC;
    if (c0 >= ncols) return;
    const int nc = (ncols - c0 < MAXC) ? (ncols - c0) : MAXC;

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int row_g = (int) blockIdx.x * 16;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0  = row_g - sg.row0;
    const int nb    = n_in >> 5;
    const int steps = nb >> 4;

    const uint8_t* base_q0 = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half*  base_d0 = sg.d + (size_t) row0 * nb;
    const __half*  base_d1 = base_d0 + (size_t) 8 * nb;

    const uint8_t* my_q = (l16 < 8) ? base_q0 : base_q1;
    const __half*  my_d = (l16 < 8) ? base_d0 : base_d1;
    const int row_in_8  = l16 & 7;

    float acc[kNTiles][8];
#pragma unroll
    for (int ct = 0; ct < kNTiles; ++ct) {
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[ct][k] = 0.f;
    }
    const int n_in_i4 = n_in >> 4;
    const int4* __restrict__ xq4 = reinterpret_cast<const int4*>(xq + (size_t) c0 * (size_t) n_in);
    const float* __restrict__ xd_c = xd + (size_t) c0 * (size_t) nb;

    for (int st = 0; st < steps; ++st) {
        const int tot_i4 = nc * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c  = i >> 5;
            const int k4 = i & 31;
            const int4 v = xq4[(size_t) c * n_in_i4 + st * 32 + k4];
            *reinterpret_cast<int2*>(&s_xq[c][k4 * 16])     = make_int2(v.x, v.y);
            *reinterpret_cast<int2*>(&s_xq[c][k4 * 16 + 8]) = make_int2(v.z, v.w);
        }
        const int tot_d = nc * 16;
        for (int i = tid; i < tot_d; i += 128) {
            const int c  = i >> 4;
            const int bi = i & 15;
            s_xd[c][bi] = xd_c[(size_t) c * nb + st * 16 + bi];
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            uint32_t a00, a01, a10, a11;
            if constexpr (Q4) {
                const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
                    my_q + (size_t) st * 2048 + (size_t) row_in_8 * 256 + (size_t) bi * 16);
                const uint32_t r0 = w32[hi];
                const uint32_t r1 = w32[2 + hi];
                a00 = df2_u4x4_to_s8x4(r0 & 0x0F0F0F0Fu);
                a01 = df2_u4x4_to_s8x4((r0 >> 4) & 0x0F0F0F0Fu);
                a10 = df2_u4x4_to_s8x4(r1 & 0x0F0F0F0Fu);
                a11 = df2_u4x4_to_s8x4((r1 >> 4) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p = my_q + (size_t) st * 4096 + (size_t) row_in_8 * 512 + (size_t) bi * 32;
                const uint2 v0 = *reinterpret_cast<const uint2*>(p + hi * 8);
                const uint2 v1 = *reinterpret_cast<const uint2*>(p + 16 + hi * 8);
                a00 = v0.x; a01 = v0.y; a10 = v1.x; a11 = v1.y;
            }
            const float dw_my = __half2float(my_d[(size_t) st * 128 + (size_t) row_in_8 * 16 + bi]);
            float dw[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                dw[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
            }
#pragma unroll
            for (int ct = 0; ct < kNTiles; ++ct) {
                const int col = ct * 16 + l16;
                const int2 bv0 = (col < nc) ? *reinterpret_cast<const int2*>(&s_xq[col][bi * 32 + hi * 8]) : make_int2(0, 0);
                const int2 bv1 = (col < nc) ? *reinterpret_cast<const int2*>(&s_xq[col][bi * 32 + 16 + hi * 8]) : make_int2(0, 0);
                df2_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = df2_wmma_s8_g12(df2_i8x8_t{(int) a00, (int) a01}, df2_i8x8_t{bv0.x, bv0.y}, dot);
                dot = df2_wmma_s8_g12(df2_i8x8_t{(int) a10, (int) a11}, df2_i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = (col < nc) ? s_xd[col][bi] : 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc[ct][k] = fmaf(dw[k] * dx, (float) dot[k], acc[ct][k]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ct = 0; ct < kNTiles; ++ct) {
        const int col = ct * 16 + l16;
        if (col < nc) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_out[warp][hi * 8 + k][col] = acc[ct][k];
            }
        }
    }
    __syncthreads();

    constexpr int kColShift = (MAXC == 8) ? 3 : ((MAXC == 16) ? 4 : 5);
    constexpr int kColMask  = MAXC - 1;
    for (int i = tid; i < 16 * MAXC; i += 128) {
        const int r = i >> kColShift;
        const int c = i & kColMask;
        if (c < nc) {
            sg.y[(size_t) (c0 + c) * sg.n_out + row0 + r] =
                (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        }
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

template <bool Q4>
__global__ void __launch_bounds__(128) gemm_tc_kernel(Df2Segs segs, const int8_t* xq_,
                                                      const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
#if STRATA_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[8][512];   // 4,096 B
    __shared__ float s_xd[8][16];                 //   512 B
    __shared__ float s_out[4][16][8];             // 2,048 B (total 6,656 B -> max occupancy)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5;
    const int steps = nb >> 4;

    const uint8_t* base_q0 = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_in_i4 = n_in >> 4;
    const int4* DF2_PDL_RESTRICT xq4 = reinterpret_cast<const int4*>(xq);

    pdl_wait();
    for (int st = 0; st < steps; ++st) {
        // Cooperatively stage 512 int8 activations + 16 scales for all ncols <= 8 columns (16-byte coalesced).
        const int tot_i4 = ncols * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5;
            const int k4 = i & 31;
            *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) = xq4[(size_t) c * n_in_i4 + st * 32 + k4];
        }
        if (tid < ncols * 16) {
            const int c = tid >> 4;
            const int bi = tid & 15;
            s_xd[c][bi] = xd[(size_t) c * nb + st * 16 + bi];
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = *reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16);
                const uint4 r1 = *reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16);
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = *reinterpret_cast<const uint32_t*>(p0 + tig * 4);
                a2 = *reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4);
                a1 = *reinterpret_cast<const uint32_t*>(p1 + tig * 4);
                a3 = *reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4);
            }
            const float dw0 = __half2float(base_d0[(size_t) st * 128 + g * 16 + bi]);
            const float dw1 = __half2float(base_d1[(size_t) st * 128 + g * 16 + bi]);
            const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < ncols) {
                const float dx0 = s_xd[t0][bi];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < ncols) {
                const float dx1 = s_xd[t1][bi];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        __syncthreads();
    }

    s_out[warp][g][t0] = acc[0];
    s_out[warp][g][t1] = acc[1];
    s_out[warp][8 + g][t0] = acc[2];
    s_out[warp][8 + g][t1] = acc[3];
    __syncthreads();

    pdl_trigger();
    const int r = tid >> 3;
    const int c = tid & 7;
    if (c < ncols) {
        const float sum = (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        sg.y[(size_t) c * sg.n_out + row0 + r] = sum;
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// Opt-in STRATA_DF2_KV_FUSE=1: all-layer INT8 TC K/V projection (1 launch across all n_layers, STACK:0 LOCAL:0 on sm_86 & sm_120).
// Preserves the exact 4-warp stride-4 (s0+s1)+(s2+s3) reduction order of gemm_tc_kernel and gemm_batch_tc_kernel (0-ULP bitwise identical).
template <bool Q4>
__global__ void __launch_bounds__(128)
gemm_kv_all_kernel(const Df2KvLayerDesc* __restrict__ layers, int n_layers, int heads,
                   const int8_t* xq_, const float* xd_, int n_in, int ncols) {
#if STRATA_DF2_TC_SM80
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    __shared__ alignas(16) int8_t s_xq[8][512];
    __shared__ float s_xd[8][16];
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const int n_out = heads * HD;
    const int tiles_per_mat = n_out >> 4;
    const int tiles_per_layer = tiles_per_mat << 1;
    const int bid = blockIdx.x;
    const int c_base = (int) blockIdx.y * 8;
    const int nc = (ncols - c_base < 8) ? (ncols - c_base) : 8;
    const int l = bid / tiles_per_layer;
    if (l >= n_layers || nc <= 0) { pdl_trigger(); return; }
    const int rem = bid - l * tiles_per_layer;
    const bool is_v = rem >= tiles_per_mat;
    const int tile_in_mat = is_v ? (rem - tiles_per_mat) : rem;
    const int row0 = tile_in_mat << 4;

    const Df2KvLayerDesc desc = layers[l];
    const uint8_t* wq_base = static_cast<const uint8_t*>(is_v ? desc.vq : desc.kq);
    const __half* wd_base = static_cast<const __half*>(is_v ? desc.vd : desc.kd);

    const int nb = n_in >> 5;
    const int steps = nb >> 4;
    const uint8_t* base_q0 = wq_base + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = wd_base + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_in_i4 = n_in >> 4;
    const int4* DF2_PDL_RESTRICT xq4 = reinterpret_cast<const int4*>(xq);

    pdl_wait();
    for (int st = 0; st < steps; ++st) {
        const int tot_i4 = nc * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5;
            const int k4 = i & 31;
            *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) = xq4[(size_t) (c_base + c) * n_in_i4 + st * 32 + k4];
        }
        if (tid < nc * 16) {
            const int c = tid >> 4;
            const int bi = tid & 15;
            s_xd[c][bi] = xd[(size_t) (c_base + c) * nb + st * 16 + bi];
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = *reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16);
                const uint4 r1 = *reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16);
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = *reinterpret_cast<const uint32_t*>(p0 + tig * 4);
                a2 = *reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4);
                a1 = *reinterpret_cast<const uint32_t*>(p1 + tig * 4);
                a3 = *reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4);
            }
            const float dw0 = __half2float(base_d0[(size_t) st * 128 + g * 16 + bi]);
            const float dw1 = __half2float(base_d1[(size_t) st * 128 + g * 16 + bi]);
            const uint32_t b0 = (g < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < nc) {
                const float dx0 = s_xd[t0][bi];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < nc) {
                const float dx1 = s_xd[t1][bi];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        __syncthreads();
    }

    s_out[warp][g][t0] = acc[0];
    s_out[warp][g][t1] = acc[1];
    s_out[warp][8 + g][t0] = acc[2];
    s_out[warp][8 + g][t1] = acc[3];
    __syncthreads();

    pdl_trigger();
    const int r = tid >> 3;
    const int c = tid & 7;
    if (c < nc) {
        const float sum = (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        float* dst = is_v ? desc.vc_scratch : desc.kc_scratch;
        dst[(size_t) (c_base + c) * n_out + row0 + r] = sum;
    }
#else
    (void) layers; (void) n_layers; (void) heads; (void) xq_; (void) xd_; (void) n_in; (void) ncols;
#endif
}
#endif

// Clean-room MIT sm_80+ batched INT8 Tensor Core DFlash2 GEMM for arbitrary ncols (prefill context updates):
// each 128-thread CTA owns 16 output rows x up to 64 columns, reading weights ONCE per 64 tokens (8x fewer weight loads!).
template <bool Q4>
__global__ void __launch_bounds__(128) gemm_batch_tc_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                            const float* __restrict__ xd, int n_in, int ncols) {
#if STRATA_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[64][128];  // 8,192 B (64 cols x 4 blocks of 32)
    __shared__ float s_xd[64][4];                 // 1,024 B
    __shared__ float s_out[4][16][8];             // 2,048 B (total 11.2 KB)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    const int c_base = blockIdx.y * 64;
    const int nc = min(64, ncols - c_base);
    if (nc <= 0) return;

    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5;
    const int steps = nb >> 4;
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    const uint8_t* base_q0 = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[8][4];
#pragma unroll
    for (int ct = 0; ct < 8; ++ct) acc[ct][0] = acc[ct][1] = acc[ct][2] = acc[ct][3] = 0.0f;

    const int tot_i4 = nc * 8;
    const int tot_d = nc * 4;
    for (int st = 0; st < steps; ++st) {
        for (int s = 0; s < 4; ++s) {
            for (int i = tid; i < tot_i4; i += 128) {
                const int c = i >> 3;
                const int k4 = i & 7;
                *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) =
                    __ldg(xq4 + (size_t) (c_base + c) * n_in_i4 + st * 32 + s * 8 + k4);
            }
            for (int i = tid; i < tot_d; i += 128) {
                const int c = i >> 2;
                const int bi4 = i & 3;
                s_xd[c][bi4] = __ldg(xd + (size_t) (c_base + c) * nb + st * 16 + s * 4 + bi4);
            }
            __syncthreads();

            const int bi = s * 4 + warp;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + tig * 4));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4));
                a1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + tig * 4));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4));
            }
            const float dw0 = __half2float(__ldg(base_d0 + (size_t) st * 128 + g * 16 + bi));
            const float dw1 = __half2float(__ldg(base_d1 + (size_t) st * 128 + g * 16 + bi));

#pragma unroll
            for (int ct = 0; ct < 8; ++ct) {
                const int c0 = ct * 8;
                if (c0 >= nc) break;
                const int cg = c0 + g;
                const uint32_t b0 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + tig * 4]) : 0u;
                const uint32_t b1 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + 16 + tig * 4]) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                if (c0 + t0 < nc) {
                    const float dx0 = s_xd[c0 + t0][warp];
                    acc[ct][0] = fmaf(dw0 * dx0, (float) d[0], acc[ct][0]);
                    acc[ct][2] = fmaf(dw1 * dx0, (float) d[2], acc[ct][2]);
                }
                if (c0 + t1 < nc) {
                    const float dx1 = s_xd[c0 + t1][warp];
                    acc[ct][1] = fmaf(dw0 * dx1, (float) d[1], acc[ct][1]);
                    acc[ct][3] = fmaf(dw1 * dx1, (float) d[3], acc[ct][3]);
                }
            }
            __syncthreads();
        }
    }

    const int r = tid >> 3;
    const int c = tid & 7;
    for (int ct = 0; ct < 8; ++ct) {
        const int c0 = ct * 8;
        if (c0 >= nc) break;
        s_out[warp][g][t0] = acc[ct][0];
        s_out[warp][g][t1] = acc[ct][1];
        s_out[warp][8 + g][t0] = acc[ct][2];
        s_out[warp][8 + g][t1] = acc[ct][3];
        __syncthreads();
        if (c0 + c < nc) {
            const float sum = (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
            sg.y[(size_t) (c_base + c0 + c) * sg.n_out + row0 + r] = sum;
        }
        __syncthreads();
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

// quantize one 32-block of one row to the planar activation layout (a warp: lane = element)
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* xq, float* xd) {
    const int lane = threadIdx.x & 31;
    const float amax = df2_wave_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = __float2int_rn(v * inv);
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

// rows [ncols][K] -> planar; grid (ceil(K / 32 / 8), ncols), 256 threads (a warp per block)
__global__ void quant_rows_kernel(const float* x_, int K, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT x = x_;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    pdl_wait();
    const float v = x[(size_t) col * K + blk * 32 + lane];
    pdl_trigger();
    quant_block(v, blk, col, K, xq_, xd_);
}

// RMS norm of row `col` (N values) then the planar quantization of the normalized values; also writes them when xn != null.  One block of 256 per row.
__global__ void rms_quant_kernel(const float* h_, const float* gamma, float* xn_, int N, float eps,
                                 int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT h = h_;
    float* DF2_PDL_RESTRICT xn = xn_;
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    pdl_wait();
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    pdl_trigger();
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[(size_t) col * N + i] * scale * gamma[i];
        if (xn) xn[(size_t) col * N + i] = v;
        quant_block(v, blk, col, N, xq_, xd_);
    }
}

// conv (as conv_kernel, no residual) then the planar quantization: grid (ceil(H / 32 / 8), rows), 256 threads
__global__ void conv_quant_kernel(const float* x_, const float* dyn_, int dyn_stride, const float* base, int H, int group,
                                  int8_t* xq_, float* xd_, int block_len) {
    const float* DF2_PDL_RESTRICT x = x_;
    const float* DF2_PDL_RESTRICT dyn = dyn_;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H) return;
    const int local_b = (block_len > 0) ? (b % block_len) : b;
    const int c = blk * 32 + lane, groups = H / group;
    const float b0 = base[c];
    const float b1 = (local_b > 0) ? base[H + c] : 0.0f;
    pdl_wait();
    float acc = (b0 + dyn[(size_t) b * dyn_stride + c / group]) * x[(size_t) b * H + c];
    if (local_b > 0) {
        const float k1 = b1 + dyn[(size_t) b * dyn_stride + groups + c / group];
        acc = fmaf(k1, x[(size_t) (b - 1) * H + c], acc);
    }
    pdl_trigger();
    quant_block(acc, blk, b, H, xq_, xd_);
}

// h += conv(x) (the finish convolution with its residual), then RMS norm of the new h with `gamma` -> xn (optional) and the planar quantization.
// One block of 1024 threads per row: a warp owns whole 32-blocks (80 of them for 2560), so the quantization needs no exchange.
__global__ void __launch_bounds__(1024) conv_rms_quant_kernel(const float* x_, const float* dyn_, int dyn_stride, const float* base,
                                                              float* h_, const float* gamma, float* xn_, int H, int group,
                                                              float eps, int8_t* xq_, float* xd_, int block_len) {
    const float* DF2_PDL_RESTRICT x = x_;
    const float* DF2_PDL_RESTRICT dyn = dyn_;
    float* DF2_PDL_RESTRICT h = h_;
    float* DF2_PDL_RESTRICT xn = xn_;
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int local_b = (block_len > 0) ? (b % block_len) : b;
    const int groups = H / group, nb = H / 32;
    __shared__ float red[32];
    pdl_wait();
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                if (local_b - o < 0) continue;
                const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            v[j] = h[(size_t) b * H + c] + acc;
            h[(size_t) b * H + c] = v[j];
            ss += v[j] * v[j];
        }
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) H + eps);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
            quant_block(y, blk, b, H, xq_, xd_);
        }
    }
}

// q and k of the block: per (row, head) RMS norm and rope; blockIdx.y < q_heads is a q head (-> qo, row-major rows), the rest k heads (-> ko)
__global__ void norm_rope_qk_kernel(const float* q_, const float* k_, const float* gq, const float* gk,
                                    const float* table_, float* qo_, float* ko_, int q_heads, int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* DF2_PDL_RESTRICT in = isq ? q_ : k_;
    const float* __restrict__ gamma = isq ? gq : gk;
    const float* DF2_PDL_RESTRICT table = table_;
    float* DF2_PDL_RESTRICT out = isq ? qo_ : ko_;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gamma[d];
    pdl_wait();
    const float x = in[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    pdl_trigger();
    out[((size_t) r * heads + h) * HD + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
}

// the context update's ring write: K norm + rope of (row, head) and the V copy, both into the head-major ring slot pos % slots
__global__ void kv_ring_kernel(const float* kin_, const float* vin_, const float* gk, const int32_t* pos_,
                               const float* table_, float* kring_, float* vring_, int slots, int heads, float eps,
                               int64_t* tag_, const int32_t* epoch_ptr_) {
    const float* DF2_PDL_RESTRICT kin = kin_;
    const float* DF2_PDL_RESTRICT vin = vin_;
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    const float* DF2_PDL_RESTRICT table = table_;
    float* DF2_PDL_RESTRICT kring = kring_;
    float* DF2_PDL_RESTRICT vring = vring_;
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    pdl_wait();
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    pdl_trigger();
    kring[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    vring[at] = vin[((size_t) r * heads + h) * HD + d];
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

// BF16 KV ring write: bit-exact round-to-nearest-even bf16 matching attn_part_tc_kernel's conversion, halving KV ring traffic.
__device__ __forceinline__ uint16_t df2_f32_to_bf16_rn_hip(float v) {
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__global__ void kv_ring_bf16_kernel(const float* kin_, const float* vin_, const float* gk, const int32_t* pos_,
                                    const float* table_, uint16_t* kring_, uint16_t* vring_, int slots, int heads, float eps,
                                    int64_t* tag_, const int32_t* epoch_ptr_) {
#if STRATA_DF2_TC_SM80 || STRATA_DF2_WMMA_GFX12
    const float* DF2_PDL_RESTRICT kin = kin_;
    const float* DF2_PDL_RESTRICT vin = vin_;
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    const float* DF2_PDL_RESTRICT table = table_;
    uint16_t* DF2_PDL_RESTRICT kring = kring_;
    uint16_t* DF2_PDL_RESTRICT vring = vring_;
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    pdl_wait();
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    const float kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    const float vval = vin[((size_t) r * heads + h) * HD + d];
#if STRATA_DF2_TC_SM80
    const __nv_bfloat16 kb = __float2bfloat16_rn(kval);
    const __nv_bfloat16 vb = __float2bfloat16_rn(vval);
    uint16_t ku, vu;
    memcpy(&ku, &kb, 2);
    memcpy(&vu, &vb, 2);
#else
    const uint16_t ku = df2_f32_to_bf16_rn_hip(kval);
    const uint16_t vu = df2_f32_to_bf16_rn_hip(vval);
#endif
    pdl_trigger();
    kring[at] = ku;
    vring[at] = vu;
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
#else
    (void) kin_; (void) vin_; (void) gk; (void) pos_; (void) table_; (void) kring_; (void) vring_;
    (void) slots; (void) heads; (void) eps; (void) tag_; (void) epoch_ptr_;
#endif
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// Opt-in STRATA_DF2_KV_FUSE=1: all-layer K-norm + RoPE + KV ring write in 1 launch (grid: rows x heads x n_layers).
// 0-ULP bitwise identical to per-layer kv_ring_bf16_kernel / kv_ring_kernel; stamps tag[slot] once at l==0, h==0, d==0.
template <bool RING_BF16>
__global__ void __launch_bounds__(128)
kv_ring_all_kernel(const Df2KvLayerDesc* __restrict__ layers, const int32_t* pos_, const float* table_,
                   int slots, int heads, float eps, int64_t* tag_, const int32_t* epoch_ptr_) {
#if STRATA_DF2_TC_SM80
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    const float* DF2_PDL_RESTRICT table = table_;
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;
    const int r = blockIdx.x, h = blockIdx.y, l = blockIdx.z, d = threadIdx.x;
    const Df2KvLayerDesc desc = layers[l];
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = desc.k_norm[d];
    pdl_wait();
    const float x = desc.kc_scratch[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    const float kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    const float vval = desc.vc_scratch[((size_t) r * heads + h) * HD + d];
    if constexpr (RING_BF16) {
        const __nv_bfloat16 kb = __float2bfloat16_rn(kval);
        const __nv_bfloat16 vb = __float2bfloat16_rn(vval);
        uint16_t ku, vu;
        memcpy(&ku, &kb, 2);
        memcpy(&vu, &vb, 2);
        pdl_trigger();
        static_cast<uint16_t*>(desc.kring)[at] = ku;
        static_cast<uint16_t*>(desc.vring)[at] = vu;
    } else {
        pdl_trigger();
        static_cast<float*>(desc.kring)[at] = kval;
        static_cast<float*>(desc.vring)[at] = vval;
    }
    if (tag != nullptr && l == 0 && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
#else
    (void) layers; (void) pos_; (void) table_; (void) slots; (void) heads; (void) eps; (void) tag_; (void) epoch_ptr_;
#endif
}
#endif

// silu(gate) * up then the planar quantization: grid (ceil(I / 32 / 8), rows), 256 threads
__global__ void swiglu_quant_kernel(const float* gate_, const float* up_, int I, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT gate = gate_;
    const float* DF2_PDL_RESTRICT up = up_;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const size_t i = (size_t) b * I + blk * 32 + lane;
    pdl_wait();
    const float g = gate[i];
    const float v = g / (1.0f + __expf(-g)) * up[i];
    pdl_trigger();
    quant_block(v, blk, b, I, xq_, xd_);
}

// GGUF Q8_0 blocks (34 bytes: fp16 d, 32 int8) of a [n_out][n_in] matrix -> the tiled qs plane (n_out * n_in bytes) and the tiled d plane; one thread per block
__global__ void q8_tile_kernel(const uint8_t* __restrict__ blocks, int8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 34;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    int8_t* o = qs + g * 8 * n_in + (int64_t) st * 4096 + r * 512 + bi * 32;
    for (int i = 0; i < 32; ++i) o[i] = (int8_t) src[2 + i];
}

// ggml Q4_0 blocks (18 bytes: fp16 d, 16 bytes with value i in the low nibble of byte i and value i + 16 in the high nibble) of a [n_out][n_in] matrix -> the
// nibble plane (n_out * n_in / 2 bytes, the layout above) and the tiled d plane; one thread per block
__global__ void q4_tile_kernel(const uint8_t* __restrict__ blocks, uint8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 18;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    for (int half = 0; half < 2; ++half) {   // values half * 16 .. +15 of the block
        uint32_t wd[2];
        for (int w = 0; w < 2; ++w) {   // word w holds values w * 8 .. w * 8 + 7 of the half: byte p = (value w*8+p, value w*8+4+p) as (low, high) nibble
            uint32_t v = 0;
            for (int p = 0; p < 4; ++p) {
                const uint8_t b_lo = src[2 + w * 8 + p], b_hi = src[2 + w * 8 + 4 + p];
                const uint32_t q_lo = half == 0 ? (b_lo & 15u) : (b_lo >> 4), q_hi = half == 0 ? (b_hi & 15u) : (b_hi >> 4);
                v |= (q_lo | (q_hi << 4)) << (p * 8);
            }
            wd[w] = v;
        }
        uint8_t* o = qs + g * 8 * (n_in / 2) + (int64_t) st * 2048 + r * 256 + (bi * 2 + half) * 8;
        *reinterpret_cast<uint2*>(o) = make_uint2(wd[0], wd[1]);
    }
}

// ---- top-16
constexpr int TK_CHUNK_MAX = 4096;
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

#if defined(STRATA_Q4_LITE)
__global__ void topk_part_kernel(const float* logits_, int n, int ld, float* cval_, int32_t* cidx_) {
#else
__global__ void topk_part_kernel(const float* logits_, int n, float* cval_, int32_t* cidx_) {
#endif
    const float* DF2_PDL_RESTRICT logits = logits_;
    float* DF2_PDL_RESTRICT cval = cval_;
    int32_t* DF2_PDL_RESTRICT cidx = cidx_;
    __shared__ float vals[TK_CHUNK_MAX];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int win;
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    pdl_wait();
    float my_v = -INFINITY;
    int my_i = 0x7fffffff;
    for (int i = tid; i < cs; i += 256) {
#if defined(STRATA_Q4_LITE)
        const float lv = (c0 + i < c1) ? logits[(size_t) row * ld + c0 + i] : -INFINITY;
#else
        const float lv = (c0 + i < c1) ? logits[(size_t) row * n + c0 + i] : -INFINITY;
#endif
        vals[i] = lv;
        if (better(lv, i, my_v, my_i)) { my_v = lv; my_i = i; }
    }
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        if (k > 0 && win >= 0 && (win & 255) == tid) {
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            for (int i = tid; i < cs; i += 256)
                if (better(vals[i], i, my_v, my_i)) { my_v = vals[i]; my_i = i; }
        }
        float bv = my_v;
        int bi = my_i;
        df2_topk_step<16>(bv, bi);
        df2_topk_step<8>(bv, bi);
        df2_topk_step<4>(bv, bi);
        df2_topk_step<2>(bv, bi);
        df2_topk_step<1>(bv, bi);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (k == kDf2TopK - 1) pdl_trigger();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + k;
            cval[o] = v;
            cidx[o] = v == -INFINITY ? -1 : c0 + ix;
            win = (v != -INFINITY) ? ix : -1;
            if (v != -INFINITY) vals[ix] = -INFINITY;
        }
        __syncthreads();
    }
}

__global__ void topk_merge_kernel(const float* cval_, const int32_t* cidx_, const int32_t* idx_map,
                                  float* val_, int32_t* tok_) {
    const float* DF2_PDL_RESTRICT cval = cval_;
    const int32_t* DF2_PDL_RESTRICT cidx = cidx_;
    float* DF2_PDL_RESTRICT val = val_;
    int32_t* DF2_PDL_RESTRICT tok = tok_;
    constexpr int NC = kDf2TopBlocks * kDf2TopK;
    __shared__ float sv[NC];
    __shared__ int si[NC];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    __shared__ int win_p;
    const int row = blockIdx.x, tid = threadIdx.x;
    pdl_wait();
    float my_v = -INFINITY;
    int my_i = 0x7fffffff, my_p = -1;
    for (int i = tid; i < NC; i += 256) {
        const float lv = cval[(size_t) row * NC + i];
        const int li = cidx[(size_t) row * NC + i];
        sv[i] = lv;
        si[i] = li;
        if (li >= 0 && better(lv, li, my_v, my_i)) { my_v = lv; my_i = li; my_p = i; }
    }
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        if (k > 0 && win_p >= 0 && (win_p & 255) == tid) {
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            my_p = -1;
            for (int i = tid; i < NC; i += 256)
                if (si[i] >= 0 && better(sv[i], si[i], my_v, my_i)) { my_v = sv[i]; my_i = si[i]; my_p = i; }
        }
        float bv = my_v;
        int bi = my_i, bp = my_p;
        df2_topk_step3<16>(bv, bi, bp);
        df2_topk_step3<8>(bv, bi, bp);
        df2_topk_step3<4>(bv, bi, bp);
        df2_topk_step3<2>(bv, bi, bp);
        df2_topk_step3<1>(bv, bi, bp);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (k == kDf2TopK - 1) pdl_trigger();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            win_p = p;
            if (p >= 0) { si[p] = -1; }
            val[row * kDf2TopK + k] = v;
            tok[row * kDf2TopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
    }
}

// one value / eight values of a ggml Q4_0 row of 256 (8 blocks of 18 bytes: fp16 d, then 16 bytes with value i in the low nibble of byte i and value i + 16 in the high one)
__device__ __forceinline__ float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

// ---- the selector's walk: one block of 256 threads (fallback when rows <= 1 or no pair scratch)
template <bool Q4>
__global__ void select_kernel(const float* hp_, const float* unary_, const int32_t* tok_,
                              const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                              const int32_t* anchor_tok_, int32_t* out_tok_, float* out_prob_) {
    const float* DF2_PDL_RESTRICT hp = hp_;
    const float* DF2_PDL_RESTRICT unary = unary_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    const int32_t* DF2_PDL_RESTRICT anchor_tok = anchor_tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    pdl_wait();
    if (tid == 0) prev = *anchor_tok;
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        if (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
        else vp[tid] = bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * kDf2TopK + j];
            float acc = 0.0f;
            if (Q4) {
                const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
            } else {
                const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                    acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                }
            }
            acc = df2_wave_sum(acc);
            if (lane == 0) sc[j] = unary[i * kDf2TopK + j] + acc;
        }
        __syncthreads();
        if (i == rows - 1) pdl_trigger();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

// Parallel pair-score precomputation: 1 + (rows - 1) * kDf2TopK blocks compute every possible (position, predecessor)
// score row concurrently in one DRAM round-trip instead of 7 serial codebook gather chains. Bitwise identical to select_kernel.
template <bool Q4>
__global__ void select_pair_kernel(const float* hp_, const float* unary_, const int32_t* tok_,
                                   const uint16_t* pred_cb, const uint16_t* succ_cb, int rank,
                                   const int32_t* anchor_tok_, float* pair_sc_) {
    const float* DF2_PDL_RESTRICT hp = hp_;
    const float* DF2_PDL_RESTRICT unary = unary_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    const int32_t* DF2_PDL_RESTRICT anchor_tok = anchor_tok_;
    float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    __shared__ float vp[256];
    const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    pdl_wait();
    const int i = (b == 0) ? 0 : (1 + (b - 1) / kDf2TopK);
    const int prev = (b == 0) ? *anchor_tok : tok[(i - 1) * kDf2TopK + ((b - 1) % kDf2TopK)];
    if (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
    else vp[tid] = bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
    __syncthreads();
    float out_s[2];
    for (int jj = 0; jj < 2; ++jj) {
        const int j = w * 2 + jj;
        const int t = tok[i * kDf2TopK + j];
        float acc = 0.0f;
        if (Q4) {
            const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
        } else {
            const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
            const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
            }
        }
        acc = df2_wave_sum(acc);
        out_s[jj] = unary[i * kDf2TopK + j] + acc;
    }
    pdl_trigger();
    if (lane == 0) {
        pair_sc[b * kDf2TopK + w * 2] = out_s[0];
        pair_sc[b * kDf2TopK + w * 2 + 1] = out_s[1];
    }
}

__global__ void select_walk_kernel(const float* pair_sc_, const int32_t* tok_, int rows, int32_t* out_tok_, float* out_prob_) {
    const float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    pdl_wait();
    if (threadIdx.x == 0) {
        int b = 0;
        for (int i = 0; i < rows; ++i) {
            const float* sc = pair_sc + b * kDf2TopK;
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            b = 1 + i * kDf2TopK + bj;
        }
    }
    __syncwarp();
    pdl_trigger();
}

// Opt-in STRATA_DF2_FORK_2ND=1: zero-GEMM 2nd-branch fork from precomputed pair_sc_ (STACK:0 LOCAL:0).
// Primary chain out_tok[0..rows-1] and out_prob[0..rows-1] are 0-ULP bit-identical to select_walk_kernel;
// additionally selects highest-EV early runner-up at step d in {0, 1} and walks up to 2 conditioned
// continuation tokens directly in pair_sc_ (0 extra GEMMs, 0 extra codebook loads).
__global__ void __launch_bounds__(32)
select_walk_fork_kernel(const float* pair_sc_, const int32_t* tok_, int rows,
                        int32_t* out_tok_, float* out_prob_, int32_t* fork_out_) {
    const float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    int32_t* DF2_PDL_RESTRICT fork_out = fork_out_;
    pdl_wait();
    if (threadIdx.x == 0) {
        int b = 0;
        float p0 = 1.0f;
        int best_d = -1;
        int best_alt_j = -1;
        int32_t best_alt_tok = -1;
        float best_alt_prob = 0.0f;
        float best_ev = 0.0f;
        for (int i = 0; i < rows; ++i) {
            const float* sc = pair_sc + b * kDf2TopK;
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            const int32_t btok = tok[i * kDf2TopK + bj];
            const float p1 = 1.0f / z;
            out_tok[i] = btok;
            out_prob[i] = p1;
            if (i <= 1 && p1 <= 0.88f) {
                int aj = -1;
                float av = -INFINITY;
                for (int j = 0; j < kDf2TopK; ++j) {
                    if (j != bj && tok[i * kDf2TopK + j] != btok && (aj < 0 || sc[j] > av)) {
                        av = sc[j];
                        aj = j;
                    }
                }
                if (aj >= 0 && isfinite(av)) {
                    const float p2 = __expf(av - bv) / z;
                    const float ev = (i == 0 ? 1.0f : p0) * p2;
                    if (p2 >= 0.09f && ev > best_ev) {
                        best_d = i;
                        best_alt_j = aj;
                        best_alt_tok = tok[i * kDf2TopK + aj];
                        best_alt_prob = p2;
                        best_ev = ev;
                    }
                }
            }
            if (i == 0) p0 = p1;
            b = 1 + i * kDf2TopK + bj;
        }
        int32_t next_tok = -1, next2_tok = -1;
        float next_prob = 0.0f, next2_prob = 0.0f;
        if (best_d >= 0 && best_alt_j >= 0 && best_d + 1 < rows) {
            int fb = 1 + best_d * kDf2TopK + best_alt_j;
            const int s1 = best_d + 1;
            const float* sc1 = pair_sc + fb * kDf2TopK;
            int bj1 = 0;
            float bv1 = sc1[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc1[j] > bv1) { bv1 = sc1[j]; bj1 = j; }
            float z1 = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z1 += __expf(sc1[j] - bv1);
            next_tok = tok[s1 * kDf2TopK + bj1];
            next_prob = 1.0f / z1;
            if (best_d + 2 < rows) {
                const int fb2 = 1 + s1 * kDf2TopK + bj1;
                const int s2 = best_d + 2;
                const float* sc2 = pair_sc + fb2 * kDf2TopK;
                int bj2 = 0;
                float bv2 = sc2[0];
                for (int j = 1; j < kDf2TopK; ++j)
                    if (sc2[j] > bv2) { bv2 = sc2[j]; bj2 = j; }
                float z2 = 0.0f;
                for (int j = 0; j < kDf2TopK; ++j) z2 += __expf(sc2[j] - bv2);
                next2_tok = tok[s2 * kDf2TopK + bj2];
                next2_prob = 1.0f / z2;
            }
        }
        int32_t ap_bits = 0, np_bits = 0, n2p_bits = 0;
        memcpy(&ap_bits, &best_alt_prob, sizeof(ap_bits));
        memcpy(&np_bits, &next_prob, sizeof(np_bits));
        memcpy(&n2p_bits, &next2_prob, sizeof(n2p_bits));
        fork_out[0] = best_d;
        fork_out[1] = best_alt_tok;
        fork_out[2] = ap_bits;
        fork_out[3] = next_tok;
        fork_out[4] = np_bits;
        fork_out[5] = next2_tok;
        fork_out[6] = n2p_bits;
    }
    __syncwarp();
    pdl_trigger();
}

// Opt-in STRATA_DF2_WIDE_COMMIT_GRAPH=1: graph-captured ring tag clear inside exec_[0] (1 warp, PDL-safe, STACK:0 LOCAL:0).
__global__ void __launch_bounds__(32)
clear_ring_tags_dev_kernel(int64_t* tag_, int ring_slots, const int32_t* pos0_ptr_, const int32_t* count_ptr_) {
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT pos0_ptr = pos0_ptr_;
    const int32_t* DF2_PDL_RESTRICT count_ptr = count_ptr_;
    pdl_wait();
    const int count = *count_ptr;
    const int pos0 = *pos0_ptr;
    if (count > 0 && pos0 >= 0 && ring_slots > 0) {
        const int n = (count > ring_slots) ? ring_slots : count;
        for (int i = (int) threadIdx.x; i < n; i += 32) {
            const int64_t slot = ((int64_t) pos0 + (int64_t) i) % (int64_t) ring_slots;
            tag[slot] = -1;
        }
    }
    __syncwarp();
    pdl_trigger();
}

// Opt-in STRATA_DF2_WIDE_COMMIT_GRAPH=1: 1-warp PDL bridge between B2 and B3 inside fused exec_b2_b3_ graph
// (replaces 7 eager 132 B cudaMemcpyAsync calls with 1 graph-captured kernel, 0-ULP bit-exact, STACK:0 LOCAL:0).
__global__ void __launch_bounds__(32)
bridge_b2_b3_kernel(int32_t* out_tok_, const float* out_prob_, int32_t* d_meta_, const int32_t* m_meta_, int ndraft) {
    int32_t* out_tok = out_tok_;
    const float* DF2_PDL_RESTRICT out_prob = out_prob_;
    int32_t* DF2_PDL_RESTRICT d_meta = d_meta_;
    const int32_t* DF2_PDL_RESTRICT m_meta = m_meta_;
    pdl_wait();
    const int tid = (int) threadIdx.x;
    if (tid < 7) {
        out_tok[64 + tid] = out_tok[tid];
        const float p = out_prob[tid];
        int32_t pbits = 0;
        memcpy(&pbits, &p, sizeof(pbits));
        out_tok[80 + tid] = pbits;
    }
    if (tid < 8) {
        d_meta[8 + tid] = m_meta[32 + 8 + tid];
    }
    if (tid < 6) {
        d_meta[26 + tid] = m_meta[32 + 26 + tid];
    }
    if (tid == 0) {
        d_meta[17] = m_meta[32 + 17];
        d_meta[18] = m_meta[32 + 18];
        d_meta[20] = 0;
        d_meta[21] = 0;
        const int32_t t0 = out_tok[ndraft - 2];
        const int32_t t1 = out_tok[ndraft - 1];
        d_meta[16] = t0;
        d_meta[24] = t0;
        d_meta[25] = t1;
    }
    __syncwarp();
    pdl_trigger();
}

__global__ void tap_rows_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void tap_gr_kernel(const float* __restrict__ R, int64_t R_stride, const float* __restrict__ bo, int64_t bo_stride,
                              const float* __restrict__ inject, int64_t inj_stride, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float wsum = 0.0f, rs = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float x = inject[(size_t) r * inj_stride + c] / (float) hc;
        wsum += 2.0f / (1.0f + expf(-x));
        rs += R[(size_t) r * R_stride + (size_t) c * n + i];
    }
    out[(size_t) r * out_stride + i] = (rs + bo[(size_t) r * bo_stride + i] * wsum) / (float) hc;
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
bool df2_current_dev(int& dev) {
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool df2_dev_is_sm80_plus(int dev) {
    static strata::core::PerDeviceFlag<> sm80_dev;
    return sm80_dev.get(dev, [](int d) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (strata::cc_major_of(major) < 8) return false;
        cudaFuncAttributes fa{};
        // REVIEW-NV S3: ptxVersion too - a compute_75 PTX JIT-compiled for an sm_80 card reports binaryVersion 80 but holds the (void) stubs
        if (cudaFuncGetAttributes(&fa, attn_part_tc_kernel<false>) != cudaSuccess || fa.binaryVersion < 80 || fa.ptxVersion < 80) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    });
}

bool df2_attn_tc_env_ok() {
    static const bool ok = [] {
        if (const char* e = std::getenv("STRATA_DF2_ATTN_TC"); e && e[0] == '0') return false;
        return true;
    }();
    return ok;
}

bool df2_dev_is_sm120(int dev) {
    if (strata::qwen_defaults_026() || !strata::sm120_series()) return false;
    static strata::core::PerDeviceFlag<> sm120_dev;
    return sm120_dev.get(dev, [](int d) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::is_sm120(maj, mnr) && strata::nv8211_device(d);   // a #8211 part: opt-in, strata/core/nv8211.hpp
    });
}

bool df2_dev_is_sm120_hw(int dev) {
    static strata::core::PerDeviceFlag<> sm120_hw;
    return sm120_hw.get(dev, [](int d) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::is_sm120(maj, mnr);   // strictly sm_120 (RTX 50 / PRO Blackwell); excludes sm_86, sm_89, sm_121
    });
}

bool df2_sm120_gemm_opt_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_SM120_GEMM");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

#ifdef STRATA_Q4_LITE
bool df2_dev_is_sm89_hw(int dev) {
    static strata::core::PerDeviceFlag<> sm89_hw;
    return sm89_hw.get(dev, [](int d) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::cc_of(maj, mnr) == 89;
    });
}

bool df2_sm89_gemm_opt_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_SM89_GEMM");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

bool df2_dev_is_sm75_hw(int dev) {
    static strata::core::PerDeviceFlag<> sm75_hw;
    return sm75_hw.get(dev, [](int d) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::cc_of(maj, mnr) == 75;
    });
}

bool df2_sm75_gemm_opt_on() {
    static const bool on = !strata::qwen_defaults_026();
    return on;
}
#endif

bool df2_attn_split_opt_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_ATTN_SPLIT");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

bool df2_kv_fuse_opt_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_KV_FUSE");
        if (e != nullptr && e[0] != '\0') return e[0] == '1';
        const char* wc = std::getenv("STRATA_DF2_WIDE_COMMIT_GRAPH");
        if (wc != nullptr && wc[0] == '1' && wc[1] == '\0') return true;
        return strata::core::kqp_cuda_active();
    }();
    return on;
}
#endif

}  // namespace

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream) {
    tap_gr_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, R_stride, bo, bo_stride, inject, inj_stride, out,
                                                                                                  out_stride, n_embd, hc);
    check("tap_gr");
}

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group,
              void* stream) {
    const int n = rows * H;
    conv_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, resid, out, rows, H, group);
    check("conv");
}

void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream) {
    rope_table_kernel<<<rows, 64, 0, (cudaStream_t) stream>>>(pos, rows, theta, table);
    check("rope_table");
}

void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream) {
    norm_rope_kernel<<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(in, in_stride, gamma, pos, rope_table, out, slot_mod, heads, eps);
    check("norm_rope");
}

void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream) {
    const int n = rows * cols;
    copy_rows_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(in, out, pos, slot_mod, rows, cols);
    check("copy_rows");
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    df2_attention(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kDf2Kv * kDf2Gqa, kDf2Kv, part, xq, xd, stream, tag, epoch, causal);
}

bool df2_bf16_ring_supported() {
    if (const char* e = std::getenv("STRATA_DF2_BF16_RING"); e && e[0] == '0') return false;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    return df2_attn_tc_env_ok() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev);
#elif defined(__HIP_PLATFORM_AMD__)
    // FP32 KV ring (~2 MiB across 5 layers) fits 100% in gfx1201's 64 MiB L3 cache and avoids BF16 unpack ALU.
    const char* e = std::getenv("STRATA_DF2_BF16_RING");
    return (e && e[0] == '1') && df2_attn_wmma_g12_enabled();
#else
    return false;
#endif
}

int df2_attn_part_chunks(int kv_heads) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_attn_split_opt_on() && df2_bf16_ring_supported() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
        return kv_heads <= 4 ? 65 : 33;
    }
#else
    (void) kv_heads;
#endif
    return kDf2MaxChunks;
}

bool df2_kv_fuse_supported() {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    return df2_kv_fuse_opt_on() && g_gemm_variant == 0 && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev);
#else
    return false;
#endif
}

void df2_record_kv_all(const Df2KvLayerDesc* layers, int n_layers, int heads, const void* xq, const float* xd,
                       const int32_t* pos, const float* table, int slots, int n_in, int ncols, float eps,
                       bool q4, bool ring_bf16, void* stream, int64_t* tag, const int32_t* epoch) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (!df2_current_dev(dev) || !df2_dev_is_sm80_plus(dev))
        throw std::runtime_error("df2_record_kv_all: requires CUDA sm_80+ binary");
    if (n_layers < 1 || heads < 1 || n_in % 512 != 0 || ncols < 1 || ncols > 32)
        throw std::invalid_argument("df2_record_kv_all: unsupported shape");
    const int n_out = heads * HD;
    const int tiles_per_layer = (n_out / 16) * 2;
    const dim3 gemm_grid((unsigned) (n_layers * tiles_per_layer), (unsigned) ((ncols + 7) / 8));
    const dim3 ring_grid((unsigned) ncols, (unsigned) heads, (unsigned) n_layers);
    cudaStream_t st = (cudaStream_t) stream;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    if (q4) {
        launch_pdl(gemm_kv_all_kernel<true>, gemm_grid, dim3(128), 0, st, layers, n_layers, heads, xqp, xd, n_in, ncols);
        check("gemm4_kv_all");
    } else {
        launch_pdl(gemm_kv_all_kernel<false>, gemm_grid, dim3(128), 0, st, layers, n_layers, heads, xqp, xd, n_in, ncols);
        check("gemm8_kv_all");
    }
    if (ring_bf16) {
        launch_pdl(kv_ring_all_kernel<true>, ring_grid, dim3(HD), 0, st, layers, pos, table, slots, heads, eps, tag, epoch);
        check("kv_ring_all_bf16");
    } else {
        launch_pdl(kv_ring_all_kernel<false>, ring_grid, dim3(HD), 0, st, layers, pos, table, slots, heads, eps, tag, epoch);
        check("kv_ring_all");
    }
#else
    (void) layers; (void) n_layers; (void) heads; (void) xq; (void) xd; (void) pos; (void) table;
    (void) slots; (void) n_in; (void) ncols; (void) eps; (void) q4; (void) ring_bf16; (void) stream; (void) tag; (void) epoch;
    throw std::runtime_error("df2_record_kv_all: unsupported on HIP");
#endif
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(__HIP_PLATFORM_AMD__)
    if (g_attn_variant == 0 && df2_attn_wmma_g12_enabled()) {
        attn_part_wmma_gfx12_kernel<false><<<grid, 128, 0, st>>>(q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
        check("attn_part_wmma_gfx12");
    } else if (g_attn_variant == 0 && df2_attn_wmma_enabled()) {
        attn_part_wmma_gfx11_kernel<<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
        check("attn_part_wmma_gfx11");
#if !defined(STRATA_HIP_GFX906) && defined(STRATA_Q4_LITE)
    } else if (g_attn_variant == 0 && df2_attn_f16_enabled()) {
        static bool logged_df2_af16 = false;
        if (!logged_df2_af16) {
            logged_df2_af16 = true;
            std::fprintf(stderr, "strata: dflash2: packed-FP16 Wave32 attention active (STRATA_DF2_ATTN_F16=0 turns it off)\n");
        }
        attn_part_f16_kernel<<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
        check("attn_part_f16");
        launch_pdl(attn_merge_kernel<true>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
        check("attn_merge");
        return;
#endif
    } else
#elif !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_attn_tc_env_ok() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
        launch_pdl(attn_part_tc_kernel<false>, grid, dim3(128), 0, st, q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
        check("attn_part_tc");
        launch_pdl(attn_merge_kernel<true>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
        check("attn_merge");
        return;
    } else
#endif
    {
        attn_part_kernel<<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
        check("attn_part");
    }
    launch_pdl(attn_merge_kernel<false>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge");
}

void df2_attention_bf16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag, const int32_t* epoch, bool causal, int max_chunks) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (!df2_current_dev(dev) || !df2_dev_is_sm80_plus(dev))
        throw std::runtime_error("df2_attention_bf16: requires CUDA sm_80+ binary");
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention_bf16: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    cudaStream_t st = (cudaStream_t) stream;
    if (df2_attn_split_opt_on() && g_attn_variant == 0 && window <= 2048) {
        if (max_chunks >= 65 && kv_heads <= 4) {
            launch_pdl(attn_part_tc_single32_kernel, dim3(groups, 65), dim3(128), 0, st, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
            check("attn_part_tc_single32");
            launch_pdl(attn_merge_fast_kernel<32, 32, 32, 65>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
            check("attn_merge_fast65");
            return;
        }
        if (max_chunks >= 33) {
            launch_pdl(attn_part_tc_split_kernel<32, 32, 64>, dim3(groups, 33), dim3(128), 0, st, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
            check("attn_part_tc_split33");
            launch_pdl(attn_merge_fast_kernel<32, 32, 64, 33>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
            check("attn_merge_fast33");
            return;
        }
    }
    const dim3 grid(groups, kDf2MaxChunks);
    launch_pdl(attn_part_tc_kernel<true>, grid, dim3(128), 0, st, q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
    check("attn_part_tc_bf16");
    launch_pdl(attn_merge_kernel<true>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_bf16");
#elif defined(__HIP_PLATFORM_AMD__)
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention_bf16: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks);
    cudaStream_t st = (cudaStream_t) stream;
    attn_part_wmma_gfx12_kernel<true><<<grid, 128, 0, st>>>(q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
    check("attn_part_wmma_gfx12_bf16");
    launch_pdl(attn_merge_kernel<false>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_bf16");
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) q_heads; (void) kv_heads; (void) part;
    (void) xq; (void) xd; (void) stream; (void) tag; (void) epoch; (void) causal; (void) max_chunks;
    throw std::runtime_error("df2_attention_bf16: unsupported on HIP");
#endif
}

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream, int block_len) {
    if (H > 3 * 1024) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    launch_pdl(conv_rms_quant_kernel, dim3(rows), dim3(1024), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, static_cast<int8_t*>(xq), xd, block_len);
    check("conv_rms_quant");
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    launch_pdl(norm_rope_qk_kernel, dim3(rows, q_heads + k_heads), dim3(HD), 0, (cudaStream_t) stream, q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    launch_pdl(kv_ring_kernel, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring");
}

void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                      int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
#if (!defined(STRATA_USE_HIP) && !defined(__HIPCC__)) || defined(__HIP_PLATFORM_AMD__)
    launch_pdl(kv_ring_bf16_kernel, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring_bf16");
#else
    (void) kin; (void) vin; (void) gk; (void) pos; (void) table; (void) kring; (void) vring;
    (void) slots; (void) rows; (void) heads; (void) eps; (void) stream; (void) tag; (void) epoch;
    throw std::runtime_error("df2_kv_ring_bf16: unsupported on HIP");
#endif
}

void df2_rope_inv(float theta, double* inv, void* stream) {
    rope_inv_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(theta, inv);
    check("rope_inv");
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream) {
    launch_pdl(rope_table_inv_kernel, dim3(rows), dim3(64), 0, (cudaStream_t) stream, pos, rows, inv, table);
    check("rope_table_inv");
}

void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream) {
    if (rows <= 0) return;
    iota_pos_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(pos, pos0, rows);
    check("iota_pos");
}

void df2_gemm_variant(int v) { g_gemm_variant = v; }
void df2_attention_variant(int v) { g_attn_variant = v; }

// The Q4_0 variant by matrix size (rows = all the launch's output rows).  Default 17 (two warps a block, two rows a warp, unroll 2) on non-sm_120 CUDA.
// On sm_120 (RTX 50 / RTX PRO Blackwell, gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): 31 (1w x 1r, unroll 1)
// <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r) (measured bitwise winners across all 16 Qwen4 & Flash-Next shapes on sm_120).  gfx12 (R9700, gfx1201, p620, 8 columns, cold weights, two bench runs): the same shape with unroll 1
// (26) is 25-45% faster on every matrix of 1000 rows and more (gate+up 56 -> 44.5 us, down 39 -> 23.4, qkv 26.8 -> 21.4, o 23.6 -> 14.9, fc 61.5 -> 35.2, kv 15.2 -> 10.0), and one
// warp a row with unroll 1 (31) is 2x faster on the 256 and 640 row matrices (akp / mkp 12.1 -> 6.3 us, selector 11.1 -> 5.2); all bitwise the same results.
static int df2_q4_auto(int rows, int n_in) {
#if defined(STRATA_USE_HIP)
    static strata::core::PerDeviceFlag<> rdna34_dev;   // per card (#4431): RDNA3 (gfx1100..gfx1151) + RDNA4 (gfx12) Wave32 tuning
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) (void) cudaGetLastError();
    const bool rdna34 = rdna34_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName));
    });
    // gfx1200 (RX 9060 XT, 8 columns, cold weights, bench medians): one warp a row (31) up to 3072 rows, 2 warps x 4 rows (42) above; bitwise the same results.
    // Qwen4 (20 runs): down 36.0 -> 28.4 us, fc 58.1 -> 49.1, qkv 15.8 -> 12.6, o 11.4 -> 10.1, gate+up 58.4 -> 51.0.  Flash-Next (10 runs): down 60.4 -> 44.0,
    // fc 103.5 -> 81.6, o 30.1 -> 23.9, kv 13.6 -> 12.2, qkv (6144 rows) 36.7 -> 35.9, gate+up 83.5 -> 80.2.  gfx1201 keeps the table below.
    static strata::core::PerDeviceFlag<> gfx1200_dev;
    if (gfx1200_dev.get(dev, [](int d) {
            cudaDeviceProp p;
            return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1200");
        }))
        return rows <= 3072 ? 31 : 42;
    if (rdna34) return rows <= 640 ? 31 : 26;
    static strata::core::PerDeviceFlag<> rdna2_dev;   // discrete RDNA2: gfx1030 / gfx1031 / gfx1032
    const bool rdna2 = rdna2_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1030") || strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1031") ||
                strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1032"));
    });
    // RX 6700 XT (gfx1031; Qwen4-35B-A3B DFlash2 drafter shapes, 8 columns, weights read from DRAM; every variant bitwise
    // equal): gate+up 12288 x 2048 v50 (v17 90.3 -> 65.0 us), down 2048 x 6144 v51 (67.2 -> 35.9), fc 2048 x 10240 v26
    // (106.5 -> 74.7), matrices of 640 rows or fewer v20 (8.6 -> 6.2), the rest v21 (qkv 29.2 -> 19.6, o 27.9 -> 15.7).
    if (rdna2) return n_in == 2048 && rows >= 8192 ? 50 : n_in == 6144 ? 51 : n_in > 4096 ? 26 : rows <= 640 ? 20 : 21;
#elif !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev)) {
        if (df2_sm120_gemm_opt_on() && df2_dev_is_sm120_hw(dev)) {
            // Opt-in STRATA_DF2_SM120_GEMM=1 (0-ULP bitwise identical to v17, STACK:0 LOCAL:0 on sm_120):
            // <=3072: v31 (down 2048: 10.2 vs 12.3 us), <=6144: v40, >6144: v41 (gate+up 12288: 12.2 vs 14.2/14.3 us).
            return rows <= 3072 ? 31 : rows <= 6144 ? 40 : 41;
        }
#ifdef STRATA_Q4_LITE
        if (df2_sm89_gemm_opt_on() && df2_dev_is_sm89_hw(dev)) {
            static std::atomic<uint64_t> g_df2_sm89_q4_hits{0};
            static const bool reg = [] {
                std::atexit([] {
                    const uint64_t h = g_df2_sm89_q4_hits.load(std::memory_order_relaxed);
                    if (h > 0) std::fprintf(stderr, "strata q4-dispatch: df2_sm89_gemm_q4=%llu\n", (unsigned long long) h);
                });
                return true;
            }();
            (void) reg;
            g_df2_sm89_q4_hits.fetch_add(1, std::memory_order_relaxed);
            // STRATA_DF2_SM89_GEMM=1 (default-ON on sm_89 Ada under STRATA_Q4_LITE; 0-ULP bitwise identical to v17):
            // <=640: v21 (kv/akp/sel -25%..-28%), n_in>=6144: v31 (down/fc -19%..-22%), else: v40 (qkv/o/gate+up -6%..-10%).
            return rows <= 640 ? 21 : n_in >= 6144 ? 31 : 40;
        }
        if (df2_sm75_gemm_opt_on() && df2_dev_is_sm75_hw(dev)) {
            static std::atomic<uint64_t> g_df2_sm75_q4_hits{0};
            static const bool reg = [] {
                std::atexit([] {
                    const uint64_t h = g_df2_sm75_q4_hits.load(std::memory_order_relaxed);
                    if (h > 0) std::fprintf(stderr, "strata q4-dispatch: df2_sm75_gemm_q4=%llu\n", (unsigned long long) h);
                });
                return true;
            }();
            (void) reg;
            g_df2_sm75_q4_hits.fetch_add(1, std::memory_order_relaxed);
            // #12806 (promoted C++ default-ON on sm_75 Turing under STRATA_Q4_LITE; 0-ULP bitwise identical, STACK:0 LOCAL:0):
            // <=640: v29 (kv/akp/sel -19%..-30%), >640: v41 (gate+up/down/fc -19%..-29%, qkv/o within 0.2 us of #1).
            return rows <= 640 ? 29 : 41;
        }
#endif
        if (df2_dev_is_sm120(dev)) {
            // Measured RTX 5090 (sm_120) bitwise winners across all 16 Qwen4 & Flash-Next shapes:
            // <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r).
            return rows <= 3072 ? 31 : rows <= 6144 ? 40 : 45;
        }
    }
#endif
    (void) rows;
    (void) n_in;
    return 17;
}
#ifndef DF2_Q4_AUTO
#define DF2_Q4_AUTO(rows) df2_q4_auto(rows, n_in)   // n_in: the calling df2_gemm's input width
#endif

// The Q8_0 variant by matrix size (rows = all the launch's output rows).  On sm_120 (RTX 50 / RTX PRO Blackwell,
// gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): eliminate the rows >= 15000
// cliff that dropped Qwen4 gate+up (12288 rows) into legacy gemm8_kernel<4>, and use 1w x 1r (v24/v26) across all
// shapes (0 spill on sm_120, bitwise identical).
static int df2_q8_auto(int rows) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev)) {
        if (df2_sm120_gemm_opt_on() && df2_dev_is_sm120_hw(dev)) {
            // Opt-in STRATA_DF2_SM120_GEMM=1 (0-ULP bitwise identical to v1, STACK:0 LOCAL:0 on sm_120):
            // <=3072: v24 (down/qkv/o/akp/sel), >3072: v15 (gate+up 12288: 18.8 vs 21.6/20.4 us).
            return rows <= 3072 ? 24 : 15;
        }
#ifdef STRATA_Q4_LITE
        if (df2_sm89_gemm_opt_on() && df2_dev_is_sm89_hw(dev)) {
            static std::atomic<uint64_t> g_df2_sm89_q8_hits{0};
            static const bool reg = [] {
                std::atexit([] {
                    const uint64_t h = g_df2_sm89_q8_hits.load(std::memory_order_relaxed);
                    if (h > 0) std::fprintf(stderr, "strata q4-dispatch: df2_sm89_gemm_q8=%llu\n", (unsigned long long) h);
                });
                return true;
            }();
            (void) reg;
            g_df2_sm89_q8_hits.fetch_add(1, std::memory_order_relaxed);
            // STRATA_DF2_SM89_GEMM=1 (default-ON on sm_89 Ada under STRATA_Q4_LITE; 0-ULP bitwise identical to default):
            // <=3072: v11 (kv/akp/down/qkv/o/fc -3%..-15%), >3072: v20 (gate+up 12288: 29.2 vs 31.1 us, 916 GB/s).
            return rows <= 3072 ? 11 : 20;
        }
        if (df2_sm75_gemm_opt_on() && df2_dev_is_sm75_hw(dev)) {
            static std::atomic<uint64_t> g_df2_sm75_q8_hits{0};
            static const bool reg = [] {
                std::atexit([] {
                    const uint64_t h = g_df2_sm75_q8_hits.load(std::memory_order_relaxed);
                    if (h > 0) std::fprintf(stderr, "strata q4-dispatch: df2_sm75_gemm_q8=%llu\n", (unsigned long long) h);
                });
                return true;
            }();
            (void) reg;
            g_df2_sm75_q8_hits.fetch_add(1, std::memory_order_relaxed);
            // #12806 (promoted C++ default-ON on sm_75 Turing under STRATA_Q4_LITE; 0-ULP bitwise identical, STACK:0 LOCAL:0):
            // <=1024: v20 (kv/akp/sel #1), >1024: v24 (down/fc -49%..-50%, o -22%, qkv -15%, gate+up -10%).
            return rows <= 1024 ? 20 : 24;
        }
#endif
        if (df2_dev_is_sm120(dev)) {
            // Measured RTX 5090 (sm_120) bitwise winners across all 16 Qwen4 & Flash-Next shapes:
            // <=3072: v24 (1w x 1r u2, 0 spill), >3072: v26 (1w x 1r u8, 0 spill; eliminates 12288-row cliff).
            return rows <= 3072 ? 24 : 26;
        }
    }
#endif
    return rows <= 1024  ? 20
         : rows <= 3072  ? 13
         : rows >= 15000 ? 10
                         : (rows % 32 == 0 ? 1 : 2);
}
template<int Columns>
__global__ void __launch_bounds__(128) gemm_rows_kernel_slots(Df2Segs weights, Df2Slots slots, int width, int columns) {
    const int warp = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int group = warp / 4 * 8;
    const int sub = warp % 4 * 2;
    const auto segment = df2_pick(weights, group);
    const int matrix = int(weights.n > 1 && group >= weights.s[1].row0) + int(weights.n > 2 && group >= weights.s[2].row0);
    const int base = group - segment.row0;
    const int blocks = width / 32;
    const int4* codes = reinterpret_cast<const int4*>(segment.q + base * width) + lane + sub * 32;
    const __half* scales = segment.d + base * blocks + lane / 2 + sub * 16;
    float accum[3][2][Columns] = {};
#pragma unroll 2
    for (int step = 0; step < width / 512; ++step) {
        int4 weight[2];
        float scale[2];
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            weight[row] = codes[step * 256 + row * 32];
            scale[row] = __half2float(scales[step * 128 + row * 16]);
        }
#pragma unroll
        for (int slot = 0; slot < 3; ++slot) {
#pragma unroll
            for (int col = 0; col < Columns; ++col) {
                const int4 activation = reinterpret_cast<const int4*>(slots.codes[slot])[col * (width / 16) + step * 32 + lane];
                const float factor = slots.scales[slot][col * blocks + step * 16 + lane / 2];
#pragma unroll
                for (int row = 0; row < 2; ++row) {
                    int dot = STRATA_DP4A(weight[row].x, activation.x, 0);
                    dot = STRATA_DP4A(weight[row].y, activation.y, dot);
                    dot = STRATA_DP4A(weight[row].z, activation.z, dot);
                    dot = STRATA_DP4A(weight[row].w, activation.w, dot);
                    accum[slot][row][col] = fmaf(scale[row] * factor, float(dot), accum[slot][row][col]);
                }
            }
        }
    }
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        float* target = matrix == 0 ? slots.output[slot][0] : matrix == 1 ? slots.output[slot][1] : slots.output[slot][2];
#pragma unroll
        for (int col = 0; col < Columns; ++col) {
            float pair[2] = {accum[slot][0][col], accum[slot][1][col]};
            const float sum = s26ts::tsum<2>(pair, lane);
            const int row = s26ts::tsum_token<2>(lane);
            if (col < columns && lane == s26ts::tsum_lane<2>(row))
                target[col * segment.n_out + base + sub + row] = sum;
        }
    }
}

void df2_slot_gemm(const Df2Mat* mats, int count, Df2Slots slots, int width, int columns, void* stream) {
    Df2Segs weights{};
    weights.n = count;
    int rows = 0;
    for (int index = 0; index < count; ++index) {
        const auto* codes = static_cast<const int8_t*>(mats[index].w);
        weights.s[index] = {codes, reinterpret_cast<const __half*>(codes + mats[index].n_out * width), nullptr, mats[index].n_out, rows};
        rows += mats[index].n_out;
    }
    if (columns == 3)
        gemm_rows_kernel_slots<3><<<rows / 8, 128, 0, (cudaStream_t)stream>>>(weights, slots, width, columns);
    else if (columns == 2)
        gemm_rows_kernel_slots<2><<<rows / 8, 128, 0, (cudaStream_t)stream>>>(weights, slots, width, columns);
    else throw std::invalid_argument("df2_slot_gemm shape");
    check("df2_slot_gemm");
}

void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc) {
    if (n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1) throw std::invalid_argument("df2_gemm: unsupported shape");
    Df2Segs segs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
        if (mats[i].q4 != mats[0].q4) throw std::invalid_argument("df2_gemm: one launch, one weight format");
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * n_in / (mats[i].q4 ? 2 : 1)), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t st = (cudaStream_t) stream;
    if (ncols > 8) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        int dev = 0;
        if (g_gemm_variant == 0 && (rows & 15) == 0 && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
            const dim3 grid((unsigned) (rows / 16), (unsigned) ((ncols + 63) / 64));
            if (mats[0].q4) {
                gemm_batch_tc_kernel<true><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm4_batch_tc");
            } else {
                gemm_batch_tc_kernel<false><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm8_batch_tc");
            }
            return;
        }
#endif
#if defined(__HIP_PLATFORM_AMD__)
        if (g_gemm_variant == 0 && (rows & 15) == 0 &&
            strata::core::r9700_q4_draft_part("STRATA_R9700_Q4_DF2_GEMM_WMMA", true) && df2_attn_wmma_g12_enabled()) {
            if (ncols <= 16) {
                if (mats[0].q4) {
                    gemm_tc_gfx12_kernel<true, 16><<<dim3((unsigned) (rows / 16), 1u), 128, 0, st>>>(
                        segs, xqp, xd, n_in, ncols);
                    check("gemm4_tc_gfx12_c16");
                } else {
                    gemm_tc_gfx12_kernel<false, 16><<<dim3((unsigned) (rows / 16), 1u), 128, 0, st>>>(
                        segs, xqp, xd, n_in, ncols);
                    check("gemm8_tc_gfx12_c16");
                }
            } else {
                const dim3 grid((unsigned) (rows / 16), (unsigned) ((ncols + 31) / 32));
                if (mats[0].q4) {
                    gemm_tc_gfx12_kernel<true, 32><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                    check("gemm4_tc_gfx12_c32");
                } else {
                    gemm_tc_gfx12_kernel<false, 32><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                    check("gemm8_tc_gfx12_c32");
                }
            }
            return;
        }
#endif
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = (ncols - c0 < 8) ? (ncols - c0) : 8;
            Df2Mat sub[3];
            for (int i = 0; i < n; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out;
            }
            df2_gemm(sub, n, xqp + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, stream, prefer_tc);
        }
        return;
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    static const bool tc_gemm_env = [] {
        const char* e = std::getenv("STRATA_DF2_GEMM_TC");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (g_gemm_variant == 0 && (rows & 15) == 0 && (prefer_tc || (tc_gemm_env && ncols >= 2 && rows >= 1024))) {
        int dev = 0;
        if (df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
            if (mats[0].q4) {
                launch_pdl(gemm_tc_kernel<true>, dim3(rows / 16), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm4_tc");
            } else {
                launch_pdl(gemm_tc_kernel<false>, dim3(rows / 16), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm8_tc");
            }
            return;
        }
    }
#else
    (void) prefer_tc;
#endif
    if (mats[0].q4) {   // the Q4_0 pack: 4 warps a block when the rows allow, else 2; the rows-a-warp variants (bitwise the same results) by matrix size
        static const int tune4 = [] { const char* e = std::getenv("STRATA_DF2_GEMM4"); return e ? std::atoi(e) : 0; }();   // 0: the table; 1: 8 rows a warp as before; 10 and up: that variant for every matrix (bench / A/B)
        int v4 = g_gemm_variant != 0 ? g_gemm_variant : tune4 >= 10 ? tune4 : tune4 != 0 ? 1 : DF2_Q4_AUTO(rows);
#if defined(__HIP_PLATFORM_AMD__)
        if (g_gemm_variant == 0 && tune4 == 0 && df2_attn_wmma_g12_enabled() && (rows % 16) == 0 &&
            strata::core::r9700_q4_draft_part("STRATA_R9700_Q4_DF2_GEMM_WMMA_C8", false)) {
            gemm_tc_gfx12_kernel<true, 8><<<dim3((unsigned) (rows / 16), 1u), 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
            check("gemm4_tc_gfx12_c8");
            return;
        }
        if (g_gemm_variant == 0 && tune4 == 0 && df2_attn_wmma_g12_enabled() && (rows % 4) == 0) {
            // Measured fastest Q4_0 variant on gfx1201 (W=2, R=2, UNR=1: 0 VGPR spills, 1.476ms un-graphed / ~1.0ms graphed).
            v4 = 26;
        }
#endif
#define DF2_ROWS4_CASE(V, W, R, U) case V: launch_pdl(gemm4_rows_kernel<W, R, U>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
#if STRATA_DF2_G4X
        // 50 = gemm4_lds_pf_kernel<8, 1, 4> on 120 blocks (n_in 2048 only), 51 = gemm4_lds_kernel<8, 2, 4> on 80 blocks;
        // both hold the activations in LDS (8 x n_in codes + 8 x n_in / 32 scales = 9 x n_in bytes, at most 64 KiB)
        if ((v4 == 50 && n_in == 2048) || (v4 == 51 && n_in % 512 == 0 && (size_t) 9 * n_in <= 65536)) {
            const size_t lds = (size_t) 8 * n_in + (size_t) 8 * (n_in / 32) * 4;
            if (v4 == 50) gemm4_lds_pf_kernel<8, 1, 4><<<120, 256, lds, st>>>(segs, xqp, xd, ncols, rows);
            else gemm4_lds_kernel<8, 2, 4><<<80, 256, lds, st>>>(segs, xqp, xd, n_in, ncols, rows / 8 * 4);
            check("gemm4_lds");
            return;
        }
#endif
        if (v4 == 50 || v4 == 51) v4 = n_in > 4096 ? 26 : 21;   // a shape they do not fit, or a CUDA build: the same results
        switch (v4) {
            DF2_ROWS4_CASE(10, 4, 4, 2)
            DF2_ROWS4_CASE(11, 4, 2, 2)
            DF2_ROWS4_CASE(12, 4, 1, 2)
            DF2_ROWS4_CASE(13, 8, 2, 2)
            DF2_ROWS4_CASE(14, 8, 1, 2)
            DF2_ROWS4_CASE(15, 4, 2, 4)
            DF2_ROWS4_CASE(16, 4, 1, 4)
            DF2_ROWS4_CASE(17, 2, 2, 2)
            DF2_ROWS4_CASE(18, 8, 1, 4)
            DF2_ROWS4_CASE(19, 4, 4, 4)
            DF2_ROWS4_CASE(20, 4, 1, 8)
            DF2_ROWS4_CASE(21, 8, 1, 8)
            DF2_ROWS4_CASE(22, 8, 2, 4)
            DF2_ROWS4_CASE(23, 2, 1, 4)
            DF2_ROWS4_CASE(24, 1, 2, 2)
            DF2_ROWS4_CASE(25, 1, 4, 2)
            DF2_ROWS4_CASE(26, 2, 2, 1)
            DF2_ROWS4_CASE(27, 2, 4, 2)
            DF2_ROWS4_CASE(28, 1, 1, 2)
            DF2_ROWS4_CASE(29, 1, 2, 4)
            DF2_ROWS4_CASE(30, 2, 2, 4)
            DF2_ROWS4_CASE(31, 1, 1, 1)
            DF2_ROWS4_CASE(32, 1, 1, 4)
            DF2_ROWS4_CASE(33, 1, 1, 8)
            DF2_ROWS4_CASE(34, 2, 1, 2)
            DF2_ROWS4_CASE(35, 4, 1, 2)
            DF2_ROWS4_CASE(36, 4, 2, 1)
            DF2_ROWS4_CASE(37, 8, 2, 1)
            DF2_ROWS4_CASE(38, 2, 1, 1)
            DF2_ROWS4_CASE(39, 4, 1, 1)
            DF2_ROWS4_CASE(40, 1, 2, 1)
            DF2_ROWS4_CASE(41, 1, 4, 1)
            DF2_ROWS4_CASE(42, 2, 4, 1)
            DF2_ROWS4_CASE(43, 4, 4, 1)
            DF2_ROWS4_CASE(44, 8, 1, 1)
            DF2_ROWS4_CASE(45, 1, 8, 1)
            case 2: launch_pdl(gemm4_kernel<2>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
            default: if (rows % 32 == 0) launch_pdl(gemm4_kernel<4>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                     else launch_pdl(gemm4_kernel<2>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols);
                     break;
        }
        check("gemm4");
        return;
    }
    static const int tune = [] { const char* e = std::getenv("STRATA_DF2_GEMM"); return e ? std::atoi(e) : 1; }();   // 1 (default): auto table by matrix size, bitwise the same results; 0: legacy 8 rows a warp (gemm8_kernel); 2..26: force that variant for every matrix
    const int variant = g_gemm_variant != 0       ? g_gemm_variant
                        : tune == 0               ? (rows % 32 == 0 ? 1 : 2)
                        : tune >= 2 && tune <= 26 ? tune
                                                  : df2_q8_auto(rows);
#define DF2_ROWS_CASE(V, W, R, U) case V: launch_pdl(gemm_rows_kernel<W, R, U>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
    switch (variant) {
        DF2_ROWS_CASE(10, 4, 4, 2)
        DF2_ROWS_CASE(11, 4, 2, 2)
        DF2_ROWS_CASE(12, 4, 1, 2)
        DF2_ROWS_CASE(13, 8, 2, 2)
        DF2_ROWS_CASE(14, 8, 1, 2)
        DF2_ROWS_CASE(15, 4, 2, 4)
        DF2_ROWS_CASE(16, 4, 1, 4)
        DF2_ROWS_CASE(17, 2, 2, 2)
        DF2_ROWS_CASE(18, 8, 1, 4)
        DF2_ROWS_CASE(19, 4, 4, 4)
        DF2_ROWS_CASE(20, 4, 1, 8)
        DF2_ROWS_CASE(21, 8, 1, 8)
        DF2_ROWS_CASE(22, 8, 2, 4)
        DF2_ROWS_CASE(23, 2, 1, 4)
        DF2_ROWS_CASE(24, 1, 1, 2)
        DF2_ROWS_CASE(25, 1, 1, 4)
        DF2_ROWS_CASE(26, 1, 1, 8)
        case 3: launch_pdl(gemm8_kernel<2, false>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 4: launch_pdl(gemm8_kernel<1, true, 2>, dim3(rows / 8), dim3(32), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 5: launch_pdl(gemm8_kernel<2, true, 1>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 6: launch_pdl(gemm8_kernel<2, true, 4>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 7: launch_pdl(gemm8_kernel<4, true, 4>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 8: launch_pdl(gemm8_kernel<8, true, 2>, dim3(rows / 64), dim3(256), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 9: launch_pdl(gemm8_kernel<4, false>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 2: launch_pdl(gemm8_kernel<2, true>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;   // 16 rows a block: every n_out is a multiple of 16
        default: launch_pdl(gemm8_kernel<4, true>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
    }
    check("gemm8");
}

void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    q4_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs),
                                                                                         static_cast<__half*>(dpl), n_in, count);
    check("q4_tile");
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    launch_pdl(quant_rows_kernel, dim3((K / 32 + 7) / 8, ncols), dim3(256), 0, (cudaStream_t) stream, x, K, static_cast<int8_t*>(xq), xd);
    check("quant_rows");
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    launch_pdl(rms_quant_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream, h, gamma, xn, N, eps, static_cast<int8_t*>(xq), xd);
    check("rms_quant");
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream, int block_len) {
    launch_pdl(conv_quant_kernel, dim3((H / 32 + 7) / 8, rows), dim3(256), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, H, group, static_cast<int8_t*>(xq), xd, block_len);
    check("conv_quant");
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    launch_pdl(swiglu_quant_kernel, dim3((I / 32 + 7) / 8, rows), dim3(256), 0, (cudaStream_t) stream, gate, up, I, static_cast<int8_t*>(xq), xd);
    check("swiglu_quant");
}

void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    q8_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<int8_t*>(qs),
                                                                                      static_cast<__half*>(dpl), n_in, count);
    check("q8_tile");
}

#if defined(STRATA_Q4_LITE)
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream, int ld) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    const int stride = ld > 0 ? ld : n;
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    launch_pdl(topk_part_kernel, dim3(rows, kDf2TopBlocks), dim3(256), 0, (cudaStream_t) stream, logits, n, stride, cval, cidx);
    check("topk_part");
    launch_pdl(topk_merge_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream, cval, cidx, idx_map, val, tok);
    check("topk_merge");
}
#else
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    launch_pdl(topk_part_kernel, dim3(rows, kDf2TopBlocks), dim3(256), 0, (cudaStream_t) stream, logits, n, cval, cidx);
    check("topk_part");
    launch_pdl(topk_merge_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream, cval, cidx, idx_map, val, tok);
    check("topk_merge");
}
#endif

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4) {
    df2_select(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, stream, cb_q4, nullptr);
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    cudaStream_t st = (cudaStream_t) stream;
    if (pair_scratch != nullptr && rows > 1) {
        const int nblocks = 1 + (rows - 1) * kDf2TopK;
        if (cb_q4) launch_pdl(select_pair_kernel<true>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        else launch_pdl(select_pair_kernel<false>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        check("select_pair");
        launch_pdl(select_walk_kernel, dim3(1), dim3(32), 0, st, pair_scratch, tok, rows, out_tok, out_prob);
        check("select_walk");
        return;
    }
    if (cb_q4) launch_pdl(select_kernel<true>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    else launch_pdl(select_kernel<false>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    check("select");
}

void df2_select_fork(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                     const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch, int32_t* fork_out) {
    if (rank != 256) throw std::invalid_argument("df2_select_fork: the selector rank must be 256");
    cudaStream_t st = (cudaStream_t) stream;
    if (pair_scratch != nullptr && fork_out != nullptr && rows > 1) {
        const int nblocks = 1 + (rows - 1) * kDf2TopK;
        if (cb_q4) launch_pdl(select_pair_kernel<true>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        else launch_pdl(select_pair_kernel<false>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        check("select_pair");
        launch_pdl(select_walk_fork_kernel, dim3(1), dim3(32), 0, st, pair_scratch, tok, rows, out_tok, out_prob, fork_out);
        check("select_walk_fork");
        return;
    }
    df2_select(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, stream, cb_q4, pair_scratch);
}

void df2_clear_ring_tags_dev(int64_t* tag, int ring_slots, const int32_t* pos0_ptr, const int32_t* count_ptr, void* stream) {
    if (tag == nullptr || pos0_ptr == nullptr || count_ptr == nullptr || ring_slots <= 0) return;
    launch_pdl(clear_ring_tags_dev_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream, tag, ring_slots, pos0_ptr, count_ptr);
    check("clear_ring_tags_dev");
}

void df2_bridge_b2_b3(int32_t* out_tok, const float* out_prob, int32_t* d_meta, const int32_t* m_meta, int ndraft, void* stream) {
    if (out_tok == nullptr || out_prob == nullptr || d_meta == nullptr || m_meta == nullptr || ndraft < 2)
        throw std::invalid_argument("df2_bridge_b2_b3: invalid arguments");
    launch_pdl(bridge_b2_b3_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream, out_tok, out_prob, d_meta, m_meta, ndraft);
    check("bridge_b2_b3");
}

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    tap_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, out, out_stride, n_embd, hc);
    check("tap_rows");
}


// ============================================================================
// R9700 Bayes-Optimal T <= 16 DFlash2 Tree Selector (rows in [1, 14], budget <= 16)
// Provably maximizes E[C] = 1 + sum_{u=1..N-1} reach(u) across arbitrary 1-block (wide)
// or 2-block chained (deep + forked) DFlash2 candidate sets!
// ============================================================================
namespace {
constexpr int kDf2Tree16MaxN = 32;
constexpr int kDf2Tree16Frontier = 192;

__device__ __forceinline__ float df2_t16_bf16(uint16_t u) {
    return __uint_as_float((uint32_t) u << 16);
}
__device__ __forceinline__ float df2_t16_q4_at(const uint8_t* row, int i) {
    const int b = i >> 5;
    const int j = i & 31;
    const uint8_t* blk = row + (size_t) b * 18;
    const uint16_t d16 = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = __half2float(__ushort_as_half(d16));
    const uint8_t byte = blk[2 + (j & 15)];
    const int q = (j < 16) ? (int) (byte & 0x0f) : (int) (byte >> 4);
    return (float) (q - 8) * d;
}
__device__ __forceinline__ float df2_t16_wsum32(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template <bool Q4>
__global__ void __launch_bounds__(256) df2_select_tree16_kernel(
    const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
    const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows, int max_nodes,
    const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, int32_t* __restrict__ out_parent,
    int32_t* __restrict__ out_depth, uint32_t* __restrict__ out_anc, float* __restrict__ out_reach,
    const float* __restrict__ log_z_tail) {
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ float sprob[kDf2TopK];
    __shared__ int32_t t_tok[kDf2Tree16MaxN];
    __shared__ int32_t t_par[kDf2Tree16MaxN];
    __shared__ int32_t t_dep[kDf2Tree16MaxN];
    __shared__ uint32_t t_anc[kDf2Tree16MaxN];
    __shared__ float t_reach[kDf2Tree16MaxN];

    __shared__ int32_t f_par[kDf2Tree16Frontier];
    __shared__ int32_t f_dep[kDf2Tree16Frontier];
    __shared__ int32_t f_tok[kDf2Tree16Frontier];
    __shared__ int32_t f_j[kDf2Tree16Frontier];
    __shared__ float f_reach[kDf2Tree16Frontier];
    __shared__ int f_n;
    __shared__ int cur_prev;
    __shared__ int cur_depth;

    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int budget = (max_nodes < 2) ? 2 : (max_nodes > kDf2Tree16MaxN ? kDf2Tree16MaxN : max_nodes);

    if (tid == 0) {
        t_tok[0] = *anchor_tok;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_anc[0] = 0u;
        t_reach[0] = 1.0f;
        f_n = 0;
        cur_prev = t_tok[0];
        cur_depth = 0;
    }
    __syncthreads();

    for (int u = 0; u < budget; ++u) {
        if (u > 0) {
            if (w == 0) {
                const int fn_cur = f_n;
                if (fn_cur <= 0) {
                    if (lane == 0) {
                        t_tok[u] = t_tok[0];
                        t_par[u] = 0;
                        t_dep[u] = 1;
                        t_anc[u] = 1u;
                        t_reach[u] = 0.0f;
                        cur_depth = rows;
                    }
                } else {
                    int bi = -1;
                    float br = -1.0f;
                    int bdep = 1000000;
                    int bj = 1000000;
                    for (int i = lane; i < fn_cur; i += 32) {
                        const float ri = f_reach[i];
                        const int di = f_dep[i];
                        const int ji = f_j[i];
                        const bool better = (bi < 0) || (ri > br) ||
                                            (ri == br && (di < bdep || (di == bdep && ji < bj)));
                        if (better) { bi = i; br = ri; bdep = di; bj = ji; }
                    }
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                        const float orr = __shfl_xor_sync(0xffffffffu, br, off);
                        const int od = __shfl_xor_sync(0xffffffffu, bdep, off);
                        const int oj = __shfl_xor_sync(0xffffffffu, bj, off);
                        const bool better = (oi >= 0) && ((bi < 0) || (orr > br) ||
                                            (orr == br && (od < bdep || (od == bdep && oj < bj))));
                        if (better) { bi = oi; br = orr; bdep = od; bj = oj; }
                    }
                    if (lane == 0) {
                        const int p = f_par[bi];
                        t_tok[u] = f_tok[bi];
                        t_par[u] = p;
                        t_dep[u] = f_dep[bi];
                        t_anc[u] = t_anc[p] | (1u << p);
                        t_reach[u] = f_reach[bi];
                        const int new_fn = fn_cur - 1;
                        f_n = new_fn;
                        if (bi < new_fn) {
                            f_par[bi] = f_par[new_fn];
                            f_dep[bi] = f_dep[new_fn];
                            f_tok[bi] = f_tok[new_fn];
                            f_j[bi] = f_j[new_fn];
                            f_reach[bi] = f_reach[new_fn];
                        }
                        cur_prev = t_tok[u];
                        cur_depth = t_dep[u];
                    }
                }
            }
            __syncthreads();
        }

        if (u + 1 < budget && cur_depth < rows) {
            const int d = cur_depth;
            const int prev = cur_prev;
            if constexpr (Q4) {
                vp[tid] = df2_t16_q4_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) *
                          hp[(size_t) d * rank + tid];
            } else {
                vp[tid] = df2_t16_bf16(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) d * rank + tid];
            }
            __syncthreads();
            for (int j = w * 2; j < w * 2 + 2; ++j) {
                const int t = tok[d * kDf2TopK + j];
                float acc = 0.0f;
                if constexpr (Q4) {
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(df2_t16_q4_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
                } else {
                    const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                    const uint32_t u4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc = fmaf(__uint_as_float(u4[e] << 16), vp[lane * 8 + e * 2], acc);
                        acc = fmaf(__uint_as_float(u4[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                    }
                }
                acc = df2_t16_wsum32(acc);
                if (lane == 0) sc[j] = fmaf(0.75f, acc, unary[d * kDf2TopK + j]);
            }
            __syncthreads();

            if (tid == 0) {
                float p_in_top = 1.0f;
                if (log_z_tail != nullptr) {
                    float umax = unary[d * kDf2TopK];
                    for (int j = 1; j < kDf2TopK; ++j)
                        if (unary[d * kDf2TopK + j] > umax) umax = unary[d * kDf2TopK + j];
                    const float lzt = log_z_tail[d];
                    const float um = (lzt > umax) ? lzt : umax;
                    float z_top = 0.0f;
                    for (int j = 0; j < kDf2TopK; ++j) z_top += __expf(unary[d * kDf2TopK + j] - um);
                    const float denom = z_top + __expf(lzt - um);
                    p_in_top = denom > 0.0f ? (z_top / denom) : 0.0f;
                }
                float smax = sc[0];
                for (int j = 1; j < kDf2TopK; ++j) if (sc[j] > smax) smax = sc[j];
                float z = 0.0f;
                for (int j = 0; j < kDf2TopK; ++j) { sprob[j] = __expf(sc[j] - smax); z += sprob[j]; }
                const float inv_z = z > 0.0f ? (p_in_top / z) : 0.0f;
                uint32_t used_mask = 0u;
                const int k_push = (budget - 1 - u < 4) ? (budget - 1 - u) : 4;
                for (int k = 0; k < k_push && f_n < kDf2Tree16Frontier; ++k) {
                    int bj = -1;
                    float bv = -1e30f;
                    for (int j = 0; j < kDf2TopK; ++j) {
                        if ((used_mask >> j) & 1u) continue;
                        if (bj < 0 || sc[j] > bv) { bv = sc[j]; bj = j; }
                    }
                    if (bj < 0) break;
                    used_mask |= (1u << bj);
                    f_par[f_n] = u;
                    f_dep[f_n] = d + 1;
                    f_tok[f_n] = tok[d * kDf2TopK + bj];
                    f_j[f_n] = bj;
                    f_reach[f_n] = t_reach[u] * (sprob[bj] * inv_z);
                    ++f_n;
                }
            }
            __syncthreads();
        }
    }

    if (tid < budget) {
        out_tok[tid] = t_tok[tid];
        out_parent[tid] = t_par[tid];
        out_depth[tid] = t_dep[tid];
        out_anc[tid] = t_anc[tid];
        out_reach[tid] = t_reach[tid];
    }
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_RTX30_CUDA)
// Multi-CTA calibrated probability lattice builder for Tree-16 selection (rank == 256, rows in [1, 14]).
// Grid: dim3(rows), Block: 512 threads (16 warps).
// Output layout: row 0 -> prob_lattice[0..15]; row r >= 1 -> prob_lattice[(r * 16 + p) * 16 + c].
template <bool Q4>
__device__ __forceinline__ float df2_cal_dot8(const float* vp_reg, const void* succ_row, int lane) {
    float acc = 0.0f;
    if constexpr (Q4) {
        const float* sf = static_cast<const float*>(succ_row) + lane * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc = fmaf(sf[e], vp_reg[e], acc);
    } else {
        const uint16_t* sb = static_cast<const uint16_t*>(succ_row) + lane * 8;
        const uint4 raw = *reinterpret_cast<const uint4*>(sb);
        const uint32_t u4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc = fmaf(__uint_as_float(u4[e] << 16), vp_reg[e * 2], acc);
            acc = fmaf(__uint_as_float(u4[e] & 0xffff0000u), vp_reg[e * 2 + 1], acc);
        }
    }
    return df2_t16_wsum32(acc);
}

template <bool Q4>
__global__ void __launch_bounds__(512, 1) df2_build_prob_lattice_kernel(
    const float* __restrict__ hp,
    const float* __restrict__ unary,
    const int32_t* __restrict__ tok,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    int rank,
    const int32_t* __restrict__ anchor_tok,
    float tau, float beta0, float beta_deep,
    float* __restrict__ prob_lattice,
    const float* __restrict__ log_z_tail) {
    __shared__ float s_hp[256];
    __shared__ float s_vp[256];
    __shared__ float s_unary[16];
    __shared__ int32_t s_tok_cur[16];
    __shared__ int32_t s_tok_prev[16];
    __shared__ uint8_t s_real_cur[16];
    __shared__ uint8_t s_real_prev[16];
    __shared__ float s_sc[16][16];
    __shared__ float s_p_in_top;
    // Storage sized exactly for the specialization: 8 KiB for BF16, 16 KiB for Q4_0.
    __align__(16) __shared__ typename std::conditional<Q4, float, uint16_t>::type s_succ[16][256];

    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_tau = 1.0f / fmaxf(0.1f, fminf(10.0f, tau));
    const float beta = (r == 0) ? beta0 : beta_deep;

    if (tid < rank) s_hp[tid] = hp[(size_t) r * rank + tid];
    if (tid < 16) {
        const int32_t id = tok[(size_t) r * kDf2TopK + tid];
        const float u = unary[(size_t) r * kDf2TopK + tid];
        const bool ok = (id >= 0) && isfinite(u);
        s_tok_cur[tid] = ok ? id : 0;
        s_unary[tid] = ok ? u : -INFINITY;
        s_real_cur[tid] = ok ? 1u : 0u;
    } else if (r >= 1 && tid < 32) {
        const int p = tid - 16;
        const int32_t id = tok[(size_t) (r - 1) * kDf2TopK + p];
        const float u = unary[(size_t) (r - 1) * kDf2TopK + p];
        const bool ok = (id >= 0) && isfinite(u);
        s_tok_prev[p] = ok ? id : 0;
        s_real_prev[p] = ok ? 1u : 0u;
    }
    __syncthreads();

    if (tid == 0) {
        float pit = 1.0f;
        if (log_z_tail != nullptr) {
            bool any_v = false;
            float umax = -INFINITY;
            for (int j = 0; j < 16; ++j) {
                if (s_real_cur[j] != 0u) {
                    if (!any_v || s_unary[j] > umax) umax = s_unary[j];
                    any_v = true;
                }
            }
            if (any_v) {
                const float lzt = log_z_tail[r];
                const float um = (lzt > umax) ? lzt : umax;
                float z_top = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    if (s_real_cur[j] != 0u) z_top += expf(s_unary[j] - um);
                }
                const float denom = z_top + expf(lzt - um);
                pit = (denom > 0.0f) ? (z_top / denom) : 0.0f;
            } else {
                pit = 0.0f;
            }
        }
        s_p_in_top = pit;
    }

    const bool bf16_aligned = !Q4 &&
                              ((reinterpret_cast<uintptr_t>(pred_cb) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(succ_cb) & 15u) == 0u);

    // Cooperatively stage all 16 successor rows into shared memory once per CTA.
    if constexpr (Q4) {
        const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) s_tok_cur[warp] * (rank / 32 * 18);
        if (s_real_cur[warp] != 0u) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_succ[warp][lane * 8 + e] = df2_t16_q4_at(row, lane * 8 + e);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_succ[warp][lane * 8 + e] = 0.0f;
        }
    } else {
        if (s_real_cur[warp] != 0u) {
            const uint16_t* row = succ_cb + (size_t) s_tok_cur[warp] * rank + lane * 8;
            if (bf16_aligned) {
                *reinterpret_cast<uint4*>(&s_succ[warp][lane * 8]) = *reinterpret_cast<const uint4*>(row);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) s_succ[warp][lane * 8 + e] = row[e];
            }
        } else {
            *reinterpret_cast<uint4*>(&s_succ[warp][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    if (r == 0) {
        int32_t anc = *anchor_tok;
        if (anc < 0) anc = 0;
        if (tid < rank) {
            if constexpr (Q4) {
                const uint8_t* prow = reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) anc * (rank / 32 * 18);
                s_vp[tid] = df2_t16_q4_at(prow, tid) * s_hp[tid];
            } else {
                s_vp[tid] = df2_t16_bf16(pred_cb[(size_t) anc * rank + tid]) * s_hp[tid];
            }
        }
        __syncthreads();
        float vp_reg[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) vp_reg[e] = s_vp[lane * 8 + e];
        const float dot = df2_cal_dot8<Q4>(vp_reg, &s_succ[warp][0], lane);
        if (lane == 0) {
            s_sc[0][warp] = (s_real_cur[warp] != 0u) ? fmaf(beta, dot, s_unary[warp]) : -INFINITY;
        }
        __syncthreads();
        if (warp == 0) {
            const bool ok_l = (lane < 16) && (s_real_cur[lane] != 0u);
            const float sc_l = ok_l ? s_sc[0][lane] : -INFINITY;
            int valid = (ok_l && isfinite(sc_l)) ? 1 : 0;
            float mx = valid ? (sc_l * inv_tau) : -INFINITY;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mx, off);
                const int ovalid = __shfl_xor_sync(0xffffffffu, valid, off);
                if (ovalid && (!valid || ov > mx)) { mx = ov; valid = 1; }
            }
            const int any_v = __shfl_sync(0xffffffffu, valid, 0);
            const float rmx = __shfl_sync(0xffffffffu, mx, 0);
            const float e = (any_v && ok_l && isfinite(sc_l)) ? expf(sc_l * inv_tau - rmx) : 0.0f;
            float sum = (lane < 16) ? e : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            const float rsum = __shfl_sync(0xffffffffu, sum, 0);
            if (lane < 16) {
                prob_lattice[lane] = ((rsum > 0.0f) ? (e / rsum) : 0.0f) * s_p_in_top;
            }
        }
    } else {
        __syncthreads();
        const int p = warp;
        const bool ok_p = (s_real_prev[p] != 0u);
        float vp_reg[8];
        if (ok_p) {
            if constexpr (Q4) {
                const uint8_t* prow = reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) s_tok_prev[p] * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) vp_reg[e] = df2_t16_q4_at(prow, lane * 8 + e) * s_hp[lane * 8 + e];
            } else {
                const uint16_t* prow = pred_cb + (size_t) s_tok_prev[p] * rank + lane * 8;
                if (bf16_aligned) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(prow);
                    const uint32_t u4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        vp_reg[e * 2] = __uint_as_float(u4[e] << 16) * s_hp[lane * 8 + e * 2];
                        vp_reg[e * 2 + 1] = __uint_as_float(u4[e] & 0xffff0000u) * s_hp[lane * 8 + e * 2 + 1];
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) vp_reg[e] = df2_t16_bf16(prow[e]) * s_hp[lane * 8 + e];
                }
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) vp_reg[e] = 0.0f;
        }
        for (int c = 0; c < 16; ++c) {
            const float dot = (ok_p && s_real_cur[c] != 0u) ? df2_cal_dot8<Q4>(vp_reg, &s_succ[c][0], lane) : 0.0f;
            if (lane == 0) {
                s_sc[p][c] = (ok_p && s_real_cur[c] != 0u) ? fmaf(beta, dot, s_unary[c]) : -INFINITY;
            }
        }
        __syncwarp();
        const bool ok_l = (lane < 16) && ok_p && (s_real_cur[lane] != 0u);
        const float sc_l = ok_l ? s_sc[p][lane] : -INFINITY;
        int valid = (ok_l && isfinite(sc_l)) ? 1 : 0;
        float mx = valid ? (sc_l * inv_tau) : -INFINITY;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mx, off);
            const int ovalid = __shfl_xor_sync(0xffffffffu, valid, off);
            if (ovalid && (!valid || ov > mx)) { mx = ov; valid = 1; }
        }
        const int any_v = __shfl_sync(0xffffffffu, valid, 0);
        const float rmx = __shfl_sync(0xffffffffu, mx, 0);
        const float e = (any_v && ok_l && isfinite(sc_l)) ? expf(sc_l * inv_tau - rmx) : 0.0f;
        float sum = (lane < 16) ? e : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
        const float rsum = __shfl_sync(0xffffffffu, sum, 0);
        if (lane < 16) {
            prob_lattice[(size_t) (r * 16 + p) * 16u + lane] = ((rsum > 0.0f) ? (e / rsum) : 0.0f) * s_p_in_top;
        }
    }
}

// Single-CTA exact best-first Tree-16 selector consuming the precomputed probability lattice.
__global__ void __launch_bounds__(512, 1) df2_select_tree16_from_lattice_kernel(
    const float* __restrict__ unary,
    const int32_t* __restrict__ tok,
    const float* __restrict__ prob_lattice,
    int rows, int max_nodes,
    const int32_t* __restrict__ anchor_tok,
    float gamma,
    int32_t* __restrict__ out_tok,
    int32_t* __restrict__ out_parent,
    int32_t* __restrict__ out_depth,
    uint32_t* __restrict__ out_anc,
    float* __restrict__ out_reach) {
    __shared__ int32_t s_tok[14][16];
    __shared__ uint8_t s_real[14][16];
    __shared__ float s_p0[16];
    __shared__ float s_prob[13][16][16];

    __shared__ int32_t t_tok[16];
    __shared__ int32_t t_par[16];
    __shared__ int32_t t_dep[16];
    __shared__ uint32_t t_anc[16];
    __shared__ float t_reach[16];
    __shared__ int8_t t_cidx[16];
    __shared__ uint16_t t_exp[16];

    __shared__ uint8_t s_best_ok[16];
    __shared__ float s_best_sc[16];
    __shared__ int8_t s_best_c[16];
    __shared__ int32_t s_best_id[16];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int budget = (max_nodes < 2) ? 2 : (max_nodes > 16 ? 16 : max_nodes);
    const float g_clamped = fmaxf(0.1f, fminf(1.0f, gamma));

    const int total_cands = rows * 16;
    for (int idx = tid; idx < total_cands; idx += 512) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int32_t id = tok[idx];
        const float u = unary[idx];
        const bool ok = (id >= 0) && isfinite(u);
        s_tok[r][c] = ok ? id : 0;
        s_real[r][c] = ok ? 1u : 0u;
    }
    if (tid < 16) s_p0[tid] = prob_lattice[tid];
    const int pair_elems = (rows > 1) ? ((rows - 1) * 256) : 0;
    for (int idx = tid; idx < pair_elems; idx += 512) {
        const int r = idx >> 8;
        const int rem = idx & 255;
        s_prob[r][rem >> 4][rem & 15] = prob_lattice[256 + idx];
    }
    if (tid == 0) {
        t_tok[0] = *anchor_tok;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_anc[0] = 0u;
        t_reach[0] = 1.0f;
        t_cidx[0] = -1;
        t_exp[0] = 0u;
    }
    if (warp == 0 && lane >= 1 && lane < 16) {
        t_tok[lane] = 0;
        t_par[lane] = 0;
        t_dep[lane] = rows;
        t_anc[lane] = 1u;
        t_reach[lane] = 0.0f;
        t_cidx[lane] = -1;
        t_exp[lane] = 0u;
    }
    __syncthreads();

    for (int step = 1; step < budget; ++step) {
        if (warp < step) {
            const int u = warp;
            const int d = t_dep[u];
            const int pc = (int) t_cidx[u];
            const bool parent_ok = (d < rows) && (d == 0 || (pc >= 0 && s_real[d - 1][pc] != 0u));
            int my_ok = 0;
            float my_sc = -1.0f;
            int my_c = 16;
            int32_t my_id = 0x7fffffff;
            if (parent_ok && lane < 16) {
                const int c = lane;
                if ((((t_exp[u] >> c) & 1u) == 0u) && (s_real[d][c] != 0u)) {
                    const int32_t cid = s_tok[d][c];
                    bool dup = false;
                    for (int v = u + 1; v < step; ++v) {
                        if (t_par[v] == u && t_tok[v] == cid) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        const float tr = ((d == 0) ? s_p0[c] : s_prob[d - 1][pc][c]) * g_clamped;
                        my_ok = 1;
                        my_sc = t_reach[u] * tr;
                        my_c = c;
                        my_id = cid;
                    }
                }
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int o_ok = __shfl_xor_sync(0xffffffffu, my_ok, off);
                const float o_sc = __shfl_xor_sync(0xffffffffu, my_sc, off);
                const int o_c = __shfl_xor_sync(0xffffffffu, my_c, off);
                const int32_t o_id = __shfl_xor_sync(0xffffffffu, my_id, off);
                if (o_ok && (!my_ok || o_sc > my_sc ||
                             (o_sc == my_sc && (o_id < my_id || (o_id == my_id && o_c < my_c))))) {
                    my_ok = 1;
                    my_sc = o_sc;
                    my_c = o_c;
                    my_id = o_id;
                }
            }
            if (lane == 0) {
                s_best_ok[u] = (uint8_t) my_ok;
                s_best_sc[u] = my_sc;
                s_best_c[u] = (int8_t) (my_ok ? my_c : -1);
                s_best_id[u] = my_id;
            }
        }
        __syncthreads();
        if (warp == 0) {
            int u_ok = (lane < step) ? (int) s_best_ok[lane] : 0;
            float u_sc = u_ok ? s_best_sc[lane] : -1.0f;
            int u_idx = lane;
            int32_t u_id = u_ok ? s_best_id[lane] : 0x7fffffff;
            int u_c = u_ok ? (int) s_best_c[lane] : -1;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const int o_ok = __shfl_xor_sync(0xffffffffu, u_ok, off);
                const float o_sc = __shfl_xor_sync(0xffffffffu, u_sc, off);
                const int o_idx = __shfl_xor_sync(0xffffffffu, u_idx, off);
                const int32_t o_id = __shfl_xor_sync(0xffffffffu, u_id, off);
                const int o_c = __shfl_xor_sync(0xffffffffu, u_c, off);
                if (o_ok && (!u_ok || o_sc > u_sc ||
                             (o_sc == u_sc && (o_idx < u_idx || (o_idx == u_idx && o_id < u_id))))) {
                    u_ok = 1;
                    u_sc = o_sc;
                    u_idx = o_idx;
                    u_id = o_id;
                    u_c = o_c;
                }
            }
            if (lane == 0) {
                if (!u_ok) {
                    t_tok[step] = t_tok[0];
                    t_par[step] = 0;
                    t_dep[step] = rows;
                    t_anc[step] = 1u;
                    t_reach[step] = 0.0f;
                    t_cidx[step] = -1;
                    t_exp[step] = 0u;
                } else {
                    t_tok[step] = u_id;
                    t_par[step] = u_idx;
                    t_dep[step] = t_dep[u_idx] + 1;
                    t_anc[step] = t_anc[u_idx] | (1u << u_idx);
                    t_reach[step] = u_sc;
                    t_cidx[step] = (int8_t) u_c;
                    t_exp[u_idx] = (uint16_t) (t_exp[u_idx] | (uint16_t(1u) << u_c));
                    t_exp[step] = 0u;
                }
            }
        }
        __syncthreads();
    }

    if (tid < budget) {
        out_tok[tid] = t_tok[tid];
        out_parent[tid] = t_par[tid];
        out_depth[tid] = t_dep[tid];
        out_anc[tid] = t_anc[tid];
        out_reach[tid] = t_reach[tid];
    }
}
#endif  // STRATA_RTX30_CUDA
}  // namespace

#if defined(STRATA_Q4_LITE) && defined(STRATA_RTX30_CUDA)
void df2_select_tree16_calibrated(const float* hp, const float* unary, const int32_t* tok,
                                  const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int max_nodes,
                                  const int32_t* anchor_tok, float tau, float beta0, float beta_deep, float gamma,
                                  float* prob_lattice, int32_t* out_tok, int32_t* out_parent,
                                  int32_t* out_depth, uint32_t* out_anc, float* out_reach,
                                  void* stream, bool q4_cb, const float* log_z_tail) {
    if (rank != 256) throw std::invalid_argument("df2_select_tree16_calibrated: selector rank must be 256");
    if (rows < 1 || rows > 14) throw std::invalid_argument("df2_select_tree16_calibrated: rows must be in [1, 14]");
    if (prob_lattice == nullptr) throw std::invalid_argument("df2_select_tree16_calibrated: prob_lattice is null");
    const cudaStream_t st = (cudaStream_t) stream;
    if (q4_cb) {
        df2_build_prob_lattice_kernel<true><<<dim3(rows), 512, 0, st>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, tau, beta0, beta_deep, prob_lattice, log_z_tail);
    } else {
        df2_build_prob_lattice_kernel<false><<<dim3(rows), 512, 0, st>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, tau, beta0, beta_deep, prob_lattice, log_z_tail);
    }
    df2_select_tree16_from_lattice_kernel<<<1, 512, 0, st>>>(
        unary, tok, prob_lattice, rows, max_nodes, anchor_tok, gamma,
        out_tok, out_parent, out_depth, out_anc, out_reach);
    check("df2_select_tree16_calibrated");
}
#endif  // STRATA_RTX30_CUDA

void df2_select_tree16(const float* hp, const float* unary, const int32_t* tok,
                       const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int max_nodes,
                       const int32_t* anchor_tok, int32_t* out_tok, int32_t* out_parent,
                       int32_t* out_depth, uint32_t* out_anc, float* out_reach,
                       void* stream, bool q4_cb, const float* log_z_tail) {
    if (rank != 256) throw std::invalid_argument("df2_select_tree16: selector rank must be 256");
    if (rows < 1 || rows > 14) throw std::invalid_argument("df2_select_tree16: rows must be in [1, 14]");
    if (q4_cb) {
        df2_select_tree16_kernel<true><<<1, 256, 0, (cudaStream_t) stream>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, rows, max_nodes,
            anchor_tok, out_tok, out_parent, out_depth, out_anc, out_reach, log_z_tail);
    } else {
        df2_select_tree16_kernel<false><<<1, 256, 0, (cudaStream_t) stream>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, rows, max_nodes,
            anchor_tok, out_tok, out_parent, out_depth, out_anc, out_reach, log_z_tail);
    }
    check("df2_select_tree16");
}

// ============================================================================
// R9700 Addition 1: 128K QSA-Sparse Drafter KV Pool & Eagle-3 Feature Adapter
// ============================================================================
namespace {

__global__ void tap_rows_strided_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride,
                                        int64_t n, int hc, int stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    const int64_t src_r = (int64_t) r * (int64_t) stride;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) src_r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void iota_pos_strided_kernel(int32_t* __restrict__ pos, int32_t* __restrict__ slot_ids,
                                        int32_t pos0, int stride, int32_t slot0, int pool_cap, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    pos[i] = pos0 + i * stride;
    if (slot_ids != nullptr) slot_ids[i] = (slot0 + i) % pool_cap;
}

__global__ void kv_pool_write_bf16_kernel(const float* __restrict__ kin, const float* __restrict__ vin,
                                          const float* __restrict__ gk, const int32_t* __restrict__ pos,
                                          const int32_t* __restrict__ slot_ids, const float* __restrict__ table,
                                          uint16_t* __restrict__ kpool, uint16_t* __restrict__ vpool, int pool_cap,
                                          int heads, float eps, int32_t* __restrict__ pos_to_slot, int pos_map_cap) {
#if STRATA_DF2_TC_SM80 || STRATA_DF2_WMMA_GFX12
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    (void) table;
    const int slot = slot_ids[r];
    if (slot < 0 || slot >= pool_cap) return;
    const size_t at = ((size_t) h * pool_cap + slot) * HD + d;
    // Store PRE-ROPE RMSNorm'd K so SelfExtend virtual RoPE rotates into in-distribution [0..2047] window!
    const float kval = v;
    const float vval = vin[((size_t) r * heads + h) * HD + d];
#if STRATA_DF2_TC_SM80
    const __nv_bfloat16 kb = __float2bfloat16_rn(kval);
    const __nv_bfloat16 vb = __float2bfloat16_rn(vval);
    uint16_t ku, vu;
    memcpy(&ku, &kb, 2);
    memcpy(&vu, &vb, 2);
#else
    const uint16_t ku = df2_f32_to_bf16_rn_hip(kval);
    const uint16_t vu = df2_f32_to_bf16_rn_hip(vval);
#endif
    kpool[at] = ku;
    vpool[at] = vu;
    if (pos_to_slot != nullptr && h == 0 && d == 0) {
        const int32_t p = pos[r];
        if (p >= 0 && p < pos_map_cap) pos_to_slot[p] = slot;
    }
#else
    (void) kin; (void) vin; (void) gk; (void) pos; (void) slot_ids; (void) table;
    (void) kpool; (void) vpool; (void) pool_cap; (void) heads; (void) eps; (void) pos_to_slot; (void) pos_map_cap;
#endif
}

__global__ void kv_ring_bf16_dual_kernel(const float* __restrict__ kin, const float* __restrict__ vin,
                                         const float* __restrict__ gk, const int32_t* __restrict__ pos,
                                         const float* __restrict__ table,
                                         uint16_t* __restrict__ kring, uint16_t* __restrict__ vring, int ring_slots,
                                         uint16_t* __restrict__ kpool, uint16_t* __restrict__ vpool, int pool_cap,
                                         const int32_t* __restrict__ long_slot0,
                                         int32_t* __restrict__ pos_to_slot, int pos_map_cap,
                                         int heads, float eps, int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr) {
#if STRATA_DF2_TC_SM80 || STRATA_DF2_WMMA_GFX12
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int32_t p = pos[r];
    const int rslot = (int) (p % ring_slots);
    const size_t rat = ((size_t) h * ring_slots + rslot) * HD + d;
    const float kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    const float vval = vin[((size_t) r * heads + h) * HD + d];
#if STRATA_DF2_TC_SM80
    const __nv_bfloat16 kb = __float2bfloat16_rn(kval);
    const __nv_bfloat16 kbp = __float2bfloat16_rn(v);
    const __nv_bfloat16 vb = __float2bfloat16_rn(vval);
    uint16_t ku, ku_pre, vu;
    memcpy(&ku, &kb, 2);
    memcpy(&ku_pre, &kbp, 2);
    memcpy(&vu, &vb, 2);
#else
    const uint16_t ku = df2_f32_to_bf16_rn_hip(kval);
    const uint16_t ku_pre = df2_f32_to_bf16_rn_hip(v);
    const uint16_t vu = df2_f32_to_bf16_rn_hip(vval);
#endif
    kring[rat] = ku;
    vring[rat] = vu;
    if (tag != nullptr && h == 0 && d == 0) tag[rslot] = ((int64_t) *epoch_ptr << 32) | (int64_t) p;
    if (kpool != nullptr && vpool != nullptr && pool_cap > 0 && long_slot0 != nullptr) {
        const int32_t ls0 = *long_slot0;
        if (ls0 >= 0) {
            const int lslot = (ls0 + r) % pool_cap;
            const size_t lat = ((size_t) h * pool_cap + lslot) * HD + d;
            kpool[lat] = ku_pre;
            vpool[lat] = vu;
            if (pos_to_slot != nullptr && h == 0 && d == 0 && p >= 0 && p < pos_map_cap) {
                pos_to_slot[p] = lslot;
            }
        }
    }
#else
    (void) kin; (void) vin; (void) gk; (void) pos; (void) table; (void) kring; (void) vring; (void) ring_slots;
    (void) kpool; (void) vpool; (void) pool_cap; (void) long_slot0; (void) pos_to_slot; (void) pos_map_cap;
    (void) heads; (void) eps; (void) tag; (void) epoch_ptr;
#endif
}

__device__ __forceinline__ int32_t df2_lookup_long_slot(const int32_t* __restrict__ pos_to_slot, int pos_map_cap,
                                                        int32_t p, int local_lo, int stride) {
    if (p < 0 || p >= local_lo || p >= pos_map_cap) return -1;
    int32_t sl = pos_to_slot[p];
    if (sl >= 0) return sl;
    if (stride > 1) {
        const int32_t pl = (p / stride) * stride;
        if (pl >= 0 && pl < local_lo && pl < pos_map_cap) {
            sl = pos_to_slot[pl];
            if (sl >= 0) return sl;
        }
        if (pl + stride < local_lo && pl + stride < pos_map_cap) {
            sl = pos_to_slot[pl + stride];
            if (sl >= 0) return sl;
        }
    }
    return -1;
}

__global__ void __launch_bounds__(256) build_sparse_slots_kernel(
    const int32_t* __restrict__ qsa_sel_row, int sel_cap,
    const int32_t* __restrict__ pos_to_slot, int pos_map_cap,
    const int32_t* __restrict__ anchor_pos, int local_keep, int max_long, int stride,
    int32_t* __restrict__ out_slots, int32_t* __restrict__ out_nlong) {
    __shared__ int32_t mapped[2064];
    const int tid = threadIdx.x;
    const int s = *anchor_pos;
    const int local_lo = (s > local_keep) ? (s - local_keep) : 0;
    const int cap_clamped = (sel_cap > 2064) ? 2064 : sel_cap;
    const int max_clamped = (max_long > 1024) ? 1024 : max_long;

    if (local_lo <= 0 || max_clamped <= 0) {
        if (tid == 0) *out_nlong = 0;
        return;
    }

    // Parallel lookup of QSA layer-39 selected positions -> long pool slots
    if (qsa_sel_row != nullptr && cap_clamped > 0) {
        for (int i = tid; i < cap_clamped; i += 256) {
            const int32_t p = qsa_sel_row[i];
            mapped[i] = df2_lookup_long_slot(pos_to_slot, pos_map_cap, p, local_lo, stride);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int cnt = 0;
        int32_t last_sl = -1;
        // 1) Up to 32 prompt-start sink anchors (system/header tokens at pos 0..511)
        const int sink_lim = (local_lo < 512) ? local_lo : 512;
        const int sink_step = (stride > 1) ? stride : 1;
        int sink_max_pos = -1;
        for (int p = 0; p < sink_lim && cnt < 32 && cnt < max_clamped; p += sink_step) {
            const int32_t sl = pos_to_slot[p];
            if (sl >= 0 && sl != last_sl) {
                out_slots[cnt++] = sl;
                last_sl = sl;
                sink_max_pos = p;
            }
        }
        // 2) Deduplicate ALL target QSA layer-39 long-range slots in-place inside mapped[], then cover the ENTIRE
        //    0..128K span (never truncating the second half of the prompt when qsa_sel_row has > max_long hits!).
        if (qsa_sel_row != nullptr && cap_clamped > 0 && cnt < max_clamped) {
            int n_uniq = 0;
            int32_t prev_u = last_sl;
            for (int i = 0; i < cap_clamped; ++i) {
                const int32_t p = qsa_sel_row[i];
                if (p <= sink_max_pos || p >= local_lo) continue;
                const int32_t sl = mapped[i];
                if (sl >= 0 && sl != prev_u) {
                    mapped[n_uniq++] = sl;
                    prev_u = sl;
                }
            }
            const int rem = max_clamped - cnt;
            if (n_uniq <= rem) {
                for (int k = 0; k < n_uniq; ++k) out_slots[cnt++] = mapped[k];
                if (n_uniq > 0) last_sl = mapped[n_uniq - 1];
            } else {
                // Keep full proportional coverage across the entire 128K prompt + prioritize recent long-range tail
                const int n_tail = rem / 2;
                const int n_head = rem - n_tail;
                const int head_avail = n_uniq - n_tail;
                for (int k = 0; k < n_head; ++k) {
                    const int idx = (int) (((int64_t) k * head_avail) / n_head);
                    out_slots[cnt++] = mapped[idx];
                }
                for (int k = head_avail; k < n_uniq && cnt < max_clamped; ++k) {
                    out_slots[cnt++] = mapped[k];
                }
                last_sl = mapped[n_uniq - 1];
            }
        }
        // 3) Global landmark fallback when QSA selection is unavailable or concentrated purely in local window
        if (cnt < 64 && local_lo > sink_max_pos + 64) {
            const int target_fb = (max_clamped < 256) ? max_clamped : 256;
            const int span = local_lo - (sink_max_pos + 1);
            const int want = target_fb - cnt;
            const int step = (span / want > sink_step) ? (span / want) : sink_step;
            for (int p = sink_max_pos + sink_step; p < local_lo && cnt < target_fb; p += step) {
                const int32_t sl = df2_lookup_long_slot(pos_to_slot, pos_map_cap, p, local_lo, stride);
                if (sl >= 0 && sl != last_sl) {
                    out_slots[cnt++] = sl;
                    last_sl = sl;
                }
            }
        }
        *out_nlong = cnt;
    }
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(128) attn_part_wmma_gfx12_sparse_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ kring, const uint16_t* __restrict__ vring,
    const uint16_t* __restrict__ kpool, const uint16_t* __restrict__ vpool, int pool_cap,
    const int32_t* __restrict__ sparse_slots, const int32_t* __restrict__ n_long_ptr, int local_keep,
    const float* __restrict__ kdraft, const float* __restrict__ vdraft, const int32_t* __restrict__ n_draft_kv_ptr,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv,
    float* __restrict__ part, const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
#if STRATA_DF2_WMMA_GFX12
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[HD * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, br = blockIdx.z, tid = threadIdx.x;
    if (br > 0) {
        q    += (size_t) br * kDf2Rows * (size_t) (gridDim.x * 4) * HD;
        kblk += (size_t) br * kDf2Rows * (size_t) kv_heads * HD;
        vblk += (size_t) br * kDf2Rows * (size_t) kv_heads * HD;
        part += (size_t) br * (size_t) gridDim.y * (size_t) gridDim.x * 32u * 130u;
    }
    const int kvh = qgroup / groups_per_kv;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int s = *anchor_pos;
    int n_long = (n_long_ptr != nullptr && kpool != nullptr) ? *n_long_ptr : 0;
    if (n_long < 0) n_long = 0;
    if (n_long > 1024) n_long = 1024;
    const int loc_win = (n_long > 0) ? local_keep : (window - 1);
    const int local_lo = (s - loc_win > 0) ? (s - loc_win) : 0;
    const int n_local = s - local_lo;
    int n_dkv = (n_draft_kv_ptr != nullptr && kdraft != nullptr) ? *n_draft_kv_ptr : 0;
    if (n_dkv < 0) n_dkv = 0;
    if (n_dkv > kDf2Rows) n_dkv = kDf2Rows;
    const int n_ctx_loc = n_long + n_local;
    const int n_ctx_all = n_ctx_loc + n_dkv;
    const int nkeys = n_ctx_all + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale), (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    const int q_tile = (wave >> 1) * 16;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    auto pack_f4_h4 = [](float4 f) -> uint2 {
        _Float16 h4[4] = {(_Float16) f.x, (_Float16) f.y, (_Float16) f.z, (_Float16) f.w};
        return *reinterpret_cast<const uint2*>(h4);
    };
    auto unpack_bf4_h4 = [](uint2 b4) -> uint2 {
        _Float16 h4[4] = {
            (_Float16) __uint_as_float(b4.x << 16),
            (_Float16) __uint_as_float(b4.x & 0xFFFF0000u),
            (_Float16) __uint_as_float(b4.y << 16),
            (_Float16) __uint_as_float(b4.y & 0xFFFF0000u)
        };
        return *reinterpret_cast<const uint2*>(h4);
    };
    auto fetch_h4 = [&](int k0, uint2 (&reg)[8], const uint16_t* ring16, const uint16_t* pool16,
                        const float* draft_kv, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d4 = idx & 31;
            const int k = k0 + t;
            if (k < n_long) {
                const int sl = (sparse_slots != nullptr) ? sparse_slots[k] : k;
                const size_t off = ((size_t) kvh * pool_cap + sl) * HD + d4 * 4;
                reg[u] = unpack_bf4_h4(*reinterpret_cast<const uint2*>(pool16 + off));
            } else if (k < n_ctx_loc) {
                const int lk = k - n_long;
                const size_t off = ((size_t) kvh * ring_slots + (local_lo + lk) % ring_slots) * HD + d4 * 4;
                reg[u] = unpack_bf4_h4(*reinterpret_cast<const uint2*>(ring16 + off));
            } else if (k < n_ctx_all) {
                reg[u] = pack_f4_h4(*reinterpret_cast<const float4*>(draft_kv + ((size_t) (k - n_ctx_loc) * kv_heads + kvh) * HD + d4 * 4));
            } else if (k < nkeys) {
                reg[u] = pack_f4_h4(*reinterpret_cast<const float4*>(blk + ((size_t) (k - n_ctx_all) * kv_heads + kvh) * HD + d4 * 4));
            } else {
                reg[u] = make_uint2(0u, 0u);
            }
        }
    };

    uint2 kreg[8], vreg[8];
    fetch_h4(k_begin, kreg, kring, kpool, kdraft, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d4 = idx & 31;
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4 * 4]) = kreg[u];
        }
        if (tid < 32) {
            const int k = k0 + tid;
            if (k >= n_long && k < n_ctx_loc && tag != nullptr) {
                const int lk = k - n_long;
                kvalid[tid] = (tag[(local_lo + lk) % ring_slots] == (ep | (int64_t) (local_lo + lk))) ? 1 : 0;
            } else {
                kvalid[tid] = 1;
            }
        }
        fetch_h4(k0, vreg, vring, vpool, vdraft, vblk);
        __syncthreads();

        df2_f8 sc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < HD; d += 16) {
            const df2_h8 a = df2_ld_h8(&Qs[(q_tile + l16) * AS_H + d + 8 * hi]);
            const df2_h8 b = df2_ld_h8(&KV.Ks[(k_tile + l16) * AS_H + d + 8 * hi]);
            sc = df2_wmma_f16_g12(a, b, sc);
        }
        const int kt = k_tile + l16;
        const int k_abs = k0 + kt;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int qi = q_tile + 8 * hi + v;
            const int row = qi >> 2;
            bool ok = (k_abs < nkeys);
            if (ok) {
                if (k_abs < n_long) ok = true;
                else if (k_abs < n_ctx_loc) ok = (n_long > 0 || (local_lo + (k_abs - n_long)) > (s + row - window)) && kvalid[kt];
                else if (k_abs < n_ctx_all) ok = true;
                else ok = df2_block_key_visible(causal, row, k_abs - n_ctx_all);
            }
            Sc[qi * 33 + kt] = ok ? sc[v] : -INFINITY;
        }
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float vv[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { vv[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, vv[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = vv[u] == -INFINITY ? 0.0f : __expf(vv[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d4 = idx & 31;
            const _Float16* h4 = reinterpret_cast<const _Float16*>(&vreg[u]);
            KV.Vt[(d4 * 4 + 0) * VS_H + t] = h4[0];
            KV.Vt[(d4 * 4 + 1) * VS_H + t] = h4[1];
            KV.Vt[(d4 * 4 + 2) * VS_H + t] = h4[2];
            KV.Vt[(d4 * 4 + 3) * VS_H + t] = h4[3];
        }
        if (k0 + 32 < k_end) fetch_h4(k0 + 32, kreg, kring, kpool, kdraft, kblk);
        __syncthreads();

#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float cr = corr_s[q_tile + 8 * hi + v];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) O[dt][v] *= cr;
        }
        const df2_h8 pa0 = df2_ld_h8(&Ps[(q_tile + l16) * PS_H + 8 * hi]);
        const df2_h8 pa1 = df2_ld_h8(&Ps[(q_tile + l16) * PS_H + 16 + 8 * hi]);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const df2_h8 vb0 = df2_ld_h8(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 8 * hi]);
            const df2_h8 vb1 = df2_ld_h8(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16 + 8 * hi]);
            O[dt] = df2_wmma_f16_g12(pa0, vb0, O[dt]);
            O[dt] = df2_wmma_f16_g12(pa1, vb1, O[dt]);
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int qi = q_tile + 8 * hi + v;
            pbase[(size_t) qi * 130 + 2 + col] = O[dt][v];
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) kpool; (void) vpool; (void) pool_cap;
    (void) sparse_slots; (void) n_long_ptr; (void) local_keep; (void) kdraft; (void) vdraft; (void) n_draft_kv_ptr;
    (void) kblk; (void) vblk; (void) anchor_pos; (void) ring_slots; (void) window; (void) kv_heads;
    (void) groups_per_kv; (void) part; (void) tag; (void) epoch_ptr; (void) causal;
    __builtin_trap();
#endif
}

__global__ void attn_merge_sparse_kernel(const float* __restrict__ part, const int32_t* __restrict__ anchor_pos,
                                         const int32_t* __restrict__ n_long_ptr, int local_keep,
                                         const int32_t* __restrict__ n_draft_kv_ptr, int window,
                                         int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int a = blockIdx.x, br = blockIdx.y;
    if (br > 0) part += (size_t) br * (size_t) kDf2MaxChunks * (size_t) gridDim.x * 130u;
    const int qgroup = a >> 5, qi = a & 31, d = threadIdx.x;
    const int s = *anchor_pos;
    int n_long = (n_long_ptr != nullptr) ? *n_long_ptr : 0;
    if (n_long < 0) n_long = 0;
    if (n_long > 1024) n_long = 1024;
    const int loc_win = (n_long > 0) ? local_keep : (window - 1);
    const int local_lo = (s - loc_win > 0) ? (s - loc_win) : 0;
    int n_dkv = (n_draft_kv_ptr != nullptr) ? *n_draft_kv_ptr : 0;
    if (n_dkv < 0) n_dkv = 0;
    if (n_dkv > kDf2Rows) n_dkv = kDf2Rows;
    const int nkeys = n_long + (s - local_lo) + n_dkv + kDf2Rows;
    int nchunks = (nkeys + kDf2Chunk - 1) / kDf2Chunk;
    if (nchunks > kDf2MaxChunks) nchunks = kDf2MaxChunks;
    float M = -INFINITY;
    for (int c = 0; c < nchunks; ++c) M = fmaxf(M, part[((size_t) c * gridDim.x + a) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* p = part + ((size_t) c * gridDim.x + a) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = br * kDf2Rows + (qi >> 2), g = qi & 3;
    const int q_heads = gridDim.x / kDf2Rows;
    quant_block(L > 0.0f ? o / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq, xd);
}
#endif

struct Df2PoolPtrs {
    const uint16_t* kp[8];
    const uint16_t* vp[8];
};

__global__ void __launch_bounds__(128) gather_rope_sparse_kv_kernel(
    Df2PoolPtrs ptrs, int pool_cap,
    const int32_t* __restrict__ sparse_slots, const int32_t* __restrict__ n_long_ptr,
    const int32_t* __restrict__ anchor_pos, int local_keep, int max_long,
    const double* __restrict__ rope_inv,
    uint16_t* __restrict__ ksparse_all, uint16_t* __restrict__ vsparse_all,
    int kv_heads) {
    const int k = blockIdx.x;
    const int lh = blockIdx.y;
    const int l = lh / kv_heads;
    const int h = lh % kv_heads;
    const int d = threadIdx.x;
    const int n_long = *n_long_ptr;
    if (k >= n_long || k >= max_long) return;
    const int sl = sparse_slots[k];
    if (sl < 0 || sl >= pool_cap) return;

    __shared__ float y[HD];
    const size_t src_off = ((size_t) h * pool_cap + sl) * HD + d;
    const uint16_t kb = ptrs.kp[l][src_off];
    const uint16_t vb = ptrs.vp[l][src_off];
    const float v = __uint_as_float((uint32_t) kb << 16);
    y[d] = v;
    __syncthreads();

    // SelfExtend in-window virtual RoPE position: p_virt in [local_lo - n_long, local_lo - 1]
    // so every block query s+row sees relative distance in [local_keep+1, 2047] subset [0, 2047]!
    const int s = *anchor_pos;
    const int local_lo = (s > local_keep) ? (s - local_keep) : 0;
    const int p_virt = local_lo - (n_long - k);
    const int i = d & 63;
    const double ang = (double) p_virt * rope_inv[i];
    const float c = (float) cos(ang);
    const float sn = (float) sin(ang);
    const float kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
#if STRATA_DF2_TC_SM80
    const __nv_bfloat16 kro = __float2bfloat16_rn(kval);
    uint16_t ku;
    memcpy(&ku, &kro, 2);
#elif STRATA_DF2_WMMA_GFX12
    const uint16_t ku = df2_f32_to_bf16_rn_hip(kval);
#else
    const uint16_t ku = (uint16_t) (__float_as_uint(kval) >> 16);
#endif
    const size_t dst_off = (((size_t) l * kv_heads + h) * max_long + k) * HD + d;
    ksparse_all[dst_off] = ku;
    vsparse_all[dst_off] = vb;
}

__global__ void eagle_gather_quant_kernel(const float* __restrict__ fn, const int32_t* __restrict__ src_row0_ptr,
                                          const int32_t* __restrict__ n_prefix_ptr, int N,
                                          int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), r = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= N) return;
    const int n_pref = *n_prefix_ptr;
    const int src_r = *src_row0_ptr + r;
    const float v = (r < n_pref && src_r >= 0 && src_r < kDf2Rows) ? fn[(size_t) src_r * N + blk * 32 + lane] : 0.0f;
    quant_block(v, blk, r, N, xq, xd);
}

__global__ void eagle_inject_kernel(float* __restrict__ h, const float* __restrict__ feat,
                                    const int32_t* __restrict__ n_prefix_ptr, int N) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= N || r >= *n_prefix_ptr) return;
    h[(size_t) r * N + c] += feat[(size_t) r * N + c];
}

}  // namespace

void df2_tap_rows_strided(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, int stride, void* stream) {
    if (rows <= 0) return;
    tap_rows_strided_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        R, out, out_stride, n_embd, hc, stride);
    check("tap_rows_strided");
}

void df2_iota_pos_strided(int32_t* pos, int32_t* slot_ids, int32_t pos0, int stride, int32_t slot0, int pool_cap, int rows, void* stream) {
    if (rows <= 0) return;
    iota_pos_strided_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(pos, slot_ids, pos0, stride, slot0, pool_cap, rows);
    check("iota_pos_strided");
}

void df2_kv_pool_write_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const int32_t* slot_ids,
                            const float* table, uint16_t* kpool, uint16_t* vpool, int pool_cap, int rows, int heads, float eps,
                            int32_t* pos_to_slot, int pos_map_cap, void* stream) {
    if (rows <= 0) return;
    kv_pool_write_bf16_kernel<<<dim3((unsigned) rows, (unsigned) heads), HD, 0, (cudaStream_t) stream>>>(
        kin, vin, gk, pos, slot_ids, table, kpool, vpool, pool_cap, heads, eps, pos_to_slot, pos_map_cap);
    check("kv_pool_write_bf16");
}

void df2_kv_ring_bf16_dual(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                           uint16_t* kring, uint16_t* vring, int ring_slots,
                           uint16_t* kpool, uint16_t* vpool, int pool_cap, const int32_t* long_slot0,
                           int32_t* pos_to_slot, int pos_map_cap,
                           int rows, int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    if (rows <= 0) return;
    kv_ring_bf16_dual_kernel<<<dim3((unsigned) rows, (unsigned) heads), HD, 0, (cudaStream_t) stream>>>(
        kin, vin, gk, pos, table, kring, vring, ring_slots, kpool, vpool, pool_cap, long_slot0,
        pos_to_slot, pos_map_cap, heads, eps, tag, epoch);
    check("kv_ring_bf16_dual");
}

void df2_build_sparse_slots(const int32_t* qsa_sel_row, int sel_cap, const int32_t* pos_to_slot, int pos_map_cap,
                            const int32_t* anchor_pos, int local_keep, int max_long, int stride,
                            int32_t* out_slots, int32_t* out_nlong, void* stream) {
    build_sparse_slots_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        qsa_sel_row, sel_cap, pos_to_slot, pos_map_cap, anchor_pos, local_keep, max_long, stride, out_slots, out_nlong);
    check("build_sparse_slots");
}

void df2_gather_rope_sparse_kv(uint16_t* const* kpool_ptrs, uint16_t* const* vpool_ptrs, int pool_cap,
                               const int32_t* sparse_slots, const int32_t* n_long_ptr,
                               const int32_t* anchor_pos, int local_keep, int max_long,
                               const double* rope_inv, uint16_t* ksparse_all, uint16_t* vsparse_all,
                               int n_layers, int kv_heads, void* stream) {
    if (max_long <= 0 || n_layers <= 0 || n_layers > 8) return;
    Df2PoolPtrs ptrs{};
    for (int l = 0; l < n_layers; ++l) {
        ptrs.kp[l] = kpool_ptrs[l];
        ptrs.vp[l] = vpool_ptrs[l];
    }
    gather_rope_sparse_kv_kernel<<<dim3((unsigned) max_long, (unsigned) (n_layers * kv_heads)), HD, 0, (cudaStream_t) stream>>>(
        ptrs, pool_cap, sparse_slots, n_long_ptr, anchor_pos, local_keep, max_long, rope_inv,
        ksparse_all, vsparse_all, kv_heads);
    check("gather_rope_sparse_kv");
}

namespace {
__global__ void gather_2br_rows_kernel(const float* __restrict__ fn, int n_prefix, int m, int N, float* __restrict__ out) {
    const int dst_r = blockIdx.x;
    const int br = (dst_r < m) ? 0 : 1;
    const int src_r = br * kDf2Rows + n_prefix + (dst_r - br * m);
    const float* s = fn + (size_t) src_r * (size_t) N;
    float* d = out + (size_t) dst_r * (size_t) N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) d[i] = s[i];
}

__global__ void __launch_bounds__(256) mtp_qsa_sparse_ids_kernel(
    int32_t* __restrict__ steps, const int32_t* __restrict__ qsa_sel_row, int sel_cap,
    int max_sparse, int local_win, int32_t* __restrict__ ids, long long ids_stride,
    const volatile int32_t* floor_cell) {
    __shared__ int32_t cand[2064];
    __shared__ int s_n_sp;
    const int q = blockIdx.y;
    const int tid = threadIdx.x;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    int fl = (floor_cell != nullptr) ? (int) (*floor_cell) : 0;
    if (fl < 0) fl = 0;
    if (fl > n_kv) fl = n_kv;
    const int avail = n_kv - fl;
    int32_t* out = ids + (size_t) q * (size_t) ids_stride;
    if (avail <= local_win + max_sparse || qsa_sel_row == nullptr || sel_cap <= 0 || max_sparse <= 0) {
        for (int j = tid; j < avail; j += 256) out[j] = fl + j;
        __syncthreads();
        if (tid == 0) st[3] = avail;
        return;
    }
    const int local_lo = n_kv - local_win;
    const int cap_c = (sel_cap > 2064) ? 2064 : sel_cap;
    for (int i = tid; i < cap_c; i += 256) cand[i] = qsa_sel_row[i];
    __syncthreads();
    if (tid == 0) {
        int cnt = 0;
        const int sink_end = (fl + 32 < local_lo) ? (fl + 32) : local_lo;
        for (int p = fl; p < sink_end && cnt < max_sparse; ++p) out[cnt++] = p;
        int n_u = 0;
        int32_t prev = sink_end - 1;
        for (int i = 0; i < cap_c; ++i) {
            const int32_t p = cand[i];
            if (p < sink_end || p >= local_lo) continue;
            if (p != prev) { cand[n_u++] = p; prev = p; }
        }
        const int rem = max_sparse - cnt;
        if (n_u <= rem) {
            for (int k = 0; k < n_u; ++k) out[cnt++] = cand[k];
        } else if (rem > 0) {
            const int n_tail = rem / 2;
            const int n_head = rem - n_tail;
            const int head_avail = n_u - n_tail;
            for (int k = 0; k < n_head; ++k) {
                const int idx = (int) (((int64_t) k * head_avail) / n_head);
                out[cnt++] = cand[idx];
            }
            for (int k = head_avail; k < n_u && cnt < max_sparse; ++k) out[cnt++] = cand[k];
        }
        s_n_sp = cnt;
    }
    __syncthreads();
    const int n_sp = s_n_sp;
    for (int j = tid; j < local_win; j += 256) out[n_sp + j] = local_lo + j;
    __syncthreads();
    if (tid == 0) st[3] = n_sp + local_win;
}
}  // namespace

void df2_gather_2br_rows(const float* fn, int n_prefix, int m, int N, float* out, void* stream) {
    gather_2br_rows_kernel<<<dim3((unsigned) (2 * m)), 256, 0, (cudaStream_t) stream>>>(fn, n_prefix, m, N, out);
    check("gather_2br_rows");
}

void df2_mtp_qsa_sparse_ids(int32_t* steps, int n, const int32_t* qsa_sel_row, int sel_cap,
                            int max_sparse, int local_win, int32_t* ids, int64_t ids_stride,
                            const int32_t* floor_cell, void* stream) {
    mtp_qsa_sparse_ids_kernel<<<dim3(1u, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(
        steps, qsa_sel_row, sel_cap, max_sparse, local_win, ids, (long long) ids_stride, floor_cell);
    check("mtp_qsa_sparse_ids");
}

void df2_attention_bf16_sparse(const float* q, const uint16_t* kring, const uint16_t* vring,
                               const uint16_t* kpool, const uint16_t* vpool, int pool_cap,
                               const int32_t* sparse_slots, const int32_t* n_long_ptr, int local_keep,
                               const float* kdraft, const float* vdraft, const int32_t* n_draft_kv_ptr,
                               const float* kblk, const float* vblk, const int32_t* anchor_pos,
                               int ring_slots, int window, int q_heads, int kv_heads,
                               float* part, void* xq, float* xd, void* stream,
                               const int64_t* tag, const int32_t* epoch, bool causal, int n_branches) {
#if defined(__HIP_PLATFORM_AMD__)
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads || n_branches < 1 || n_branches > 2)
        throw std::invalid_argument("df2_attention_bf16_sparse: invalid head geometry");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks, (unsigned) n_branches);
    cudaStream_t st = (cudaStream_t) stream;
    attn_part_wmma_gfx12_sparse_kernel<<<grid, 128, 0, st>>>(
        q, kring, vring, kpool, vpool, pool_cap, sparse_slots, n_long_ptr, local_keep,
        kdraft, vdraft, n_draft_kv_ptr, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv,
        part, tag, epoch, causal);
    check("attn_part_wmma_gfx12_sparse");
    attn_merge_sparse_kernel<<<dim3((unsigned) (groups * 32), (unsigned) n_branches), dim3(HD), 0, st>>>(
        part, anchor_pos, n_long_ptr, local_keep, n_draft_kv_ptr, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_sparse");
#else
    (void) kpool; (void) vpool; (void) pool_cap; (void) sparse_slots; (void) n_long_ptr; (void) local_keep;
    (void) kdraft; (void) vdraft; (void) n_draft_kv_ptr; (void) n_branches;
    df2_attention_bf16(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, part, xq, xd, stream, tag, epoch, causal);
#endif
}

void df2_eagle_gather_quant(const float* fn, const int32_t* src_row0_ptr, const int32_t* n_prefix_ptr, int N,
                            void* xq, float* xd, void* stream) {
    eagle_gather_quant_kernel<<<dim3((unsigned) ((N / 32 + 7) / 8), 4u), 256, 0, (cudaStream_t) stream>>>(
        fn, src_row0_ptr, n_prefix_ptr, N, static_cast<int8_t*>(xq), xd);
    check("eagle_gather_quant");
}

void df2_eagle_inject(float* h, const float* feat, const int32_t* n_prefix_ptr, int N, void* stream) {
    eagle_inject_kernel<<<dim3((unsigned) ((N + 255) / 256), 4u), 256, 0, (cudaStream_t) stream>>>(
        h, feat, n_prefix_ptr, N);
    check("eagle_inject");
}

#if !defined(__HIPCC__)
namespace {

__device__ __forceinline__ float df2_ld_fp16_b2(const uint8_t* p) {
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ void df2_cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void df2_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void df2_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void df2_head_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                         uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__global__ void df2_head_repack_q8_0_kernel(const uint8_t* __restrict__ w_q8, const int32_t* __restrict__ row_ids,
                                            int n_rows, int n_in, int8_t* __restrict__ out_i8,
                                            float* __restrict__ out_sc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * 8 + warp;
    if (r >= n_rows) return;
    const int src_r = row_ids ? row_ids[r] : r;
    const int nb = n_in >> 5;
    const uint8_t* rptr = w_q8 + (size_t) src_r * (size_t) nb * 34u;
    float amax = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 34u;
        const float d = fabsf(df2_ld_fp16_b2(blk));
        amax = fmaxf(amax, d * fabsf((float) reinterpret_cast<const int8_t*>(blk + 2)[lane]));
    }
    amax = df2_wave_max(amax);
    const float sc = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0) out_sc[r] = sc;
    int8_t* dst = out_i8 + (size_t) r * (size_t) n_in;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 34u;
        const float v = df2_ld_fp16_b2(blk) * (float) reinterpret_cast<const int8_t*>(blk + 2)[lane];
        dst[b * 32 + lane] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv))) : 0);
    }
}

__global__ void df2_head_repack_q4_0_kernel(const uint8_t* __restrict__ w_q4, const int32_t* __restrict__ row_ids,
                                            int n_rows, int n_in, int8_t* __restrict__ out_i8,
                                            float* __restrict__ out_sc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * 8 + warp;
    if (r >= n_rows) return;
    const int src_r = row_ids ? row_ids[r] : r;
    const int nb = n_in >> 5;
    const uint8_t* rptr = w_q4 + (size_t) src_r * (size_t) nb * 18u;
    float amax = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 18u;
        const float d = fabsf(df2_ld_fp16_b2(blk));
        const uint8_t byte = __ldg(blk + 2 + (lane & 15));
        const int q = (lane < 16) ? ((int) (byte & 0x0Fu) - 8) : ((int) (byte >> 4) - 8);
        amax = fmaxf(amax, d * fabsf((float) q));
    }
    amax = df2_wave_max(amax);
    const float sc = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0) out_sc[r] = sc;
    int8_t* dst = out_i8 + (size_t) r * (size_t) n_in;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 18u;
        const float d = df2_ld_fp16_b2(blk);
        const uint8_t byte = __ldg(blk + 2 + (lane & 15));
        const int q = (lane < 16) ? ((int) (byte & 0x0Fu) - 8) : ((int) (byte >> 4) - 8);
        dst[b * 32 + lane] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) q * inv))) : 0);
    }
}

__global__ void df2_head_repack_q6_k_kernel(const uint8_t* __restrict__ w_q6k, const int32_t* __restrict__ row_ids,
                                            int n_rows, int n_in, int8_t* __restrict__ out_i8,
                                            float* __restrict__ out_sc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * 8 + warp;
    if (r >= n_rows) return;
    const int src_r = row_ids ? row_ids[r] : r;
    const int nsb = n_in >> 8;
    const uint8_t* rptr = w_q6k + (size_t) src_r * (size_t) nsb * 210u;
    float amax = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rptr + (size_t) sb * 210u;
        const float d = df2_ld_fp16_b2(blk + 208);
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const uint8_t* ql_p = blk;
        const uint8_t* qh_p = blk + 128;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = ql_p + n * 64;
            const uint8_t* qh = qh_p + n * 32;
            const int8_t* sc = sc_p + n * 8;
            const int is = lane >> 4;
            const int q1 = (int) ((ql[lane] & 0xFu) | (((qh[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int) ((ql[lane + 32] & 0xFu) | (((qh[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int) ((ql[lane] >> 4) | (((qh[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int) ((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3u) << 4)) - 32;
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 0] * (float) q1));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 2] * (float) q2));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 4] * (float) q3));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 6] * (float) q4));
        }
    }
    amax = df2_wave_max(amax);
    const float sc_out = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0) out_sc[r] = sc_out;
    int8_t* dst = out_i8 + (size_t) r * (size_t) n_in;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rptr + (size_t) sb * 210u;
        const float d = df2_ld_fp16_b2(blk + 208);
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const uint8_t* ql_p = blk;
        const uint8_t* qh_p = blk + 128;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = ql_p + n * 64;
            const uint8_t* qh = qh_p + n * 32;
            const int8_t* sc = sc_p + n * 8;
            const int is = lane >> 4;
            const int q1 = (int) ((ql[lane] & 0xFu) | (((qh[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int) ((ql[lane + 32] & 0xFu) | (((qh[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int) ((ql[lane] >> 4) | (((qh[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int) ((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3u) << 4)) - 32;
            int8_t* o = dst + sb * 256 + n * 128;
            o[lane + 0]  = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 0] * (float) q1 * inv))) : 0);
            o[lane + 32] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 2] * (float) q2 * inv))) : 0);
            o[lane + 64] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 4] * (float) q3 * inv))) : 0);
            o[lane + 96] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 6] * (float) q4 * inv))) : 0);
        }
    }
}

__global__ void df2_head_quant_x_kernel(const float* __restrict__ fn_rows, int n_in, int ndraft,
                                        int8_t* __restrict__ x_i8, float* __restrict__ x_sc) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sm[8];
    const float* src = fn_rows + (size_t) r * (size_t) n_in;
    float amax = 0.0f;
    for (int i = tid; i < n_in; i += 256) amax = fmaxf(amax, fabsf(src[i]));
    amax = df2_wave_max(amax);
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = (lane < 8) ? sm[lane] : 0.0f;
        amax = df2_wave_max(amax);
        if (lane == 0) {
            sm[0] = amax;
            x_sc[r] = isfinite(amax) ? (amax / 127.0f) : 0.0f;
        }
    }
    __syncthreads();
    const float row_amax = sm[0];
    const float inv = (row_amax > 0.0f && isfinite(row_amax)) ? (127.0f / row_amax) : 0.0f;
    int8_t* dst = x_i8 + (size_t) r * (size_t) n_in;
    for (int i = tid; i < n_in; i += 256) {
        dst[i] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(src[i] * inv))) : 0);
    }
    pdl_trigger();
}

// Fused 64-row/CTA INT8 MMA (m16n8k32) + direct SMEM top-16 producer (0 global FP32 logits writes!)
__global__ void __launch_bounds__(128) df2_head_i8_mma_top16_stage1_kernel(
    const int8_t* __restrict__ w_i8, const float* __restrict__ w_sc, const int32_t* __restrict__ idx_map,
    int max_rows, const int32_t* __restrict__ n_rows_dev,
    const int8_t* x_i8_, const float* x_sc_, int n_in, int ndraft, int n_blocks,
    float* __restrict__ out_vals, int32_t* __restrict__ out_toks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64;
    constexpr int BK = 64;
    const int blk = (int) blockIdx.x;
    const int r_base = blk * BM;
    const int n_rows = n_rows_dev ? min(max_rows, __ldg(n_rows_dev)) : max_rows;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (r_base >= n_rows) {
        if (tid < 16) {
            for (int c = 0; c < ndraft; ++c) {
                const size_t off = ((size_t) c * (size_t) n_blocks + (size_t) blk) * 16u + (size_t) tid;
                out_vals[off] = -FLT_MAX;
                out_toks[off] = 0;
            }
        }
        return;
    }

    __shared__ alignas(16) int8_t s_w[2][BM][BK];
    __shared__ alignas(16) int8_t s_x[8][BK];
    __shared__ float s_wsc[BM];
    __shared__ float s_xsc[8];
    __shared__ int32_t s_tok[BM];
    __shared__ float s_scores[7][BM];

    if (tid < BM) {
        const int r = r_base + tid;
        const bool ok = (r < n_rows);
        s_wsc[tid] = ok ? __ldg(w_sc + r) : 0.0f;
        s_tok[tid] = ok ? (idx_map ? __ldg(idx_map + r) : r) : 0;
    }
    auto stage_w = [&](int st, int k0) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int r_loc = idx >> 2;
            const int c16 = (idx & 3) << 4;
            const int r_glb = r_base + r_loc;
            if (r_glb < n_rows) {
                df2_cp_async16(&s_w[st][r_loc][c16], w_i8 + (size_t) r_glb * (size_t) n_in + k0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&s_w[st][r_loc][c16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        df2_cp_async_commit();
    };
    stage_w(0, 0);

    pdl_wait();
    const int8_t* DF2_PDL_RESTRICT x_i8 = x_i8_;
    const float* DF2_PDL_RESTRICT x_sc = x_sc_;
    if (tid < 8) s_xsc[tid] = (tid < ndraft) ? x_sc[tid] : 0.0f;

    int32_t acc[4] = {0, 0, 0, 0};
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int wr0 = warp * 16 + g;
    const int wr1 = wr0 + 8;
    int cur = 0;
    for (int k0 = 0; k0 < n_in; k0 += BK) {
        const int nxt = cur ^ 1;
        const bool has_next = (k0 + BK < n_in);
        if (has_next) stage_w(nxt, k0 + BK);

        if (tid < 32) {   // 8 rows x 4 uint4s = 32 x 16B
            const int xr = tid >> 2;
            const int c16 = (tid & 3) << 4;
            if (xr < ndraft) {
                *reinterpret_cast<uint4*>(&s_x[xr][c16]) =
                    *reinterpret_cast<const uint4*>(x_i8 + (size_t) xr * (size_t) n_in + k0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&s_x[xr][c16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (has_next) df2_cp_async_wait<1>();
        else df2_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr0][koff + tig * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr0][koff + 16 + tig * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr1][koff + tig * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr1][koff + 16 + tig * 4]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[g][koff + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[g][koff + 16 + tig * 4]);
            df2_head_mma_s8_m16n8k32(acc, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
        cur = nxt;
    }

    const int c0 = 2 * tig;
    const int c1 = c0 + 1;
    const bool v0 = (r_base + wr0 < n_rows);
    const bool v1 = (r_base + wr1 < n_rows);
    if (c0 < ndraft) {
        s_scores[c0][wr0] = v0 ? ((float) acc[0] * (s_wsc[wr0] * s_xsc[c0])) : -FLT_MAX;
        s_scores[c0][wr1] = v1 ? ((float) acc[2] * (s_wsc[wr1] * s_xsc[c0])) : -FLT_MAX;
    }
    if (c1 < ndraft) {
        s_scores[c1][wr0] = v0 ? ((float) acc[1] * (s_wsc[wr0] * s_xsc[c1])) : -FLT_MAX;
        s_scores[c1][wr1] = v1 ? ((float) acc[3] * (s_wsc[wr1] * s_xsc[c1])) : -FLT_MAX;
    }
    __syncthreads();

    // Per-column warp top-8 over 64 rows in registers (2 rows per lane, 0 global logits traffic!)
    constexpr int K_S1 = 8;
    for (int c = warp; c < ndraft; c += 4) {
        float v_a = s_scores[c][lane];
        int t_a = s_tok[lane];
        float v_b = s_scores[c][lane + 32];
        int t_b = s_tok[lane + 32];
        const size_t base_off = ((size_t) c * (size_t) n_blocks + (size_t) blk) * (size_t) K_S1;
        for (int k = 0; k < K_S1; ++k) {
            float bv = v_a;
            int bt = t_a;
            int bp = lane;
            if (v_b > bv || (v_b == bv && t_b < bt)) { bv = v_b; bt = t_b; bp = lane + 32; }
            df2_topk_step3<16>(bv, bt, bp);
            df2_topk_step3<8>(bv, bt, bp);
            df2_topk_step3<4>(bv, bt, bp);
            df2_topk_step3<2>(bv, bt, bp);
            df2_topk_step3<1>(bv, bt, bp);
            if (lane == 0) {
                out_vals[base_off + k] = bv;
                out_toks[base_off + k] = bt;
            }
            if (bp == lane) v_a = -FLT_MAX;
            else if (bp == lane + 32) v_b = -FLT_MAX;
        }
    }
#endif
}

__global__ void __launch_bounds__(256) df2_head_top16_merge_kernel(
    const float* __restrict__ in_vals, const int32_t* __restrict__ in_toks,
    int n_blocks, float* __restrict__ top_val, int32_t* __restrict__ top_tok) {
    constexpr int K_S1 = 8;
    const int c = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int total = n_blocks * K_S1;
    const float* vals = in_vals + (size_t) c * (size_t) total;
    const int32_t* toks = in_toks + (size_t) c * (size_t) total;

    __shared__ float sw_v[8];
    __shared__ int32_t sw_t[8];
    __shared__ int32_t sw_p[8];

    // Fast register-resident path for <= 4096 candidates (<= 16 items/thread, covers <= 32K shortlist with ZERO repeat GMEM reads!)
    constexpr int kMaxReg = 16;
    if (total <= 256 * kMaxReg) {
        float rv[kMaxReg];
        int32_t rt[kMaxReg];
#pragma unroll
        for (int j = 0; j < kMaxReg; ++j) {
            const int idx = tid + j * 256;
            rv[j] = (idx < total) ? vals[idx] : -FLT_MAX;
            rt[j] = (idx < total) ? toks[idx] : 0x7fffffff;
        }
        for (int k = 0; k < 16; ++k) {
            float bv = -FLT_MAX;
            int bt = 0x7fffffff;
            int bj = -1;
#pragma unroll
            for (int j = 0; j < kMaxReg; ++j) {
                if (rv[j] > bv || (rv[j] == bv && rt[j] < bt)) { bv = rv[j]; bt = rt[j]; bj = j; }
            }
            int bp = (bj >= 0) ? (tid + bj * 256) : -1;
            df2_topk_step3<16>(bv, bt, bp);
            df2_topk_step3<8>(bv, bt, bp);
            df2_topk_step3<4>(bv, bt, bp);
            df2_topk_step3<2>(bv, bt, bp);
            df2_topk_step3<1>(bv, bt, bp);
            if (lane == 0) { sw_v[warp] = bv; sw_t[warp] = bt; sw_p[warp] = bp; }
            __syncthreads();
            if (warp == 0) {
                float gv = (lane < 8) ? sw_v[lane] : -FLT_MAX;
                int gt = (lane < 8) ? sw_t[lane] : 0x7fffffff;
                int gp = (lane < 8) ? sw_p[lane] : -1;
                df2_topk_step3<4>(gv, gt, gp);
                df2_topk_step3<2>(gv, gt, gp);
                df2_topk_step3<1>(gv, gt, gp);
                if (lane == 0) {
                    sw_p[0] = gp;
                    top_val[c * 16 + k] = gv;
                    top_tok[c * 16 + k] = (gp >= 0) ? gt : 0;
                }
            }
            __syncthreads();
            const int win_p = sw_p[0];
            if (win_p >= 0 && (win_p & 255) == tid) {
                const int wj = win_p >> 8;
                if (wj >= 0 && wj < kMaxReg) rv[wj] = -FLT_MAX;
            }
        }
        return;
    }

    __shared__ int32_t s_picked[16];
    for (int k = 0; k < 16; ++k) {
        float bv = -FLT_MAX;
        int bt = 0x7fffffff;
        int bp = -1;
        for (int i = tid; i < total; i += 256) {
            bool skip = false;
            for (int j = 0; j < k; ++j) if (s_picked[j] == i) { skip = true; break; }
            if (skip) continue;
            const float v = vals[i];
            const int t = toks[i];
            if (v > bv || (v == bv && t < bt)) { bv = v; bt = t; bp = i; }
        }
        df2_topk_step3<16>(bv, bt, bp);
        df2_topk_step3<8>(bv, bt, bp);
        df2_topk_step3<4>(bv, bt, bp);
        df2_topk_step3<2>(bv, bt, bp);
        df2_topk_step3<1>(bv, bt, bp);
        if (lane == 0) { sw_v[warp] = bv; sw_t[warp] = bt; sw_p[warp] = bp; }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < 8) ? sw_v[lane] : -FLT_MAX;
            int gt = (lane < 8) ? sw_t[lane] : 0x7fffffff;
            int gp = (lane < 8) ? sw_p[lane] : -1;
            df2_topk_step3<4>(gv, gt, gp);
            df2_topk_step3<2>(gv, gt, gp);
            df2_topk_step3<1>(gv, gt, gp);
            if (lane == 0) {
                s_picked[k] = gp;
                top_val[c * 16 + k] = gv;
                top_tok[c * 16 + k] = (gp >= 0) ? gt : 0;
            }
        }
        __syncthreads();
    }
}

}  // namespace
#endif

bool df2_head_repack_i8(int head_type, const void* head_w, const int32_t* row_ids, int n_rows, int n_in,
                        int8_t* out_i8, float* out_sc, void* stream) {
#if !defined(__HIPCC__)
    if (!head_w || !out_i8 || !out_sc || n_rows <= 0 || n_in <= 0 || (n_in % 64) != 0) return false;
    if (head_type != 2 && head_type != 8 && head_type != 14) return false;
    if (head_type == 14 && (n_in % 256) != 0) return false;
    const unsigned grid = (unsigned) ((n_rows + 7) / 8);
    cudaStream_t st = (cudaStream_t) stream;
    if (head_type == 8) {
        df2_head_repack_q8_0_kernel<<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(head_w), row_ids, n_rows, n_in, out_i8, out_sc);
    } else if (head_type == 2) {
        df2_head_repack_q4_0_kernel<<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(head_w), row_ids, n_rows, n_in, out_i8, out_sc);
    } else {
        df2_head_repack_q6_k_kernel<<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(head_w), row_ids, n_rows, n_in, out_i8, out_sc);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) head_type; (void) head_w; (void) row_ids; (void) n_rows; (void) n_in; (void) out_i8; (void) out_sc; (void) stream;
    return false;
#endif
}

bool df2_head_i8_mma_topk(const int8_t* w_i8, const float* w_sc, const int32_t* idx_map,
                          int max_rows, const int32_t* n_rows_dev,
                          const float* fn_rows, int n_in, int ndraft,
                          uint32_t* scratch, float* top_val, int32_t* top_tok, void* stream) {
#if !defined(__HIPCC__)
    if (!w_i8 || !w_sc || !fn_rows || !scratch || !top_val || !top_tok) return false;
    if (max_rows <= 0 || n_in <= 0 || (n_in % 64) != 0 || ndraft < 1 || ndraft > 7) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    static strata::core::PerDeviceFlag<> sm80_ok;
    const bool ok = sm80_ok.get(dev, [](int d) {
        int maj = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                          maj >= 8 &&
                          cudaFuncGetAttributes(&fa, df2_head_i8_mma_top16_stage1_kernel) == cudaSuccess &&
                          fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!good) (void) cudaGetLastError();
        return good;
    });
    if (!ok) return false;
    const int n_blocks = (max_rows + 63) / 64;
    if (n_blocks > 4096) return false;
    // Layout inside caller's `topscratch_` (>= kDrafts * 4096 * 16 * 2 words = 3.5 MiB for 7 drafts):
    //   [0 .. ndraft*n_blocks*16 floats): stage1 values
    //   [next ndraft*n_blocks*16 int32s): stage1 tokens
    //   [next aligned 256B]: x_i8[8][n_in] + x_sc[8]
    const size_t blk_elems = (size_t) ndraft * (size_t) n_blocks * 16u;
    float* s1_vals = reinterpret_cast<float*>(scratch);
    int32_t* s1_toks = reinterpret_cast<int32_t*>(s1_vals + blk_elems);
    uint8_t* x_base = reinterpret_cast<uint8_t*>(((uintptr_t) (s1_toks + blk_elems) + 255u) & ~uintptr_t(255u));
    int8_t* x_i8 = reinterpret_cast<int8_t*>(x_base);
    float* x_sc = reinterpret_cast<float*>(x_base + (((size_t) 8 * (size_t) n_in + 255u) & ~size_t(255u)));
    cudaStream_t st = (cudaStream_t) stream;
    launch_pdl(df2_head_quant_x_kernel, dim3((unsigned) ndraft), dim3(256), 0, st, fn_rows, n_in, ndraft, x_i8, x_sc);
    launch_pdl(df2_head_i8_mma_top16_stage1_kernel, dim3((unsigned) n_blocks), dim3(128), 0, st,
               w_i8, w_sc, idx_map, max_rows, n_rows_dev, x_i8, x_sc, n_in, ndraft, n_blocks, s1_vals, s1_toks);
    df2_head_top16_merge_kernel<<<dim3((unsigned) ndraft), 256, 0, st>>>(s1_vals, s1_toks, n_blocks, top_val, top_tok);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) w_i8; (void) w_sc; (void) idx_map; (void) max_rows; (void) n_rows_dev; (void) fn_rows;
    (void) n_in; (void) ndraft; (void) scratch; (void) top_val; (void) top_tok; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
