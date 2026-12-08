// src/kernels/cuda/dflash2.cu - the small kernels of the DFlash2 drafter.  See include/strata/kernels/dflash2.hpp.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dflash2_mask.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "s26_tsum.cuh"

#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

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

__device__ __forceinline__ void df2_lse_accum_sample(float& m, float& l, float val) {
    const float mn = fmaxf(m, val);
    const float corr = (m == -INFINITY) ? 0.0f : __expf(m - mn);
    l = l * corr + __expf(val - mn);
    m = mn;
}

__device__ __forceinline__ void df2_lse_merge_step(float& m, float& l, float om, float ol) {
    if (om > -INFINITY) {
        const float mn = fmaxf(m, om);
        const float c_a = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float c_b = __expf(om - mn);
        l = l * c_a + ol * c_b;
        m = mn;
    }
}

__device__ __forceinline__ void df2_lse_wave_reduce(float& m, float& l) {
    df2_lse_merge_step(m, l, s26ts::xmov<16>(m), s26ts::xmov<16>(l));
    df2_lse_merge_step(m, l, s26ts::xmov<8>(m), s26ts::xmov<8>(l));
    df2_lse_merge_step(m, l, s26ts::xmov<4>(m), s26ts::xmov<4>(l));
    df2_lse_merge_step(m, l, s26ts::xmov<2>(m), s26ts::xmov<2>(l));
    df2_lse_merge_step(m, l, s26ts::xmov<1>(m), s26ts::xmov<1>(l));
}

template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(STRATA_HIP_GFX906) && !defined(__gfx906__) && !defined(__GFX9__)
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + O, 0xf, 0xf, false);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

struct Df2Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Df2Q81Block) == 36, "Df2Q81Block must match ggml Q8_1 block size");

__device__ __forceinline__ uint32_t df2_nt_ld32(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#elif defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint16_t df2_nt_ld16(const uint16_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_nontemporal_load(p);
#elif defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

#if defined(__HIP_DEVICE_COMPILE__)
typedef uint32_t df2_u32x4_t __attribute__((ext_vector_type(4)));
#endif

__device__ __forceinline__ uint4 df2_nt_ld_u4(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const df2_u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const df2_u32x4_t*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
#elif defined(__HIPCC__)
    return *p;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t df2_ld32_b2_nt(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX10__) || defined(__gfx906__) || defined(__GFX9__))
    if ((reinterpret_cast<uintptr_t>(p) & 2u) == 0u) {
        return df2_nt_ld32(reinterpret_cast<const uint32_t*>(p));
    }
    const auto* p4 = reinterpret_cast<const uint32_t*>(p - 2);
    const uint32_t d0 = df2_nt_ld32(p4), d1 = df2_nt_ld32(p4 + 1);
    return __builtin_amdgcn_alignbyte(d1, d0, 2);
#else
    if ((reinterpret_cast<uintptr_t>(p) & 2u) == 0u) {
        return df2_nt_ld32(reinterpret_cast<const uint32_t*>(p));
    }
    const auto* p2 = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(df2_nt_ld16(p2 + 0)) |
           (static_cast<uint32_t>(df2_nt_ld16(p2 + 1)) << 16);
#endif
}

template <int O>
__device__ __forceinline__ void df2_topk_step(float& bv, int& bi) {
    const float ov = s26ts::xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <int O>
__device__ __forceinline__ void df2_topk_step3(float& bv, int& bi, int& bp) {
    const float ov = s26ts::xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    const int op = df2_xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
}

template <int R, int NC_MAX = 8, typename SegT>
__device__ __forceinline__ void df2_reduce_store_cols(float (&acc)[R][NC_MAX], int lane, int ncols, const SegT& sg, int row_base) {
#pragma unroll
    for (int c = 0; c < NC_MAX; ++c) {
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
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define STRATA_DF2_WMMA_GFX11 1
#else
#define STRATA_DF2_WMMA_GFX11 0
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
template <bool CHUNK32 = false>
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
    const int eff_chunk = (CHUNK32 && nkeys <= 512) ? 32 : kDf2Chunk;
    const int k_begin = chunk * eff_chunk;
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
    const int k_end = min(k_begin + eff_chunk, nkeys);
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

// Opt-in portable 128-thread FP16-staged attention kernel (STRATA_DF2_ATTN_FP16=1).
constexpr int AS_FP16 = 136;
constexpr int PS_FP16 = 36;

__device__ __forceinline__ uint2 df2_f4_to_u2_h4(float x, float y, float z, float w) {
    const __half2 a = __halves2half2(__float2half_rn(x), __float2half_rn(y));
    const __half2 b = __halves2half2(__float2half_rn(z), __float2half_rn(w));
    uint2 u;
    memcpy(&u.x, &a, 4);
    memcpy(&u.y, &b, 4);
    return u;
}

__device__ __forceinline__ float4 df2_u2_to_f4_h4(uint2 u) {
    __half2 a, b;
    memcpy(&a, &u.x, 4);
    memcpy(&b, &u.y, 4);
    const float2 fa = __half22float2(a);
    const float2 fb = __half22float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}

template <bool CHUNK32 = false>
__global__ void __launch_bounds__(128) attn_part_fp16_kernel(
    const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv,
    float* __restrict__ part, int variant, const int64_t* __restrict__ tag,
    const int32_t* __restrict__ epoch_ptr, bool causal) {
    __shared__ __align__(16) __half Qs[32 * AS_FP16];
    __shared__ __align__(16) __half Ks[32 * AS_FP16];
    __shared__ __align__(16) __half Ps[32 * PS_FP16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int eff_chunk = (CHUNK32 && nkeys <= 512) ? 32 : kDf2Chunk;
    const int k_begin = chunk * eff_chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        *reinterpret_cast<uint2*>(&Qs[a * AS_FP16 + d4 * 4]) = df2_f4_to_u2_h4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;

    const int qg_s = tid >> 4, kg_s = tid & 15;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;
    const int k_end = min(k_begin + eff_chunk, nkeys);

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
    auto put_h = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            const float4 v = reg[u];
            *reinterpret_cast<uint2*>(&Ks[t * AS_FP16 + d4 * 4]) = df2_f4_to_u2_h4(v.x, v.y, v.z, v.w);
        }
    };

    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_h(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();

        {
            float acc[4][2] = {};
#pragma unroll 4
            for (int d = 0; d < ((variant & 1) ? 0 : HD); d += 4) {
                float4 qv[4], kv[2];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    qv[i] = df2_u2_to_f4_h4(*reinterpret_cast<const uint2*>(&Qs[(qg_s * 4 + i) * AS_FP16 + d]));
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    kv[j] = df2_u2_to_f4_h4(*reinterpret_cast<const uint2*>(&Ks[(kg_s * 2 + j) * AS_FP16 + d]));
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int qi = qg_s * 4 + i, t = kg_s * 2 + j, k = k0 + t, row = qi >> 2;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
                    else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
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
                Ps[(sub * 8 + u) * PS_FP16 + qi] = __float2half_rn(p);
                psum += p;
            }
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();
        put_h(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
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
                const float4 p4 = df2_u2_to_f4_h4(*reinterpret_cast<const uint2*>(&Ps[t * PS_FP16 + qg_pv * 4]));
                const uint4 vr = *reinterpret_cast<const uint4*>(&Ks[t * AS_FP16 + dg_pv * 8]);
                const float4 va = df2_u2_to_f4_h4(make_uint2(vr.x, vr.y));
                const float4 vb = df2_u2_to_f4_h4(make_uint2(vr.z, vr.w));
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

template <bool CHUNK32 = false>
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
    const int eff_chunk = (CHUNK32 && nkeys <= 512) ? 32 : kDf2Chunk;
    const int k_begin = chunk * eff_chunk;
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

    const int k_end = min(k_begin + eff_chunk, nkeys);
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

template <bool DYN_CHUNK = false, bool CHUNK32_512 = false>
__global__ void attn_merge_kernel(const float* part_, const int32_t* anchor_pos_, int window, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT part = part_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    const int a = blockIdx.x;                      // qgroup * 32 + qi
    const int qgroup = a >> 5, qi = a & 31, d = threadIdx.x;
    const int row = qi >> 2, g = qi & 3;
    const int q_heads = gridDim.x / kDf2Rows;
    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + kDf2Rows;
    const int eff_chunk = DYN_CHUNK ? ((nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk)
                                    : (CHUNK32_512 && nkeys <= 512) ? 32 : kDf2Chunk;
    int nchunks = (nkeys + eff_chunk - 1) / eff_chunk;
    if (nchunks > kDf2MaxChunks) nchunks = kDf2MaxChunks;
    if constexpr (CHUNK32_512) {
        if (nchunks <= 1) {
            const float* p = part + (size_t) a * 130;
            const float L = p[1];
            pdl_trigger();
            quant_block(L > 0.0f ? p[2 + d] / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq_, xd_);
            return;
        }
    }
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
    pdl_trigger();
    quant_block(L > 0.0f ? o / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq_, xd_);
}

// ---- RDNA2 / FP16-KV fdot2 + v5 attention kernels (STRATA_DF2_ATTN_V2=1, STRATA_DF2_ATTN_V5_F16KV=1)
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__))
typedef _Float16 df2_hv2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float df2_fdot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(df2_hv2, a), __builtin_bit_cast(df2_hv2, b), c, false);
}
#else
__device__ __forceinline__ float df2_fdot2(uint32_t a, uint32_t b, float c) {
    const float ax = __half2float(__ushort_as_half(static_cast<uint16_t>(a & 0xffffu)));
    const float ay = __half2float(__ushort_as_half(static_cast<uint16_t>(a >> 16)));
    const float bx = __half2float(__ushort_as_half(static_cast<uint16_t>(b & 0xffffu)));
    const float by = __half2float(__ushort_as_half(static_cast<uint16_t>(b >> 16)));
    return fmaf(ay, by, fmaf(ax, bx, c));
}
#endif

constexpr int PS_V2 = 40;
constexpr int VS_V2 = 40;
constexpr int AS_V3 = 132;
constexpr int PS_V4_H = 40;

__global__ void __launch_bounds__(128) attn_part_rdna2_fdot2_kernel(
    const float* __restrict__ q, const __half* __restrict__ kring, const __half* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv,
    float* __restrict__ part, int variant, const int64_t* __restrict__ tag,
    const int32_t* __restrict__ epoch_ptr, bool causal) {
    __shared__ __align__(16) __half Qs[32 * AS_FP16];
    __shared__ __align__(16) union {
        __half Ks[32 * AS_FP16];
        __half Vt[HD * VS_V2];
    } KV;
    __shared__ __align__(16) __half Ps[32 * PS_V2];
    __shared__ __align__(16) float Sc[32 * 33];
    __shared__ __align__(16) float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int eff_chunk = (nkeys <= 512) ? 32 : 64;
    const int k_begin = chunk * eff_chunk;
    if (k_begin >= nkeys) return;

    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        *reinterpret_cast<uint2*>(&Qs[a * AS_FP16 + d4 * 4]) = df2_f4_to_u2_h4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;

    const int qg_s = tid >> 4, kg_s = tid & 15;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;
    const int k_end = min(k_begin + eff_chunk, nkeys);

    auto fetch = [&](int k0, uint4 (&reg)[4], const __half* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, d8 = (i & 15) * 8, k = k0 + t;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k < nctx) {
                v = *reinterpret_cast<const uint4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d8);
            } else if (k < nkeys) {
                const float* bp = blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d8;
                const float4 f0 = *reinterpret_cast<const float4*>(bp);
                const float4 f1 = *reinterpret_cast<const float4*>(bp + 4);
                const uint2 u0 = df2_f4_to_u2_h4(f0.x, f0.y, f0.z, f0.w);
                const uint2 u1 = df2_f4_to_u2_h4(f1.x, f1.y, f1.z, f1.w);
                v = make_uint4(u0.x, u0.y, u1.x, u1.y);
            }
            reg[u] = v;
        }
    };
    auto put_k = [&](const uint4 (&reg)[4]) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, d8 = (i & 15) * 8;
            *reinterpret_cast<uint4*>(&KV.Ks[t * AS_FP16 + d8]) = reg[u];
        }
    };
    auto put_vt = [&](const uint4 (&reg)[4]) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, d8 = (i & 15) * 8;
            const __half* hv = reinterpret_cast<const __half*>(&reg[u]);
#pragma unroll
            for (int e = 0; e < 8; ++e) KV.Vt[(d8 + e) * VS_V2 + t] = hv[e];
        }
    };

    uint4 kreg[4], vreg[4];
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

        {
            float acc[4][2] = {};
#pragma unroll 4
            for (int d = 0; d < ((variant & 1) ? 0 : HD); d += 8) {
                uint4 qv[4], kv[2];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    qv[i] = *reinterpret_cast<const uint4*>(&Qs[(qg_s * 4 + i) * AS_FP16 + d]);
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    kv[j] = *reinterpret_cast<const uint4*>(&KV.Ks[(kg_s * 2 + j) * AS_FP16 + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        acc[i][j] = df2_fdot2(qv[i].x, kv[j].x, acc[i][j]);
                        acc[i][j] = df2_fdot2(qv[i].y, kv[j].y, acc[i][j]);
                        acc[i][j] = df2_fdot2(qv[i].z, kv[j].z, acc[i][j]);
                        acc[i][j] = df2_fdot2(qv[i].w, kv[j].w, acc[i][j]);
                    }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int qi = qg_s * 4 + i, t = kg_s * 2 + j, k = k0 + t, row = qi >> 2;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
                    else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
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
            float pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            const uint2 u0 = df2_f4_to_u2_h4(pf[0], pf[1], pf[2], pf[3]);
            const uint2 u1 = df2_f4_to_u2_h4(pf[4], pf[5], pf[6], pf[7]);
            *reinterpret_cast<uint4*>(&Ps[qi * PS_V2 + sub * 8]) = make_uint4(u0.x, u0.y, u1.x, u1.y);
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();
        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 2
            for (int t = 0; t < ((variant & 2) ? 0 : 32); t += 8) {
                uint4 pv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    pv[i] = *reinterpret_cast<const uint4*>(&Ps[(qg_pv * 4 + i) * PS_V2 + t]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint4 vv = *reinterpret_cast<const uint4*>(&KV.Vt[(dg_pv * 8 + j) * VS_V2 + t]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        O[i][j] = df2_fdot2(pv[i].x, vv.x, O[i][j]);
                        O[i][j] = df2_fdot2(pv[i].y, vv.y, O[i][j]);
                        O[i][j] = df2_fdot2(pv[i].z, vv.z, O[i][j]);
                        O[i][j] = df2_fdot2(pv[i].w, vv.w, O[i][j]);
                    }
                }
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

#if defined(__gfx906__)
__global__ void __launch_bounds__(128, 2) attn_part_fp16_v5_f16kv_kernel(
#elif defined(__HIPCC__)
__global__ void __launch_bounds__(128, 10) attn_part_fp16_v5_f16kv_kernel(
#else
__global__ void __launch_bounds__(128, 4) attn_part_fp16_v5_f16kv_kernel(
#endif
    const float* __restrict__ q, const __half* __restrict__ kring, const __half* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv,
    float* __restrict__ part, int variant, const int64_t* __restrict__ tag,
    const int32_t* __restrict__ epoch_ptr, bool causal) {
    __shared__ __align__(16) __half Qs[16 * AS_V3];    // 4,224 B
    __shared__ __align__(16) union {
        __half Ks[32 * AS_V3];                         // 8,448 B
        __half Vt[4 * 8 * 16 * 8];                     // 8,192 B
    } KV;
    __shared__ __align__(16) __half Ps[16 * PS_V4_H];  // 1,280 B
    __shared__ float Sc[16 * 33];                      // 2,112 B
    __shared__ float m_s[16], l_s[16], corr_s[16];     //   192 B
    __shared__ unsigned char kvalid[32];               //    32 B -> 16,288 B total

    const int qgroup = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int eff_chunk = (nkeys <= 512) ? 32 : 64;
    const int k_begin = chunk * eff_chunk;
    if (k_begin >= nkeys) return;

    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 16) * 130;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 16 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 1, g = a & 1;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 2) + qgroup * 2 + g) * HD + d4 * 4);
        *reinterpret_cast<uint2*>(&Qs[a * AS_V3 + d4 * 4]) = df2_f4_to_u2_h4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
    if (tid < 16) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;

    const int qg_s = tid >> 4, kg_s = tid & 15;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;
    const int k_end = min(k_begin + eff_chunk, nkeys);

    auto wrap_slot = [&](int base_slot, int off, int k_abs) -> int {
        if (ring_slots >= 32) {
            int sl = base_slot + off;
            if (sl >= ring_slots) sl -= ring_slots;
            return sl;
        }
        return (lo + k_abs) % ring_slots;
    };

    auto fetch_h = [&](int k0, int k0_slot, uint4 (&reg)[4], const __half* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, d8 = (i & 15) * 8, k = k0 + t;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (k < nctx) {
                const int slot = wrap_slot(k0_slot, t, k);
                v = *reinterpret_cast<const uint4*>(ring + ((size_t) kvh * ring_slots + slot) * HD + d8);
            } else if (k < nkeys) {
                const float* bp = blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d8;
                const float4 f0 = *reinterpret_cast<const float4*>(bp);
                const float4 f1 = *reinterpret_cast<const float4*>(bp + 4);
                const uint2 u0 = df2_f4_to_u2_h4(f0.x, f0.y, f0.z, f0.w);
                const uint2 u1 = df2_f4_to_u2_h4(f1.x, f1.y, f1.z, f1.w);
                v = make_uint4(u0.x, u0.y, u1.x, u1.y);
            }
            reg[u] = v;
        }
    };
    auto put_k = [&](const uint4 (&reg)[4]) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, d8 = (i & 15) * 8;
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_V3 + d8 + 0]) = make_uint2(reg[u].x, reg[u].y);
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_V3 + d8 + 4]) = make_uint2(reg[u].z, reg[u].w);
        }
    };
    auto put_vt = [&](const uint4 (&reg)[4]) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, dg = i & 15;
            const int tc = t >> 3, t8 = t & 7;
            const __half* hv = reinterpret_cast<const __half*>(&reg[u]);
#pragma unroll
            for (int j = 0; j < 8; ++j) KV.Vt[((tc * 8 + j) * 16 + dg) * 8 + t8] = hv[j];
        }
    };

    int k0_slot = (lo + k_begin) % ring_slots;
    uint4 kvreg[4];
    fetch_h(k_begin, k0_slot, kvreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_k(kvreg);
        if (tid < 32) {
            const int k = k0 + tid;
            const int slot = wrap_slot(k0_slot, tid, k);
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[slot] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch_h(k0, k0_slot, kvreg, vring, vblk);
        __syncthreads();

        {
            float acc[2][2] = {};
#pragma unroll 1
            for (int d = 0; d < ((variant & 1) ? 0 : HD); d += 4) {
                uint2 qv[2], kv[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) qv[i] = *reinterpret_cast<const uint2*>(&Qs[(qg_s * 2 + i) * AS_V3 + d]);
#pragma unroll
                for (int j = 0; j < 2; ++j) kv[j] = *reinterpret_cast<const uint2*>(&KV.Ks[(kg_s * 2 + j) * AS_V3 + d]);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        acc[i][j] = df2_fdot2(qv[i].x, kv[j].x, acc[i][j]);
                        acc[i][j] = df2_fdot2(qv[i].y, kv[j].y, acc[i][j]);
                    }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int qi = qg_s * 2 + i, t = kg_s * 2 + j, k = k0 + t, row = qi >> 1;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
                    else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        __syncthreads();
        if (tid < 64) {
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
            {
                const float p0 = v[0] == -INFINITY ? 0.0f : __expf(v[0] - mn); psum += p0;
                const float p1 = v[1] == -INFINITY ? 0.0f : __expf(v[1] - mn); psum += p1;
                const float p2 = v[2] == -INFINITY ? 0.0f : __expf(v[2] - mn); psum += p2;
                const float p3 = v[3] == -INFINITY ? 0.0f : __expf(v[3] - mn); psum += p3;
                *reinterpret_cast<uint2*>(&Ps[qi * PS_V4_H + sub * 8 + 0]) = df2_f4_to_u2_h4(p0, p1, p2, p3);
            }
            {
                const float p4 = v[4] == -INFINITY ? 0.0f : __expf(v[4] - mn); psum += p4;
                const float p5 = v[5] == -INFINITY ? 0.0f : __expf(v[5] - mn); psum += p5;
                const float p6 = v[6] == -INFINITY ? 0.0f : __expf(v[6] - mn); psum += p6;
                const float p7 = v[7] == -INFINITY ? 0.0f : __expf(v[7] - mn); psum += p7;
                *reinterpret_cast<uint2*>(&Ps[qi * PS_V4_H + sub * 8 + 4]) = df2_f4_to_u2_h4(p4, p5, p6, p7);
            }
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();
        put_vt(kvreg);
        if (k0 + 32 < k_end) {
            const int next_slot = wrap_slot(k0_slot, 32, k0 + 32);
            fetch_h(k0 + 32, next_slot, kvreg, kring, kblk);
            k0_slot = next_slot;
        }
        __syncthreads();
        {
            const float2 c2 = *reinterpret_cast<const float2*>(&corr_s[qg_pv * 2]);
            const float cr[2] = {c2.x, c2.y};
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 1
            for (int tc = 0; tc < ((variant & 2) ? 0 : 4); ++tc) {
                const uint4 p0 = *reinterpret_cast<const uint4*>(&Ps[(qg_pv * 2 + 0) * PS_V4_H + tc * 8]);
                const uint4 p1 = *reinterpret_cast<const uint4*>(&Ps[(qg_pv * 2 + 1) * PS_V4_H + tc * 8]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint4 vv = *reinterpret_cast<const uint4*>(&KV.Vt[((tc * 8 + j) * 16 + dg_pv) * 8]);
                    O[0][j] = df2_fdot2(p0.x, vv.x, O[0][j]);
                    O[0][j] = df2_fdot2(p0.y, vv.y, O[0][j]);
                    O[0][j] = df2_fdot2(p0.z, vv.z, O[0][j]);
                    O[0][j] = df2_fdot2(p0.w, vv.w, O[0][j]);
                    O[1][j] = df2_fdot2(p1.x, vv.x, O[1][j]);
                    O[1][j] = df2_fdot2(p1.y, vv.y, O[1][j]);
                    O[1][j] = df2_fdot2(p1.z, vv.z, O[1][j]);
                    O[1][j] = df2_fdot2(p1.w, vv.w, O[1][j]);
                }
            }
        }
    }
    __syncthreads();
    if (tid < 16) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float* o = pbase + (size_t) (qg_pv * 2 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o) = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}

__global__ void attn_merge_v2_kernel(const float* __restrict__ part, const int32_t* __restrict__ anchor_pos, int window,
                                     int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int a = blockIdx.x;
    const int qgroup = a >> 5, qi = a & 31, d = threadIdx.x;
    const int row = qi >> 2, g = qi & 3;
    const int q_heads = gridDim.x / kDf2Rows;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + kDf2Rows;
    const int eff_chunk = (nkeys <= 512) ? 32 : 64;
    const int active_chunks = min(kDf2PartChunks, max(1, (nkeys + eff_chunk - 1) / eff_chunk));
    if (active_chunks <= 1) {
        const float* p = part + (size_t) a * 130;
        const float L = p[1];
        quant_block(L > 0.0f ? p[2 + d] / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq, xd);
        return;
    }
    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c) M = fmaxf(M, part[((size_t) c * gridDim.x + a) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        const float* p = part + ((size_t) c * gridDim.x + a) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    quant_block(L > 0.0f ? o / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq, xd);
}

template <int MAX_CHUNKS = kDf2PartChunks, int LARGE_CHUNK = 64>
__global__ void attn_merge_v3_kernel(const float* __restrict__ part, const int32_t* __restrict__ anchor_pos, int window,
                                     int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int a = blockIdx.x;                      // qgroup2 * 16 + qi2
    const int qgroup2 = a >> 4, qi2 = a & 15, d = threadIdx.x;
    const int row = qi2 >> 1, g2 = qi2 & 1;
    const int q_heads = gridDim.x / kDf2Rows;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + kDf2Rows;
    const int eff_chunk = (nkeys <= 512) ? 32 : LARGE_CHUNK;
    const int active_chunks = min(MAX_CHUNKS, max(1, (nkeys + eff_chunk - 1) / eff_chunk));
    if (active_chunks <= 1) {
        const float* p = part + (size_t) a * 130;
        const float L = p[1];
        quant_block(L > 0.0f ? p[2 + d] / L : 0.0f, (qgroup2 * 2 + g2) * (HD / 32) + (d >> 5), row, q_heads * HD, xq, xd);
        return;
    }
    float M = -INFINITY;
    for (int c = 0; c < active_chunks; ++c) M = fmaxf(M, part[((size_t) c * gridDim.x + a) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < active_chunks; ++c) {
        const float* p = part + ((size_t) c * gridDim.x + a) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    quant_block(L > 0.0f ? o / L : 0.0f, (qgroup2 * 2 + g2) * (HD / 32) + (d >> 5), row, q_heads * HD, xq, xd);
}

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

// 2-op exact signed-nibble SWAR for ggml Q4_0: unsigned nibble q in [0..15] -> signed int8 (q - 8) in [-8..7] with zero cross-byte carry.
__device__ __forceinline__ int q4_to_s8x4(uint32_t u) {
    return static_cast<int>((u + 0x78787878u) ^ 0x80808080u);
}

template <int R, bool FULL8>
__device__ __forceinline__ void df2_accum_q4_cols_swar(float (&acc)[R][8], const int4 (&w)[R], const float (&dw)[R],
                                                       const int4* __restrict__ xv, const float* __restrict__ xd,
                                                       int n_in, int nb, int st, int lane, int ncols) {
    if constexpr (FULL8) {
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
    } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            const float xs = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs, (float) isum, acc[r][c]);
            }
        }
    }
}

template <int WARPS, int UNR = 2, bool FULL8 = true>
__global__ void __launch_bounds__(WARPS * 32) gemm4_swar_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                                const float* __restrict__ xd, int n_in, int ncols) {
    constexpr int R = 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1);
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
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
            w[r] = make_int4(q4_to_s8x4(raw.x & 0x0F0F0F0Fu), q4_to_s8x4((raw.x >> 4) & 0x0F0F0F0Fu),
                             q4_to_s8x4(raw.y & 0x0F0F0F0Fu), q4_to_s8x4((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        df2_accum_q4_cols_swar<R, FULL8>(acc, w, dw, xv, xd, n_in, nb, st, lane, ncols);
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0);
}

template <int WARPS, int R, int UNR, bool FULL8 = true>
__global__ void __launch_bounds__(WARPS * 32) gemm4_rows_swar_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                                     const float* __restrict__ xd, int n_in, int ncols) {
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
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
            w[r] = make_int4(q4_to_s8x4(raw.x & 0x0F0F0F0Fu), q4_to_s8x4((raw.x >> 4) & 0x0F0F0F0Fu),
                             q4_to_s8x4(raw.y & 0x0F0F0F0Fu), q4_to_s8x4((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        df2_accum_q4_cols_swar<R, FULL8>(acc, w, dw, xv, xd, n_in, nb, st, lane, ncols);
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

// Universal single-barrier 18 KiB LDS Q4_0 SWAR kernel for n_in == 2048 (STRATA_DF2_Q4_FAST=1).
template <int WARPS, int R, bool FULL8>
__global__ void __launch_bounds__(WARPS * 32) gemm4_lds_k2048_kernel(
    Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int ncols) {
    constexpr int SUBS = 8 / R;
    __shared__ __align__(16) int4 s_xq[8][128];   // 16,384 B
    __shared__ float s_xd[8][64];                 //  2,048 B -> 18,432 B (18 KiB)

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int half_bi = lane >> 1;

    const int4* xv = reinterpret_cast<const int4*>(xq);
    if constexpr (FULL8) {
        constexpr int kStep = WARPS * 32;
#pragma unroll
        for (int i = tid; i < 8 * 128; i += kStep) s_xq[i >> 7][i & 127] = xv[i];
#pragma unroll
        for (int i = tid; i < 8 * 64; i += kStep) s_xd[i >> 6][i & 63] = xd[i];
    } else {
        const int tot_i4 = ncols * 128;
        for (int i = tid; i < tot_i4; i += WARPS * 32) s_xq[i >> 7][i & 127] = xv[i];
        const int tot_d = ncols * 64;
        for (int i = tid; i < tot_d; i += WARPS * 32) s_xd[i >> 6][i & 63] = xd[i];
    }
    __syncthreads();

    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    constexpr int nb = 64;
    const uint2* wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * 1024) + lane + sub * R * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + half_bi + sub * R * 16;

    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

#pragma unroll 1
    for (int st = 0; st < 4; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];
            w[r] = make_int4(q4_to_s8x4(raw.x & 0x0F0F0F0Fu), q4_to_s8x4((raw.x >> 4) & 0x0F0F0F0Fu),
                             q4_to_s8x4(raw.y & 0x0F0F0F0Fu), q4_to_s8x4((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (FULL8) {
            int4 x_cur = s_xq[0][st * 32 + lane];
            float xs_cur = s_xd[0][st * 16 + half_bi];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                int4 x_nxt{};
                float xs_nxt = 0.0f;
                if (c < 7) {
                    x_nxt = s_xq[c + 1][st * 32 + lane];
                    xs_nxt = s_xd[c + 1][st * 16 + half_bi];
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r].x, x_cur.x, 0);
                    isum = STRATA_DP4A(w[r].y, x_cur.y, isum);
                    isum = STRATA_DP4A(w[r].z, x_cur.z, isum);
                    isum = STRATA_DP4A(w[r].w, x_cur.w, isum);
                    acc[r][c] = fmaf(dw[r] * xs_cur, (float) isum, acc[r][c]);
                }
                if (c < 7) {
                    x_cur = x_nxt;
                    xs_cur = xs_nxt;
                }
            }
        } else if (ncols > 0) {
            int4 x_cur = s_xq[0][st * 32 + lane];
            float xs_cur = s_xd[0][st * 16 + half_bi];
            for (int c = 0; c < ncols; ++c) {
                int4 x_nxt{};
                float xs_nxt = 0.0f;
                if (c + 1 < ncols) {
                    x_nxt = s_xq[c + 1][st * 32 + lane];
                    xs_nxt = s_xd[c + 1][st * 16 + half_bi];
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r].x, x_cur.x, 0);
                    isum = STRATA_DP4A(w[r].y, x_cur.y, isum);
                    isum = STRATA_DP4A(w[r].z, x_cur.z, isum);
                    isum = STRATA_DP4A(w[r].w, x_cur.w, isum);
                    acc[r][c] = fmaf(dw[r] * xs_cur, (float) isum, acc[r][c]);
                }
                x_cur = x_nxt;
                xs_cur = xs_nxt;
            }
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

// LDS-staged dense GEMM (STRATA_DF2_GEMM_LDS=1 or STRATA_DF2_Q4_FAST=1, K >= 4096).
template <bool Q4, bool FULL8, bool SWAR = false>
__global__ void __launch_bounds__(128) gemm_rows_lds_k64_kernel(
    Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    constexpr int R = 2;
    __shared__ __align__(16) int4 s_xq[8][32];
    __shared__ float s_xd[8][16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int half_bi = lane >> 1;
    const int dc = tid >> 4, dbi = tid & 15;
    const int row_g = blockIdx.x * 8;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5, steps = nb >> 4;
    const int n_in_i4 = n_in >> 4;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    const uint8_t* wbase = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (size_t) (n_in >> 1) : (size_t) n_in);
    const __half* wd = sg.d + (size_t) row0 * nb + half_bi + warp * R * 16;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll 1
    for (int st = 0; st < steps; ++st) {
        if (FULL8 || warp < ncols) s_xq[warp][lane] = xv[(size_t) warp * n_in_i4 + st * 32];
        if (FULL8 || warp + 4 < ncols) s_xq[warp + 4][lane] = xv[(size_t) (warp + 4) * n_in_i4 + st * 32];
        if (FULL8 || dc < ncols) s_xd[dc][dbi] = xd[(size_t) dc * nb + st * 16 + dbi];
        int4 w[R];
        float dw[R];
        if constexpr (Q4) {
            const uint2* wq = reinterpret_cast<const uint2*>(wbase) + lane + warp * R * 32;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint2 raw = wq[(size_t) st * 256 + r * 32];
                if constexpr (SWAR) {
                    w[r] = make_int4(q4_to_s8x4(raw.x & 0x0F0F0F0Fu), q4_to_s8x4((raw.x >> 4) & 0x0F0F0F0Fu),
                                     q4_to_s8x4(raw.y & 0x0F0F0F0Fu), q4_to_s8x4((raw.y >> 4) & 0x0F0F0F0Fu));
                } else {
                    w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu),
                                     (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
                }
                dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
            }
        } else {
            const int4* wq = reinterpret_cast<const int4*>(wbase) + lane + warp * R * 32;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                w[r] = wq[(size_t) st * 256 + r * 32];
                dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
            }
        }
        __syncthreads();
        if constexpr (Q4 && SWAR) {
            if constexpr (FULL8) {
                int4 x_cur = s_xq[0][lane];
                float xs_cur = s_xd[0][half_bi];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int4 x_nxt{};
                    float xs_nxt = 0.0f;
                    if (c < 7) {
                        x_nxt = s_xq[c + 1][lane];
                        xs_nxt = s_xd[c + 1][half_bi];
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = STRATA_DP4A(w[r].x, x_cur.x, 0);
                        isum = STRATA_DP4A(w[r].y, x_cur.y, isum);
                        isum = STRATA_DP4A(w[r].z, x_cur.z, isum);
                        isum = STRATA_DP4A(w[r].w, x_cur.w, isum);
                        acc[r][c] = fmaf(dw[r] * xs_cur, (float) isum, acc[r][c]);
                    }
                    if (c < 7) {
                        x_cur = x_nxt;
                        xs_cur = xs_nxt;
                    }
                }
            } else if (ncols > 0) {
                int4 x_cur = s_xq[0][lane];
                float xs_cur = s_xd[0][half_bi];
                for (int c = 0; c < ncols; ++c) {
                    int4 x_nxt{};
                    float xs_nxt = 0.0f;
                    if (c + 1 < ncols) {
                        x_nxt = s_xq[c + 1][lane];
                        xs_nxt = s_xd[c + 1][half_bi];
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int isum = STRATA_DP4A(w[r].x, x_cur.x, 0);
                        isum = STRATA_DP4A(w[r].y, x_cur.y, isum);
                        isum = STRATA_DP4A(w[r].z, x_cur.z, isum);
                        isum = STRATA_DP4A(w[r].w, x_cur.w, isum);
                        acc[r][c] = fmaf(dw[r] * xs_cur, (float) isum, acc[r][c]);
                    }
                    x_cur = x_nxt;
                    xs_cur = xs_nxt;
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (!FULL8 && c >= ncols) break;
                const float xs = s_xd[c][half_bi];
                const int4 x = s_xq[c][lane];
                int xsum = 0;
                if constexpr (Q4) {
                    xsum = STRATA_DP4A(0x01010101, x.x, 0);
                    xsum = STRATA_DP4A(0x01010101, x.y, xsum);
                    xsum = STRATA_DP4A(0x01010101, x.z, xsum);
                    xsum = STRATA_DP4A(0x01010101, x.w, xsum);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r].x, x.x, 0);
                    isum = STRATA_DP4A(w[r].y, x.y, isum);
                    isum = STRATA_DP4A(w[r].z, x.z, isum);
                    isum = STRATA_DP4A(w[r].w, x.w, isum);
                    if constexpr (Q4) {
                        acc[r][c] = fmaf(dw[r] * xs, (float) (isum - 8 * xsum), acc[r][c]);
                    } else {
                        acc[r][c] = fmaf(dw[r] * xs, (float) isum, acc[r][c]);
                    }
                }
            }
        }
        __syncthreads();
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + warp * R);
}

// Q4_REPACK GEMM kernel (STRATA_DF2_Q4_REPACK=1):
// Tile [n_out / 4][K / 1024] = uint4[4 rows][32 lanes] + __half2[2 row-pairs][32 lanes] (2304 B/tile, 0 extra VRAM).
template <int WARPS, bool FULL8>
__global__ void __launch_bounds__(WARPS * 32) gemm4_repack_kernel(
    Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    constexpr int R = 4;
    __shared__ __align__(16) int4 s_xq[8][2][32];   // 8,192 B
    __shared__ float s_xd[8][32];                   // 1,024 B
    __shared__ float s_x8d[8][32];                  // 1,024 B -> 10,240 B total

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row_g = blockIdx.x * (WARPS * R);
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int n_steps = n_in >> 10;
    const int nb = n_in >> 5;
    const int n_in_i4 = n_in >> 4;
    const int tg = (row0 >> 2) + warp;
    const uint8_t* w_tg = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) tg * n_steps * 2304;
    const int4* xv = reinterpret_cast<const int4*>(xq);

    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    auto qsum_x8d = [&](const int4& x0, const int4& x1, float xs) -> float {
        int qsum = STRATA_DP4A(0x01010101, x0.x, 0);
        qsum = STRATA_DP4A(0x01010101, x0.y, qsum);
        qsum = STRATA_DP4A(0x01010101, x0.z, qsum);
        qsum = STRATA_DP4A(0x01010101, x0.w, qsum);
        qsum = STRATA_DP4A(0x01010101, x1.x, qsum);
        qsum = STRATA_DP4A(0x01010101, x1.y, qsum);
        qsum = STRATA_DP4A(0x01010101, x1.z, qsum);
        qsum = STRATA_DP4A(0x01010101, x1.w, qsum);
        return -8.0f * xs * (float) qsum;
    };

#pragma unroll 1
    for (int st = 0; st < n_steps; ++st) {
        if constexpr (WARPS == 4) {
            int4 x0_0{}, x1_0{}, x0_1{}, x1_1{};
            float xs_0 = 0.0f, xs_1 = 0.0f;
            const bool ld0 = FULL8 || (warp < ncols);
            const bool ld1 = FULL8 || ((warp + 4) < ncols);
            if (ld0) {
                const size_t base_i4 = (size_t) warp * n_in_i4 + (size_t) st * 64 + lane * 2;
                x0_0 = xv[base_i4 + 0];
                x1_0 = xv[base_i4 + 1];
                xs_0 = xd[(size_t) warp * nb + (size_t) st * 32 + lane];
            }
            if (ld1) {
                const size_t base_i4 = (size_t) (warp + 4) * n_in_i4 + (size_t) st * 64 + lane * 2;
                x0_1 = xv[base_i4 + 0];
                x1_1 = xv[base_i4 + 1];
                xs_1 = xd[(size_t) (warp + 4) * nb + (size_t) st * 32 + lane];
            }
            if (st > 0) __syncthreads();
            if (ld0) {
                s_xq[warp][0][lane] = x0_0;
                s_xq[warp][1][lane] = x1_0;
                s_xd[warp][lane] = xs_0;
                s_x8d[warp][lane] = qsum_x8d(x0_0, x1_0, xs_0);
            }
            if (ld1) {
                s_xq[warp + 4][0][lane] = x0_1;
                s_xq[warp + 4][1][lane] = x1_1;
                s_xd[warp + 4][lane] = xs_1;
                s_x8d[warp + 4][lane] = qsum_x8d(x0_1, x1_1, xs_1);
            }
        } else {
            if (st > 0) __syncthreads();
            for (int base_c = 0; base_c < (FULL8 ? 8 : ncols); base_c += 4) {
                const int c0 = base_c + warp;
                const int c1 = base_c + warp + 2;
                const bool ld0 = FULL8 || (c0 < ncols);
                const bool ld1 = FULL8 || (c1 < ncols);
                int4 x0_0{}, x1_0{}, x0_1{}, x1_1{};
                float xs_0 = 0.0f, xs_1 = 0.0f;
                if (ld0) {
                    const size_t base_i4 = (size_t) c0 * n_in_i4 + (size_t) st * 64 + lane * 2;
                    x0_0 = xv[base_i4 + 0];
                    x1_0 = xv[base_i4 + 1];
                    xs_0 = xd[(size_t) c0 * nb + (size_t) st * 32 + lane];
                }
                if (ld1) {
                    const size_t base_i4 = (size_t) c1 * n_in_i4 + (size_t) st * 64 + lane * 2;
                    x0_1 = xv[base_i4 + 0];
                    x1_1 = xv[base_i4 + 1];
                    xs_1 = xd[(size_t) c1 * nb + (size_t) st * 32 + lane];
                }
                if (ld0) {
                    s_xq[c0][0][lane] = x0_0;
                    s_xq[c0][1][lane] = x1_0;
                    s_xd[c0][lane] = xs_0;
                    s_x8d[c0][lane] = qsum_x8d(x0_0, x1_0, xs_0);
                }
                if (ld1) {
                    s_xq[c1][0][lane] = x0_1;
                    s_xq[c1][1][lane] = x1_1;
                    s_xd[c1][lane] = xs_1;
                    s_x8d[c1][lane] = qsum_x8d(x0_1, x1_1, xs_1);
                }
            }
        }

        const uint8_t* tile = w_tg + (size_t) st * 2304;
        const uint4* wn = reinterpret_cast<const uint4*>(tile);
        const __half2* ws = reinterpret_cast<const __half2*>(tile + 2048);
        uint4 raw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) raw[r] = wn[r * 32 + lane];
        const __half2 sc0 = ws[lane];
        const __half2 sc1 = ws[32 + lane];
        __syncthreads();

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (!FULL8 && c >= ncols) break;
            int isum[R] = {0, 0, 0, 0};
            {
                const int4 x0 = s_xq[c][0][lane];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    isum[r] = STRATA_DP4A(static_cast<int>(raw[r].x & 0x0F0F0F0Fu), x0.x, isum[r]);
                    isum[r] = STRATA_DP4A(static_cast<int>(raw[r].y & 0x0F0F0F0Fu), x0.y, isum[r]);
                    isum[r] = STRATA_DP4A(static_cast<int>(raw[r].z & 0x0F0F0F0Fu), x0.z, isum[r]);
                    isum[r] = STRATA_DP4A(static_cast<int>(raw[r].w & 0x0F0F0F0Fu), x0.w, isum[r]);
                }
            }
            {
                const int4 x1 = s_xq[c][1][lane];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    isum[r] = STRATA_DP4A(static_cast<int>((raw[r].x >> 4) & 0x0F0F0F0Fu), x1.x, isum[r]);
                    isum[r] = STRATA_DP4A(static_cast<int>((raw[r].y >> 4) & 0x0F0F0F0Fu), x1.y, isum[r]);
                    isum[r] = STRATA_DP4A(static_cast<int>((raw[r].z >> 4) & 0x0F0F0F0Fu), x1.z, isum[r]);
                    isum[r] = STRATA_DP4A(static_cast<int>((raw[r].w >> 4) & 0x0F0F0F0Fu), x1.w, isum[r]);
                }
            }
            const float xs = s_xd[c][lane];
            const float x8d = s_x8d[c][lane];
            const float2 dw01 = __half22float2(sc0);
            const float2 dw23 = __half22float2(sc1);
            acc[0][c] = fmaf(dw01.x, fmaf(xs, (float) isum[0], x8d), acc[0][c]);
            acc[1][c] = fmaf(dw01.y, fmaf(xs, (float) isum[1], x8d), acc[1][c]);
            acc[2][c] = fmaf(dw23.x, fmaf(xs, (float) isum[2], x8d), acc[2][c]);
            acc[3][c] = fmaf(dw23.y, fmaf(xs, (float) isum[3], x8d), acc[3][c]);
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + warp * 4);
}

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

// Exact bit-parallel conversion of four 4-bit unsigned nibbles q in [0..15] (in bytes 0..3) to signed int8 (q - 8) in [-8..7].
__device__ __forceinline__ uint32_t df2_u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}
#endif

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
                                  int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT x = x_;
    const float* DF2_PDL_RESTRICT dyn = dyn_;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + lane, groups = H / group;
    const float b0 = base[c];
    const float b1 = (b > 0) ? base[H + c] : 0.0f;
    pdl_wait();
    float acc = (b0 + dyn[(size_t) b * dyn_stride + c / group]) * x[(size_t) b * H + c];
    if (b > 0) {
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
                                                              float eps, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT x = x_;
    const float* DF2_PDL_RESTRICT dyn = dyn_;
    float* DF2_PDL_RESTRICT h = h_;
    float* DF2_PDL_RESTRICT xn = xn_;
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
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
                if (b - o < 0) continue;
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

// Per-stream deterministic partial-sum scratch (no runtime allocation; graph-capturable) for STRATA_DF2_CONV_FAST.
__device__ float g_df2_conv_ss[64][8][8];

static int df2_conv_fast_slot(void* stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        (void) cudaGetLastError();
        return -1;
    }
    static std::mutex mu;
    static cudaStream_t slots[16][64]{};
    static int count[16]{};
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < count[dev]; ++i) {
        if (slots[dev][i] == s) return i;
    }
    if (count[dev] >= 64) return -1;
    const int idx = count[dev]++;
    slots[dev][idx] = s;
    return idx;
}

template <int GROUP_FIXED>
__global__ void __launch_bounds__(256) conv_rms_part_kernel(
    const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
    float* __restrict__ h, int H, int group, int splits, int slot) {
    const int sb = blockIdx.x, b = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = H >> 5;
    const int blk0 = (nb * sb) / splits;
    const int blk1 = (nb * (sb + 1)) / splits;
    const int groups = (GROUP_FIXED == 16) ? (H >> 4) : (GROUP_FIXED > 0 ? (H / GROUP_FIXED) : (H / group));
    __shared__ float red[8];
    float ss = 0.0f;
    for (int blk = blk0 + warp; blk < blk1; blk += 8) {
        const int c = blk * 32 + lane;
        const int grp = (GROUP_FIXED == 16) ? (c >> 4) : (GROUP_FIXED > 0 ? (c / GROUP_FIXED) : (c / group));
        float acc = 0.0f;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            if (b - o < 0) continue;
            const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + grp];
            acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
        }
        const float v = h[(size_t) b * H + c] + acc;
        h[(size_t) b * H + c] = v;
        ss += v * v;
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[w];
        g_df2_conv_ss[slot][b][sb] = tot;
    }
}

__global__ void __launch_bounds__(256) conv_rms_quant_tail_kernel(
    const float* __restrict__ h, const float* __restrict__ gamma, float* __restrict__ xn, int H, float eps,
    int8_t* __restrict__ xq, float* __restrict__ xd, int splits, int slot) {
    const int sb = blockIdx.x, b = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nb = H >> 5;
    const int blk0 = (nb * sb) / splits;
    const int blk1 = (nb * (sb + 1)) / splits;
    float tot = 0.0f;
    for (int s = 0; s < splits; ++s) tot += g_df2_conv_ss[slot][b][s];
    const float scale = rsqrtf(tot / (float) H + eps);
    for (int blk = blk0 + warp; blk < blk1; blk += 8) {
        const int c = blk * 32 + lane;
        const float y = h[(size_t) b * H + c] * scale * gamma[c];
        if (xn) xn[(size_t) b * H + c] = y;
        quant_block(y, blk, b, H, xq, xd);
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

// 64-thread register NeoX RoPE norm_rope_qk_v2_kernel (STRATA_DF2_CTX_FUSE=1): 0 y[128] LDS, 1 barrier, 0-ULP bit-exact.
__global__ void norm_rope_qk_v2_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ gq, const float* __restrict__ gk,
                                       const float* __restrict__ table, float* __restrict__ qo, float* __restrict__ ko, int q_heads, int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* in = isq ? q : k;
    const float* gamma = isq ? gq : gk;
    float* out = isq ? qo : ko;
    __shared__ float red[4];
    const size_t base = ((size_t) r * heads + h) * HD;
    const float x0 = in[base + d];
    const float x1 = in[base + d + 64];
    const float ss0 = df2_wave_sum(x0 * x0);
    const float ss1 = df2_wave_sum(x1 * x1);
    const int warp = d >> 5, lane = d & 31;
    if (lane == 0) {
        red[warp] = ss0;
        red[warp + 2] = ss1;
    }
    __syncthreads();
    const float inv_rms = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps);
    const float v0 = x0 * inv_rms * gamma[d];
    const float v1 = x1 * inv_rms * gamma[d + 64];
    const float c = table[(r * 2 + 0) * 64 + d], sn = table[(r * 2 + 1) * 64 + d];
    out[base + d] = v0 * c - v1 * sn;
    out[base + d + 64] = v1 * c + v0 * sn;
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
__global__ void kv_ring_bf16_kernel(const float* kin_, const float* vin_, const float* gk, const int32_t* pos_,
                                    const float* table_, uint16_t* kring_, uint16_t* vring_, int slots, int heads, float eps,
                                    int64_t* tag_, const int32_t* epoch_ptr_) {
#if STRATA_DF2_TC_SM80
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
    const __nv_bfloat16 kb = __float2bfloat16_rn(kval);
    const __nv_bfloat16 vb = __float2bfloat16_rn(vval);
    uint16_t ku, vu;
    memcpy(&ku, &kb, 2);
    memcpy(&vu, &vb, 2);
    pdl_trigger();
    kring[at] = ku;
    vring[at] = vu;
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
#else
    (void) kin_; (void) vin_; (void) gk; (void) pos_; (void) table_; (void) kring_; (void) vring_;
    (void) slots; (void) heads; (void) eps; (void) tag_; (void) epoch_ptr_;
#endif
}

__device__ __forceinline__ void df2_ring_store(float* dst, size_t at, float v) { dst[at] = v; }
__device__ __forceinline__ void df2_ring_store(__half* dst, size_t at, float v) { dst[at] = __float2half(v); }

__global__ void kv_ring_f16_kernel(const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk,
                                   const int32_t* __restrict__ pos, const float* __restrict__ table, __half* __restrict__ kring,
                                   __half* __restrict__ vring, int slots, int heads, float eps, int64_t* __restrict__ tag,
                                   const int32_t* __restrict__ epoch_ptr) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = df2_wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gk[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    df2_ring_store(kring, at, d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn);
    df2_ring_store(vring, at, vin[((size_t) r * heads + h) * HD + d]);
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

template <typename RingT>
struct Df2CtxLayerPtrs {
    const float* gk[8];
    RingT* kring[8];
    RingT* vring[8];
};

// All-layer 64-thread pure-register NeoX RoPE + KV ring write (STRATA_DF2_CTX_FUSE=1).
template <typename RingT>
__global__ void kv_ring_all_layers_kernel(const float* __restrict__ kv_out, Df2CtxLayerPtrs<RingT> ptrs,
                                          const int32_t* __restrict__ pos, const float* __restrict__ table,
                                          int slots, int n_layers, int heads, float eps,
                                          int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr) {
    const int r = blockIdx.x, lh = blockIdx.y, d = threadIdx.x;
    const int l = lh / heads, h = lh % heads;
    const int kv_dim = heads * HD;
    const size_t row_base = (size_t) r * (2 * n_layers * kv_dim) + (size_t) l * 2 * kv_dim + (size_t) h * HD;
    __shared__ float red[4];
    const float x0 = kv_out[row_base + d];
    const float x1 = kv_out[row_base + d + 64];
    const float v0 = kv_out[row_base + kv_dim + d];
    const float v1 = kv_out[row_base + kv_dim + d + 64];
    const float ss0 = df2_wave_sum(x0 * x0);
    const float ss1 = df2_wave_sum(x1 * x1);
    const int warp = d >> 5, lane = d & 31;
    if (lane == 0) {
        red[warp] = ss0;
        red[warp + 2] = ss1;
    }
    __syncthreads();
    const float inv_rms = rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps);
    const float* gk = ptrs.gk[l];
    const float k0 = x0 * inv_rms * gk[d];
    const float k1 = x1 * inv_rms * gk[d + 64];
    const float c = table[(r * 2 + 0) * 64 + d], sn = table[(r * 2 + 1) * 64 + d];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    df2_ring_store(ptrs.kring[l], at, k0 * c - k1 * sn);
    df2_ring_store(ptrs.kring[l], at + 64, k1 * c + k0 * sn);
    df2_ring_store(ptrs.vring[l], at, v0);
    df2_ring_store(ptrs.vring[l], at + 64, v1);
    if (tag != nullptr && l == 0 && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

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

// Q4_REPACK converter: GGML Q4_0 [n_out, n_in] -> [n_out/4][n_in/1024] tiles of uint4[4][32] + __half2[2][32] (0 extra bytes).
__global__ void q4_repack_kernel(const uint8_t* __restrict__ blocks, uint8_t* __restrict__ out, int n_out, int n_in) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int n_steps = n_in >> 10;
    const int nb = n_in >> 5;
    const int64_t total_lanes = (int64_t) (n_out >> 2) * n_steps * 32;
    if (tid >= total_lanes) return;
    const int lane = (int) (tid & 31);
    const int64_t tile_idx = tid >> 5;
    const int st = (int) (tile_idx % n_steps);
    const int tg = (int) (tile_idx / n_steps);
    const int blk_idx = st * 32 + lane;
    uint8_t* tile = out + tile_idx * 2304;
    uint4* wn = reinterpret_cast<uint4*>(tile);
    __half2* ws = reinterpret_cast<__half2*>(tile + 2048);
    uint16_t d_bits[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint8_t* src = blocks + ((int64_t) (tg * 4 + r) * nb + blk_idx) * 18;
        d_bits[r] = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src + 2);
        const uint32_t w0 = (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
        const uint32_t w1 = (uint32_t) p16[2] | ((uint32_t) p16[3] << 16);
        const uint32_t w2 = (uint32_t) p16[4] | ((uint32_t) p16[5] << 16);
        const uint32_t w3 = (uint32_t) p16[6] | ((uint32_t) p16[7] << 16);
        wn[r * 32 + lane] = make_uint4(w0, w1, w2, w3);
    }
    ws[0 * 32 + lane] = __halves2half2(__ushort_as_half(d_bits[0]), __ushort_as_half(d_bits[1]));
    ws[1 * 32 + lane] = __halves2half2(__ushort_as_half(d_bits[2]), __ushort_as_half(d_bits[3]));
}

// ---- top-16
constexpr int TK_CHUNK_MAX = 4096;
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

__global__ void topk_part_kernel(const float* logits_, int n, float* cval_, int32_t* cidx_) {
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
        const float lv = (c0 + i < c1) ? logits[(size_t) row * n + c0 + i] : -INFINITY;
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

// Parallel warp/block bitonic top-16 helpers (used by STRATA_DF2_FULL_LSE, HEAD_FUSED_TOPK, HEAD_REPACK, HEAD_REPACK_V2).
template <int O>
__device__ __forceinline__ void df2_bitonic_step(float& v, int& ix, bool want_better) {
    const float ov = s26ts::xmov<O>(v);
    const int oi = df2_xmov_i32<O>(ix);
    const bool do_swap = want_better ? better(ov, oi, v, ix) : better(v, ix, ov, oi);
    if (do_swap) { v = ov; ix = oi; }
}

__device__ __forceinline__ void df2_sort32_asc(float& v, int& ix, int lane) {
    df2_bitonic_step<1>(v, ix, ((lane & 1) != 0) ^ ((lane & 2) != 0));
    df2_bitonic_step<2>(v, ix, ((lane & 2) != 0) ^ ((lane & 4) != 0));
    df2_bitonic_step<1>(v, ix, ((lane & 1) != 0) ^ ((lane & 4) != 0));
    df2_bitonic_step<4>(v, ix, ((lane & 4) != 0) ^ ((lane & 8) != 0));
    df2_bitonic_step<2>(v, ix, ((lane & 2) != 0) ^ ((lane & 8) != 0));
    df2_bitonic_step<1>(v, ix, ((lane & 1) != 0) ^ ((lane & 8) != 0));
    df2_bitonic_step<8>(v, ix, ((lane & 8) != 0) ^ ((lane & 16) != 0));
    df2_bitonic_step<4>(v, ix, ((lane & 4) != 0) ^ ((lane & 16) != 0));
    df2_bitonic_step<2>(v, ix, ((lane & 2) != 0) ^ ((lane & 16) != 0));
    df2_bitonic_step<1>(v, ix, ((lane & 1) != 0) ^ ((lane & 16) != 0));
    df2_bitonic_step<16>(v, ix, (lane & 16) != 0);
    df2_bitonic_step<8>(v, ix, (lane & 8) != 0);
    df2_bitonic_step<4>(v, ix, (lane & 4) != 0);
    df2_bitonic_step<2>(v, ix, (lane & 2) != 0);
    df2_bitonic_step<1>(v, ix, (lane & 1) != 0);
}

__device__ __forceinline__ void df2_bitonic_merge16_desc_from_pair(float& cv, int& ci, int lane) {
    df2_bitonic_step<16>(cv, ci, lane < 16);
    df2_bitonic_step<8>(cv, ci, (lane & 8) == 0);
    df2_bitonic_step<4>(cv, ci, (lane & 4) == 0);
    df2_bitonic_step<2>(cv, ci, (lane & 2) == 0);
    df2_bitonic_step<1>(cv, ci, (lane & 1) == 0);
}

__device__ __forceinline__ void df2_reduce8_top16(float* sv, int* si, float av, int ai, int subwarp, int lane) {
    if (lane < 16) { sv[subwarp * 16 + lane] = av; si[subwarp * 16 + lane] = ai; }
    __syncthreads();
    if (subwarp < 4) {
        float cv = (lane < 16) ? sv[subwarp * 16 + lane] : sv[(subwarp + 4) * 16 + (31 - lane)];
        int ci = (lane < 16) ? si[subwarp * 16 + lane] : si[(subwarp + 4) * 16 + (31 - lane)];
        df2_bitonic_merge16_desc_from_pair(cv, ci, lane);
        if (lane < 16) { sv[subwarp * 16 + lane] = cv; si[subwarp * 16 + lane] = ci; }
    }
    __syncthreads();
    if (subwarp < 2) {
        float cv = (lane < 16) ? sv[subwarp * 16 + lane] : sv[(subwarp + 2) * 16 + (31 - lane)];
        int ci = (lane < 16) ? si[subwarp * 16 + lane] : si[(subwarp + 2) * 16 + (31 - lane)];
        df2_bitonic_merge16_desc_from_pair(cv, ci, lane);
        if (lane < 16) { sv[subwarp * 16 + lane] = cv; si[subwarp * 16 + lane] = ci; }
    }
    __syncthreads();
    if (subwarp == 0) {
        float cv = (lane < 16) ? sv[lane] : sv[16 + (31 - lane)];
        int ci = (lane < 16) ? si[lane] : si[16 + (31 - lane)];
        df2_bitonic_merge16_desc_from_pair(cv, ci, lane);
        if (lane < 16) { sv[lane] = cv; si[lane] = ci; }
    }
    __syncthreads();
}

__device__ __forceinline__ bool df2_any_sync(int pred) {
#if defined(__HIPCC__)
    return __any(pred) != 0;
#else
    return __any_sync(0xffffffffu, pred) != 0;
#endif
}

template <bool FULL_LSE = false>
__global__ void topk_part_fast_kernel(const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx,
                                      float* __restrict__ blk_m_l = nullptr) {
    __shared__ float sv[8 * 16];
    __shared__ int si[8 * 16];
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int subwarp = tid >> 5, lane = tid & 31;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);

    float av = -INFINITY;
    int ai = 0x7fffffff;
    float tm = -INFINITY, tl = 0.0f;
    for (int base_blk = c0; base_blk < c1; base_blk += 256) {
        const int idx = base_blk + tid;
        const float raw = (idx < c1) ? logits[(size_t) row * n + idx] : -INFINITY;
        const bool ok = (idx < c1) && (raw > -INFINITY);
        if constexpr (FULL_LSE) {
            if (ok) df2_lse_accum_sample(tm, tl, raw);
        }
        float mv = ok ? raw : -INFINITY;
        int mi = ok ? idx : 0x7fffffff;
        const float tv = __shfl_sync(0xffffffffu, av, 15, 32);
        const int ti = __shfl_sync(0xffffffffu, ai, 15, 32);
        if (df2_any_sync(better(mv, mi, tv, ti) ? 1 : 0)) {
            df2_sort32_asc(mv, mi, lane);
            float cv = (lane < 16) ? av : mv;
            int ci = (lane < 16) ? ai : mi;
            df2_bitonic_merge16_desc_from_pair(cv, ci, lane);
            if (lane < 16) { av = cv; ai = ci; }
        }
    }
    df2_reduce8_top16(sv, si, av, ai, subwarp, lane);
    if (tid < 16) {
        const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + tid;
        const float v = sv[tid];
        const int ix = si[tid];
        const bool ok = (ix >= 0 && ix < n && v > -INFINITY);
        cval[o] = ok ? v : -INFINITY;
        cidx[o] = ok ? ix : -1;
    }
    if constexpr (FULL_LSE) {
        __syncthreads();
        df2_lse_wave_reduce(tm, tl);
        if (lane == 0) {
            sv[subwarp * 2 + 0] = tm;
            sv[subwarp * 2 + 1] = tl;
        }
        __syncthreads();
        if (tid == 0) {
            float bm = sv[0];
            float bl = sv[1];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                df2_lse_merge_step(bm, bl, sv[w * 2 + 0], sv[w * 2 + 1]);
            }
            const size_t o_ml = ((size_t) row * kDf2TopBlocks + blk) * 2;
            blk_m_l[o_ml + 0] = bm;
            blk_m_l[o_ml + 1] = bl;
        }
    } else {
        (void) tm;
        (void) tl;
        (void) blk_m_l;
    }
}

template <int NBLOCKS>
__global__ void topk_merge_fast_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx, const int32_t* __restrict__ idx_map,
                                       int n, float* __restrict__ val, int32_t* __restrict__ tok,
                                       const float* __restrict__ blk_m_l = nullptr, float* __restrict__ full_lse = nullptr) {
    static_assert(NBLOCKS >= 16 && (NBLOCKS % 8) == 0, "NBLOCKS must be a positive multiple of 8 (>= 16)");
    __shared__ float sv[8 * 16];
    __shared__ int si[8 * 16];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int subwarp = tid >> 5, lane = tid & 31;
    const size_t row_off = (size_t) row * (NBLOCKS * kDf2TopK);
    const float* pv = cval + row_off;
    const int32_t* pi = cidx + row_off;

    auto load_elem = [&](int pos, float& outv, int& outi) {
        const float v = pv[pos];
        const int ix = pi[pos];
        const bool ok = (ix >= 0 && ix < n && v > -INFINITY);
        outv = ok ? v : -INFINITY;
        outi = ok ? ix : 0x7fffffff;
    };

    const int b0 = subwarp * (NBLOCKS / 8);
    float fv, rv;
    int fi, ri;
    load_elem((lane < 16 ? b0 : b0 + 1) * 16 + (lane < 16 ? lane : (31 - lane)), fv, fi);
    df2_bitonic_merge16_desc_from_pair(fv, fi, lane);
    for (int b = 2; b < NBLOCKS / 8; ++b) {
        load_elem((b0 + b) * 16 + (31 - lane), rv, ri);
        float cv = (lane < 16) ? fv : rv;
        int ci = (lane < 16) ? fi : ri;
        df2_bitonic_merge16_desc_from_pair(cv, ci, lane);
        if (lane < 16) { fv = cv; fi = ci; }
    }
    df2_reduce8_top16(sv, si, fv, fi, subwarp, lane);
    if (tid < 16) {
        const float v = sv[tid];
        const int ix = si[tid];
        const bool ok = (ix >= 0 && ix < n && v > -INFINITY);
        val[row * kDf2TopK + tid] = ok ? v : -INFINITY;
        tok[row * kDf2TopK + tid] = ok ? (idx_map ? idx_map[ix] : ix) : 0;
    }
    if (subwarp == 0 && blk_m_l != nullptr && full_lse != nullptr) {
        const float* ml = blk_m_l + (size_t) row * NBLOCKS * 2;
        float lm = -INFINITY;
        float ll = 0.0f;
        for (int b = lane; b < NBLOCKS; b += 32) {
            df2_lse_merge_step(lm, ll, ml[(size_t) b * 2 + 0], ml[(size_t) b * 2 + 1]);
        }
        df2_lse_wave_reduce(lm, ll);
        if (lane == 0) {
            full_lse[row] = (lm > -INFINITY && ll > 0.0f) ? (lm + logf(ll)) : -INFINITY;
        }
    }
}

constexpr int kDf2HeadFusedBlocks = 240;

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
struct Df2Q6ExactDec {
    int vi0, vi1, sc0, sc1;
    float d;
};

__device__ __forceinline__ Df2Q6ExactDec df2_load_q6_exact_dec(
    const uint8_t* b, int ql_off, int qh_off, int sc_base, int sc_byte, int vh_shift) {
    const uint32_t vl = df2_ld32_b2_nt(b + ql_off);
    const uint32_t vh = df2_ld32_b2_nt(b + qh_off) >> vh_shift;
    const uint32_t sc0_w = df2_ld32_b2_nt(b + sc_base);
    const uint32_t sc1_w = df2_ld32_b2_nt(b + sc_base + 4);
    const uint16_t d_bits = ((reinterpret_cast<uintptr_t>(b) & 2u) != 0u)
                                ? static_cast<uint16_t>(df2_nt_ld32(reinterpret_cast<const uint32_t*>(b + 206)) >> 16)
                                : df2_nt_ld16(reinterpret_cast<const uint16_t*>(b + 208));
    Df2Q6ExactDec r;
    r.vi0 = static_cast<int>((((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
    r.vi1 = static_cast<int>(((((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
    r.sc0 = static_cast<int>(static_cast<int8_t>((sc0_w >> (8 * sc_byte)) & 0xffu));
    r.sc1 = static_cast<int>(static_cast<int8_t>((sc1_w >> (8 * sc_byte)) & 0xffu));
    r.d = __half2float(__ushort_as_half(d_bits));
    return r;
}

// Opt-in Wave32 RDNA LDS-staged Q6_K draft head projection (STRATA_DF2_HEAD_RDNA=1).
template <int NC, int R, bool BPR8>
__global__ void __launch_bounds__(256) df2_head_rdna_q6k_kernel(
    const uint8_t* __restrict__ w, const Df2Q81Block* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "df2_head_rdna_q6k_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "df2_head_rdna_q6k_kernel supports R=1 or 2");
    extern __shared__ int4 df2_q6_smem[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row_base = (static_cast<int>(blockIdx.x) * 8 + wave) * R;
    const int nsb = BPR8 ? 8 : (n_in / 256);
    const int xs = nsb * 8;

    int* s_qs = reinterpret_cast<int*>(df2_q6_smem);
    float* s_d8 = reinterpret_cast<float*>(s_qs + NC * xs * 8);
    const int q_t = tid & 7;
    const int total_q8 = NC * xs;
    for (int idx = tid >> 3; idx < total_q8; idx += 32) {
        const Df2Q81Block* src = x + idx;
        s_qs[idx * 8 + q_t] = reinterpret_cast<const int*>(src->qs)[q_t];
        if (q_t == 0) s_d8[idx] = __low2float(src->ds);
    }
    __syncthreads();

    if (row_base >= n_out) return;

    const int bq8_offset = 4 * (lane >> 4) + ((lane >> 3) & 1);
    const int qi = lane & 7;
    const int ql_off = 4 * lane;
    const int qh_off = 128 + 4 * (8 * (lane >> 4) + qi);
    const int sc_base = 192 + 8 * (lane >> 4);
    const int sc_byte = (lane >> 2) & 3;
    const int vh_shift = 2 * ((lane >> 3) & 1);

    bool valid[R];
    const uint8_t* wr[R];
    float total[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_base + r;
        valid[r] = row < n_out;
        wr[r] = w + static_cast<size_t>(valid[r] ? row : 0) * nsb * 210;
#pragma unroll
        for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
    }

    if constexpr (BPR8) {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            Df2Q6ExactDec w0[R], w1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    w0[r] = df2_load_q6_exact_dec(wr[r] + static_cast<size_t>(vw) * 210,
                                                  ql_off, qh_off, sc_base, sc_byte, vh_shift);
                    w1[r] = df2_load_q6_exact_dec(wr[r] + static_cast<size_t>(vw + 4) * 210,
                                                  ql_off, qh_off, sc_base, sc_byte, vh_shift);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int col_base = c * 64 + vw * 8 + bq8_offset;
                const int u0a = s_qs[col_base * 8 + qi];
                const int u1a = s_qs[(col_base + 2) * 8 + qi];
                const float d8a_0 = s_d8[col_base];
                const float d8a_1 = s_d8[col_base + 2];
                float sa[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        const int dp0 = __mul24(STRATA_DP4A(w0[r].vi0, u0a, 0), w0[r].sc0);
                        const int dp1 = __mul24(STRATA_DP4A(w0[r].vi1, u1a, 0), w0[r].sc1);
                        float sumf = fmaf(d8a_0, static_cast<float>(dp0), 0.0f);
                        sumf = fmaf(d8a_1, static_cast<float>(dp1), sumf);
                        sa[r] = fmaf(w0[r].d, sumf, 0.0f);
                    }
                }
                const int u0b = s_qs[(col_base + 32) * 8 + qi];
                const int u1b = s_qs[(col_base + 34) * 8 + qi];
                const float d8b_0 = s_d8[col_base + 32];
                const float d8b_1 = s_d8[col_base + 34];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        const int dp0 = __mul24(STRATA_DP4A(w1[r].vi0, u0b, 0), w1[r].sc0);
                        const int dp1 = __mul24(STRATA_DP4A(w1[r].vi1, u1b, 0), w1[r].sc1);
                        float sumf = fmaf(d8b_0, static_cast<float>(dp0), 0.0f);
                        sumf = fmaf(d8b_1, static_cast<float>(dp1), sumf);
                        sa[r] = fmaf(w1[r].d, sumf, sa[r]);
                        total[r][c] = (vw == 0) ? sa[r] : (total[r][c] + sa[r]);
                    }
                }
            }
        }
    } else {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            float sa[R][NC];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) sa[r][c] = 0.0f;
            for (int kbx = vw; kbx < nsb; kbx += 4) {
                Df2Q6ExactDec wd[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        wd[r] = df2_load_q6_exact_dec(wr[r] + static_cast<size_t>(kbx) * 210,
                                                      ql_off, qh_off, sc_base, sc_byte, vh_shift);
                    }
                }
                const int q8_base = kbx * 8 + bq8_offset;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int idx0 = c * xs + q8_base;
                    const int u0 = s_qs[idx0 * 8 + qi];
                    const int u1 = s_qs[(idx0 + 2) * 8 + qi];
                    const float d8_0 = s_d8[idx0];
                    const float d8_1 = s_d8[idx0 + 2];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (valid[r]) {
                            const int dp0 = __mul24(STRATA_DP4A(wd[r].vi0, u0, 0), wd[r].sc0);
                            const int dp1 = __mul24(STRATA_DP4A(wd[r].vi1, u1, 0), wd[r].sc1);
                            float sumf = fmaf(d8_0, static_cast<float>(dp0), 0.0f);
                            sumf = fmaf(d8_1, static_cast<float>(dp1), sumf);
                            sa[r][c] = fmaf(wd[r].d, sumf, sa[r][c]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    total[r][c] = (vw == 0) ? sa[r][c] : (total[r][c] + sa[r][c]);
                }
        }
    }

    constexpr int P = s26ts::pow2_ceil(NC);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!valid[r]) continue;
        float v[P];
#pragma unroll
        for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
        for (int c = NC; c < P; ++c) v[c] = 0.0f;
        const float sum = s26ts::tsum<P>(v, lane);
        const int c = s26ts::tsum_token<P>(lane);
        if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
            y[static_cast<size_t>(c) * n_out + (row_base + r)] = sum;
        }
    }
#endif
}

// Persistent Wave32 RDNA head GEMV + per-CTA top-16 selection (STRATA_DF2_HEAD_FUSED_TOPK=1).
template <int TYPE, int NC = 7, bool FULL_LSE = false>
__global__ void __launch_bounds__(256) head_fused_topk_kernel(
    const void* __restrict__ w_raw, const void* __restrict__ x_q8_1, int n_out,
    float* __restrict__ cval, int32_t* __restrict__ cidx, float* __restrict__ blk_m_l = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w_raw; (void) x_q8_1; (void) n_out; (void) cval; (void) cidx; (void) blk_m_l;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "NC must be in 1..8");
    constexpr int R = 2;
    constexpr int kBlocksPerRow = 64;   // 2048 / 32
    constexpr int kAuxBlocks = (TYPE == 14) ? 1 : kBlocksPerRow;
    __shared__ int s_qs[NC][kBlocksPerRow][9];
    __shared__ float s_d8[NC][kBlocksPerRow];
    __shared__ float s_aux[NC][kAuxBlocks];
    __shared__ float s_topv[NC][kDf2TopK];
    __shared__ int32_t s_topi[NC][kDf2TopK];
    __shared__ float s_candv[NC][16];
    __shared__ int32_t s_candi[NC][16];
    __shared__ float s_thresh[NC];
    __shared__ int32_t s_thresh_i[NC];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const auto* x = static_cast<const Df2Q81Block*>(x_q8_1);
    const auto* w = static_cast<const uint8_t*>(w_raw);

    for (int i = tid; i < NC * kBlocksPerRow * 8; i += 256) {
        const int blk_idx = i >> 3;
        const int c = blk_idx >> 6, blk = blk_idx & 63, q_t = i & 7;
        const int qv = reinterpret_cast<const int*>(x[blk_idx].qs)[q_t];
        s_qs[c][blk][q_t] = qv;
        if constexpr (TYPE == 12) {
            int qsum = STRATA_DP4A(0x01010101, qv, 0);
            qsum += df2_xmov_i32<4>(qsum);
            qsum += df2_xmov_i32<2>(qsum);
            qsum += df2_xmov_i32<1>(qsum);
            if (q_t == 0) reinterpret_cast<int32_t(*)[kAuxBlocks]>(s_aux)[c][blk] = qsum;
        }
    }
    for (int b = tid; b < NC * kBlocksPerRow; b += 256) {
        const float2 dsf = __half22float2(x[b].ds);
        s_d8[b >> 6][b & 63] = dsf.x;
        if constexpr (TYPE == 2) s_aux[b >> 6][b & 63] = dsf.y;
    }
    if (tid < NC * kDf2TopK) {
        s_topv[tid >> 4][tid & 15] = -INFINITY;
        s_topi[tid >> 4][tid & 15] = 0x7fffffff;
    }
    if (tid < NC) {
        s_thresh[tid] = -INFINITY;
        s_thresh_i[tid] = 0x7fffffff;
    }
    __syncthreads();

    constexpr size_t kRowBytes = (TYPE == 12) ? (size_t) 8 * 144 : (TYPE == 2) ? (size_t) 64 * 18 : (size_t) 8 * 210;
    const int c_tok = s26ts::tsum_token<8>(lane);
    const bool is_owner = (lane == s26ts::tsum_lane<8>(c_tok)) && (c_tok < NC);
    float m_w = -INFINITY, l_w = 0.0f;

    for (int blk = blockIdx.x; blk * 16 < n_out; blk += kDf2HeadFusedBlocks) {
        const int row_base = (blk * 8 + wave) * R;
        bool valid[R];
        const uint8_t* wr[R];
        float acc[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            valid[r] = (row_base + r) < n_out;
            wr[r] = w + (size_t) (valid[r] ? (row_base + r) : 0) * kRowBytes;
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
        }

        if constexpr (TYPE == 12) {
            const int j = lane >> 2, l0 = (lane & 3) * 8;
            const int qi0 = (lane & 3) * 2, qi1 = qi0 + 1;
            const int qo = 16 + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
#pragma unroll 1
            for (int sb = 0; sb < 8; ++sb) {
                uint32_t w0[R], w1[R];
                float f1[R], f2[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* b = wr[r] + (size_t) sb * 144;
                    w0[r] = (df2_nt_ld32(reinterpret_cast<const uint32_t*>(b + qo)) >> ns) & 0x0f0f0f0fu;
                    w1[r] = (df2_nt_ld32(reinterpret_cast<const uint32_t*>(b + qo + 4)) >> ns) & 0x0f0f0f0fu;
                    const uint32_t s0 = df2_nt_ld32(reinterpret_cast<const uint32_t*>(b + 4));
                    const uint32_t s1 = df2_nt_ld32(reinterpret_cast<const uint32_t*>(b + 8));
                    const uint32_t s2 = df2_nt_ld32(reinterpret_cast<const uint32_t*>(b + 12));
                    auto sb8 = [&](int k) -> int {
                        const uint32_t wd = (k < 4) ? s0 : ((k < 8) ? s1 : s2);
                        return (int) ((wd >> (8 * (k & 3))) & 0xffu);
                    };
                    const int sc = (j < 4) ? (sb8(j) & 63) : ((sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4));
                    const int m = (j < 4) ? (sb8(j + 4) & 63) : ((sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4));
                    const uint32_t dm_raw = df2_nt_ld32(reinterpret_cast<const uint32_t*>(b));
                    const float d_lo = __half2float(__ushort_as_half((uint16_t) (dm_raw & 0xffffu)));
                    const float d_hi = __half2float(__ushort_as_half((uint16_t) (dm_raw >> 16)));
                    f1[r] = d_lo * (float) sc;
                    f2[r] = d_hi * (float) m;
                }
                const int qblk = sb * 8 + j;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int u0 = s_qs[c][qblk][qi0];
                    const int u1 = s_qs[c][qblk][qi1];
                    const float d8 = s_d8[c][qblk];
                    const float qf = ((lane & 3) == 0)
                                         ? (float) reinterpret_cast<const int32_t(*)[kAuxBlocks]>(s_aux)[c][qblk]
                                         : 0.0f;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int s1d = STRATA_DP4A((int) w0[r], u0, 0);
                        const int s1b = STRATA_DP4A((int) w1[r], u1, s1d);
                        acc[r][c] = fmaf(d8, f1[r] * (float) s1b - f2[r] * qf, acc[r][c]);
                    }
                }
            }
        } else if constexpr (TYPE == 2) {
            for (int iter = 0; iter < 2; ++iter) {
                const int kbx = iter * 32 + lane;
                uint32_t qs_r[R][4];
                float dw_r[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* b = wr[r] + (size_t) kbx * 18;
                    const uint16_t d_bits = ((reinterpret_cast<uintptr_t>(b) & 2u) != 0u)
                                                ? static_cast<uint16_t>(df2_nt_ld32(reinterpret_cast<const uint32_t*>(b - 2)) >> 16)
                                                : df2_nt_ld16(reinterpret_cast<const uint16_t*>(b));
                    dw_r[r] = __half2float(__ushort_as_half(d_bits));
#pragma unroll
                    for (int k = 0; k < 4; ++k) qs_r[r][k] = df2_ld32_b2_nt(b + 2 + k * 4);
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float dx = s_d8[c][kbx];
                    const float dy = s_aux[c][kbx];
                    int u[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) u[k] = s_qs[c][kbx][k];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int sumi = 0;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t v = qs_r[r][k];
                            sumi = STRATA_DP4A((int) (v & 0x0f0f0f0fu), u[k], sumi);
                            sumi = STRATA_DP4A((int) ((v >> 4) & 0x0f0f0f0fu), u[k + 4], sumi);
                        }
                        acc[r][c] += dw_r[r] * ((float) sumi * dx - 8.0f * dy);
                    }
                }
            }
        } else {
            const int bq8_offset = 4 * (lane >> 4) + ((lane >> 3) & 1);
            const int qi = lane & 7;
            const int ql_off = 4 * lane;
            const int qh_off = 128 + 4 * (8 * (lane >> 4) + qi);
            const int sc_base = 192 + 8 * (lane >> 4);
            const int sc_byte = (lane >> 2) & 3;
            const int vh_shift = 2 * ((lane >> 3) & 1);
            auto load_q6 = [&](const uint8_t* b, int& vi0, int& vi1, int& sc0, int& sc1, float& d) {
                const uint32_t vl = df2_ld32_b2_nt(b + ql_off);
                const uint32_t vh = df2_ld32_b2_nt(b + qh_off) >> vh_shift;
                const uint32_t sc0_w = df2_ld32_b2_nt(b + sc_base);
                const uint32_t sc1_w = df2_ld32_b2_nt(b + sc_base + 4);
                const uint16_t d_bits = ((reinterpret_cast<uintptr_t>(b) & 2u) != 0u)
                                            ? static_cast<uint16_t>(df2_nt_ld32(reinterpret_cast<const uint32_t*>(b + 206)) >> 16)
                                            : df2_nt_ld16(reinterpret_cast<const uint16_t*>(b + 208));
                vi0 = static_cast<int>((((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
                vi1 = static_cast<int>(((((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
                sc0 = static_cast<int>(static_cast<int8_t>((sc0_w >> (8 * sc_byte)) & 0xffu));
                sc1 = static_cast<int>(static_cast<int8_t>((sc1_w >> (8 * sc_byte)) & 0xffu));
                d = __half2float(__ushort_as_half(d_bits));
            };
            for (int vw = 0; vw < 4; ++vw) {
                int w0_vi0[R], w0_vi1[R], w0_sc0[R], w0_sc1[R];
                int w1_vi0[R], w1_vi1[R], w1_sc0[R], w1_sc1[R];
                float w0_d[R], w1_d[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    load_q6(wr[r] + (size_t) vw * 210, w0_vi0[r], w0_vi1[r], w0_sc0[r], w0_sc1[r], w0_d[r]);
                    load_q6(wr[r] + (size_t) (vw + 4) * 210, w1_vi0[r], w1_vi1[r], w1_sc0[r], w1_sc1[r], w1_d[r]);
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int cb = vw * 8 + bq8_offset;
                    const int u0a = s_qs[c][cb][qi], u1a = s_qs[c][cb + 2][qi];
                    const float d8a0 = s_d8[c][cb], d8a1 = s_d8[c][cb + 2];
                    const int u0b = s_qs[c][cb + 32][qi], u1b = s_qs[c][cb + 34][qi];
                    const float d8b0 = s_d8[c][cb + 32], d8b1 = s_d8[c][cb + 34];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int dp0a = STRATA_DP4A(w0_vi0[r], u0a, 0) * w0_sc0[r];
                        const int dp1a = STRATA_DP4A(w0_vi1[r], u1a, 0) * w0_sc1[r];
                        const float sa = w0_d[r] * fmaf(d8a1, (float) dp1a, d8a0 * (float) dp0a);
                        const int dp0b = STRATA_DP4A(w1_vi0[r], u0b, 0) * w1_sc0[r];
                        const int dp1b = STRATA_DP4A(w1_vi1[r], u1b, 0) * w1_sc1[r];
                        const float sb = w1_d[r] * fmaf(d8b1, (float) dp1b, d8b0 * (float) dp0b);
                        acc[r][c] += (sa + sb);
                    }
                }
            }
        }

        float my_v[2] = {-INFINITY, -INFINITY};
        int32_t my_i[2] = {0x7fffffff, 0x7fffffff};
        bool hit_any = false;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v[8];
#pragma unroll
            for (int c = 0; c < NC; ++c) v[c] = acc[r][c];
#pragma unroll
            for (int c = NC; c < 8; ++c) v[c] = 0.0f;
            const float sum = s26ts::tsum<8>(v, lane);
            if constexpr (FULL_LSE) {
                if (is_owner && valid[r] && (sum > -INFINITY)) df2_lse_accum_sample(m_w, l_w, sum);
            }
            if (is_owner && valid[r] && (sum > -INFINITY)) {
                const int row_id = row_base + r;
                if (better(sum, row_id, s_thresh[c_tok], s_thresh_i[c_tok])) {
                    my_v[r] = sum;
                    my_i[r] = row_id;
                    hit_any = true;
                }
            }
        }
        if (__syncthreads_or(hit_any ? 1 : 0)) {
            if (is_owner) {
                s_candv[c_tok][wave * 2 + 0] = my_v[0];
                s_candi[c_tok][wave * 2 + 0] = my_i[0];
                s_candv[c_tok][wave * 2 + 1] = my_v[1];
                s_candi[c_tok][wave * 2 + 1] = my_i[1];
            }
            __syncthreads();
            if (wave < NC) {
                const int col = wave;
                float mv = (lane < 16) ? s_candv[col][lane] : -INFINITY;
                int mi = (lane < 16) ? s_candi[col][lane] : 0x7fffffff;
                df2_sort32_asc(mv, mi, lane);
                float cv = (lane < 16) ? s_topv[col][lane] : mv;
                int ci = (lane < 16) ? s_topi[col][lane] : mi;
                df2_bitonic_merge16_desc_from_pair(cv, ci, lane);
                if (lane < 16) {
                    s_topv[col][lane] = cv;
                    s_topi[col][lane] = ci;
                }
                if (lane == 15) {
                    s_thresh[col] = cv;
                    s_thresh_i[col] = ci;
                }
            }
            __syncthreads();
        }
    }

    if (tid < NC * kDf2TopK) {
        const int c = tid >> 4, k = tid & 15;
        const size_t o = ((size_t) c * kDf2HeadFusedBlocks + blockIdx.x) * kDf2TopK + k;
        const float v = s_topv[c][k];
        const int ix = s_topi[c][k];
        const bool ok = (ix >= 0 && ix < n_out && v > -INFINITY);
        cval[o] = ok ? v : -INFINITY;
        cidx[o] = ok ? ix : -1;
    }
    if constexpr (FULL_LSE) {
        __syncthreads();
        if (is_owner) {
            s_candv[c_tok][wave * 2 + 0] = m_w;
            s_candv[c_tok][wave * 2 + 1] = l_w;
        }
        __syncthreads();
        if (wave < NC && lane == 0) {
            const int col = wave;
            float bm = s_candv[col][0];
            float bl = s_candv[col][1];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                df2_lse_merge_step(bm, bl, s_candv[col][w * 2 + 0], s_candv[col][w * 2 + 1]);
            }
            const size_t o_ml = ((size_t) col * kDf2HeadFusedBlocks + blockIdx.x) * 2;
            blk_m_l[o_ml + 0] = bm;
            blk_m_l[o_ml + 1] = bl;
        }
    } else {
        (void) m_w;
        (void) l_w;
        (void) blk_m_l;
    }
#endif
}

__global__ void head_repack_q4k_kernel(const uint8_t* __restrict__ w_q4k, uint4* __restrict__ head_q,
                                       __half2* __restrict__ head_dm, int n_out) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 6);
    if (row >= n_out) return;
    const int b = threadIdx.x & 63;
    const int sb = b >> 3, j = b & 7;
    const uint8_t* sb_ptr = w_q4k + (size_t) row * (8 * 144) + (size_t) sb * 144;
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(sb_ptr);
    const uint32_t dm_raw = sp[0], s0 = sp[1], s1 = sp[2], s2 = sp[3];
    auto sb8 = [&](int k) -> int {
        const uint32_t wd = (k < 4) ? s0 : ((k < 8) ? s1 : s2);
        return (int) ((wd >> (8 * (k & 3))) & 0xffu);
    };
    const int sc = (j < 4) ? (sb8(j) & 63) : ((sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4));
    const int m = (j < 4) ? (sb8(j + 4) & 63) : ((sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4));
    const float d_lo = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_raw & 0xffffu)));
    const float d_hi = __half2float(__ushort_as_half(static_cast<uint16_t>(dm_raw >> 16)));
    head_dm[(size_t) row * 64 + b] = __halves2half2(__float2half_rn(d_lo * (float) sc), __float2half_rn(d_hi * (float) m));

    const uint32_t* qp = reinterpret_cast<const uint32_t*>(sb_ptr + 16 + (j >> 1) * 32);
    const int shift = 4 * (j & 1);
    const uint32_t w0 = ((qp[0] >> shift) & 0x0F0F0F0Fu) | (((qp[4] >> shift) & 0x0F0F0F0Fu) << 4);
    const uint32_t w1 = ((qp[1] >> shift) & 0x0F0F0F0Fu) | (((qp[5] >> shift) & 0x0F0F0F0Fu) << 4);
    const uint32_t w2 = ((qp[2] >> shift) & 0x0F0F0F0Fu) | (((qp[6] >> shift) & 0x0F0F0F0Fu) << 4);
    const uint32_t w3 = ((qp[3] >> shift) & 0x0F0F0F0Fu) | (((qp[7] >> shift) & 0x0F0F0F0Fu) << 4);
    head_q[(size_t) row * 64 + b] = make_uint4(w0, w1, w2, w3);
}

template <int NC, int M_NC>
__device__ __forceinline__ void df2_repack_write_blk_lse(
    float (&mval)[M_NC][8][16], float m_w, float l_w, bool is_owner, int c_tok,
    int wave, int lane, float* __restrict__ blk_m_l) {
    __syncthreads();
    if (is_owner) {
        mval[c_tok][wave][0] = m_w;
        mval[c_tok][wave][1] = l_w;
    }
    __syncthreads();
    if (wave < NC && lane == 0) {
        const int col = wave;
        float bm = mval[col][0][0];
        float bl = mval[col][0][1];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            df2_lse_merge_step(bm, bl, mval[col][w][0], mval[col][w][1]);
        }
        const size_t o_ml = ((size_t) col * kDf2HeadFusedBlocks + blockIdx.x) * 2;
        blk_m_l[o_ml + 0] = bm;
        blk_m_l[o_ml + 1] = bl;
    }
}

// 0-barrier persistent Wave32 SoA Q4_K head GEMV + per-wave register top-16 (STRATA_DF2_HEAD_REPACK=1).
template <int NC, bool FULL_LSE = false>
__global__ void __launch_bounds__(256) head_fused_repack_topk_kernel(
    const uint4* __restrict__ head_q, const __half2* __restrict__ head_dm, const void* __restrict__ x_q8_1,
    int n_out, float* __restrict__ cval, int32_t* __restrict__ cidx, float* __restrict__ blk_m_l = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) head_q; (void) head_dm; (void) x_q8_1; (void) n_out; (void) cval; (void) cidx; (void) blk_m_l;
    return;
#else
    static_assert(NC >= 1 && NC <= 7, "NC must be in 1..7");
    __shared__ union {
        struct {
            __align__(16) int4 s_qs[7][2][2][32];
            float s_dx[7][2][32];
            float s_dy[7][2][32];
        } scan;
        struct {
            float val[7][8][16];
            int idx[7][8][16];
        } merge;
    } lds;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int half = lane >> 4, k16 = lane & 15;
    const auto* x = static_cast<const Df2Q81Block*>(x_q8_1);

    for (int i = tid; i < NC * 64 * 8; i += 256) {
        const int blk_idx = i >> 3;
        const int c = blk_idx >> 6, b = blk_idx & 63, iter = b >> 5, l = b & 31, q_t = i & 7;
        const int qv = reinterpret_cast<const int*>(x[blk_idx].qs)[q_t];
        reinterpret_cast<int*>(&lds.scan.s_qs[c][iter][q_t >> 2][l])[q_t & 3] = qv;
    }
    for (int b = tid; b < NC * 64; b += 256) {
        const float2 dsf = __half22float2(x[b].ds);
        const int c = b >> 6, iter = (b >> 5) & 1, l = b & 31;
        lds.scan.s_dx[c][iter][l] = dsf.x;
        lds.scan.s_dy[c][iter][l] = dsf.y;
    }
    __syncthreads();

    float wv[4];
    int wi[4];
    float my_thv = -INFINITY;
    int my_thi = 0x7fffffff;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        wv[p] = -INFINITY;
        wi[p] = 0x7fffffff;
    }

    const int c_tok = s26ts::tsum_token<8>(lane);
    const bool is_owner = (lane == s26ts::tsum_lane<8>(c_tok)) && (c_tok < NC);
    float m_w = -INFINITY, l_w = 0.0f;

    for (int blk = blockIdx.x; blk * 8 < n_out; blk += kDf2HeadFusedBlocks) {
        const int row_id = blk * 8 + wave;
        if (row_id >= n_out) continue;

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const uint4 wq = head_q[(size_t) row_id * 64 + iter * 32 + lane];
            const float2 dm = __half22float2(head_dm[(size_t) row_id * 64 + iter * 32 + lane]);
            const uint32_t w0_0 = wq.x & 0x0F0F0F0Fu, w0_1 = wq.y & 0x0F0F0F0Fu;
            const uint32_t w0_2 = wq.z & 0x0F0F0F0Fu, w0_3 = wq.w & 0x0F0F0F0Fu;
            const uint32_t w1_0 = (wq.x >> 4) & 0x0F0F0F0Fu, w1_1 = (wq.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t w1_2 = (wq.z >> 4) & 0x0F0F0F0Fu, w1_3 = (wq.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int isum = 0;
                {
                    const int4 x0 = lds.scan.s_qs[c][iter][0][lane];
                    isum = STRATA_DP4A(static_cast<int>(w0_0), x0.x, isum);
                    isum = STRATA_DP4A(static_cast<int>(w0_1), x0.y, isum);
                    isum = STRATA_DP4A(static_cast<int>(w0_2), x0.z, isum);
                    isum = STRATA_DP4A(static_cast<int>(w0_3), x0.w, isum);
                }
                {
                    const int4 x1 = lds.scan.s_qs[c][iter][1][lane];
                    isum = STRATA_DP4A(static_cast<int>(w1_0), x1.x, isum);
                    isum = STRATA_DP4A(static_cast<int>(w1_1), x1.y, isum);
                    isum = STRATA_DP4A(static_cast<int>(w1_2), x1.z, isum);
                    isum = STRATA_DP4A(static_cast<int>(w1_3), x1.w, isum);
                }
                const float dx = lds.scan.s_dx[c][iter][lane];
                const float dy = lds.scan.s_dy[c][iter][lane];
                acc[c] = fmaf(dm.x * dx, (float) isum, fmaf(-dm.y, dy, acc[c]));
            }
        }

        float v[8];
#pragma unroll
        for (int c = 0; c < NC; ++c) v[c] = acc[c];
#pragma unroll
        for (int c = NC; c < 8; ++c) v[c] = 0.0f;
        const float row_sum = s26ts::tsum<8>(v, lane);
        if constexpr (FULL_LSE) {
            if (is_owner && (row_sum > -INFINITY)) df2_lse_accum_sample(m_w, l_w, row_sum);
        }
        const int hit = (is_owner && (row_sum > -INFINITY) && better(row_sum, row_id, my_thv, my_thi)) ? 1 : 0;
        if (df2_any_sync(hit)) {
            constexpr int NP = (NC + 1) / 2;
#pragma unroll
            for (int p = 0; p < NP; ++p) {
                const int ins_half = __shfl_sync(0xffffffffu, hit, p * 8 + half * 4);
                if (df2_any_sync(ins_half)) {
                    const float cv = __shfl_sync(0xffffffffu, row_sum, p * 8 + half * 4);
                    const bool ge_me = (ins_half != 0) && better(cv, row_id, wv[p], wi[p]);
                    const unsigned mask = __ballot_sync(0xffffffffu, ge_me ? 1 : 0);
                    const unsigned hmask = (mask >> (half * 16)) & 0xFFFFu;
                    const float up_v = __shfl_up_sync(0xffffffffu, wv[p], 1);
                    const int up_i = __shfl_up_sync(0xffffffffu, wi[p], 1);
                    if (hmask != 0u) {
                        const int k_ins = __ffs(static_cast<int>(hmask)) - 1;
                        if (k16 > k_ins) { wv[p] = up_v; wi[p] = up_i; }
                        else if (k16 == k_ins) { wv[p] = cv; wi[p] = row_id; }
                    }
                    const float thv0 = __shfl_sync(0xffffffffu, wv[p], 15);
                    const int thi0 = __shfl_sync(0xffffffffu, wi[p], 15);
                    const float thv1 = __shfl_sync(0xffffffffu, wv[p], 31);
                    const int thi1 = __shfl_sync(0xffffffffu, wi[p], 31);
                    if (lane == p * 8) { my_thv = thv0; my_thi = thi0; }
                    if (lane == p * 8 + 4) { my_thv = thv1; my_thi = thi1; }
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int p = 0; p < (NC + 1) / 2; ++p) {
        const int c = p * 2 + half;
        if (c < NC) {
            lds.merge.val[c][wave][k16] = wv[p];
            lds.merge.idx[c][wave][k16] = wi[p];
        }
    }
    __syncthreads();

    if (wave < NC) {
        const int col = wave;
        float fv = (lane < 16) ? lds.merge.val[col][0][lane] : lds.merge.val[col][1][31 - lane];
        int fi = (lane < 16) ? lds.merge.idx[col][0][lane] : lds.merge.idx[col][1][31 - lane];
        df2_bitonic_merge16_desc_from_pair(fv, fi, lane);
        for (int w = 2; w < 8; ++w) {
            const int rev = (lane >= 16) ? (31 - lane) : 0;
            const float rv = (lane >= 16) ? lds.merge.val[col][w][rev] : -INFINITY;
            const int ri = (lane >= 16) ? lds.merge.idx[col][w][rev] : 0x7fffffff;
            float cv = (lane < 16) ? fv : rv;
            int ci = (lane < 16) ? fi : ri;
            df2_bitonic_merge16_desc_from_pair(cv, ci, lane);
            if (lane < 16) { fv = cv; fi = ci; }
        }
        if (lane < 16) {
            const size_t o = ((size_t) col * kDf2HeadFusedBlocks + blockIdx.x) * kDf2TopK + lane;
            const bool ok = (fi >= 0 && fi < n_out && fv > -INFINITY);
            cval[o] = ok ? fv : -INFINITY;
            cidx[o] = ok ? fi : -1;
        }
    }
    if constexpr (FULL_LSE) {
        df2_repack_write_blk_lse<NC>(lds.merge.val, m_w, l_w, is_owner, c_tok, wave, lane, blk_m_l);
    } else {
        (void) m_w;
        (void) l_w;
        (void) blk_m_l;
    }
#endif
}

// 0-barrier persistent Wave32 SoA Q4_K head GEMV + per-wave register top-16 v2 (STRATA_DF2_HEAD_REPACK_V2=1).
template <int NC, bool FULL_LSE = false>
#if defined(__gfx906__)
__global__ void __launch_bounds__(256, 2) head_fused_repack_topk_v2_kernel(
#else
__global__ void __launch_bounds__(256, 4) head_fused_repack_topk_v2_kernel(
#endif
    const uint4* __restrict__ head_q, const __half2* __restrict__ head_dm, const void* __restrict__ x_q8_1,
    int n_out, float* __restrict__ cval, int32_t* __restrict__ cidx, float* __restrict__ blk_m_l = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) head_q; (void) head_dm; (void) x_q8_1; (void) n_out; (void) cval; (void) cidx; (void) blk_m_l;
    return;
#else
    static_assert(NC >= 1 && NC <= 7, "NC must be in 1..7");
    __shared__ union {
        struct {
            __align__(16) int4 s_qs[NC][2][2][32];
            __half2 s_ds[NC][2][32];
        } scan;
        struct {
            float val[NC][8][16];
            int idx[NC][8][16];
        } merge;
    } lds;

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int half = lane >> 4, k16 = lane & 15;
    const auto* x = static_cast<const Df2Q81Block*>(x_q8_1);

    for (int i = tid; i < NC * 64 * 8; i += 256) {
        const int blk_idx = i >> 3;
        const int c = blk_idx >> 6, b = blk_idx & 63, iter = b >> 5, l = b & 31, q_t = i & 7;
        const int qv = reinterpret_cast<const int*>(x[blk_idx].qs)[q_t];
        reinterpret_cast<int*>(&lds.scan.s_qs[c][iter][q_t >> 2][l])[q_t & 3] = qv;
    }
    for (int b = tid; b < NC * 64; b += 256) {
        const int c = b >> 6, iter = (b >> 5) & 1, l = b & 31;
        lds.scan.s_ds[c][iter][l] = x[b].ds;
    }
    __syncthreads();

    float wv[4];
    int wi[4];
    float my_thv = -INFINITY;
    int my_thi = 0x7fffffff;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        wv[p] = -INFINITY;
        wi[p] = 0x7fffffff;
    }

    const int c_tok = s26ts::tsum_token<8>(lane);
    const bool is_owner = (lane == s26ts::tsum_lane<8>(c_tok)) && (c_tok < NC);
    float m_w = -INFINITY, l_w = 0.0f;

    for (int blk = blockIdx.x; blk * 8 < n_out; blk += kDf2HeadFusedBlocks) {
        const int row_id = blk * 8 + wave;
        if (row_id >= n_out) continue;

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

        const size_t row_off = (size_t) row_id * 64 + lane;
        const uint4 wq0 = df2_nt_ld_u4(head_q + row_off);
        const uint32_t dm0_u = df2_nt_ld32(reinterpret_cast<const uint32_t*>(head_dm + row_off));
        const uint4 wq1 = df2_nt_ld_u4(head_q + row_off + 32);
        const uint32_t dm1_u = df2_nt_ld32(reinterpret_cast<const uint32_t*>(head_dm + row_off + 32));

        auto run_iter = [&](int iter, const uint4& wq, uint32_t dm_u) {
            __half2 dm_h2;
            memcpy(&dm_h2, &dm_u, 4);
            const float2 dm = __half22float2(dm_h2);
            const uint32_t w0_0 = wq.x & 0x0F0F0F0Fu, w0_1 = wq.y & 0x0F0F0F0Fu;
            const uint32_t w0_2 = wq.z & 0x0F0F0F0Fu, w0_3 = wq.w & 0x0F0F0F0Fu;
            const uint32_t w1_0 = (wq.x >> 4) & 0x0F0F0F0Fu, w1_1 = (wq.y >> 4) & 0x0F0F0F0Fu;
            const uint32_t w1_2 = (wq.z >> 4) & 0x0F0F0F0Fu, w1_3 = (wq.w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int isum = 0;
                {
                    const int4 x0 = lds.scan.s_qs[c][iter][0][lane];
                    isum = STRATA_DP4A(static_cast<int>(w0_0), x0.x, isum);
                    isum = STRATA_DP4A(static_cast<int>(w0_1), x0.y, isum);
                    isum = STRATA_DP4A(static_cast<int>(w0_2), x0.z, isum);
                    isum = STRATA_DP4A(static_cast<int>(w0_3), x0.w, isum);
                }
                {
                    const int4 x1 = lds.scan.s_qs[c][iter][1][lane];
                    isum = STRATA_DP4A(static_cast<int>(w1_0), x1.x, isum);
                    isum = STRATA_DP4A(static_cast<int>(w1_1), x1.y, isum);
                    isum = STRATA_DP4A(static_cast<int>(w1_2), x1.z, isum);
                    isum = STRATA_DP4A(static_cast<int>(w1_3), x1.w, isum);
                }
                const float2 ds = __half22float2(lds.scan.s_ds[c][iter][lane]);
                acc[c] = fmaf(dm.x * ds.x, (float) isum, fmaf(-dm.y, ds.y, acc[c]));
            }
        };
        run_iter(0, wq0, dm0_u);
        run_iter(1, wq1, dm1_u);

        float v[8];
#pragma unroll
        for (int c = 0; c < NC; ++c) v[c] = acc[c];
#pragma unroll
        for (int c = NC; c < 8; ++c) v[c] = 0.0f;
        const float row_sum = s26ts::tsum<8>(v, lane);
        if constexpr (FULL_LSE) {
            if (is_owner && (row_sum > -INFINITY)) df2_lse_accum_sample(m_w, l_w, row_sum);
        }
        const int hit = (is_owner && (row_sum > -INFINITY) && better(row_sum, row_id, my_thv, my_thi)) ? 1 : 0;
        if (df2_any_sync(hit)) {
            constexpr int NP = (NC + 1) / 2;
#pragma unroll
            for (int p = 0; p < NP; ++p) {
                const int ins_half = __shfl_sync(0xffffffffu, hit, p * 8 + half * 4);
                if (df2_any_sync(ins_half)) {
                    const float cv = __shfl_sync(0xffffffffu, row_sum, p * 8 + half * 4);
                    const bool ge_me = (ins_half != 0) && better(cv, row_id, wv[p], wi[p]);
                    const unsigned mask = __ballot_sync(0xffffffffu, ge_me ? 1 : 0);
                    const unsigned hmask = (mask >> (half * 16)) & 0xFFFFu;
                    const float up_v = __shfl_up_sync(0xffffffffu, wv[p], 1);
                    const int up_i = __shfl_up_sync(0xffffffffu, wi[p], 1);
                    if (hmask != 0u) {
                        const int k_ins = __ffs(static_cast<int>(hmask)) - 1;
                        if (k16 > k_ins) { wv[p] = up_v; wi[p] = up_i; }
                        else if (k16 == k_ins) { wv[p] = cv; wi[p] = row_id; }
                    }
                    const float thv0 = __shfl_sync(0xffffffffu, wv[p], 15);
                    const int thi0 = __shfl_sync(0xffffffffu, wi[p], 15);
                    const float thv1 = __shfl_sync(0xffffffffu, wv[p], 31);
                    const int thi1 = __shfl_sync(0xffffffffu, wi[p], 31);
                    if (lane == p * 8) { my_thv = thv0; my_thi = thi0; }
                    if (lane == p * 8 + 4) { my_thv = thv1; my_thi = thi1; }
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int p = 0; p < (NC + 1) / 2; ++p) {
        const int c = p * 2 + half;
        if (c < NC) {
            lds.merge.val[c][wave][k16] = wv[p];
            lds.merge.idx[c][wave][k16] = wi[p];
        }
    }
    __syncthreads();

    if (wave < NC) {
        const int col = wave;
        float fv = (lane < 16) ? lds.merge.val[col][0][lane] : lds.merge.val[col][1][31 - lane];
        int fi = (lane < 16) ? lds.merge.idx[col][0][lane] : lds.merge.idx[col][1][31 - lane];
        df2_bitonic_merge16_desc_from_pair(fv, fi, lane);
        for (int w = 2; w < 8; ++w) {
            const int rev = (lane >= 16) ? (31 - lane) : 0;
            const float rv = (lane >= 16) ? lds.merge.val[col][w][rev] : -INFINITY;
            const int ri = (lane >= 16) ? lds.merge.idx[col][w][rev] : 0x7fffffff;
            float cv = (lane < 16) ? fv : rv;
            int ci = (lane < 16) ? fi : ri;
            df2_bitonic_merge16_desc_from_pair(cv, ci, lane);
            if (lane < 16) { fv = cv; fi = ci; }
        }
        if (lane < 16) {
            const size_t o = ((size_t) col * kDf2HeadFusedBlocks + blockIdx.x) * kDf2TopK + lane;
            const bool ok = (fi >= 0 && fi < n_out && fv > -INFINITY);
            cval[o] = ok ? fv : -INFINITY;
            cidx[o] = ok ? fi : -1;
        }
    }
    if constexpr (FULL_LSE) {
        df2_repack_write_blk_lse<NC>(lds.merge.val, m_w, l_w, is_owner, c_tok, wave, lane, blk_m_l);
    } else {
        (void) m_w;
        (void) l_w;
        (void) blk_m_l;
    }
#endif
}
#endif  // HIP RDNA draft-head kernels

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

template <bool Q4>
__global__ void select_lse_kernel(const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                                  const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows,
                                  const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, float* __restrict__ out_prob,
                                  const float* __restrict__ full_lse) {
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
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
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            if (full_lse != nullptr && bv > -INFINITY) {
                float m16 = -INFINITY;
                for (int j = 0; j < kDf2TopK; ++j) {
                    const float u = unary[i * kDf2TopK + j];
                    if (u > m16) m16 = u;
                }
                if (m16 > -INFINITY) {
                    float s16 = 0.0f;
                    for (int j = 0; j < kDf2TopK; ++j) {
                        const float u = unary[i * kDf2TopK + j];
                        if (u > -INFINITY) s16 += __expf(u - m16);
                    }
                    const float lse16 = m16 + logf(s16);
                    const float flse = full_lse[i];
                    if (flse > lse16) {
                        const float tail_frac = -expm1f(lse16 - flse);
                        if (tail_frac > 0.0f) {
                            const float lse_tail = flse + logf(tail_frac);
                            z += __expf(lse_tail - bv);
                        }
                    }
                }
            }
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

__global__ void select_walk_lse_kernel(const float* __restrict__ pair_sc, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                                       int rows, int32_t* __restrict__ out_tok, float* __restrict__ out_prob, const float* __restrict__ full_lse) {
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
            if (full_lse != nullptr && bv > -INFINITY) {
                float m16 = -INFINITY;
                for (int j = 0; j < kDf2TopK; ++j) {
                    const float u = unary[i * kDf2TopK + j];
                    if (u > m16) m16 = u;
                }
                if (m16 > -INFINITY) {
                    float s16 = 0.0f;
                    for (int j = 0; j < kDf2TopK; ++j) {
                        const float u = unary[i * kDf2TopK + j];
                        if (u > -INFINITY) s16 += __expf(u - m16);
                    }
                    const float lse16 = m16 + logf(s16);
                    const float flse = full_lse[i];
                    if (flse > lse16) {
                        const float tail_frac = -expm1f(lse16 - flse);
                        if (tail_frac > 0.0f) {
                            const float lse_tail = flse + logf(tail_frac);
                            z += __expf(lse_tail - bv);
                        }
                    }
                }
            }
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            b = 1 + i * kDf2TopK + bj;
        }
    }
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
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (const char* e = std::getenv("STRATA_DF2_BF16_RING"); e && e[0] == '0') return false;
    int dev = 0;
    return df2_attn_tc_env_ok() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev);
#else
    return false;
#endif
}

static bool df2_attn_fp16_enabled() {
    static const bool on = [] {
        if (const char* tc = std::getenv("STRATA_DF2_ATTN_TC"); tc != nullptr && tc[0] == '0') return false;
        const char* e = std::getenv("STRATA_DF2_ATTN_FP16");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

static bool df2_attn_chunk32_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_ATTN_CHUNK32");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

static bool df2_attn_v5_f16kv_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_ATTN_V5_F16KV");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks);
    cudaStream_t st = (cudaStream_t) stream;
    const bool chunk32 = df2_attn_chunk32_enabled();
#if defined(__HIP_PLATFORM_AMD__)
    if (g_attn_variant == 0 && df2_attn_wmma_enabled()) {
        if (chunk32) {
            attn_part_wmma_gfx11_kernel<true><<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
        } else {
            attn_part_wmma_gfx11_kernel<false><<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
        }
        check("attn_part_wmma_gfx11");
    } else
#elif !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_attn_tc_env_ok() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
        launch_pdl(attn_part_tc_kernel<false>, grid, dim3(128), 0, st, q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
        check("attn_part_tc");
        launch_pdl(attn_merge_kernel<true, false>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
        check("attn_merge");
        return;
    } else
#endif
    if (g_attn_variant == 0 && df2_attn_fp16_enabled()) {
        if (chunk32) {
            attn_part_fp16_kernel<true><<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
        } else {
            attn_part_fp16_kernel<false><<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
        }
        check("attn_part_fp16");
    } else {
        if (chunk32) {
            attn_part_kernel<true><<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
        } else {
            attn_part_kernel<false><<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
        }
        check("attn_part");
    }
    if (chunk32) {
        launch_pdl(attn_merge_kernel<false, true>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    } else {
        launch_pdl(attn_merge_kernel<false, false>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    }
    check("attn_merge");
}

void df2_attention_f16kv_v2_ref_ex(const float* q, const void* kring_h, const void* vring_h, const float* kblk, const float* vblk,
                                    const int32_t* anchor_pos, int ring_slots, int window, int q_heads, int kv_heads, float* part,
                                    void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention_f16kv: each KV head must serve whole groups of four query heads");
    if (window + kDf2Rows - 1 > kDf2PartChunks * 64)
        throw std::invalid_argument("df2_attention_f16kv: window exceeds partial chunk buffer");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2PartChunks);
    attn_part_rdna2_fdot2_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
        q, static_cast<const __half*>(kring_h), static_cast<const __half*>(vring_h), kblk, vblk,
        anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
    check("attn_part_rdna2_fdot2");
    attn_merge_v2_kernel<<<groups * 32, HD, 0, (cudaStream_t) stream>>>(
        part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_v2");
}

void df2_attention_f16kv(const float* q, const void* kring_h, const void* vring_h, const float* kblk, const float* vblk,
                         const int32_t* anchor_pos, int ring_slots, int window, int q_heads, int kv_heads, float* part,
                         void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    if (df2_attn_v5_f16kv_enabled()) {
        const int groups = q_heads / 4;
        if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
            throw std::invalid_argument("df2_attention_f16kv: each KV head must serve whole groups of four query heads");
        if (window + kDf2Rows - 1 > kDf2PartChunks * 64)
            throw std::invalid_argument("df2_attention_f16kv: window exceeds partial chunk buffer");
        const int groups_per_kv = groups / kv_heads;
        const dim3 grid_v5(q_heads / 2, kDf2PartChunks);
        attn_part_fp16_v5_f16kv_kernel<<<grid_v5, 128, 0, (cudaStream_t) stream>>>(
            q, static_cast<const __half*>(kring_h), static_cast<const __half*>(vring_h), kblk, vblk,
            anchor_pos, ring_slots, window, kv_heads, groups_per_kv * 2, part, g_attn_variant, tag, epoch, causal);
        check("attn_part_fp16_v5_f16kv");
        attn_merge_v3_kernel<kDf2PartChunks, 64><<<groups * 32, HD, 0, (cudaStream_t) stream>>>(
            part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
        check("attn_merge_v3");
        return;
    }
    df2_attention_f16kv_v2_ref_ex(q, kring_h, vring_h, kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, part, xq, xd, stream, tag, epoch, causal);
}

void df2_attention_bf16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag, const int32_t* epoch, bool causal) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention_bf16: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks);
    cudaStream_t st = (cudaStream_t) stream;
    launch_pdl(attn_part_tc_kernel<true>, grid, dim3(128), 0, st, q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
    check("attn_part_tc_bf16");
    launch_pdl(attn_merge_kernel<true>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_bf16");
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) q_heads; (void) kv_heads; (void) part;
    (void) xq; (void) xd; (void) stream; (void) tag; (void) epoch; (void) causal;
    throw std::runtime_error("df2_attention_bf16: unsupported on HIP");
#endif
}

static int df2_conv_fast_mode() {
    static const int mode = [] {
        const char* e = std::getenv("STRATA_DF2_CONV_FAST");
        if (e == nullptr || e[0] == '\0' || e[0] == '0') return 0;
        const int v = std::atoi(e);
        if (v == 0) return 0;
        return v == 4 ? 4 : 1;
    }();
    return mode;
}

static bool df2_ctx_fuse_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_FUSE");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream) {
    if (H > 3 * 1024) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    const int conv_fast_mode = df2_conv_fast_mode();
    if (conv_fast_mode != 0 && rows >= 1 && rows <= 8 && H >= 256 && (H % 32) == 0) {
        const int slot = df2_conv_fast_slot(stream);
        if (slot >= 0) {
            const int splits = (conv_fast_mode == 4) ? 4 : 8;
            const dim3 grid((unsigned) splits, (unsigned) rows);
            if (group == 16) {
                conv_rms_part_kernel<16><<<grid, 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, h, H, group, splits, slot);
            } else {
                conv_rms_part_kernel<0><<<grid, 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, h, H, group, splits, slot);
            }
            check("conv_rms_part");
            conv_rms_quant_tail_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
                h, gamma, xn, H, eps, static_cast<int8_t*>(xq), xd, splits, slot);
            check("conv_rms_quant_tail");
            return;
        }
    }
    launch_pdl(conv_rms_quant_kernel, dim3(rows), dim3(1024), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, static_cast<int8_t*>(xq), xd);
    check("conv_rms_quant");
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    if (df2_ctx_fuse_enabled()) {
        norm_rope_qk_v2_kernel<<<dim3(rows, q_heads + k_heads), 64, 0, (cudaStream_t) stream>>>(q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
        check("norm_rope_qk_v2");
        return;
    }
    launch_pdl(norm_rope_qk_kernel, dim3(rows, q_heads + k_heads), dim3(HD), 0, (cudaStream_t) stream, q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    launch_pdl(kv_ring_kernel, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring");
}

void df2_kv_ring_f16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, void* kring_h, void* vring_h,
                     int slots, int rows, int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    kv_ring_f16_kernel<<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(
        kin, vin, gk, pos, table, static_cast<__half*>(kring_h), static_cast<__half*>(vring_h), slots, heads, eps, tag, epoch);
    check("kv_ring_f16");
}

void df2_kv_ring_all(const float* kv_out, const float* const* gk, const int32_t* pos, const float* table, void* const* kring,
                     void* const* vring, int slots, int rows, int n_layers, int heads, float eps, bool half_kv, void* stream,
                     int64_t* tag, const int32_t* epoch) {
    if (rows <= 0 || n_layers <= 0 || n_layers > 8 || heads <= 0) {
        throw std::invalid_argument("df2_kv_ring_all: invalid rows, layers, or heads");
    }
    if (half_kv) {
        Df2CtxLayerPtrs<__half> ptrs{};
        for (int l = 0; l < n_layers; ++l) {
            ptrs.gk[l] = gk[l];
            ptrs.kring[l] = static_cast<__half*>(kring[l]);
            ptrs.vring[l] = static_cast<__half*>(vring[l]);
        }
        kv_ring_all_layers_kernel<__half><<<dim3(rows, heads * n_layers), 64, 0, (cudaStream_t) stream>>>(
            kv_out, ptrs, pos, table, slots, n_layers, heads, eps, tag, epoch);
        check("kv_ring_all_f16");
    } else {
        Df2CtxLayerPtrs<float> ptrs{};
        for (int l = 0; l < n_layers; ++l) {
            ptrs.gk[l] = gk[l];
            ptrs.kring[l] = static_cast<float*>(kring[l]);
            ptrs.vring[l] = static_cast<float*>(vring[l]);
        }
        kv_ring_all_layers_kernel<float><<<dim3(rows, heads * n_layers), 64, 0, (cudaStream_t) stream>>>(
            kv_out, ptrs, pos, table, slots, n_layers, heads, eps, tag, epoch);
        check("kv_ring_all");
    }
}

void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                      int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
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
static int df2_q4_auto(int rows) {
#if defined(STRATA_USE_HIP)
    static strata::core::PerDeviceFlag<> rdna34_dev;   // per card (#4431): RDNA3 (gfx1100..gfx1151) + RDNA4 (gfx12) Wave32 tuning
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) (void) cudaGetLastError();
    const bool rdna34 = rdna34_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName));
    });
    if (rdna34) return rows <= 640 ? 31 : 26;
#elif !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev) && df2_dev_is_sm120(dev)) {
        // Measured RTX 5090 (sm_120) bitwise winners across all 16 Qwen4 & Flash-Next shapes:
        // <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r).
        return rows <= 3072 ? 31 : rows <= 6144 ? 40 : 45;
    }
#endif
    (void) rows;
    return 17;
}
#ifndef DF2_Q4_AUTO
#define DF2_Q4_AUTO(rows) df2_q4_auto(rows)
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
// 0 uncached, 1 legacy default, 2 RDNA3/4, 3 gfx10* Wave32, 4 Wave64 / gfx906.
static int df2_hip_arch_kind() {
    static std::atomic<int> cache[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 1;
    }
    int k = cache[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            if (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName)) {
                k = 2;
            } else if (p.warpSize == 32 && std::strncmp(p.gcnArchName, "gfx10", 5) == 0) {
                k = 3;
            } else if (p.warpSize == 64) {
                k = 4;
            } else {
                k = 1;
            }
        } else {
            (void) cudaGetLastError();
            k = 1;
        }
        cache[dev].store(k, std::memory_order_relaxed);
    }
    return k;
}

static bool df2_hip_q8_auto_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_Q8_HIP_AUTO");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

static bool df2_hip_is_rdna_wave32() {
    static strata::core::PerDeviceFlag<> cache;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return cache.get(dev, [](int d) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, d) != cudaSuccess || p.warpSize != 32) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ||
               strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) ||
               std::strncmp(p.gcnArchName, "gfx10", 5) == 0;
    });
}
#endif

// The Q8_0 variant by matrix size (rows = all the launch's output rows).  On sm_120 (RTX 50 / RTX PRO Blackwell,
// gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): eliminate the rows >= 15000
// cliff that dropped Qwen4 gate+up (12288 rows) into legacy gemm8_kernel<4>, and use 1w x 1r (v24/v26) across all
// shapes (0 spill on sm_120, bitwise identical).
static int df2_q8_auto(int rows) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    if (df2_hip_q8_auto_enabled()) {
        const int k = df2_hip_arch_kind();
        if (k == 2 || k == 3) return rows <= 640 ? 131 : 126;
        if (k == 4) return rows <= 640 ? 138 : 126;
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev) && df2_dev_is_sm120(dev)) {
        // Measured RTX 5090 (sm_120) bitwise winners across all 16 Qwen4 & Flash-Next shapes:
        // <=3072: v24 (1w x 1r u2, 0 spill), >3072: v26 (1w x 1r u8, 0 spill; eliminates 12288-row cliff).
        return rows <= 3072 ? 24 : 26;
    }
#endif
    return rows <= 1024  ? 20
         : rows <= 3072  ? 13
         : rows >= 15000 ? 10
                         : (rows % 32 == 0 ? 1 : 2);
}

static bool df2_q4_fast_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_Q4_FAST");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

template <bool FULL8>
static void launch_gemm4_swar(int v4, const Df2Segs& segs, const int8_t* xqp, const float* xd, int n_in, int ncols, int rows, cudaStream_t st) {
#define DF2_ROWS4_SWAR_CASE(V, W, R, U) case V: gemm4_rows_swar_kernel<W, R, U, FULL8><<<(rows / 8) * (8 / R) / W, W * 32, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
    switch (v4) {
        DF2_ROWS4_SWAR_CASE(17, 2, 2, 2)
        DF2_ROWS4_SWAR_CASE(26, 2, 2, 1)
        DF2_ROWS4_SWAR_CASE(31, 1, 1, 1)
        DF2_ROWS4_SWAR_CASE(38, 2, 1, 1)
        DF2_ROWS4_SWAR_CASE(40, 1, 2, 1)
        DF2_ROWS4_SWAR_CASE(45, 1, 8, 1)
        case 2: gemm4_swar_kernel<2, 2, FULL8><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        default: if (rows % 32 == 0) gemm4_swar_kernel<4, 2, FULL8><<<rows / 32, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                 else gemm4_swar_kernel<2, 2, FULL8><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols);
                 break;
    }
#undef DF2_ROWS4_SWAR_CASE
}

void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc) {
    if (n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1) throw std::invalid_argument("df2_gemm: unsupported shape");
    Df2Segs segs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
        if (mats[i].q4 != mats[0].q4 || mats[i].q4_repack != mats[0].q4_repack)
            throw std::invalid_argument("df2_gemm: one launch, one weight format");
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * n_in / (mats[i].q4 ? 2 : 1)), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t st = (cudaStream_t) stream;
    if (mats[0].q4_repack) {
        if (!mats[0].q4 || (n_in % 1024) != 0)
            throw std::invalid_argument("df2_gemm: q4_repack requires q4=true and n_in divisible by 1024");
        if (ncols > 8) {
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
        const bool full8 = (ncols >= 8);
        if (rows <= 512) {
            if (full8) gemm4_repack_kernel<2, true><<<rows / 8, 64, 0, st>>>(segs, xqp, xd, n_in, ncols);
            else gemm4_repack_kernel<2, false><<<rows / 8, 64, 0, st>>>(segs, xqp, xd, n_in, ncols);
        } else {
            if (full8) gemm4_repack_kernel<4, true><<<rows / 16, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
            else gemm4_repack_kernel<4, false><<<rows / 16, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
        }
        check("gemm4_repack");
        return;
    }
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
    static const bool gemm_lds_on = [] {
        const char* e = std::getenv("STRATA_DF2_GEMM_LDS");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    if (mats[0].q4) {   // the Q4_0 pack: 4 warps a block when the rows allow, else 2; the rows-a-warp variants (bitwise the same results) by matrix size
        static const int tune4 = [] { const char* e = std::getenv("STRATA_DF2_GEMM4"); return e ? std::atoi(e) : 0; }();   // 0: the table; 1: 8 rows a warp as before; 10 and up: that variant for every matrix (bench / A/B)
        if (df2_q4_fast_enabled() && g_gemm_variant == 0 && tune4 == 0) {
            const bool full8 = (ncols >= 8);
            if (n_in == 2048) {
                if (rows > 640) {
                    if (full8) gemm4_lds_k2048_kernel<8, 2, true><<<rows / 16, 256, 0, st>>>(segs, xqp, xd, ncols);
                    else gemm4_lds_k2048_kernel<8, 2, false><<<rows / 16, 256, 0, st>>>(segs, xqp, xd, ncols);
                } else {
                    if (full8) gemm4_lds_k2048_kernel<4, 1, true><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, ncols);
                    else gemm4_lds_k2048_kernel<4, 1, false><<<rows / 4, 128, 0, st>>>(segs, xqp, xd, ncols);
                }
                check("gemm4_lds_k2048");
                return;
            }
            if (n_in >= 4096) {
                if (full8) gemm_rows_lds_k64_kernel<true, true, true><<<rows / 8, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                else gemm_rows_lds_k64_kernel<true, false, true><<<rows / 8, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm4_lds_swar");
                return;
            }
            const int v4_swar = DF2_Q4_AUTO(rows);
            if (full8) launch_gemm4_swar<true>(v4_swar, segs, xqp, xd, n_in, ncols, rows, st);
            else launch_gemm4_swar<false>(v4_swar, segs, xqp, xd, n_in, ncols, rows, st);
            check("gemm4_swar");
            return;
        }
        if (gemm_lds_on && g_gemm_variant == 0 && tune4 == 0 && n_in >= 4096) {
            const bool full8 = (ncols >= 8);
            if (full8) gemm_rows_lds_k64_kernel<true, true><<<rows / 8, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
            else gemm_rows_lds_k64_kernel<true, false><<<rows / 8, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
            check("gemm4_lds");
            return;
        }
        int v4 = g_gemm_variant != 0 ? g_gemm_variant : tune4 >= 10 ? tune4 : tune4 != 0 ? 1 : DF2_Q4_AUTO(rows);
#define DF2_ROWS4_CASE(V, W, R, U) case V: launch_pdl(gemm4_rows_kernel<W, R, U>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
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
    if (gemm_lds_on && g_gemm_variant == 0 && tune == 1 && n_in >= 4096) {
        const bool full8 = (ncols >= 8);
        if (full8) gemm_rows_lds_k64_kernel<false, true><<<rows / 8, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
        else gemm_rows_lds_k64_kernel<false, false><<<rows / 8, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
        check("gemm8_lds");
        return;
    }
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
        DF2_ROWS_CASE(126, 2, 2, 1)
        DF2_ROWS_CASE(131, 1, 1, 1)
        DF2_ROWS_CASE(138, 2, 1, 1)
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

void df2_q4_repack(const void* blocks, void* out, int n_out, int n_in, void* stream) {
    if (n_out <= 0 || (n_out % 4) != 0 || n_in <= 0 || (n_in % 1024) != 0)
        throw std::invalid_argument("df2_q4_repack: requires n_out divisible by 4 and n_in divisible by 1024");
    const int64_t total_lanes = (int64_t) (n_out >> 2) * (n_in >> 10) * 32;
    q4_repack_kernel<<<(unsigned) ((total_lanes + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(out), n_out, n_in);
    check("q4_repack");
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    launch_pdl(quant_rows_kernel, dim3((K / 32 + 7) / 8, ncols), dim3(256), 0, (cudaStream_t) stream, x, K, static_cast<int8_t*>(xq), xd);
    check("quant_rows");
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    launch_pdl(rms_quant_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream, h, gamma, xn, N, eps, static_cast<int8_t*>(xq), xd);
    check("rms_quant");
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream) {
    launch_pdl(conv_quant_kernel, dim3((H / 32 + 7) / 8, rows), dim3(256), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, H, group, static_cast<int8_t*>(xq), xd);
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

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    launch_pdl(topk_part_kernel, dim3(rows, kDf2TopBlocks), dim3(256), 0, (cudaStream_t) stream, logits, n, cval, cidx);
    check("topk_part");
    launch_pdl(topk_merge_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream, cval, cidx, idx_map, val, tok);
    check("topk_merge");
}

void df2_topk_lse(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream,
                  float* full_lse) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk_lse: too many logits per row");
    if (rows <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    float* blk_m_l = (full_lse != nullptr) ? reinterpret_cast<float*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK * 2) : nullptr;
    if (full_lse != nullptr) {
        topk_part_fast_kernel<true><<<dim3(rows, kDf2TopBlocks), 256, 0, st>>>(logits, n, cval, cidx, blk_m_l);
    } else {
        topk_part_fast_kernel<false><<<dim3(rows, kDf2TopBlocks), 256, 0, st>>>(logits, n, cval, cidx);
    }
    check("topk_part_fast");
    topk_merge_fast_kernel<kDf2TopBlocks><<<rows, 256, 0, st>>>(cval, cidx, idx_map, n, val, tok, blk_m_l, full_lse);
    check("topk_merge_fast");
}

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

void df2_select_lse(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                    const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch,
                    const float* full_lse) {
    if (rank != 256) throw std::invalid_argument("df2_select_lse: the selector rank must be 256");
    cudaStream_t st = (cudaStream_t) stream;
    if (pair_scratch != nullptr && rows > 1) {
        const int nblocks = 1 + (rows - 1) * kDf2TopK;
        if (cb_q4) launch_pdl(select_pair_kernel<true>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        else launch_pdl(select_pair_kernel<false>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        check("select_pair");
        select_walk_lse_kernel<<<1, 32, 0, st>>>(pair_scratch, unary, tok, rows, out_tok, out_prob, full_lse);
        check("select_walk_lse");
        return;
    }
    if (cb_q4) select_lse_kernel<true><<<1, 256, 0, st>>>(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, full_lse);
    else select_lse_kernel<false><<<1, 256, 0, st>>>(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, full_lse);
    check("select_lse");
}

bool df2_head_rdna_q6k(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    if (!df2_hip_is_rdna_wave32()) return false;
    if (!weights || !x_q8_1 || !y) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0u) return false;
    if (n_in <= 0 || (n_in & 255) != 0 || n_out <= 0 || ncols < 1 || ncols > 8) return false;
    const size_t smem = static_cast<size_t>(ncols) * static_cast<size_t>(n_in / 32) * 36u;
    if (smem > 49152u) return false;
    const auto* wb = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Df2Q81Block*>(x_q8_1);
    const unsigned blocks = static_cast<unsigned>((n_out + 15) / 16);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    auto launch_nc = [&](auto bpr8_tag) {
        constexpr bool BPR8 = decltype(bpr8_tag)::value;
        switch (ncols) {
            case 1: df2_head_rdna_q6k_kernel<1, 2, BPR8><<<blocks, 256, smem, st>>>(wb, x, y, n_in, n_out); break;
            case 2: df2_head_rdna_q6k_kernel<2, 2, BPR8><<<blocks, 256, smem, st>>>(wb, x, y, n_in, n_out); break;
            case 3: df2_head_rdna_q6k_kernel<3, 2, BPR8><<<blocks, 256, smem, st>>>(wb, x, y, n_in, n_out); break;
            case 4: df2_head_rdna_q6k_kernel<4, 2, BPR8><<<blocks, 256, smem, st>>>(wb, x, y, n_in, n_out); break;
            case 5: df2_head_rdna_q6k_kernel<5, 2, BPR8><<<blocks, 256, smem, st>>>(wb, x, y, n_in, n_out); break;
            case 6: df2_head_rdna_q6k_kernel<6, 2, BPR8><<<blocks, 256, smem, st>>>(wb, x, y, n_in, n_out); break;
            case 7: df2_head_rdna_q6k_kernel<7, 2, BPR8><<<blocks, 256, smem, st>>>(wb, x, y, n_in, n_out); break;
            default: df2_head_rdna_q6k_kernel<8, 2, BPR8><<<blocks, 256, smem, st>>>(wb, x, y, n_in, n_out); break;
        }
    };
    if (n_in == 2048) launch_nc(std::true_type{});
    else launch_nc(std::false_type{});
    check("df2_head_rdna_q6k");
    return true;
#else
    (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) stream;
    return false;
#endif
}

bool df2_head_fused_topk_supported(int ggml_type, int n_in, int ncols) {
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_DF2_HEAD_FUSED_TOPK");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    if (!enabled || n_in != 2048 || ncols < 1 || ncols > 8) return false;
    if (ggml_type != 12 && ggml_type != 2 && ggml_type != 14) return false;
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    return df2_hip_is_rdna_wave32();
#else
    return false;
#endif
}

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
template <int TYPE, bool FULL_LSE>
static void launch_head_fused_topk_nc(int ncols, const void* weights, const void* x_q8_1, int n_out,
                                      float* cval, int32_t* cidx, float* blk_m_l, cudaStream_t st) {
    switch (ncols) {
        case 1: head_fused_topk_kernel<TYPE, 1, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(weights, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 2: head_fused_topk_kernel<TYPE, 2, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(weights, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 3: head_fused_topk_kernel<TYPE, 3, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(weights, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 4: head_fused_topk_kernel<TYPE, 4, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(weights, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 5: head_fused_topk_kernel<TYPE, 5, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(weights, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 6: head_fused_topk_kernel<TYPE, 6, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(weights, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 7: head_fused_topk_kernel<TYPE, 7, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(weights, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 8: head_fused_topk_kernel<TYPE, 8, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(weights, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        default: throw std::invalid_argument("df2_head_fused_topk: ncols out of range");
    }
}
#endif

bool df2_head_fused_topk_ex(int ggml_type, const void* weights, const void* x_q8_1, const int32_t* idx_map, int n_in, int n_out,
                            int ncols, uint32_t* scratch, float* val, int32_t* tok, void* stream, float* full_lse) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    if (n_in != 2048 || ncols < 1 || ncols > 8 || n_out <= 0 || weights == nullptr || x_q8_1 == nullptr ||
        scratch == nullptr || val == nullptr || tok == nullptr) {
        throw std::invalid_argument("df2_head_fused_topk: unsupported shape or null argument");
    }
    if ((reinterpret_cast<uintptr_t>(weights) & 3u) != 0u || (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u) {
        throw std::invalid_argument("df2_head_fused_topk: weights and x_q8_1 must be 4-byte aligned");
    }
    cudaStream_t st = (cudaStream_t) stream;
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) ncols * kDf2HeadFusedBlocks * kDf2TopK);
    float* blk_m_l = (full_lse != nullptr) ? reinterpret_cast<float*>(scratch + (size_t) ncols * kDf2HeadFusedBlocks * kDf2TopK * 2) : nullptr;
    auto disp_type = [&](auto lse_tag) {
        constexpr bool FULL_LSE = decltype(lse_tag)::value;
        if (ggml_type == 12) launch_head_fused_topk_nc<12, FULL_LSE>(ncols, weights, x_q8_1, n_out, cval, cidx, blk_m_l, st);
        else if (ggml_type == 2) launch_head_fused_topk_nc<2, FULL_LSE>(ncols, weights, x_q8_1, n_out, cval, cidx, blk_m_l, st);
        else if (ggml_type == 14) launch_head_fused_topk_nc<14, FULL_LSE>(ncols, weights, x_q8_1, n_out, cval, cidx, blk_m_l, st);
        else throw std::invalid_argument("df2_head_fused_topk: unsupported ggml type");
    };
    if (full_lse != nullptr) disp_type(std::true_type{});
    else disp_type(std::false_type{});
    check("head_fused_topk");
    topk_merge_fast_kernel<kDf2HeadFusedBlocks><<<ncols, 256, 0, st>>>(cval, cidx, idx_map, n_out, val, tok, blk_m_l, full_lse);
    check("head_fused_topk_merge");
    return true;
#else
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) idx_map; (void) n_in; (void) n_out;
    (void) ncols; (void) scratch; (void) val; (void) tok; (void) stream; (void) full_lse;
    return false;
#endif
}

bool df2_head_fused_topk(int ggml_type, const void* weights, const void* x_q8_1, const int32_t* idx_map, int n_in, int n_out,
                         int ncols, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    return df2_head_fused_topk_ex(ggml_type, weights, x_q8_1, idx_map, n_in, n_out, ncols, scratch, val, tok, stream, nullptr);
}

bool df2_head_repack_supported(int ggml_type, int n_in) {
    if (ggml_type != 12 || n_in != 2048) return false;
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    return df2_hip_is_rdna_wave32();
#else
    return false;
#endif
}

void df2_head_repack_q4k(const void* w_q4k, void* head_q, void* head_dm, int n_in, int n_out, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    if (n_in != 2048 || n_out <= 0 || w_q4k == nullptr || head_q == nullptr || head_dm == nullptr) {
        throw std::invalid_argument("df2_head_repack_q4k: invalid shape or null pointer");
    }
    if ((reinterpret_cast<uintptr_t>(w_q4k) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(head_q) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(head_dm) & 3u) != 0u) {
        throw std::invalid_argument("df2_head_repack_q4k: invalid pointer alignment");
    }
    const unsigned blocks = (unsigned) ((n_out + 3) / 4);
    head_repack_q4k_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(w_q4k), static_cast<uint4*>(head_q), static_cast<__half2*>(head_dm), n_out);
    check("head_repack_q4k");
#else
    (void) w_q4k; (void) head_q; (void) head_dm; (void) n_in; (void) n_out; (void) stream;
    throw std::runtime_error("df2_head_repack_q4k: unsupported outside AMD HIP");
#endif
}

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
static bool df2_head_repack_v2_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_HEAD_REPACK_V2");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return on;
}

template <bool FULL_LSE>
static void launch_head_repack_v2_nc(int ncols, const uint4* head_q, const __half2* head_dm, const void* x_q8_1,
                                     int n_out, float* cval, int32_t* cidx, float* blk_m_l, cudaStream_t st) {
    switch (ncols) {
        case 1: head_fused_repack_topk_v2_kernel<1, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 2: head_fused_repack_topk_v2_kernel<2, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 3: head_fused_repack_topk_v2_kernel<3, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 4: head_fused_repack_topk_v2_kernel<4, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 5: head_fused_repack_topk_v2_kernel<5, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 6: head_fused_repack_topk_v2_kernel<6, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 7: head_fused_repack_topk_v2_kernel<7, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        default: throw std::invalid_argument("df2_head_repack_fused_topk: ncols out of range");
    }
}

template <bool FULL_LSE>
static void launch_head_repack_v1_nc(int ncols, const uint4* head_q, const __half2* head_dm, const void* x_q8_1,
                                     int n_out, float* cval, int32_t* cidx, float* blk_m_l, cudaStream_t st) {
    switch (ncols) {
        case 1: head_fused_repack_topk_kernel<1, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 2: head_fused_repack_topk_kernel<2, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 3: head_fused_repack_topk_kernel<3, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 4: head_fused_repack_topk_kernel<4, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 5: head_fused_repack_topk_kernel<5, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 6: head_fused_repack_topk_kernel<6, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        case 7: head_fused_repack_topk_kernel<7, FULL_LSE><<<kDf2HeadFusedBlocks, 256, 0, st>>>(head_q, head_dm, x_q8_1, n_out, cval, cidx, blk_m_l); break;
        default: throw std::invalid_argument("df2_head_repack_fused_topk: ncols out of range");
    }
}
#endif

bool df2_head_repack_fused_topk_ex(const void* head_q, const void* head_dm, const void* x_q8_1, const int32_t* idx_map,
                                   int n_in, int n_out, int ncols, uint32_t* scratch, float* val, int32_t* tok, void* stream,
                                   float* full_lse) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    if (n_in != 2048 || ncols < 1 || ncols > 7 || n_out <= 0 ||
        head_q == nullptr || head_dm == nullptr || x_q8_1 == nullptr ||
        scratch == nullptr || val == nullptr || tok == nullptr) {
        throw std::invalid_argument("df2_head_repack_fused_topk: unsupported shape or null argument");
    }
    if ((reinterpret_cast<uintptr_t>(head_q) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(head_dm) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0u) {
        throw std::invalid_argument("df2_head_repack_fused_topk: invalid buffer alignment");
    }
    cudaStream_t st = (cudaStream_t) stream;
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) ncols * kDf2HeadFusedBlocks * kDf2TopK);
    float* blk_m_l = (full_lse != nullptr) ? reinterpret_cast<float*>(scratch + (size_t) ncols * kDf2HeadFusedBlocks * kDf2TopK * 2) : nullptr;
    const auto* hq = static_cast<const uint4*>(head_q);
    const auto* hdm = static_cast<const __half2*>(head_dm);
    if (df2_head_repack_v2_enabled()) {
        if (full_lse != nullptr) launch_head_repack_v2_nc<true>(ncols, hq, hdm, x_q8_1, n_out, cval, cidx, blk_m_l, st);
        else launch_head_repack_v2_nc<false>(ncols, hq, hdm, x_q8_1, n_out, cval, cidx, blk_m_l, st);
        check("head_fused_repack_topk_v2");
    } else {
        if (full_lse != nullptr) launch_head_repack_v1_nc<true>(ncols, hq, hdm, x_q8_1, n_out, cval, cidx, blk_m_l, st);
        else launch_head_repack_v1_nc<false>(ncols, hq, hdm, x_q8_1, n_out, cval, cidx, blk_m_l, st);
        check("head_fused_repack_topk");
    }
    topk_merge_fast_kernel<kDf2HeadFusedBlocks><<<ncols, 256, 0, st>>>(cval, cidx, idx_map, n_out, val, tok, blk_m_l, full_lse);
    check("head_fused_repack_topk_merge");
    return true;
#else
    (void) head_q; (void) head_dm; (void) x_q8_1; (void) idx_map; (void) n_in; (void) n_out;
    (void) ncols; (void) scratch; (void) val; (void) tok; (void) stream; (void) full_lse;
    return false;
#endif
}

bool df2_head_repack_fused_topk(const void* head_q, const void* head_dm, const void* x_q8_1, const int32_t* idx_map,
                                int n_in, int n_out, int ncols, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    return df2_head_repack_fused_topk_ex(head_q, head_dm, x_q8_1, idx_map, n_in, n_out, ncols, scratch, val, tok, stream, nullptr);
}

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    tap_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, out, out_stride, n_embd, hc);
    check("tap_rows");
}

}  // namespace strata::kernels
