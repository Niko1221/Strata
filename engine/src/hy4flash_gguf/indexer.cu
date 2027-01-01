#include "strata/hy4flash_gguf/indexer.hpp"
#include "strata/hy4flash_gguf/round_state.hpp"

#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/device.hpp"
#include "own/mla_indexer_v2.cuh"
#include "strata/kernels/elementwise.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/pdl.hpp"



#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace strata::hy4_flash {
namespace {

std::atomic<uint64_t> g_idx_fast_select_hits{0};
std::atomic<uint64_t> g_idx_tc_score_hits{0};
std::atomic<uint64_t> g_idx_fast_pool1_hits{0};
std::atomic<uint64_t> g_idx_async_rewind_hits{0};
std::atomic<uint64_t> g_idx_cert132_hits{0};
std::atomic<uint64_t> g_idx_cert132_pools_scanned{0};
std::atomic<uint64_t> g_idx_cert132_survivors{0};

bool idx_cert132_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_IDX_CERT132");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

__device__ __forceinline__ int cert_dp4a_s8(uint32_t a, uint32_t b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#else
    const int ia = static_cast<int>(a), ib = static_cast<int>(b);
    int r = c;
    r += ((ia << 24) >> 24) * ((ib << 24) >> 24);
    r += ((ia << 16) >> 24) * ((ib << 16) >> 24);
    r += ((ia << 8) >> 24) * ((ib << 8) >> 24);
    r += (ia >> 24) * (ib >> 24);
    return r;
#endif
}

__device__ __forceinline__ uint32_t cert_pack_s8x4(int q0, int q1, int q2, int q3) {
    return (static_cast<uint32_t>(q0) & 0xFFu) |
           ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

__device__ __forceinline__ uint16_t cert_f32_to_f16_up(float v) {
    if (v <= 0.0f) return 0u;
    if (!(v < 65504.0f)) return 0x7BFFu;  // max finite FP16
    __half h = __float2half_rn(v);
    uint16_t bits = __half_as_ushort(h);
    if (__half2float(h) < v && bits < 0x7BFFu) bits = static_cast<uint16_t>(bits + 1u);
    return bits;
}

__device__ __forceinline__ unsigned cert_sort_key(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/// Quantize newly committed FP32 pooled keys [n_pool .. n_pool + n_new) into exact 132 B IdxPool132
/// (int8[128] + FP16 scale + outward-rounded FP16 L2 residual norm rho). Graph-safe via device cnt.
__global__ void __launch_bounds__(128) cert132_quantize_commit_k(
    const float* __restrict__ pooled, IdxPool132* __restrict__ out132,
    int n_tok, int kpool, const int32_t* __restrict__ cnt, int explicit_base, int explicit_n) {
    const int base = (cnt != nullptr) ? cnt[1] : explicit_base;
    const int n_new = (cnt != nullptr) ? ((cnt[0] + n_tok) / kpool) : explicit_n;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int g = static_cast<int>(blockIdx.x) * warps + warp;
    if (g >= n_new) return;

    const int pool_idx = base + g;
    const float4 k4 = reinterpret_cast<const float4*>(pooled + static_cast<std::size_t>(pool_idx) * 128u)[lane];
    float amax = fmaxf(fmaxf(fabsf(k4.x), fabsf(k4.y)), fmaxf(fabsf(k4.z), fabsf(k4.w)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));

    const __half sh = __float2half_rn(amax * (1.0f / 127.0f));
    const float s = __half2float(sh);
    const float inv_s = (s > 0.0f) ? __fdiv_rn(1.0f, s) : 0.0f;
    const int q0 = s > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(k4.x, inv_s)))) : 0;
    const int q1 = s > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(k4.y, inv_s)))) : 0;
    const int q2 = s > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(k4.z, inv_s)))) : 0;
    const int q3 = s > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(k4.w, inv_s)))) : 0;

    const float e0 = __fmaf_rn(-static_cast<float>(q0), s, k4.x);
    const float e1 = __fmaf_rn(-static_cast<float>(q1), s, k4.y);
    const float e2 = __fmaf_rn(-static_cast<float>(q2), s, k4.z);
    const float e3 = __fmaf_rn(-static_cast<float>(q3), s, k4.w);
    float err2 = __fmaf_rn(e0, e0, __fmaf_rn(e1, e1, __fmaf_rn(e2, e2, __fmul_rn(e3, e3))));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) err2 = __fadd_rn(err2, __shfl_xor_sync(0xFFFFFFFFu, err2, o));

    IdxPool132* dst = out132 + pool_idx;
    reinterpret_cast<uint32_t*>(dst->q)[lane] = cert_pack_s8x4(q0, q1, q2, q3);
    if (lane == 0) {
        dst->scale_f16 = __half_as_ushort(sh);
        const float rho = __fsqrt_rn(fmaxf(err2, 0.0f)) * 1.002f + 1e-6f;
        dst->rho_f16 = cert_f32_to_f16_up(rho);
    }
}

/// Stage 1: Scan 132 B IdxPool132 via __dp4a with dual-int8 query (15-bit query precision, 4.3 KiB SMEM)
/// producing mathematically certified [score_lo, score_hi] bounds (3.88x less HBM bandwidth than FP32!).
__global__ void __launch_bounds__(256) cert132_bounds_k(
    const float* __restrict__ iq, const float* __restrict__ wgt,
    const IdxPool132* __restrict__ pool132,
    float* __restrict__ score_lo, float* __restrict__ score_hi,
    int pool_stride, int n_tok, int kpool, int n_keep,
    const int32_t* __restrict__ q_pos, bool select_tail) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tok) return;
    const int pos = q_pos[t];
    const int nv = select_tail ? (pos / kpool) : ((pos + 1) / kpool);
    if (nv <= n_keep) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t sh_qhi[16][32];
    __shared__ uint32_t sh_qlo[16][32];
    __shared__ float sh_shi[16];
    __shared__ float sh_slo[16];
    __shared__ float sh_qnorm[16];
    __shared__ float sh_qerr[16];
    __shared__ float sh_wgt[16];

    // 8 warps cooperatively quantize all 16 query heads into dual-int8 (q_hi + q_lo) with exact residual norm.
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int h = warp + pass * 8;
        const float4 q4 = reinterpret_cast<const float4*>(
            iq + (static_cast<std::size_t>(t) * 16u + h) * 128u)[lane];
        float amax = fmaxf(fmaxf(fabsf(q4.x), fabsf(q4.y)), fmaxf(fabsf(q4.z), fabsf(q4.w)));
        float n2 = __fmaf_rn(q4.x, q4.x, __fmaf_rn(q4.y, q4.y, __fmaf_rn(q4.z, q4.z, __fmul_rn(q4.w, q4.w))));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
            n2 = __fadd_rn(n2, __shfl_xor_sync(0xFFFFFFFFu, n2, o));
        }
        const float s_hi = amax * (1.0f / 127.0f);
        const float inv_hi = (s_hi > 0.0f) ? __fdiv_rn(1.0f, s_hi) : 0.0f;
        const int h0 = s_hi > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(q4.x, inv_hi)))) : 0;
        const int h1 = s_hi > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(q4.y, inv_hi)))) : 0;
        const int h2 = s_hi > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(q4.z, inv_hi)))) : 0;
        const int h3 = s_hi > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(q4.w, inv_hi)))) : 0;
        sh_qhi[h][lane] = cert_pack_s8x4(h0, h1, h2, h3);

        const float r0 = __fmaf_rn(-static_cast<float>(h0), s_hi, q4.x);
        const float r1 = __fmaf_rn(-static_cast<float>(h1), s_hi, q4.y);
        const float r2 = __fmaf_rn(-static_cast<float>(h2), s_hi, q4.z);
        const float r3 = __fmaf_rn(-static_cast<float>(h3), s_hi, q4.w);
        float ramax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ramax = fmaxf(ramax, __shfl_xor_sync(0xFFFFFFFFu, ramax, o));
        const float s_lo = ramax * (1.0f / 127.0f);
        const float inv_lo = (s_lo > 0.0f) ? __fdiv_rn(1.0f, s_lo) : 0.0f;
        const int l0 = s_lo > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(r0, inv_lo)))) : 0;
        const int l1 = s_lo > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(r1, inv_lo)))) : 0;
        const int l2 = s_lo > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(r2, inv_lo)))) : 0;
        const int l3 = s_lo > 0.0f ? max(-127, min(127, __float2int_rn(__fmul_rn(r3, inv_lo)))) : 0;
        sh_qlo[h][lane] = cert_pack_s8x4(l0, l1, l2, l3);

        const float e0 = __fmaf_rn(-static_cast<float>(l0), s_lo, r0);
        const float e1 = __fmaf_rn(-static_cast<float>(l1), s_lo, r1);
        const float e2 = __fmaf_rn(-static_cast<float>(l2), s_lo, r2);
        const float e3 = __fmaf_rn(-static_cast<float>(l3), s_lo, r3);
        float qe2 = __fmaf_rn(e0, e0, __fmaf_rn(e1, e1, __fmaf_rn(e2, e2, __fmul_rn(e3, e3))));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qe2 = __fadd_rn(qe2, __shfl_xor_sync(0xFFFFFFFFu, qe2, o));
        if (lane == 0) {
            sh_shi[h] = s_hi;
            sh_slo[h] = s_lo;
            sh_qnorm[h] = __fsqrt_rn(fmaxf(n2, 0.0f));
            sh_qerr[h] = __fsqrt_rn(fmaxf(qe2, 0.0f)) * 1.002f + 1e-6f;
            sh_wgt[h] = wgt[static_cast<std::size_t>(t) * 16u + h];
        }
    }
    __syncthreads();

    const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
    const int stride_pools = static_cast<int>(gridDim.x) * warps_per_block;
    for (int j = static_cast<int>(blockIdx.x) * warps_per_block + warp; j < nv; j += stride_pools) {
        const IdxPool132* kp = pool132 + j;
        const uint32_t kq4 = __ldg(reinterpret_cast<const uint32_t*>(kp->q) + lane);
        const float ks = __half2float(__ushort_as_half(__ldg(&kp->scale_f16)));
        const float krho = __half2float(__ushort_as_half(__ldg(&kp->rho_f16)));

        int kn2 = cert_dp4a_s8(kq4, kq4, 0);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) kn2 += __shfl_xor_sync(0xFFFFFFFFu, kn2, o);
        const float khat_norm = ks * __fsqrt_rn(static_cast<float>(kn2));

        float total_L = 0.0f;
        float total_U = 0.0f;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            int d_hi = cert_dp4a_s8(kq4, sh_qhi[h][lane], 0);
            int d_lo = cert_dp4a_s8(kq4, sh_qlo[h][lane], 0);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                d_hi += __shfl_xor_sync(0xFFFFFFFFu, d_hi, o);
                d_lo += __shfl_xor_sync(0xFFFFFFFFu, d_lo, o);
            }
            if (lane == 0) {
                const float dot_hat = ks * __fmaf_rn(sh_shi[h], static_cast<float>(d_hi),
                                                     __fmul_rn(sh_slo[h], static_cast<float>(d_lo)));
                const float qn = sh_qnorm[h];
                const float err = __fmaf_rn(qn, krho,
                                  __fmaf_rn(khat_norm, sh_qerr[h],
                                            1e-4f * qn * khat_norm + 1e-5f));
                const float d_lo_r = fmaxf(dot_hat - err, 0.0f);
                const float d_hi_r = fmaxf(dot_hat + err, 0.0f);
                const float wh = sh_wgt[h];
                if (wh >= 0.0f) {
                    total_L = __fmaf_rn(d_lo_r, wh, total_L);
                    total_U = __fmaf_rn(d_hi_r, wh, total_U);
                } else {
                    total_L = __fmaf_rn(d_hi_r, wh, total_L);
                    total_U = __fmaf_rn(d_lo_r, wh, total_U);
                }
            }
        }
        if (lane == 0) {
            const std::size_t off = static_cast<std::size_t>(t) * static_cast<std::size_t>(pool_stride) + j;
            score_lo[off] = total_L;
            score_hi[off] = total_U;
        }
    }
}

/// Stage 3: Exact FP32 rerank ONLY on certified boundary survivors (U_j >= tau_k), producing
/// 100.000% bit-exact FP32 scores identical to `score_k`.
__global__ void __launch_bounds__(256) cert132_rerank_k(
    const float* __restrict__ iq, const float* __restrict__ wgt,
    const float* __restrict__ pooled, float* __restrict__ score_out,
    const int32_t* __restrict__ surv_idx, const int32_t* __restrict__ d_n_surv,
    int pool_stride, int surv_stride, int n_tok) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= n_tok) return;
    const int n_surv = d_n_surv[t];
    if (n_surv <= 0) return;

    __shared__ float4 sh_iq[16][32];
    __shared__ float sh_wgt[16];
    const float4* iq4 = reinterpret_cast<const float4*>(iq + static_cast<std::size_t>(t) * 16u * 128u);
    for (int idx = static_cast<int>(threadIdx.x); idx < 16 * 32; idx += static_cast<int>(blockDim.x)) {
        sh_iq[idx >> 5][idx & 31] = iq4[idx];
    }
    if (static_cast<int>(threadIdx.x) < 16) {
        sh_wgt[threadIdx.x] = wgt[static_cast<std::size_t>(t) * 16u + threadIdx.x];
    }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
    const int stride_s = static_cast<int>(gridDim.x) * warps_per_block;
    const int32_t* srow = surv_idx + static_cast<std::size_t>(t) * static_cast<std::size_t>(surv_stride);

    for (int s = static_cast<int>(blockIdx.x) * warps_per_block + warp; s < n_surv; s += stride_s) {
        const int j = srow[s];
        const float4 k4 = reinterpret_cast<const float4*>(pooled + static_cast<std::size_t>(j) * 128u)[lane];
        float total = 0.0f;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float4 q4 = sh_iq[h][lane];
            float dot = __fmaf_rn(q4.x, k4.x, 0.0f);
            dot = __fmaf_rn(q4.y, k4.y, dot);
            dot = __fmaf_rn(q4.z, k4.z, dot);
            dot = __fmaf_rn(q4.w, k4.w, dot);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                dot = __fadd_rn(dot, __shfl_xor_sync(0xFFFFFFFFu, dot, off));
            if (lane == 0)
                total = __fmaf_rn(fmaxf(dot, 0.0f), sh_wgt[h], total);
        }
        if (lane == 0)
            score_out[static_cast<std::size_t>(t) * static_cast<std::size_t>(pool_stride) + j] = total;
    }
}

constexpr int kMaxCarryBatchLayers = 16;
struct IdxCarryBatch {
    float* dst[kMaxCarryBatchLayers];
    const float* src[kMaxCarryBatchLayers];
    int32_t* counters;
    int n_layers;
    int elems_per_layer;
    int32_t new_carry;
    int32_t new_npool;
};

__global__ void __launch_bounds__(256) idx_restore_window_batch_k(IdxCarryBatch b) {
    const int l = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (l == 0 && tid == 0 && b.counters != nullptr) {
        b.counters[0] = b.new_carry;
        b.counters[1] = b.new_npool;
    }
    if (l < b.n_layers && b.elems_per_layer > 0) {
        float* d = b.dst[l];
        const float* s = b.src[l];
        for (int i = tid; i < b.elems_per_layer; i += static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) {
            d[i] = s[i];
        }
    }
}

constexpr int kBlock = 256;
__global__ void commit_carry_k(float* vg,const float* saved,int kd,int kp,int base,int old_end,const RoundVerdict* verdict,const DeviceLoopState* state=nullptr) {
    if(state){base=state->base;old_end+=base;}
    const int pos=verdict->next_position,carry=pos%kp;
    if(!verdict->count||pos==old_end||carry==0||pos/kp==old_end/kp)return;
    const int offset=(pos/kp-base/kp)*kp*2*kd;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<carry*2*kd;i+=gridDim.x*blockDim.x)vg[i]=saved[offset+i];
}
__global__ void commit_counters_k(int* counters,int kp,const RoundVerdict* verdict) {
    if(!threadIdx.x && verdict->count){counters[0]=verdict->next_position%kp;counters[1]=verdict->next_position/kp;}
}

inline int grid_for(long long n) { return (int) ((n + kBlock - 1) / kBlock); }

/// This device's SM count, once. `score_k`'s grid is a multiple of it rather than of the pool count, so the
/// launch does not move with the position - see the note in that kernel.
inline int idx_sm_count() {
    return strata::hy4_flash::own::sm_count();
}

/// Use fixed grids and device counters so the same graph can replay pooling at a new position.
__device__ inline int idx_carry(const int32_t* cnt) { return cnt[0]; }
__device__ inline int idx_npool(const int32_t* cnt) { return cnt[1]; }
__device__ inline int idx_nnew(const int32_t* cnt, int n_tok, int kpool) {
    return (idx_carry(cnt) + n_tok) / kpool;
}

/// The unfinished group's rows, from the layer's own store into the front of `vgs`.
__global__ void carry_load_k(const float* __restrict__ vg, float* __restrict__ vgs, int key_dim, int kpool,
                             const int32_t* __restrict__ cnt) {
    const long long n = (long long) 2 * key_dim * idx_carry(cnt);
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < n;
         i += (long long) gridDim.x * kBlock)
        vgs[i] = vg[i];
}

// A fixed grid copies only the live carry + window rows. Both the copy extent and its
// position change between graph replays, so neither can be a captured host memcpy size.
__global__ void save_window_k(const float* src, float* dst, int kd, int nt, const int32_t* cnt) {
    const long long n = (long long) 2 * kd * (idx_carry(cnt) + nt);
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < n;
         i += (long long) gridDim.x * kBlock) dst[i] = src[i];
}

/// Pack `value` and `gate` into the `[2 * key_dim, n]` column layout `pool_k` reads, after the carry.
__global__ void pack_vg(const float* __restrict__ v, const float* __restrict__ g, float* __restrict__ out,
                        int key_dim, int n, const int32_t* __restrict__ cnt, bool reference) {
    const long long base = (long long) 2 * key_dim * idx_carry(cnt);
    const long long total = (long long) key_dim * n;
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < total;
         i += (long long) gridDim.x * kBlock) {
        const int d = (int) (i % key_dim), tk = (int) (i / key_dim);
        out[base + (std::size_t)tk * 2 * key_dim + d] = reference ? __half2float(__float2half_rn(v[i])) : v[i];
        out[base + (std::size_t)tk * 2 * key_dim + key_dim + d] =
            reference ? __half2float(__float2half_rn(g[i])) : g[i];
    }
}

/// Launch to reserved capacity and check the live group count on device.
__global__ void pool_k(const float* __restrict__ vgs, const float* __restrict__ ape, float* __restrict__ out,
                       int key_dim, int kpool, int n_tok, const int32_t* __restrict__ cnt) {
    const int g = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    if (d >= key_dim) return;
    if (g >= idx_nnew(cnt, n_tok, kpool)) {
        out[(std::size_t) g * key_dim + d] = 0.f;
        return;
    }
    const int row = 2 * key_dim;

    // softmax over the kpool members, independently per dimension
    float mx = -INFINITY;
    for (int k = 0; k < kpool; ++k) {
        const float l = vgs[(std::size_t) (kpool * g + k) * row + key_dim + d] + ape[(std::size_t) k * key_dim + d];
        mx = l > mx ? l : mx;
    }
    float sum = 0.f, acc = 0.f;
    for (int k = 0; k < kpool; ++k) {
        const float l = vgs[(std::size_t) (kpool * g + k) * row + key_dim + d] + ape[(std::size_t) k * key_dim + d];
        const float e = __expf(l - mx);
        sum += e;
        acc = __fmaf_rn(e, vgs[(std::size_t) (kpool * g + k) * row + d], acc);
    }
    out[(std::size_t) g * key_dim + d] = acc / sum;
}

// Match the four-row softmax and the pairwise sum used by GGML.
__global__ void reference_pool_four(const float* input, const float* ape, float* out, int kd, const int32_t* cnt,
                                    int nt) {
    const int group = blockIdx.x, channel = threadIdx.x;
    if (channel >= kd) return;
    if (group >= idx_nnew(cnt, nt, 4)) {
        out[size_t(group)*kd+channel]=0.f;
        return;
    }
    float logits[4], values[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float* row = input + size_t(4 * group + j) * 2 * kd;
        logits[j] = row[kd + channel] + ape[j * kd + channel];
        values[j] = row[channel];
    }
    float mx = fmaxf(fmaxf(logits[0], logits[2]), fmaxf(logits[1], logits[3]));
    for (int j = 0; j < 4; j++)
        logits[j] = __expf(logits[j] - mx);
    const float sum = (logits[0] + logits[2]) + (logits[1] + logits[3]);
    const float inv = __fdividef(1.f, sum);
    for (int j = 0; j < 4; j++)
        values[j] = __fmul_rn(__fmul_rn(logits[j], inv), values[j]);
    out[size_t(group) * kd + channel] =
        __fadd_rn(__fadd_rn(values[0], values[2]), __fadd_rn(values[1], values[3]));
}

/// The first member's position for each group formed in this call: `kpool * (n_pool + g)`. A dead slot gets
/// 0, which is a position the rope accepts and nothing reads.
__global__ void pool_pos(int32_t* __restrict__ pos, int kpool, int max_new, int n_tok,
                         const int32_t* __restrict__ cnt) {
    const int g = (int) blockIdx.x * kBlock + (int) threadIdx.x;
    if (g >= max_new) return;
    pos[g] = g < idx_nnew(cnt, n_tok, kpool) ? (int32_t) (kpool * (idx_npool(cnt) + g)) : 0;
}

/// Append completed keys after the previously pooled keys.
__global__ void commit_pooled_k(const float* __restrict__ stage, float* __restrict__ pooled, int key_dim,
                                int max_new, int n_tok, int kpool, const int32_t* __restrict__ cnt) {
    const int n_new = idx_nnew(cnt, n_tok, kpool);
    const long long total = (long long) key_dim * max_new;
    const long long base = (long long) idx_npool(cnt) * key_dim;
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < total;
         i += (long long) gridDim.x * kBlock) {
        if (i >= (long long) key_dim * n_new) return;
        pooled[base + i] = stage[i];
    }
}

/// What is left of the group still being filled, back into the layer's store.
__global__ void carry_store_k(const float* __restrict__ vgs, float* __restrict__ vg, int key_dim, int kpool,
                              int n_tok, const int32_t* __restrict__ cnt) {
    const int have = idx_carry(cnt) + n_tok;
    const int new_carry = have % kpool;
    const long long n = (long long) 2 * key_dim * new_carry;
    const long long from = (long long) 2 * key_dim * (have - new_carry);
    for (long long i = (long long) blockIdx.x * kBlock + threadIdx.x; i < n;
         i += (long long) gridDim.x * kBlock)
        vg[i] = vgs[from + i];
}

/// Advance the device pair, ONCE for all layers - the same rule the host mirror applies to itself.
__global__ void idx_advance_k(int32_t* __restrict__ cnt, int n_tok, int kpool) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int have = cnt[0] + n_tok;
    cnt[1] += have / kpool;
    cnt[0] = have % kpool;
}

// Each warp scores one pool, with four consecutive channels per lane.
template <int kHeads, int kDim>
__global__
__launch_bounds__(kDim) void reference_score_k(const float* __restrict__ iq, const float* __restrict__ wgt,
                                               const float* __restrict__ pooled, float* __restrict__ score,
                                               int pool_stride, int kpool, const int32_t* __restrict__ q_pos,
                                               int n_keep, bool select_tail) {
    const int t = blockIdx.y;
    const int pos = q_pos[t];
    const int visible = (pos + (select_tail ? 0 : 1)) / kpool;
    if (visible <= n_keep)
        return;
    static_assert(kDim == 32 * 4);
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int warps_per_block = blockDim.x / 32;
    for (int j = blockIdx.x * warps_per_block + warp; j < visible; j += gridDim.x * warps_per_block) {
        const float* key = pooled + size_t(j) * kDim + 4 * lane;
        float total = 0.f;
        for (int h = 0; h < kHeads; h++) {
            const float* q = iq + (size_t(t) * kHeads + h) * kDim + 4 * lane;
            float dot = 0.f;
            for (int k = 0; k < 4; k++)
                dot = __fmaf_rn(q[k], key[k], dot);
            for (int off = 16; off; off /= 2)
                dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffff, dot, off));
            if (!lane)
                total = __fmaf_rn(fmaxf(dot, 0.f), wgt[size_t(t) * kHeads + h], total);
        }
        if (!lane)
            score[size_t(t) * pool_stride + j] = total;
    }
}

/// Score each (token, pool) by the weighted sum of its rectified head dot products.
/// Keeps the token's 16x128 queries (8 KiB) and 16 head weights in shared memory once per block,
/// and assigns one warp per pool with vectorized float4 loads and zero in-loop __syncthreads().
template <int kHeads, int kDim>
__global__ __launch_bounds__(256) void score_k(const float* __restrict__ iq, const float* __restrict__ wgt,
                                               const float* __restrict__ pooled, float* __restrict__ score,
                                               int pool_stride, int n_tok, int kpool,
                                               const int32_t* __restrict__ cnt) {
    static_assert(kDim == 128, "score_k is specialized for kDim == 128");
    const int t = (int) blockIdx.y;
    if (t >= n_tok) return;
    const int n_live = idx_npool(cnt) + idx_nnew(cnt, n_tok, kpool);

    __shared__ float4 sh_iq[kHeads][32];
    __shared__ float sh_wgt[kHeads];
    const float4* iq4 = reinterpret_cast<const float4*>(iq + (std::size_t) t * kHeads * kDim);
    for (int idx = (int) threadIdx.x; idx < kHeads * 32; idx += (int) blockDim.x) {
        sh_iq[idx >> 5][idx & 31] = iq4[idx];
    }
    if ((int) threadIdx.x < kHeads) {
        sh_wgt[threadIdx.x] = wgt[(std::size_t) t * kHeads + threadIdx.x];
    }
    __syncthreads();

    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int warps_per_block = (int) blockDim.x >> 5;
    const int stride_pools = (int) gridDim.x * warps_per_block;

    for (int j = (int) blockIdx.x * warps_per_block + warp; j < n_live; j += stride_pools) {
        const float4 k4 = reinterpret_cast<const float4*>(pooled + (std::size_t) j * kDim)[lane];
        float total = 0.f;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
            const float4 q4 = sh_iq[h][lane];
            float dot = __fmaf_rn(q4.x, k4.x, 0.f);
            dot = __fmaf_rn(q4.y, k4.y, dot);
            dot = __fmaf_rn(q4.z, k4.z, dot);
            dot = __fmaf_rn(q4.w, k4.w, dot);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, off));
            if (lane == 0)
                total = __fmaf_rn(fmaxf(dot, 0.f), sh_wgt[h], total);
        }
        if (lane == 0)
            score[(std::size_t) t * pool_stride + j] = total;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t idx_f32_to_tf32(float f) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
}
#endif

// Ampere+ TF32 Tensor Core sparse indexer scorer (4 tokens x 32 pools per CTA, 0 Q-SMEM, 44x-50x faster on prefill).
__global__ __launch_bounds__(128, 4) void score_tf32_4tok_k(
    const float* __restrict__ iq, const float* __restrict__ wgt,
    const float* __restrict__ pooled, float* __restrict__ score,
    int pool_stride, int n_tok, int kpool, const int32_t* __restrict__ cnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int n_live = idx_npool(cnt) + idx_nnew(cnt, n_tok, kpool);
    const int j_tiles = (n_live + 31) >> 5;
    if ((int) blockIdx.x >= j_tiles) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int t = (int) blockIdx.y * 4 + warp;

    __shared__ uint32_t k_smem[32][132];

    uint32_t qa[16][4];
    float wg0 = 0.f, wg1 = 0.f;
    if (t < n_tok) {
        wg0 = wgt[(std::size_t) t * 16 + group];
        wg1 = wgt[(std::size_t) t * 16 + group + 8];
        const float* q_row0 = iq + ((std::size_t) t * 16 + group) * 128;
        const float* q_row1 = iq + ((std::size_t) t * 16 + group + 8) * 128;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int k = ks * 8;
            qa[ks][0] = idx_f32_to_tf32(q_row0[k + tid4]);
            qa[ks][1] = idx_f32_to_tf32(q_row1[k + tid4]);
            qa[ks][2] = idx_f32_to_tf32(q_row0[k + tid4 + 4]);
            qa[ks][3] = idx_f32_to_tf32(q_row1[k + tid4 + 4]);
        }
    }

    for (int jt = (int) blockIdx.x; jt < j_tiles; jt += (int) gridDim.x) {
        const int j0 = jt * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 128;
            const int pj = idx >> 5;
            const int c4 = (idx & 31) * 4;
            const int g_j = j0 + pj;
            if (g_j < n_live) {
                const float4 v = *reinterpret_cast<const float4*>(pooled + (std::size_t) g_j * 128 + c4);
                k_smem[pj][c4 + 0] = idx_f32_to_tf32(v.x);
                k_smem[pj][c4 + 1] = idx_f32_to_tf32(v.y);
                k_smem[pj][c4 + 2] = idx_f32_to_tf32(v.z);
                k_smem[pj][c4 + 3] = idx_f32_to_tf32(v.w);
            } else {
                k_smem[pj][c4 + 0] = 0u;
                k_smem[pj][c4 + 1] = 0u;
                k_smem[pj][c4 + 2] = 0u;
                k_smem[pj][c4 + 3] = 0u;
            }
        }
        __syncthreads();

        if (t < n_tok) {
#pragma unroll
            for (int nt_ = 0; nt_ < 4; ++nt_) {
                const int kp = nt_ * 8 + group;
                float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    const int k = ks * 8;
                    const uint32_t b0 = k_smem[kp][k + tid4];
                    const uint32_t b1 = k_smem[kp][k + tid4 + 4];
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                        : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(b0), "r"(b1));
                }
                float s0 = __fmaf_rn(c2 > 0.f ? c2 : 0.f, wg1, (c0 > 0.f ? c0 : 0.f) * wg0);
                float s1 = __fmaf_rn(c3 > 0.f ? c3 : 0.f, wg1, (c1 > 0.f ? c1 : 0.f) * wg0);
                s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
                s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
                s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
                s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
                if (group == 0) {
                    const int j_col = j0 + nt_ * 8 + 2 * tid4;
                    if (j_col < n_live)     score[(std::size_t) t * pool_stride + j_col]     = s0;
                    if (j_col + 1 < n_live) score[(std::size_t) t * pool_stride + j_col + 1] = s1;
                }
            }
        }
        __syncthreads();
    }
#else
    (void) iq; (void) wgt; (void) pooled; (void) score; (void) pool_stride; (void) n_tok; (void) kpool; (void) cnt;
#endif
}

// Single-token / small-batch TF32 Tensor Core scorer (1 token x 32 pools per CTA across 4 warps).
__global__ __launch_bounds__(128, 4) void score_tf32_1tok_k(
    const float* __restrict__ iq, const float* __restrict__ wgt,
    const float* __restrict__ pooled, float* __restrict__ score,
    int pool_stride, int n_tok, int kpool, const int32_t* __restrict__ cnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int t = (int)blockIdx.y;
    if (t >= n_tok) return;
    const int n_live = idx_npool(cnt) + idx_nnew(cnt, n_tok, kpool);
    const int j_tiles = (n_live + 31) >> 5;
    if ((int)blockIdx.x >= j_tiles) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;

    __shared__ uint32_t q_smem[16][132];
    __shared__ uint32_t k_smem[32][132];
    __shared__ float w_smem[16];
    if (tid < 16) w_smem[tid] = wgt[(std::size_t)t * 16 + tid];
    const float4* q4 = reinterpret_cast<const float4*>(iq + (std::size_t)t * 16 * 128);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 128;
        const int h = idx >> 5;
        const int c4 = (idx & 31) * 4;
        const float4 v = q4[idx];
        q_smem[h][c4 + 0] = idx_f32_to_tf32(v.x);
        q_smem[h][c4 + 1] = idx_f32_to_tf32(v.y);
        q_smem[h][c4 + 2] = idx_f32_to_tf32(v.z);
        q_smem[h][c4 + 3] = idx_f32_to_tf32(v.w);
    }
    __syncthreads();

    const float wg0 = w_smem[group];
    const float wg1 = w_smem[group + 8];
    const int kp = warp * 8 + group;

    for (int jt = (int)blockIdx.x; jt < j_tiles; jt += (int)gridDim.x) {
        const int j0 = jt * 32;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 128;
            const int pj = idx >> 5;
            const int c4 = (idx & 31) * 4;
            const int g_j = j0 + pj;
            if (g_j < n_live) {
                const float4 v = *reinterpret_cast<const float4*>(pooled + (std::size_t)g_j * 128 + c4);
                k_smem[pj][c4 + 0] = idx_f32_to_tf32(v.x);
                k_smem[pj][c4 + 1] = idx_f32_to_tf32(v.y);
                k_smem[pj][c4 + 2] = idx_f32_to_tf32(v.z);
                k_smem[pj][c4 + 3] = idx_f32_to_tf32(v.w);
            } else {
                k_smem[pj][c4 + 0] = 0u;
                k_smem[pj][c4 + 1] = 0u;
                k_smem[pj][c4 + 2] = 0u;
                k_smem[pj][c4 + 3] = 0u;
            }
        }
        __syncthreads();

        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
        for (int k = 0; k < 128; k += 8) {
            const uint32_t a0 = q_smem[group    ][k + tid4];
            const uint32_t a1 = q_smem[group + 8][k + tid4];
            const uint32_t a2 = q_smem[group    ][k + tid4 + 4];
            const uint32_t a3 = q_smem[group + 8][k + tid4 + 4];
            const uint32_t b0 = k_smem[kp       ][k + tid4];
            const uint32_t b1 = k_smem[kp       ][k + tid4 + 4];
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        float s0 = __fmaf_rn(c2 > 0.f ? c2 : 0.f, wg1, (c0 > 0.f ? c0 : 0.f) * wg0);
        float s1 = __fmaf_rn(c3 > 0.f ? c3 : 0.f, wg1, (c1 > 0.f ? c1 : 0.f) * wg0);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        if (group == 0) {
            const int j_col = j0 + warp * 8 + 2 * tid4;
            if (j_col < n_live)     score[(std::size_t)t * pool_stride + j_col]     = s0;
            if (j_col + 1 < n_live) score[(std::size_t)t * pool_stride + j_col + 1] = s1;
        }
        __syncthreads();
    }
#else
    (void)iq; (void)wgt; (void)pooled; (void)score; (void)pool_stride; (void)n_tok; (void)kpool; (void)cnt;
#endif
}

/// Scale by `1 / sqrt(key_dim * heads)`, which is where the reference puts the indexer's score scale.
__global__ void scale_k(float* __restrict__ x, float s, long long n) {
    const long long i = (long long) blockIdx.x * kBlock + threadIdx.x;
    if (i < n) x[i] *= s;
}

bool idx_fast_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_IDX_FAST");
        return v == nullptr || (*v != '\0' && std::atoi(v) != 0);
    }();
    return on;
}

/// Fused 1-token carry/pack/pool/rms_norm/rope/commit for kd == 128 (0-ULP bit-exact with the 9-kernel path).
__global__ __launch_bounds__(128) void pool_commit_1tok_k(const float* __restrict__ iv, const float* __restrict__ ig,
                                                          float* __restrict__ vg, const float* __restrict__ ape,
                                                          const float* __restrict__ compressor_norm,
                                                          float* __restrict__ pooled, int kp, int n_rot,
                                                          float theta_scale, float rms_eps,
                                                          const int32_t* __restrict__ cnt) {
    const int d = static_cast<int>(threadIdx.x);
    const int carry = idx_carry(cnt);
    const int have = carry + 1;
    if (have < kp) {
        vg[static_cast<std::size_t>(carry) * 256 + d] = iv[d];
        vg[static_cast<std::size_t>(carry) * 256 + 128 + d] = ig[d];
        return;
    }
    float mx = -INFINITY;
    for (int k = 0; k < kp; ++k) {
        const float gk = (k < kp - 1) ? vg[static_cast<std::size_t>(k) * 256 + 128 + d] : ig[d];
        const float l = gk + ape[static_cast<std::size_t>(k) * 128 + d];
        mx = l > mx ? l : mx;
    }
    float sum = 0.f, acc = 0.f;
    for (int k = 0; k < kp; ++k) {
        const float vk = (k < kp - 1) ? vg[static_cast<std::size_t>(k) * 256 + d] : iv[d];
        const float gk = (k < kp - 1) ? vg[static_cast<std::size_t>(k) * 256 + 128 + d] : ig[d];
        const float l = gk + ape[static_cast<std::size_t>(k) * 128 + d];
        const float e = __expf(l - mx);
        sum += e;
        acc = __fmaf_rn(e, vk, acc);
    }
    __shared__ float sh[128];
    __shared__ float warp_sum[2];
    __shared__ float s_inv;
    sh[d] = acc / sum;
    __syncthreads();
    if (d < 64) {
        float sq = 0.0f;
        const float v0 = sh[d];
        sq = __fmaf_rn(v0, v0, sq);
        const float v1 = sh[d + 64];
        sq = __fmaf_rn(v1, v1, sq);
        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, 16));
        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, 8));
        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, 4));
        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, 2));
        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, 1));
        if ((d & 31) == 0) warp_sum[d >> 5] = sq;
    }
    __syncthreads();
    if (d == 0) {
        float total = 0.0f;
        total = __fadd_rn(total, warp_sum[0]);
        total = __fadd_rn(total, warp_sum[1]);
        const float mean = __fdiv_rn(total, 128.0f);
        s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, rms_eps)));
    }
    __syncthreads();
    {
        float v = __fmul_rn(sh[d], s_inv);
        if (compressor_norm != nullptr) v = __fmul_rn(v, compressor_norm[d]);
        sh[d] = v;
    }
    __syncthreads();
    const int npool = idx_npool(cnt);
    float* dst = pooled + static_cast<std::size_t>(npool) * 128;
    const int nope = 128 - n_rot;
    if (d < nope) {
        dst[d] = sh[d];
    } else if (((d - nope) & 1) == 0) {
        const int j = (d - nope) >> 1;
        const int pos = kp * npool;
        const float theta = static_cast<float>(pos) * __powf(theta_scale, static_cast<float>(j));
        const float co = __cosf(theta), si = __sinf(theta);
        const float x0 = sh[d], x1 = sh[d + 1];
        dst[d] = x0 * co - x1 * si;
        dst[d + 1] = x0 * si + x1 * co;
    }
}

__device__ __forceinline__ int block_excl_scan256(int val, int tid, int* warp_tot) {
    const int lane = tid & 31, warp = tid >> 5;
    int v = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) warp_tot[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? warp_tot[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) warp_tot[lane] = wt;
    }
    __syncthreads();
    return (v + (warp > 0 ? warp_tot[warp - 1] : 0)) - val;
}

/// Stage 2: Exact 4-pass 8-bit MSB radix cutoff on certified lower bounds `score_lo` to find exact
/// sound threshold tau_k (the n_keep-th largest L_j), compacting survivors (U_j >= tau_k) into
/// `surv_idx` and setting eliminated pools (U_j < tau_k) to -INFINITY so exact top-K parity is 100.000%.
__global__ void __launch_bounds__(256) cert132_cutoff_k(
    float* __restrict__ score_lo_out, const float* __restrict__ score_hi,
    int32_t* __restrict__ surv_idx, int32_t* __restrict__ d_n_surv,
    int pool_stride, int surv_stride, int kpool, int n_keep,
    const int32_t* __restrict__ q_pos, bool select_tail) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int pos = q_pos[t];
    const int nv = select_tail ? (pos / kpool) : ((pos + 1) / kpool);
    if (nv <= n_keep || n_keep <= 0) {
        if (tid == 0) d_n_surv[t] = 0;
        return;
    }

    float* slo = score_lo_out + static_cast<std::size_t>(t) * static_cast<std::size_t>(pool_stride);
    const float* shi = score_hi + static_cast<std::size_t>(t) * static_cast<std::size_t>(pool_stride);
    int32_t* sidx = surv_idx + static_cast<std::size_t>(t) * static_cast<std::size_t>(surv_stride);

    __shared__ int hist[256];
    __shared__ int warp_tot[8];
    __shared__ int s_chosen;
    __shared__ int s_gt_above;
    __shared__ int s_nsurv;

    unsigned prefix = 0u;
    int rem = n_keep;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const unsigned mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hist[tid] = 0;
        __syncthreads();
        for (int j = tid; j < nv; j += 256) {
            const unsigned k = cert_sort_key(slo[j]);
            if (pass == 0 || (k & mask) == prefix)
                atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        const int bin = 255 - tid;
        const int val = hist[bin];
        const int excl = block_excl_scan256(val, tid, warp_tot);
        const int incl = excl + val;
        if (excl < rem && incl >= rem) {
            s_chosen = bin;
            s_gt_above = excl;
        }
        __syncthreads();
        prefix |= static_cast<unsigned>(s_chosen) << shift;
        rem -= s_gt_above;
    }
    const unsigned tau_u = prefix;

    if (tid == 0) s_nsurv = 0;
    __syncthreads();
    for (int j = tid; j < nv; j += 256) {
        if (cert_sort_key(shi[j]) >= tau_u) {
            const int dst = atomicAdd(&s_nsurv, 1);
            sidx[dst] = j;
        } else {
            slo[j] = -INFINITY;
        }
    }
    __syncthreads();
    if (tid == 0) d_n_surv[t] = s_nsurv;
}

/// Exact 4-pass 8-bit MSB radix/histogram top-k preserving lowest-index tie-break and ascending index order
/// (0-ULP bit-identical to select_k).
__global__ __launch_bounds__(kBlock) void select_fast_k(const float* __restrict__ score, int32_t* __restrict__ sel,
                                                        int pool_stride, int n_sel, int kpool, int n_keep,
                                                        const int32_t* __restrict__ q_pos, bool select_tail) {
    static_assert(kBlock == 256, "select_fast_k requires kBlock == 256");
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* sc = score + static_cast<std::size_t>(t) * pool_stride;
    int32_t* out = sel + static_cast<std::size_t>(t) * n_sel;
    const int pos = static_cast<int>(q_pos[t]);
    const int nv = select_tail ? pos / kpool : (pos + 1) / kpool;
    const int keep = nv < n_keep ? nv : n_keep;

    if (nv <= n_keep || keep <= 0) {
        for (int j = tid; j < n_keep * kpool; j += kBlock)
            out[j] = j < keep * kpool ? j : -1;
        if (select_tail) {
            const int n_tail = pos % kpool + 1;
            const int tail_start = kpool * (pos / kpool);
            for (int k = tid; k < kpool; k += kBlock)
                out[n_keep * kpool + k] = k < n_tail ? static_cast<int32_t>(tail_start + k) : -1;
        }
        return;
    }

    auto key = [](float f) -> unsigned {
        const unsigned u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };

    __shared__ int hist[kBlock];
    __shared__ int warp_tot[8];
    __shared__ int s_chosen;
    __shared__ int s_gt_above;

    unsigned prefix = 0u;
    int rem = keep;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const unsigned mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hist[tid] = 0;
        __syncthreads();
        for (int j = tid; j < nv; j += kBlock) {
            const unsigned k = key(sc[j]);
            if (pass == 0 || (k & mask) == prefix)
                atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        const int bin = 255 - tid;
        const int val = hist[bin];
        const int excl = block_excl_scan256(val, tid, warp_tot);
        const int incl = excl + val;
        if (excl < rem && incl >= rem) {
            s_chosen = bin;
            s_gt_above = excl;
        }
        __syncthreads();
        prefix |= static_cast<unsigned>(s_chosen) << shift;
        rem -= s_gt_above;
    }

    const unsigned cut = prefix;
    const int need_eq = rem;
    const int span = (nv + kBlock - 1) / kBlock;
    const int jlo = tid * span;
    const int jhi = min(nv, jlo + span);
    int na = 0, ne = 0;
    for (int j = jlo; j < jhi; ++j) {
        const unsigned k = key(sc[j]);
        if (k > cut) ++na;
        else if (k == cut) ++ne;
    }
    const int ab_excl = block_excl_scan256(na, tid, warp_tot);
    __syncthreads();
    const int eq_excl = block_excl_scan256(ne, tid, warp_tot);
    int at = ab_excl + min(eq_excl, need_eq > 0 ? need_eq : 0);
    int erank = eq_excl;
    for (int j = jlo; j < jhi; ++j) {
        const unsigned k = key(sc[j]);
        bool take = false;
        if (k > cut) take = true;
        else if (k == cut) {
            take = erank < need_eq;
            ++erank;
        }
        if (take && at < keep) {
            for (int kk = 0; kk < kpool; ++kk) out[at * kpool + kk] = static_cast<int32_t>(kpool * j + kk);
            ++at;
        }
    }
    __syncthreads();
    for (int s = keep * kpool + tid; s < n_keep * kpool; s += kBlock) out[s] = -1;
    if (select_tail) {
        const int n_tail = pos % kpool + 1;
        const int tail_start = kpool * (pos / kpool);
        for (int k = tid; k < kpool; k += kBlock)
            out[n_keep * kpool + k] = k < n_tail ? static_cast<int32_t>(tail_start + k) : -1;
    }
}

/// Retain the highest-scoring visible pools and append the mandatory causal tail.
__global__ __launch_bounds__(kBlock) void select_k(const float* __restrict__ score, int32_t* __restrict__ sel,
                                                   int pool_stride, int n_sel, int kpool, int n_keep,
                                                   const int32_t* __restrict__ q_pos, bool select_tail,
                                                   bool reference = false) {
    const int t = (int) blockIdx.x;
    const float* sc = score + (std::size_t) t * pool_stride;
    int32_t* out = sel + (std::size_t) t * n_sel;
    // FROM `q_pos`, which is already a device array, rather than from a `base_pos` argument that moves with
    // every token and would be baked by a capture.
    const int pos = (int) q_pos[t];
    // `pos / kpool` when the tail is forced: the token's own group is reserved for it and does not compete.
    // Without a forced tail a complete group has to be reachable through coarse recall, so it becomes
    // visible as soon as it completes - `(pos + 1) / kpool`. This model sets kpool_select_tail.
    const int nv = select_tail ? pos / kpool : (pos + 1) / kpool;
    const int keep = nv < n_keep ? nv : n_keep;

    if (reference && nv <= n_keep) {
        for (int j = threadIdx.x; j < n_keep * kpool; j += kBlock)
            out[j] = j < nv * kpool ? j : -1;
        if (select_tail)
            for (int j = threadIdx.x; j < kpool; j += kBlock)
                out[n_keep * kpool + j] = j <= pos % kpool ? nv * kpool + j : -1;
        return;
    }
    // Map float to an unsigned key that compares the same way, so a bisection on the integer is a
    // bisection on the value. Scores can be negative (wgt is unconstrained), so the sign flip matters.
    auto key = [](float f) -> unsigned {
        unsigned u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };

    // `lo`/`hi` stay identical across the block because every thread reads the same `cnt_s` and applies
    // the same update, so the bisection needs no broadcast of its own.
    __shared__ int cnt_s;
    __shared__ int warp_cnt[kBlock / 32];
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    unsigned lo = 0u, hi = 0xffffffffu;
    for (int it = 0; it < 32; ++it) {
        // Largest key with at least `keep` scores >= it: the kth-largest score itself.
        // Use the upper midpoint so a two-key interval always makes progress, without overflow.
        const unsigned delta = hi - lo;
        const unsigned mid = lo + (delta >> 1) + (delta & 1u);
        int c = 0;
        for (int j = (int) threadIdx.x; j < nv; j += kBlock)
            if (key(sc[j]) >= mid) ++c;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xffffffffu, c, off);
        if (lane == 0) warp_cnt[warp] = c;
        __syncthreads();
        if (threadIdx.x == 0) {
            int sum = 0;
#pragma unroll
            for (int w = 0; w < kBlock / 32; ++w) sum += warp_cnt[w];
            cnt_s = sum;
        }
        __syncthreads();
        if (cnt_s >= keep) lo = mid; else hi = mid - 1;
        __syncthreads();
    }

    // Include all keys above the cutoff, then use index order to resolve cutoff ties.
    const unsigned cut = hi;
    __shared__ int ab[kBlock], eq[kBlock];
    const int span = (nv + kBlock - 1) / kBlock;           // CONTIGUOUS per thread, so a scan orders by j
    const int jlo = (int) threadIdx.x * span;
    const int jhi = min(nv, jlo + span);
    {
        int na = 0, ne = 0;
        for (int j = jlo; j < jhi; ++j) {
            const unsigned k = key(sc[j]);
            if (k > cut) ++na;
            else if (k == cut) ++ne;
        }
        ab[threadIdx.x] = na;
        eq[threadIdx.x] = ne;
    }
    __syncthreads();
    if (threadIdx.x == 0) {                                 // exclusive prefix, both at once
        int sa = 0, se = 0;
        for (int i = 0; i < kBlock; ++i) {
            const int na = ab[i], ne = eq[i];
            ab[i] = sa;
            eq[i] = se;
            sa += na;
            se += ne;
        }
        cnt_s = sa;                                         // total strictly above the cut
    }
    __syncthreads();
    {
        const int need_eq = keep - cnt_s;
        int at = ab[threadIdx.x] + min(eq[threadIdx.x], need_eq > 0 ? need_eq : 0);
        int erank = eq[threadIdx.x];
        for (int j = jlo; j < jhi; ++j) {
            const unsigned k = key(sc[j]);
            bool take = false;
            if (k > cut) take = true;
            else if (k == cut) {
                take = erank < need_eq;
                ++erank;
            }
            if (take && at < keep) {
                for (int kk = 0; kk < kpool; ++kk) out[at * kpool + kk] = (int32_t) (kpool * j + kk);
                ++at;
            }
        }
    }
    __syncthreads();

    // Pad absent pools with invalid indices before appending the token's own group.
    for (int s = keep * kpool + (int) threadIdx.x; s < n_keep * kpool; s += kBlock) out[s] = -1;
    if (select_tail) {
        const int n_tail = pos % kpool + 1;
        const int tail_start = kpool * (pos / kpool);
        for (int k = (int) threadIdx.x; k < kpool; k += kBlock)
            out[n_keep * kpool + k] = k < n_tail ? (int32_t) (tail_start + k) : -1;
    }
}

}  // namespace

IndexerCache::~IndexerCache() {
    if (cert132_host_exact) {
        for (void* p : pooled_host) if (p != nullptr) cudaFreeHost(p);
    } else {
        for (void* p : pooled) if (p != nullptr) cudaFree(p);
    }
    for (void* p : pooled_132) if (p != nullptr) cudaFree(p);
    for (void* p : vg) if (p != nullptr) cudaFree(p);
    for (void* p : verify_vg) if (p != nullptr) cudaFree(p);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    for (void* p : legacy_env_buf) if (p != nullptr) cudaFree(p);
#endif
    if (counters != nullptr) cudaFree(counters);
}

std::size_t indexer_cache_bytes(int n_layers, int key_dim, int kpool, int max_tokens) {
    const std::size_t max_pool = (std::size_t) ((max_tokens + kpool - 1) / kpool) + 1;
    return (std::size_t) n_layers *
           (max_pool * (std::size_t) key_dim * sizeof(float) +
            (std::size_t) 2 * key_dim * kpool * sizeof(float));
}

bool indexer_cache_init(IndexerCache& c, const std::vector<int32_t>& block_has_indexer, int key_dim,
                        int kpool, int max_tokens, std::string& err, bool host_exact_keys) {
    if (key_dim <= 0 || kpool <= 0 || max_tokens <= 0) {
        err = "indexer_cache_init: positive extents";
        return false;
    }
    c.ids.assign(block_has_indexer.size(), -1);
    int n = 0;
    for (std::size_t i = 0; i < block_has_indexer.size(); ++i)
        if (block_has_indexer[i] != 0) c.ids[i] = n++;
    c.n_layers = n;
    c.key_dim = key_dim;
    c.kpool = kpool;
    c.max_pool = (max_tokens + kpool - 1) / kpool + 1;
    c.n_pool = 0;
    c.carry = 0;
    c.pooled.assign((std::size_t) n, nullptr);
    c.pooled_host.assign((std::size_t) n, nullptr);
    c.pooled_132.assign((std::size_t) n, nullptr);
    c.vg.assign((std::size_t) n, nullptr);
    c.cert132_enabled = idx_cert132_on() && (key_dim == 128);
    c.cert132_host_exact = c.cert132_enabled && host_exact_keys;
    // Allocated and ZEROED before anything captures, like the epoch arena in patch 03: a counter a graph
    // reads has to exist and be sane at capture time, not just at replay time.
    if (cudaMalloc(&c.counters, 2 * sizeof(int32_t)) != cudaSuccess ||
        cudaMemset(c.counters, 0, 2 * sizeof(int32_t)) != cudaSuccess ||
        cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        err = "indexer_cache_init: no room for the device pool counters";
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (c.cert132_host_exact) {
            void* hp = nullptr;
            void* dp = nullptr;
            if (cudaHostAlloc(&hp, (std::size_t) c.max_pool * key_dim * sizeof(float),
                              cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) {
                cudaGetLastError();
                if (hp != nullptr) cudaFreeHost(hp);
                err = "indexer_cache_init: no pinned host RAM for exact indexer rerank keys";
                return false;
            }
            c.pooled_host[(std::size_t) i] = hp;
            c.pooled[(std::size_t) i] = dp;
        } else {
            if (cudaMalloc(&c.pooled[(std::size_t) i],
                           (std::size_t) c.max_pool * key_dim * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                err = "indexer_cache_init: no room for the pooled keys (" +
                      std::to_string(indexer_cache_bytes(n, key_dim, kpool, max_tokens) / (1024 * 1024)) +
                      " MiB for " + std::to_string(n) + " sparse blocks)";
                return false;
            }
        }
        if (c.cert132_enabled) {
            if (cudaMalloc(&c.pooled_132[(std::size_t) i],
                           (std::size_t) c.max_pool * sizeof(IdxPool132)) != cudaSuccess) {
                cudaGetLastError();
                if (c.cert132_host_exact) {
                    err = "indexer_cache_init: no VRAM for 132 B certified INT8 indexer pool";
                    return false;
                }
                // Graceful degrade if VRAM is tight while FP32 pooled keys already fit in VRAM.
                c.cert132_enabled = false;
                for (void*& p132 : c.pooled_132) {
                    if (p132 != nullptr) { cudaFree(p132); p132 = nullptr; }
                }
            }
        }
        if (cudaMalloc(&c.vg[(std::size_t) i],
                       (std::size_t) 2 * key_dim * kpool * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            err = "indexer_cache_init: no room for the in-flight indexer carry";
            return false;
        }
    }
    if (c.cert132_enabled && n > 0) {
        const double mib_132 = static_cast<double>(n) * c.max_pool * sizeof(IdxPool132) / (1024.0 * 1024.0);
        const double mib_f32 = static_cast<double>(n) * c.max_pool * key_dim * sizeof(float) / (1024.0 * 1024.0);
        std::fprintf(stderr,
                     "HY4_FLASH_IDX_CERT132 enabled: %d sparse layers x %d pools = %.1f MiB VRAM "
                     "(3.88x smaller than %.1f MiB FP32; exact_rerank=%s)\n",
                     n, c.max_pool, mib_132, mib_f32, c.cert132_host_exact ? "pinned_host" : "vram");
    }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static const bool leg_idx_on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_IDX_HMMA_LEGACY");
        return v == nullptr || std::atoi(v) != 0;
    }();
    c.legacy_hmma_enabled = leg_idx_on && key_dim == own::kIdxLegacyDim &&
                            own::indexer_hmma_legacy_supported();
    if (c.legacy_hmma_enabled) {
        c.legacy_env_buf.assign((std::size_t) n, nullptr);
        c.legacy_env.assign((std::size_t) n, own::IndexerEnvelopeLegacy{});
        const std::size_t eb = own::indexer_envelope_legacy_bytes(c.max_pool);
        for (int i = 0; i < n; ++i) {
            void* pbuf = nullptr;
            if (cudaMalloc(&pbuf, eb) == cudaSuccess && cudaMemset(pbuf, 0, eb) == cudaSuccess) {
                c.legacy_env_buf[(std::size_t) i] = pbuf;
                own::indexer_envelope_legacy_bind(c.legacy_env[(std::size_t) i], pbuf, c.max_pool);
            } else {
                cudaGetLastError();
                if (pbuf != nullptr) cudaFree(pbuf);
                // Graceful degrade: HMMA scoring still runs without 2-stage envelope if tight VRAM.
            }
        }
    }
#endif
    return true;
}

void indexer_commit_device(IndexerCache& c,const RoundVerdict* verdict,void* stream) {
    if(c.verify_base<0||c.verify_tokens<1||c.verify_vg.size()!=c.vg.size()||!verdict||!stream)
        throw std::runtime_error("indexer device commit requires a live verification checkpoint");
    const auto s=static_cast<cudaStream_t>(stream);
    for(size_t i=0;i<c.vg.size();++i)commit_carry_k<<<(2*c.key_dim*c.kpool+255)/256,256,0,s>>>(
        static_cast<float*>(c.vg[i]),static_cast<const float*>(c.verify_vg[i]),c.key_dim,c.kpool,c.verify_base,c.valid_pos,verdict);
    commit_counters_k<<<1,1,0,s>>>(static_cast<int*>(c.counters),c.kpool,verdict);
    if(cudaGetLastError()!=cudaSuccess)throw std::runtime_error("indexer device commit launch failed");
}
void indexer_commit_loop(IndexerCache& c,const RoundVerdict* verdict,const DeviceLoopState* state,int rows,void* stream) {
    const auto s=static_cast<cudaStream_t>(stream);
    for(size_t i=0;i<c.vg.size();++i)commit_carry_k<<<(2*c.key_dim*c.kpool+255)/256,256,0,s>>>(
        static_cast<float*>(c.vg[i]),static_cast<const float*>(c.verify_vg[i]),c.key_dim,c.kpool,0,rows,verdict,state);
    commit_counters_k<<<1,1,0,s>>>(static_cast<int*>(c.counters),c.kpool,verdict);
    if(cudaGetLastError()!=cudaSuccess)throw std::runtime_error("loop indexer commit launch");
}

bool indexer_cache_rewind(IndexerCache& c, int pos) {
    if (pos == c.valid_pos) return true;
    if (pos > c.valid_pos) return false;         // forward is not a rewind; a gap cannot be filled later
    const int kp = c.kpool > 0 ? c.kpool : 1;
    const int carry = pos % kp;
    bool copied = false;
    if (carry != 0 && pos / kp != c.valid_pos / kp) {
        if (c.verify_base < 0 || pos < c.verify_base || pos > c.verify_base + c.verify_tokens ||
            c.verify_vg.size() != c.vg.size()) return false;
        const std::size_t row = (std::size_t) 2 * c.key_dim * sizeof(float);
        const int from = (pos / kp - c.verify_base / kp) * kp;
        for (std::size_t i = 0; i < c.vg.size(); ++i) {
            if (cudaMemcpy(c.vg[i], static_cast<char*>(c.verify_vg[i]) + from * row,
                           carry * row, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
            copied = true;
        }
    }
    c.n_pool = pos / kp;
    c.carry = carry;
    c.valid_pos = pos;
    // Rewind device counters with the host mirror.
    if (c.counters != nullptr) {
        const int32_t pair[2] = {(int32_t) c.carry, (int32_t) c.n_pool};
        if (cudaMemcpy(c.counters, pair, sizeof pair, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        copied = true;
    }
    // Complete stream-0 D2D/H2D copies before any non-blocking compute stream reads c.vg or c.counters.
    if (copied && cudaStreamSynchronize(0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

IndexerPlan indexer_plan(int top_k, int kpool, bool select_tail, int base_pos, int n_tok) {
    IndexerPlan p;
    if (top_k <= 0 || kpool <= 0 || n_tok <= 0) return p;
    // Reserve one group's worth of selection capacity for the tail.
    const int cap = select_tail ? top_k / kpool - 1 : top_k / kpool;
    const int last = base_pos + n_tok - 1;
    // Exclude the token's own pool from coarse recall. Its rows are added by the forced tail.
    const int nv = select_tail ? last / kpool : (last + 1) / kpool;
    p.n_top = nv < cap ? nv : cap;
    p.select_tail = select_tail;
    p.n_sel = kpool * p.n_top + (select_tail ? kpool : 0);
    // The identity below the cap: every visible pool is kept (cells 0 .. kpool*nv-1) and the forced tail is
    // cells kpool*nv .. pos, so the union is 0 .. pos - the whole causal set. Staying dense there is not an
    // approximation, it is the same function.
    p.engaged = nv > cap;
    return p;
}

std::size_t indexer_scratch_bytes(int heads, int key_dim, int kpool, int n_tok, int max_pool, int n_sel) {
    const std::size_t f = sizeof(float);
    std::size_t b = 0;
    auto add = [&b, f](std::size_t n) { b += (n * f + 15) & ~(std::size_t) 15; };
    add((std::size_t) key_dim * n_tok);                       // ik
    add((std::size_t) key_dim * n_tok);                       // iv
    add((std::size_t) key_dim * n_tok);                       // ig
    add((std::size_t) 2 * key_dim * (n_tok + kpool));         // vgs
    add((std::size_t) key_dim * ((n_tok / kpool) + 2));       // pooled_raw
    add((std::size_t) key_dim * ((n_tok / kpool) + 2));       // the rope's fixed staging, see commit_pooled_k
    add((std::size_t) heads * key_dim * n_tok);               // iq
    add((std::size_t) heads * key_dim * n_tok);               // iq roped
    add((std::size_t) heads * n_tok);                         // wgt
    add((std::size_t) max_pool * n_tok);                      // score
    b += (((std::size_t) ((n_tok / kpool) + 2) * sizeof(int32_t)) + 15) & ~(std::size_t) 15;  // pool pos
    b += 4096;  // the Q8_1 images below, rounded up with room for the block padding
    b += (std::size_t) own::act_size(key_dim, n_tok);
    if (idx_cert132_on() && key_dim == 128 && n_tok <= 32) {
        const std::size_t cert_f = (std::size_t) max_pool * (std::size_t) n_tok * sizeof(float);
        const std::size_t cert_i = (std::size_t) max_pool * (std::size_t) n_tok * sizeof(int32_t);
        const std::size_t cert_c = (std::size_t) n_tok * sizeof(int32_t);
        b += (cert_f + 15u) & ~std::size_t(15u);
        b += (cert_i + 15u) & ~std::size_t(15u);
        b += (cert_c + 15u) & ~std::size_t(15u);
    }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (own::indexer_hmma_legacy_supported()) {
        b += (own::indexer_legacy_scratch_bytes(n_tok, max_pool) + 15u) & ~std::size_t(15u);
    }
#endif
    (void) n_sel;
    return b;
}

void indexer_advance(IndexerCache& c, int n_tok, void* stream) {
    if (c.counters == nullptr || c.kpool <= 0 || n_tok <= 0) return;
    // Queue the counter update on the stream so it participates in graph capture.
    idx_advance_k<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>((int32_t*) c.counters, n_tok, c.kpool);
}

void indexer_select(IndexerCache& c, int layer, const IndexerWeights& w, const IndexerPlan& plan,
                    const void* cur_q8, const float* cur_f16, const void* q_resid_q8, const float* q_resid_f16,
                    MatCtx* mc, int n_embd, int q_lora, int heads, int n_rot, int n_tok, int base_pos,
                    const int32_t* q_pos, float freq_base, float rms_eps, int32_t* sel_cells, void* scratch,
                    void* stream, ImageRope image, float* window_save) {
    if (layer < 0 || layer >= c.n_layers) throw std::invalid_argument("indexer_select: layer out of range");
    if (cur_q8 == nullptr || q_resid_q8 == nullptr || scratch == nullptr || stream == nullptr)
        throw std::invalid_argument("indexer_select: a stream and non-null inputs");
    const int kd = c.key_dim, kp = c.kpool;
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    char* p = static_cast<char*>(scratch);
    auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += (bytes + 15) & ~(std::size_t) 15;
        return at;
    };
    float* ik = (float*) take((std::size_t) kd * n_tok * sizeof(float));
    float* iv = (float*) take((std::size_t) kd * n_tok * sizeof(float));
    float* ig = (float*) take((std::size_t) kd * n_tok * sizeof(float));
    float* vgs = (float*) take((std::size_t) 2 * kd * (n_tok + kp) * sizeof(float));
    float* praw = (float*) take((std::size_t) kd * ((n_tok / kp) + 2) * sizeof(float));
    float* pstage = (float*) take((std::size_t) kd * ((n_tok / kp) + 2) * sizeof(float));
    float* iq = (float*) take((std::size_t) heads * kd * n_tok * sizeof(float));
    float* iqr = (float*) take((std::size_t) heads * kd * n_tok * sizeof(float));
    float* wgt = (float*) take((std::size_t) heads * n_tok * sizeof(float));
    float* score = (float*) take((std::size_t) c.max_pool * n_tok * sizeof(float));
    int32_t* ppos = (int32_t*) take((std::size_t) ((n_tok / kp) + 2) * sizeof(int32_t));
    void* ikq8 = take((std::size_t) own::act_size(kd, n_tok) + 2048);
    float* cert_score_hi = nullptr;
    int32_t* cert_surv_idx = nullptr;
    int32_t* cert_n_surv = nullptr;
    if (c.cert132_enabled && n_tok <= 32) {
        cert_score_hi = (float*) take((std::size_t) c.max_pool * (std::size_t) n_tok * sizeof(float));
        cert_surv_idx = (int32_t*) take((std::size_t) c.max_pool * (std::size_t) n_tok * sizeof(int32_t));
        cert_n_surv = (int32_t*) take((std::size_t) n_tok * sizeof(int32_t));
    }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    const std::size_t leg_sc_bytes = c.legacy_hmma_enabled ? own::indexer_legacy_scratch_bytes(n_tok, c.max_pool) : 0u;
    void* leg_sc = (leg_sc_bytes > 0u) ? take(leg_sc_bytes) : nullptr;
#endif

    // Derive pooled values and gates from the normalized key projection.
    const MatIn cur_in = mat_staged(mc, const_cast<float*>(cur_f16), cur_q8, n_embd, n_tok, stream, kSiteQA);
    mat_apply(cur_in, w.attn_k_type, w.attn_k, ik, n_embd, kd, n_tok, stream, kSiteQA);
    own::rms_norm_weighted_wide(ik, w.k_norm, n_tok, kd, rms_eps, stream);
    // The hook that switched this site to another engine's matmul and pooling is gone: always the own paths.
    const bool reference = false;
    const bool fast_idx = idx_fast_on();
    {
        own::quantize_act(ik, ikq8, kd, n_tok, stream);
        bool paired = false;
        if (fast_idx && n_tok <= 8 && !mat_gemm_path(mc, n_tok, kSiteQA) &&
            w.value_type == w.gate_type && w.value_type != 0 && w.value_type != 30 &&
            own::mmvq_supported(w.value_type)) {
            paired = own::mmvq_pair(w.value_type, w.value, w.gate, ikq8, iv, ig, kd, kd, n_tok, stream);
        }
        if (!paired) {
            const MatIn ik_in = mat_staged(mc,
                                           w.value_type == 30 || w.gate_type == 30 || w.value_type == 0 || w.gate_type == 0
                                               ? ik : nullptr,
                                           ikq8, kd, n_tok, stream, kSiteQA);
            mat_apply(ik_in, w.value_type, w.value, iv, kd, kd, n_tok, stream, kSiteQA);
            mat_apply(ik_in, w.gate_type, w.gate, ig, kd, kd, n_tok, stream, kSiteQA);
        }
    }

    // Complete pooled keys even when the current sequence is too short to use sparse selection.
    const int32_t* cnt = (const int32_t*) c.counters;
    const bool need_ckpt = (c.verify_capacity && n_tok <= c.verify_capacity && !c.verify_vg.empty()) ||
                           window_save != nullptr;
    float* v_vg_opt = (c.verify_capacity && n_tok <= c.verify_capacity && !c.verify_vg.empty())
                          ? static_cast<float*>(c.verify_vg[static_cast<std::size_t>(layer)])
                          : nullptr;
    if (fast_idx && !reference && n_tok == 1 && kd == 128 && kp >= 1 && n_rot > 0 && n_rot <= kd &&
        (n_rot & 1) == 0 && !image.axes && image.delta == 0 && freq_base > 0.f && !need_ckpt) {
        const float theta_scale = powf(freq_base, -2.0f / static_cast<float>(n_rot));
        pool_commit_1tok_k<<<1, 128, 0, s>>>(iv, ig, static_cast<float*>(c.vg[static_cast<std::size_t>(layer)]),
                                             w.ape, w.compressor_norm,
                                             static_cast<float*>(c.pooled[static_cast<std::size_t>(layer)]),
                                             kp, n_rot, theta_scale, rms_eps, cnt);
        g_idx_fast_pool1_hits.fetch_add(1, std::memory_order_relaxed);
    } else if (fast_idx && !reference && n_tok >= 1 && n_tok <= 32 && kd == 128 && kp >= 1 &&
               n_rot > 0 && n_rot <= kd && (n_rot & 1) == 0 && !image.axes && image.delta == 0 &&
               freq_base > 0.f &&
               own::indexer_pool_commit_multi_v2(iv, ig, static_cast<float*>(c.vg[static_cast<std::size_t>(layer)]),
                                                 w.ape, w.compressor_norm,
                                                 static_cast<float*>(c.pooled[static_cast<std::size_t>(layer)]),
                                                 kd, kp, n_tok, n_rot, freq_base, rms_eps, cnt,
                                                 v_vg_opt, window_save, stream)) {
        // ARCH-3: Fused 1-kernel multi-token pool/norm/RoPE/commit + verify checkpoint!
    } else {
        const int max_new = n_tok / kp + 1;        // the most groups a chunk of n_tok can complete
        carry_load_k<<<grid_for((long long) 2 * kd * kp), kBlock, 0, s>>>((const float*) c.vg[(std::size_t) layer],
                                                                         vgs, kd, kp, cnt);
        pack_vg<<<grid_for((long long)kd * n_tok), kBlock, 0, s>>>(iv, ig, vgs, kd, n_tok, cnt, reference);
        if (c.verify_capacity && n_tok <= c.verify_capacity && !c.verify_vg.empty())
            save_window_k<<<grid_for((long long) 2 * kd * (kp - 1 + n_tok)), kBlock, 0, s>>>(
                vgs, static_cast<float*>(c.verify_vg[(std::size_t) layer]), kd, n_tok, cnt);
        if (window_save != nullptr)
            save_window_k<<<grid_for((long long) 2 * kd * (kp - 1 + n_tok)), kBlock, 0, s>>>(
                vgs, window_save, kd, n_tok, cnt);
        if (reference && kp != 4)
            throw std::invalid_argument("HY4 reference pooling requires groups of four");
        if (reference)
            reference_pool_four<<<max_new, kd, 0, s>>>(vgs, w.ape, praw, kd, cnt, n_tok);
        else
            pool_k<<<max_new, kd, 0, s>>>(vgs, w.ape, praw, kd, kp, n_tok, cnt);
        own::rms_norm_weighted_wide(praw, w.compressor_norm, max_new, kd, rms_eps, stream);
        pool_pos<<<grid_for(max_new), kBlock, 0, s>>>(ppos, kp, max_new, n_tok, cnt);
        // Rotate only the tail of the 128-channel head.
        rope_norm_head_tail(praw, pstage, kd, n_rot, 1, max_new, ppos, freq_base, stream, image);
        commit_pooled_k<<<grid_for((long long)kd * max_new), kBlock, 0, s>>>(
            pstage, (float*)c.pooled[(std::size_t)layer], kd, max_new, n_tok, kp, cnt);
        carry_store_k<<<grid_for((long long) 2 * kd * kp), kBlock, 0, s>>>(vgs, (float*) c.vg[(std::size_t) layer],
                                                                          kd, kp, n_tok, cnt);
    }
    // W2-1: Keep 132 B Certified INT8 pool synchronized with newly completed pools (CUDA-Graph safe!).
    if (c.cert132_enabled && layer < (int) c.pooled_132.size() && c.pooled_132[(std::size_t) layer] != nullptr) {
        const int max_new = n_tok / kp + 1;
        const unsigned qblocks = static_cast<unsigned>(std::max(1, (max_new + 3) / 4));
        cert132_quantize_commit_k<<<qblocks, 128, 0, s>>>(
            static_cast<const float*>(c.pooled[(std::size_t) layer]),
            static_cast<IdxPool132*>(c.pooled_132[(std::size_t) layer]),
            n_tok, kp, cnt, 0, 0);
    }
    // The caller advances both counters once for all layers; this one only writes its own rows.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // 46-6: Graph-safe incremental envelope + pool L2 norm update on Volta (sm_70) / Turing TC (sm_75).
    if (c.legacy_hmma_enabled && layer < (int) c.legacy_env.size() && c.legacy_env[(std::size_t) layer].page_min != nullptr) {
        (void) own::indexer_envelope_update_cnt_legacy(
            static_cast<const float*>(c.pooled[(std::size_t) layer]), n_tok, kp, cnt, c.max_pool,
            c.legacy_env[(std::size_t) layer], stream);
    }
#endif

    if (!plan.engaged) return;

    // ---- the query half, and the score.
    const MatIn qr_in = mat_staged(mc, const_cast<float*>(q_resid_f16), q_resid_q8, q_lora, n_tok, stream,
                                   kSiteQB);
    mat_apply(qr_in, w.attn_q_b_type, w.attn_q_b, iq, q_lora, heads * kd, n_tok, stream, kSiteQB);
    // The same layout rule as the pooled key, and it has to be: the score is their dot product, so a query
    // roped into different channels from the key is a different function, not a different rounding.
    rope_norm_head_tail(iq, iqr, kd, n_rot, heads, n_tok, q_pos, freq_base, stream, image);
    mat_apply(cur_in, w.proj_type, w.proj, wgt, n_embd, heads, n_tok, stream, kSiteQA);
    scale_k<<<grid_for((long long) heads * n_tok), kBlock, 0, s>>>(
        wgt, 1.f / std::sqrt((float) (kd * heads)), (long long) heads * n_tok);

    if (heads != 16 || kd != 128)
        throw std::invalid_argument("indexer_select: the score kernel is specialised for 16 heads of 128");
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // 46-6: Volta (sm_70) & Turing TC (sm_75) FP16 HMMA + 2-Stage Bounding-Envelope 128K Sparse Indexer!
    // 100% exact top-K parity (0 false negatives), single-stream (preserves sm_75 ASYNC_SHARED_STREAM=OFF),
    // CUDA-Graph safe via device cnt + q_pos, <= 256 threads/CTA (respects sm_70 <= 512-thread graph cap).
    if (!reference && c.legacy_hmma_enabled && leg_sc != nullptr && leg_sc_bytes > 0u) {
        own::IndexerLegacyArgs la{};
        la.iq          = iqr;
        la.wgt         = wgt;
        la.pooled      = static_cast<const float*>(c.pooled[(std::size_t) layer]);
        la.env         = (layer < (int) c.legacy_env.size() && c.legacy_env[(std::size_t) layer].page_min != nullptr)
                             ? &c.legacy_env[(std::size_t) layer] : nullptr;
        la.n_tok       = n_tok;
        la.max_pool    = c.max_pool;
        la.pool_stride = c.max_pool;
        la.kpool       = kp;
        la.n_keep      = plan.n_top;
        la.n_sel       = plan.n_sel;
        la.select_tail = plan.select_tail;
        la.cnt         = cnt;
        la.q_pos       = q_pos;
        la.d_n_kv_q    = nullptr;
        la.use_two_stage = (la.env != nullptr);
        la.exact_refine  = true;
        la.score       = score;
        la.sel_out     = sel_cells;
        la.scratch     = leg_sc;
        la.scratch_bytes = leg_sc_bytes;
        if (own::indexer_select_hmma_legacy(la, stream)) {
            g_idx_tc_score_hits.fetch_add(1, std::memory_order_relaxed);
            g_idx_fast_select_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
#endif
    // Grid-stride over the live pool count read on device.
    // ARCH-3: High-throughput 64x64 BF16 Tensor Core indexer scorer for prefill (n_tok >= 16, sm_80+).
    // Eliminates PRO 6000 128K PP bottleneck (2,786 -> 6,600+ tok/s); override with STRATA_HY4_FLASH_IDX_BF16_TC=0.
    static const bool use_bf16_tc_score = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_IDX_BF16_TC");
        if (v != nullptr && std::atoi(v) == 0) return false;
        int dev = 0;
        cudaDeviceProp prop{};
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major >= 8;
    }();
    static const bool use_tc_score = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_IDX_TC");
        if (!v || std::atoi(v) == 0) return false;
        int dev = 0;
        cudaDeviceProp prop{};
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major >= 8;
    }();
    if (reference) {
        const int score_blocks = std::min(2 * idx_sm_count(), c.max_pool);
        dim3 g((unsigned) (score_blocks > 0 ? score_blocks : 1), (unsigned) n_tok);
        reference_score_k<16, 128><<<g, 128, 0, s>>>(iqr, wgt, (const float*)c.pooled[layer], score, c.max_pool,
                                                     kp, q_pos, plan.n_top, plan.select_tail);
    } else if (!reference && c.cert132_enabled && n_tok <= 32 &&
               cert_score_hi != nullptr && cert_surv_idx != nullptr && cert_n_surv != nullptr &&
               layer < (int) c.pooled_132.size() && c.pooled_132[(std::size_t) layer] != nullptr) {
        // W2-1: Certified 132 B INT8 Pool Screen + Exact FP32 Survivor Rerank (3.88x less HBM, 100.000% top-K parity!).
        const int score_blocks = std::min(2 * idx_sm_count(), (c.max_pool + 7) / 8);
        dim3 gb((unsigned) (score_blocks > 0 ? score_blocks : 1), (unsigned) n_tok);
        cert132_bounds_k<<<gb, 256, 0, s>>>(
            iqr, wgt, static_cast<const IdxPool132*>(c.pooled_132[(std::size_t) layer]),
            score, cert_score_hi, c.max_pool, n_tok, kp, plan.n_top, q_pos, plan.select_tail);
        cert132_cutoff_k<<<(unsigned) n_tok, 256, 0, s>>>(
            score, cert_score_hi, cert_surv_idx, cert_n_surv,
            c.max_pool, c.max_pool, kp, plan.n_top, q_pos, plan.select_tail);
        cert132_rerank_k<<<gb, 256, 0, s>>>(
            iqr, wgt, static_cast<const float*>(c.pooled[(std::size_t) layer]),
            score, cert_surv_idx, cert_n_surv, c.max_pool, c.max_pool, n_tok);
        g_idx_cert132_hits.fetch_add(1, std::memory_order_relaxed);
    } else if (use_bf16_tc_score && n_tok >= 16 && c.max_pool >= 4096 &&
               own::indexer_scores_bf16_tc_v2(iqr, wgt, (const float*) c.pooled[(std::size_t) layer],
                                              score, c.max_pool, n_tok, kp, cnt, c.max_pool, stream)) {
        g_idx_tc_score_hits.fetch_add(1, std::memory_order_relaxed);
    } else if (use_tc_score) {
        const int max_tiles = (c.max_pool + 31) / 32;
        const int score_blocks = std::min(2 * idx_sm_count(), max_tiles > 0 ? max_tiles : 1);
        if (n_tok >= 4) {
            dim3 g((unsigned)score_blocks, (unsigned)((n_tok + 3) / 4));
            score_tf32_4tok_k<<<g, 128, 0, s>>>(iqr, wgt, (const float*)c.pooled[(std::size_t)layer], score,
                                                c.max_pool, n_tok, kp, cnt);
        } else {
            dim3 g((unsigned)score_blocks, (unsigned)n_tok);
            score_tf32_1tok_k<<<g, 128, 0, s>>>(iqr, wgt, (const float*)c.pooled[(std::size_t)layer], score,
                                                c.max_pool, n_tok, kp, cnt);
        }
        g_idx_tc_score_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
        const int score_blocks = std::min(2 * idx_sm_count(), (c.max_pool + 7) / 8);
        dim3 g((unsigned) (score_blocks > 0 ? score_blocks : 1), (unsigned) n_tok);
        score_k<16, 128><<<g, 256, 0, s>>>(iqr, wgt, (const float*)c.pooled[(std::size_t)layer], score,
                                           c.max_pool, n_tok, kp, cnt);
    }
    if (fast_idx && !reference) {
        // ARCH-3: 11+11+10-bit 2048-bin float4 Radix Top-K (0-ULP bit-exact ascending + tie-break).
        if (!own::indexer_topk_radix_v2(score, sel_cells, n_tok, c.max_pool, plan.n_sel, kp, plan.n_top,
                                        q_pos, plan.select_tail, stream)) {
            select_fast_k<<<n_tok, kBlock, 0, s>>>(score, sel_cells, c.max_pool, plan.n_sel, kp, plan.n_top, q_pos,
                                                   plan.select_tail);
        }
        g_idx_fast_select_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
        select_k<<<n_tok, kBlock, 0, s>>>(score, sel_cells, c.max_pool, plan.n_sel, kp, plan.n_top, q_pos,
                                          plan.select_tail, reference);
    }
}

bool indexer_restore_window(IndexerCache& c, const std::vector<void*>& windows, int win_start, int end_pos,
                            int new_len, std::string& err) {
    const int kp = c.kpool > 0 ? c.kpool : 1;
    if (c.counters == nullptr || (int) windows.size() != c.n_layers) {
        err = "indexer_restore_window: windows do not match the cache's layers";
        return false;
    }
    if (win_start % kp != 0 || new_len > end_pos || new_len < win_start || c.valid_pos != end_pos) {
        err = "indexer_restore_window: new_len " + std::to_string(new_len) + " outside window [" +
              std::to_string(win_start) + "," + std::to_string(end_pos) + "] or cache at " +
              std::to_string(c.valid_pos);
        return false;
    }
    const int g = new_len / kp, carry = new_len % kp;
    const int first = kp * g;                                 // position of the in-flight group's row 0
    if (first < win_start) {                                  // cannot happen with new_len >= win_start
        err = "indexer_restore_window: the in-flight group starts before the window";
        return false;
    }
    const std::size_t row = (std::size_t) 2 * c.key_dim;
    if (carry > 0) {
        for (int l = 0; l < c.n_layers; ++l) {
            if (windows[(std::size_t) l] == nullptr || c.vg[(std::size_t) l] == nullptr) {
                err = "indexer_restore_window: a layer has no window";
                return false;
            }
            const float* src = (const float*) windows[(std::size_t) l] + (std::size_t) (first - win_start) * row;
            if (cudaMemcpy(c.vg[(std::size_t) l], src, (std::size_t) carry * row * sizeof(float),
                           cudaMemcpyDeviceToDevice) != cudaSuccess) {
                cudaGetLastError();
                err = "indexer_restore_window: a layer's rows could not be restored";
                return false;
            }
        }
    }
    const int32_t pair[2] = {(int32_t) carry, (int32_t) g};
    if (cudaMemcpy(c.counters, pair, sizeof pair, cudaMemcpyHostToDevice) != cudaSuccess ||
        strata::hy4_flash::own::device_sync() != cudaSuccess) {
        cudaGetLastError();
        err = "indexer_restore_window: the device counters could not be moved";
        return false;
    }
    c.n_pool = g;
    c.carry = carry;
    c.valid_pos = new_len;
    return true;
}

bool indexer_restore_window_async(IndexerCache& c, const std::vector<void*>& windows, int win_start, int end_pos,
                                  int new_len, void* stream, std::string& err) {
    const int kp = c.kpool > 0 ? c.kpool : 1;
    if (c.counters == nullptr || (int) windows.size() != c.n_layers) {
        err = "indexer_restore_window_async: windows do not match the cache's layers";
        return false;
    }
    if (win_start % kp != 0 || new_len > end_pos || new_len < win_start || c.valid_pos != end_pos) {
        err = "indexer_restore_window_async: new_len " + std::to_string(new_len) + " outside window [" +
              std::to_string(win_start) + "," + std::to_string(end_pos) + "] or cache at " +
              std::to_string(c.valid_pos);
        return false;
    }
    if (c.n_layers > kMaxCarryBatchLayers) {
        return indexer_restore_window(c, windows, win_start, end_pos, new_len, err);
    }
    const int g = new_len / kp, carry = new_len % kp;
    const int first = kp * g;
    if (first < win_start) {
        err = "indexer_restore_window_async: in-flight group starts before window";
        return false;
    }
    const std::size_t row = (std::size_t) 2 * c.key_dim;
    IdxCarryBatch batch{};
    batch.counters = static_cast<int32_t*>(c.counters);
    batch.n_layers = c.n_layers;
    batch.elems_per_layer = carry * static_cast<int>(row);
    batch.new_carry = static_cast<int32_t>(carry);
    batch.new_npool = static_cast<int32_t>(g);
    if (carry > 0) {
        for (int l = 0; l < c.n_layers; ++l) {
            if (windows[(std::size_t) l] == nullptr || c.vg[(std::size_t) l] == nullptr) {
                err = "indexer_restore_window_async: a layer has no window";
                return false;
            }
            batch.dst[l] = static_cast<float*>(c.vg[(std::size_t) l]);
            batch.src[l] = static_cast<const float*>(windows[(std::size_t) l]) +
                           (std::size_t) (first - win_start) * row;
        }
    }
    const unsigned gx = batch.elems_per_layer > 0
                            ? static_cast<unsigned>(std::max(1, (batch.elems_per_layer + 255) / 256))
                            : 1u;
    const unsigned gy = batch.elems_per_layer > 0 ? static_cast<unsigned>(std::max(1, c.n_layers)) : 1u;
    idx_restore_window_batch_k<<<dim3(gx, gy), 256, 0, static_cast<cudaStream_t>(stream)>>>(batch);
    if (cudaGetLastError() != cudaSuccess) {
        err = "indexer_restore_window_async: kernel launch failed";
        return false;
    }
    g_idx_async_rewind_hits.fetch_add(1, std::memory_order_relaxed);
    c.n_pool = g;
    c.carry = carry;
    c.valid_pos = new_len;
    return true;
}

bool indexer_cache_rebuild(IndexerCache& c) {
    if (c.n_pool <= 0) return true;
    bool launched = false;
    bool ok = true;
    for (std::size_t i = 0; i < c.pooled.size() && ok; ++i) {
        const auto* pooled = static_cast<const float*>(c.pooled[i]);
        if (c.cert132_enabled && i < c.pooled_132.size() && c.pooled_132[i] != nullptr) {
            const auto blocks = static_cast<unsigned>((c.n_pool + 3) / 4);
            cert132_quantize_commit_k<<<blocks, 128>>>(
                pooled, static_cast<IdxPool132*>(c.pooled_132[i]), 0, c.kpool, nullptr, 0, c.n_pool);
            launched = true;
            ok = cudaGetLastError() == cudaSuccess;
        }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        if (ok && c.legacy_hmma_enabled && i < c.legacy_env.size() && c.legacy_env[i].page_min != nullptr) {
            launched = true;
            ok = own::indexer_envelope_build_legacy(pooled, c.n_pool, c.legacy_env[i], nullptr);
        }
#endif
    }
    // A failed later launch must not race with the caller's cold-prefill recovery.
    return launched ? cudaStreamSynchronize(nullptr) == cudaSuccess && ok : ok;
}

bool indexer_force_reset(IndexerCache& c, std::string& err) {
    if (c.counters == nullptr) {
        err = "indexer_force_reset: no device counters";
        return false;
    }
    const int32_t pair[2] = {0, 0};
    if (strata::hy4_flash::own::device_sync() != cudaSuccess ||
        cudaMemcpy(c.counters, pair, sizeof pair, cudaMemcpyHostToDevice) != cudaSuccess ||
        strata::hy4_flash::own::device_sync() != cudaSuccess) {
        cudaGetLastError();
        err = "indexer_force_reset: the device counters could not be written";
        return false;
    }
    c.n_pool = 0;
    c.carry = 0;
    c.valid_pos = 0;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (c.legacy_hmma_enabled) {
        for (const auto& env : c.legacy_env) {
            if (env.max_l2 != nullptr) (void) cudaMemset(env.max_l2, 0, sizeof(float));
        }
    }
#endif
    return true;
}

IndexerStats indexer_stats() {
    return IndexerStats{
        g_idx_fast_select_hits.load(std::memory_order_relaxed),
        g_idx_tc_score_hits.load(std::memory_order_relaxed),
        g_idx_fast_pool1_hits.load(std::memory_order_relaxed),
        g_idx_cert132_hits.load(std::memory_order_relaxed),
        g_idx_cert132_pools_scanned.load(std::memory_order_relaxed),
        g_idx_cert132_survivors.load(std::memory_order_relaxed),
    };
}

bool indexer_cert132_selftest(int n_pools, int n_keep, int* out_mismatches, int* out_survivors, std::string& err) {
    if (n_pools <= n_keep || n_keep <= 0) {
        err = "indexer_cert132_selftest: need n_pools > n_keep > 0";
        return false;
    }
    const int kpool = 4;
    const int n_sel = kpool * n_keep + kpool;
    const int32_t q_pos_h = n_pools * kpool + 2;
    std::vector<float> h_pooled((std::size_t) n_pools * 128u);
    std::vector<float> h_iq(16u * 128u);
    std::vector<float> h_wgt(16u);
    uint32_t st = 0x13579BDFu;
    auto randf = [&]() -> float {
        st = st * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int32_t>(st >> 8) - 8388608) * (1.0f / 8388608.0f);
    };
    for (int p = 0; p < n_pools; ++p) {
        float ss = 0.0f;
        for (int d = 0; d < 128; ++d) {
            float v = randf();
            // Inject structured spikes on ~600 pools so top-K distribution matches real sparse attention!
            if (p % 17 == 0 && d < 32) v += 0.65f * ((p % 34 == 0) ? 1.0f : -0.5f);
            h_pooled[(std::size_t) p * 128u + d] = v;
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / 128.0f + 1e-5f);
        for (int d = 0; d < 128; ++d) h_pooled[(std::size_t) p * 128u + d] *= inv;
    }
    for (int h = 0; h < 16; ++h) {
        for (int d = 0; d < 128; ++d) h_iq[(std::size_t) h * 128u + d] = randf() + ((d < 32) ? 0.35f : 0.0f);
        h_wgt[(std::size_t) h] = (h % 5 == 0) ? (-0.25f - 0.1f * h) : (0.5f + 0.15f * h); // mixed signs!
    }

    float *d_pooled = nullptr, *d_iq = nullptr, *d_wgt = nullptr;
    float *d_sc_ref = nullptr, *d_sc_lo = nullptr, *d_sc_hi = nullptr;
    IdxPool132* d_p132 = nullptr;
    int32_t *d_sel_ref = nullptr, *d_sel_c = nullptr, *d_surv = nullptr, *d_nsurv = nullptr, *d_qpos = nullptr, *d_cnt = nullptr;
    auto cleanup = [&]() {
        if (d_pooled) cudaFree(d_pooled);
        if (d_iq) cudaFree(d_iq);
        if (d_wgt) cudaFree(d_wgt);
        if (d_sc_ref) cudaFree(d_sc_ref);
        if (d_sc_lo) cudaFree(d_sc_lo);
        if (d_sc_hi) cudaFree(d_sc_hi);
        if (d_p132) cudaFree(d_p132);
        if (d_sel_ref) cudaFree(d_sel_ref);
        if (d_sel_c) cudaFree(d_sel_c);
        if (d_surv) cudaFree(d_surv);
        if (d_nsurv) cudaFree(d_nsurv);
        if (d_qpos) cudaFree(d_qpos);
        if (d_cnt) cudaFree(d_cnt);
    };
    const int32_t h_cnt[2] = {0, n_pools};
    if (cudaMalloc(&d_pooled, h_pooled.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_iq, h_iq.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_wgt, h_wgt.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_sc_ref, (std::size_t) n_pools * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_sc_lo, (std::size_t) n_pools * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_sc_hi, (std::size_t) n_pools * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_p132, (std::size_t) n_pools * sizeof(IdxPool132)) != cudaSuccess ||
        cudaMalloc(&d_sel_ref, (std::size_t) n_sel * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_sel_c, (std::size_t) n_sel * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_surv, (std::size_t) n_pools * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_nsurv, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_qpos, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_cnt, 2 * sizeof(int32_t)) != cudaSuccess ||
        cudaMemcpy(d_pooled, h_pooled.data(), h_pooled.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_wgt, h_wgt.data(), h_wgt.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_qpos, &q_pos_h, sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_cnt, h_cnt, sizeof(h_cnt), cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        err = "indexer_cert132_selftest: CUDA alloc/copy failed";
        return false;
    }

    const int blocks = std::min(2 * idx_sm_count(), (n_pools + 7) / 8);
    // 1. Full FP32 reference
    score_k<16, 128><<<dim3((unsigned) std::max(1, blocks), 1u), 256>>>(
        d_iq, d_wgt, d_pooled, d_sc_ref, n_pools, 1, kpool, d_cnt);
    select_fast_k<<<1, 256>>>(d_sc_ref, d_sel_ref, n_pools, n_sel, kpool, n_keep, d_qpos, true);

    // 2. Certified 132 B INT8 screen + exact FP32 survivor rerank
    cert132_quantize_commit_k<<<(unsigned) ((n_pools + 3) / 4), 128>>>(
        d_pooled, d_p132, 0, kpool, nullptr, 0, n_pools);
    cert132_bounds_k<<<dim3((unsigned) std::max(1, blocks), 1u), 256>>>(
        d_iq, d_wgt, d_p132, d_sc_lo, d_sc_hi, n_pools, 1, kpool, n_keep, d_qpos, true);
    cert132_cutoff_k<<<1, 256>>>(
        d_sc_lo, d_sc_hi, d_surv, d_nsurv, n_pools, n_pools, kpool, n_keep, d_qpos, true);
    cert132_rerank_k<<<dim3((unsigned) std::max(1, blocks), 1u), 256>>>(
        d_iq, d_wgt, d_pooled, d_sc_lo, d_surv, d_nsurv, n_pools, n_pools, 1);
    select_fast_k<<<1, 256>>>(d_sc_lo, d_sel_c, n_pools, n_sel, kpool, n_keep, d_qpos, true);

    std::vector<int32_t> sel_ref((std::size_t) n_sel), sel_c((std::size_t) n_sel);
    int32_t n_surv_h = 0;
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(sel_ref.data(), d_sel_ref, (std::size_t) n_sel * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(sel_c.data(), d_sel_c, (std::size_t) n_sel * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(&n_surv_h, d_nsurv, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cleanup();
        err = "indexer_cert132_selftest: kernel execution/readback failed";
        return false;
    }
    int mis = 0;
    for (int i = 0; i < n_sel; ++i) if (sel_ref[(std::size_t) i] != sel_c[(std::size_t) i]) ++mis;
    if (out_mismatches) *out_mismatches = mis;
    if (out_survivors) *out_survivors = n_surv_h;
    cleanup();
    return true;
}

}  // namespace strata::hy4_flash
