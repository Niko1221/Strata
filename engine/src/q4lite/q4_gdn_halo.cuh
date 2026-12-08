// src/q4lite/q4_gdn_halo.cuh - STRATA_HALO_Q4 (Strix Halo gfx1151):
//   1. Single-stream hipGraph-capturable batched GDN decode kernels for B = 1..64 slots:
//        - k_halo_gdn_gates_conv_batch: computes gate/beta + conv1d + SiLU + L2-norm + hist shift for all B slots in 1 launch.
//        - k_halo_gdn_step_norm_batch<false> (FP32 state, EXACT & FAST): bit-identical to fused_gdn_step_norm, 1 launch for all B slots.
//        - k_halo_gdn_step_norm_batch<true>  (BF16 state, FAST only): 30 MiB/slot (2x smaller state & 2x less DRAM R+W at C32/C64),
//          1 launch for all B slots (collapses 192 multi-stream launches + 7-thread OS barrier into 2 single-stream launches!).
//   2. Fast coalesced BF16 <-> FP32 state conversion kernels for prefill/verify interop with gdn_wmma_scan.
//
// Included by q4_gdn.cu only. Never executed when STRATA_HALO_Q4 is off.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace strata::q4lite::halo_gdn {

inline constexpr int kS = 128;
inline constexpr int kRG = 4;
inline constexpr int kRPG = kS / kRG;   // 32 rows per thread
inline constexpr int kMaxBatch = 64;

struct BatchPtrs {
    void* state[kMaxBatch];   // float* (FP32) or uint16_t* (BF16) per row
    float* hist[kMaxBatch];   // [conv_dim][3] per row
};

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t bits = __float_as_uint(f);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ float bf16_to_f32_fast(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void __launch_bounds__(256) k_halo_gdn_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const uint2 v = *reinterpret_cast<const uint2*>(src + i);
        float4 o;
        o.x = __uint_as_float((v.x & 0xFFFFu) << 16);
        o.y = __uint_as_float(v.x & 0xFFFF0000u);
        o.z = __uint_as_float((v.y & 0xFFFFu) << 16);
        o.w = __uint_as_float(v.y & 0xFFFF0000u);
        *reinterpret_cast<float4*>(dst + i) = o;
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) dst[k] = bf16_to_f32_fast(src[k]);
    }
}

__global__ void __launch_bounds__(256) k_halo_gdn_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + i);
        const uint32_t a = static_cast<uint32_t>(f32_to_bf16_rn(v.x)) | (static_cast<uint32_t>(f32_to_bf16_rn(v.y)) << 16);
        const uint32_t b = static_cast<uint32_t>(f32_to_bf16_rn(v.z)) | (static_cast<uint32_t>(f32_to_bf16_rn(v.w)) << 16);
        *reinterpret_cast<uint2*>(dst + i) = make_uint2(a, b);
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) dst[k] = f32_to_bf16_rn(src[k]);
    }
}

// Single-launch batched gates + conv1d + SiLU + L2-norm + in-place hist update for B slots
// Grid: dim3(C / 128, B), Block: 128 threads
__global__ void __launch_bounds__(kS) k_halo_gdn_gates_conv_batch(BatchPtrs ptrs,
                                                                  const float* __restrict__ qkv,
                                                                  const float* __restrict__ conv_w,
                                                                  const float* __restrict__ a_in,
                                                                  const float* __restrict__ b_in,
                                                                  const float* __restrict__ dt_bias,
                                                                  const float* __restrict__ ssm_a,
                                                                  float* __restrict__ h_out,
                                                                  float* __restrict__ gate_out,
                                                                  float* __restrict__ beta_out,
                                                                  int C, int qk_heads, int hv, float eps) {
    __shared__ float part[kS / 32];
    const int hb = static_cast<int>(blockIdx.x);   // 0 .. C/128 - 1
    const int r = static_cast<int>(blockIdx.y);    // 0 .. B - 1
    const int tid = threadIdx.x;                   // 0 .. 127
    if (hb == 0 && tid < hv) {
        const size_t gi = static_cast<size_t>(r) * hv + tid;
        const float v = a_in[gi] + dt_bias[tid];
        const float sp = v > 20.0f ? v : log1pf(expf(v));
        gate_out[gi] = sp * ssm_a[tid];
        beta_out[gi] = 1.0f / (1.0f + expf(-b_in[gi]));
    }
    const int c = hb * kS + tid;
    float* hist = ptrs.hist[r];
    const float v0 = hist[static_cast<size_t>(c) * 3];
    const float v1 = hist[static_cast<size_t>(c) * 3 + 1];
    const float v2 = hist[static_cast<size_t>(c) * 3 + 2];
    const float x = qkv[static_cast<size_t>(r) * C + c];
    const float sum = v0 * conv_w[static_cast<size_t>(c) * 4] +
                      v1 * conv_w[static_cast<size_t>(c) * 4 + 1] +
                      v2 * conv_w[static_cast<size_t>(c) * 4 + 2] +
                      x  * conv_w[static_cast<size_t>(c) * 4 + 3];
    hist[static_cast<size_t>(c) * 3] = v1;
    hist[static_cast<size_t>(c) * 3 + 1] = v2;
    hist[static_cast<size_t>(c) * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if (hb < qk_heads) {
        float sq = y * y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((tid & 31) == 0) part[tid >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h_out[static_cast<size_t>(r) * C + c] = y;
}

// Single-launch batched GDN step + gated RMSNorm for B slots (BF16=false: exact bit-identical FP32; BF16=true: 2x less DRAM R+W)
// Grid: dim3(hv, B), Block: dim3(128, 4) = 512 threads (exact same reduction tree as fused_gdn_step_norm!)
template <bool BF16>
__global__ void __launch_bounds__(kS * kRG) k_halo_gdn_step_norm_batch(BatchPtrs ptrs,
                                                                       const float* __restrict__ h_in,
                                                                       const float* __restrict__ gate,
                                                                       const float* __restrict__ beta,
                                                                       const float* __restrict__ z_in,
                                                                       const float* __restrict__ gamma,
                                                                       float eps,
                                                                       float* __restrict__ y_out,
                                                                       int C, int h_k, int h_v) {
    __shared__ float sk[kS], sq[kS];
    __shared__ float red_kv[kRG][kS];
    __shared__ float red_o[kRG][kS];
    __shared__ float wsum[kS * kRG / 32];

    const int head = static_cast<int>(blockIdx.x);   // 0..hv-1
    const int row = static_cast<int>(blockIdx.y);    // 0..B-1
    const int col = threadIdx.x;                     // 0..127
    const int rg = threadIdx.y;                      // 0..3
    const int tid = rg * kS + col;
    // Qwen4 grouped head pairing (STRATA_GDN_PAIR_GROUPED=1): qh = head / (h_v / h_k)
    const int qh = head / (h_v / h_k);

    const float* hrow = h_in + static_cast<size_t>(row) * C;
    const float* q = hrow;
    const float* k = hrow + static_cast<size_t>(h_k) * kS;
    const float* v = hrow + static_cast<size_t>(2 * h_k) * kS;
    const float* z = z_in + static_cast<size_t>(row) * (static_cast<size_t>(h_v) * kS);
    float* y = y_out + static_cast<size_t>(row) * (static_cast<size_t>(h_v) * kS);

    if (tid < kS) {
        sk[tid] = k[qh * kS + tid];
        sq[tid] = q[qh * kS + tid];
    }

    float s[kRPG];
    const size_t row_stride = static_cast<size_t>(h_v) * kS;
    const size_t off0 = (static_cast<size_t>(rg * kRPG) * h_v + head) * kS + col;
    if constexpr (BF16) {
        uint16_t* base = static_cast<uint16_t*>(ptrs.state[row]) + off0;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = bf16_to_f32_fast(base[r * row_stride]);
    } else {
        float* base = static_cast<float*>(ptrs.state[row]) + off0;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) s[r] = base[r * row_stride];
    }
    __syncthreads();

    const float g = __expf(gate[static_cast<size_t>(row) * h_v + head]);
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < kRPG; ++r) kv = fmaf(s[r], sk[rg * kRPG + r], kv);
    red_kv[rg][col] = kv;
    __syncthreads();

    const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
    const float delta = (v[head * kS + col] - g * kv_col) * beta[static_cast<size_t>(row) * h_v + head];
    float o = 0.0f;
    if constexpr (BF16) {
        uint16_t* base = static_cast<uint16_t*>(ptrs.state[row]) + off0;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * kRPG + r] * delta);
            o = fmaf(s[r], sq[rg * kRPG + r], o);
            base[r * row_stride] = f32_to_bf16_rn(s[r]);
        }
    } else {
        float* base = static_cast<float*>(ptrs.state[row]) + off0;
#pragma unroll
        for (int r = 0; r < kRPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * kRPG + r] * delta);
            o = fmaf(s[r], sq[rg * kRPG + r], o);
            base[r * row_stride] = s[r];
        }
    }
    red_o[rg][col] = o;
    __syncthreads();

    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf(static_cast<float>(kS));
        sq_part = oc * oc;
    }
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / static_cast<float>(kS) + eps);
        const float zz = z[head * kS + col];
        y[head * kS + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
}

// ---- STRATA_HALO_Q4 (fast form): Zero-spill FP16-h GDN WMMA prefill (16-tok tiled conv_l2 -> h16 -> prep/scan -> y16) ----
#if defined(STRATA_USE_HIP)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define HALO_GDN_WMMA11 1
#endif

constexpr int kGwCk = 16;
constexpr int kGwNw = kS / 16;   // 8
constexpr int kGwKp = kS + 8;    // 136
constexpr int kGwAhead = 3;

typedef _Float16 hgw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 hgw_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 hgw_h2 __attribute__((ext_vector_type(2)));
typedef float hgw_f8 __attribute__((ext_vector_type(8)));
typedef float hgw_f4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ hgw_f8 hgw_mma(hgw_h16 a, hgw_h16 b, hgw_f8 c) {
#if defined(HALO_GDN_WMMA11)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();
#endif
}
struct HgwSel { unsigned even, odd; };
__device__ __forceinline__ HgwSel hgw_sel(int hi) { return hi ? HgwSel{0x01000504u, 0x03020706u} : HgwSel{0x05040100u, 0x07060302u}; }
__device__ __forceinline__ hgw_h16 hgw_acc_to_b(hgw_f8 x, HgwSel ps) {
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const hgw_h2 p = {(_Float16) x[2 * m], (_Float16) x[2 * m + 1]};
        const unsigned own = __builtin_bit_cast(unsigned, p);
#if defined(HALO_GDN_WMMA11)
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned other = own;
#endif
        wd[2 * m] = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(hgw_h16, wd);
}
__device__ __forceinline__ hgw_h16 hgw_ld(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(hgw_h16, ab);
}
__device__ __forceinline__ void hgw_lds_wait() {
#if defined(HALO_GDN_WMMA11)
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}
__device__ __forceinline__ void hgw_lds_barrier() {
#if defined(HALO_GDN_WMMA11)
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

// 16-token sliding-window conv1d + SiLU + L2 norm -> FP16 h16 [N, C].
// Reads qkv ~1.19x instead of 4.0x and writes 67 MB FP16 instead of 134 MB FP32 (-14.1 GB across 30 layers!).
template <bool QKV_H16 = false>
__global__ void __launch_bounds__(kS) k_halo_gdn_conv_l2_h16(const float* __restrict__ hist, const void* __restrict__ qkv_in,
                                                             const float* __restrict__ w, _Float16* __restrict__ h16,
                                                             int N, int C, int qk_heads, float eps) {
    __shared__ float part[4];
    const int t0 = static_cast<int>(blockIdx.x) * 16;
    const int head = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int c = head * kS + tid;
    const float w0 = w[static_cast<size_t>(c) * 4 + 0];
    const float w1 = w[static_cast<size_t>(c) * 4 + 1];
    const float w2 = w[static_cast<size_t>(c) * 4 + 2];
    const float w3 = w[static_cast<size_t>(c) * 4 + 3];
    auto rd_qkv = [&](int j) -> float {
        if constexpr (QKV_H16) {
            return static_cast<float>(static_cast<const _Float16*>(qkv_in)[static_cast<size_t>(j) * C + c]);
        } else {
            return static_cast<const float*>(qkv_in)[static_cast<size_t>(j) * C + c];
        }
    };
    auto rd = [&](int j) -> float {
        return j >= 0 ? rd_qkv(j) : hist[static_cast<size_t>(c) * 3 + (j + 3)];
    };
    float x0 = rd(t0 - 3), x1 = rd(t0 - 2), x2 = rd(t0 - 1);
    const int t1 = min(t0 + 16, N);
    const bool is_qk = head < qk_heads;
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll 1
    for (int t = t0; t < t1; ++t) {
        const float x3 = rd_qkv(t);
        const float sum = fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, x0 * w0)));
        float y = sum / (1.0f + __expf(-sum));
        if (is_qk) {
            float sq = y * y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) part[warp] = sq;
            __syncthreads();
            const float ss = (part[0] + part[1]) + (part[2] + part[3]);
            y *= rsqrtf(ss + eps);
            __syncthreads();
        }
        h16[static_cast<size_t>(t) * C + c] = (_Float16) y;
        x0 = x1; x1 = x2; x2 = x3;
    }
}

// Prep kernel reading FP16 h16 directly via uint4 (2x less DRAM, 2x fewer loads, 0 FP32->FP16 casts).
template <int HK, int HV, int C>
__global__ void __launch_bounds__(32 * (HV / HK)) k_halo_gdn_wmma_prep_h16(const _Float16* __restrict__ h16,
                                                                           const float* __restrict__ gate,
                                                                           const float* __restrict__ beta,
                                                                           _Float16* __restrict__ tp, int64_t T) {
    constexpr int VPK = HV / HK;
    __shared__ float sa[VPK][kGwCk * kGwCk], sg[VPK][kGwCk], sb[VPK][kGwCk];
    const int qh = blockIdx.x, ch = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int vh = qh * VPK + w;
    const int64_t t0 = static_cast<int64_t>(ch) * kGwCk;
    hgw_f8 kk = {}, qk = {};
    {
        const bool ok = t0 + c < T;
        const _Float16* ht = h16 + (ok ? t0 + c : 0) * C;
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
            uint4 ku[2] = {}, qu[2] = {};
            if (ok) {
                ku[0] = *reinterpret_cast<const uint4*>(ht + HK * kS + qh * kS + 16 * j);
                ku[1] = *reinterpret_cast<const uint4*>(ht + HK * kS + qh * kS + 16 * j + 8);
                qu[0] = *reinterpret_cast<const uint4*>(ht + qh * kS + 16 * j);
                qu[1] = *reinterpret_cast<const uint4*>(ht + qh * kS + 16 * j + 8);
            }
            const hgw_h16 ka = __builtin_bit_cast(hgw_h16, ku);
            const hgw_h16 qa = __builtin_bit_cast(hgw_h16, qu);
            kk = hgw_mma(ka, ka, kk);
            qk = hgw_mma(qa, ka, qk);
        }
    }
    if (l < kGwCk) {
        const bool ok = t0 + l < T;
        float g = ok ? gate[(t0 + l) * HV + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < kGwCk; o <<= 1) {
            const float u = __shfl_up(g, o, kGwCk);
            if (l >= o) g += u;
        }
        sg[w][l] = g;
        sb[w][l] = ok ? beta[(t0 + l) * HV + vh] : 0.0f;
    }
    hgw_lds_wait();
    _Float16* out = tp + (static_cast<int64_t>(ch) * HV + vh) * (2 * kGwCk * kGwCk);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int t = 2 * v + hi;
        sa[w][t * kGwCk + c] = c < t ? sb[w][t] * __expf(sg[w][t] - sg[w][c]) * kk[v] : 0.0f;
        out[kGwCk * kGwCk + t * kGwCk + c] = (_Float16) (c <= t ? __expf(sg[w][t] - sg[w][c]) * qk[v] : 0.0f);
    }
    hgw_lds_wait();
    if (l < kGwCk) {
        float tc[kGwCk];
#pragma unroll
        for (int t = 0; t < kGwCk; ++t) {
            float v = t == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < t; ++k) v = fmaf(-sa[w][t * kGwCk + k], tc[k], v);
            tc[t] = v;
            out[t * kGwCk + c] = (_Float16) v;
        }
    }
}

struct HgwChunkH16 {
    uint4 k, q, v;   // 12 VGPRs instead of 24 VGPRs -> 0 B spill!
    float g, b;
    unsigned tp;
};
template <int HK, int HV, int C>
__device__ __forceinline__ void hgw_load_h16(HgwChunkH16& in, const _Float16* __restrict__ h16,
                                             const float* __restrict__ gate, const float* __restrict__ beta,
                                             const unsigned* __restrict__ tp, int64_t t0, int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, r = (threadIdx.x & 15) * 8;
    const _Float16* ht = h16 + min(t0 + t, T - 1) * C;
    in.tp = tp[((t0 / kGwCk) * HV + vh) * (kGwCk * kGwCk) + threadIdx.x];
    in.k = *reinterpret_cast<const uint4*>(ht + HK * kS + qh * kS + r);
    in.q = *reinterpret_cast<const uint4*>(ht + qh * kS + r);
    in.v = *reinterpret_cast<const uint4*>(ht + 2 * HK * kS + vh * kS + r);
    if (threadIdx.x < kGwCk) {
        const int64_t tl = min(t0 + threadIdx.x, T - 1);
        in.g = gate[tl * HV + vh];
        in.b = beta[tl * HV + vh];
    }
}
template <int HK, int HV, int C, bool Z_H16 = false>
__device__ __forceinline__ unsigned hgw_touch_h16(const _Float16* __restrict__ h16, const void* __restrict__ z,
                                                  int64_t t0, int64_t T, int vh, int qh) {
    const int t = threadIdx.x >> 4, part = threadIdx.x & 15, kind = part >> 2;
    if (t0 + t >= T) return 0u;
    if (kind == 3) {
        if constexpr (Z_H16)
            return static_cast<unsigned>(static_cast<const uint16_t*>(z)[(t0 + t) * HV * kS + vh * kS + 32 * (part & 3)]);
        else
            return __float_as_uint(static_cast<const float*>(z)[(t0 + t) * HV * kS + vh * kS + 32 * (part & 3)]);
    }
    const _Float16* p = kind == 0 ? h16 + (t0 + t) * C + HK * kS + qh * kS
                      : kind == 1 ? h16 + (t0 + t) * C + qh * kS
                                  : h16 + (t0 + t) * C + 2 * HK * kS + vh * kS;
    return static_cast<unsigned>(*reinterpret_cast<const uint16_t*>(p + 32 * (part & 3)));
}

// Zero-spill WMMA scan reading FP16 h16 directly and writing y16 directly (consumed by dense_gemm_fwht_h16).
template <int HK, int HV, int C, bool Z_H16 = false>
__global__ void __launch_bounds__(kGwNw * 32) k_halo_gdn_wmma_scan_h16(float* __restrict__ state,
                                                                       const _Float16* __restrict__ h16,
                                                                       const float* __restrict__ gate,
                                                                       const float* __restrict__ beta,
                                                                       const void* __restrict__ z,
                                                                       const float* __restrict__ gamma,
                                                                       const unsigned* __restrict__ tp, float eps,
                                                                       uint16_t* __restrict__ y16, int64_t T, int64_t ld16) {
    constexpr int VPK = HV / HK;
    __shared__ __attribute__((aligned(16))) _Float16 sk[kGwCk * kGwKp], sq[kGwCk * kGwKp], skt[kS * kGwCk],
        stp[2 * kGwCk * kGwCk];
    __shared__ __attribute__((aligned(16))) float sv[kGwCk * kS], so[kGwCk * kS], sn[kGwCk * kGwNw];
    __shared__ float sg[kGwCk], sb[kGwCk], sgam[kS];
    const _Float16 *st_ = stp, *sp_ = stp + kGwCk * kGwCk;
    const int vh = blockIdx.x, qh = vh / VPK, w = threadIdx.x >> 5, l = threadIdx.x & 31, c = l & 15, hi = l >> 4;
    const int col = 16 * w + c;
    const int st = threadIdx.x >> 4, sr = (threadIdx.x & 15) * 8;
    const size_t rs = static_cast<size_t>(HV) * kS;
    const HgwSel ps = hgw_sel(hi);
    hgw_f8 s[kS / 16];
#pragma unroll
    for (int j = 0; j < kS / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) s[j][v] = state[static_cast<size_t>(16 * j + 2 * v + hi) * rs + static_cast<size_t>(vh) * kS + col];
    if (threadIdx.x < kS) sgam[threadIdx.x] = gamma[threadIdx.x];
    const float out_scale = rsqrtf(static_cast<float>(kS));
    HgwChunkH16 cur;
    hgw_load_h16<HK, HV, C>(cur, h16, gate, beta, tp, 0, T, vh, qh);
    unsigned touched = 0;
    hgw_f4 z0 = {}, z1 = {};
    auto store_rows = [&](int64_t c0) {
        if (c0 + st >= T) return;
        const float* o = &so[st * kS + sr];
        hgw_h8 r;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float zv = i < 4 ? z0[i] : z1[i - 4];
            r[i] = (_Float16) (o[i] * (1.0f / (1.0f + __expf(-zv))));
        }
        *reinterpret_cast<uint4*>(y16 + (c0 + st) * ld16 + vh * kS + sr) = __builtin_bit_cast(uint4, r);
    };
    for (int64_t t0 = 0; t0 < T; t0 += kGwCk) {
        {
            const hgw_h8 kh = __builtin_bit_cast(hgw_h8, cur.k);
            const hgw_h8 vh8 = __builtin_bit_cast(hgw_h8, cur.v);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                skt[(sr + i) * kGwCk + st] = kh[i];
                sv[st * kS + sr + i] = static_cast<float>(vh8[i]);
            }
            *reinterpret_cast<uint4*>(&sk[st * kGwKp + sr]) = cur.k;
            *reinterpret_cast<uint4*>(&sq[st * kGwKp + sr]) = cur.q;
            reinterpret_cast<unsigned*>(stp)[threadIdx.x] = cur.tp;
            if (threadIdx.x < kGwCk) {
                const bool ok = t0 + l < T;
                float g = ok ? cur.g : 0.0f;
#pragma unroll
                for (int o = 1; o < kGwCk; o <<= 1) {
                    const float u = __shfl_up(g, o, kGwCk);
                    if (l >= o) g += u;
                }
                sg[l] = g;
                sb[l] = ok ? cur.b : 0.0f;
            }
        }
        if (t0 + kGwCk < T) hgw_load_h16<HK, HV, C>(cur, h16, gate, beta, tp, t0 + kGwCk, T, vh, qh);
        const unsigned touch_now = hgw_touch_h16<HK, HV, C, Z_H16>(h16, z, t0 + kGwAhead * kGwCk, T, vh, qh);
        hgw_lds_barrier();
        if (t0 > 0) store_rows(t0 - kGwCk);
        __asm__ volatile("" ::"v"(touched));
        touched = touch_now;
        {
            const int64_t tz = min(t0 + st, T - 1);
            if constexpr (Z_H16) {
                const uint4 zh = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(z) + tz * HV * kS + vh * kS + sr);
                const hgw_h8 z8 = __builtin_bit_cast(hgw_h8, zh);
                z0 = hgw_f4{static_cast<float>(z8[0]), static_cast<float>(z8[1]), static_cast<float>(z8[2]), static_cast<float>(z8[3])};
                z1 = hgw_f4{static_cast<float>(z8[4]), static_cast<float>(z8[5]), static_cast<float>(z8[6]), static_cast<float>(z8[7])};
            } else {
                const float* zf = static_cast<const float*>(z) + tz * HV * kS + vh * kS + sr;
                z0 = *reinterpret_cast<const hgw_f4*>(zf);
                z1 = *reinterpret_cast<const hgw_f4*>(zf + 4);
            }
        }
        hgw_f8 x = {}, qs = {};
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) {
            const hgw_h16 b = hgw_acc_to_b(s[j], ps);
            x = hgw_mma(hgw_ld(sk + c * kGwKp + 16 * j), b, x);
            qs = hgw_mma(hgw_ld(sq + c * kGwKp + 16 * j), b, qs);
        }
        hgw_f8 y;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            y[v] = sb[t] * (sv[t * kS + col] - __expf(sg[t]) * x[v]);
        }
        const hgw_f8 d = hgw_mma(hgw_ld(st_ + c * kGwCk), hgw_acc_to_b(y, ps), hgw_f8{});
        hgw_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) o[v] = __expf(sg[2 * v + hi]) * qs[v];
        o = hgw_mma(hgw_ld(sp_ + c * kGwCk), hgw_acc_to_b(d, ps), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] *= out_scale;
            float p = o[v] * o[v];
#pragma unroll
            for (int m = 1; m < 16; m <<= 1) p += __shfl_xor(p, m);
            if (c == 0) sn[(2 * v + hi) * kGwNw + w] = p;
        }
        const float gl = sg[kGwCk - 1];
        hgw_f8 dd;
#pragma unroll
        for (int v = 0; v < 8; ++v) dd[v] = __expf(gl - sg[2 * v + hi]) * d[v];
        const hgw_h16 db = hgw_acc_to_b(dd, ps);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < kS / 16; ++j) s[j] = hgw_mma(hgw_ld(skt + (16 * j + c) * kGwCk), db, s[j] * eg);
        hgw_lds_barrier();
        const float g_col = sgam[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            const hgw_f4 n0 = *reinterpret_cast<const hgw_f4*>(&sn[t * kGwNw]), n1 = *reinterpret_cast<const hgw_f4*>(&sn[t * kGwNw + 4]);
            const float ss = n0[0] + n0[1] + n0[2] + n0[3] + n1[0] + n1[1] + n1[2] + n1[3];
            so[t * kS + col] = o[v] * rsqrtf(ss * (1.0f / kS) + eps) * g_col;
        }
    }
    __asm__ volatile("" ::"v"(touched));
    hgw_lds_barrier();
    store_rows((T - 1) / kGwCk * kGwCk);
    __asm__ volatile("" : "+s"(state));
#pragma unroll
    for (int j = 0; j < kS / 16; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) state[static_cast<size_t>(16 * j + 2 * v + hi) * rs + static_cast<size_t>(vh) * kS + col] = s[j][v];
}
#endif   // STRATA_USE_HIP

}  // namespace strata::q4lite::halo_gdn
