// src/q4lite/q4_mtp_bw.cu - Blackwell sm_120 Q8_G64 MTP Trunk GEMV & Q4_G64 Shortlist Draft Head.
#include "q4_mtp_bw.hpp"
#include "q4_bw.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#else
#include <hip/hip_fp16.h>
#endif

namespace strata::q4lite::gpu {
namespace {

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2] + pa[3] * pb[3];
#endif
}

__device__ __forceinline__ float i2f_fast(int32_t x) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    return bw::i32_to_f32_fast_0x4B400000(x);
#else
    return __int2float_rn(x);
#endif
}

__host__ __device__ __forceinline__ uint16_t host_f32_to_f16(float f) {
#if defined(__CUDA_ARCH__)
    return __half_as_ushort(__float2half_rn(f));
#else
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
#endif
}

// Quantize activation rows x[N][K] (K % 64 == 0) into SMEM or global Q8_G64 on the fly:
// For N <= 16, each block loads x directly into SMEM if K <= 8192 (8192 B per row for N=1 -> 8 KiB SMEM!).
// Weight-reusing multi-row Q8_G64 GEMV: Grid (ceil(rows / 4), ceil(N / BN)), Block 128 (4 warps, 1 warp per output row).
// Each warp loops over 64-element groups `g`:
//   - Loads 64 int8 weights of row `r` (2 bytes/lane = 16 lanes? No: 32 lanes x 2 bytes -> better: 16 lanes x 4 bytes = 64 weights, so 2 groups per warp step -> 4 bytes/lane!)
//   Wait: 32 lanes x 4 bytes (1 int32) = 128 weights = 2 consecutive 64-groups!
//   Lanes 0..15 own group `2*k + 0` (64 weights), lanes 16..31 own group `2*k + 1` (64 weights)!
//   Even simpler & handles any K % 64 == 0 (including K=192, K=256, K=512, K=2048, K=4096, K=8192):
//   Lanes 0..15 compute group `g` (4 elements/lane = 64 elements), lanes 16..31 compute group `g + 1` (if g + 1 < ngr)!
//   Wait: quantizing `x` per 64-group takes 16-lane warp-reduce max -> 1 __dp4a per lane per group -> 16-lane reduce sum -> i2f_fast * scale_w * scale_x!
//   That requires ZERO extra global scratch buffers and is 100% CUDA-Graph capturable for ANY N and ANY K % 64 == 0!
template <int BN>
__global__ void __launch_bounds__(128)
k_bw_mtp_gemv_q8(const int8_t* __restrict__ Wq, const uint16_t* __restrict__ Wsc,
                 int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= rows) return;

    const int t0 = static_cast<int>(blockIdx.y) * BN;
    const int nt = min(BN, N - t0);
    const int ngr = K >> 6;
    const int half_lane = lane & 15;   // 0..15 within a 16-lane half-warp (each lane holds 4 elements = 64 elements total!)
    const int sub_grp   = lane >> 4;   // 0 or 1: two 64-groups processed in parallel per warp iteration!

    const int8_t* wr = Wq + static_cast<size_t>(row) * K;
    const uint16_t* sr = Wsc + static_cast<size_t>(row) * ngr;

    float acc[BN];
#pragma unroll
    for (int t = 0; t < BN; ++t) acc[t] = 0.0f;

    for (int g0 = 0; g0 < ngr; g0 += 2) {
        const int g = g0 + sub_grp;
        const bool active = (g < ngr);
        const int w4 = active ? *reinterpret_cast<const int*>(wr + static_cast<size_t>(g) * 64 + half_lane * 4) : 0;
        const float sw = active ? __half2float(__ushort_as_half(sr[g])) : 0.0f;

#pragma unroll
        for (int t = 0; t < BN; ++t) {
            if (t >= nt) break;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + static_cast<size_t>(g) * 64 + half_lane * 4);
            }
            // Half-warp (16-lane) absmax for dynamic Q8_G64 activation quantization
            float am = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off, 16));
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            const uint32_t q0 = static_cast<uint32_t>(static_cast<int>(rintf(xv.x * inv))) & 0xFFu;
            const uint32_t q1 = static_cast<uint32_t>(static_cast<int>(rintf(xv.y * inv))) & 0xFFu;
            const uint32_t q2 = static_cast<uint32_t>(static_cast<int>(rintf(xv.z * inv))) & 0xFFu;
            const uint32_t q3 = static_cast<uint32_t>(static_cast<int>(rintf(xv.w * inv))) & 0xFFu;
            const int x4 = static_cast<int>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
            int dot = dp4a_s8(w4, x4, 0);
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off, 16);
            if (half_lane == 0 && active) {
                acc[t] = fmaf(sw * (am * (1.0f / 127.0f)), i2f_fast(dot), acc[t]);
            }
        }
    }

    // Combine sub_grp 0 (lane 0) and sub_grp 1 (lane 16)
#pragma unroll
    for (int t = 0; t < BN; ++t) {
        if (t >= nt) break;
        const float other = __shfl_xor_sync(0xffffffffu, acc[t], 16);
        if (lane == 0) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t] + other;
    }
}

// Build Q4_G64 shortlist directly on GPU from wire S8_K (262 B per 256-weight superblock:
// [uint16 Dh][uint8 s0, s1, s2, s3][int8 q[256]]).
// Grid: (head_rows, K / 64), Block: 64 threads (1 thread per weight in the 64-group!).
__global__ void __launch_bounds__(64)
k_bw_s8k_to_q4g64(const uint8_t* __restrict__ s8k, int head_rows, int K,
                  uint8_t* __restrict__ q4_out, uint16_t* __restrict__ sc_out) {
    const int row = static_cast<int>(blockIdx.x);
    const int g   = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;  // 0..63
    if (row >= head_rows) return;

    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int sb  = g >> 2;
    const int sg  = g & 3;
    const uint8_t* blk = s8k + (static_cast<size_t>(row) * nsb + sb) * 262u;
    const uint16_t dh_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const float eff = __half2float(__ushort_as_half(dh_bits)) * (static_cast<float>(blk[2 + sg]) * (1.0f / 255.0f));
    const int8_t qi = reinterpret_cast<const int8_t*>(blk + 6 + sg * 64)[tid];
    const float w = static_cast<float>(qi) * eff;

    __shared__ float sm_w[64];
    __shared__ float sm_max[2];
    sm_w[tid] = w;
    float am = fabsf(w);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    if ((tid & 31) == 0) sm_max[tid >> 5] = am;
    __syncthreads();

    const float max_abs = fmaxf(sm_max[0], sm_max[1]);
    // Symmetric odd 4-bit quantization: w ~= (scale * 0.5) * (2*q - 15), q in [0..15], max = 7.5 * scale
    const float scale = (max_abs > 0.0f) ? (max_abs / 7.5f) : 0.0f;
    const uint16_t sc_half = __half_as_ushort(__float2half_rn(scale * 0.5f));
    if (tid == 0) sc_out[static_cast<size_t>(row) * ngr + g] = sc_half;
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    if (tid < 32) {
        const int q0 = max(0, min(15, static_cast<int>(rintf(sm_w[tid * 2 + 0] * inv + 7.5f))));
        const int q1 = max(0, min(15, static_cast<int>(rintf(sm_w[tid * 2 + 1] * inv + 7.5f))));
        q4_out[(static_cast<size_t>(row) * ngr + g) * 32 + tid] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
}

// Fast Q4_G64 shortlist head GEMV (N == 1):
// Grid: ceil(rows / 4), Block: 128 (4 warps, 1 warp per output row).
// Each warp quantizes x into Q8_G64 in SMEM ONCE per block (for K <= 4096: 4096 B + 256 B scales!),
// then streams Q4_G64 weights with 3-instruction borrow-free unpack + __dp4a + 0x4B400000 fast I2F!
__global__ void __launch_bounds__(128)
k_bw_shortlist_gemv_q4(const uint8_t* __restrict__ q4, const uint16_t* __restrict__ sc,
                       int rows, int K, const float* __restrict__ x, float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(smem);
    float* sxs = reinterpret_cast<float*>(smem + K);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ngr  = K >> 6;

    // Cooperatively quantize x[0..K-1] into Q8_G64 in SMEM (4 warps x 2 half-warps = 8 groups/step)
    const int half_id = tid >> 4;
    const int hl = tid & 15;
    for (int g = half_id; g < ngr; g += 8) {
        const float4 xv = *reinterpret_cast<const float4*>(x + g * 64 + hl * 4);
        float am = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off, 16));
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const uint32_t q0 = static_cast<uint32_t>(static_cast<int>(rintf(xv.x * inv))) & 0xFFu;
        const uint32_t q1 = static_cast<uint32_t>(static_cast<int>(rintf(xv.y * inv))) & 0xFFu;
        const uint32_t q2 = static_cast<uint32_t>(static_cast<int>(rintf(xv.z * inv))) & 0xFFu;
        const uint32_t q3 = static_cast<uint32_t>(static_cast<int>(rintf(xv.w * inv))) & 0xFFu;
        *reinterpret_cast<uint32_t*>(sx + g * 64 + hl * 4) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (hl == 0) sxs[g] = am * (1.0f / 127.0f);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= rows) return;

    const uint8_t* wr = q4 + static_cast<size_t>(row) * (K >> 1);
    const uint16_t* sr = sc + static_cast<size_t>(row) * ngr;
    const int sub_grp = lane >> 4;
    const int half_lane = lane & 15;

    float acc = 0.0f;
    for (int g0 = 0; g0 < ngr; g0 += 2) {
        const int g = g0 + sub_grp;
        if (g >= ngr) break;
        // 2 packed bytes = 4 nibbles (4 weights) per lane in the 16-lane half-warp!
        const uint16_t p16 = *reinterpret_cast<const uint16_t*>(wr + g * 32 + half_lane * 2);
        const uint32_t n0 = (p16 >> 0) & 0x0Fu;
        const uint32_t n1 = (p16 >> 4) & 0x0Fu;
        const uint32_t n2 = (p16 >> 8) & 0x0Fu;
        const uint32_t n3 = (p16 >> 12) & 0x0Fu;
        // Map 0..15 -> signed int8 {-15, -13, ..., +15}: (2*n - 15) as byte
        const uint32_t u = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
        const int w4 = static_cast<int>(((u << 1) + 0x71717171u) ^ 0x80808080u);
        const int x4 = *reinterpret_cast<const int*>(sx + g * 64 + half_lane * 4);
        int dot = dp4a_s8(w4, x4, 0);
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off, 16);
        if (half_lane == 0) {
            const float eff = __half2float(__ushort_as_half(sr[g])) * sxs[g];
            acc = fmaf(eff, i2f_fast(dot), acc);
        }
    }
    const float other = __shfl_xor_sync(0xffffffffu, acc, 16);
    if (lane == 0) out[row] = acc + other;
}

// Single-CTA Top-2 + Top-1 Softmax Probability over V <= 262,144 logits
__global__ void __launch_bounds__(256)
k_bw_top2_and_conf(const float* __restrict__ logits, int V, int* __restrict__ out1, int* __restrict__ out2, float* __restrict__ out_conf) {
    __shared__ float sm_v1[8], sm_v2[8], sm_sum[8];
    __shared__ int   sm_i1[8], sm_i2[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v1 = -1e30f, v2 = -1e30f;
    int   i1 = 0, i2 = 1;
    for (int i = tid; i < V; i += 256) {
        const float v = logits[i];
        if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = i; }
        else if (v > v2) { v2 = v; i2 = i; }
    }
    // Warp reduce top-2
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov1 = __shfl_xor_sync(0xffffffffu, v1, off);
        const int   oi1 = __shfl_xor_sync(0xffffffffu, i1, off);
        const float ov2 = __shfl_xor_sync(0xffffffffu, v2, off);
        const int   oi2 = __shfl_xor_sync(0xffffffffu, i2, off);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
            if (v1 > ov2 || (v1 == ov2 && i1 < oi2)) { v2 = v1; i2 = i1; }
            else { v2 = ov2; i2 = oi2; }
            v1 = ov1; i1 = oi1;
        } else if (ov1 > v2 || (ov1 == v2 && oi1 < i2)) {
            v2 = ov1; i2 = oi1;
        }
    }
    if (lane == 0) { sm_v1[warp] = v1; sm_i1[warp] = i1; sm_v2[warp] = v2; sm_i2[warp] = i2; }
    __syncthreads();
    if (tid == 0) {
        float bv1 = sm_v1[0], bv2 = sm_v2[0];
        int   bi1 = sm_i1[0], bi2 = sm_i2[0];
        for (int w = 1; w < 8; ++w) {
            const float ov1 = sm_v1[w], ov2 = sm_v2[w];
            const int   oi1 = sm_i1[w], oi2 = sm_i2[w];
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) {
                if (bv1 > ov2 || (bv1 == ov2 && bi1 < oi2)) { bv2 = bv1; bi2 = bi1; }
                else { bv2 = ov2; bi2 = oi2; }
                bv1 = ov1; bi1 = oi1;
            } else if (ov1 > bv2 || (ov1 == bv2 && oi1 < bi2)) {
                bv2 = ov1; bi2 = oi1;
            }
        }
        sm_v1[0] = bv1;
        if (out1) *out1 = bi1;
        if (out2) *out2 = bi2;
    }
    __syncthreads();
    if (out_conf) {
        const float vmax = sm_v1[0];
        float s = 0.0f;
        for (int i = tid; i < V; i += 256) s += __expf(logits[i] - vmax);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) sm_sum[warp] = s;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sm_sum[w];
            *out_conf = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
        }
    }
}

}  // namespace

size_t bw_mtp_quantize_q8_h2d(const float* h_w, int rows, int cols, uint8_t* d_dst, BwMtpQ8Mat& out, std::string& err) {
    const int ngr = cols / 64;
    const size_t qb = (static_cast<size_t>(rows) * cols + 255) & ~size_t(255);
    const size_t sb = (static_cast<size_t>(rows) * ngr * sizeof(uint16_t) + 255) & ~size_t(255);
    std::vector<int8_t> hq(static_cast<size_t>(rows) * cols);
    std::vector<uint16_t> hsc(static_cast<size_t>(rows) * ngr);

    for (int r = 0; r < rows; ++r) {
        const float* wr = h_w + static_cast<size_t>(r) * cols;
        int8_t* qr = hq.data() + static_cast<size_t>(r) * cols;
        uint16_t* sr = hsc.data() + static_cast<size_t>(r) * ngr;
        for (int g = 0; g < ngr; ++g) {
            const float* wg = wr + g * 64;
            float am = 0.0f;
            for (int i = 0; i < 64; ++i) am = std::max(am, std::fabs(wg[i]));
            const float scale = am > 0.0f ? (am / 127.0f) : 0.0f;
            const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
            sr[g] = host_f32_to_f16(scale);
            int8_t* qg = qr + g * 64;
            for (int i = 0; i < 64; ++i) {
                int qi = static_cast<int>(std::nearbyint(wg[i] * inv));
                qi = std::max(-127, std::min(127, qi));
                qg[i] = static_cast<int8_t>(qi);
            }
        }
    }
    if (cudaMemcpy(d_dst, hq.data(), hq.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_dst + qb, hsc.data(), hsc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "bw_mtp_quantize_q8_h2d: cudaMemcpy failed";
        return 0;
    }
    out.q = reinterpret_cast<int8_t*>(d_dst);
    out.sc = reinterpret_cast<uint16_t*>(d_dst + qb);
    out.rows = rows;
    out.cols = cols;
    return qb + sb;
}

void bw_mtp_gemv_q8(const BwMtpQ8Mat& w, const float* x, int N, float* out, cudaStream_t s) {
    if (!w.valid() || N <= 0) return;
    const unsigned rb = static_cast<unsigned>((w.rows + 3) / 4);
    if (N == 1) {
        k_bw_mtp_gemv_q8<1><<<dim3(rb, 1u), 128, 0, s>>>(w.q, w.sc, w.rows, w.cols, x, N, out);
    } else if (N <= 4) {
        k_bw_mtp_gemv_q8<4><<<dim3(rb, 1u), 128, 0, s>>>(w.q, w.sc, w.rows, w.cols, x, N, out);
    } else if (N <= 8) {
        k_bw_mtp_gemv_q8<8><<<dim3(rb, 1u), 128, 0, s>>>(w.q, w.sc, w.rows, w.cols, x, N, out);
    } else {
        const unsigned tb = static_cast<unsigned>((N + 15) / 16);
        k_bw_mtp_gemv_q8<16><<<dim3(rb, tb), 128, 0, s>>>(w.q, w.sc, w.rows, w.cols, x, N, out);
    }
}

bool bw_mtp_build_shortlist_q4(const uint8_t* head_s8k, int head_rows, int cols, BwMtpShortlistQ4& out, cudaStream_t s, std::string& err) {
    bw_mtp_free_shortlist_q4(out);
    if (!head_s8k || head_rows <= 0 || (cols & 255) != 0) return false;
    const size_t q4_b = (static_cast<size_t>(head_rows) * (cols / 2) + 255) & ~size_t(255);
    const size_t sc_b = (static_cast<size_t>(head_rows) * (cols / 64) * 2 + 255) & ~size_t(255);
    uint8_t* buf = nullptr;
    if (cudaMalloc(&buf, q4_b + sc_b) != cudaSuccess) {
        (void)cudaGetLastError();
        err = "bw_mtp_build_shortlist_q4: cudaMalloc failed";
        return false;
    }
    out.q4 = buf;
    out.sc = reinterpret_cast<uint16_t*>(buf + q4_b);
    out.rows = head_rows;
    out.cols = cols;
    out.bytes = q4_b + sc_b;
    k_bw_s8k_to_q4g64<<<dim3(static_cast<unsigned>(head_rows), static_cast<unsigned>(cols / 64)), 64, 0, s>>>(
        head_s8k, head_rows, cols, out.q4, out.sc);
    return true;
}

void bw_mtp_free_shortlist_q4(BwMtpShortlistQ4& sl) {
    if (sl.q4) cudaFree(sl.q4);
    sl = BwMtpShortlistQ4{};
}

void bw_mtp_shortlist_gemv_q4(const BwMtpShortlistQ4& sl, const float* x, float* out_logits, cudaStream_t s) {
    if (!sl.valid()) return;
    const unsigned blocks = static_cast<unsigned>((sl.rows + 3) / 4);
    const size_t smem = static_cast<size_t>(sl.cols) + static_cast<size_t>(sl.cols / 64) * sizeof(float);
    k_bw_shortlist_gemv_q4<<<blocks, 128, smem, s>>>(sl.q4, sl.sc, sl.rows, sl.cols, x, out_logits);
}

void bw_mtp_top2_and_conf(const float* logits, int V, int* out_top1, int* out_top2, float* out_conf, cudaStream_t s) {
    if (V <= 0) return;
    k_bw_top2_and_conf<<<1, 256, 0, s>>>(logits, V, out_top1, out_top2, out_conf);
}

}  // namespace strata::q4lite::gpu
