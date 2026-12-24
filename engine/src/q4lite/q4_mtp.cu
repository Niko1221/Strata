// src/q4lite/q4_mtp.cu - see q4_mtp.hpp.  The MTP layer on plain fp32 weights (BF16 on file, widened at load), the routed experts through KEXP's kernels (the sidecar's own
// Section 3 / 4, layer_base 0), the attention through q4_attn (own KV cache and indexer state), and the greedy speculative loop.
#include "q4_mtp.hpp"

#include "q4_attn.hpp"
#include "q4_bw.hpp"
#include "q4_glue.hpp"
#include "q4_moe.hpp"
#include "q4_mtp_bw.hpp"
#include "q4_spec.hpp"
#include "q4_spec_sample_gpu.cuh"
#include "q4_tree_bw.hpp"
#include "q4_vhead_bw.hpp"
#include "q4_rdna23.hpp"
#include "q4_specmoeoff.hpp"
#include "q4_halo.hpp"
#include "q4_r9700_draft.hpp"
#include "q4_tree_optin.hpp"
#include "q4_mtp_q4math.hpp"
#include "ling32_kernels.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// ---- small kernels
// out[r][i] = x[r][i] * rsqrt(mean_i x[r][i]^2 + eps) * w[i]   (w = 1 + raw weight; one block per row, any dim)
__global__ void rms_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, int dim, float eps, float* __restrict__ out) {
    __shared__ float sh[32];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += xr[i] * xr[i];
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    float* o = out + static_cast<size_t>(blockIdx.x) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = xr[i] * inv * w[i];
}
// R[t][c][d] = h2[t][c][d] + e2[t][d]      grid (ceil(hc*D/256), n)
__global__ void add_bcast_kernel(const float* __restrict__ h2, const float* __restrict__ e2, int hc, int D, float* __restrict__ R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hc * D) return;
    const size_t at = static_cast<size_t>(t) * hc * D + i;
    R[at] = h2[at] + e2[static_cast<size_t>(t) * D + (i % D)];
}
__global__ void clamp_ids_kernel(const int* __restrict__ ids, int limit, int n, int* __restrict__ out) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = ids[i] < limit ? ids[i] : 0;
}
__global__ void gather_token_kernel(const int* __restrict__ ids, const int* __restrict__ idx, int* __restrict__ out) {
    if (threadIdx.x == 0) *out = ids[*idx];
}
__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = g[i]; out[i] = a / (1.0f + expf(-a)) * u[i]; }
}

// ---- STRATA_HALO_Q4 Stage 2+3: 32 MB MALL-resident Q4_G64 / Q8_G64 MTP trunk & draft-head weights + Wave32 WPR=1 Q8_1 v_dot4 GEMV
// Every 2D MTP matrix has K % 256 == 0.  Q4_G64 packs 8 signed 4-bit nibbles (bias +8, values [1..15]) into one uint32_t per lane:
// low nibbles of bytes 0..3 hold q[0..3]+8, high nibbles of bytes 0..3 hold q[4..7]+8 (2-op borrow-free unpack for __dp4a!).
struct MtpMat {
    const float* f32 = nullptr;
    const uint16_t* bf16 = nullptr;
    const uint32_t* q4 = nullptr;
    const int8_t* q8 = nullptr;
    const float* sc = nullptr;
    gpu::BwMtpQ8Mat bw;   // the Blackwell Q8_G64 trunk matrix (bw::mtp_q8_on); valid() false everywhere else
    int rows = 0, cols = 0, bits = 32;
};

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Coalesced BF16 GEMV (K % 256 == 0, 128-bit uint4 = 8 BF16 weights per lane), halving MTP trunk weight VRAM and bandwidth.
template <int WPR>
__global__ void __launch_bounds__(128) k_mtp_gemv_bf16(const uint16_t* __restrict__ W, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_blk = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_blk, tok = blockIdx.y;
    const int n8 = K >> 3;
    float acc = 0.0f;
    if (row < rows) {
        const uint4* wr = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
        const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * K);
        for (int i = part * 32 + lane; i < n8; i += WPR * 32) {
            const uint4 w4 = wr[i];
            const float4 x0 = xr[2 * i], x1 = xr[2 * i + 1];
            const uint32_t u[4] = {w4.x, w4.y, w4.z, w4.w};
            const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(__uint_as_float(u[j] << 16), xs[2 * j], acc);
                acc = fmaf(__uint_as_float(u[j] & 0xFFFF0000u), xs[2 * j + 1], acc);
            }
        }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (WPR == 1) {
        if (lane == 0 && row < rows) out[static_cast<size_t>(tok) * rows + row] = acc;
    } else {
        __shared__ float ps[4];
        if (lane == 0) ps[warp] = acc;
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
            float s = ps[warp];
#pragma unroll
            for (int p = 1; p < WPR; ++p) s += ps[warp + p];
            out[static_cast<size_t>(tok) * rows + row] = s;
        }
    }
}

__device__ __forceinline__ int mtp_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

__device__ __forceinline__ float mtp_div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

// GPU load-time quantization of file-form S8_K [rows, K] (e.g. tgt->head prefix) -> Q4_G64 (q4 [rows, K/8], sc [rows, K/64]).
// One warp per superblock (256 weights = 4 groups of 64); takes < 1 ms for 65,536 x 2048.
__global__ void __launch_bounds__(128) k_s8f_to_q4g64(const uint8_t* __restrict__ W, int rows, int K, uint32_t* __restrict__ q4_out, float* __restrict__ sc_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 4 + warp;
    const int nsb = K >> 8;
    const size_t total_sb = static_cast<size_t>(rows) * nsb;
    if (sb_idx >= total_sb) return;
    const size_t row = sb_idx / nsb;
    const int sb = static_cast<int>(sb_idx % nsb);
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* sbp = W + sb_idx * 262;
    const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
    const float eff = Dh * mtp_div255(sbp[2 + g]);
    const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    uint32_t w0, w1;
    if (a & 2) {
        const uint32_t t0 = wp[0], t1 = wp[1], t2 = wp[2];
        w0 = __funnelshift_r(t0, t1, 16);
        w1 = __funnelshift_r(t1, t2, 16);
    } else {
        w0 = wp[0];
        w1 = wp[1];
    }
    int v[8];
    int am = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = static_cast<int>(static_cast<int8_t>((w0 >> (8 * j)) & 0xFFu));
        v[j + 4] = static_cast<int>(static_cast<int8_t>((w1 >> (8 * j)) & 0xFFu));
        am = max(am, max(abs(v[j]), abs(v[j + 4])));
    }
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) am = max(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float inv = am > 0 ? 7.0f / static_cast<float>(am) : 0.0f;
    uint32_t pack = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int qa = max(-7, min(7, __float2int_rn(static_cast<float>(v[j]) * inv)));
        const int qb = max(-7, min(7, __float2int_rn(static_cast<float>(v[j + 4]) * inv)));
        pack |= (static_cast<uint32_t>(qa + 8) | (static_cast<uint32_t>(qb + 8) << 4)) << (8 * j);
    }
    q4_out[row * (K >> 3) + sb * 32 + lane] = pack;
    if ((lane & 7) == 0) sc_out[row * (K >> 6) + sb * 4 + g] = eff * (static_cast<float>(am) / 7.0f);
}

// Indexed GPU load-time quantization of file-form S8_K [V, K] -> Q4_G64 [rows, K/8] for arbitrary vocab ID list `id_map`.
// Used by STRATA_R9700_Q4 to pack BPE prefix (0..32767) + Qwen4 special tokens (151640..151679, 248040..248319) = 33,088 rows (~35.5 MiB)
// so MTP trunk (28.5 MiB) + draft head (35.5 MiB) = 64.0 MiB fits 100% inside R9700's 64 MB L3 Infinity Cache!
__global__ void __launch_bounds__(128) k_s8f_to_q4g64_indexed(const uint8_t* __restrict__ W, const int* __restrict__ id_map, int rows, int K, uint32_t* __restrict__ q4_out, float* __restrict__ sc_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 4 + warp;
    const int nsb = K >> 8;
    const size_t total_sb = static_cast<size_t>(rows) * nsb;
    if (sb_idx >= total_sb) return;
    const size_t out_row = sb_idx / nsb;
    const int sb = static_cast<int>(sb_idx % nsb);
    const size_t src_row = id_map ? static_cast<size_t>(id_map[out_row]) : out_row;
    const size_t src_sb = src_row * nsb + sb;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* sbp = W + src_sb * 262;
    const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
    const float eff = Dh * mtp_div255(sbp[2 + g]);
    const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    uint32_t w0, w1;
    if (a & 2) {
        const uint32_t t0 = wp[0], t1 = wp[1], t2 = wp[2];
        w0 = __funnelshift_r(t0, t1, 16);
        w1 = __funnelshift_r(t1, t2, 16);
    } else {
        w0 = wp[0];
        w1 = wp[1];
    }
    int v[8];
    int am = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = static_cast<int>(static_cast<int8_t>((w0 >> (8 * j)) & 0xFFu));
        v[j + 4] = static_cast<int>(static_cast<int8_t>((w1 >> (8 * j)) & 0xFFu));
        am = max(am, max(abs(v[j]), abs(v[j + 4])));
    }
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) am = max(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float inv = am > 0 ? 7.0f / static_cast<float>(am) : 0.0f;
    uint32_t pack = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int qa = max(-7, min(7, __float2int_rn(static_cast<float>(v[j]) * inv)));
        const int qb = max(-7, min(7, __float2int_rn(static_cast<float>(v[j + 4]) * inv)));
        pack |= (static_cast<uint32_t>(qa + 8) | (static_cast<uint32_t>(qb + 8) << 4)) << (8 * j);
    }
    q4_out[out_row * (K >> 3) + sb * 32 + lane] = pack;
    if ((lane & 7) == 0) sc_out[out_row * (K >> 6) + sb * 4 + g] = eff * (static_cast<float>(am) / 7.0f);
}

// Gather winning tree path residuals R_win[i] = R_in[d_win_slots[i]] and refresh tokens ids_out[i] = d_accepted_toks[i]
// for i < *d_keep (optional tail truncation to last T rows). 100% HIP-Graph safe!
__global__ void k_gather_tree_R_ids(const float* __restrict__ R_in, const int32_t* __restrict__ d_win_slots,
                                    const int32_t* __restrict__ d_accepted_toks, const int32_t* __restrict__ d_keep,
                                    const int32_t* __restrict__ d_p0, int N, int T_out, int HD,
                                    float* __restrict__ R_out, int32_t* __restrict__ ids_out, int32_t* __restrict__ aux_out) {
    const int k = max(1, min(N, *d_keep));
    const int s = (T_out > 0 && k > T_out) ? (k - T_out) : 0;
    const int rows = (T_out > 0) ? T_out : N;
    const int i = static_cast<int>(blockIdx.y);
    if (i >= rows) return;
    const int idx = s + i;
    const int slot = (idx < k) ? max(0, min(N - 1, d_win_slots[idx])) : max(0, min(N - 1, d_win_slots[k - 1]));
    const int hd4 = HD >> 2;
    const float4* src = reinterpret_cast<const float4*>(R_in + static_cast<size_t>(slot) * HD);
    float4* dst = reinterpret_cast<float4*>(R_out + static_cast<size_t>(i) * HD);
    for (int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; c < hd4; c += static_cast<int>(gridDim.x) * blockDim.x) {
        dst[c] = src[c];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ids_out[i] = (idx < k) ? d_accepted_toks[idx] : 0;
        if (i == 0 && aux_out) {
            aux_out[0] = *d_p0 + s;
            aux_out[1] = k - s;
        }
    }
}

__global__ void k_mtp_tree_pack_rb(const int32_t* __restrict__ d_keep, const int32_t* __restrict__ d_next_anchor,
                                   const int32_t* __restrict__ d_accepted, const int32_t* __restrict__ d_next_toks,
                                   const int32_t* __restrict__ d_next_par, const int32_t* __restrict__ d_suf_len,
                                   const int32_t* __restrict__ d_suf_ctx, const float* __restrict__ d_conf, int K_mtp,
                                   int32_t* __restrict__ rb) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        rb[0] = *d_keep;
        rb[1] = *d_next_anchor;
        rb[50] = d_suf_len ? *d_suf_len : 0;
        rb[51] = d_suf_ctx ? *d_suf_ctx : 0;
        float sum = 0.0f;
        const int kc = max(1, min(8, K_mtp));
        for (int j = 0; j < kc; ++j) sum += d_conf ? d_conf[j] : 0.5f;
        const float avg = sum / static_cast<float>(kc);
        int32_t bits = 0;
        memcpy(&bits, &avg, 4);
        rb[52] = bits;
    }
    if (tid < 16) {
        rb[2 + tid]  = d_accepted[tid];
        rb[18 + tid] = d_next_toks[tid];
        rb[34 + tid] = d_next_par[tid];
    }
}

void quantize_mtp_q4_host(const float* src, int rows, int K, uint32_t* q4_out, float* sc_out) {
    const int ngr = K >> 6;
    for (int r = 0; r < rows; ++r) {
        const float* sr = src + static_cast<size_t>(r) * K;
        uint32_t* qr = q4_out + static_cast<size_t>(r) * (K >> 3);
        float* er = sc_out + static_cast<size_t>(r) * ngr;
        for (int g = 0; g < ngr; ++g) {
            const float* xg = sr + g * 64;
            float am = 0.0f;
            for (int i = 0; i < 64; ++i) { const float a = std::fabs(xg[i]); if (a > am) am = a; }
            const float d = am / 7.0f;
            const float inv = am > 0.0f ? 7.0f / am : 0.0f;
            er[g] = d;
            for (int w = 0; w < 8; ++w) {
                uint32_t pack = 0;
                for (int j = 0; j < 4; ++j) {
                    int qa = static_cast<int>(std::nearbyintf(xg[w * 8 + j] * inv));
                    int qb = static_cast<int>(std::nearbyintf(xg[w * 8 + j + 4] * inv));
                    if (qa < -7) qa = -7; else if (qa > 7) qa = 7;
                    if (qb < -7) qb = -7; else if (qb > 7) qb = 7;
                    pack |= (static_cast<uint32_t>(qa + 8) | (static_cast<uint32_t>(qb + 8) << 4)) << (8 * j);
                }
                qr[g * 8 + w] = pack;
            }
        }
    }
}

void quantize_mtp_q8_host(const float* src, int rows, int K, int8_t* q8_out, float* sc_out) {
    const int ngr = K >> 6;
    for (int r = 0; r < rows; ++r) {
        const float* sr = src + static_cast<size_t>(r) * K;
        int8_t* qr = q8_out + static_cast<size_t>(r) * K;
        float* er = sc_out + static_cast<size_t>(r) * ngr;
        for (int g = 0; g < ngr; ++g) {
            const float* xg = sr + g * 64;
            float am = 0.0f;
            for (int i = 0; i < 64; ++i) { const float a = std::fabs(xg[i]); if (a > am) am = a; }
            const float d = am / 127.0f;
            const float inv = am > 0.0f ? 127.0f / am : 0.0f;
            er[g] = d;
            for (int i = 0; i < 64; ++i) {
                int q = static_cast<int>(std::nearbyintf(xg[i] * inv));
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                qr[g * 64 + i] = static_cast<int8_t>(q);
            }
        }
    }
}

template <int WPR, int NT>
__global__ void __launch_bounds__(128) k_mtp_q4_gemv(const uint32_t* __restrict__ q4, const float* __restrict__ sc, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPB + (warp / WPR), part = warp % WPR;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const uint32_t* qr = q4 + static_cast<size_t>(row) * (K >> 3);
        const float* er = sc + static_cast<size_t>(row) * (K >> 6);
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint32_t w = qr[sb * 32 + lane];
            const float eff = er[sb * 4 + g];
            float wv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                wv[j] = static_cast<float>(static_cast<int>((w >> (8 * j)) & 0xFu) - 8);
                wv[j + 4] = static_cast<float>(static_cast<int>((w >> (8 * j + 4)) & 0xFu) - 8);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float s = (wv[0] * xa.x + wv[1] * xa.y + wv[2] * xa.z + wv[3] * xa.w) +
                                (wv[4] * xb.x + wv[5] * xb.y + wv[6] * xb.z + wv[7] * xb.w);
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if constexpr (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT == 1 || t < nt) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t0 + t) * rows + row] = r;
            }
        }
    }
}

template <int WPR, int NT>
__global__ void __launch_bounds__(128) k_mtp_q4_gemv_q8(const uint32_t* __restrict__ q4, const float* __restrict__ sc, int rows, int K,
                                                        const gpu::Q8Blk* __restrict__ xq, int N, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPB + (warp / WPR), part = warp % WPR;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int nsb = K >> 8, ngr = K >> 6, g = lane >> 3, l8 = (lane & 7) * 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const uint32_t* qr = q4 + static_cast<size_t>(row) * (K >> 3);
        const float* er = sc + static_cast<size_t>(row) * ngr;
#pragma unroll 4
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint32_t w = qr[sb * 32 + lane];
            const float eff = er[sb * 4 + g];
            const uint32_t u0 = w & 0x0F0F0F0Fu;
            const uint32_t u1 = (w >> 4) & 0x0F0F0F0Fu;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                const gpu::Q8Blk& xb = xq[static_cast<size_t>(t0 + t) * ngr + sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + l8);
                const int x1 = *reinterpret_cast<const int*>(xb.qs + l8 + 4);
                int isum = mtp_dp4a(static_cast<int>(u0), x0, 0);
                isum = mtp_dp4a(static_cast<int>(u1), x1, isum);
                acc[t] = fmaf(eff, mtp_q4_lane_dot(xb.d, isum, xb.s), acc[t]);   // q4_mtp_q4math.hpp: 8 lanes x (-s) = the group's -8 * s
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if constexpr (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT == 1 || t < nt) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t0 + t) * rows + row] = r;
            }
        }
    }
}

template <int WPR, int NT>
__global__ void __launch_bounds__(128) k_mtp_q8_gemv_q8(const int8_t* __restrict__ q8, const float* __restrict__ sc, int rows, int K,
                                                        const gpu::Q8Blk* __restrict__ xq, int N, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPB + (warp / WPR), part = warp % WPR;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int nsb = K >> 8, ngr = K >> 6, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int8_t* qr = q8 + static_cast<size_t>(row) * K;
        const float* er = sc + static_cast<size_t>(row) * ngr;
#pragma unroll 4
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const float eff = er[sb * 4 + g];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                const gpu::Q8Blk& xb = xq[static_cast<size_t>(t0 + t) * ngr + sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + l8);
                const int x1 = *reinterpret_cast<const int*>(xb.qs + l8 + 4);
                int isum = mtp_dp4a(static_cast<int>(w.x), x0, 0);
                isum = mtp_dp4a(static_cast<int>(w.y), x1, isum);
                acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if constexpr (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT == 1 || t < nt) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t0 + t) * rows + row] = r;
            }
        }
    }
}

template <int WPR, int NT>
__global__ void __launch_bounds__(128) k_mtp_q8_gemv(const int8_t* __restrict__ q8, const float* __restrict__ sc, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * RPB + (warp / WPR), part = warp % WPR;
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qr = q8 + static_cast<size_t>(row) * K;
        const float* er = sc + static_cast<size_t>(row) * (K >> 6);
        for (int sb = part; sb < nsb; sb += WPR) {
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const uint32_t ww[2] = {w.x, w.y};
            const float eff = er[sb * 4 + g];
            float wv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float s = (wv[0] * xa.x + wv[1] * xa.y + wv[2] * xa.z + wv[3] * xa.w) +
                                (wv[4] * xb.x + wv[5] * xb.y + wv[6] * xb.z + wv[7] * xb.w);
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if constexpr (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) if (NT == 1 || t < nt) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 1 && t >= nt) break;
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];
                out[static_cast<size_t>(t0 + t) * rows + row] = r;
            }
        }
    }
}

template <int NT>
void launch_mtp_q4(const uint32_t* q4, const float* sc, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    const int nsb = K >> 8;
    const int gy = (N + NT - 1) / NT;
    if (nsb >= 16) k_mtp_q4_gemv<4, NT><<<dim3(rows, gy), 128, 0, s>>>(q4, sc, rows, K, x, N, out);
    else if (nsb > 8) k_mtp_q4_gemv<2, NT><<<dim3((rows + 1) / 2, gy), 128, 0, s>>>(q4, sc, rows, K, x, N, out);
    else k_mtp_q4_gemv<1, NT><<<dim3((rows + 3) / 4, gy), 128, 0, s>>>(q4, sc, rows, K, x, N, out);
}

template <int NT>
void launch_mtp_q8(const int8_t* q8, const float* sc, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    const int nsb = K >> 8;
    const int gy = (N + NT - 1) / NT;
    if (nsb >= 16) k_mtp_q8_gemv<4, NT><<<dim3(rows, gy), 128, 0, s>>>(q8, sc, rows, K, x, N, out);
    else if (nsb > 8) k_mtp_q8_gemv<2, NT><<<dim3((rows + 1) / 2, gy), 128, 0, s>>>(q8, sc, rows, K, x, N, out);
    else k_mtp_q8_gemv<1, NT><<<dim3((rows + 3) / 4, gy), 128, 0, s>>>(q8, sc, rows, K, x, N, out);
}

template <int NT>
void launch_mtp_q4_q8(const uint32_t* q4, const float* sc, int rows, int K, const gpu::Q8Blk* xq, int N, float* out, cudaStream_t s) {
    const int nsb = K >> 8;
    const int gy = (N + NT - 1) / NT;
    if (nsb >= 16) k_mtp_q4_gemv_q8<4, NT><<<dim3(rows, gy), 128, 0, s>>>(q4, sc, rows, K, xq, N, out);
    else if (nsb > 8) k_mtp_q4_gemv_q8<2, NT><<<dim3((rows + 1) / 2, gy), 128, 0, s>>>(q4, sc, rows, K, xq, N, out);
    else k_mtp_q4_gemv_q8<1, NT><<<dim3((rows + 3) / 4, gy), 128, 0, s>>>(q4, sc, rows, K, xq, N, out);
}

template <int NT>
void launch_mtp_q8_q8(const int8_t* q8, const float* sc, int rows, int K, const gpu::Q8Blk* xq, int N, float* out, cudaStream_t s) {
    const int nsb = K >> 8;
    const int gy = (N + NT - 1) / NT;
    if (nsb >= 16) k_mtp_q8_gemv_q8<4, NT><<<dim3(rows, gy), 128, 0, s>>>(q8, sc, rows, K, xq, N, out);
    else if (nsb > 8) k_mtp_q8_gemv_q8<2, NT><<<dim3((rows + 1) / 2, gy), 128, 0, s>>>(q8, sc, rows, K, xq, N, out);
    else k_mtp_q8_gemv_q8<1, NT><<<dim3((rows + 3) / 4, gy), 128, 0, s>>>(q8, sc, rows, K, xq, N, out);
}

void gemv_mtp(const MtpMat& m, int rows, int K, const float* x, int N, float* out, cudaStream_t s, gpu::Q8Blk* q8tmp = nullptr) {
    if (m.bw.valid()) { gpu::bw_mtp_gemv_q8(m.bw, x, N, out, s); return; }   // Blackwell Q8_G64 trunk
    if (q8tmp && N >= 1 && N <= 16 && (K & 255) == 0 && (m.bits == 4 || m.bits == 8)) {
        gpu::quant_q8(x, q8tmp, N, K, false, s);
        if (m.bits == 4 && m.q4 && m.sc) {
            if (N == 1) launch_mtp_q4_q8<1>(m.q4, m.sc, rows, K, q8tmp, N, out, s);
            else if (N <= 4) launch_mtp_q4_q8<4>(m.q4, m.sc, rows, K, q8tmp, N, out, s);
            else if (N <= 8) launch_mtp_q4_q8<8>(m.q4, m.sc, rows, K, q8tmp, N, out, s);
            else launch_mtp_q4_q8<16>(m.q4, m.sc, rows, K, q8tmp, N, out, s);
            return;
        }
        if (m.bits == 8 && m.q8 && m.sc) {
            if (N == 1) launch_mtp_q8_q8<1>(m.q8, m.sc, rows, K, q8tmp, N, out, s);
            else if (N <= 4) launch_mtp_q8_q8<4>(m.q8, m.sc, rows, K, q8tmp, N, out, s);
            else if (N <= 8) launch_mtp_q8_q8<8>(m.q8, m.sc, rows, K, q8tmp, N, out, s);
            else launch_mtp_q8_q8<16>(m.q8, m.sc, rows, K, q8tmp, N, out, s);
            return;
        }
    }
    if (m.bits == 4 && m.q4 && m.sc) {
        if (N == 1) launch_mtp_q4<1>(m.q4, m.sc, rows, K, x, N, out, s);
        else if (N <= 4) launch_mtp_q4<4>(m.q4, m.sc, rows, K, x, N, out, s);
        else if (N <= 8) launch_mtp_q4<8>(m.q4, m.sc, rows, K, x, N, out, s);
        else launch_mtp_q4<16>(m.q4, m.sc, rows, K, x, N, out, s);
        return;
    }
    if (m.bits == 8 && m.q8 && m.sc) {
        if (N == 1) launch_mtp_q8<1>(m.q8, m.sc, rows, K, x, N, out, s);
        else if (N <= 4) launch_mtp_q8<4>(m.q8, m.sc, rows, K, x, N, out, s);
        else if (N <= 8) launch_mtp_q8<8>(m.q8, m.sc, rows, K, x, N, out, s);
        else launch_mtp_q8<16>(m.q8, m.sc, rows, K, x, N, out, s);
        return;
    }
    if (m.bits == 16 && m.bf16 && (K & 255) == 0) {
        if (K >= 4096) k_mtp_gemv_bf16<4><<<dim3(rows, N), 128, 0, s>>>(m.bf16, rows, K, x, N, out);
        else if (rows >= 256) k_mtp_gemv_bf16<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(m.bf16, rows, K, x, N, out);
        else k_mtp_gemv_bf16<4><<<dim3(rows, N), 128, 0, s>>>(m.bf16, rows, K, x, N, out);
        return;
    }
    L::gemv_f32(m.f32, rows, K, x, N, out, s);
}

}  // namespace

// --mtp-q4-selftest (REVIEW-STRIX M1): the Q4_G64 GEMV with Q8_1 activations (launch_mtp_q4_q8, the draft head's kernel) against the float-activation kernel (launch_mtp_q4) and a host reference over the
// dequantized weights.  The Q8_1 activations are ~0.4 % off in the last place of the int8 grid, so the comparison is relative to the norm of the output row set; a wrong bias term (7 * eff * s per group) is
// several 100 % off.  No weights file: random weights and activations, N = 1, 3, 8, 16, rows 192, K = 512 and 2048 (nsb 2 and 8: WPR 1), 3072 (WPR 2) and 4096 (WPR 4).
bool mtp_q4_selftest(int device, std::string& report) {
    if (cudaSetDevice(device) != cudaSuccess) { report = "cudaSetDevice failed"; return false; }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    bool all_ok = true;
    char buf[256];
    const int Ks[] = {512, 2048, 3072, 4096}, Ns[] = {1, 3, 8, 16};
    const int rows = 192;
    for (int K : Ks)
        for (int N : Ns) {
            std::vector<float> w(static_cast<size_t>(rows) * K), x(static_cast<size_t>(N) * K);
            for (float& v : w) v = nd(rng) * 0.05f;
            for (float& v : x) v = nd(rng);
            std::vector<uint32_t> q4(static_cast<size_t>(rows) * (K >> 3));
            std::vector<float> sc(static_cast<size_t>(rows) * (K >> 6));
            quantize_mtp_q4_host(w.data(), rows, K, q4.data(), sc.data());
            std::vector<double> ref(static_cast<size_t>(N) * rows, 0.0);   // dot over the dequantized weights
            for (int n = 0; n < N; ++n)
                for (int r = 0; r < rows; ++r) {
                    double a = 0;
                    for (int g = 0; g < (K >> 6); ++g) {
                        double gs = 0;
                        for (int i = 0; i < 64; ++i) {
                            const int widx = g * 64 + i, wd = widx / 8, wj = widx % 8;
                            const uint32_t wv = q4[static_cast<size_t>(r) * (K >> 3) + (widx >> 3)];
                            const int nib = static_cast<int>((wj < 4 ? (wv >> (8 * wj)) : (wv >> (8 * (wj - 4) + 4))) & 0xFu) - 8;
                            (void) wd;
                            gs += static_cast<double>(nib) * x[static_cast<size_t>(n) * K + widx];
                        }
                        a += gs * sc[static_cast<size_t>(r) * (K >> 6) + g];
                    }
                    ref[static_cast<size_t>(n) * rows + r] = a;
                }
            uint32_t* dq4 = nullptr; float *dsc = nullptr, *dx = nullptr, *do_f = nullptr, *do_q = nullptr; gpu::Q8Blk* dq8 = nullptr;
            const bool alloc = cudaMalloc(&dq4, q4.size() * 4) == cudaSuccess && cudaMalloc(&dsc, sc.size() * 4) == cudaSuccess && cudaMalloc(&dx, x.size() * 4) == cudaSuccess &&
                               cudaMalloc(&do_f, ref.size() * 4) == cudaSuccess && cudaMalloc(&do_q, ref.size() * 4) == cudaSuccess &&
                               cudaMalloc(&dq8, static_cast<size_t>(N) * (K >> 6) * sizeof(gpu::Q8Blk)) == cudaSuccess;
            if (!alloc) { report = "cudaMalloc failed"; return false; }
            cudaMemcpy(dq4, q4.data(), q4.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dsc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            gpu::quant_q8(dx, dq8, N, K, false, nullptr);
            if (N == 1) { launch_mtp_q4<1>(dq4, dsc, rows, K, dx, N, do_f, nullptr); launch_mtp_q4_q8<1>(dq4, dsc, rows, K, dq8, N, do_q, nullptr); }
            else if (N <= 4) { launch_mtp_q4<4>(dq4, dsc, rows, K, dx, N, do_f, nullptr); launch_mtp_q4_q8<4>(dq4, dsc, rows, K, dq8, N, do_q, nullptr); }
            else if (N <= 8) { launch_mtp_q4<8>(dq4, dsc, rows, K, dx, N, do_f, nullptr); launch_mtp_q4_q8<8>(dq4, dsc, rows, K, dq8, N, do_q, nullptr); }
            else { launch_mtp_q4<16>(dq4, dsc, rows, K, dx, N, do_f, nullptr); launch_mtp_q4_q8<16>(dq4, dsc, rows, K, dq8, N, do_q, nullptr); }
            std::vector<float> of(ref.size()), oq(ref.size());
            const bool ran = cudaDeviceSynchronize() == cudaSuccess;
            cudaMemcpy(of.data(), do_f, of.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(oq.data(), do_q, oq.size() * 4, cudaMemcpyDeviceToHost);
            cudaFree(dq4); cudaFree(dsc); cudaFree(dx); cudaFree(do_f); cudaFree(do_q); cudaFree(dq8);
            double nrm = 0, ef = 0, eq = 0;
            for (size_t i = 0; i < ref.size(); ++i) { nrm += ref[i] * ref[i]; ef += (of[i] - ref[i]) * (of[i] - ref[i]); eq += (oq[i] - ref[i]) * (oq[i] - ref[i]); }
            nrm = std::sqrt(nrm / ref.size()) + 1e-12;
            const double rf = std::sqrt(ef / ref.size()) / nrm, rq = std::sqrt(eq / ref.size()) / nrm;
            const bool ok = ran && rf < 1e-4 && rq < 0.02;
            all_ok = all_ok && ok;
            std::snprintf(buf, sizeof buf, "K=%d N=%d float-act rms rel err %.3g, Q8_1-act %.3g -> %s\n", K, N, rf, rq, ok ? "ok" : "FAIL");
            report += buf;
        }
    return all_ok;
}

struct Q4Mtp::Impl {
    struct Hc { const float* norm = nullptr; MtpMat down, up, inject; };
    Q4Cfg c;
    int device = 0;
    int halo = 0;
    int r9700 = 0;
    int mtp_bits = 32;          // 32 = stock fp32, 4 = Q4_G64 (~28.5 MiB L3/MALL), 8 = Q8_G64 (~54 MiB)
    // weights (fp32 + optional STRATA_HALO_Q4 quantized MALL arena)
    float* warena = nullptr;
    size_t warena_bytes = 0;
    uint8_t* qarena = nullptr;
    size_t qarena_bytes = 0;
    const float *emb_n1 = nullptr, *hid_n1 = nullptr;
    MtpMat fc_emb, fc_hid;
    Hc ahc, mhc, fhc;
    MtpMat wq, wk, wv, wo, w_ix;
    MtpMat router, sh_g, sh_u, sh_d;
    const float* sh_gate = nullptr;
    bool use_q8_trunk = false;   // Blackwell Q8_G64 trunk (bw::mtp_q8_on): the matrices then live in MtpMat::bw
    gpu::BwMtpShortlistQ4 shortlist_q4;
    int shortlist_q4_rows = 0;
    gpu::BwVheadScratch vhead_sc;
    float* gamma = nullptr;     // q_g | k_g | ixq_g | ixk_g (1 + w)
    AttnWeights aw;
    // experts
    uint8_t* sec4 = nullptr;
    ExpertDesc* d_experts = nullptr;
    const uint8_t** slab_tab = nullptr;
    uint64_t expert_bytes = 0;
    // runtime
    const GpuModel* tgt = nullptr;
    cudaStream_t s = nullptr;
    int M = 0, max_ctx = 0;
    int last_n = 0;
    AttnShape as;
    AttnState ast;
    AttnScratch asc;
    AttnOptions aopt;
    void* arena = nullptr;      // scratch + KV
    size_t arena_bytes = 0;
    int* d_ids = nullptr;
    int* d_arg = nullptr;
    float *E = nullptr, *Ex = nullptr, *en = nullptr, *e2 = nullptr, *HN = nullptr, *H2 = nullptr, *Rm = nullptr, *hn = nullptr, *u = nullptr, *t = nullptr, *raw = nullptr, *x = nullptr,
          *y = nullptr, *xr = nullptr, *pq = nullptr, *pk = nullptr, *pv = nullptr, *pix = nullptr, *po = nullptr, *rlog = nullptr, *rw = nullptr, *shg = nullptr, *shu = nullptr,
          *sha = nullptr, *shy = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr, *lg = nullptr, *xlast = nullptr;
    int* ridx = nullptr;
    gpu::GroupWork gw;
    bool have_gw = false;
    double load_seconds = 0;
    std::map<std::string, double> prof;
    long prof_calls = 0;
    // graph-based speculative cycle
    AttnWinDev win;
    AttnVerifyBuf vb;
    int K = 2;
    bool use_graphs = true;
    int head_rows = 0;              // 0: the full vocabulary
    // embed_tokens on the host (12 GB cards): the drafter keeps its own device copy of the first emb_rows rows (S8_K); other ids embed as id 0 (only the draft quality suffers)
    uint8_t* emb_dev = nullptr;
    int emb_rows = 0;
    int* d_embids = nullptr;
    DevMat screen;                  // the owner's 64K screen head (S4_K [65536, 2048], Section 2 of the target file) + its token ids
    int* d_screen_ids = nullptr;
    void* screen_buf = nullptr;
    int* d_screen_idx = nullptr;
    int screen_rows = 0;
    bool use_screen = false;
    float* Rsel = nullptr;          // [hc*D] the drafter's residual streams of the selected row (input of the next draft step)
    int *d_dr = nullptr, *d_dr2 = nullptr, *d_pn = nullptr, *d_pos = nullptr, *d_report = nullptr;
    float* d_conf = nullptr;        // [8] the draft head's top-1 probability of each draft of the round (--mtp-conf)
    float* conf_dst = nullptr;       // where the next head pass writes its confidence (nullptr: not computed)
    bool need_conf = false;          // true only when --mtp-conf > 0; false allows lossless bit-plane draft head (the Strix Halo always computes it: its min_p gate reads it)
    bool in_tree_round = false;      // true inside record_tree_round_dev so draft_step_body emits Top-2 + confidence on CUDA & HIP
    int* tok2_dst = nullptr;        // runner-up Top-2 token output from screen_top2_minp_gate (nullptr if unused)
    int* h_report = nullptr;        // pinned
    gpu::Q8Blk *q8x = nullptr, *q8a = nullptr, *q8tmp = nullptr;   // STRATA_HALO_Q4: Q8_1 routed-expert & trunk/head activations (1..16 rows)
    int q8_max = 0;
    MtpMat head_q4;                 // STRATA_HALO_Q4 / STRATA_R9700_Q4: GPU-quantized Q4_G64 draft head from tgt->head
    uint32_t* head_q4_buf = nullptr;
    float* head_q4_sc = nullptr;
    int* head_q4_id_map = nullptr;  // optional [head_q4.rows] BPE+special vocab ID map
    float* d_Rwin = nullptr;        // [16 * hc * D] gathered winning tree residuals for MTP KV refresh
    float* Rsel0 = nullptr;         // [hc * D] saved post-refresh residual for depth-1 runner-up fork beam expansion
    int*   d_fork_cont = nullptr;   // [4] depth-2/3 continuation tokens of depth-1 runner-up fork d_dr2[0]
    cudaGraphExec_t gstep[9] = {nullptr}, gref[17] = {nullptr}, gref_t[17] = {nullptr};
    cudaGraphExec_t ground[17] = {nullptr}, ground_t[17] = {nullptr};   // Blackwell 1-graph Zero-Doorbell MTP round (refresh + draft_steps 1..K-1 + pack_report)
    int gstate_ref_t[17] = {0}, gstate_round[17] = {0}, gstate_round_t[17] = {0};
    int tail = 0;                   // --mtp-tail T: refresh only the last T kept rows of a window (0 = all rows, as before)
    float* d_Rtail = nullptr;       // [T][hc*D] the tail rows
    int* d_aux = nullptr;           // [2]: position of the first tail row, rows kept among the T
    int gstate_step[9] = {0}, gstate_ref[17] = {0};

    bool body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out, const std::function<void(const char*)>& sec, std::string& err);
    bool draft_step_body(int j, cudaStream_t st, std::string& err);
    bool draft_step(int j, std::string& err);
    bool run_graph(cudaGraphExec_t& ge, int& state, const std::function<bool(cudaStream_t)>& body_fn, std::string& err);
    void build_head_q4(int rows);

    void hc_read(const Hc& w, const float* R, int n, bool inject, float* xout) {
        gpu::hc_norm(R, w.norm, n, c.hc, c.D, c.eps, hn, s);
        gemv_mtp(w.down, c.hc_rank, c.hcD(), hn, n, t, s, q8tmp);
        gpu::hc_down_act(t, n, c.hc_rank, c.hc, s);
        gemv_mtp(w.up, c.hcD(), c.hc_rank, t, n, u, s, q8tmp);
        gpu::hc_mix(u, hn, n, c.hc, c.D, xout, s);
        if (inject) gemv_mtp(w.inject, c.hc, c.hcD(), hn, n, raw, s, q8tmp);
    }
    void moe_routed(int n) {
        const int P = n * c.top_k;
        const int grp_min = (gpu::rdna23_mtp_on(device) || r9700) ? 2 : 16;
        if ((n >= grp_min || (n >= 2 && bw::win_group_on(device))) && have_gw) {
            gpu::grouped_route(gw, ridx, P, s);
            gpu::grouped_gu(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, xr, gu, s);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::grouped_dn(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, act, ye, s);
        } else if (q8_max > 0 && n <= q8_max) {
            gpu::quant_q8(xr, q8x, n, c.D, false, s);
            gpu::moe_gu(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, q8x, true, gu, s, slab_tab);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, q8a, true, s, slab_tab);
            gpu::moe_dn(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, q8a, true, ye, s, slab_tab);
        } else {
            gpu::moe_gu(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, xr, false, gu, s, slab_tab);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::moe_dn(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, act, false, ye, s, slab_tab);
        }
    }
};

Q4Mtp::Q4Mtp() : p_(new Impl) {}
Q4Mtp::~Q4Mtp() { destroy(); }

namespace {
// reads a Section 1 tensor as fp32 (BF16 / F32), optionally + 1 (norm weights stored raw)
bool read_vec(const Q4File& f, const std::string& name, int64_t numel, float add, std::vector<float>& v, std::string& err) {
    const TensorInfo* t = f.man().find(name);
    if (!t) { err = "the MTP file has no tensor " + name; return false; }
    if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
    if (!f.read_float(*t, 1, v, err)) return false;
    if (add != 0.0f) for (float& x : v) x += add;
    return true;
}
}  // namespace

bool Q4Mtp::load(const Q4File& f, int device, std::string& err) {
    destroy();
    Impl& I = *p_;
    const auto t0 = std::chrono::steady_clock::now();
    I.c = f.cfg();
    I.device = device;
    I.halo = halo_q4_mode(device);
    I.r9700 = r9700_draft_mode(device);
    I.mtp_bits = 32;
    if (I.halo) {
        const int req = halo_q4_env_sub_int("STRATA_HALO_Q4_MTP_BITS", 8);
        I.mtp_bits = (req == 4) ? 4 : (req == 32 ? 32 : 8);
    } else if (I.r9700) {
        const int req = r9700_mtp_bits(device);
        I.mtp_bits = (req == 8) ? 8 : (req == 32 ? 32 : 4);
    } else if (!I.use_q8_trunk) {
        const bool force_f32 = strata::core::q4_arch_env_on("STRATA_Q4_MTP_F32");
        if (!force_f32 && strata::core::q4_arch_flag("STRATA_Q4_MTP_BF16")) I.mtp_bits = 16;
    }
    const Q4Cfg& c = I.c;
    if (!cu_ok(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    if (f.man().shard_role.rfind("mtp", 0) != 0) { err = "not an MTP sidecar (shard_role '" + f.man().shard_role + "')"; return false; }
    // ---- trunk: 1D vectors in warena (fp32); 2D matrices in warena (fp32 when switch off) or compact qarena (Q4_G64 ~28.5 MiB MALL / Q8_G64 ~54 MiB when STRATA_HALO_Q4=1)
    struct VecItem { std::string name; int64_t numel; float add; const float** dst; };
    struct MatItem { std::string name; int rows; int cols; MtpMat* dst; };
    const std::string a = "mtp.layers.0.attn_hyper_connection.", m = "mtp.layers.0.mlp_hyper_connection.", fh = "mtp.hyper_connection_mixer.", sa = "mtp.layers.0.self_attn.", ml = "mtp.layers.0.mlp.";
    const int D = c.D, HD = c.hcD(), R = c.hc_rank;
    std::vector<VecItem> vitems = {
        {"mtp.pre_fc_norm_embedding.weight", D, 1.0f, &I.emb_n1},
        {"mtp.pre_fc_norm_hidden.weight", HD, 1.0f, &I.hid_n1},
        {a + "hc_norm.weight", HD, 0.0f, &I.ahc.norm},
        {m + "hc_norm.weight", HD, 0.0f, &I.mhc.norm},
        {fh + "hc_norm.weight", HD, 0.0f, &I.fhc.norm},
        {ml + "shared_expert_gate.weight", D, 0.0f, &I.sh_gate},
    };
    std::vector<MatItem> mitems = {
        {"mtp.fc_embedding.weight", D, D, &I.fc_emb},
        {"mtp.fc_hidden.weight", D, D, &I.fc_hid},
        {a + "input_mix_weight_down.weight", R, HD, &I.ahc.down},
        {a + "input_mix_weight_up.weight", HD, R, &I.ahc.up},
        {a + "block_inject_weight.weight", c.hc, HD, &I.ahc.inject},
        {m + "input_mix_weight_down.weight", R, HD, &I.mhc.down},
        {m + "input_mix_weight_up.weight", HD, R, &I.mhc.up},
        {m + "block_inject_weight.weight", c.hc, HD, &I.mhc.inject},
        {fh + "input_mix_weight_down.weight", R, HD, &I.fhc.down},
        {fh + "input_mix_weight_up.weight", HD, R, &I.fhc.up},
        {sa + "q_proj.weight", c.n_head * 2 * c.head_dim, D, &I.wq},
        {sa + "k_proj.weight", c.kv_dim(), D, &I.wk},
        {sa + "v_proj.weight", c.kv_dim(), D, &I.wv},
        {sa + "o_proj.weight", D, c.q_dim(), &I.wo},
        {sa + "indexer.index_qk_proj.weight", (c.ix_heads + c.ix_kv_heads) * c.ix_dim, D, &I.w_ix},
        {ml + "gate.weight", c.n_exp, D, &I.router},
        {ml + "shared_expert.gate_proj.weight", c.I_shared, D, &I.sh_g},
        {ml + "shared_expert.up_proj.weight", c.I_shared, D, &I.sh_u},
        {ml + "shared_expert.down_proj.weight", D, c.I_shared, &I.sh_d},
    };
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    auto nv_q8 = [&](const MatItem& it) { return I.use_q8_trunk && (it.cols % 64 == 0) && it.rows > c.hc; };   // Blackwell Q8_G64 trunk (not the 4-row inject)
    auto mat_bits = [&](const MatItem& it) { return (I.mtp_bits != 32 && (it.cols & 255) == 0) ? I.mtp_bits : 32; };
    size_t total_f32 = 0, total_q = 0;
    for (const VecItem& it : vitems) total_f32 += al(static_cast<size_t>(it.numel) * 4);
    for (const MatItem& it : mitems) {
        const int b = mat_bits(it);
        const size_t numel = static_cast<size_t>(it.rows) * static_cast<size_t>(it.cols);
        if (b == 4) total_q += al((numel >> 3) * 4) + al((numel >> 6) * 4);
        else if (b == 8) total_q += al(numel) + al((numel >> 6) * 4);
        else if (b == 16) total_f32 += al(numel * 2);
        else if (nv_q8(it)) total_f32 += gpu::bw_mtp_q8_bytes(it.rows, it.cols);
        else total_f32 += al(numel * 4);
    }
    const size_t gam_n = 2 * c.head_dim + 2 * c.ix_dim;
    total_f32 += al(gam_n * 4);
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.warena), total_f32), "cudaMalloc (MTP weights)", err)) return false;
    I.warena_bytes = total_f32;
    if (total_q > 0) {
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.qarena), total_q), "cudaMalloc (MTP MALL quant weights)", err)) return false;
        I.qarena_bytes = total_q;
    }
    size_t at = 0, qat = 0;
    std::vector<float> v;
    for (const VecItem& it : vitems) {
        if (!read_vec(f, it.name, it.numel, it.add, v, err)) return false;
        if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "MTP weights H2D", err)) return false;
        *it.dst = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        at += al(v.size() * 4);
    }
    std::vector<uint16_t> hbf16;
    std::vector<uint32_t> hq4;
    std::vector<int8_t> hq8;
    std::vector<float> hsc;
    for (const MatItem& it : mitems) {
        const int64_t numel = static_cast<int64_t>(it.rows) * it.cols;
        if (!read_vec(f, it.name, numel, 0.0f, v, err)) return false;
        const int b = mat_bits(it);
        MtpMat& dm = *it.dst;
        dm = MtpMat{};
        dm.rows = it.rows;
        dm.cols = it.cols;
        dm.bits = b;
        if (b == 32 && nv_q8(it)) {   // Blackwell Q8_G64 trunk (bw::mtp_q8_on): the matrix in the weight arena, read by bw_mtp_gemv_q8
            const size_t used = gpu::bw_mtp_quantize_q8_h2d(v.data(), it.rows, it.cols, reinterpret_cast<uint8_t*>(I.warena) + at, dm.bw, err);
            if (!used) return false;
            at += used;
        } else if (b == 4) {
            const size_t nq = static_cast<size_t>(numel) >> 3, ns = static_cast<size_t>(numel) >> 6;
            hq4.resize(nq);
            hsc.resize(ns);
            quantize_mtp_q4_host(v.data(), it.rows, it.cols, hq4.data(), hsc.data());
            uint8_t* qp = I.qarena + qat;
            if (!cu_ok(cudaMemcpy(qp, hq4.data(), nq * 4, cudaMemcpyHostToDevice), "MTP Q4 H2D", err)) return false;
            qat += al(nq * 4);
            uint8_t* sp = I.qarena + qat;
            if (!cu_ok(cudaMemcpy(sp, hsc.data(), ns * 4, cudaMemcpyHostToDevice), "MTP Q4 scale H2D", err)) return false;
            qat += al(ns * 4);
            dm.q4 = reinterpret_cast<const uint32_t*>(qp);
            dm.sc = reinterpret_cast<const float*>(sp);
        } else if (b == 8) {
            const size_t nq = static_cast<size_t>(numel), ns = static_cast<size_t>(numel) >> 6;
            hq8.resize(nq);
            hsc.resize(ns);
            quantize_mtp_q8_host(v.data(), it.rows, it.cols, hq8.data(), hsc.data());
            uint8_t* qp = I.qarena + qat;
            if (!cu_ok(cudaMemcpy(qp, hq8.data(), nq, cudaMemcpyHostToDevice), "MTP Q8 H2D", err)) return false;
            qat += al(nq);
            uint8_t* sp = I.qarena + qat;
            if (!cu_ok(cudaMemcpy(sp, hsc.data(), ns * 4, cudaMemcpyHostToDevice), "MTP Q8 scale H2D", err)) return false;
            qat += al(ns * 4);
            dm.q8 = reinterpret_cast<const int8_t*>(qp);
            dm.sc = reinterpret_cast<const float*>(sp);
        } else if (b == 16) {
            hbf16.resize(v.size());
            for (size_t i = 0; i < v.size(); ++i) hbf16[i] = f32_to_bf16_rne(v[i]);
            const size_t nb = v.size() * 2;
            if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, hbf16.data(), nb, cudaMemcpyHostToDevice), "MTP BF16 H2D", err)) return false;
            dm.bf16 = reinterpret_cast<const uint16_t*>(reinterpret_cast<uint8_t*>(I.warena) + at);
            at += al(nb);
        } else {
            if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "MTP weights H2D", err)) return false;
            dm.f32 = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
            at += al(v.size() * 4);
        }
    }
    {   // attention gammas: 1 + w  (q_norm / k_norm [head_dim], indexer q / k layernorm [ix_dim])
        std::vector<float> g;
        const char* names[4] = {"q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"};
        const int64_t lens[4] = {c.head_dim, c.head_dim, c.ix_dim, c.ix_dim};
        for (int i = 0; i < 4; ++i) {
            if (!read_vec(f, sa + names[i], lens[i], 1.0f, v, err)) return false;
            g.insert(g.end(), v.begin(), v.end());
        }
        I.gamma = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        if (!cu_ok(cudaMemcpy(I.gamma, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "MTP gammas H2D", err)) return false;
        I.aw = AttnWeights{I.gamma, I.gamma + c.head_dim, I.gamma + 2 * c.head_dim, I.gamma + 2 * c.head_dim + c.ix_dim};
    }
    // ---- experts: Section 4 as one block, the Section 3 directory (layer 0 only)
    {
        // The sidecar's slabs are [W_gu][pad to 256][W_dn] with NO S_xd prefix (02b_cotrain_mtp.py: the gate-up / down codes were encoded from the FWHT-128-rotated true weights,
        // no activation scale).  The kernels expect fp16 S_xd[I] first and read it as a divisor, so the experts are repacked at load into [S_xd = 1.0 x I][W_gu][pad][W_dn].
        const uint64_t tot = f.section_bytes(4), base = f.section_offset(4);
        const size_t sx = static_cast<size_t>(c.I_moe) * 2;
        std::vector<uint8_t> raw(static_cast<size_t>(tot));
        constexpr size_t kStage = 64ull << 20;
        for (uint64_t done = 0; done < tot; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, tot - done));
            if (!f.reader().read_at(base + done, raw.data() + done, n, err)) return false;
        }
        std::vector<ExpertDesc> desc(c.n_exp);
        std::vector<size_t> at(c.n_exp);
        size_t cur = 0;
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            const size_t gu_b = static_cast<size_t>(2) * c.I_moe * c.D / 256 * sk_bytes(en.gu_code_id), dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * sk_bytes(en.dn_code_id);
            if (!sk_bytes(en.gu_code_id) || !sk_bytes(en.dn_code_id) || en.expert_id != static_cast<uint32_t>(e) || en.dn_offset < gu_b || en.dn_offset + dn_b > en.body_bytes ||
                en.body_offset + en.body_bytes > tot) {
                err = "MTP expert " + std::to_string(e) + ": unexpected directory entry";
                return false;
            }
            ExpertDesc d;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            d.dn_off = static_cast<int>(sx + en.dn_offset);
            d.body_bytes = static_cast<int>((sx + en.dn_offset + dn_b + 255) / 256 * 256);
            d.off = cur;
            at[e] = cur;
            cur += static_cast<size_t>(d.body_bytes);
            desc[e] = d;
        }
        std::vector<uint8_t> packed(cur, 0);
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            uint16_t* sxd = reinterpret_cast<uint16_t*>(packed.data() + at[e]);
            for (int i = 0; i < c.I_moe; ++i) sxd[i] = 0x3C00;   // fp16 1.0
            const size_t dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * sk_bytes(en.dn_code_id);
            std::memcpy(packed.data() + at[e] + sx, raw.data() + en.body_offset, static_cast<size_t>(en.dn_offset) + dn_b);
        }
        raw.clear();
        raw.shrink_to_fit();
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.sec4), cur), "cudaMalloc (MTP experts)", err) ||
            !cu_ok(cudaMemcpy(I.sec4, packed.data(), cur, cudaMemcpyHostToDevice), "MTP experts H2D", err))
            return false;
        I.expert_bytes = cur;
        std::vector<const uint8_t*> slabs(c.n_exp);
        for (int e = 0; e < c.n_exp; ++e) slabs[e] = I.sec4 + desc[e].off;
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_experts), desc.size() * sizeof(ExpertDesc)), "MTP expert table", err) ||
            !cu_ok(cudaMemcpy(I.d_experts, desc.data(), desc.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice), "MTP expert table H2D", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.slab_tab), slabs.size() * sizeof(void*)), "MTP slab table", err) ||
            !cu_ok(cudaMemcpy(I.slab_tab, slabs.data(), slabs.size() * sizeof(void*), cudaMemcpyHostToDevice), "MTP slab table H2D", err))
            return false;
    }
    cudaDeviceSynchronize();
    I.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Mtp::init(const GpuModel& target, const EngineOptions& eo, cudaStream_t stream, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = I.c;
    if (!I.warena) { err = "Q4Mtp::init before load"; return false; }
    if (!target.embed.p && !target.h_embed) { err = "MTP: the target has no embed_tokens"; return false; }
    if (!cu_ok(cudaSetDevice(eo.device), "cudaSetDevice", err)) return false;
    I.tgt = &target;
    I.s = stream;
    I.M = std::max(eo.max_tokens, 16);
    I.max_ctx = (eo.max_ctx + 3) / 4 * 4;
    I.as.nh = c.n_head; I.as.nkv = c.n_kv; I.as.hd = c.head_dim; I.as.n_rot = c.rope_dim;
    I.as.ixh = c.ix_heads; I.as.ixd = c.ix_dim; I.as.ixb = c.ix_group; I.as.ix_budget = c.ix_budget;
    const size_t M = I.M, D = c.D, HD = c.hcD();
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t fl[] = {M * D, M * D, M * D, M * D, M * HD, M * HD, M * HD, M * HD, M * HD, M * c.hc_rank, M * c.hc, M * D, M * D, M * D,
                         M * 2 * c.q_dim(), M * c.kv_dim(), M * c.kv_dim(), M * I.as.ix_width(), M * c.q_dim(), M * c.n_exp, M * c.top_k, M * c.I_shared, M * c.I_shared, M * c.I_shared,
                         M * D, M, M * c.top_k * 2 * c.I_moe, M * c.top_k * c.I_moe, M * c.top_k * D, static_cast<size_t>(c.V), D};
    float** fp[] = {&I.E, &I.Ex, &I.en, &I.e2, &I.HN, &I.H2, &I.Rm, &I.hn, &I.u, &I.t, &I.raw, &I.x, &I.y, &I.xr, &I.pq, &I.pk, &I.pv, &I.pix, &I.po, &I.rlog, &I.rw, &I.shg, &I.shu, &I.sha,
                    &I.shy, &I.sg, &I.gu, &I.act, &I.ye, &I.lg, &I.xlast};
    static_assert(sizeof(fl) / sizeof(fl[0]) == sizeof(fp) / sizeof(fp[0]), "scratch table");
    size_t total = al(M * 4) * 2 + al(M * c.top_k * 4);   // d_ids, d_arg, ridx
    for (size_t n : fl) total += al(n * 4);
    const size_t asc_b = al(attn_scratch_bytes(I.as, I.M, I.max_ctx)), ast_b = al(attn_state_bytes(I.as, I.max_ctx));
    const size_t win_b = al(attn_win_dev_bytes(I.as)), vb_b = al(attn_verify_bytes(I.as));
    total += asc_b + ast_b + win_b + vb_b + al(HD * 4) + al(128 * 4);
    if (!cu_ok(cudaMalloc(&I.arena, total), "cudaMalloc (MTP scratch + KV)", err)) return false;
    I.arena_bytes = total;
    uint8_t* p = static_cast<uint8_t*>(I.arena);
    auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return static_cast<void*>(r); };
    I.d_ids = static_cast<int*>(take(M * 4));
    I.d_arg = static_cast<int*>(take(M * 4));
    I.ridx = static_cast<int*>(take(M * c.top_k * 4));
    for (size_t i = 0; i < sizeof(fl) / sizeof(fl[0]); ++i) *fp[i] = static_cast<float*>(take(fl[i] * 4));
    if (!attn_scratch_assign(I.as, I.M, I.max_ctx, take(asc_b), I.asc)) { err = "MTP attn scratch"; return false; }
    if (!attn_state_assign(I.as, I.max_ctx, take(ast_b), I.ast)) { err = "MTP attn state"; return false; }
    if (!attn_win_dev_assign(I.as, take(win_b), I.win) || !attn_verify_assign(I.as, take(vb_b), I.vb)) { err = "MTP attn window buffers"; return false; }
    I.Rsel = static_cast<float*>(take(HD * 4));
    {
        int* ip = static_cast<int*>(take(128 * 4));
        I.d_dr = ip; I.d_pn = ip + 8; I.d_pos = ip + 16; I.d_report = ip + 24; I.d_aux = ip + 64; I.d_conf = reinterpret_cast<float*>(ip + 72); I.d_dr2 = ip + 88;
    }
    if (I.halo == 2 && halo_q4_env_sub("STRATA_HALO_Q4_ACTQ8", true)) {
        const int qm = std::min<int>(I.M, 16);
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.q8x), static_cast<size_t>(qm) * (D / 64) * sizeof(gpu::Q8Blk)), "MTP q8x", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.q8a), static_cast<size_t>(qm) * c.top_k * (c.I_moe / 64) * sizeof(gpu::Q8Blk)), "MTP q8a", err))
            return false;
        I.q8_max = qm;
    }
    if ((I.halo && halo_q4_env_sub("STRATA_HALO_Q4_MTP_Q8", true)) || I.r9700) {
        const size_t max_k = static_cast<size_t>(std::max<int>(c.hcD(), 8192));
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.q8tmp), static_cast<size_t>(16) * (max_k / 64) * sizeof(gpu::Q8Blk)), "MTP q8tmp", err)) return false;
    }
    if (I.r9700 || eo.warm_tree_windows || mtp_tree_optin_on(eo.device)) {
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_Rwin), static_cast<size_t>(16) * HD * sizeof(float)), "MTP d_Rwin", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.Rsel0), static_cast<size_t>(HD) * sizeof(float)), "MTP Rsel0", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_fork_cont), 4 * sizeof(int)), "MTP d_fork_cont", err)) return false;
        cudaMemset(I.d_fork_cont, 0xFF, 4 * sizeof(int));
    }
    if (!I.h_report && !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_report), 40 * sizeof(int)), "MTP pinned report", err)) return false;
    if (!target.embed.p) {
        const int rows = std::min(c.V, 65536);
        const size_t rb = static_cast<size_t>(c.D / 256) * 262;
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.emb_dev), static_cast<size_t>(rows) * rb), "MTP embedding rows", err) ||
            !cu_ok(cudaMemcpy(I.emb_dev, target.h_embed, static_cast<size_t>(rows) * rb, cudaMemcpyHostToDevice), "MTP embedding rows H2D", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_embids), static_cast<size_t>(I.M) * sizeof(int)), "MTP ids", err))
            return false;
        I.emb_rows = rows;
    }
    if (!gpu::moe_init(eo.device)) { err = "moe_init failed (MTP)"; return false; }
    if (!gpu::grouped_alloc(I.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed (MTP)"; return false; }
    I.have_gw = true;
    reset();
    return cu_ok(cudaDeviceSynchronize(), "MTP init", err);
}

void Q4Mtp::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    cudaDeviceSynchronize();
    if (I.have_gw) { gpu::grouped_free(I.gw); I.have_gw = false; }
    for (cudaGraphExec_t& g : I.gstep) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.gref) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.gref_t) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.ground) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.ground_t) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (int& v : I.gstate_ref_t) v = 0;
    for (int& v : I.gstate_round) v = 0;
    for (int& v : I.gstate_round_t) v = 0;
    gpu::bw_mtp_free_shortlist_q4(I.shortlist_q4);
    I.shortlist_q4_rows = 0;
    gpu::bw_vhead_scratch_free(I.vhead_sc);
    if (I.d_Rtail) { cudaFree(I.d_Rtail); I.d_Rtail = nullptr; }
    I.tail = 0;
    for (int& v : I.gstate_step) v = 0;
    for (int& v : I.gstate_ref) v = 0;
    if (I.head_q4_buf) { cudaFree(I.head_q4_buf); I.head_q4_buf = nullptr; }
    if (I.head_q4_sc) { cudaFree(I.head_q4_sc); I.head_q4_sc = nullptr; }
    if (I.head_q4_id_map) { cudaFree(I.head_q4_id_map); I.head_q4_id_map = nullptr; }
    if (I.d_Rwin) { cudaFree(I.d_Rwin); I.d_Rwin = nullptr; }
    if (I.Rsel0) { cudaFree(I.Rsel0); I.Rsel0 = nullptr; }
    if (I.d_fork_cont) { cudaFree(I.d_fork_cont); I.d_fork_cont = nullptr; }
    I.head_q4 = MtpMat{};
    if (I.h_report) { cudaFreeHost(I.h_report); I.h_report = nullptr; }
    if (I.screen_buf) { cudaFree(I.screen_buf); I.screen_buf = nullptr; }
    if (I.emb_dev) { cudaFree(I.emb_dev); I.emb_dev = nullptr; }
    if (I.d_embids) { cudaFree(I.d_embids); I.d_embids = nullptr; }
    I.emb_rows = 0;
    if (I.d_screen_ids) { cudaFree(I.d_screen_ids); I.d_screen_ids = nullptr; }
    if (I.d_screen_idx) { cudaFree(I.d_screen_idx); I.d_screen_idx = nullptr; }
    I.use_screen = false;
    I.screen_rows = 0;
    if (I.arena) { cudaFree(I.arena); I.arena = nullptr; }
    if (I.warena) { cudaFree(I.warena); I.warena = nullptr; }
    if (I.qarena) { cudaFree(I.qarena); I.qarena = nullptr; I.qarena_bytes = 0; }
    if (I.q8x) { cudaFree(I.q8x); I.q8x = nullptr; }
    if (I.q8a) { cudaFree(I.q8a); I.q8a = nullptr; }
    if (I.q8tmp) { cudaFree(I.q8tmp); I.q8tmp = nullptr; }
    I.q8_max = 0;
    if (I.sec4) { cudaFree(I.sec4); I.sec4 = nullptr; }
    if (I.d_experts) { cudaFree(I.d_experts); I.d_experts = nullptr; }
    if (I.slab_tab) { cudaFree(I.slab_tab); I.slab_tab = nullptr; }
    I.last_n = 0;
}

void Q4Mtp::reset() {
    Impl& I = *p_;
    if (!I.arena) return;
    attn_state_reset(I.as, I.ast, I.s);
    if (I.d_fork_cont) cudaMemsetAsync(I.d_fork_cont, 0xFF, 4 * sizeof(int), I.s);
    cudaStreamSynchronize(I.s);
    I.last_n = 0;
}

uint64_t Q4Mtp::bytes() const { return p_->warena_bytes + p_->qarena_bytes + p_->expert_bytes + p_->arena_bytes + p_->shortlist_q4.bytes; }
std::string Q4Mtp::report() const {
    char b[256];
    const double w_mib = (p_->warena_bytes + p_->qarena_bytes) / 1048576.0;
    const char* fmt = p_->qarena_bytes == 0 ? (p_->use_q8_trunk ? "q8_g64" : (p_->mtp_bits == 16 ? "bf16" : "fp32")) : (p_->mtp_bits == 4 ? "Q4-MALL" : "Q8");
    std::snprintf(b, sizeof b, "MTP: weights %.1f MiB (%s), experts %.0f MiB, scratch + KV %.0f MiB%s, load %.1f s", w_mib, fmt, p_->expert_bytes / 1048576.0, p_->arena_bytes / 1048576.0,
                  p_->use_screen ? ", screen head S4_K (64K)" : "", p_->load_seconds);
    return b;
}

std::string Q4Mtp::profile_report(bool reset) {
    Impl& I = *p_;
    std::string r;
    double tot = 0;
    for (auto& kv : I.prof) tot += kv.second;
    char b[160];
    for (auto& kv : I.prof) {
        std::snprintf(b, sizeof b, "  %-16s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1L, I.prof_calls), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %ld calls\n", tot / std::max(1L, I.prof_calls), I.prof_calls);
    r += b;
    if (reset) { I.prof.clear(); I.prof_calls = 0; }
    return r;
}

const float* Q4Mtp::streams() const { return p_->Rm; }
const float* Q4Mtp::last_stream() const { return p_->last_n > 0 ? p_->Rsel : nullptr; }

// One drafter pass over n rows, launch-only (no host sync, capturable) except the attention call of mode 0.
//   ids_dev  : device token ids of the n rows (the token at position p + 1 of row p)
//   d_R      : device streams [n][hc*D] of the rows (may be Rsel: it is consumed before Rm is written)
//   mode 0   : attn_run at the host position pos0 (prefill chunks; advances the indexer state)
//   mode 1   : attn_window_dev at the device positions set by the caller (draft steps: the indexer tail is not advanced)
//   mode 2   : mode 1 + the commit with *keep_dev rows (the refresh window of a speculative round)
//   afterwards Rsel = row (keep_dev ? *keep_dev - 1 : n - 1) of the drafter's streams; head: its greedy token -> d_tok_out (device int)
bool Q4Mtp::Impl::body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out, const std::function<void(const char*)>& sec, std::string& err) {
    const Q4Cfg& c = this->c;
    cudaStream_t s = this->s;
    const int D = c.D, HD = c.hcD();
    // e2 = fc_embedding @ rmsnorm(embed[t])   (the embedding rows are stored in the FWHT-128 domain: rotate back)
    if (emb_dev) {
        clamp_ids_kernel<<<1, 256, 0, s>>>(ids_dev, emb_rows, n, d_embids);
        L::embed_s8k(emb_dev, D, d_embids, n, E, s);
    } else {
        L::embed_s8k(tgt->embed.p, D, ids_dev, n, E, s);
    }
    L::fwht128(E, Ex, n, D, s);
    rms_rows_kernel<<<n, 256, 0, s>>>(Ex, emb_n1, D, c.eps, en);
    gemv_mtp(fc_emb, D, D, en, n, e2, s, q8tmp);
    // h2 = fc_hidden @ rmsnorm_flat(R) per stream; Rm = h2 + e2
    sec("embed_fc_emb");
    rms_rows_kernel<<<n, 256, 0, s>>>(d_R, hid_n1, HD, c.eps, HN);
    gemv_mtp(fc_hid, D, D, HN, n * c.hc, H2, s, q8tmp);
    add_bcast_kernel<<<dim3((HD + 255) / 256, n), 256, 0, s>>>(H2, e2, c.hc, D, Rm);
    // attention half
    sec("fc_hid");
    hc_read(ahc, Rm, n, true, x);
    sec("hc_attn");
    gemv_mtp(wq, 2 * c.q_dim(), D, x, n, pq, s, q8tmp);
    gemv_mtp(wk, c.kv_dim(), D, x, n, pk, s, q8tmp);
    gemv_mtp(wv, c.kv_dim(), D, x, n, pv, s, q8tmp);
    gemv_mtp(w_ix, as.ix_width(), D, x, n, pix, s, q8tmp);
    sec("qkv_gemv");
    if (mode == 0) {
        if (!attn_run(as, aw, ast, asc, pq, pk, pv, pix, n, pos0, po, s, err, aopt, nullptr)) return false;
    } else {
        if (!attn_window_dev(as, aw, ast, asc, win, vb, n, pq, pk, pv, pix, po, s, err)) return false;
        if (mode == 2 && !attn_window_commit_dev(as, aw, ast, win, vb, n, keep_dev, s, err)) return false;
    }
    sec("attn_run");
    gemv_mtp(wo, D, c.q_dim(), po, n, y, s, q8tmp);
    gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    // MoE half
    sec("o_inject");
    hc_read(mhc, Rm, n, true, x);
    sec("hc_mlp");
    gemv_mtp(router, c.n_exp, D, x, n, rlog, s, q8tmp);
    gpu::route_topk(rlog, n, c.n_exp, c.top_k, c.norm_topk, ridx, rw, s);
    gemv_mtp(sh_g, c.I_shared, D, x, n, shg, s, q8tmp);
    gemv_mtp(sh_u, c.I_shared, D, x, n, shu, s, q8tmp);
    swiglu_kernel<<<(n * c.I_shared + 255) / 256, 256, 0, s>>>(shg, shu, n * c.I_shared, sha);
    gemv_mtp(sh_d, D, c.I_shared, sha, n, shy, s, q8tmp);
    L::gemv_f32(sh_gate, 1, D, x, n, sg, s);
    sec("router_shared");
    L::fwht128(x, xr, n, D, s);
    moe_routed(n);
    sec("moe_routed");
    gpu::moe_merge(ye, rw, shy, sg, n, c.top_k, D, y, s);
    gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    sec("merge_inject");
    gpu::select_row(Rm, keep_dev, n, HD, Rsel, s);
    if (d_tok_out) {
        // final hyper-connection mixer + the target's lm_head on the selected row
        hc_read(fhc, Rsel, 1, false, x);
        L::fwht128(x, xlast, 1, D, s);
        if (use_screen && screen_rows > 0) {
            gemv_dense(screen, xlast, 1, lg, screen_rows, s);
            if (halo || tok2_dst) {
                // Single-launch Wave32/warp Top-1 + Top-2 + confidence (0 CPU syncs)
                gpu::screen_top2_minp_gate(lg, d_screen_ids, screen_rows, 0.0f, d_tok_out, tok2_dst, conf_dst, nullptr, s);
            } else {
                if (conf_dst) gpu::top1_prob(lg, screen_rows, conf_dst, s);
                gpu::argmax_rows_q4(lg, 1, screen_rows, d_screen_idx, 2048, s);
                gather_token_kernel<<<1, 32, 0, s>>>(d_screen_ids, d_screen_idx, d_tok_out);
            }
        } else if (shortlist_q4.valid() && ((head_rows > 0 && head_rows == shortlist_q4_rows) || (head_rows == 0 && (shortlist_q4_rows == c.V || shortlist_q4.id_map != nullptr)))) {
            // Blackwell GPU-quantized Q4_G64 draft head:
            //   - BPE-frequency + special-token shortlist (49,472 rows = ~51 MiB, ~16x less BW than S8_K, fits 16 GB GPUs, 100% lossless greedy verify)
            //   - Or full 248,320 vocab (258 MiB) / explicit --mtp-vocab prefix shortlist.
            gpu::bw_mtp_shortlist_gemv_q4(shortlist_q4, xlast, lg, s);
            if (tok2_dst) {
                gpu::screen_top2_minp_gate(lg, shortlist_q4.id_map, shortlist_q4.rows, 0.0f, d_tok_out, tok2_dst, conf_dst, nullptr, s);
            } else {
                if (conf_dst) gpu::top1_prob(lg, shortlist_q4.rows, conf_dst, s);
                if (shortlist_q4.id_map && shortlist_q4.d_idx) {
                    gpu::argmax_rows_q4(lg, 1, shortlist_q4.rows, shortlist_q4.d_idx, 2048, s);
                    gather_token_kernel<<<1, 32, 0, s>>>(shortlist_q4.id_map, shortlist_q4.d_idx, d_tok_out);
                } else {
                    gpu::argmax_rows_q4(lg, 1, shortlist_q4.rows, d_tok_out, 2048, s);
                }
            }
        } else if ((halo || r9700) && head_q4.q4 && head_q4.rows > 0) {
            // STRATA_HALO_Q4 / STRATA_R9700_Q4: L3-resident GPU-quantized Q4_G64 draft head + single-launch Wave32 Top-1/Top-2/conf
            gemv_mtp(head_q4, head_q4.rows, D, xlast, 1, lg, s, q8tmp);
            if (r9700 || tok2_dst) {
                gpu::screen_top2_minp_gate(lg, head_q4_id_map, head_q4.rows, 0.0f, d_tok_out, tok2_dst, conf_dst, nullptr, s);
            } else {
                if (conf_dst) gpu::top1_prob(lg, head_q4.rows, conf_dst, s);
                gpu::argmax_rows_q4(lg, 1, head_q4.rows, d_tok_out, 2048, s);
            }
        } else if (head_rows > 0 && head_rows < c.V && tgt->head.qp && tgt->head.ep) {
            // draft head over the first head_rows token ids only (the packed S8_K rows are contiguous): the lm_head read is the biggest part of a drafter pass
            gpu::gemv_s8_split(tgt->head.qp, tgt->head.ep, head_rows, tgt->head.cols, xlast, 1, lg, head_rows, s);
            if (tok2_dst) {
                gpu::screen_top2_minp_gate(lg, nullptr, head_rows, 0.0f, d_tok_out, tok2_dst, conf_dst, nullptr, s);
            } else {
                if (conf_dst) gpu::top1_prob(lg, head_rows, conf_dst, s);
                gpu::argmax_rows_q4(lg, 1, head_rows, d_tok_out, 2048, s);
            }
        } else if (!conf_dst && !tok2_dst && tgt->vhead_bp.valid() && vhead_sc.arena != nullptr) {
            // Blackwell lossless Bit-Plane S8_K full-vocab draft head (99.8% pruning)
            gpu::bw_vhead_argmax(tgt->vhead_bp, vhead_sc, xlast, 1, d_tok_out, s);
        } else if ((gpu::rdna23_mtp_on(device) || halo) && head_rows > 0 && head_rows < c.V && tgt->head.p && tgt->head.code == 8 && (tgt->head.cols & 255) == 0) {
            // STRATA_RDNA23 / STRATA_HALO_Q4 (no packed S8_K copy): the draft head over the first head_rows token ids straight from the file-form S8_K (no tgt->head.qp)
            gpu::gemv_s8f(tgt->head.p, head_rows, tgt->head.cols, xlast, 1, lg, head_rows, s);
            if (tok2_dst) {
                gpu::screen_top2_minp_gate(lg, nullptr, head_rows, 0.0f, d_tok_out, tok2_dst, conf_dst, nullptr, s);
            } else {
                if (conf_dst) gpu::top1_prob(lg, head_rows, conf_dst, s);
                gpu::argmax_rows_q4(lg, 1, head_rows, d_tok_out, 2048, s);
            }
        } else {
            gemv_dense(tgt->head, xlast, 1, lg, c.V, s);
            if (tok2_dst) {
                gpu::screen_top2_minp_gate(lg, nullptr, c.V, 0.0f, d_tok_out, tok2_dst, conf_dst, nullptr, s);
            } else {
                if (conf_dst) gpu::top1_prob(lg, c.V, conf_dst, s);
                gpu::argmax_rows_q4(lg, 1, c.V, d_tok_out, 2048, s);
            }
        }
    }
    return true;
}

bool Q4Mtp::step(const float* d_R, const int* toks, int n, int pos0, int* next_tok, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::step before init"; return false; }
    I.conf_dst = nullptr;
    I.tok2_dst = nullptr;
    if (n < 1 || n > I.M) { err = "MTP step: n out of range"; return false; }
    if (pos0 < 0 || pos0 + n > I.max_ctx) { err = "MTP step: context full"; return false; }
    cudaStream_t s = I.s;
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!profile) return;
        cudaStreamSynchronize(s);
        const auto t = std::chrono::steady_clock::now();
        I.prof[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    ++I.prof_calls;
    if (!cu_ok(cudaMemcpyAsync(I.d_ids, toks, n * sizeof(int), cudaMemcpyHostToDevice, s), "MTP ids H2D", err)) return false;
    if (!I.body(n, d_R, I.d_ids, 0, pos0, nullptr, next_tok ? I.d_arg : nullptr, sec, err)) return false;
    I.last_n = n;
    if (next_tok && !cu_ok(cudaMemcpyAsync(next_tok, I.d_arg, sizeof(int), cudaMemcpyDeviceToHost, s), "MTP argmax D2H", err)) return false;
    const bool okf = cu_ok(cudaStreamSynchronize(s), "MTP step", err);
    sec("head_sync");
    return okf;
}

// ------------------------------------------------------------------------------------------------ graph-based speculative cycle
void Q4Mtp::set_graphs(bool on) { p_->use_graphs = on; }

void Q4Mtp::Impl::build_head_q4(int rows) {
    if (head_q4_buf) { cudaFree(head_q4_buf); head_q4_buf = nullptr; }
    if (head_q4_sc) { cudaFree(head_q4_sc); head_q4_sc = nullptr; }
    if (head_q4_id_map) { cudaFree(head_q4_id_map); head_q4_id_map = nullptr; }
    head_q4 = MtpMat{};
    const bool want_halo = halo && halo_q4_env_sub("STRATA_HALO_Q4_MTP_HEAD_Q4", true);
    const bool want_r9700 = r9700 && r9700_mtp_head_q4(device);
    if ((!want_halo && !want_r9700) || !tgt || !tgt->head.p || tgt->head.code != 8 || (tgt->head.cols & 255) != 0) return;
    int eff = rows > 0 ? std::min<int>(rows, c.V) : c.V;
    std::vector<int> id_vec;
    if (want_r9700) {
        const int req_v = r9700_mtp_vocab(device);
        const int base_v = (req_v > 0 && req_v < c.V) ? req_v : ((rows > 0 && rows < c.V) ? rows : c.V);
        if (base_v < c.V && c.V == 248320) {
            id_vec.reserve(static_cast<size_t>(base_v) + 320);
            for (int id = 0; id < base_v; ++id) id_vec.push_back(id);
            for (int id = 151640; id < 151680; ++id) if (id >= base_v) id_vec.push_back(id);
            for (int id = 248040; id < 248320; ++id) if (id >= base_v) id_vec.push_back(id);
            eff = static_cast<int>(id_vec.size());
        } else {
            eff = std::min<int>(base_v, c.V);
        }
    } else {
        const int ov = halo_q4_env_sub_int("STRATA_HALO_Q4_MTP_VOCAB", 0);
        if (ov > 0) eff = std::min<int>(ov, c.V);
    }
    if (eff <= 0 || eff > tgt->head.rows) return;
    const int K = tgt->head.cols;
    const size_t nq = static_cast<size_t>(eff) * static_cast<size_t>(K >> 3);
    const size_t ns = static_cast<size_t>(eff) * static_cast<size_t>(K >> 6);
    if (cudaMalloc(reinterpret_cast<void**>(&head_q4_buf), nq * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&head_q4_sc), ns * sizeof(float)) != cudaSuccess) {
        if (head_q4_buf) { cudaFree(head_q4_buf); head_q4_buf = nullptr; }
        if (head_q4_sc) { cudaFree(head_q4_sc); head_q4_sc = nullptr; }
        (void)cudaGetLastError();
        return;
    }
    if (!id_vec.empty()) {
        if (cudaMalloc(reinterpret_cast<void**>(&head_q4_id_map), static_cast<size_t>(eff) * sizeof(int)) != cudaSuccess ||
            cudaMemcpy(head_q4_id_map, id_vec.data(), static_cast<size_t>(eff) * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(head_q4_buf); head_q4_buf = nullptr;
            cudaFree(head_q4_sc); head_q4_sc = nullptr;
            if (head_q4_id_map) { cudaFree(head_q4_id_map); head_q4_id_map = nullptr; }
            (void)cudaGetLastError();
            return;
        }
    }
    const size_t total_sb = static_cast<size_t>(eff) * static_cast<size_t>(K >> 8);
    if (head_q4_id_map) {
        k_s8f_to_q4g64_indexed<<<static_cast<unsigned>((total_sb + 3) / 4), 128, 0, s>>>(tgt->head.p, head_q4_id_map, eff, K, head_q4_buf, head_q4_sc);
    } else {
        k_s8f_to_q4g64<<<static_cast<unsigned>((total_sb + 3) / 4), 128, 0, s>>>(tgt->head.p, eff, K, head_q4_buf, head_q4_sc);
    }
    cudaStreamSynchronize(s);
    head_q4.q4 = head_q4_buf;
    head_q4.sc = head_q4_sc;
    head_q4.rows = eff;
    head_q4.cols = K;
    head_q4.bits = 4;
    if (want_r9700) {
        std::fprintf(stderr, "q4lite: R9700 MTP Q4_G64 draft head: %d rows (%.1f MiB, %s)\n",
                     eff, (nq * 4.0 + ns * 4.0) / 1048576.0, head_q4_id_map ? "BPE+specials" : "prefix");
    }
}

void Q4Mtp::set_head_rows(int n) {
    p_->head_rows = n;
    p_->build_head_q4(n);
}
void Q4Mtp::set_need_conf(bool on) { p_->need_conf = on; }

bool Q4Mtp::load_screen(const Q4File& f, std::string& err) {
    Impl& I = *p_;
    const TensorInfo* ti = f.man().find2("top64k_screen_ids_i32");
    const TensorInfo* th = f.man().find2("dfly_screen_head_s4k");
    if (!ti || !th) { err = "the target file has no Section 2 screen head (top64k_screen_ids_i32 / dfly_screen_head_s4k)"; return false; }
    const int full_rows = static_cast<int>(ti->bytes / 4);
    const size_t row_bytes = static_cast<size_t>(I.c.D / 256) * sk_bytes(4);
    if (static_cast<uint64_t>(full_rows) * row_bytes != th->bytes) { err = "screen head: byte count does not match [rows, D] S4_K"; return false; }
    int rows = full_rows;
    if (I.halo) {
        // STRATA_HALO_Q4: slice top-K rows (default 16384 = 17.6 MiB inside 32 MB MALL; 0 or 65536 = full 64K)
        const int cap_rows = halo_q4_env_sub_int("STRATA_HALO_Q4_SCREEN_ROWS", 16384);
        if (cap_rows > 0 && cap_rows < rows) rows = cap_rows;
    }
    std::vector<uint8_t> raw;
    if (!f.read_tensor(*ti, 2, raw, err)) return false;
    const size_t id_bytes = static_cast<size_t>(rows) * 4;
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_screen_ids), id_bytes), "screen ids", err) || !cu_ok(cudaMemcpy(I.d_screen_ids, raw.data(), id_bytes, cudaMemcpyHostToDevice), "screen ids H2D", err) ||
        !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_screen_idx), 8), "screen idx", err))
        return false;
    if (!f.read_tensor(*th, 2, raw, err)) return false;
    const size_t head_bytes = static_cast<size_t>(rows) * row_bytes;
    if (!cu_ok(cudaMalloc(&I.screen_buf, head_bytes), "screen head", err) || !cu_ok(cudaMemcpy(I.screen_buf, raw.data(), head_bytes, cudaMemcpyHostToDevice), "screen head H2D", err)) return false;
    I.screen.p = static_cast<const uint8_t*>(I.screen_buf);
    I.screen.code = 4;
    I.screen.rows = rows;
    I.screen.cols = I.c.D;
    I.screen_rows = rows;
    I.use_screen = true;
    if (I.halo) std::printf("MTP screen head: %d / %d rows S4_K (%.2f MiB)\n", rows, full_rows, head_bytes / 1048576.0);
    return true;
}

bool Q4Mtp::spec_init(int K, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::spec_init before init"; return false; }
    if (K < 1 || K > 8) { err = "spec_init: 1 <= K <= 8"; return false; }
    if (I.K != K) {
        for (cudaGraphExec_t& g : I.ground) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        for (cudaGraphExec_t& g : I.ground_t) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
        for (int& v : I.gstate_round) v = 0;
        for (int& v : I.gstate_round_t) v = 0;
    }
    I.K = K;
    // Build Strata-native Blackwell Q4_G64 draft head:
    //   - Default when head_rows == 0 & V == 248,320: BPE merge-order base (0..49151) + Qwen special tokens (151640..151679, 248040..248319)
    //     = 49,472 rows (~51.4 MiB, ~16x less BW than S8_K, fits 16 GB GPUs, 100% lossless greedy verification against full 248K target!).
    //   - Override STRATA_BW_Q4_MTP_BPE=0: full 248,320 vocab (~258 MiB, 3.6x faster than S8_K).
    //   - Explicit --mtp-vocab N: prefix N rows.
    if (bw::mtp_q8_on(I.device) && !I.use_screen && I.tgt && I.tgt->head.p && I.tgt->head.code == 8) {
        const bool use_bpe = (I.head_rows == 0) && bw::mtp_bpe_on(I.device) && (I.c.V == 248320);
        const int want_rows = use_bpe ? (49152 + 40 + 280) : ((I.head_rows > 0 && I.head_rows < I.c.V) ? I.head_rows : I.c.V);
        if (I.shortlist_q4_rows != want_rows || ((I.shortlist_q4.id_map != nullptr) != use_bpe)) {
            size_t freeb = 0, totalb = 0;
            const uint64_t need = static_cast<uint64_t>(want_rows) * static_cast<uint64_t>(I.tgt->head.cols) * 17ull / 32ull +
                                  (use_bpe ? static_cast<uint64_t>(want_rows) * 4ull : 0ull);
            const uint64_t headroom = use_bpe ? (128ull << 20) : (384ull << 20);
            if (cudaMemGetInfo(&freeb, &totalb) == cudaSuccess && freeb > need + headroom) {
                std::string serr;
                std::vector<int32_t> id_vec;
                if (use_bpe) {
                    id_vec.reserve(want_rows);
                    for (int id = 0; id < 49152; ++id) id_vec.push_back(id);
                    for (int id = 151640; id < 151680; ++id) id_vec.push_back(id);
                    for (int id = 248040; id < 248320; ++id) id_vec.push_back(id);
                }
                const int32_t* id_ptr = use_bpe ? id_vec.data() : nullptr;
                if (gpu::bw_mtp_build_shortlist_q4(I.tgt->head.p, want_rows, I.tgt->head.cols, I.shortlist_q4, I.s, serr, id_ptr)) {
                    I.shortlist_q4_rows = want_rows;
                    cudaStreamSynchronize(I.s);
                }
            }
        }
    }
    if (bw::vhead_on(I.device) && I.tgt && I.tgt->vhead_bp.valid() && !I.vhead_sc.arena) {
        std::string verr;
        gpu::bw_vhead_scratch_alloc(I.vhead_sc, 1, I.tgt->vhead_bp.V, verr);
    }
    return true;
}

// d1 (host) is the first draft of the next window whose first position is pn; chains the draft steps 2..K from the drafter's Rsel.  drafts[0..K-1] out.
bool Q4Mtp::spec_prime(int pn, int d1, int* drafts, std::string& err) {
    Impl& I = *p_;
    cudaStream_t s = I.s;
    const int hp[2] = {pn, d1};
    const float ones[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const int neg1s[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    if (!cu_ok(cudaMemcpyAsync(I.d_conf, ones, sizeof(ones), cudaMemcpyHostToDevice, s), "conf H2D", err) ||
        !cu_ok(cudaMemcpyAsync(I.d_dr2, neg1s, sizeof(neg1s), cudaMemcpyHostToDevice, s), "dr2 H2D", err)) return false;
    if (I.d_fork_cont) cudaMemsetAsync(I.d_fork_cont, 0xFF, 4 * sizeof(int), s);
    if (!cu_ok(cudaMemcpyAsync(I.d_pn, &hp[0], sizeof(int), cudaMemcpyHostToDevice, s), "pn H2D", err) || !cu_ok(cudaMemcpyAsync(I.d_dr, &hp[1], sizeof(int), cudaMemcpyHostToDevice, s), "d1 H2D", err))
        return false;
    for (int j = 1; j < I.K; ++j)
        if (!I.draft_step(j, err)) return false;
    gpu::pack_report(I.d_pn, I.d_pn, I.d_dr, I.d_conf, I.d_report, s);   // (keep / am slots unused here)
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 40 * sizeof(int), cudaMemcpyDeviceToHost, s), "report D2H", err) || !cu_ok(cudaStreamSynchronize(s), "spec_prime", err)) return false;
    for (int j = 0; j < I.K; ++j) drafts[j] = I.h_report[17 + j];
    return true;
}

// draft step j (1-based, j >= 1): Rsel + the token d_dr[j - 1] at position (next window start) - 1 + j -> d_dr[j]
bool Q4Mtp::Impl::draft_step_body(int j, cudaStream_t st, std::string& err) {
    gpu::scalar_sum(d_pos, d_pn, nullptr, j - 1, st);
    attn_win_set_pos_dev(as, win, d_pos, 0, 1, st);
    const std::function<void(const char*)> nosec = [](const char*) {};
    conf_dst = (need_conf || halo || r9700 || in_tree_round) ? d_conf + j : nullptr;
    tok2_dst = (in_tree_round || halo || r9700) && d_dr2 ? (d_dr2 + j) : nullptr;
    return body(1, Rsel, d_dr + (j - 1), 1, 0, nullptr, d_dr + j, nosec, err);
}

bool Q4Mtp::Impl::draft_step(int j, std::string& err) {
    auto launch = [&](cudaStream_t st) -> bool { return draft_step_body(j, st, err); };
    return run_graph(gstep[j], gstate_step[j], launch, err);
}

bool Q4Mtp::Impl::run_graph(cudaGraphExec_t& ge, int& state, const std::function<bool(cudaStream_t)>& body_fn, std::string& err) {
    if (state == 0 || !use_graphs) {   // first call: eagerly (kernel warm-up)
        const bool ok = body_fn(s);
        if (ok && use_graphs) state = 1;
        return ok;
    }
    if (state == 1) {
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "MTP graph begin", err)) return false;
        const bool bok = body_fn(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("MTP graph end: ") + cudaGetErrorString(e); return false; }
        e = cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("MTP graph instantiate: ") + cudaGetErrorString(e); return false; }
        state = 2;
    }
    return cu_ok(cudaGraphLaunch(ge, s), "MTP graph launch", err);
}

bool Q4Mtp::set_tail(int T, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::set_tail before init"; return false; }
    if (T < 0 || T > 8) { err = "--mtp-tail: 0..8"; return false; }
    if (T > 0 && I.d_Rtail == nullptr && !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_Rtail), static_cast<size_t>(8) * I.c.hcD() * sizeof(float)), "MTP tail rows", err)) return false;
    I.tail = T;
    return true;
}

// after eng.spec_launch(window of N = K + 1 tokens): the refresh window with the TRUE residuals of the kept rows (the drafter's KV; draft 1 of the next round from its last
// row), the draft steps 2..K, and the report [keep, argmax rows, drafts] -> rep[16] (host, one sync)
bool Q4Mtp::spec_enqueue_wait(const Q4Engine::SpecDev& sd, int N, int* rep, std::string& err) {
    Impl& I = *p_;
    cudaStream_t s = I.s;
    if (N < 2 || N > 16) { err = "spec: window size out of range (2..16)"; return false; }   // N = K + 1 for MTP windows; host-drafted windows (--lookup) are 2..16 wide
    auto refresh = [&](cudaStream_t st) -> bool {
        gpu::build_refresh_ids(sd.ids, sd.am, sd.keep, N, I.d_ids, st);
        attn_win_set_pos_dev(I.as, I.win, sd.p0, 0, N, st);
        const std::function<void(const char*)> nosec = [](const char*) {};
        I.conf_dst = (I.need_conf || I.halo || I.r9700) ? I.d_conf : nullptr;
        I.tok2_dst = (I.halo || I.r9700) ? I.d_dr2 : nullptr;
        if (!I.body(N, sd.R, I.d_ids, 2, 0, sd.keep, I.d_dr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, sd.p0, sd.keep, 0, st);   // the next window starts here
        return true;
    };
    // --mtp-tail T: the last T kept rows only (one drafter pass of T rows however wide the window is; the drafter's KV has gaps where earlier kept rows were not fed)
    auto refresh_tail = [&](cudaStream_t st) -> bool {
        const int HD = I.c.hcD();
        gpu::tail_prep(sd.ids, sd.am, sd.keep, sd.R, N, I.tail, HD, sd.p0, I.d_ids, I.d_Rtail, I.d_aux, st);
        attn_win_set_pos_dev(I.as, I.win, I.d_aux, 0, I.tail, st);
        const std::function<void(const char*)> nosec = [](const char*) {};
        I.conf_dst = (I.need_conf || I.halo || I.r9700) ? I.d_conf : nullptr;
        I.tok2_dst = (I.halo || I.r9700) ? I.d_dr2 : nullptr;
        if (!I.body(I.tail, I.d_Rtail, I.d_ids, 2, 0, I.d_aux + 1, I.d_dr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, sd.p0, sd.keep, 0, st);   // the next window starts here
        return true;
    };
    // Blackwell Zero-Doorbell 1-Graph MTP Round: fuse refresh + all draft steps 1..K-1 + pack_report into ONE CUDA Graph!
    if (bw::mtp_tree_on(I.device) && I.use_graphs) {
        const bool use_tail = (I.tail > 0 && N > I.tail);
        auto full_round = [&](cudaStream_t st) -> bool {
            if (!(use_tail ? refresh_tail(st) : refresh(st))) return false;
            const std::function<void(const char*)> nosec = [](const char*) {};
            for (int j = 1; j < I.K; ++j) {
                gpu::scalar_sum(I.d_pos, I.d_pn, nullptr, j - 1, st);
                attn_win_set_pos_dev(I.as, I.win, I.d_pos, 0, 1, st);
                I.conf_dst = (I.need_conf || I.halo) ? (I.d_conf + j) : nullptr;
                if (!I.body(1, I.Rsel, I.d_dr + (j - 1), 1, 0, nullptr, I.d_dr + j, nosec, err)) return false;
            }
            gpu::pack_report(sd.keep, sd.am, I.d_dr, I.d_conf, I.d_report, st);
            return true;
        };
        cudaGraphExec_t& gr = use_tail ? I.ground_t[N] : I.ground[N];
        int& gst = use_tail ? I.gstate_round_t[N] : I.gstate_round[N];
        if (!I.run_graph(gr, gst, full_round, err)) return false;
    } else if ((I.halo || (I.r9700 && r9700_mtp_graph_on(I.device))) && !profile && I.use_graphs) {
        // STRATA_HALO_Q4: fuse refresh + all K-1 draft steps + pack_report into 1 single hipGraph per window size N!
        auto round_body = [&](cudaStream_t st) -> bool {
            if (I.tail > 0 && N > I.tail) {
                if (!refresh_tail(st)) return false;
            } else {
                if (!refresh(st)) return false;
            }
            for (int j = 1; j < I.K; ++j)
                if (!I.draft_step_body(j, st, err)) return false;
            gpu::pack_report(sd.keep, sd.am, I.d_dr, I.d_conf, I.d_report, st);
            return true;
        };
        if (I.tail > 0 && N > I.tail) {
            if (!I.run_graph(I.ground_t[N], I.gstate_round_t[N], round_body, err)) return false;
        } else {
            if (!I.run_graph(I.ground[N], I.gstate_round[N], round_body, err)) return false;
        }
    } else {
        if (I.tail > 0 && N > I.tail) {
            if (!I.run_graph(I.gref_t[N], I.gstate_ref_t[N], refresh_tail, err)) return false;
        } else if (!I.run_graph(I.gref[N], I.gstate_ref[N], refresh, err)) return false;
        for (int j = 1; j < I.K; ++j)
            if (!I.draft_step(j, err)) return false;
        gpu::pack_report(sd.keep, sd.am, I.d_dr, I.d_conf, I.d_report, s);
    }
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 40 * sizeof(int), cudaMemcpyDeviceToHost, s), "report D2H", err) || !cu_ok(cudaStreamSynchronize(s), "spec round", err)) return false;
    std::memcpy(rep, I.h_report, 40 * sizeof(int));
    return true;
}

const int*   Q4Mtp::d_drafts() const     { return p_ ? p_->d_dr : nullptr; }
const int*   Q4Mtp::d_drafts_alt() const { return p_ ? p_->d_dr2 : nullptr; }
const float* Q4Mtp::d_draft_conf() const { return p_ ? p_->d_conf : nullptr; }
const int*   Q4Mtp::d_fork0_cont() const { return p_ ? p_->d_fork_cont : nullptr; }
bool         Q4Mtp::tree_ready() const   { return p_ && p_->d_Rwin != nullptr; }

bool Q4Mtp::record_tree_round_dev(const Q4Engine::SpecDev& sd, const gpu::BwTree16Dev& tr, int N, cudaStream_t st, std::string& err) {
    Impl& I = *p_;
    if (!I.arena || !I.d_Rwin || N < 2 || N > 16) { err = "MTP tree round: invalid state"; return false; }
    const cudaStream_t old_s = I.s;
    I.s = st;
    I.in_tree_round = true;
    struct TreeFlagGuard {
        Impl& impl;
        cudaStream_t saved_s;
        ~TreeFlagGuard() {
            impl.in_tree_round = false;
            impl.conf_dst = nullptr;
            impl.tok2_dst = nullptr;
            impl.s = saved_s;
        }
    } guard{I, old_s};
    const int HD = I.c.hcD();
    const int use_tail = (I.tail > 0 && N > I.tail) ? I.tail : 0;
    const int rows = use_tail > 0 ? use_tail : N;
    const int hd4 = HD >> 2;
    k_gather_tree_R_ids<<<dim3(static_cast<unsigned>((hd4 + 255) / 256), static_cast<unsigned>(rows)), 256, 0, st>>>(
        sd.R, tr.d_win_slots, tr.d_accepted_toks, tr.d_keep, sd.p0, N, use_tail, HD, I.d_Rwin, I.d_ids, I.d_aux);
    attn_win_set_pos_dev(I.as, I.win, use_tail > 0 ? I.d_aux : sd.p0, 0, rows, st);
    const std::function<void(const char*)> nosec = [](const char*) {};
    I.conf_dst = I.d_conf;
    I.tok2_dst = I.d_dr2;
    bool ok = I.body(rows, I.d_Rwin, I.d_ids, 2, 0, use_tail > 0 ? (I.d_aux + 1) : tr.d_keep, I.d_dr, nosec, err);
    if (ok) {
        const bool do_beam = I.Rsel0 && I.d_fork_cont &&
            (I.r9700 ? r9700_draft_env_sub("STRATA_R9700_Q4_MTP_BEAM", true) : mtp_tree_beam_on());
        if (do_beam) {
            cudaMemcpyAsync(I.Rsel0, I.Rsel, static_cast<size_t>(HD) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        gpu::scalar_sum(I.d_pn, sd.p0, tr.d_keep, 0, st);
        for (int j = 1; j < I.K && ok; ++j) {
            ok = I.draft_step_body(j, st, err);
        }
        // Depth-1 runner-up fork beam continuation (uses ephemeral KV slots pn, pn+1 overwritten next round -> 0 KV pollution!)
        if (ok && do_beam) {
            gpu::scalar_sum(I.d_pos, I.d_pn, nullptr, 0, st);
            attn_win_set_pos_dev(I.as, I.win, I.d_pos, 0, 1, st);
            I.conf_dst = nullptr;
            I.tok2_dst = nullptr;
            ok = I.body(1, I.Rsel0, I.d_dr2, 1, 0, nullptr, I.d_fork_cont, nosec, err);
            if (ok) {
                gpu::scalar_sum(I.d_pos, I.d_pn, nullptr, 1, st);
                attn_win_set_pos_dev(I.as, I.win, I.d_pos, 0, 1, st);
                ok = I.body(1, I.Rsel, I.d_fork_cont, 1, 0, nullptr, I.d_fork_cont + 1, nosec, err);
            }
        }
    }
    return ok;
}

// ------------------------------------------------------------------------------------------------ speculative SAMPLING helpers (shared via q4_tree_sample.hpp)
using tree_sample_detail::Dist;
using tree_sample_detail::apply_pen;
using tree_sample_detail::make_dist;

void spec_accept_sampled_host(const float* win_lg, int N, int V, const int* win, const SpecSampling& sp,
                              const std::vector<int>& seq, std::mt19937_64& rng,
                              std::vector<float>& copy, std::vector<int>& scratch, std::vector<int>& hist,
                              int& keep_out, int& next_tok_out) {
    const int nd = N - 1;
    int keep = 1, next_tok = -1;
    Dist dist;
    hist = seq;
    for (int j = 0; j < nd; ++j) {
        make_dist(win_lg + static_cast<size_t>(j) * V, V, sp, hist, copy, scratch, dist);
        const int d = win[1 + j];
        const double u = std::uniform_real_distribution<double>(0, 1)(rng);
        if (u < dist.prob_of(d)) {
            ++keep;
            hist.push_back(d);
            continue;
        }
        next_tok = dist.draw(rng, d);
        break;
    }
    if (next_tok < 0) {
        make_dist(win_lg + static_cast<size_t>(nd) * V, V, sp, hist, copy, scratch, dist);
        next_tok = dist.draw(rng);
    }
    keep_out = keep;
    next_tok_out = next_tok;
}


// ------------------------------------------------------------------------------------------------ the decoder (CLI and serve)
struct SpecDecoder::TreeState {
    Q4Engine* eng_owner = nullptr;
    gpu::BwTree16Dev tr;
    gpu::BwGpuSuffixIndex suf;
    int32_t* d_rb = nullptr;
    int32_t* h_rb = nullptr;
    bool suf_ready = false;
    bool ready = false;

    bool init(Q4Engine& eng, bool want_suf, cudaStream_t st) {
        if (ready) {
            if (want_suf && !suf_ready) suf_ready = suf.init(eng.opt.max_ctx, st);
            return true;
        }
        eng_owner = &eng;
        if (!tr.alloc() ||
            cudaMalloc(reinterpret_cast<void**>(&d_rb), 64 * sizeof(int32_t)) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void**>(&h_rb), 64 * sizeof(int32_t)) != cudaSuccess) {
            destroy();
            return false;
        }
        suf_ready = want_suf && suf.init(eng.opt.max_ctx, st);
        ready = true;
        return true;
    }

    void destroy() {
        if (eng_owner) {
            eng_owner->invalidate_tree_graphs();
            eng_owner = nullptr;
        }
        if (d_rb) { cudaFree(d_rb); d_rb = nullptr; }
        if (h_rb) { cudaFreeHost(h_rb); h_rb = nullptr; }
        suf.destroy();
        tr.destroy();
        suf_ready = false;
        ready = false;
    }

    ~TreeState() { destroy(); }
};

SpecDecoder::SpecDecoder(Q4Engine& e, Q4Mtp& m, int K) : eng_(e), mtp_(m), K_(K) {
    if (eng_.halo_mode() != 0 && halo_q4_env_sub("STRATA_HALO_Q4_PLD", false)) {
        const size_t cap = static_cast<size_t>(std::max<int>(eng_.opt.max_ctx, 8192)) + 4096;
        halo_pld_.reset(new strata::spec::SuffixDrafter(3, 64, cap));
    }
}
SpecDecoder::~SpecDecoder() = default;

void SpecDecoder::reset() {
    mtp_.reset();
    mtp_pos_ = 0;
}

void SpecDecoder::resume_at(int start) {
    // the drafter's KV pool keeps the old rows of positions < start (dense attention reads them); a gap (a few plain-decoded tokens) only costs draft quality, so nothing is cleared
    if (start == 0) reset();
    else mtp_pos_ = start;
}

bool SpecDecoder::chunk(const int* ids, int n, int done, int next_tok, std::string& err) {
    std::vector<int> nt(n);
    for (int i = 0; i + 1 < n; ++i) nt[i] = ids[i + 1];
    nt[n - 1] = next_tok;
    if (!mtp_.step(eng_.streams_dev(), nt.data(), n, done, nullptr, err)) return false;
    mtp_pos_ = done + n;
    return true;
}

bool SpecDecoder::start(const int* ids, int n, int done, int first_tok, std::string& err) {
    std::vector<int> nt(n);
    for (int i = 0; i + 1 < n; ++i) nt[i] = ids[i + 1];
    nt[n - 1] = first_tok;
    int d1 = 0;
    if (!mtp_.step(eng_.streams_dev(), nt.data(), n, done, &d1, err)) return false;
    mtp_pos_ = done + n;
    if (!mtp_.spec_init(K_, err)) return false;
    return mtp_.spec_prime(eng_.pos(), d1, dr_, err);
}

void SpecDecoder::set_lookup(const LookupCfg& cfg, size_t capacity) {
    lk_ = cfg;
    lk_.max_t = std::min(16, std::max(2, lk_.max_t));
    hd_.reset(lk_.enabled() ? new HostDrafter(lk_, capacity) : nullptr);
}

// every window size once: the first window of a size runs eagerly (kernel warm-up), the second captures the graphs, the third launches them
bool SpecDecoder::warm(std::string& err) {
    if (!hd_) return true;
    if (!mtp_.spec_init(K_, err)) return false;
    for (int pass = 0; pass < 3; ++pass) {
        eng_.reset();
        mtp_.reset();
        int rep[40];
        std::vector<int> tmp(16);
        for (int i = 0; i < 16; ++i) tmp[i] = 1000 + 37 * i;
        // a 2-token prefill gives the windows a context; the drafter has no rows (only its warm-up matters)
        int am0 = -1;
        if (!eng_.forward(tmp.data(), 2, 1, nullptr, err, &am0)) return false;
        for (int n = 2; n <= lk_.max_t; ++n) {
            if (!eng_.window_ok(n)) continue;
            if (!eng_.spec_launch(tmp.data(), n, err)) return false;
            if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), n, rep, err)) return false;
            eng_.spec_finish(std::max(1, std::min(rep[0], n)));
        }
    }
    eng_.reset();
    mtp_.reset();
    mtp_pos_ = 0;
    return true;
}

bool SpecDecoder::decode(std::vector<int>& seq, int& made, int limit, const SpecSampling& sp, std::mt19937_64& rng, const std::function<bool(int)>& emit,
                         const std::function<bool()>& cancelled, SpecStats* st, DecodeEnd& end, std::string& err) {
    using clk = std::chrono::steady_clock;
    const int K = K_, V = eng_.vocab();
    const bool sampled = force_host || sp.temperature > 0.0f || sp.has_penalty();
    end = DecodeEnd::Done;
    const bool use_graph = eng_.window_ok(K + 1);
    const bool use_eager = !use_graph && gpu::rdna23_mtp_on(eng_.opt.device) && eng_.eager_spec_ok(K + 1);
    if (!use_graph && !use_eager) { end = DecodeEnd::NeedPlain; return true; }
    const bool host_src = hd_ != nullptr;
    mtp_.set_need_conf(lk_.mtp_tau > 0.0f);
    // Hybrid Tree16 MTP + Confidence Forks + 6-gram GPU SuffixIndex + Adaptive Budget Controller
    // Unlocked on:
    //   - R9700 HIP (STRATA_R9700_Q4=1, greedy)
    //   - Opt-in CUDA sm_70+ (Volta V100 / Turing / Ampere RTX 3090 / Ada / Hopper / Blackwell) via --tree / STRATA_Q4_TREE,
    //     supporting BOTH 100% bit-exact greedy AND mathematically lossless multi-child stochastic sampling (temp > 0 / penalties)!
    const bool r9700_tree = r9700_mtp_tree_on(eng_.opt.device);
    const int optin_tree_n = mtp_tree_effective_width(eng_.opt.device, tree_max_n_);
    const bool cuda_optin_tree = optin_tree_n >= 2;
    const int min_tree_check = cuda_optin_tree ? std::min(optin_tree_n, 8) : 8;
    const bool use_tree_path = !host_src && use_graph && mtp_.tree_ready() &&
                               ((r9700_tree && !sampled && eng_.window_ok(8)) ||
                                (cuda_optin_tree && eng_.window_ok(min_tree_check)));
    if (use_tree_path) {
        cudaStream_t st_s = eng_.stream();
        const int cap_n = cuda_optin_tree ? optin_tree_n : 16;
        int max_tree_n = std::min(cap_n, eng_.opt.logits_rows);
        while (max_tree_n > 2 && !eng_.window_ok(max_tree_n)) --max_tree_n;
        const bool want_suf = cuda_optin_tree ? mtp_tree_suffix_on() : r9700_suffix_on(eng_.opt.device);
        if (!tree_st_) tree_st_.reset(new TreeState());
        if (max_tree_n >= 2 && tree_st_->init(eng_, want_suf, st_s)) {
            gpu::BwTree16Dev& tr = tree_st_->tr;
            gpu::BwGpuSuffixIndex& suf = tree_st_->suf;
            int32_t* d_rb = tree_st_->d_rb;
            int32_t* h_rb = tree_st_->h_rb;
            const bool suf_ok = want_suf && tree_st_->suf_ready;
            if (suf_ok) {
                suf.reset(st_s);
                suf.ingest_host(seq.data(), static_cast<int>(seq.size()), st_s);
                suf.propose_dev_dyn(15, st_s);
            }
            const bool adapt_on = cuda_optin_tree ? (mtp_tree_adapt_on() && max_tree_n >= 8) : r9700_adapt_n_on(eng_.opt.device);
            R9700AdaptiveBudget adapt;
            adapt.reset(max_tree_n);

            int cur_N = std::min(max_tree_n, std::max(K + 1, adapt_on ? std::min(max_tree_n, 12) : max_tree_n));
            while (cur_N > 2 && !eng_.window_ok(cur_N)) --cur_N;
            int32_t anchor0 = seq.back();
            cudaMemcpyAsync(tr.d_next_anchor, &anchor0, sizeof(int32_t), cudaMemcpyHostToDevice, st_s);
            gpu::bw_tree16_build_mtp_hybrid_dev(
                tr, cur_N, tr.d_next_anchor,
                mtp_.d_drafts(), mtp_.d_draft_conf(), mtp_.d_drafts_alt(), K,
                suf_ok ? suf.d_out_toks : nullptr, suf_ok ? suf.d_out_len : nullptr, suf_ok ? suf.d_out_ctx_len : nullptr, st_s,
                mtp_.d_fork0_cont());
            int32_t h_ids[16] = {}, h_par[16] = {};
            cudaMemcpyAsync(h_ids, tr.d_tokens, static_cast<size_t>(cur_N) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_s);
            cudaMemcpyAsync(h_par, tr.d_parent, static_cast<size_t>(cur_N) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_s);
            if (cudaStreamSynchronize(st_s) != cudaSuccess) { err = "MTP tree init sync failed"; return false; }

            std::vector<float> win_lg_tree, copy_tree;
            std::vector<int> scratch_tree, hist_tree;
            if (sampled) win_lg_tree.resize(static_cast<size_t>(max_tree_n) * static_cast<size_t>(V));

            const int mtp_margin = std::max(K - 1, 2);
            int built_N = cur_N;
            while (made < limit) {
                if (cancelled && cancelled()) { end = DecodeEnd::Cancel; return true; }
                const int room = std::min<int>(std::min<int>(max_tree_n, limit - made), eng_.opt.max_ctx - eng_.pos() - mtp_margin);
                if (room < 2 || !eng_.window_ok(std::min(cur_N, room))) { end = DecodeEnd::NeedPlain; return true; }
                int run_N = std::min(cur_N, room);
                while (run_N > 2 && !eng_.window_ok(run_N)) --run_N;
                if (run_N != built_N) {
                    gpu::bw_tree16_build_mtp_hybrid_dev(
                        tr, run_N, tr.d_next_anchor,
                        mtp_.d_drafts(), mtp_.d_draft_conf(), mtp_.d_drafts_alt(), K,
                        suf_ok ? suf.d_out_toks : nullptr, suf_ok ? suf.d_out_len : nullptr, suf_ok ? suf.d_out_ctx_len : nullptr, st_s,
                        mtp_.d_fork0_cont());
                    cudaMemcpyAsync(h_ids, tr.d_tokens, static_cast<size_t>(run_N) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_s);
                    cudaMemcpyAsync(h_par, tr.d_parent, static_cast<size_t>(run_N) * sizeof(int32_t), cudaMemcpyDeviceToHost, st_s);
                    if (cudaStreamSynchronize(st_s) != cudaSuccess) { err = "MTP tree resize sync failed"; return false; }
                    built_N = run_N;
                }
                const auto t0 = clk::now();
                auto post_commit = [&](cudaStream_t cs, std::string& perr) -> bool {
                    if (suf_ok) {
                        suf.ingest_dev_keep(tr.d_accepted_toks, tr.d_keep, run_N, cs);
                        suf.propose_dev_dyn(15, cs);
                    }
                    if (!mtp_.record_tree_round_dev(eng_.spec_dev(), tr, run_N, cs, perr)) return false;
                    gpu::bw_tree16_build_mtp_hybrid_dev(
                        tr, run_N, tr.d_next_anchor,
                        mtp_.d_drafts(), mtp_.d_draft_conf(), mtp_.d_drafts_alt(), K,
                        suf_ok ? suf.d_out_toks : nullptr, suf_ok ? suf.d_out_len : nullptr, suf_ok ? suf.d_out_ctx_len : nullptr, cs,
                        mtp_.d_fork0_cont());
                    k_mtp_tree_pack_rb<<<1, 64, 0, cs>>>(
                        tr.d_keep, tr.d_next_anchor, tr.d_accepted_toks, tr.d_tokens, tr.d_parent,
                        suf_ok ? suf.d_out_len : nullptr, suf_ok ? suf.d_out_ctx_len : nullptr,
                        mtp_.d_draft_conf(), K, d_rb);
                    return true;
                };
                int keep = 1;
                int32_t h_slots_samp[16] = {};
                int32_t h_acc_samp[16] = {};
                const int32_t* acc = nullptr;
                if (!sampled) {
                    if (!eng_.spec_launch_tree(tr, run_N, eng_.has_ple() ? h_ids : nullptr, eng_.has_ple() ? h_par : nullptr, post_commit, err, 2, false)) {
                        return false;
                    }
                    if (cudaMemcpyAsync(h_rb, d_rb, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_s) != cudaSuccess ||
                        cudaStreamSynchronize(st_s) != cudaSuccess) {
                        err = "MTP tree round D2H failed";
                        return false;
                    }
                    keep = std::max(1, std::min(run_N, static_cast<int>(h_rb[0])));
                    acc = h_rb + 2;
                } else {
                    if (!eng_.spec_launch_tree(tr, run_N, eng_.has_ple() ? h_ids : nullptr, eng_.has_ple() ? h_par : nullptr, nullptr, err, 3, true)) {
                        return false;
                    }
                    if (!eng_.spec_logits(win_lg_tree.data(), run_N, err)) return false;
                    spec_accept_tree_sampled_host(win_lg_tree.data(), run_N, V, h_ids, h_par, sp, seq, rng,
                                                  copy_tree, scratch_tree, hist_tree, keep, h_slots_samp, h_acc_samp);
                    keep = std::max(1, std::min(run_N, keep));
                    if (!eng_.spec_commit_tree(tr, run_N, keep, h_slots_samp, h_acc_samp, post_commit, err, 3)) {
                        return false;
                    }
                    if (cudaMemcpyAsync(h_rb, d_rb, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost, st_s) != cudaSuccess ||
                        cudaStreamSynchronize(st_s) != cudaSuccess) {
                        err = "MTP sampled tree round D2H failed";
                        return false;
                    }
                    acc = h_acc_samp;
                }
                int32_t fed[16];
                q4_tree_fed_tokens(seq.back(), acc, keep, fed);
                eng_.spec_tree_finish(keep, fed);
                mtp_pos_ = eng_.pos();
                for (int i = 0; i < run_N; ++i) { h_ids[i] = h_rb[18 + i]; h_par[i] = h_rb[34 + i]; }
                built_N = run_N;

                const double round_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
                if (adapt_on) {
                    adapt.observe(run_N, keep, round_ms);
                    float avg_conf = 0.5f;
                    std::memcpy(&avg_conf, &h_rb[52], 4);
                    const int next_room = std::min<int>(std::min<int>(max_tree_n, limit - made - keep), eng_.opt.max_ctx - eng_.pos() - mtp_margin);
                    cur_N = adapt.choose_n(eng_.pos(), std::max(2, next_room), h_rb[50], h_rb[51], false, avg_conf);
                }
                if (st) {
                    ++st->rounds;
                    st->verify_ms += round_ms;
                    st->tokens += keep;
                    st->width_sum += run_N;
                    st->src_rounds[kSrcMtp]++;
                    st->src_drafted[kSrcMtp] += run_N - 1;
                    st->src_accepted[kSrcMtp] += keep - 1;
                    const int lim_t = std::min<int>(std::min<int>(keep - 1, run_N - 2), 7);
                    for (int j = 0; j <= lim_t; ++j) st->tried[j]++;
                    const int lim_a = std::min<int>(keep - 1, 8);
                    for (int j = 0; j < lim_a; ++j) st->accepted[j]++;
                }
                for (int i = 0; i < keep; ++i) seq.push_back(acc[i]);
                bool stop = false;
                for (int i = 0; i < keep; ++i) {
                    if (!stop && made < limit) {
                        ++made;
                        if (!emit(acc[i])) stop = true;
                    }
                }
                if (stop) { end = DecodeEnd::Stopped; return true; }
            }
            return true;
        }
    }

    // Blackwell Stage 9: enable BwGpuSuffixIndex for MTP + Suffix hybrid m=12..16 windows when m16n8k32 verify TC is active!
    const bool gpu_suf_on = !host_src && !sampled && bw::tree16_on(eng_.opt.device) && bw::win_tc_on(eng_.opt.device) && eng_.window_ok(12);
    gpu::BwGpuSuffixIndex gpu_suf;
    if (gpu_suf_on && gpu_suf.init(eng_.opt.max_ctx, eng_.stream())) {
        gpu_suf.ingest_host(seq.data(), static_cast<int>(seq.size()), eng_.stream());
    }
    const bool halo_pld_on = !host_src && halo_pld_ != nullptr;
    const bool dyn_k_on = !host_src && lk_.mtp_tau <= 0.0f && specmoeoff::dyn_draft_k_on() &&
                          (eng_.host_experts() > 0 || std::getenv("STRATA_Q4_DYN_DRAFT_K") != nullptr) && K >= 2;
    specmoeoff::DynDraftKController dyn_k(/*is_block_drafter=*/false);
    if (dyn_k_on) dyn_k.reset(K);
    const int maxN = host_src ? std::max(K + 1, lk_.max_t) : ((gpu_suf.d_ring || halo_pld_ != nullptr) ? std::max(K + 1, 16) : K + 1);
    static const bool gpu_sample_on = strata::core::q4_arch_flag("STRATA_Q4_SPEC_GPU");
    const bool use_gpu_sample = use_graph && sampled && !force_host && gpu_sample_on && maxN <= gpu::SpecGpuSamplerWs::kMaxN;
    int win[16], rep[40];
    std::vector<float> win_lg, copy;
    std::vector<int> scratch, hist;
    std::vector<gpu::SpecPenEntry> pen_host;
    gpu::SpecGpuSamplerWs gpu_ws;
    struct WsGuard { gpu::SpecGpuSamplerWs& w; ~WsGuard() { w.release(); } } ws_guard{gpu_ws};
    if (sampled && !use_gpu_sample) win_lg.resize(static_cast<size_t>(maxN) * V);
    Dist dist;
    if (host_src) hd_->rebuild(seq);
    auto win_cap_ok = [&](int wn) { return use_graph ? eng_.window_ok(wn) : eng_.eager_spec_ok(wn); };
    if (halo_pld_on) {
        halo_pld_->reset();
        if (!seq.empty()) halo_pld_->append(reinterpret_cast<const int32_t*>(seq.data()), seq.size());
    }
    while (made < limit) {
        if (cancelled && cancelled()) { gpu_suf.destroy(); end = DecodeEnd::Cancel; return true; }
        if (eng_.pos() + K + 1 > eng_.opt.max_ctx || limit - made < K + 1) { gpu_suf.destroy(); end = DecodeEnd::NeedPlain; return true; }   // no room, or a window could produce tokens beyond the limit (they would be fed for nothing)
        const auto t0 = clk::now();
        win[0] = seq.back();   // the pending token: emitted and counted, not yet fed
        int N = K + 1, src = kSrcMtp;
        const int room = std::min<int>(std::min<int>(maxN, limit - made), eng_.opt.max_ctx - eng_.pos());   // the widest window that cannot overrun the token limit or the context
        if (host_src) {
            hd_->sync(seq);
            int tmp[16], match = 0, s2 = kSrcMtp;
            const int nd = room >= 2 ? hd_->propose(room - 1, tmp, &s2, &match) : 0;
            if (nd >= 1 && (nd >= 2 || !lk_.prefer_mtp_first) && win_cap_ok(nd + 1)) {
                N = nd + 1;
                src = s2;
                for (int j = 0; j < nd; ++j) win[1 + j] = tmp[j];
            }
        } else if (gpu_suf.d_ring) {
            const int room = std::min(std::min(maxN, limit - made), eng_.opt.max_ctx - eng_.pos());
            int32_t tmp[16];
            const int nd = room >= 3 ? gpu_suf.propose_host(std::min(room - 1, 15), tmp, eng_.stream()) : 0;
            if (nd >= std::max(2, K) && eng_.window_ok(nd + 1)) {
                N = nd + 1;
                src = kSrcLookup;
                for (int j = 0; j < nd; ++j) win[1 + j] = tmp[j];
            }
        } else if (halo_pld_on) {
            const size_t have = halo_pld_->size();
            if (seq.size() < have) {
                halo_pld_->reset();
                if (!seq.empty()) halo_pld_->append(reinterpret_cast<const int32_t*>(seq.data()), seq.size());
            } else if (seq.size() > have) {
                halo_pld_->append(reinterpret_cast<const int32_t*>(seq.data()) + have, seq.size() - have);
            }
            int32_t ptmp[16];
            const int nd_pld = room >= 2 ? halo_pld_->propose(std::min<int>(15, room - 1), ptmp) : 0;
            if (nd_pld >= std::max<int>(3, K) && eng_.window_ok(nd_pld + 1)) {
                N = nd_pld + 1;
                src = kSrcLookup;
                for (int j = 0; j < nd_pld; ++j) win[1 + j] = ptmp[j];
            }
        }
        int mtp_used = 0;
        if (src == kSrcMtp) {
            int use = K;
            if (lk_.mtp_tau > 0.0f) {   // --mtp-conf: only the drafts the draft head is sure enough about (the product of its top-1 probabilities)
                float cum = 1.0f;
                use = 0;
                while (use < K && cum * dconf_[use] >= lk_.mtp_tau) cum *= dconf_[use++];
                use = std::max<int>(1, use);
                N = use + 1;
            } else if (dyn_k_on) {
                const int k_cap = std::min<int>(K, std::max<int>(2, room - 1));
                int k_pick = dyn_k.choose_k(eng_.pos(), k_cap);
                while (k_pick > 2 && !win_cap_ok(k_pick + 1)) --k_pick;
                use = std::min<int>(k_pick, k_cap);
                N = use + 1;
            }
            for (int j = 0; j < use; ++j) win[1 + j] = dr_[j];
            mtp_used = use;
            if (halo_pld_on && room - 1 > use) {
                // STRATA_HALO_Q4: 4-node PLD suffix graft onto the end of the MTP draft chain (0 ms GPU draft cost, lossless N <= 16 verify)
                int32_t graft[8];
                const int max_g = std::min<int>(4, room - 1 - use);
                const int ng = max_g > 0 ? halo_pld_->propose_after(reinterpret_cast<const int32_t*>(dr_), use, max_g, graft) : 0;
                if (ng > 0 && eng_.window_ok(use + ng + 1)) {
                    for (int j = 0; j < ng; ++j) win[1 + use + j] = graft[j];
                    N = use + ng + 1;
                }
            }
        }
        // SpecMoEOff++ (STRATA_Q4_PLE_SPEC_BATCH=1): all k+1 candidate tokens [t_0..t_k] are known right now!
        // Kick off ONE batched NVMe Direct-IO prefetch for Layer-2 PLE BEFORE Layer 0 starts!
        if (specmoeoff::ple_spec_batch_on()) eng_.ple_spec_prefetch(win, N);
        const int nd = N - 1;
        int keep = 1, next_tok = -1;
        if (use_graph) {
            if (!sampled) {
                if (!eng_.spec_launch(win, N, err)) return false;
                if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N, rep, err)) return false;
                keep = rep[0];
                if (keep < 1 || keep > N) { err = "spec: bad accepted count " + std::to_string(keep); return false; }
                next_tok = rep[keep];   // the target's token of window row keep - 1
                if (st && src == kSrcMtp) {
                    const int lim_t = std::min<int>(std::min<int>(keep - 1, mtp_used - 1), 7);
                    for (int j = 0; j <= lim_t; ++j) st->tried[j]++;
                    const int lim_a = std::min<int>(std::min<int>(keep - 1, mtp_used), 8);
                    for (int j = 0; j < lim_a; ++j) st->accepted[j]++;
                }
            } else if (use_gpu_sample) {
                double u_rand[32] = {};
                std::uniform_real_distribution<double> udist(0.0, 1.0);
                for (int j = 0; j < nd; ++j) u_rand[j] = udist(rng);
                for (int j = 0; j <= nd; ++j) u_rand[gpu::SpecGpuSamplerWs::kMaxN + j] = udist(rng);
                if (!eng_.spec_launch(win, N, err, true)) return false;
                if (!gpu::spec_sample_window_gpu(gpu_ws, eng_.logits_dev(), V, N, win,
                                                 sp.temperature, sp.top_k, sp.top_p, sp.min_p,
                                                 sp.has_penalty(), sp.pen_repeat, sp.pen_freq, sp.pen_present, sp.pen_last_n, sp.pen_from,
                                                 seq, scratch, pen_host, u_rand, eng_.keep_dev(), eng_.argmax_dev(), eng_.stream())) {
                    err = "spec_sample_window_gpu failed";
                    return false;
                }
                if (!eng_.spec_commit_dev(err)) return false;
                if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N, rep, err)) return false;
                keep = rep[0];
                if (keep < 1 || keep > N) { err = "spec: bad accepted count " + std::to_string(keep); return false; }
                next_tok = rep[keep];
                if (st && src == kSrcMtp) {
                    const int lim_t = std::min<int>(std::min<int>(keep - 1, mtp_used - 1), 7);
                    for (int j = 0; j <= lim_t; ++j) st->tried[j]++;
                    const int lim_a = std::min<int>(std::min<int>(keep - 1, mtp_used), 8);
                    for (int j = 0; j < lim_a; ++j) st->accepted[j]++;
                }
            } else {
                if (!eng_.spec_launch(win, N, err, true)) return false;
                if (!eng_.spec_logits(win_lg.data(), N, err)) return false;
                // lossless acceptance of the greedy drafts (point-mass proposals): draft d at row j is kept with probability p_j(d); a rejection draws from p_j without d; all kept: a bonus from the last row
                hist = seq;   // penalties see the tokens up to the row's input
                for (int j = 0; j < nd; ++j) {
                    make_dist(win_lg.data() + static_cast<size_t>(j) * V, V, sp, hist, copy, scratch, dist);
                    const int d = win[1 + j];
                    if (st && src == kSrcMtp) st->tried[j]++;
                    const double u = std::uniform_real_distribution<double>(0, 1)(rng);
                    if (u < dist.prob_of(d)) {
                        if (st && src == kSrcMtp) st->accepted[j]++;
                        ++keep;
                        hist.push_back(d);
                        continue;
                    }
                    next_tok = dist.draw(rng, d);
                    break;
                }
                if (next_tok < 0) {
                    make_dist(win_lg.data() + static_cast<size_t>(nd) * V, V, sp, hist, copy, scratch, dist);
                    next_tok = dist.draw(rng);
                }
                if (!eng_.spec_commit_keep(keep, next_tok, err)) return false;
                if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N, rep, err)) return false;
            }
            eng_.spec_finish(keep);
            mtp_pos_ = eng_.pos();
            for (int j = 0; j < K; ++j) { dr_[j] = rep[17 + j]; std::memcpy(&dconf_[j], &rep[25 + j], sizeof(float)); }
        } else {
            const int pos0 = eng_.pos();
            int am[16];
            if (!sampled) {
                if (!eng_.forward_spec(win, N, am, err)) return false;
                int a = 0;
                while (a < nd && am[a] == win[1 + a]) ++a;
                keep = a + 1;
                next_tok = am[a];
                if (st && src == kSrcMtp) {
                    for (int j = 0; j <= std::min(keep - 1, nd - 1); ++j) st->tried[j]++;
                    for (int j = 0; j < keep - 1; ++j) st->accepted[j]++;
                }
            } else {
                if (!eng_.forward_spec_logits(win, N, &win_lg, am, err)) return false;
                hist = seq;
                for (int j = 0; j < nd; ++j) {
                    make_dist(win_lg.data() + static_cast<size_t>(j) * V, V, sp, hist, copy, scratch, dist);
                    const int d = win[1 + j];
                    if (st && src == kSrcMtp) st->tried[j]++;
                    const double u = std::uniform_real_distribution<double>(0, 1)(rng);
                    if (u < dist.prob_of(d)) {
                        if (st && src == kSrcMtp) st->accepted[j]++;
                        ++keep;
                        hist.push_back(d);
                        continue;
                    }
                    next_tok = dist.draw(rng, d);
                    break;
                }
                if (next_tok < 0) {
                    make_dist(win_lg.data() + static_cast<size_t>(nd) * V, V, sp, hist, copy, scratch, dist);
                    next_tok = dist.draw(rng);
                }
            }
            if (!eng_.spec_commit(keep, err)) return false;
            if (made + keep < limit) {
                int nt[16], d1 = 0;
                for (int i = 0; i + 1 < keep; ++i) nt[i] = win[1 + i];
                nt[keep - 1] = next_tok;
                if (!mtp_.step(eng_.streams_dev(), nt, keep, pos0, &d1, err)) return false;
                mtp_pos_ = eng_.pos();
                dr_[0] = d1;
                if (K > 1 && !mtp_.spec_prime(eng_.pos(), d1, dr_, err)) return false;
                for (int j = 0; j < K; ++j) dconf_[j] = 1.0f;
            } else {
                mtp_pos_ = eng_.pos();
            }
        }
        const double round_ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        if (dyn_k_on && src == kSrcMtp) {
            dyn_k.observe(mtp_used, keep, 0.0, round_ms, eng_.pos());
        }
        if (st) {
            ++st->rounds;
            st->verify_ms += round_ms;
            st->tokens += keep;
            st->width_sum += N;
            st->src_rounds[src]++;
            st->src_drafted[src] += nd;
            st->src_accepted[src] += keep - 1;
            if (src != kSrcMtp) { st->ext_rounds++; st->ext_drafted += nd; st->ext_accepted += keep - 1; }
        }
        // the tokens of this round: the kept drafts, then the new pending one.  All of them are fed / pending in the engine (so they go to seq), emission stops at the limit or when emit says so.
        int produced[17], np = 0;
        for (int j = 0; j < keep - 1; ++j) produced[np++] = win[1 + j];
        produced[np++] = next_tok;
        for (int i = 0; i < np; ++i) seq.push_back(produced[i]);
        if (gpu_suf.d_ring && np > 0) gpu_suf.ingest_host(produced, np, eng_.stream());
        bool stop = false;
        for (int i = 0; i < np; ++i)
            if (!stop && made < limit) {
                ++made;
                if (!emit(produced[i])) stop = true;
            }
        if (stop) { gpu_suf.destroy(); end = DecodeEnd::Stopped; return true; }
    }
    gpu_suf.destroy();
    return true;
}

// ------------------------------------------------------------------------------------------------ CLI loops
bool spec_generate_greedy(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, std::vector<int>& out, SpecStats& st, std::string& err, bool graphs, int tree_max_n) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    // K up to 8 with the NVIDIA MTP tree (owner/gpu-rtxpro6000), opt-in CUDA tree (--tree / STRATA_Q4_TREE), STRATA_RDNA23 MTP (owner/gpu-rdna23), Halo, or STRATA_Q4_DYN_DRAFT_K; 3 otherwise, as before
    const int max_k = (bw::mtp_tree_on(eng.opt.device) || mtp_tree_optin_on(eng.opt.device, tree_max_n) || gpu::rdna23_mtp_on(eng.opt.device) || eng.halo_mode() != 0 || r9700_draft_on(eng.opt.device) || specmoeoff::dyn_draft_k_on() || specmoeoff::specmoeoff_on()) ? 8 : 3;
    if (P < 1 || K < 1 || K > max_k) { err = "spec: P >= 1 and 1 <= K <= " + std::to_string(max_k); return false; }
    // Blackwell adaptive confidence-gated MTP boost: when user didn't force --spec 1, expand K -> 4
    // with cumulative confidence threshold tau=0.25 (stops early on hard tokens, hits 4-5 tok/rd on confident spans;
    // 100% greedy bit-identical in EXACT=1 & FAST; kill switch STRATA_BW_Q4_FIXED_SPEC=1).
    bool adaptive_boost = false;
    int eff_K = K;
    if (bw::spec_boost_on(eng.opt.device) && graphs && K >= 2 && K < 4 && eng.window_ok(5)) {
        eff_K = 4;
        adaptive_boost = true;
    } else if (specmoeoff::dyn_draft_k_on() && (eng.host_experts() > 0 || std::getenv("STRATA_Q4_DYN_DRAFT_K") != nullptr) && graphs && K >= 2 && K < 6 && eng.window_ok(7)) {
        eff_K = 6;
    }
    st = SpecStats();
    st.K = eff_K;
    out.clear();
    eng.reset();
    mtp.reset();
    const int maxt = eng.opt.max_tokens;
    int cur = -1, d[8] = {0, 0, 0, 0, 0, 0, 0, 0}, am[16];
    // eff_K: the NVIDIA boost above (bw::spec_boost_on); K_eff: that, or the STRATA_RDNA23 depth (never both: CUDA vs HIP cards)
    const bool rdna23_mtp = gpu::rdna23_mtp_on(eng.opt.device);
    int K_eff = eff_K;
    if (rdna23_mtp) {
        if (const char* sk = std::getenv("STRATA_RDNA23_SPEC_K"); sk && sk[0]) K_eff = std::min(8, std::max(1, std::atoi(sk)));
        else if (K_eff == 2 && eng.host_experts() > 0) K_eff = 3;
    }
    if ((graphs && eng.window_ok(K_eff + 1)) || (rdna23_mtp && eng.eager_spec_ok(K_eff + 1))) {
        SpecDecoder dec(eng, mtp, K_eff);
        dec.set_tree_width(tree_max_n);
        if (adaptive_boost) {
            LookupCfg lc;
            lc.mtp_tau = 0.25f;
            lc.max_t = eff_K + 1;
            dec.set_lookup(lc, 16);
        }
        if (rdna23_mtp) {
            const char* lk = std::getenv("STRATA_RDNA23_LOOKUP");
            if (!(lk && lk[0] == '0')) {
                LookupCfg lcfg;
                lcfg.min_match = (lk && lk[0]) ? std::max(1, std::atoi(lk)) : 3;
                lcfg.max_t = 9;
                lcfg.warm = false;
                dec.set_lookup(lcfg, static_cast<size_t>(eng.opt.max_ctx) + 4096);
            }
        }
        for (int done = 0; done < P;) {
            const int n = std::min(maxt, P - done);
            const bool last = done + n == P;
            if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
            if (last) {
                cur = am[0];
                if (!dec.start(prompt + done, n, done, cur, err)) return false;
            } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
                return false;
            }
            done += n;
        }
        const auto t_start = clk::now();
        std::vector<int> seq(prompt, prompt + P);
        seq.push_back(cur);
        out.push_back(cur);
        int made = 1;
        std::mt19937_64 rng(1);
        SpecDecoder::DecodeEnd end;
        if (!dec.decode(seq, made, gen, SpecSampling(), rng, [&](int t) { out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
        while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {   // the last tokens one at a time
            int nxt = -1;
            if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
            if (!eng.forward(&seq.back(), 1, 1, nullptr, err, &nxt)) return false;
            seq.push_back(nxt);
            out.push_back(nxt);
            ++made;
        }
        st.emitted = static_cast<long>(out.size());
        st.total_ms = ms(t_start, clk::now());
        return true;
    }
    // eager cycle (forward_spec / spec_commit, the drafter steps on the host): the reference for the graph one
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
        std::vector<int> nt(n);
        for (int i = 0; i + 1 < n; ++i) nt[i] = prompt[done + i + 1];
        nt[n - 1] = last ? am[0] : prompt[done + n];
        if (last) cur = am[0];
        if (!mtp.step(eng.streams_dev(), nt.data(), n, done, last ? &d[0] : nullptr, err)) return false;
        done += n;
    }
    const auto t_start = clk::now();
    int win[16];
    while (static_cast<int>(out.size()) < gen) {
        out.push_back(cur);
        if (static_cast<int>(out.size()) >= gen) break;
        const int q = eng.pos() - 1;   // the last fed position; d[0] was drafted from (R_q, cur)
        if (eng.pos() + K + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
        const auto t0 = clk::now();
        for (int j = 1; j < K; ++j)
            if (!mtp.step(mtp.last_stream(), &d[j - 1], 1, q + j, &d[j], err)) return false;
        const auto t1 = clk::now();
        win[0] = cur;
        for (int j = 0; j < K; ++j) win[1 + j] = d[j];
        if (!eng.forward_spec(win, K + 1, am, err)) return false;
        const auto t2 = clk::now();
        int a = 0;
        while (a < K && am[a] == d[a]) ++a;
        for (int j = 0; j <= std::min(a, K - 1); ++j) st.tried[j]++;
        for (int j = 0; j < a; ++j) st.accepted[j]++;
        const int n_keep = a + 1;
        if (!eng.spec_commit(n_keep, err)) return false;
        for (int j = 0; j < a && static_cast<int>(out.size()) < gen; ++j) out.push_back(d[j]);
        cur = am[a];
        ++st.rounds;
        if (static_cast<int>(out.size()) >= gen) { st.verify_ms += ms(t1, t2); st.mtp_ms += ms(t0, t1); break; }
        // refresh the drafter's KV with the TRUE residuals of the kept rows and draft step 1 of the next round from the last of them
        int nt[16];
        for (int i = 0; i + 1 < n_keep; ++i) nt[i] = win[i + 1];
        nt[n_keep - 1] = cur;
        if (!mtp.step(eng.streams_dev(), nt, n_keep, q + 1, &d[0], err)) return false;
        const auto t3 = clk::now();
        st.mtp_ms += ms(t0, t1) + ms(t2, t3);
        st.verify_ms += ms(t1, t2);
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

bool spec_generate_sampled(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, const SpecSampling& sp, std::vector<int>& out, SpecStats& st, std::string& err, bool force_host, int tree_max_n) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const int max_k = (bw::mtp_tree_on(eng.opt.device) || mtp_tree_optin_on(eng.opt.device, tree_max_n) || gpu::rdna23_mtp_on(eng.opt.device) || eng.halo_mode() != 0 || r9700_draft_on(eng.opt.device)) ? 8 : 3;
    if (P < 1 || K < 1 || K > max_k) { err = "spec: P >= 1 and 1 <= K <= " + std::to_string(max_k); return false; }
    if (!eng.window_ok(K + 1) && !(gpu::rdna23_mtp_on(eng.opt.device) && eng.eager_spec_ok(K + 1))) { err = "spec sampling needs the window graphs"; return false; }
    st = SpecStats();
    st.K = K;
    out.clear();
    eng.reset();
    mtp.reset();
    const int V = eng.vocab();
    std::mt19937_64 rng(sp.seed ? sp.seed : std::random_device{}());
    std::vector<int> seq(prompt, prompt + P), scratch;
    std::vector<float> lg, copy;
    const int maxt = eng.opt.max_tokens;
    SpecDecoder dec(eng, mtp, K);
    dec.force_host = force_host;
    dec.set_tree_width(tree_max_n);
    int cur = -1;
    Dist dist;
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) return false;
        if (last) {
            make_dist(lg.data(), V, sp, seq, copy, scratch, dist);
            cur = dist.draw(rng);
            if (!dec.start(prompt + done, n, done, cur, err)) return false;
        } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
            return false;
        }
        done += n;
    }
    const auto t_start = clk::now();
    seq.push_back(cur);
    out.push_back(cur);
    int made = 1;
    SpecDecoder::DecodeEnd end;
    if (!dec.decode(seq, made, gen, sp, rng, [&](int t) { out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
    while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {   // the last tokens one at a time
        if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
        if (!eng.forward(&seq.back(), 1, 1, &lg, err)) return false;
        make_dist(lg.data(), V, sp, seq, copy, scratch, dist);
        const int nxt = dist.draw(rng);
        seq.push_back(nxt);
        out.push_back(nxt);
        ++made;
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

}  // namespace strata::q4lite
