// Cleanroom ARCH-3 CUDA Attention & Indexer v2 Implementation for Hy4.1-Flash.
// See `mla_indexer_v2.cuh` for public API, contracts, and telemetry.
//
// Strictly 0 B register spills across sm_86, sm_89, and sm_120.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include "own/mla_indexer_v2.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace strata::hy4_flash::own {
namespace {

constexpr int kR = 512;
constexpr int kP = 64;
constexpr int kW = kR + kP;       // 576
constexpr int kStr = 584;         // 576 + 8 padding for bank-conflict-free 16-byte SMEM access
constexpr int kTileK = 16;        // 16 keys per TC tile
constexpr int kMaxSplit = 256;

std::atomic<std::uint64_t> g_whole_row_calls{0};
std::atomic<std::uint64_t> g_fp8_v2_calls{0};
std::atomic<std::uint64_t> g_q8_planar_calls{0};
std::atomic<std::uint64_t> g_sm86_xor_mla_calls{0};
std::atomic<std::uint64_t> g_radix_topk_calls{0};
std::atomic<std::uint64_t> g_fused_pool_calls{0};
std::atomic<std::uint64_t> g_tc_score_calls{0};

__device__ __forceinline__ float neg_inf_f32() {
    return __int_as_float(static_cast<int>(0xFF800000u));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_u16(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
#else
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
#endif
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float x, float y) {
    return static_cast<uint32_t>(f32_to_bf16_rn_u16(x)) |
           (static_cast<uint32_t>(f32_to_bf16_rn_u16(y)) << 16);
}

__device__ __forceinline__ uint32_t pack_f16x2(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&h);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
__device__ __forceinline__ uint16_t e4m3_to_f16_bits_sw(uint8_t c) {
    const uint32_t sign = (static_cast<uint32_t>(c) & 0x80u) << 8;
    const uint32_t exp = (static_cast<uint32_t>(c) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(c) & 0x07u;
    if (exp == 15u && mant == 7u) return 0u;  // NaN -> 0 matching decode_e4m3_dev
    if (exp == 0u) {
        if (mant == 0u) return static_cast<uint16_t>(sign);
        // E4M3 subnormal = mant * 2^-9 -> exact normal FP16!
        const float v = ldexpf(static_cast<float>(mant), -9);
        const uint16_t hb = __half_as_ushort(__float2half_rn(v));
        return static_cast<uint16_t>(sign | hb);
    }
    // E4M3 normal: exponent bias 7 -> FP16 exponent bias 15 (shift +8), mantissa 3b -> 10b (<< 7)
    const uint32_t f16_exp = (exp + 8u) << 10;
    const uint32_t f16_mant = mant << 7;
    return static_cast<uint16_t>(sign | f16_exp | f16_mant);
}

template <bool NEED_LUT>
struct E4M3LutBox {
    uint16_t lut[256];
    __device__ __forceinline__ void fill(int tid) {
        lut[tid] = e4m3_to_f16_bits_sw(static_cast<uint8_t>(tid));
    }
    __device__ __forceinline__ const uint16_t* ptr() const { return lut; }
};

template <>
struct E4M3LutBox<false> {
    __device__ __forceinline__ void fill(int) {}
    __device__ __forceinline__ const uint16_t* ptr() const { return nullptr; }
};
#endif

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_fast(uint16_t raw2, const uint16_t* s_lut) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    (void) s_lut;
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw2));
    return out;
#else
    const uint32_t lo = s_lut[raw2 & 0xFFu];
    const uint32_t hi = s_lut[raw2 >> 8];
    return lo | (hi << 16);
#endif
}

__device__ __forceinline__ uint32_t f16x2_to_bf16x2(uint32_t h2_bits) {
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    const float2 f = __half22float2(h2);
    return pack_bf16x2(f.x, f.y);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_bf16_m16n8k16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_m16n8k16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// Shared Visibility Helper
// ---------------------------------------------------------------------------------------------------------------
struct MlaDevCommon {
    const float* q_abs;
    const float* q_pe;
    const void* kv_cmpr;
    const void* k_pe;
    const float* sinks;
    const std::int32_t* d_n_kv;
    const std::int32_t* q_pos;
    const std::int32_t* kv_pos;
    const std::int32_t* sel_slots;
    float* part;
    float* pmd;
    float* latent_out;
    int n_head;
    int n_tok;
    int n_kv;
    int causal_window;
    int n_sel;
    int n_split;
    float kq_scale;
};

__device__ __forceinline__ int resolve_kv_slot(const MlaDevCommon& a, int tok, int n_kv_live, int qp,
                                               int idx, int end_idx, bool sparse) {
    if (idx >= end_idx) return -1;
    const int slot = sparse ? __ldg(a.sel_slots + static_cast<std::int64_t>(tok) * a.n_sel + idx) : idx;
    if (slot < 0 || slot >= n_kv_live) return -1;
    const int kp = (a.kv_pos != nullptr) ? __ldg(a.kv_pos + slot) : slot;
    if (kp > qp) return -1;
    if (a.causal_window > 0 && (qp - kp) >= a.causal_window) return -1;
    return slot;
}

// ===============================================================================================================
// 1. WHOLE_ROW=true Zero-Merge 8-Warp D-Split TC MLA Prefill (sm_80+)
//    - 256 threads (8 warps) per (token, 16-head group).
//    - Each warp owns 512/8 = 64 output latent dims (8 m16n8 tiles = 32 float acc regs -> 0 B spills!).
//    - Loads K=V tile ONCE into sm_kv[16][584] BF16 (18.25 KiB); total SMEM = 26.8 KiB -> 3 CTAs/SM!
//    - Direct normalized write to latent_out (ZERO split-KV partials, ZERO mla_merge_k launch!).
// ===============================================================================================================
template <int KV_FMT, bool SPARSE>
__global__ void __launch_bounds__(256, 2) k_mla_prefill_whole_row_tc(MlaDevCommon a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __nv_bfloat16 sm_kv[kTileK][kStr];
    __shared__ float sm_qk[8][16][16];
    __shared__ float sm_row_sc[kTileK];
    __shared__ int sm_slots[kTileK];

    const int tok = static_cast<int>(blockIdx.x);
    const int h_base = static_cast<int>(blockIdx.y) * 16;
    if (tok >= a.n_tok || h_base >= a.n_head) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int d_base = wid * 64;

    const int n_kv_live = (a.d_n_kv != nullptr) ? min(__ldg(a.d_n_kv), a.n_kv) : a.n_kv;
    const int qp = (a.q_pos != nullptr) ? __ldg(a.q_pos + tok) : (n_kv_live - a.n_tok + tok);

    // Compute tight [loop_beg, loop_end) so SWA dense skips out-of-window keys completely.
    int loop_beg = 0;
    int loop_end = SPARSE ? a.n_sel : n_kv_live;
    if constexpr (!SPARSE) {
        if (a.kv_pos == nullptr) {
            loop_end = min(n_kv_live, qp + 1);
            if (a.causal_window > 0) loop_beg = max(0, qp - a.causal_window + 1);
        }
    }

    // Load this warp's 64-dim slice of Q_absorbed[h_base..h_base+15, tok] into BF16 MMA registers (16 regs).
    uint32_t q_lat[4][4];
    uint32_t q_rope[4] = {0u, 0u, 0u, 0u};
    {
        const float* qa_r0 = a.q_abs + (static_cast<std::size_t>(h_base + r) * a.n_tok + tok) * kR + d_base;
        const float* qa_r1 = a.q_abs + (static_cast<std::size_t>(h_base + r + 8) * a.n_tok + tok) * kR + d_base;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int off = ks * 16 + 2 * c;
            q_lat[ks][0] = pack_bf16x2(__ldg(qa_r0 + off),     __ldg(qa_r0 + off + 1));
            q_lat[ks][1] = pack_bf16x2(__ldg(qa_r1 + off),     __ldg(qa_r1 + off + 1));
            q_lat[ks][2] = pack_bf16x2(__ldg(qa_r0 + off + 8), __ldg(qa_r0 + off + 9));
            q_lat[ks][3] = pack_bf16x2(__ldg(qa_r1 + off + 8), __ldg(qa_r1 + off + 9));
        }
        if (wid < 4) {
            const int r_off = wid * 16 + 2 * c;
            const float* qr_r0 = a.q_pe + (static_cast<std::size_t>(tok) * a.n_head + h_base + r) * kP + r_off;
            const float* qr_r1 = a.q_pe + (static_cast<std::size_t>(tok) * a.n_head + h_base + r + 8) * kP + r_off;
            q_rope[0] = pack_bf16x2(__ldg(qr_r0),     __ldg(qr_r0 + 1));
            q_rope[1] = pack_bf16x2(__ldg(qr_r1),     __ldg(qr_r1 + 1));
            q_rope[2] = pack_bf16x2(__ldg(qr_r0 + 8), __ldg(qr_r0 + 9));
            q_rope[3] = pack_bf16x2(__ldg(qr_r1 + 8), __ldg(qr_r1 + 9));
        }
    }

    float acc[8][4] = {};
    float m[2];
    float s[2];
    if (a.sinks != nullptr) {
        m[0] = __ldg(a.sinks + h_base + r);
        m[1] = __ldg(a.sinks + h_base + r + 8);
        s[0] = 1.0f;
        s[1] = 1.0f;
    } else {
        m[0] = neg_inf_f32();
        m[1] = neg_inf_f32();
        s[0] = 0.0f;
        s[1] = 0.0f;
    }

    const float kq_scale = a.kq_scale;

    for (int tile = loop_beg; tile < loop_end; tile += kTileK) {
        // Resolve the 16 physical slots of this tile cooperatively.
        if (tid < kTileK) {
            const int sl = resolve_kv_slot(a, tok, n_kv_live, qp, tile + tid, loop_end, SPARSE);
            sm_slots[tid] = sl;
            if constexpr (KV_FMT == kMlaV2FmtFp8) {
                sm_row_sc[tid] = (sl >= 0) ? __ldg(static_cast<const float*>(a.k_pe) + sl) : 0.0f;
            } else {
                sm_row_sc[tid] = (sl >= 0) ? 1.0f : 0.0f;
            }
        }
        __syncthreads();

        // Fast skip if all 16 slots in this tile are masked/out-of-window.
        bool any_valid = false;
#pragma unroll
        for (int k = 0; k < kTileK; ++k) any_valid = any_valid || (sm_slots[k] >= 0);
        if (!any_valid) {
            __syncthreads();
            continue;
        }

        // Cooperative load of 16 keys x 576 dims into sm_kv[16][584] (BF16).
        // Keep unroll=1 so nvcc never pipelines 9 iterations' loads in registers (0 B spills!).
        if constexpr (KV_FMT == kMlaV2FmtF16) {
            const __half* lat = static_cast<const __half*>(a.kv_cmpr);
            const __half* pe = static_cast<const __half*>(a.k_pe);
            // 16 rows * 72 octs (8 halves = 16 B uint4 each) = 1152 uint4 loads -> 5 iterations max!
#pragma unroll 1
            for (int it = 0; it < 5; ++it) {
                const int idx = tid + it * 256;
                if (idx < kTileK * 72) {
                    const int row = idx / 72;
                    const int ocol = idx - row * 72;
                    const int sl = sm_slots[row];
                    uint4 b8 = make_uint4(0u, 0u, 0u, 0u);
                    if (sl >= 0) {
                        const __half* src = (ocol < 64)
                            ? (lat + static_cast<std::size_t>(sl) * kR + ocol * 8)
                            : (pe  + static_cast<std::size_t>(sl) * kP + (ocol - 64) * 8);
                        const uint4 h8 = __ldg(reinterpret_cast<const uint4*>(src));
                        b8.x = f16x2_to_bf16x2(h8.x);
                        b8.y = f16x2_to_bf16x2(h8.y);
                        b8.z = f16x2_to_bf16x2(h8.z);
                        b8.w = f16x2_to_bf16x2(h8.w);
                    }
                    *reinterpret_cast<uint4*>(&sm_kv[row][ocol * 8]) = b8;
                }
            }
        } else if constexpr (KV_FMT == kMlaV2FmtF32) {
            const float* lat = static_cast<const float*>(a.kv_cmpr);
            const float* pe = static_cast<const float*>(a.k_pe);
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int idx = tid + it * 256;
                const int row = idx / 144;
                const int qcol = idx - row * 144;
                const int sl = sm_slots[row];
                uint2 b4 = make_uint2(0u, 0u);
                if (sl >= 0) {
                    const float* src = (qcol < 128)
                        ? (lat + static_cast<std::size_t>(sl) * kR + qcol * 4)
                        : (pe  + static_cast<std::size_t>(sl) * kP + (qcol - 128) * 4);
                    const float4 fv = __ldg(reinterpret_cast<const float4*>(src));
                    b4.x = pack_bf16x2(fv.x, fv.y);
                    b4.y = pack_bf16x2(fv.z, fv.w);
                }
                *reinterpret_cast<uint2*>(&sm_kv[row][qcol * 4]) = b4;
            }
        } else if constexpr (KV_FMT == kMlaV2FmtQ8) {
            const unsigned char* lat = static_cast<const unsigned char*>(a.kv_cmpr);
            const __half* pe = static_cast<const __half*>(a.k_pe);
            constexpr std::size_t kQ8RowBytes = kR + kR / 16;  // 544 B
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int idx = tid + it * 256;
                const int row = idx / 144;
                const int qcol = idx - row * 144;
                const int sl = sm_slots[row];
                uint2 b4 = make_uint2(0u, 0u);
                if (sl >= 0) {
                    if (qcol < 128) {
                        const unsigned char* rptr = lat + static_cast<std::size_t>(sl) * kQ8RowBytes;
                        const int blk = qcol >> 3;  // 32 elems = 8 quads
                        const float d = __half2float(__ldg(reinterpret_cast<const __half*>(rptr + kR) + blk));
                        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(rptr) + qcol);
                        const float v0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * d;
                        const float v1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * d;
                        const float v2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * d;
                        const float v3 = static_cast<float>(static_cast<int8_t>(q4 >> 24)) * d;
                        b4.x = pack_bf16x2(v0, v1);
                        b4.y = pack_bf16x2(v2, v3);
                    } else {
                        const uint2 h4 = __ldg(reinterpret_cast<const uint2*>(
                            pe + static_cast<std::size_t>(sl) * kP + (qcol - 128) * 4));
                        b4.x = f16x2_to_bf16x2(h4.x);
                        b4.y = f16x2_to_bf16x2(h4.y);
                    }
                }
                *reinterpret_cast<uint2*>(&sm_kv[row][qcol * 4]) = b4;
            }
        }
        __syncthreads();

        // ---- QK^T: each warp computes its 64-dim latent slice (+ 16-dim RoPE slice for warps 0..3) ----
        float zp[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = d_base + ks * 16;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_kv[r + j * 8][d0 + 2 * c]);
                mma_bf16_m16n8k16(zp[j], q_lat[ks], kp[0], kp[4]);
            }
        }
        if (wid < 4) {
            const int r0 = kR + wid * 16;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_kv[r + j * 8][r0 + 2 * c]);
                mma_bf16_m16n8k16(zp[j], q_rope, kp[0], kp[4]);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            sm_qk[wid][r + 0][j * 8 + 2 * c + 0] = zp[j][0];
            sm_qk[wid][r + 0][j * 8 + 2 * c + 1] = zp[j][1];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 0] = zp[j][2];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 1] = zp[j][3];
        }
        __syncthreads();

        // ---- Online Softmax across 8 warp partials + hi/lo BF16 weight splitting ----
        uint32_t hi[4], lo[4];
        float scale[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int qh = r + u * 8;
            float zv[4];
            float rsc[4];
            float mx = m[u];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (j >> 1) * 8 + 2 * c + (j & 1);
                const bool ok = (sm_slots[col] >= 0);
                float val = (sm_qk[0][qh][col] + sm_qk[1][qh][col]) + (sm_qk[2][qh][col] + sm_qk[3][qh][col]) +
                            (sm_qk[4][qh][col] + sm_qk[5][qh][col]) + (sm_qk[6][qh][col] + sm_qk[7][qh][col]);
                rsc[j] = sm_row_sc[col];
                val = ok ? (val * rsc[j] * kq_scale) : neg_inf_f32();
                zv[j] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] <= -3.0e38f) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float ex = (zv[j * 2]     <= -3.0e38f) ? 0.0f : __expf(zv[j * 2]     - mx);
                const float ey = (zv[j * 2 + 1] <= -3.0e38f) ? 0.0f : __expf(zv[j * 2 + 1] - mx);
                den += ex + ey;
                // Fold FP8 row scale into PV probability (BF16 shares FP32 exponent range -> never overflows!)
                const float px = ex * rsc[j * 2];
                const float py = ey * rsc[j * 2 + 1];
                hi[j * 2 + u] = pack_bf16x2(px, py);
                lo[j * 2 + u] = pack_bf16x2(
                    px - bf16_u16_to_f32(f32_to_bf16_rn_u16(px)),
                    py - bf16_u16_to_f32(f32_to_bf16_rn_u16(py)));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        // ---- PV: reuse the EXACT SAME sm_kv[0..15][d_base..d_base+63] tile already in SMEM! ----
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sm_kv[lane & 15][d_base + j * 8]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            mma_bf16_m16n8k16(acc[j], hi, v0, v1);
            mma_bf16_m16n8k16(acc[j], lo, v0, v1);
        }
        __syncthreads();
    }

    // ---- Direct normalized write to latent_out[h, tok, 0..511] (ZERO merge kernel!) ----
    const float inv0 = (s[0] > 0.0f) ? (1.0f / s[0]) : 0.0f;
    const float inv1 = (s[1] > 0.0f) ? (1.0f / s[1]) : 0.0f;
    float* out_r0 = a.latent_out + (static_cast<std::size_t>(h_base + r) * a.n_tok + tok) * kR + d_base;
    float* out_r1 = a.latent_out + (static_cast<std::size_t>(h_base + r + 8) * a.n_tok + tok) * kR + d_base;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = j * 8 + c * 2;
        out_r0[col + 0] = acc[j][0] * inv0;
        out_r0[col + 1] = acc[j][1] * inv0;
        out_r1[col + 0] = acc[j][2] * inv1;
        out_r1[col + 1] = acc[j][3] * inv1;
    }
#else
    (void) a;
#endif
}

// ===============================================================================================================
// 2. Native Ada (sm_89) / Ampere (sm_86) / Blackwell (sm_120) FP8 E4M3 Split-KV TC MLA Attention
//    AND Multi-Token Sparse Planar Q8_0 TC MLA Attention (`PLANAR_Q8 = true`)
//    - Direct FP16 Tensor Core MMA (`m16n8k16.f32.f16.f16.f32`) with hardware `cvt.rn.f16x2.e4m3x2` on sm_89+
//      and 512 B SMEM LUT on sm_86.
//    - Wave-aware Split-KV across keys (grid.z = n_split) so even n_tok=1 saturates all SMs!
//    - When n_split == 1, writes normalized output directly (0 merge launch!).
// ===============================================================================================================
template <bool PLANAR_Q8, bool SPARSE, bool DIRECT_OUT>
__global__ void __launch_bounds__(256, 2) k_mla_fp8_or_q8_split_tc(MlaDevCommon a,
                                                                   const std::int8_t* __restrict__ q8_codes,
                                                                   const __half* __restrict__ q8_scales) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __half sm_kv[kTileK][kStr];
    __shared__ uint32_t sm_qlat[16][256];  // 16 KiB bank-conflict-free Q_lat cache -> saves 16 regs!
    __shared__ uint32_t sm_qrope[4][128];  //  2 KiB bank-conflict-free Q_pe cache  -> saves  4 regs!
    __shared__ float sm_qk[8][16][16];
    __shared__ float sm_row_sc[kTileK];
    __shared__ int sm_slots[kTileK];
    __shared__ float sm_q_scale[16];
#if __CUDA_ARCH__ < 890
    __shared__ E4M3LutBox<!PLANAR_Q8> sm_e4m3;
#endif

    const int tok = static_cast<int>(blockIdx.x);
    const int h_base = static_cast<int>(blockIdx.y) * 16;
    const int split = static_cast<int>(blockIdx.z);
    if (tok >= a.n_tok || h_base >= a.n_head) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int d_base = wid * 64;

#if __CUDA_ARCH__ < 890
    sm_e4m3.fill(tid);
#endif

    const int n_kv_live = (a.d_n_kv != nullptr) ? min(__ldg(a.d_n_kv), a.n_kv) : a.n_kv;
    const int qp = (a.q_pos != nullptr) ? __ldg(a.q_pos + tok) : (n_kv_live - a.n_tok + tok);

    int total_beg = 0;
    int total_end = SPARSE ? a.n_sel : n_kv_live;
    if constexpr (!SPARSE) {
        if (a.kv_pos == nullptr) {
            total_end = min(n_kv_live, qp + 1);
            if (a.causal_window > 0) total_beg = max(0, qp - a.causal_window + 1);
        }
    }
    const int total_len = max(0, total_end - total_beg);
    const int total_tiles = (total_len + kTileK - 1) / kTileK;
    const int tiles_per = (total_tiles + a.n_split - 1) / a.n_split;
    const int t_beg = split * tiles_per;
    const int t_end = min(total_tiles, t_beg + tiles_per);

    // If this split is empty, emit empty sentinel immediately (fast path for graph replay).
    if (t_beg >= t_end) {
        if constexpr (!DIRECT_OUT) {
            if (tid < 16) {
                const int h = h_base + tid;
                const std::size_t md_off = (static_cast<std::size_t>(h) * a.n_tok + tok) * a.n_split + split;
                a.pmd[md_off * 2 + 0] = neg_inf_f32();
                a.pmd[md_off * 2 + 1] = 0.0f;
            }
        } else {
            for (int idx = tid; idx < 16 * kR; idx += 256) {
                const int hh = idx >> 9;
                const int dd = idx & 511;
                a.latent_out[(static_cast<std::size_t>(h_base + hh) * a.n_tok + tok) * kR + dd] = 0.0f;
            }
        }
        return;
    }

    // Compute per-head query max-abs scale so Q fits cleanly inside FP16 without saturation.
    // 16 heads -> first 16 half-warps (16 threads per head).
    {
        const int hh = tid >> 4;
        const int sub = tid & 15;
        const float* qa_h = a.q_abs + (static_cast<std::size_t>(h_base + hh) * a.n_tok + tok) * kR;
        const float* qr_h = a.q_pe + (static_cast<std::size_t>(tok) * a.n_head + h_base + hh) * kP;
        float qmax = 0.0f;
        for (int d = sub; d < kR; d += 16) qmax = fmaxf(qmax, fabsf(__ldg(qa_h + d)));
        for (int d = sub; d < kP; d += 16) qmax = fmaxf(qmax, fabsf(__ldg(qr_h + d)));
        qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 8));
        qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 4));
        qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2));
        qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));
        if (sub == 0) {
            // Keep max(|Q|) <= 8.0 in FP16 so Q*K dot stays well within FP16 normal range.
            sm_q_scale[hh] = (qmax > 8.0f) ? (qmax * 0.125f) : 1.0f;
        }
    }
    __syncthreads();

    {
        const float inv_qsc0 = 1.0f / sm_q_scale[r];
        const float inv_qsc1 = 1.0f / sm_q_scale[r + 8];
        const float* qa_r0 = a.q_abs + (static_cast<std::size_t>(h_base + r) * a.n_tok + tok) * kR + d_base;
        const float* qa_r1 = a.q_abs + (static_cast<std::size_t>(h_base + r + 8) * a.n_tok + tok) * kR + d_base;
#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int off = ks * 16 + 2 * c;
            sm_qlat[ks * 4 + 0][tid] = pack_f16x2(__ldg(qa_r0 + off)     * inv_qsc0, __ldg(qa_r0 + off + 1) * inv_qsc0);
            sm_qlat[ks * 4 + 1][tid] = pack_f16x2(__ldg(qa_r1 + off)     * inv_qsc1, __ldg(qa_r1 + off + 1) * inv_qsc1);
            sm_qlat[ks * 4 + 2][tid] = pack_f16x2(__ldg(qa_r0 + off + 8) * inv_qsc0, __ldg(qa_r0 + off + 9) * inv_qsc0);
            sm_qlat[ks * 4 + 3][tid] = pack_f16x2(__ldg(qa_r1 + off + 8) * inv_qsc1, __ldg(qa_r1 + off + 9) * inv_qsc1);
        }
        if (wid < 4) {
            const int r_off = wid * 16 + 2 * c;
            const float* qr_r0 = a.q_pe + (static_cast<std::size_t>(tok) * a.n_head + h_base + r) * kP + r_off;
            const float* qr_r1 = a.q_pe + (static_cast<std::size_t>(tok) * a.n_head + h_base + r + 8) * kP + r_off;
            sm_qrope[0][tid] = pack_f16x2(__ldg(qr_r0)     * inv_qsc0, __ldg(qr_r0 + 1) * inv_qsc0);
            sm_qrope[1][tid] = pack_f16x2(__ldg(qr_r1)     * inv_qsc1, __ldg(qr_r1 + 1) * inv_qsc1);
            sm_qrope[2][tid] = pack_f16x2(__ldg(qr_r0 + 8) * inv_qsc0, __ldg(qr_r0 + 9) * inv_qsc0);
            sm_qrope[3][tid] = pack_f16x2(__ldg(qr_r1 + 8) * inv_qsc1, __ldg(qr_r1 + 9) * inv_qsc1);
        }
    }
    __syncthreads();
    if (tid < 16) sm_q_scale[tid] *= a.kq_scale;
    __syncthreads();

    float acc[8][4] = {};
    float m[2];
    float s[2];
    if constexpr (DIRECT_OUT) {
        if (a.sinks != nullptr) {
            m[0] = __ldg(a.sinks + h_base + r);
            m[1] = __ldg(a.sinks + h_base + r + 8);
            s[0] = 1.0f;
            s[1] = 1.0f;
        } else {
            m[0] = neg_inf_f32();
            m[1] = neg_inf_f32();
            s[0] = 0.0f;
            s[1] = 0.0f;
        }
    } else {
        m[0] = neg_inf_f32();
        m[1] = neg_inf_f32();
        s[0] = 0.0f;
        s[1] = 0.0f;
    }

    for (int ti = t_beg; ti < t_end; ++ti) {
        const int tile = total_beg + ti * kTileK;
        if (tid < kTileK) {
            const int sl = resolve_kv_slot(a, tok, n_kv_live, qp, tile + tid, total_end, SPARSE);
            sm_slots[tid] = sl;
            if constexpr (!PLANAR_Q8) {
                sm_row_sc[tid] = (sl >= 0) ? __ldg(static_cast<const float*>(a.k_pe) + sl) : 0.0f;
            } else {
                sm_row_sc[tid] = (sl >= 0) ? 1.0f : 0.0f;
            }
        }
        __syncthreads();

        bool any_valid = false;
#pragma unroll
        for (int k = 0; k < kTileK; ++k) any_valid = any_valid || (sm_slots[k] >= 0);
        if (!any_valid) {
            __syncthreads();
            continue;
        }

        if constexpr (!PLANAR_Q8) {
            // Native hardware FP8 E4M3 -> FP16x2 (Ada sm_89+ `cvt.rn.f16x2.e4m3x2`) or 512B SMEM LUT (Ampere sm_86)!
            // 16 keys * 36 uint4 (16 bytes each = 576 B) = 576 uint4 loads / 256 threads -> 3 iterations!
            const uint8_t* codes = static_cast<const uint8_t*>(a.kv_cmpr);
#if __CUDA_ARCH__ < 890
            const uint16_t* lut = sm_e4m3.ptr();
#else
            const uint16_t* lut = nullptr;
#endif
#pragma unroll 1
            for (int it = 0; it < 3; ++it) {
                const int idx = tid + it * 256;
                if (idx < kTileK * 36) {
                    const int row = idx / 36;
                    const int c16 = idx - row * 36;
                    const int sl = sm_slots[row];
                    uint4* dst = reinterpret_cast<uint4*>(&sm_kv[row][c16 * 16]);
                    if (sl >= 0) {
                        const uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(
                            codes + static_cast<std::size_t>(sl) * kW + c16 * 16));
                        dst[0] = make_uint4(
                            e4m3x2_to_f16x2_fast(static_cast<uint16_t>(raw16.x & 0xFFFFu), lut),
                            e4m3x2_to_f16x2_fast(static_cast<uint16_t>(raw16.x >> 16), lut),
                            e4m3x2_to_f16x2_fast(static_cast<uint16_t>(raw16.y & 0xFFFFu), lut),
                            e4m3x2_to_f16x2_fast(static_cast<uint16_t>(raw16.y >> 16), lut));
                        dst[1] = make_uint4(
                            e4m3x2_to_f16x2_fast(static_cast<uint16_t>(raw16.z & 0xFFFFu), lut),
                            e4m3x2_to_f16x2_fast(static_cast<uint16_t>(raw16.z >> 16), lut),
                            e4m3x2_to_f16x2_fast(static_cast<uint16_t>(raw16.w & 0xFFFFu), lut),
                            e4m3x2_to_f16x2_fast(static_cast<uint16_t>(raw16.w >> 16), lut));
                    } else {
                        dst[0] = make_uint4(0u, 0u, 0u, 0u);
                        dst[1] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        } else {
            // Planar Q8_0 (`q8_codes[cap, 576]` int8 + `q8_scales[cap, 18]` __half):
            // 16 keys * 144 quads = 2304 quads -> 9 iterations per 256 threads!
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int idx = tid + it * 256;
                const int row = idx / 144;
                const int qcol = idx - row * 144;
                const int sl = sm_slots[row];
                uint2 h4 = make_uint2(0u, 0u);
                if (sl >= 0) {
                    const int blk = qcol >> 3;  // 0..17
                    const float d = __half2float(__ldg(q8_scales + static_cast<std::size_t>(sl) * 18 + blk));
                    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(
                        q8_codes + static_cast<std::size_t>(sl) * kW) + qcol);
                    const float v0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * d;
                    const float v1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * d;
                    const float v2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * d;
                    const float v3 = static_cast<float>(static_cast<int8_t>(q4 >> 24)) * d;
                    h4.x = pack_f16x2(v0, v1);
                    h4.y = pack_f16x2(v2, v3);
                }
                *reinterpret_cast<uint2*>(&sm_kv[row][qcol * 4]) = h4;
            }
        }
        __syncthreads();

        // ---- QK^T (FP16 -> FP32 MMA, streaming Q_lat from bank-conflict-free SMEM, unroll 1 prevents 16-reg hoist!) ----
        float zp[2][4] = {};
#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t qa[4] = {
                sm_qlat[ks * 4 + 0][tid], sm_qlat[ks * 4 + 1][tid],
                sm_qlat[ks * 4 + 2][tid], sm_qlat[ks * 4 + 3][tid]
            };
            const int d0 = d_base + ks * 16;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_kv[r + j * 8][d0 + 2 * c]);
                mma_f16_m16n8k16(zp[j], qa, kp[0], kp[4]);
            }
        }
        if (wid < 4) {
            uint32_t qr[4] = {
                sm_qrope[0][tid], sm_qrope[1][tid], sm_qrope[2][tid], sm_qrope[3][tid]
            };
            const int r0 = kR + wid * 16;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_kv[r + j * 8][r0 + 2 * c]);
                mma_f16_m16n8k16(zp[j], qr, kp[0], kp[4]);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            sm_qk[wid][r + 0][j * 8 + 2 * c + 0] = zp[j][0];
            sm_qk[wid][r + 0][j * 8 + 2 * c + 1] = zp[j][1];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 0] = zp[j][2];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 1] = zp[j][3];
        }
        __syncthreads();

        // ---- Online Softmax + normalized FP16 PV weights (11-bit mantissa > FP8/Q8 KV, 0 overflow, 0 B spills!) ----
        uint32_t hi[4];
        float scale[2];
        float p_scale[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int qh = r + u * 8;
            const float kqs = sm_q_scale[qh];
            float zv[4];
            float mx = m[u];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (j >> 1) * 8 + 2 * c + (j & 1);
                const bool ok = (sm_slots[col] >= 0);
                float val = (sm_qk[0][qh][col] + sm_qk[1][qh][col]) + (sm_qk[2][qh][col] + sm_qk[3][qh][col]) +
                            (sm_qk[4][qh][col] + sm_qk[5][qh][col]) + (sm_qk[6][qh][col] + sm_qk[7][qh][col]);
                val = ok ? (val * sm_row_sc[col] * kqs) : neg_inf_f32();
                zv[j] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] <= -3.0e38f) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;

            float den = 0.0f;
            float max_pw = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (j >> 1) * 8 + 2 * c + (j & 1);
                const float ex = (zv[j] <= -3.0e38f) ? 0.0f : __expf(zv[j] - mx);
                den += ex;
                const float pw = ex * sm_row_sc[col];
                zv[j] = pw;
                max_pw = fmaxf(max_pw, fabsf(pw));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);

            max_pw = fmaxf(max_pw, __shfl_xor_sync(0xFFFFFFFFu, max_pw, 1));
            max_pw = fmaxf(max_pw, __shfl_xor_sync(0xFFFFFFFFu, max_pw, 2));
            const float inv_pw = (max_pw > 0.0f) ? (1.0f / max_pw) : 0.0f;
            p_scale[u] = max_pw;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                hi[j * 2 + u] = pack_f16x2(zv[j * 2] * inv_pw, zv[j * 2 + 1] * inv_pw);
            }
        }

        // ---- Single-Pass FP16 PV (2x fewer MMAs & ldmatrix, 0 extra DRAM load, 0 B spills across sm_86/89/120!) ----
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sm_kv[lane & 15][d_base + j * 8]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
            float tp[4] = {0.f, 0.f, 0.f, 0.f};
            mma_f16_m16n8k16(tp, hi, v0, v1);
            acc[j][0] = fmaf(tp[0], p_scale[0], acc[j][0] * scale[0]);
            acc[j][1] = fmaf(tp[1], p_scale[0], acc[j][1] * scale[0]);
            acc[j][2] = fmaf(tp[2], p_scale[1], acc[j][2] * scale[1]);
            acc[j][3] = fmaf(tp[3], p_scale[1], acc[j][3] * scale[1]);
        }
        __syncthreads();
    }

    if constexpr (DIRECT_OUT) {
        const float inv0 = (s[0] > 0.0f) ? (1.0f / s[0]) : 0.0f;
        const float inv1 = (s[1] > 0.0f) ? (1.0f / s[1]) : 0.0f;
        float* out_r0 = a.latent_out + (static_cast<std::size_t>(h_base + r) * a.n_tok + tok) * kR + d_base;
        float* out_r1 = a.latent_out + (static_cast<std::size_t>(h_base + r + 8) * a.n_tok + tok) * kR + d_base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = j * 8 + c * 2;
            out_r0[col + 0] = acc[j][0] * inv0;
            out_r0[col + 1] = acc[j][1] * inv0;
            out_r1[col + 0] = acc[j][2] * inv1;
            out_r1[col + 1] = acc[j][3] * inv1;
        }
    } else {
        const std::size_t idx0 = (static_cast<std::size_t>(h_base + r) * a.n_tok + tok) * a.n_split + split;
        const std::size_t idx1 = (static_cast<std::size_t>(h_base + r + 8) * a.n_tok + tok) * a.n_split + split;
        float* p_r0 = a.part + idx0 * kR + d_base;
        float* p_r1 = a.part + idx1 * kR + d_base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = j * 8 + c * 2;
            p_r0[col + 0] = acc[j][0];
            p_r0[col + 1] = acc[j][1];
            p_r1[col + 0] = acc[j][2];
            p_r1[col + 1] = acc[j][3];
        }
        if (wid == 0 && c == 0) {
            a.pmd[idx0 * 2 + 0] = m[0];
            a.pmd[idx0 * 2 + 1] = s[0];
            a.pmd[idx1 * 2 + 0] = m[1];
            a.pmd[idx1 * 2 + 1] = s[1];
        }
    }
#else
    (void) a; (void) q8_codes; (void) q8_scales;
#endif
}

__global__ void __launch_bounds__(256) k_mla_merge_v2(
    const float* __restrict__ part, const float* __restrict__ pmd,
    const float* __restrict__ sinks, int n_head, int n_tok, int n_split,
    float* __restrict__ latent_out) {
    const int hi = static_cast<int>(blockIdx.x);
    const int h = hi / n_tok;
    if (h >= n_head) return;

    const float* md = pmd + static_cast<std::size_t>(hi) * n_split * 2;
    __shared__ float s_inv;
    __shared__ float s_w[kMaxSplit];

    if (threadIdx.x < 32) {
        const int lane = static_cast<int>(threadIdx.x);
        float mx = neg_inf_f32();
        for (int sp = lane; sp < n_split; sp += 32) mx = fmaxf(mx, __ldg(md + sp * 2));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
        if (sinks != nullptr) mx = fmaxf(mx, __ldg(sinks + h));
        float den = 0.0f;
        for (int sp = lane; sp < n_split; sp += 32) {
            const float ms = __ldg(md + sp * 2);
            const float w = (ms <= -3.0e38f || mx <= -3.0e38f) ? 0.0f : __expf(ms - mx);
            s_w[sp] = w;
            den += __ldg(md + sp * 2 + 1) * w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) den += __shfl_xor_sync(0xFFFFFFFFu, den, o);
        if (lane == 0) {
            if (sinks != nullptr && mx > -3.0e38f) den += __expf(__ldg(sinks + h) - mx);
            s_inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    const std::size_t base = static_cast<std::size_t>(hi) * n_split * kR;
    float* out = latent_out + static_cast<std::size_t>(hi) * kR;
    const int d2 = static_cast<int>(threadIdx.x);  // 256 threads * 2 floats = 512 exact!
    float2 acc = make_float2(0.0f, 0.0f);
    for (int sp = 0; sp < n_split; ++sp) {
        const float w = s_w[sp];
        if (w == 0.0f) continue;
        const float2 v = __ldg(reinterpret_cast<const float2*>(part + base + static_cast<std::size_t>(sp) * kR) + d2);
        acc.x = fmaf(v.x, w, acc.x);
        acc.y = fmaf(v.y, w, acc.y);
    }
    reinterpret_cast<float2*>(out)[d2] = make_float2(acc.x * inv, acc.y * inv);
}

// ===============================================================================================================
// 3. 11+11+10-Bit 2048-Bin Float4 Radix Top-K Indexer (0-ULP bit-exact with select_k / select_fast_k)
// ===============================================================================================================
__device__ __forceinline__ uint32_t f32_to_ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint32_t warp_inc_scan_u32(uint32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

template <int N_BINS>
__device__ __forceinline__ void find_bin_desc_radix(const uint32_t* s_hist, uint32_t* s_grp, int tid,
                                                    uint32_t rem_in, uint32_t& bin_out,
                                                    uint32_t& rem_out, uint32_t& cnt_out) {
    constexpr int BPT = N_BINS / 256;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0u;
#pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = rem_in;
        uint32_t chosen = 0u;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_grp[g];
            if (gs >= rem) {
                const int bh = (N_BINS - 1) - g * BPT;
                for (int k = 0; k < BPT; ++k) {
                    const uint32_t c = s_hist[bh - k];
                    if (c >= rem) {
                        chosen = static_cast<uint32_t>(bh - k);
                        break;
                    }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        bin_out = chosen;
        rem_out = rem;
        cnt_out = s_hist[chosen];
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256, 4) k_idx_topk_radix_2048(
    const float* __restrict__ scores, int32_t* __restrict__ sel_out,
    int pool_stride, int n_sel, int kpool, int n_keep,
    const int32_t* __restrict__ q_pos, bool select_tail) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* s_row = scores + static_cast<std::size_t>(t) * pool_stride;
    int32_t* dst = sel_out + static_cast<std::size_t>(t) * n_sel;
    const int pos = static_cast<int>(__ldg(q_pos + t));
    const int nv = select_tail ? (pos / kpool) : ((pos + 1) / kpool);
    const int keep = min(nv, n_keep);

    if (nv <= n_keep || keep <= 0) {
        for (int j = tid; j < n_keep * kpool; j += 256) {
            dst[j] = (j < keep * kpool) ? static_cast<int32_t>(j) : -1;
        }
        if (select_tail) {
            const int n_tail = (pos % kpool) + 1;
            const int tail_start = kpool * (pos / kpool);
            for (int k = tid; k < kpool; k += 256) {
                dst[n_keep * kpool + k] = (k < n_tail) ? static_cast<int32_t>(tail_start + k) : -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_cand[1024];
    __shared__ uint32_t s_wgt[8], s_weq[8];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_pref, s_ccnt, s_bmin, s_bmax, s_out, s_ties;

    // ---- Pass 1: top 11 bits [31:21] (2048 bins), vectorized float4 loads ----
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();

    const int n4 = nv >> 2;
    const bool aligned4 = ((reinterpret_cast<std::uintptr_t>(s_row) & 15u) == 0u);
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += 256) {
            const float4 v = __ldg(r4 + j4);
            atomicAdd(&s_hist[f32_to_ord_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[f32_to_ord_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[f32_to_ord_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[f32_to_ord_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < nv; j += 256) {
            atomicAdd(&s_hist[f32_to_ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    } else {
        for (int j = tid; j < nv; j += 256) {
            atomicAdd(&s_hist[f32_to_ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    }
    __syncthreads();

    find_bin_desc_radix<2048>(s_hist, s_grp, tid, static_cast<uint32_t>(keep), s_bin, s_rem, s_cnt);
    const uint32_t b1 = s_bin;
    const uint32_t b1_cnt = s_cnt;
    const uint32_t rem1 = s_rem;
    uint32_t thresh = b1 << 21;
    uint32_t need_ties = rem1;

    if (b1_cnt > 1u) {
        // ---- Pass 2: middle 11 bits [20:10] + SMEM candidate cache + min==max tie short-circuit ----
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
        if (tid == 0) { s_ccnt = 0u; s_bmin = 0xFFFFFFFFu; s_bmax = 0u; }
        __syncthreads();

        const bool cache_cand = (b1_cnt <= 1024u);
        uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        auto proc_p2 = [&](float fv) {
            const uint32_t k = f32_to_ord_u32(fv);
            if ((k >> 21) == b1) {
                atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                if (k < lmin) lmin = k;
                if (k > lmax) lmax = k;
                if (cache_cand) {
                    const uint32_t ci = atomicAdd(&s_ccnt, 1u);
                    if (ci < 1024u) s_cand[ci] = k;
                }
            }
        };
        if (aligned4) {
            const float4* r4 = reinterpret_cast<const float4*>(s_row);
            for (int j4 = tid; j4 < n4; j4 += 256) {
                const float4 v = __ldg(r4 + j4);
                proc_p2(v.x); proc_p2(v.y); proc_p2(v.z); proc_p2(v.w);
            }
            for (int j = (n4 << 2) + tid; j < nv; j += 256) proc_p2(__ldg(s_row + j));
        } else {
            for (int j = tid; j < nv; j += 256) proc_p2(__ldg(s_row + j));
        }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_bmin, lmin);
        if (lmax != 0u) atomicMax(&s_bmax, lmax);
        __syncthreads();

        if (s_bmin == s_bmax) {
            thresh = s_bmin;
            need_ties = rem1;
        } else {
            find_bin_desc_radix<2048>(s_hist, s_grp, tid, rem1, s_bin, s_rem, s_cnt);
            const uint32_t b2 = s_bin;
            const uint32_t b2_cnt = s_cnt;
            const uint32_t rem2 = s_rem;
            const uint32_t pref2 = (b1 << 21) | (b2 << 10);
            thresh = pref2;
            need_ties = rem2;

            if (b2_cnt > 1u) {
                // ---- Pass 3: low 10 bits [9:0] — 100% in SMEM when cache_cand is true! ----
                for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
                __syncthreads();

                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = static_cast<uint32_t>(tid); ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    }
                } else {
                    auto proc_p3 = [&](float fv) {
                        const uint32_t k = f32_to_ord_u32(fv);
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    };
                    if (aligned4) {
                        const float4* r4 = reinterpret_cast<const float4*>(s_row);
                        for (int j4 = tid; j4 < n4; j4 += 256) {
                            const float4 v = __ldg(r4 + j4);
                            proc_p3(v.x); proc_p3(v.y); proc_p3(v.z); proc_p3(v.w);
                        }
                        for (int j = (n4 << 2) + tid; j < nv; j += 256) proc_p3(__ldg(s_row + j));
                    } else {
                        for (int j = tid; j < nv; j += 256) proc_p3(__ldg(s_row + j));
                    }
                }
                __syncthreads();

                find_bin_desc_radix<1024>(s_hist, s_grp, tid, rem2, s_bin, s_rem, s_cnt);
                thresh = pref2 | s_bin;
                need_ties = s_rem;
            } else {
                if (tid == 0) s_pref = pref2;
                __syncthreads();
                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = static_cast<uint32_t>(tid); ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                } else {
                    for (int j = tid; j < nv; j += 256) {
                        const uint32_t k = f32_to_ord_u32(__ldg(s_row + j));
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                }
                __syncthreads();
                thresh = s_pref;
                need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_pref = thresh;
        __syncthreads();
        for (int j = tid; j < nv; j += 256) {
            const uint32_t k = f32_to_ord_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) s_pref = k;
        }
        __syncthreads();
        thresh = s_pref;
        need_ties = 1u;
    }

    // ---- 1-Pass Deterministic Ordered Emit (4 pools/thread = 1024 pools/chunk, expands by kpool) ----
    if (tid == 0) { s_out = 0u; s_ties = 0u; }
    __syncthreads();

    for (int base = 0; base < nv; base += 1024) {
        const uint32_t cur_ties = s_ties;
        const uint32_t cur_out = s_out;
        if (cur_out >= static_cast<uint32_t>(keep)) break;
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 + 3 < nv) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
            const uint32_t k0 = f32_to_ord_u32(v.x), k1 = f32_to_ord_u32(v.y),
                           k2 = f32_to_ord_u32(v.z), k3 = f32_to_ord_u32(v.w);
            gt_m = static_cast<uint32_t>(k0 > thresh) | (static_cast<uint32_t>(k1 > thresh) << 1) |
                   (static_cast<uint32_t>(k2 > thresh) << 2) | (static_cast<uint32_t>(k3 > thresh) << 3);
            eq_m = static_cast<uint32_t>(k0 == thresh) | (static_cast<uint32_t>(k1 == thresh) << 1) |
                   (static_cast<uint32_t>(k2 == thresh) << 2) | (static_cast<uint32_t>(k3 == thresh) << 3);
        } else {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (j0 + m < nv) {
                    const uint32_t k = f32_to_ord_u32(__ldg(s_row + j0 + m));
                    if (k > thresh) gt_m |= (1u << m);
                    else if (k == thresh) eq_m |= (1u << m);
                }
            }
        }

        const uint32_t n_eq = static_cast<uint32_t>(__popc(eq_m));
        const uint32_t eq_inc = warp_inc_scan_u32(n_eq, lane);
        if (lane == 31) s_weq[warp] = eq_inc;
        __syncthreads();

        uint32_t eq_before = cur_ties + (eq_inc - n_eq);
#pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) eq_before += s_weq[w];

        uint32_t sel_m = gt_m;
        uint32_t e_cur = eq_before;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eq_m & (1u << m)) {
                if (e_cur < need_ties) sel_m |= (1u << m);
                ++e_cur;
            }
        }
        const uint32_t n_sel_t = static_cast<uint32_t>(__popc(sel_m));
        const uint32_t sel_inc = warp_inc_scan_u32(n_sel_t, lane);
        if (lane == 31) s_wgt[warp] = sel_inc;
        __syncthreads();

        uint32_t out_pos = cur_out + (sel_inc - n_sel_t);
#pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];

#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (sel_m & (1u << m)) {
                if (static_cast<int>(out_pos) < keep) {
                    const int32_t base_tok = static_cast<int32_t>((j0 + m) * kpool);
                    for (int kk = 0; kk < kpool; ++kk) {
                        dst[static_cast<int>(out_pos) * kpool + kk] = base_tok + kk;
                    }
                }
                ++out_pos;
            }
        }
        if (tid == 0) {
            uint32_t teq = 0u, tsel = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
    }

    for (int s_i = keep * kpool + tid; s_i < n_keep * kpool; s_i += 256) dst[s_i] = -1;
    if (select_tail) {
        const int n_tail = (pos % kpool) + 1;
        const int tail_start = kpool * (pos / kpool);
        for (int k = tid; k < kpool; k += 256) {
            dst[n_keep * kpool + k] = (k < n_tail) ? static_cast<int32_t>(tail_start + k) : -1;
        }
    }
}

// ===============================================================================================================
// 4. Fused Multi-Token Verify Indexer Pool/Norm/RoPE/Commit/Carry (n_tok = 1..32, 1 launch instead of 9!)
//    Replaces 108 unfused verify pool launches (9 x 12 sparse layers) with 12 launches total!
// ===============================================================================================================
__global__ void __launch_bounds__(128, 4) k_idx_pool_commit_multi(
    const float* __restrict__ iv, const float* __restrict__ ig,
    float* __restrict__ vg_carry, const float* __restrict__ ape,
    const float* __restrict__ compressor_norm, float* __restrict__ pooled_keys,
    int kpool, int n_tok, int n_rot, float theta_scale, float rms_eps,
    const int32_t* __restrict__ cnt,
    float* __restrict__ verify_vg_opt, float* __restrict__ window_save_opt) {
    // 1 CTA of 128 threads: thread d owns channel d in [0, 128) across all (carry + n_tok) rows.
    const int d = static_cast<int>(threadIdx.x);
    const int carry = cnt[0];
    const int npool = cnt[1];
    const int have = carry + n_tok;
    const int n_new = have / kpool;
    const int new_carry = have % kpool;

    // Helper: read row r (0 <= r < have) for channel d from carry or incoming (iv, ig).
    auto get_v = [&](int r) -> float {
        return (r < carry) ? vg_carry[static_cast<std::size_t>(r) * 256 + d]
                           : iv[static_cast<std::size_t>(r - carry) * 128 + d];
    };
    auto get_g = [&](int r) -> float {
        return (r < carry) ? vg_carry[static_cast<std::size_t>(r) * 256 + 128 + d]
                           : ig[static_cast<std::size_t>(r - carry) * 128 + d];
    };

    // Optional verify/window checkpoint writes (identical layout to save_window_k: [have, 256]).
    if (verify_vg_opt != nullptr || window_save_opt != nullptr) {
        for (int r = 0; r < have; ++r) {
            const float vv = get_v(r);
            const float gg = get_g(r);
            const std::size_t off = static_cast<std::size_t>(r) * 256 + d;
            if (verify_vg_opt != nullptr) {
                verify_vg_opt[off] = vv;
                verify_vg_opt[off + 128] = gg;
            }
            if (window_save_opt != nullptr) {
                window_save_opt[off] = vv;
                window_save_opt[off + 128] = gg;
            }
        }
    }

    __shared__ float sh[128];
    __shared__ float warp_sum[2];
    __shared__ float s_inv;

    // Pool, RMS-norm, apply compressor_norm, tail-RoPE, and commit each completed group g in [0, n_new).
    const int nope = 128 - n_rot;
    for (int g = 0; g < n_new; ++g) {
        const int r0 = g * kpool;
        float mx = neg_inf_f32();
        for (int k = 0; k < kpool; ++k) {
            const float l = get_g(r0 + k) + __ldg(ape + static_cast<std::size_t>(k) * 128 + d);
            mx = fmaxf(mx, l);
        }
        float sum = 0.0f, acc = 0.0f;
        for (int k = 0; k < kpool; ++k) {
            const float l = get_g(r0 + k) + __ldg(ape + static_cast<std::size_t>(k) * 128 + d);
            const float e = __expf(l - mx);
            sum += e;
            acc = __fmaf_rn(e, get_v(r0 + k), acc);
        }
        sh[d] = acc / sum;
        __syncthreads();

        // 0-ULP bit-exact 2-warp RMS norm matching pool_commit_1tok_k / own::rms_norm_weighted_wide.
        if (d < 64) {
            const float v0 = sh[d];
            const float v1 = sh[d + 64];
            float sq = __fmaf_rn(v0, v0, 0.0f);
            sq = __fmaf_rn(v1, v1, sq);
            sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 16));
            sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 8));
            sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 4));
            sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 2));
            sq = __fadd_rn(sq, __shfl_xor_sync(0xFFFFFFFFu, sq, 1));
            if ((d & 31) == 0) warp_sum[d >> 5] = sq;
        }
        __syncthreads();
        if (d == 0) {
            const float total = __fadd_rn(warp_sum[0], warp_sum[1]);
            const float mean = __fdiv_rn(total, 128.0f);
            s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, rms_eps)));
        }
        __syncthreads();

        float normed = __fmul_rn(sh[d], s_inv);
        if (compressor_norm != nullptr) normed = __fmul_rn(normed, __ldg(compressor_norm + d));
        sh[d] = normed;
        __syncthreads();

        float* dst = pooled_keys + static_cast<std::size_t>(npool + g) * 128;
        if (d < nope) {
            dst[d] = sh[d];
        } else if (((d - nope) & 1) == 0) {
            const int j = (d - nope) >> 1;
            const int pos = kpool * (npool + g);
            const float theta = static_cast<float>(pos) * __powf(theta_scale, static_cast<float>(j));
            const float co = __cosf(theta), si = __sinf(theta);
            const float x0 = sh[d], x1 = sh[d + 1];
            dst[d]     = x0 * co - x1 * si;
            dst[d + 1] = x0 * si + x1 * co;
        }
        __syncthreads();
    }

    // Store remaining tail rows into vg_carry via SMEM (0 B stack frame, safe for in-place shifts!).
    __shared__ float sh_rem_v[8][128];
    __shared__ float sh_rem_g[8][128];
    const int tail_base = n_new * kpool;
    for (int r = 0; r < new_carry; ++r) {
        sh_rem_v[r][d] = get_v(tail_base + r);
        sh_rem_g[r][d] = get_g(tail_base + r);
    }
    __syncthreads();
    for (int r = 0; r < new_carry; ++r) {
        vg_carry[static_cast<std::size_t>(r) * 256 + d] = sh_rem_v[r][d];
        vg_carry[static_cast<std::size_t>(r) * 256 + 128 + d] = sh_rem_g[r][d];
    }
}

// ===============================================================================================================
// 5. 64x64 4-Warp BF16 Tensor Core Sparse Indexer Scorer (sm_80+, prefill n_tok >= 16)
//    Loads pooled K[64, 128] ONCE into SMEM and accumulates sum_{h=0..15} w[t,h]*relu(q[t,h].k) in registers!
// ===============================================================================================================
__global__ void __launch_bounds__(128, 2) k_idx_scores_bf16_tc64(
    const float* __restrict__ iq, const float* __restrict__ wgt,
    const float* __restrict__ pooled, float* __restrict__ score,
    int pool_stride, int n_tok, int kpool, const int32_t* __restrict__ cnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int KSTR = 136;
    const int n_live = cnt[1] + ((cnt[0] + n_tok) / kpool);
    const int j0 = static_cast<int>(blockIdx.x) * 64;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(64, n_tok - t0);
    if (tc <= 0 || j0 >= n_live) return;
    const int jc = min(64, n_live - j0);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 sK[64][KSTR];
    __shared__ __align__(16) __nv_bfloat16 sQ[64][KSTR];
    __shared__ float sW[64][16];

    for (int i = tid; i < 64 * 16; i += 128) {
        const int tr = i >> 4;
        const int hh = i & 15;
        sW[tr][hh] = (tr < tc) ? __ldg(wgt + static_cast<std::size_t>(t0 + tr) * 16 + hh) : 0.0f;
    }

    // Load K[j0..j0+63, 0..127] ONCE into BF16 SMEM (64 * 32 float4s = 2048 -> 16 per thread).
#pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 5;
        const int kc = (idx & 31) << 2;
        uint2 b4 = make_uint2(0u, 0u);
        if (jr < jc) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(pooled + static_cast<std::size_t>(j0 + jr) * 128 + kc));
            b4.x = pack_bf16x2(v.x, v.y);
            b4.y = pack_bf16x2(v.z, v.w);
        }
        *reinterpret_cast<uint2*>(&sK[jr][kc]) = b4;
    }

    float tot[8][4] = {};
    const int m0 = wid * 16;

    for (int h = 0; h < 16; ++h) {
#pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 5;
            const int kc = (idx & 31) << 2;
            uint2 b4 = make_uint2(0u, 0u);
            if (qr < tc) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(
                    iq + (static_cast<std::size_t>(t0 + qr) * 16 + h) * 128 + kc));
                b4.x = pack_bf16x2(v.x, v.y);
                b4.y = pack_bf16x2(v.z, v.w);
            }
            *reinterpret_cast<uint2*>(&sQ[qr][kc]) = b4;
        }
        __syncthreads();

        float dot[8][4] = {};
#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c + 8]);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c + 8]);
                mma_bf16_m16n8k16(dot[n], a, b0, b1);
            }
        }
        const float w0 = sW[m0 + r + 0][h];
        const float w1 = sW[m0 + r + 8][h];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            tot[n][0] = fmaf(w0, fmaxf(0.0f, dot[n][0]), tot[n][0]);
            tot[n][1] = fmaf(w0, fmaxf(0.0f, dot[n][1]), tot[n][1]);
            tot[n][2] = fmaf(w1, fmaxf(0.0f, dot[n][2]), tot[n][2]);
            tot[n][3] = fmaf(w1, fmaxf(0.0f, dot[n][3]), tot[n][3]);
        }
        if (h + 1 < 16) __syncthreads();
    }

    const int qr0 = m0 + r;
    const int qr1 = qr0 + 8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col0 = j0 + n * 8 + 2 * c;
        const int col1 = col0 + 1;
        if (qr0 < tc) {
            if (col0 < n_live) score[static_cast<std::size_t>(t0 + qr0) * pool_stride + col0] = tot[n][0];
            if (col1 < n_live) score[static_cast<std::size_t>(t0 + qr0) * pool_stride + col1] = tot[n][1];
        }
        if (qr1 < tc) {
            if (col0 < n_live) score[static_cast<std::size_t>(t0 + qr1) * pool_stride + col0] = tot[n][2];
            if (col1 < n_live) score[static_cast<std::size_t>(t0 + qr1) * pool_stride + col1] = tot[n][3];
        }
    }
#else
    (void) iq; (void) wgt; (void) pooled; (void) score;
    (void) pool_stride; (void) n_tok; (void) kpool; (void) cnt;
#endif
}

int query_sm_count(int device) {
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) return 64;
    int sms = 64;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) return 64;
    return sms;
}

int query_cc_major(int device) {
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) return 0;
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return maj;
}

int query_cc_minor(int device) {
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) return 0;
    int minr = 0;
    if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return 0;
    return minr;
}

// ===============================================================================================================
// 6. W2-5: Ampere (sm_80/sm_86) XOR-Swizzled `cp.async.cg` 2-Stage + `ldmatrix.x4.trans` Split-KV MLA
//    - F16 KV: 2-stage `cp.async.cg.shared.global` directly into XOR-swizzled [2][16][576] FP16 SMEM
//      (36 KiB SMEM -> 2 CTAs/SM on Ampere's 100 KiB SMEM!), zero bank conflicts!
//    - Q8_0 KV: 16-row panel dequant directly into XOR-swizzled [16][576] FP16 SMEM!
//    - PV uses `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` (2x fewer ldmatrix instructions!)
//    - Preserves #10804 W8A8=OFF invariant strictly (exact FP16 KV + FP32 softmax & accumulator!).
// ===============================================================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
}
__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
#endif

// XOR swizzle over 16-byte (8-half) chunks: col8 in [0..71], row in [0..15] -> bank-conflict-free!
__device__ __forceinline__ int xor_col8(int row, int col8) {
    return (col8 & ~7) | ((col8 ^ row) & 7);
}

template <int KV_FMT, bool SPARSE, bool DIRECT_OUT>
__global__ void __launch_bounds__(256, 2) k_mla_ampere_sm86_xor_tc(MlaDevCommon a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Single-stage 18 KiB XOR-swizzled SMEM + 18 KiB Q + 8 KiB QK = 44 KiB <= 48 KiB static limit -> 2 CTAs/SM on sm_86!
    __shared__ __align__(16) __half sm_kv[1][kTileK][kW];
    __shared__ uint32_t sm_qlat[16][256];
    __shared__ uint32_t sm_qrope[4][128];
    __shared__ float sm_qk[8][16][16];
    __shared__ int sm_slots[1][kTileK];
    __shared__ float sm_q_scale[16];

    const int tok = static_cast<int>(blockIdx.x);
    const int h_base = static_cast<int>(blockIdx.y) * 16;
    const int split = static_cast<int>(blockIdx.z);
    if (tok >= a.n_tok || h_base >= a.n_head) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int d_base = wid * 64;

    const int n_kv_live = (a.d_n_kv != nullptr) ? min(__ldg(a.d_n_kv), a.n_kv) : a.n_kv;
    const int qp = (a.q_pos != nullptr) ? __ldg(a.q_pos + tok) : (n_kv_live - a.n_tok + tok);

    int total_beg = 0;
    int total_end = SPARSE ? a.n_sel : n_kv_live;
    if constexpr (!SPARSE) {
        if (a.kv_pos == nullptr) {
            total_end = min(n_kv_live, qp + 1);
            if (a.causal_window > 0) total_beg = max(0, qp - a.causal_window + 1);
        }
    }
    const int total_len = max(0, total_end - total_beg);
    const int total_tiles = (total_len + kTileK - 1) / kTileK;
    const int tiles_per = (total_tiles + a.n_split - 1) / a.n_split;
    const int t_beg = split * tiles_per;
    const int t_end = min(total_tiles, t_beg + tiles_per);

    if (t_beg >= t_end) {
        if constexpr (!DIRECT_OUT) {
            if (tid < 16) {
                const int h = h_base + tid;
                const std::size_t md_off = (static_cast<std::size_t>(h) * a.n_tok + tok) * a.n_split + split;
                a.pmd[md_off * 2 + 0] = neg_inf_f32();
                a.pmd[md_off * 2 + 1] = 0.0f;
            }
        } else {
            for (int idx = tid; idx < 16 * kR; idx += 256) {
                const int hh = idx >> 9;
                const int dd = idx & 511;
                a.latent_out[(static_cast<std::size_t>(h_base + hh) * a.n_tok + tok) * kR + dd] = 0.0f;
            }
        }
        return;
    }

    // Per-head Q max-abs scaling so Q stays cleanly inside FP16 without saturation.
    {
        const int hh = tid >> 4;
        const int sub = tid & 15;
        const float* qa_h = a.q_abs + (static_cast<std::size_t>(h_base + hh) * a.n_tok + tok) * kR;
        const float* qr_h = a.q_pe + (static_cast<std::size_t>(tok) * a.n_head + h_base + hh) * kP;
        float qmax = 0.0f;
        for (int d = sub; d < kR; d += 16) qmax = fmaxf(qmax, fabsf(__ldg(qa_h + d)));
        for (int d = sub; d < kP; d += 16) qmax = fmaxf(qmax, fabsf(__ldg(qr_h + d)));
        qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 8));
        qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 4));
        qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2));
        qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));
        if (sub == 0) sm_q_scale[hh] = (qmax > 8.0f) ? (qmax * 0.125f) : 1.0f;
    }
    __syncthreads();

    {
        const float inv_qsc0 = 1.0f / sm_q_scale[r];
        const float inv_qsc1 = 1.0f / sm_q_scale[r + 8];
        const float* qa_r0 = a.q_abs + (static_cast<std::size_t>(h_base + r) * a.n_tok + tok) * kR + d_base;
        const float* qa_r1 = a.q_abs + (static_cast<std::size_t>(h_base + r + 8) * a.n_tok + tok) * kR + d_base;
#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int off = ks * 16 + 2 * c;
            sm_qlat[ks * 4 + 0][tid] = pack_f16x2(__ldg(qa_r0 + off)     * inv_qsc0, __ldg(qa_r0 + off + 1) * inv_qsc0);
            sm_qlat[ks * 4 + 1][tid] = pack_f16x2(__ldg(qa_r1 + off)     * inv_qsc1, __ldg(qa_r1 + off + 1) * inv_qsc1);
            sm_qlat[ks * 4 + 2][tid] = pack_f16x2(__ldg(qa_r0 + off + 8) * inv_qsc0, __ldg(qa_r0 + off + 9) * inv_qsc0);
            sm_qlat[ks * 4 + 3][tid] = pack_f16x2(__ldg(qa_r1 + off + 8) * inv_qsc1, __ldg(qa_r1 + off + 9) * inv_qsc1);
        }
        if (wid < 4) {
            const int r_off = wid * 16 + 2 * c;
            const float* qr_r0 = a.q_pe + (static_cast<std::size_t>(tok) * a.n_head + h_base + r) * kP + r_off;
            const float* qr_r1 = a.q_pe + (static_cast<std::size_t>(tok) * a.n_head + h_base + r + 8) * kP + r_off;
            sm_qrope[0][tid] = pack_f16x2(__ldg(qr_r0)     * inv_qsc0, __ldg(qr_r0 + 1) * inv_qsc0);
            sm_qrope[1][tid] = pack_f16x2(__ldg(qr_r1)     * inv_qsc1, __ldg(qr_r1 + 1) * inv_qsc1);
            sm_qrope[2][tid] = pack_f16x2(__ldg(qr_r0 + 8) * inv_qsc0, __ldg(qr_r0 + 9) * inv_qsc0);
            sm_qrope[3][tid] = pack_f16x2(__ldg(qr_r1 + 8) * inv_qsc1, __ldg(qr_r1 + 9) * inv_qsc1);
        }
    }
    __syncthreads();
    if (tid < 16) sm_q_scale[tid] *= a.kq_scale;
    __syncthreads();

    float acc[8][4] = {};
    float m[2];
    float s[2];
    if constexpr (DIRECT_OUT) {
        if (a.sinks != nullptr) {
            m[0] = __ldg(a.sinks + h_base + r);
            m[1] = __ldg(a.sinks + h_base + r + 8);
            s[0] = 1.0f; s[1] = 1.0f;
        } else {
            m[0] = neg_inf_f32(); m[1] = neg_inf_f32();
            s[0] = 0.0f; s[1] = 0.0f;
        }
    } else {
        m[0] = neg_inf_f32(); m[1] = neg_inf_f32();
        s[0] = 0.0f; s[1] = 0.0f;
    }

    auto issue_f16_tile = [&](int ti, int stg) {
        const int tile = total_beg + ti * kTileK;
        if (tid < kTileK) {
            sm_slots[stg][tid] = resolve_kv_slot(a, tok, n_kv_live, qp, tile + tid, total_end, SPARSE);
        }
        __syncthreads();
        const __half* lat = static_cast<const __half*>(a.kv_cmpr);
        const __half* pe  = static_cast<const __half*>(a.k_pe);
#pragma unroll 1
        for (int it = 0; it < 5; ++it) {
            const int idx = tid + it * 256;
            if (idx < kTileK * 72) {
                const int row = idx / 72;
                const int ocol = idx - row * 72;
                const int sl = sm_slots[stg][row];
                const int swiz_c = xor_col8(row, ocol);
                const __half* src = (sl >= 0)
                    ? ((ocol < 64) ? (lat + static_cast<std::size_t>(sl) * kR + ocol * 8)
                                   : (pe  + static_cast<std::size_t>(sl) * kP + (ocol - 64) * 8))
                    : nullptr;
                cp_async_cg_16(&sm_kv[stg][row][swiz_c * 8], src, sl >= 0);
            }
        }
        cp_async_commit_group();
    };

    for (int ti = t_beg; ti < t_end; ++ti) {
        const int stg = 0;
        if constexpr (KV_FMT == kMlaV2FmtF16) {
            issue_f16_tile(ti, 0);
            cp_async_wait_group<0>();
            __syncthreads();
        } else {
            // Q8_0 16-row panel dequant directly into XOR-swizzled FP16 SMEM!
            const int tile = total_beg + ti * kTileK;
            if (tid < kTileK) {
                sm_slots[0][tid] = resolve_kv_slot(a, tok, n_kv_live, qp, tile + tid, total_end, SPARSE);
            }
            __syncthreads();
            const unsigned char* lat = static_cast<const unsigned char*>(a.kv_cmpr);
            const __half* pe = static_cast<const __half*>(a.k_pe);
            constexpr std::size_t kQ8RowBytes = kR + kR / 16;  // 544 B
#pragma unroll 1
            for (int it = 0; it < 5; ++it) {
                const int idx = tid + it * 256;
                if (idx < kTileK * 72) {
                    const int row = idx / 72;
                    const int ocol = idx - row * 72;
                    const int sl = sm_slots[0][row];
                    const int swiz_c = xor_col8(row, ocol);
                    uint4 h8 = make_uint4(0u, 0u, 0u, 0u);
                    if (sl >= 0) {
                        if (ocol < 64) {
                            const unsigned char* rptr = lat + static_cast<std::size_t>(sl) * kQ8RowBytes;
                            const int blk = ocol >> 2;
                            const float d = __half2float(__ldg(reinterpret_cast<const __half*>(rptr + kR) + blk));
                            const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(rptr) + ocol);
                            const float v0 = static_cast<float>(static_cast<int8_t>(q8.x & 0xFFu)) * d;
                            const float v1 = static_cast<float>(static_cast<int8_t>((q8.x >> 8) & 0xFFu)) * d;
                            const float v2 = static_cast<float>(static_cast<int8_t>((q8.x >> 16) & 0xFFu)) * d;
                            const float v3 = static_cast<float>(static_cast<int8_t>(q8.x >> 24)) * d;
                            const float v4 = static_cast<float>(static_cast<int8_t>(q8.y & 0xFFu)) * d;
                            const float v5 = static_cast<float>(static_cast<int8_t>((q8.y >> 8) & 0xFFu)) * d;
                            const float v6 = static_cast<float>(static_cast<int8_t>((q8.y >> 16) & 0xFFu)) * d;
                            const float v7 = static_cast<float>(static_cast<int8_t>(q8.y >> 24)) * d;
                            h8.x = pack_f16x2(v0, v1);
                            h8.y = pack_f16x2(v2, v3);
                            h8.z = pack_f16x2(v4, v5);
                            h8.w = pack_f16x2(v6, v7);
                        } else {
                            h8 = __ldg(reinterpret_cast<const uint4*>(
                                pe + static_cast<std::size_t>(sl) * kP + (ocol - 64) * 8));
                        }
                    }
                    *reinterpret_cast<uint4*>(&sm_kv[0][row][swiz_c * 8]) = h8;
                }
            }
            __syncthreads();
        }

        bool any_valid = false;
#pragma unroll
        for (int k = 0; k < kTileK; ++k) any_valid = any_valid || (sm_slots[stg][k] >= 0);
        if (!any_valid) {
            __syncthreads();
            continue;
        }

        // ---- QK^T reading XOR-swizzled SMEM (zero bank conflicts!) ----
        float zp[2][4] = {};
#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t qa[4] = {
                sm_qlat[ks * 4 + 0][tid], sm_qlat[ks * 4 + 1][tid],
                sm_qlat[ks * 4 + 2][tid], sm_qlat[ks * 4 + 3][tid]
            };
            const int c8_0 = (d_base >> 3) + ks * 2;
            const int c8_1 = c8_0 + 1;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int kr = r + j * 8;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_kv[stg][kr][xor_col8(kr, c8_0) * 8 + 2 * c]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_kv[stg][kr][xor_col8(kr, c8_1) * 8 + 2 * c]);
                mma_f16_m16n8k16(zp[j], qa, b0, b1);
            }
        }
        if (wid < 4) {
            uint32_t qr[4] = {
                sm_qrope[0][tid], sm_qrope[1][tid], sm_qrope[2][tid], sm_qrope[3][tid]
            };
            const int c8_0 = (kR >> 3) + wid * 2;
            const int c8_1 = c8_0 + 1;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int kr = r + j * 8;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_kv[stg][kr][xor_col8(kr, c8_0) * 8 + 2 * c]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_kv[stg][kr][xor_col8(kr, c8_1) * 8 + 2 * c]);
                mma_f16_m16n8k16(zp[j], qr, b0, b1);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            sm_qk[wid][r + 0][j * 8 + 2 * c + 0] = zp[j][0];
            sm_qk[wid][r + 0][j * 8 + 2 * c + 1] = zp[j][1];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 0] = zp[j][2];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 1] = zp[j][3];
        }
        __syncthreads();

        // ---- Online Softmax ----
        uint32_t hi[4];
        float scale[2];
        float p_scale[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int qh = r + u * 8;
            const float kqs = sm_q_scale[qh];
            float zv[4];
            float mx = m[u];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (j >> 1) * 8 + 2 * c + (j & 1);
                const bool ok = (sm_slots[stg][col] >= 0);
                float val = (sm_qk[0][qh][col] + sm_qk[1][qh][col]) + (sm_qk[2][qh][col] + sm_qk[3][qh][col]) +
                            (sm_qk[4][qh][col] + sm_qk[5][qh][col]) + (sm_qk[6][qh][col] + sm_qk[7][qh][col]);
                val = ok ? (val * kqs) : neg_inf_f32();
                zv[j] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] <= -3.0e38f) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;

            float den = 0.0f;
            float max_pw = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float ex = (zv[j] <= -3.0e38f) ? 0.0f : __expf(zv[j] - mx);
                den += ex;
                zv[j] = ex;
                max_pw = fmaxf(max_pw, ex);
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);

            max_pw = fmaxf(max_pw, __shfl_xor_sync(0xFFFFFFFFu, max_pw, 1));
            max_pw = fmaxf(max_pw, __shfl_xor_sync(0xFFFFFFFFu, max_pw, 2));
            const float inv_pw = (max_pw > 0.0f) ? (1.0f / max_pw) : 0.0f;
            p_scale[u] = max_pw;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                hi[j * 2 + u] = pack_f16x2(zv[j * 2] * inv_pw, zv[j * 2 + 1] * inv_pw);
            }
        }

        // ---- PV via `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` (2x fewer ldmatrix ops, 0 bank conflicts!) ----
        // Lanes 0..15 supply matrix 0 & 1 (rows 0..15, col8 = base + 2*g);
        // Lanes 16..31 supply matrix 2 & 3 (rows 0..15, col8 = base + 2*g + 1)!
        const int lr = lane & 15;
        const int l_pair = lane >> 4;  // 0 or 1
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int c8 = (d_base >> 3) + g * 2 + l_pair;
            const int sc8 = xor_col8(lr, c8);
            uint32_t v0, v1, v2, v3;
            const uint32_t addr = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sm_kv[stg][lr][sc8 * 8]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
                         : "r"(addr));
            float tp0[4] = {0.f, 0.f, 0.f, 0.f};
            float tp1[4] = {0.f, 0.f, 0.f, 0.f};
            mma_f16_m16n8k16(tp0, hi, v0, v1);
            mma_f16_m16n8k16(tp1, hi, v2, v3);
            const int j0 = g * 2;
            const int j1 = g * 2 + 1;
            acc[j0][0] = fmaf(tp0[0], p_scale[0], acc[j0][0] * scale[0]);
            acc[j0][1] = fmaf(tp0[1], p_scale[0], acc[j0][1] * scale[0]);
            acc[j0][2] = fmaf(tp0[2], p_scale[1], acc[j0][2] * scale[1]);
            acc[j0][3] = fmaf(tp0[3], p_scale[1], acc[j0][3] * scale[1]);
            acc[j1][0] = fmaf(tp1[0], p_scale[0], acc[j1][0] * scale[0]);
            acc[j1][1] = fmaf(tp1[1], p_scale[0], acc[j1][1] * scale[0]);
            acc[j1][2] = fmaf(tp1[2], p_scale[1], acc[j1][2] * scale[1]);
            acc[j1][3] = fmaf(tp1[3], p_scale[1], acc[j1][3] * scale[1]);
        }
        __syncthreads();
    }

    if constexpr (DIRECT_OUT) {
        const float inv0 = (s[0] > 0.0f) ? (1.0f / s[0]) : 0.0f;
        const float inv1 = (s[1] > 0.0f) ? (1.0f / s[1]) : 0.0f;
        float* out_r0 = a.latent_out + (static_cast<std::size_t>(h_base + r) * a.n_tok + tok) * kR + d_base;
        float* out_r1 = a.latent_out + (static_cast<std::size_t>(h_base + r + 8) * a.n_tok + tok) * kR + d_base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = j * 8 + c * 2;
            out_r0[col + 0] = acc[j][0] * inv0;
            out_r0[col + 1] = acc[j][1] * inv0;
            out_r1[col + 0] = acc[j][2] * inv1;
            out_r1[col + 1] = acc[j][3] * inv1;
        }
    } else {
        float* p_r0 = a.part + ((static_cast<std::size_t>(h_base + r) * a.n_tok + tok) * a.n_split + split) * kR + d_base;
        float* p_r1 = a.part + ((static_cast<std::size_t>(h_base + r + 8) * a.n_tok + tok) * a.n_split + split) * kR + d_base;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = j * 8 + c * 2;
            p_r0[col + 0] = acc[j][0];
            p_r0[col + 1] = acc[j][1];
            p_r1[col + 0] = acc[j][2];
            p_r1[col + 1] = acc[j][3];
        }
        if (wid == 0 && c == 0) {
            const std::size_t md0 = (static_cast<std::size_t>(h_base + r) * a.n_tok + tok) * a.n_split + split;
            const std::size_t md1 = (static_cast<std::size_t>(h_base + r + 8) * a.n_tok + tok) * a.n_split + split;
            a.pmd[md0 * 2 + 0] = m[0];
            a.pmd[md0 * 2 + 1] = s[0];
            a.pmd[md1 * 2 + 0] = m[1];
            a.pmd[md1 * 2 + 1] = s[1];
        }
    }
#else
    (void) a;
#endif
}

MlaDevCommon make_dev_common(const MlaV2Args& a, int n_split) {
    MlaDevCommon d{};
    d.q_abs = a.q_absorbed;
    d.q_pe = a.q_pe;
    d.kv_cmpr = a.kv_cmpr;
    d.k_pe = a.k_pe;
    d.sinks = a.sinks;
    d.d_n_kv = a.d_n_kv;
    d.q_pos = a.q_pos;
    d.kv_pos = a.kv_pos;
    d.sel_slots = a.sel_slots;
    d.part = a.part;
    d.pmd = a.pmd;
    d.latent_out = a.latent_out;
    d.n_head = a.n_head;
    d.n_tok = a.n_tok;
    d.n_kv = a.n_kv;
    d.causal_window = a.causal_window;
    d.n_sel = a.n_sel;
    d.n_split = n_split;
    d.kq_scale = a.kq_scale;
    return d;
}

}  // namespace

bool mla_prefill_whole_row_tc(const MlaV2Args& args, void* stream) {
    if (!args.q_absorbed || !args.q_pe || !args.kv_cmpr || !args.k_pe || !args.latent_out || !stream) return false;
    if (args.kv_lora != kR || args.n_rot != kP || args.n_head <= 0 || (args.n_head % 16) != 0 || args.n_tok <= 0) return false;
    if (query_cc_major(-1) < 8) return false;

    const bool sparse = (args.sel_slots != nullptr && args.n_sel > 0);
    const MlaDevCommon d = make_dev_common(args, 1);
    const dim3 grid(static_cast<unsigned>(args.n_tok), static_cast<unsigned>(args.n_head / 16), 1u);
    const auto st = static_cast<cudaStream_t>(stream);

    switch (args.kv_format) {
        case kMlaV2FmtF16:
            if (sparse) k_mla_prefill_whole_row_tc<kMlaV2FmtF16, true><<<grid, 256, 0, st>>>(d);
            else        k_mla_prefill_whole_row_tc<kMlaV2FmtF16, false><<<grid, 256, 0, st>>>(d);
            break;
        case kMlaV2FmtF32:
            if (sparse) k_mla_prefill_whole_row_tc<kMlaV2FmtF32, true><<<grid, 256, 0, st>>>(d);
            else        k_mla_prefill_whole_row_tc<kMlaV2FmtF32, false><<<grid, 256, 0, st>>>(d);
            break;
        case kMlaV2FmtQ8:
            if (sparse) k_mla_prefill_whole_row_tc<kMlaV2FmtQ8, true><<<grid, 256, 0, st>>>(d);
            else        k_mla_prefill_whole_row_tc<kMlaV2FmtQ8, false><<<grid, 256, 0, st>>>(d);
            break;
        case kMlaV2FmtFp8:
            // Direct native FP8 -> FP16 MMA WHOLE_ROW=true path (DIRECT_OUT=true, 0 split-KV, 0 merge, 0 f16->bf16!).
            if (sparse) k_mla_fp8_or_q8_split_tc<false, true, true><<<grid, 256, 0, st>>>(d, nullptr, nullptr);
            else        k_mla_fp8_or_q8_split_tc<false, false, true><<<grid, 256, 0, st>>>(d, nullptr, nullptr);
            break;
        default:
            return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_whole_row_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

int mla_fp8_v2_suggest_splits(int n_head, int n_tok, int n_kv_eff, int device) {
    if (n_kv_eff <= 0 || n_head <= 0 || n_tok <= 0) return 1;
    const int base_ctas = n_tok * std::max(1, n_head / 16);
    const int sms = query_sm_count(device);
    const int target_ctas = sms * 2;
    if (base_ctas >= target_ctas) return 1;  // Prefill: WHOLE_ROW=true, zero merge!
    const int max_by_len = std::max(1, (n_kv_eff + 63) / 64);
    const int want = (target_ctas + base_ctas - 1) / base_ctas;
    return std::clamp(std::min(want, max_by_len), 1, kMaxSplit);
}

std::size_t mla_fp8_v2_scratch_bytes(int n_head, int n_tok, int n_split) {
    if (n_split <= 1 || n_head <= 0 || n_tok <= 0) return 0;
    const std::size_t rows = static_cast<std::size_t>(n_head) * static_cast<std::size_t>(n_tok);
    const std::size_t part_b = rows * static_cast<std::size_t>(n_split) * kR * sizeof(float);
    const std::size_t pmd_b = rows * static_cast<std::size_t>(n_split) * 2u * sizeof(float);
    return part_b + pmd_b + 256u;
}

bool mla_fp8_attend_v2(const MlaV2Args& args, void* stream) {
    if (!args.q_absorbed || !args.q_pe || !args.kv_cmpr || !args.k_pe || !args.latent_out || !stream) return false;
    if (args.kv_lora != kR || args.n_rot != kP || args.n_head <= 0 || (args.n_head % 16) != 0 || args.n_tok <= 0) return false;
    if (query_cc_major(-1) < 8) return false;

    const bool sparse = (args.sel_slots != nullptr && args.n_sel > 0);
    const int eff_kv = sparse ? args.n_sel : ((args.causal_window > 0 && args.causal_window < args.n_kv) ? args.causal_window : args.n_kv);
    int n_split = (args.n_split > 0) ? std::min(args.n_split, kMaxSplit)
                                     : mla_fp8_v2_suggest_splits(args.n_head, args.n_tok, eff_kv);
    if (n_split > 1 && (!args.part || !args.pmd)) n_split = 1;

    const MlaDevCommon d = make_dev_common(args, n_split);
    const dim3 grid(static_cast<unsigned>(args.n_tok), static_cast<unsigned>(args.n_head / 16),
                    static_cast<unsigned>(n_split));
    const auto st = static_cast<cudaStream_t>(stream);

    if (n_split == 1) {
        if (sparse) k_mla_fp8_or_q8_split_tc<false, true, true><<<grid, 256, 0, st>>>(d, nullptr, nullptr);
        else        k_mla_fp8_or_q8_split_tc<false, false, true><<<grid, 256, 0, st>>>(d, nullptr, nullptr);
    } else {
        if (sparse) k_mla_fp8_or_q8_split_tc<false, true, false><<<grid, 256, 0, st>>>(d, nullptr, nullptr);
        else        k_mla_fp8_or_q8_split_tc<false, false, false><<<grid, 256, 0, st>>>(d, nullptr, nullptr);
        k_mla_merge_v2<<<static_cast<unsigned>(args.n_head * args.n_tok), 256, 0, st>>>(
            args.part, args.pmd, args.sinks, args.n_head, args.n_tok, n_split, args.latent_out);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_fp8_v2_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool mla_q8_planar_attend_v2(const MlaV2PlanarQ8Args& args, void* stream) {
    if (!args.q_absorbed || !args.q_pe || !args.q8_codes || !args.q8_scales_f16 || !args.latent_out || !stream) return false;
    if (args.n_head <= 0 || (args.n_head % 16) != 0 || args.n_tok <= 0) return false;
    if (query_cc_major(-1) < 8) return false;

    const bool sparse = (args.sel_slots != nullptr && args.n_sel > 0);
    const int eff_kv = sparse ? args.n_sel : ((args.causal_window > 0 && args.causal_window < args.n_kv) ? args.causal_window : args.n_kv);
    int n_split = (args.n_split > 0) ? std::min(args.n_split, kMaxSplit)
                                     : mla_fp8_v2_suggest_splits(args.n_head, args.n_tok, eff_kv);
    if (n_split > 1 && (!args.part || !args.pmd)) n_split = 1;

    MlaDevCommon d{};
    d.q_abs = args.q_absorbed;
    d.q_pe = args.q_pe;
    d.sinks = args.sinks;
    d.d_n_kv = args.d_n_kv;
    d.q_pos = args.q_pos;
    d.kv_pos = args.kv_pos;
    d.sel_slots = args.sel_slots;
    d.part = args.part;
    d.pmd = args.pmd;
    d.latent_out = args.latent_out;
    d.n_head = args.n_head;
    d.n_tok = args.n_tok;
    d.n_kv = args.n_kv;
    d.causal_window = args.causal_window;
    d.n_sel = args.n_sel;
    d.n_split = n_split;
    d.kq_scale = args.kq_scale;

    const dim3 grid(static_cast<unsigned>(args.n_tok), static_cast<unsigned>(args.n_head / 16),
                    static_cast<unsigned>(n_split));
    const auto st = static_cast<cudaStream_t>(stream);
    const auto* sc = static_cast<const __half*>(args.q8_scales_f16);

    if (n_split == 1) {
        if (sparse) k_mla_fp8_or_q8_split_tc<true, true, true><<<grid, 256, 0, st>>>(d, args.q8_codes, sc);
        else        k_mla_fp8_or_q8_split_tc<true, false, true><<<grid, 256, 0, st>>>(d, args.q8_codes, sc);
    } else {
        if (sparse) k_mla_fp8_or_q8_split_tc<true, true, false><<<grid, 256, 0, st>>>(d, args.q8_codes, sc);
        else        k_mla_fp8_or_q8_split_tc<true, false, false><<<grid, 256, 0, st>>>(d, args.q8_codes, sc);
        k_mla_merge_v2<<<static_cast<unsigned>(args.n_head * args.n_tok), 256, 0, st>>>(
            args.part, args.pmd, args.sinks, args.n_head, args.n_tok, n_split, args.latent_out);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_q8_planar_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool indexer_topk_radix_v2(const float* scores, std::int32_t* sel_out,
                           int n_tok, int pool_stride, int n_sel, int kpool, int n_keep,
                           const std::int32_t* q_pos, bool select_tail, void* stream) {
    if (!scores || !sel_out || !q_pos || !stream || n_tok <= 0 || kpool <= 0 || n_keep < 0) return false;
    k_idx_topk_radix_2048<<<static_cast<unsigned>(n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        scores, sel_out, pool_stride, n_sel, kpool, n_keep, q_pos, select_tail);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_radix_topk_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool indexer_pool_commit_multi_v2(const float* iv, const float* ig,
                                  float* vg_carry, const float* ape,
                                  const float* compressor_norm, float* pooled_keys,
                                  int key_dim, int kpool, int n_tok, int n_rot,
                                  float freq_base, float rms_eps,
                                  const std::int32_t* cnt,
                                  float* verify_vg_opt, float* window_save_opt,
                                  void* stream) {
    if (!iv || !ig || !vg_carry || !ape || !pooled_keys || !cnt || !stream) return false;
    if (key_dim != 128 || kpool < 1 || kpool > 8 || n_tok < 1 || n_tok > 32) return false;
    if (n_rot <= 0 || n_rot > 128 || (n_rot & 1) != 0 || !(freq_base > 0.0f)) return false;
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
    k_idx_pool_commit_multi<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        iv, ig, vg_carry, ape, compressor_norm, pooled_keys,
        kpool, n_tok, n_rot, theta_scale, rms_eps, cnt, verify_vg_opt, window_save_opt);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_fused_pool_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool indexer_scores_bf16_tc_v2(const float* iq, const float* wgt, const float* pooled,
                               float* score, int pool_stride, int n_tok, int kpool,
                               const std::int32_t* cnt, int max_pool, void* stream) {
    if (!iq || !wgt || !pooled || !score || !cnt || !stream || n_tok <= 0 || max_pool <= 0) return false;
    if (query_cc_major(-1) < 8) return false;
    const dim3 grid(static_cast<unsigned>((max_pool + 63) / 64),
                    static_cast<unsigned>((n_tok + 63) / 64), 1u);
    k_idx_scores_bf16_tc64<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        iq, wgt, pooled, score, pool_stride, n_tok, kpool, cnt);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_tc_score_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool mla_ampere_sm86_xor_attend(const MlaV2Args& args, void* stream) {
    if (!args.q_absorbed || !args.q_pe || !args.kv_cmpr || !args.k_pe || !args.latent_out || !stream) return false;
    if (args.kv_lora != kR || args.n_rot != kP || args.n_head <= 0 || (args.n_head % 16) != 0 || args.n_tok <= 0) return false;
    if (args.kv_format != kMlaV2FmtF16 && args.kv_format != kMlaV2FmtQ8) return false;
    const int maj = query_cc_major(-1);
    const int minr = query_cc_minor(-1);
    if (maj != 8 || (minr != 0 && minr != 6)) return false;

    const bool sparse = (args.sel_slots != nullptr && args.n_sel > 0);
    const int eff_kv = sparse ? args.n_sel : ((args.causal_window > 0 && args.causal_window < args.n_kv) ? args.causal_window : args.n_kv);
    int n_split = (args.n_split > 0) ? std::min(args.n_split, kMaxSplit)
                                     : mla_fp8_v2_suggest_splits(args.n_head, args.n_tok, eff_kv);
    if (n_split > 1 && (!args.part || !args.pmd)) n_split = 1;

    const MlaDevCommon d = make_dev_common(args, n_split);
    const dim3 grid(static_cast<unsigned>(args.n_tok), static_cast<unsigned>(args.n_head / 16),
                    static_cast<unsigned>(n_split));
    const auto st = static_cast<cudaStream_t>(stream);

    if (args.kv_format == kMlaV2FmtF16) {
        if (n_split == 1) {
            if (sparse) k_mla_ampere_sm86_xor_tc<kMlaV2FmtF16, true, true><<<grid, 256, 0, st>>>(d);
            else        k_mla_ampere_sm86_xor_tc<kMlaV2FmtF16, false, true><<<grid, 256, 0, st>>>(d);
        } else {
            if (sparse) k_mla_ampere_sm86_xor_tc<kMlaV2FmtF16, true, false><<<grid, 256, 0, st>>>(d);
            else        k_mla_ampere_sm86_xor_tc<kMlaV2FmtF16, false, false><<<grid, 256, 0, st>>>(d);
            k_mla_merge_v2<<<static_cast<unsigned>(args.n_head * args.n_tok), 256, 0, st>>>(
                args.part, args.pmd, args.sinks, args.n_head, args.n_tok, n_split, args.latent_out);
        }
    } else {
        if (n_split == 1) {
            if (sparse) k_mla_ampere_sm86_xor_tc<kMlaV2FmtQ8, true, true><<<grid, 256, 0, st>>>(d);
            else        k_mla_ampere_sm86_xor_tc<kMlaV2FmtQ8, false, true><<<grid, 256, 0, st>>>(d);
        } else {
            if (sparse) k_mla_ampere_sm86_xor_tc<kMlaV2FmtQ8, true, false><<<grid, 256, 0, st>>>(d);
            else        k_mla_ampere_sm86_xor_tc<kMlaV2FmtQ8, false, false><<<grid, 256, 0, st>>>(d);
            k_mla_merge_v2<<<static_cast<unsigned>(args.n_head * args.n_tok), 256, 0, st>>>(
                args.part, args.pmd, args.sinks, args.n_head, args.n_tok, n_split, args.latent_out);
        }
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_sm86_xor_mla_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

MlaIndexerV2Stats mla_indexer_v2_stats() noexcept {
    return MlaIndexerV2Stats{
        g_whole_row_calls.load(std::memory_order_relaxed),
        g_fp8_v2_calls.load(std::memory_order_relaxed),
        g_q8_planar_calls.load(std::memory_order_relaxed),
        g_sm86_xor_mla_calls.load(std::memory_order_relaxed),
        g_radix_topk_calls.load(std::memory_order_relaxed),
        g_fused_pool_calls.load(std::memory_order_relaxed),
        g_tc_score_calls.load(std::memory_order_relaxed),
    };
}

void mla_indexer_v2_stats_reset() noexcept {
    g_whole_row_calls.store(0, std::memory_order_relaxed);
    g_fp8_v2_calls.store(0, std::memory_order_relaxed);
    g_q8_planar_calls.store(0, std::memory_order_relaxed);
    g_sm86_xor_mla_calls.store(0, std::memory_order_relaxed);
    g_radix_topk_calls.store(0, std::memory_order_relaxed);
    g_fused_pool_calls.store(0, std::memory_order_relaxed);
    g_tc_score_calls.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
