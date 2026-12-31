// src/prefill/gemm_mxfp8.cuh - Clean-room MIT Blackwell (sm_120 / sm_121) cuBLASLt MXFP8 (VEC32_UE8M0) dense prefill.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// v2 High-Throughput Edition:
//   - Single-slab VRAM bump allocator for cached (W_fp8, SW) weights (0 cudaMalloc calls during prefill!);
//   - Direct GGUF -> MXFP8 fused dequant kernels for Q8_0 and Q6_K (eliminates dequant_f16 intermediate write!);
//   - Shape gate: q4_lite can include its 256-row HC down projection; other geometries retain N >= 1024.
#pragma once

#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include <mutex>
#endif
#include <unordered_map>
#include <vector>

namespace strata::prefill::mxfp8 {

__device__ __forceinline__ size_t sf_swizzle_off(int r, int kb, int kb_pad) {
    const int rt = r >> 7;
    const int rm = r & 127;
    const int kt = kb >> 2;
    const int rk = kb & 3;
    const int outer_m = rm & 31;
    const int inner_m = rm >> 5;
    return ((size_t) rt * (size_t) (kb_pad >> 2) + (size_t) kt) * 512u + (size_t) outer_m * 16u +
           (size_t) inner_m * 4u + (size_t) rk;
}

__device__ __forceinline__ void amax_to_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = (int) ((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = (uint8_t) (e + 127);
        inv = __uint_as_float((uint32_t) (127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}

__device__ __forceinline__ uint16_t cvt_e4m3x2_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
#else
    return __nv_fp8x2_e4m3(make_float2(a, b)).__x;
#endif
}

__device__ __forceinline__ void split_scale_ue8m0(float scale, uint8_t& ue8m0, float& m_d) {
    const float a = fabsf(scale);
    const uint32_t u = __float_as_uint(a);
    const uint32_t exp_b = (u >> 23) & 0xFFu;
    if (exp_b == 0u || exp_b == 255u) {
        ue8m0 = 1u;
        m_d = 0.0f;
        return;
    }
    ue8m0 = (uint8_t) exp_b;
    const uint32_t sign_bit = __float_as_uint(scale) & 0x80000000u;
    m_d = __uint_as_float(sign_bit | (u & 0x007FFFFFu) | 0x3F800000u);
}

// Vectorized 4-threads-per-32-element block (8x FP16/BF16 via LDG.128 -> 8x E4M3 via STG.64, 2D grid = 0 div64):
template <bool IS_BF16>
__global__ void __launch_bounds__(256) quant_16_to_mxfp8_kernel(const uint16_t* __restrict__ in, int rows,
                                                                int rows_fp8, int rows_pad,
                                                                int K, int nb, int kb_pad,
                                                                uint8_t* __restrict__ out_fp8,
                                                                uint8_t* __restrict__ out_sf) {
    const int tid = threadIdx.x;
    const int blk_in_cta = tid >> 2;  // 0..63 blocks of 32 elements per CTA
    const int sub = tid & 3;          // 0..3: 8 elements per thread!
    const int kb = (int) blockIdx.y * 64 + blk_in_cta;
    const int r = (int) blockIdx.x;
    if (r >= rows_pad || kb >= kb_pad) return;

    if (r >= rows || kb >= nb) {
        if (r < rows_fp8 && kb < nb) {
            *reinterpret_cast<uint2*>(out_fp8 + (size_t) r * (size_t) K + (size_t) kb * 32u + (size_t) sub * 8u) =
                make_uint2(0u, 0u);
        }
        if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = 0x7Fu;
        return;
    }

    const size_t base = (size_t) r * (size_t) K + (size_t) kb * 32u + (size_t) sub * 8u;
    const uint4 raw4 = __ldg(reinterpret_cast<const uint4*>(in + base));
    const uint32_t w[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
    float v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (IS_BF16) {
            v[2 * i + 0] = __uint_as_float((w[i] & 0xFFFFu) << 16);
            v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
        } else {
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
            v[2 * i + 0] = f2.x;
            v[2 * i + 1] = f2.y;
        }
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * i + 0]), fabsf(v[2 * i + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0 = 1u;
    float inv = 0.0f;
    amax_to_ue8m0(amax, ue8m0, inv);

    const uint16_t p0 = cvt_e4m3x2_f32(v[0] * inv, v[1] * inv);
    const uint16_t p1 = cvt_e4m3x2_f32(v[2] * inv, v[3] * inv);
    const uint16_t p2 = cvt_e4m3x2_f32(v[4] * inv, v[5] * inv);
    const uint16_t p3 = cvt_e4m3x2_f32(v[6] * inv, v[7] * inv);
    const uint2 pk = make_uint2((uint32_t) p0 | ((uint32_t) p1 << 16), (uint32_t) p2 | ((uint32_t) p3 << 16));
    *reinterpret_cast<uint2*>(out_fp8 + base) = pk;
    if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
}

// Vectorized 4-threads-per-32-element Q8_0 (34B) -> MXFP8 (8x STG.64, 2D grid = 0 div64):
__global__ void __launch_bounds__(256) dequant_q8_0_to_mxfp8_kernel(const uint8_t* __restrict__ w, int rows, int rows_pad,
                                                                    int K, int nb, int kb_pad,
                                                                    uint8_t* __restrict__ out_fp8,
                                                                    uint8_t* __restrict__ out_sf) {
    const int tid = threadIdx.x;
    const int blk_in_cta = tid >> 2;
    const int sub = tid & 3;
    const int kb = (int) blockIdx.y * 64 + blk_in_cta;
    const int r = (int) blockIdx.x;
    if (r >= rows_pad || kb >= kb_pad) return;

    if (r >= rows || kb >= nb) {
        if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = 0x7Fu;
        return;
    }

    const uint8_t* blk = w + ((size_t) r * (size_t) nb + (size_t) kb) * 34u;
    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk));
    const float d = __half2float(__ushort_as_half(dh));
    uint8_t ue8m0 = 1u;
    float m_d = 0.0f;
    split_scale_ue8m0(d, ue8m0, m_d);

    const uint8_t* qp = blk + 2 + sub * 8;
    const uint32_t q0 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp)) |
                        ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp + 2)) << 16);
    const uint32_t q1 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp + 4)) |
                        ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qp + 6)) << 16);
    const uint16_t p0 = cvt_e4m3x2_f32(m_d * (float) (int8_t) (q0 & 0xFFu), m_d * (float) (int8_t) ((q0 >> 8) & 0xFFu));
    const uint16_t p1 = cvt_e4m3x2_f32(m_d * (float) (int8_t) ((q0 >> 16) & 0xFFu), m_d * (float) (int8_t) ((q0 >> 24) & 0xFFu));
    const uint16_t p2 = cvt_e4m3x2_f32(m_d * (float) (int8_t) (q1 & 0xFFu), m_d * (float) (int8_t) ((q1 >> 8) & 0xFFu));
    const uint16_t p3 = cvt_e4m3x2_f32(m_d * (float) (int8_t) ((q1 >> 16) & 0xFFu), m_d * (float) (int8_t) ((q1 >> 24) & 0xFFu));
    *reinterpret_cast<uint2*>(out_fp8 + (size_t) r * (size_t) K + (size_t) kb * 32u + (size_t) sub * 8u) =
        make_uint2((uint32_t) p0 | ((uint32_t) p1 << 16), (uint32_t) p2 | ((uint32_t) p3 << 16));
    if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
}

// Vectorized 4-threads-per-32-element Q6_K (210B/256) -> MXFP8 (8x STG.64, 2D grid = 0 div64):
__global__ void __launch_bounds__(256) dequant_q6_k_to_mxfp8_kernel(const uint8_t* __restrict__ w, int rows, int rows_pad,
                                                                    int K, int nb, int kb_pad,
                                                                    uint8_t* __restrict__ out_fp8,
                                                                    uint8_t* __restrict__ out_sf) {
    const int tid = threadIdx.x;
    const int blk_in_cta = tid >> 2;
    const int sub = tid & 3;
    const int kb = (int) blockIdx.y * 64 + blk_in_cta;
    const int r = (int) blockIdx.x;
    if (r >= rows_pad || kb >= kb_pad) return;

    if (r >= rows || kb >= nb) {
        if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = 0x7Fu;
        return;
    }

    const int nsb = nb >> 3;
    const int sb = kb >> 3;
    const int ib = kb & 7;
    const uint8_t* blk = w + ((size_t) r * (size_t) nsb + (size_t) sb) * 210u;
    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk + 208));
    const float d_sup = __half2float(__ushort_as_half(dh));

    const int n = ib >> 2;
    const int q = ib & 3;
    const uint8_t* ql = blk + 64 * n + 32 * (q & 1) + sub * 8;
    const uint8_t* qh = blk + 128 + 32 * n + sub * 8;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * n + 2 * q);

    const float s0 = d_sup * (float) __ldg(sc);
    const float s1 = d_sup * (float) __ldg(sc + 1);
    const float amax = 32.0f * fmaxf(fabsf(s0), fabsf(s1));
    uint8_t ue8m0 = 1u;
    float inv = 0.0f;
    amax_to_ue8m0(amax, ue8m0, inv);
    const float ds = ((sub < 2) ? s0 : s1) * inv;

    const int lo_sh = (q < 2) ? 0 : 4;
    const int hi_sh = 2 * q;
    const uint32_t ql0 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(ql)) |
                         ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(ql + 2)) << 16);
    const uint32_t ql1 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(ql + 4)) |
                         ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(ql + 6)) << 16);
    const uint32_t qh0 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qh)) |
                         ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qh + 2)) << 16);
    const uint32_t qh1 = (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qh + 4)) |
                         ((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(qh + 6)) << 16);

    auto cvt4 = [&](uint32_t l, uint32_t h) -> uint32_t {
        float vv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int low4 = (int) ((l >> (8 * j + lo_sh)) & 0xFu);
            const int hi2 = (int) ((h >> (8 * j + hi_sh)) & 3u);
            vv[j] = ds * (float) ((low4 | (hi2 << 4)) - 32);
        }
        const uint16_t lo = cvt_e4m3x2_f32(vv[0], vv[1]);
        const uint16_t hi = cvt_e4m3x2_f32(vv[2], vv[3]);
        return (uint32_t) lo | ((uint32_t) hi << 16);
    };
    *reinterpret_cast<uint2*>(out_fp8 + (size_t) r * (size_t) K + (size_t) kb * 32u + (size_t) sub * 8u) =
        make_uint2(cvt4(ql0, qh0), cvt4(ql1, qh1));
    if (sub == 0) out_sf[sf_swizzle_off(r, kb, kb_pad)] = ue8m0;
}

// Scatter-copy/beta-accumulate T_rem (1..15) tail rows from contiguous y_tail[16][N] into Y[T_rem][ldc]
__global__ void __launch_bounds__(256) copy_tail_rows_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                                             int rows, int N, int ldc, float beta) {
    const int col = (int) blockIdx.x * 256 + threadIdx.x;
    const int r = (int) blockIdx.y;
    if (r >= rows || col >= N) return;
    const float v = src[(size_t) r * (size_t) N + (size_t) col];
    float* dp = dst + (size_t) r * (size_t) ldc + (size_t) col;
    *dp = (beta == 0.0f) ? v : fmaf(beta, *dp, v);
}

// Re-pack T_rem (1..15) rows of swizzled UE8M0 scale factors from row offset r_off into a fresh 128-row tail block
__global__ void __launch_bounds__(256) copy_sf_tail_kernel(const uint8_t* __restrict__ src_sf,
                                                           uint8_t* __restrict__ dst_sf,
                                                           int r_off, int t_rem, int kb_pad) {
    const int total = 128 * kb_pad;
    for (int idx = (int) threadIdx.x; idx < total; idx += 256) {
        const int r = idx / kb_pad;
        const int kb = idx % kb_pad;
        const uint8_t v = (r < t_rem) ? src_sf[sf_swizzle_off(r_off + r, kb, kb_pad)] : (uint8_t) 0x7Fu;
        dst_sf[sf_swizzle_off(r, kb, kb_pad)] = v;
    }
}

struct ShapeKey {
    int m, n, k, ldc;
    bool operator==(const ShapeKey& o) const { return m == o.m && n == o.n && k == o.k && ldc == o.ldc; }
};

struct ShapeKeyHash {
    size_t operator()(const ShapeKey& s) const {
        size_t h = (size_t) s.m * 2654435761u;
        h ^= (size_t) s.n * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t) s.k * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t) s.ldc * 668265263u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedAlgo {
    bool ok = false;
    cublasLtMatmulAlgo_t algo{};
};

struct CachedWeight {
    const void* src_ptr = nullptr;
    int type = -1;
    int64_t n = 0;
    int64_t k = 0;
    uint8_t* fp8 = nullptr;
    uint8_t* sf = nullptr;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    bool foreign = false;   // taken over from another State (adopt)
#endif
};

struct State {
    cublasLtHandle_t lt = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
    bool own_ws = false;

    uint8_t* x_fp8 = nullptr;
    size_t x_fp8_cap = 0;
    uint8_t* x_sf = nullptr;
    size_t x_sf_cap = 0;

    uint8_t* w_fp8 = nullptr;
    size_t w_fp8_cap = 0;
    uint8_t* w_sf = nullptr;
    size_t w_sf_cap = 0;

    // Tiny tail buffers for T % 16 != 0 (avoids re-dequantizing the entire weight matrix for 1..15 tail tokens!)
    uint8_t* tx_fp8 = nullptr;
    size_t tx_fp8_cap = 0;
    uint8_t* tx_sf = nullptr;
    size_t tx_sf_cap = 0;
    uint8_t* ty_buf = nullptr;
    size_t ty_buf_cap = 0;

    // Single pre-allocated slab for cached W_fp8 + SW -> ZERO cudaMalloc/cudaMemGetInfo calls during prefill!
    uint8_t* slab = nullptr;
    size_t slab_cap = 0;
    size_t slab_used = 0;
    bool slab_tried = false;

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    // STRATA_PP_TWIN (Gemm::share_weights): two prompt units on one card, each with a State on a thread of its own, cut
    // their weights from one slab and take over each other's between two runs.
    State* slab_from = nullptr;   // the State whose slab this one cuts from (nullptr: its own)
    std::mutex slab_mu;           // guards slab_used of the State that has the slab
    size_t adopted = 0;           // how much of the other State's wcache adopt() has looked at
#endif

    std::unordered_map<ShapeKey, CachedAlgo, ShapeKeyHash> algos;
    std::vector<CachedWeight> wcache;
    bool failed = false;
    bool logged = false;

    // Shared (x_fp8, x_sf) + tail (tx_fp8, tx_sf) cache keyed by (X, x_is_bf16, T, K, x_epoch, s)
    // within a single HC step (0 extra VRAM, invalidated at HC boundaries / set_stream / rebind).
    const uint16_t* x_cache_ptr = nullptr;
    bool x_cache_bf16 = false;
    int64_t x_cache_T = 0;
    int64_t x_cache_K = 0;
    uint64_t x_cache_epoch = 0;
    cudaStream_t x_cache_stream = nullptr;
    bool x_cache_has_tail = false;

    void invalidate_x() {
        x_cache_ptr = nullptr;
        x_cache_epoch = 0;
        x_cache_has_tail = false;
    }

    ~State() {
        if (slab) cudaFree(slab);
        if (x_fp8) cudaFree(x_fp8);
        if (x_sf) cudaFree(x_sf);
        if (w_fp8) cudaFree(w_fp8);
        if (w_sf) cudaFree(w_sf);
        if (tx_fp8) cudaFree(tx_fp8);
        if (tx_sf) cudaFree(tx_sf);
        if (ty_buf) cudaFree(ty_buf);
        if (own_ws && ws) cudaFree(ws);
        if (lt) cublasLtDestroy(lt);
    }

    static bool grow_buf(uint8_t*& p, size_t& cap, size_t need) {
        if (need <= cap && p != nullptr) return true;
        if (p != nullptr) { cudaFree(p); p = nullptr; cap = 0; }
        const size_t alloc = (need + 65535u) & ~(size_t) 65535u;
        if (cudaMalloc((void**) &p, alloc) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cap = alloc;
        return true;
    }

    bool init(void* workspace, size_t workspace_bytes, uint64_t min_reserve_bytes = 0) {
        if (lt != nullptr) return !failed;
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
            failed = true;
            return false;
        }
        ws = workspace;
        ws_bytes = workspace_bytes;
        if (ws == nullptr || ws_bytes < (4u << 20)) {
            const size_t want = 32u << 20;
            if (cudaMalloc(&ws, want) == cudaSuccess) {
                ws_bytes = want;
                own_ws = true;
            } else {
                (void) cudaGetLastError();
                ws = workspace;
                ws_bytes = workspace_bytes;
            }
        }
        if (!slab_tried) {
            slab_tried = true;
            int64_t budget = 3072ll << 20;   // 3 GiB default slab if card has >= 7 GiB free VRAM
            if (const char* v = std::getenv("STRATA_PF_MXFP8_CACHE_MIB"); v != nullptr && v[0] != '\0') {
                budget = (int64_t) std::atoll(v) * (1ll << 20);
            }
            if (budget > 0) {
                size_t fb = 0, tb = 0;
                // Keep >= 2 GiB (or caller's --vram-reserve-mib, #10833) headroom for verify buffers, CUDA graphs, and KV allocations after prefill init().
                const size_t reserve = std::max<size_t>(2ull << 30, (size_t) min_reserve_bytes);
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > reserve + (128ull << 20)) {
                    const size_t want = std::min<size_t>((size_t) budget, fb - reserve);
                    if (cudaMalloc((void**) &slab, want) == cudaSuccess) {
                        slab_cap = want;
                        slab_used = 0;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
            }
        }
        return true;
    }

    void rebind_ws(void* workspace, size_t workspace_bytes) {
        if (!own_ws) {
            ws = workspace;
            ws_bytes = workspace_bytes;
        }
    }

    bool quantize_16(const uint16_t* src, bool is_bf16, int rows, int rows_pad_fp8, int K, uint8_t* dst_fp8,
                     uint8_t* dst_sf, cudaStream_t s) {
        if ((((uintptr_t) src & 15u) != 0) || (((uintptr_t) dst_fp8 & 7u) != 0)) return false;
        const int nb = K >> 5;
        const int kb_pad = (nb + 3) & ~3;
        const int rows_pad = (rows_pad_fp8 + 127) & ~127;
        const dim3 grid((unsigned) rows_pad, (unsigned) ((kb_pad + 63) / 64));
        if (is_bf16) {
            quant_16_to_mxfp8_kernel<true><<<grid, 256, 0, s>>>(src, rows, rows_pad_fp8, rows_pad, K, nb, kb_pad, dst_fp8, dst_sf);
        } else {
            quant_16_to_mxfp8_kernel<false><<<grid, 256, 0, s>>>(src, rows, rows_pad_fp8, rows_pad, K, nb, kb_pad, dst_fp8, dst_sf);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool direct_dequant_to_mxfp8(int ggml_type, const void* w_blocks, int rows, int K, uint8_t* dst_fp8,
                                 uint8_t* dst_sf, cudaStream_t s) {
        if (ggml_type != 8 && ggml_type != 14) return false;
        if (ggml_type == 14 && (K & 255) != 0) return false;
        if (((uintptr_t) w_blocks & 1u) != 0 || ((uintptr_t) dst_fp8 & 7u) != 0) return false;
        const int nb = K >> 5;
        const int kb_pad = (nb + 3) & ~3;
        const int rows_pad = (rows + 127) & ~127;
        const dim3 grid((unsigned) rows_pad, (unsigned) ((kb_pad + 63) / 64));
        if (ggml_type == 8) {
            dequant_q8_0_to_mxfp8_kernel<<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(w_blocks), rows, rows_pad, K,
                                                              nb, kb_pad, dst_fp8, dst_sf);
        } else {
            dequant_q6_k_to_mxfp8_kernel<<<grid, 256, 0, s>>>(static_cast<const uint8_t*>(w_blocks), rows, rows_pad, K,
                                                              nb, kb_pad, dst_fp8, dst_sf);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool find_cached(const void* src_ptr, int type, int64_t N, int64_t K, uint8_t*& out_fp8, uint8_t*& out_sf) const {
        if (src_ptr == nullptr) return false;
        for (const auto& e : wcache) {
            if (e.src_ptr == src_ptr && e.type == type && e.n == N && e.k == K) {
                out_fp8 = e.fp8;
                out_sf = e.sf;
                return true;
            }
        }
        return false;
    }

    bool alloc_from_slab(size_t fp8_bytes, size_t sf_bytes, uint8_t*& p_fp8, uint8_t*& p_sf) {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
        State& o = slab_from != nullptr ? *slab_from : *this;
        std::lock_guard<std::mutex> lk(o.slab_mu);
        if (o.slab == nullptr) return false;
        const size_t a_fp8 = (fp8_bytes + 255u) & ~(size_t) 255u;
        const size_t a_sf = (sf_bytes + 255u) & ~(size_t) 255u;
        if (o.slab_used + a_fp8 + a_sf > o.slab_cap) return false;
        p_fp8 = o.slab + o.slab_used;
        p_sf = o.slab + o.slab_used + a_fp8;
        o.slab_used += a_fp8 + a_sf;
        return true;
#else
        if (slab == nullptr) return false;
        const size_t a_fp8 = (fp8_bytes + 255u) & ~(size_t) 255u;
        const size_t a_sf = (sf_bytes + 255u) & ~(size_t) 255u;
        if (slab_used + a_fp8 + a_sf > slab_cap) return false;
        p_fp8 = slab + slab_used;
        p_sf = slab + slab_used + a_fp8;
        slab_used += a_fp8 + a_sf;
        return true;
#endif
    }

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    // Gives the cut at `p_fp8` back; one that is no longer the slab's last (the other unit cut meanwhile) stays unused.
    void undo_slab(const uint8_t* p_fp8, size_t fp8_bytes, size_t sf_bytes) {
        State& o = slab_from != nullptr ? *slab_from : *this;
        std::lock_guard<std::mutex> lk(o.slab_mu);
        const size_t cut = ((fp8_bytes + 255u) & ~(size_t) 255u) + ((sf_bytes + 255u) & ~(size_t) 255u);
        if (o.slab != nullptr && p_fp8 + cut == o.slab + o.slab_used) o.slab_used -= cut;
    }

    // The other unit's cached weights since the last call, read here from now on (both units idle).
    void adopt(const State& other) {
        for (; adopted < other.wcache.size(); ++adopted) {
            CachedWeight e = other.wcache[adopted];
            if (e.foreign) continue;   // it came from here
            e.foreign = true;
            wcache.push_back(e);
        }
    }
#endif

    bool matmul_fp8(const uint8_t* dW_fp8, const uint8_t* dSW, const uint8_t* dX_fp8, const uint8_t* dSX,
                    float* Y, int M, int N_tok, int K, int ldc, float beta, cudaStream_t s) {
        if (failed || lt == nullptr) return false;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        cublasStatus_t st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (st != CUBLAS_STATUS_SUCCESS) return false;

        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        const cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        const void* pSA = dSW;
        const void* pSB = dSX;
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pSA, sizeof(pSA));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pSB, sizeof(pSB));

        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, M, K);
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, N_tok, K);
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, M, N_tok, ldc);

        bool ok = false;
        if (st == CUBLAS_STATUS_SUCCESS) {
            const ShapeKey key{M, N_tok, K, ldc};
            auto it = algos.find(key);
            if (it == algos.end()) {
                CachedAlgo ca{};
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                         sizeof(ws_bytes));
                    cublasLtMatmulHeuristicResult_t hr{};
                    int nres = 0;
                    if (cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &hr, &nres) ==
                            CUBLAS_STATUS_SUCCESS &&
                        nres > 0) {
                        ca.ok = true;
                        ca.algo = hr.algo;
                    }
                    cublasLtMatmulPreferenceDestroy(pref);
                }
                it = algos.emplace(key, ca).first;
            }
            if (it->second.ok) {
                const float alpha = 1.0f;
                const cublasStatus_t ms = cublasLtMatmul(lt, desc, &alpha, dW_fp8, lA, dX_fp8, lB, &beta, Y, lC, Y, lC,
                                                         &it->second.algo, ws, ws_bytes, s);
                ok = (ms == CUBLAS_STATUS_SUCCESS);
            }
        }
        if (lC) cublasLtMatrixLayoutDestroy(lC);
        if (lB) cublasLtMatrixLayoutDestroy(lB);
        if (lA) cublasLtMatrixLayoutDestroy(lA);
        if (desc) cublasLtMatmulDescDestroy(desc);
        return ok;
    }

    bool run_16(const uint16_t* X, bool x_is_bf16, const void* w_key, int w_type, const uint16_t* w16_ready,
                bool w_is_bf16, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, cudaStream_t s,
                bool (*dequant_fn)(void*, uint16_t*), void* dequant_ctx, uint16_t* dequant_buf,
                uint64_t x_epoch = 0) {
        // Default N >= 1024 across all geometries: N=256 (hc_down) is slower in MXFP8 and hurts KL.
        static const int64_t min_n = [] {
            const char* v = std::getenv("STRATA_PF_MXFP8_MIN_N");
            const int64_t n = v ? std::atoll(v) : 0;
            return n >= 128 ? n : (int64_t) 1024;
        }();
        static const int64_t min_t = [] {
            const char* v = std::getenv("STRATA_PF_MXFP8_MIN_T");
            return (v != nullptr && v[0] != '\0') ? (int64_t) std::atoll(v) : (int64_t) 1024;
        }();
        static const bool hcdown_on = [] {
            const char* v = std::getenv("STRATA_PF_MXFP8_HCDOWN");
            return v != nullptr && v[0] == '1';
        }();
        static const bool n512_q86_on = [] {
            const char* v = std::getenv("STRATA_PF_MXFP8_N512");
            return v != nullptr && v[0] == '1';
        }();
        static const bool xcache_on = [] {
            const char* v = std::getenv("STRATA_PF_MXFP8_XCACHE");
            return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        }();
        uint8_t* p_wfp8 = nullptr;
        uint8_t* p_wsf = nullptr;
        const bool hit = find_cached(w_key, w_type, N, K, p_wfp8, p_wsf);
        const bool direct_q86 = (w_type == 8) || (w_type == 14 && (K & 255) == 0);
        const bool ok_n = (N >= min_n) ||
                          (n512_q86_on && direct_q86 && N >= 512) ||
                          (hcdown_on && N >= 256 && K >= 8192);
        if (failed || T < (hit ? 512 : min_t) || !ok_n || K < 256 || (N & 15) != 0 || (K & 31) != 0) return false;
        const int64_t T_al = T & ~15ll;
        const int64_t T_rem = T - T_al;
        if (T_al < 256) return false;
        const int ldc = (int) (ldy > 0 ? ldy : N);
        if ((ldc & 3) != 0) return false;

        const int nb = (int) (K >> 5);
        const int kb_pad = (nb + 3) & ~3;
        const int t_pad = (int) ((T_al + 127) & ~127);
        const int n_pad = (int) ((N + 127) & ~127);

        const bool use_xcache = xcache_on && x_epoch != 0;
        const bool x_hit = use_xcache && x_cache_ptr == X && x_cache_bf16 == x_is_bf16 &&
                           x_cache_T == T && x_cache_K == K && x_cache_epoch == x_epoch &&
                           x_cache_stream == s && x_fp8 != nullptr && x_sf != nullptr &&
                           (T_rem == 0 || (x_cache_has_tail && tx_fp8 != nullptr && tx_sf != nullptr));
        if (!x_hit) {
            invalidate_x();
            if (!grow_buf(x_fp8, x_fp8_cap, (size_t) T_al * (size_t) K) ||
                !grow_buf(x_sf, x_sf_cap, (size_t) t_pad * (size_t) kb_pad)) {
                return false;
            }
            if (!quantize_16(X, x_is_bf16, (int) T_al, (int) T_al, (int) K, x_fp8, x_sf, s)) return false;
        }

        if (!hit) {
            const size_t fp8_bytes = (size_t) N * (size_t) K;
            const size_t sf_bytes = (size_t) n_pad * (size_t) kb_pad;
#if !defined(STRATA_Q4_LITE) || !defined(STRATA_Q4_SM120_FILL)
            const size_t slab_mark = slab_used;
#endif
            const bool cached = (w_key != nullptr) && alloc_from_slab(fp8_bytes, sf_bytes, p_wfp8, p_wsf);
            if (!cached) {
                if (!grow_buf(w_fp8, w_fp8_cap, fp8_bytes) || !grow_buf(w_sf, w_sf_cap, sf_bytes)) return false;
                p_wfp8 = w_fp8;
                p_wsf = w_sf;
            }
            bool ok_w = false;
            if (w16_ready != nullptr) {
                ok_w = quantize_16(w16_ready, w_is_bf16, (int) N, (int) N, (int) K, p_wfp8, p_wsf, s);
            } else if (direct_dequant_to_mxfp8(w_type, w_key, (int) N, (int) K, p_wfp8, p_wsf, s)) {
                ok_w = true;
            } else if (dequant_fn != nullptr && dequant_buf != nullptr && dequant_fn(dequant_ctx, dequant_buf)) {
                ok_w = quantize_16(dequant_buf, false, (int) N, (int) N, (int) K, p_wfp8, p_wsf, s);
            }
            if (!ok_w) {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                if (cached) undo_slab(p_wfp8, fp8_bytes, sf_bytes);
#else
                if (cached) slab_used = slab_mark;
#endif
                return false;
            }
            if (cached) wcache.push_back({w_key, w_type, N, K, p_wfp8, p_wsf});
        }

        // Compute T_rem (1..15) tail into scratch ty_buf BEFORE mutating Y so any OOM/heuristic failure falls back cleanly even when beta != 0.
        float* ty_f = nullptr;
        if (T_rem > 0) {
            if (!grow_buf(ty_buf, ty_buf_cap, (size_t) 16 * (size_t) N * sizeof(float))) return false;
            if (!x_hit) {
                if (!grow_buf(tx_fp8, tx_fp8_cap, (size_t) 16 * (size_t) K) ||
                    !grow_buf(tx_sf, tx_sf_cap, (size_t) 128 * (size_t) kb_pad)) {
                    return false;
                }
                if (!quantize_16(X + T_al * K, x_is_bf16, (int) T_rem, 16, (int) K, tx_fp8, tx_sf, s)) return false;
            }
            ty_f = reinterpret_cast<float*>(ty_buf);
            if (!matmul_fp8(p_wfp8, p_wsf, tx_fp8, tx_sf, ty_f, (int) N, 16, (int) K, (int) N, 0.0f, s)) return false;
        }
        if (!x_hit && use_xcache) {
            x_cache_ptr = X;
            x_cache_bf16 = x_is_bf16;
            x_cache_T = T;
            x_cache_K = K;
            x_cache_epoch = x_epoch;
            x_cache_stream = s;
            x_cache_has_tail = (T_rem > 0);
        }
        if (!matmul_fp8(p_wfp8, p_wsf, x_fp8, x_sf, Y, (int) N, (int) T_al, (int) K, ldc, beta, s)) {
            return false;
        }
        if (T_rem > 0) {
            const dim3 tgrid((unsigned) ((N + 255) / 256), (unsigned) T_rem);
            copy_tail_rows_kernel<<<tgrid, 256, 0, s>>>(ty_f, Y + T_al * (int64_t) ldc, (int) T_rem, (int) N, ldc, beta);
            const cudaError_t te = cudaGetLastError();
            if (te != cudaSuccess) {
                if (beta != 0.0f) {
                    std::fprintf(stderr, "strata prefill: MXFP8 copy_tail_rows_kernel failed after beta!=0 matmul: %s\n",
                                 cudaGetErrorString(te));
                    std::exit(1);
                }
                return false;
            }
        }
        if (!logged) {
            logged = true;
            std::fprintf(stderr, "strata prefill: Blackwell cuBLASLt MXFP8 (VEC32_UE8M0) dense GEMM active "
                                 "(slab %zu MiB, STRATA_PF_MXFP8=0 disables)\n",
                         slab_cap >> 20);
        }
        return true;
    }

    // Zero-quantization MXFP8 GEMM consuming pre-quantized (X_fp8, X_sf) written directly by a fused producer kernel.
    bool run_prequant_bf16(const uint8_t* X_fp8, const uint8_t* X_sf, const void* w_key, const uint16_t* w_bf16,
                           float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, cudaStream_t s) {
        if (failed || !X_fp8 || !X_sf || !w_bf16 || T < 256 || N < 128 || K < 256 || (N & 15) != 0 || (K & 31) != 0)
            return false;
        const int64_t T_al = T & ~15ll;
        const int64_t T_rem = T - T_al;
        if (T_al < 256) return false;
        const int ldc = (int) (ldy > 0 ? ldy : N);
        if ((ldc & 3) != 0) return false;

        const int nb = (int) (K >> 5);
        const int kb_pad = (nb + 3) & ~3;
        const int n_pad = (int) ((N + 127) & ~127);

        uint8_t* p_wfp8 = nullptr;
        uint8_t* p_wsf = nullptr;
        if (!find_cached(w_key, -2, N, K, p_wfp8, p_wsf)) {
            const size_t fp8_bytes = (size_t) N * (size_t) K;
            const size_t sf_bytes = (size_t) n_pad * (size_t) kb_pad;
#if !defined(STRATA_Q4_LITE) || !defined(STRATA_Q4_SM120_FILL)
            const size_t slab_mark = slab_used;
#endif
            const bool cached = (w_key != nullptr) && alloc_from_slab(fp8_bytes, sf_bytes, p_wfp8, p_wsf);
            if (!cached) {
                if (!grow_buf(w_fp8, w_fp8_cap, fp8_bytes) || !grow_buf(w_sf, w_sf_cap, sf_bytes)) return false;
                p_wfp8 = w_fp8;
                p_wsf = w_sf;
            }
            if (!quantize_16(w_bf16, true, (int) N, (int) N, (int) K, p_wfp8, p_wsf, s)) {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
                if (cached) undo_slab(p_wfp8, fp8_bytes, sf_bytes);
#else
                if (cached) slab_used = slab_mark;
#endif
                return false;
            }
            if (cached) wcache.push_back({w_key, -2, N, K, p_wfp8, p_wsf});
        }

        // Compute T_rem (1..15) tail into scratch ty_buf BEFORE mutating Y so any OOM/heuristic failure falls back cleanly even when beta != 0.
        float* ty_f = nullptr;
        if (T_rem > 0) {
            if (!grow_buf(tx_sf, tx_sf_cap, (size_t) 128 * (size_t) kb_pad) ||
                !grow_buf(ty_buf, ty_buf_cap, (size_t) 16 * (size_t) N * sizeof(float))) {
                return false;
            }
            copy_sf_tail_kernel<<<1, 256, 0, s>>>(X_sf, tx_sf, (int) T_al, (int) T_rem, kb_pad);
            if (cudaGetLastError() != cudaSuccess) return false;
            ty_f = reinterpret_cast<float*>(ty_buf);
            if (!matmul_fp8(p_wfp8, p_wsf, X_fp8 + (size_t) T_al * (size_t) K, tx_sf, ty_f, (int) N, 16, (int) K,
                            (int) N, 0.0f, s)) {
                return false;
            }
        }
        if (!matmul_fp8(p_wfp8, p_wsf, X_fp8, X_sf, Y, (int) N, (int) T_al, (int) K, ldc, beta, s)) return false;
        if (T_rem > 0) {
            const dim3 tgrid((unsigned) ((N + 255) / 256), (unsigned) T_rem);
            copy_tail_rows_kernel<<<tgrid, 256, 0, s>>>(ty_f, Y + T_al * (int64_t) ldc, (int) T_rem, (int) N, ldc, beta);
            const cudaError_t te = cudaGetLastError();
            if (te != cudaSuccess) {
                if (beta != 0.0f) {
                    std::fprintf(stderr, "strata prefill: MXFP8 prequant copy_tail_rows_kernel failed after beta!=0 matmul: %s\n",
                                 cudaGetErrorString(te));
                    std::exit(1);
                }
                return false;
            }
        }
        if (!logged) {
            logged = true;
            std::fprintf(stderr, "strata prefill: Blackwell cuBLASLt MXFP8 (VEC32_UE8M0) dense GEMM active "
                                 "(slab %zu MiB, STRATA_PF_MXFP8=0 disables)\n",
                         slab_cap >> 20);
        }
        return true;
    }
};

inline bool enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_MXFP8");
        if (v == nullptr || v[0] == '\0') return 0;   // opt-in: E4M3 3-bit mantissa can perturb greedy logits on Q8_0/BF16 dense layers
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    static std::atomic<int> dev_ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int state = dev_ok[dev].load(std::memory_order_relaxed);
    if (state == 0) {
        int ma = 0, mi = 0;
        const bool got = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        const int em_ma = strata::cc_major_of(ma);
        const int em_mi = strata::cc_minor_of(mi);
        const bool ok = got && em_ma == 12 && (em_mi == 0 || em_mi == 1);
        if (!ok) (void) cudaGetLastError();
        state = ok ? 1 : -1;
        dev_ok[dev].store(state, std::memory_order_relaxed);
    }
    return state > 0;
}

}  // namespace strata::prefill::mxfp8

#endif
