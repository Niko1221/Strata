// Clean-room fused MoE prefill v2 (sm_80..sm_121 INT8 Tensor Core) for Hy4.1-Flash GGUF.
//
// Features:
//   - 1x token quantization (AB=80 natural layout) + srow[] gather inside GEMM
//   - Fused Gate + Up + Clamped SwiGLU + in-register Q8_1 writeback (zero FP32 g_out/u_out/h_out DRAM writes)
//   - Multi-stage async cp.async pipeline (AST=3, SWT=2) + double-buffered decode + ldmatrix.sync.aligned.m8n8.x4
//   - Float-magic 0x4B400000 int32->float conversion + coalesced SMEM-staged DM16 / FP32 down epilogue
//   - Bit-exact 0-ULP Q3_K int8_t folding (-sc * q in [-128, +124]) & Q2_K int8_t folding (sc * q in [0, 45]):
//     both execute full-depth mma.sync.m16n8k32 (2x Tensor Core throughput vs half-depth m16n8k16!)
//   - GPU-side bucketed grouping (TR=128 big tiles + TR=64 small/tail tiles) with 0 cudaStreamSynchronize stalls
//   - Per-expert pointer tables (gate_ptrs/up_ptrs/down_ptrs or contiguous blob_ptrs[]) AND flat stride fallback
//   - Mixed gate_type != up_type support across all 4 official GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K)
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "fused_moe_v2.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace strata::hy4_flash::fused_moe_v2 {
namespace {

namespace qtab {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace qtab

constexpr int kAB          = kActBlockBytes;   // 80 bytes per 64 values
constexpr int kWLD         = 80;               // decoded weight row stride: 64 int8 + 16 pad (conflict-free ldmatrix)
constexpr int kThreads     = 512;              // 16 warps
constexpr int kMagicI      = 0x4B400000;       // 1.5 * 2^23
constexpr float kMagicF    = 12582912.0f;
constexpr float kActFlush  = 1e-30f;
constexpr int kSwAst       = 3;                // activation cp.async ring depth when SWT=true
constexpr int kUnstagedAst = 4;                // activation cp.async ring depth when SWT=false (WW=4)
constexpr int kDownEpBytes = 1152;             // 8 rows x 36 floats x 4 B per warp (aliases wt double-buffer)
constexpr std::size_t kSmemOptIn = 101376u;    // 99 KiB opt-in ceiling across sm_80/86/89/120/121

__host__ __device__ constexpr int tile_rows(int ww) { return (kThreads / 32 / ww) * 16; }
__host__ __device__ constexpr int weight_rows(int ww) { return 64 * ww; }

__host__ __device__ constexpr int fmt_block_bytes(int t) {
    return t == kTypeQ1_0    ? 36  :  // 2 x 18B blocks = 256 values
           t == kTypeIQ2_XXS ? 66  :
           t == kTypeIQ2_XS  ? 74  :
           t == kTypeIQ2_S   ? 82  :
           t == kTypeQ2_K    ? 84  :
           t == kTypeIQ3_XXS ? 98  :
           t == kTypeQ3_K    ? 110 :
           t == kTypeIQ3_S   ? 110 :
           t == kTypeIQ4_XS  ? 136 :
           t == kTypeQ4_K    ? 144 :
           t == kTypeQ5_K    ? 176 :
           t == kTypeQ6_K    ? 210 : 0;
}

__host__ __device__ constexpr bool fmt_has_min32(int t) { return t == kTypeQ4_K || t == kTypeQ5_K; }

// Q3_K & Q2_K fold their 16-element scales into int8_t (0-ULP bit-exact!) so ONLY IQ2_XS, IQ2_S & Q6_K remain K16!
__host__ __device__ constexpr bool fmt_per16(int t) {
    return t == kTypeIQ2_XS || t == kTypeIQ2_S || t == kTypeQ6_K;
}

__host__ __device__ constexpr int fmt_grid_bytes(int t) {
    return t == kTypeIQ2_XXS ? 256 * 8 :
           t == kTypeIQ2_XS  ? 512 * 8 :
           t == kTypeIQ2_S   ? 1024 * 8 :
           t == kTypeIQ3_XXS ? 256 * 4 :
           t == kTypeIQ3_S   ? 512 * 4 : 0;
}

__host__ __device__ constexpr int fmt_raw_words(int t) {
    return t == kTypeQ2_K    ? 10 :
           t == kTypeQ3_K    ? 18 :
           t == kTypeQ4_K    ? 10 :
           t == kTypeQ5_K    ? 18 :
           t == kTypeQ6_K    ? 18 : 5;
}

__host__ __device__ constexpr bool fmt_is_klean(int t) {
    return t == kTypeQ2_K || t == kTypeQ3_K || t == kTypeQ4_K || t == kTypeQ5_K || t == kTypeQ6_K;
}

__host__ __device__ constexpr int fmt_lean_words(int t) {
    return t == kTypeQ2_K ? 6 :
           t == kTypeQ3_K ? 10 :
           t == kTypeQ4_K ? 6 :
           t == kTypeQ5_K ? 10 :
           t == kTypeQ6_K ? 14 : fmt_raw_words(t);
}

__host__ __device__ constexpr int fmt_sw_spb(int t) {
    return t == kTypeQ6_K ? 2 : 4;  // Q6_K: half superblock (2 stages); all others: whole 256-elem SB (4 stages)
}

__host__ __device__ constexpr int fmt_sw_chunks(int t) {
    return t == kTypeQ6_K ? 10 : (fmt_block_bytes(t) + 14 + 15) / 16;
}

__host__ __device__ constexpr int max_int(int a, int b) { return a > b ? a : b; }

template <int WT_G, int WT_U, bool GU, int WW>
__host__ __device__ constexpr bool fmt_use_swt() {
    if constexpr (WW != 2) return false;
    if constexpr (GU && WT_G != WT_U) {
        return (fmt_block_bytes(WT_G) <= 144) && (fmt_block_bytes(WT_U) <= 144);
    } else {
        return (fmt_block_bytes(WT_G) <= 144) || (WT_G == kTypeQ6_K);
    }
}

template <int WT_G, int WT_U, bool GU, int WW>
__host__ __device__ constexpr std::size_t kernel_smem_bytes() {
    constexpr bool MIXED = GU && (WT_G != WT_U);
    constexpr bool SWT = fmt_use_swt<WT_G, WT_U, GU, WW>();
    constexpr int WR = weight_rows(WW);
    constexpr int TR = tile_rows(WW);
    constexpr int AST = SWT ? kSwAst : kUnstagedAst;
    constexpr int GRID_B = MIXED ? (fmt_grid_bytes(WT_G) + fmt_grid_bytes(WT_U)) : fmt_grid_bytes(WT_G);
    constexpr int SW_NCH = MIXED ? max_int(fmt_sw_chunks(WT_G), fmt_sw_chunks(WT_U)) : fmt_sw_chunks(WT_G);
    constexpr std::size_t WT_BYTES = (std::size_t) WR * kWLD;
    constexpr std::size_t WS_BYTES = (std::size_t) WR * 4 * sizeof(float);
    constexpr std::size_t ACT_BYTES = (std::size_t) AST * TR * kAB;
    constexpr std::size_t SROW_BYTES = (std::size_t) TR * sizeof(std::int32_t);
    constexpr std::size_t SRAW_BYTES = SWT ? (std::size_t) 2 * WR * 16 * SW_NCH : 0u;
    return 2u * WT_BYTES + 2u * WS_BYTES + ACT_BYTES + SROW_BYTES + (std::size_t) GRID_B + SRAW_BYTES;
}

// ---------------------------------------------------------------------------------------------------------------
// Telemetry counters

std::atomic<std::uint64_t> g_group_launches{0};
std::atomic<std::uint64_t> g_int8_gu_launches{0};
std::atomic<std::uint64_t> g_int8_down_launches{0};
std::atomic<std::uint64_t> g_q3k_folded_launches{0};
std::atomic<std::uint64_t> g_q2k_folded_launches{0};
std::atomic<std::uint64_t> g_mxfp8_gu_launches{0};
std::atomic<std::uint64_t> g_mxfp8_down_launches{0};
std::atomic<std::uint64_t> g_combine_dm16_launches{0};
std::atomic<std::uint64_t> g_combine_dm32_launches{0};

std::size_t align16(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

// ---------------------------------------------------------------------------------------------------------------
// GPU-side grouping kernels (zero cudaStreamSynchronize!)

__device__ __forceinline__ int map_slot(const std::int32_t* slot_of, int e, int n_expert, int n_slot) {
    if (slot_of == nullptr) return (unsigned) e < (unsigned) n_slot ? e : -1;
    if ((unsigned) e >= (unsigned) n_expert) return -1;
    const int s = slot_of[e];
    return (unsigned) s < (unsigned) n_slot ? s : -1;
}

__global__ void group_count_k(const std::int32_t* __restrict__ ids, std::int64_t n_ent, int n_expert,
                              const std::int32_t* __restrict__ slot_of, int n_slot, std::int32_t* __restrict__ cnt) {
    extern __shared__ std::int32_t hist[];
    for (int s = threadIdx.x; s < n_slot; s += blockDim.x) hist[s] = 0;
    __syncthreads();
    for (std::int64_t i = (std::int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_ent;
         i += (std::int64_t) gridDim.x * blockDim.x) {
        const int s = map_slot(slot_of, ids[i], n_expert, n_slot);
        if (s >= 0) atomicAdd(&hist[s], 1);
    }
    __syncthreads();
    for (int s = threadIdx.x; s < n_slot; s += blockDim.x) {
        const std::int32_t h = hist[s];
        if (h > 0) atomicAdd(&cnt[s], h);
    }
}

__device__ __forceinline__ int block_excl_sum(int v, int* total, int* sh) {
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = lane < nw ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += y;
        }
        sh[lane] = s;
    }
    __syncthreads();
    const int r = x - v + (w > 0 ? sh[w - 1] : 0);
    *total = sh[nw - 1];
    __syncthreads();
    return r;
}

// Single-block GPU bucketed scan: splits each expert's routed rows into TR=128 full tiles (>64 rows)
// and at most one TR=64 tail/small tile (1..64 rows). Zero host sync!
__global__ void group_scan_bucketed_k(GroupTables tb, int n_slot) {
    __shared__ int sh[32];
    const int e = threadIdx.x;
    const int c = (e < n_slot) ? tb.cnt[e] : 0;
    // Bucket rule: while (c - pos > 64) { emit TR=128; pos += 128; } if (pos < c) emit TR=64;
    const int n128 = (c > 64) ? ((c + 63) / 128) : 0;
    const int rem  = c - n128 * 128;
    const int n64  = (rem > 0) ? 1 : 0;

    int total_rows = 0, total_t128 = 0, total_t64 = 0;
    const int o    = block_excl_sum(c,    &total_rows, sh);
    const int t128 = block_excl_sum(n128, &total_t128, sh);
    const int t64  = block_excl_sum(n64,  &total_t64,  sh);

    if (e < n_slot) {
        tb.off[e]   = o;
        tb.fill[e]  = o;
        tb.ts128[e] = t128;
        tb.ts64[e]  = t64;
        int2* dst128 = reinterpret_cast<int2*>(tb.tiles128);
        int2* dst64  = reinterpret_cast<int2*>(tb.tiles64);
        int pos = 0;
        for (int i = 0; i < n128; ++i) {
            dst128[t128 + i] = make_int2(e, o + pos);
            pos += 128;
        }
        if (n64 > 0) {
            dst64[t64] = make_int2(e, o + pos);
        }
    }
    if (e == 0) {
        tb.off[n_slot]   = total_rows;
        tb.ts128[n_slot] = total_t128;
        tb.ts64[n_slot]  = total_t64;
    }
}

// Fallback single-thread scan if n_slot > 1024 (rare; Hy4.1 always has n_slot <= 512).
__global__ void group_scan_bucketed_large_k(GroupTables tb, int n_slot) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int2* dst128 = reinterpret_cast<int2*>(tb.tiles128);
    int2* dst64  = reinterpret_cast<int2*>(tb.tiles64);
    int o = 0, t128 = 0, t64 = 0;
    for (int e = 0; e < n_slot; ++e) {
        const int c = tb.cnt[e];
        tb.off[e]   = o;
        tb.fill[e]  = o;
        tb.ts128[e] = t128;
        tb.ts64[e]  = t64;
        int pos = 0;
        while (c - pos > 64) {
            dst128[t128++] = make_int2(e, o + pos);
            pos += 128;
        }
        if (pos < c) {
            dst64[t64++] = make_int2(e, o + pos);
        }
        o += c;
    }
    tb.off[n_slot]   = o;
    tb.ts128[n_slot] = t128;
    tb.ts64[n_slot]  = t64;
}

__global__ void group_place_k(const std::int32_t* __restrict__ ids, std::int64_t n_ent, int top_k, int n_expert,
                              const std::int32_t* __restrict__ slot_of, int n_slot, GroupTables tb) {
    extern __shared__ std::int32_t sm[];
    std::int32_t* const sm_cnt = sm;
    std::int32_t* const sm_off = sm + n_slot;
    for (int s = threadIdx.x; s < n_slot; s += blockDim.x) sm_cnt[s] = 0;
    __syncthreads();

    const std::int64_t i = (std::int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    int s = -1;
    int local_idx = 0;
    if (i < n_ent) {
        s = map_slot(slot_of, ids[i], n_expert, n_slot);
        if (s >= 0) {
            local_idx = atomicAdd(&sm_cnt[s], 1);
        } else {
            tb.slot[i] = -1;
        }
    }
    __syncthreads();

    for (int ex = threadIdx.x; ex < n_slot; ex += blockDim.x) {
        const int c = sm_cnt[ex];
        if (c > 0) sm_off[ex] = atomicAdd(&tb.fill[ex], c);
    }
    __syncthreads();

    if (s >= 0) {
        const int p = sm_off[s] + local_idx;
        tb.slot[i] = p;
        tb.src[p]  = static_cast<std::int32_t>(i / top_k);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 1x Token Quantization (INT8 natural order, 80 B per 64 values: 64 int8 + float4{d0, d1, sum0, sum1})

__global__ void __launch_bounds__(256)
quant_tokens_q8_k(const float* __restrict__ x, std::int64_t nblk, std::uint8_t* __restrict__ xa) {
    const int lane = threadIdx.x & 31;
    const std::int64_t wpb = (std::int64_t) (blockDim.x >> 5);
    const std::int64_t stride = (std::int64_t) gridDim.x * wpb;
    for (std::int64_t w = (std::int64_t) blockIdx.x * wpb + (threadIdx.x >> 5); w < nblk; w += stride) {
        const float r0 = x[w * 64 + lane];
        const float r1 = x[w * 64 + 32 + lane];
        const float v0 = isfinite(r0) ? r0 : 0.0f;
        const float v1 = isfinite(r1) ? r1 : 0.0f;
        float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        const bool live0 = (a0 >= kActFlush && isfinite(a0));
        const bool live1 = (a1 >= kActFlush && isfinite(a1));
        const int c0 = live0 ? max(-127, min(127, __float2int_rn(v0 * (127.0f / a0)))) : 0;
        const int c1 = live1 ? max(-127, min(127, __float2int_rn(v1 * (127.0f / a1)))) : 0;
        std::uint8_t* out = xa + w * kAB;
        out[lane]      = static_cast<std::uint8_t>(static_cast<std::int8_t>(c0));
        out[32 + lane] = static_cast<std::uint8_t>(static_cast<std::int8_t>(c1));
        int s0 = c0, s1 = c1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (lane == 0) {
            *reinterpret_cast<float4*>(out + 64) =
                make_float4(live0 ? (a0 / 127.0f) : 0.0f, live1 ? (a1 / 127.0f) : 0.0f,
                            static_cast<float>(s0), static_cast<float>(s1));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Deterministic vectorized top-k combine (supports both DM16 FP16 and DM32 FP32 down outputs)

template <bool DM16, bool ACCUM>
__global__ void __launch_bounds__(256)
combine_rows_v2_k(const void* __restrict__ dm_raw, const std::int32_t* __restrict__ slot,
                  const float* __restrict__ rw, int top_k, int dim4, int n_tok, float* __restrict__ latent) {
    const std::int64_t total = (std::int64_t) n_tok * dim4;
    auto* lat4 = reinterpret_cast<float4*>(latent);
    for (std::int64_t i = (std::int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (std::int64_t) gridDim.x * blockDim.x) {
        const int c4 = static_cast<int>(i % dim4);
        const int t  = static_cast<int>(i / dim4);
        const std::int32_t* sl = slot + (std::int64_t) t * top_k;
        const float* w = rw + (std::int64_t) t * top_k;
        float4 acc = ACCUM ? lat4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < top_k; ++j) {
            const std::int32_t r = sl[j];
            if (r < 0) continue;
            const float wj = w[j];
            if constexpr (DM16) {
                const uint2 pk = reinterpret_cast<const uint2*>(dm_raw)[(std::int64_t) r * dim4 + c4];
                const __half2 lo = *reinterpret_cast<const __half2*>(&pk.x);
                const __half2 hi = *reinterpret_cast<const __half2*>(&pk.y);
                const float2 fl = __half22float2(lo);
                const float2 fh = __half22float2(hi);
                acc.x = __fmaf_rn(fl.x, wj, acc.x);
                acc.y = __fmaf_rn(fl.y, wj, acc.y);
                acc.z = __fmaf_rn(fh.x, wj, acc.z);
                acc.w = __fmaf_rn(fh.y, wj, acc.w);
            } else {
                const float4 v = reinterpret_cast<const float4*>(dm_raw)[(std::int64_t) r * dim4 + c4];
                acc.x = __fmaf_rn(v.x, wj, acc.x);
                acc.y = __fmaf_rn(v.y, wj, acc.y);
                acc.z = __fmaf_rn(v.z, wj, acc.z);
                acc.w = __fmaf_rn(v.w, wj, acc.w);
            }
        }
        lat4[i] = acc;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// sm_80..sm_121 PTX primitives & clean-room GGUF decoders (with 0-ULP Q3_K & Q2_K int8_t folding!)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
                     static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }

__device__ __forceinline__ void ldsm4(std::uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p)))
                 : "memory");
}

__device__ __forceinline__ void mma32(int (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMagicI));
}

__device__ __forceinline__ void mma16(int (&d)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(kMagicI));
}

__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - kMagicF; }

__device__ __forceinline__ std::uint32_t ld16(const std::uint8_t* p) {
    return *reinterpret_cast<const std::uint16_t*>(p);
}
__device__ __forceinline__ std::uint32_t ld32(const std::uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ std::uint32_t ld32a(const std::uint8_t* p) {
    return ((reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u) ? *reinterpret_cast<const std::uint32_t*>(p) : ld32(p);
}
__device__ __forceinline__ float half_at(std::uint32_t w) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(w & 0xFFFFu)));
}

// Branchless native-SASS sign application for strictly non-zero codebook magnitudes (IQ2/IQ3 grids: 1..62).
__device__ __forceinline__ void signed8_nz(std::uint32_t gx, std::uint32_t gy, std::uint32_t sb,
                                           std::uint32_t& qx, std::uint32_t& qy) {
    const std::uint32_t c0 = ((sb & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const std::uint32_t c1 = (((sb >> 4) & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const std::uint32_t m0 = c0 * 0xFFu;
    const std::uint32_t m1 = c1 * 0xFFu;
    qx = (gx ^ m0) + c0;
    qy = (gy ^ m1) + c1;
}

// Q3_K signed 6-bit scale (-32..+31) for 16-element half a (0..15) from scales[12] at bp + 96.
__device__ __forceinline__ int q3k_scale_byte(const std::uint8_t* sc, int a) {
    const int lo = (sc[a & 7] >> (4 * (a >> 3))) & 0xF;
    const int hi = (sc[8 + (a & 3)] >> (2 * (a >> 2))) & 0x3;
    return (lo | (hi << 4)) - 32;
}

// Precomputed parameters for bit-exact 0-ULP 4-lane Q3_K int8_t fold: -s * q in [-128, +124].
struct Fold3Params {
    std::uint32_t a, flip, bias;
};
__device__ __forceinline__ Fold3Params make_fold3(int s) {
    const std::uint32_t a    = static_cast<std::uint32_t>(s < 0 ? -s : s);
    const std::uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const std::uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return Fold3Params{a, flip, bias};
}
__device__ __forceinline__ std::uint32_t fold3_apply(std::uint32_t r4, const Fold3Params& fp) {
    return (((r4 ^ fp.flip) * fp.a) + fp.bias) ^ 0x80808080u;
}

// Bit-exact 0-ULP 4-lane packed Q2_K int8_t fold:
//   output has 4 signed int8 bytes = (scale & 15) * q in [0, 45] (zero byte carry).
__device__ __forceinline__ std::uint32_t fold2_u32(std::uint32_t lo4, std::uint32_t scale) {
    return (lo4 & 0x03030303u) * (scale & 15u);
}

template <int T>
__device__ __forceinline__ const void* fmt_grid_src() {
    if constexpr (T == kTypeIQ2_XXS)      return qtab::iq2xxs_grid;
    else if constexpr (T == kTypeIQ2_XS)  return qtab::iq2xs_grid;
    else if constexpr (T == kTypeIQ2_S)   return qtab::iq2s_grid;
    else if constexpr (T == kTypeIQ3_XXS) return qtab::iq3xxs_grid;
    else if constexpr (T == kTypeIQ3_S)   return qtab::iq3s_grid;
    else return nullptr;
}

template <int T, int NW>
__device__ __forceinline__ void load_unit_raw(const std::uint8_t* bp, int ib, std::uint32_t (&w)[NW]) {
    if constexpr (T == kTypeQ1_0) {
        const int qb = ib >> 2, g = ib & 3;
        w[0] = ld32(bp + 18 * qb + 2 + 4 * g);
        w[1] = ld16(bp + 18 * qb);
    } else if constexpr (T == kTypeIQ2_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib);
        w[1] = ld32(bp + 6 + 8 * ib);
        w[2] = ld16(bp);
    } else if constexpr (T == kTypeIQ2_XS) {
        w[0] = ld32(bp + 2 + 8 * ib);
        w[1] = ld32(bp + 6 + 8 * ib);
        w[2] = ld16(bp) | (static_cast<std::uint32_t>(bp[66 + ib]) << 16);
    } else if constexpr (T == kTypeIQ2_S) {
        w[0] = ld32(bp + 2 + 4 * ib);
        w[1] = ld32(bp + 34 + 4 * ib);
        w[2] = ld16(bp) | (static_cast<std::uint32_t>(bp[66 + ib]) << 16) |
               (static_cast<std::uint32_t>(bp[74 + ib]) << 24);
    } else if constexpr (T == kTypeIQ3_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib);
        w[1] = ld32(bp + 6 + 8 * ib);
        w[2] = ld32(bp + 66 + 4 * ib);
        w[3] = ld16(bp);
    } else if constexpr (T == kTypeIQ3_S) {
        w[0] = ld32a(bp + 2 + 8 * ib);
        w[1] = ld32a(bp + 6 + 8 * ib);
        w[2] = ld32a(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | (static_cast<std::uint32_t>(bp[66 + ib]) << 16) |
               (static_cast<std::uint32_t>((bp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) << 24);
    } else if constexpr (T == kTypeIQ4_XS) {
        const std::uint8_t* q = bp + 8 + 16 * ib;
        w[0] = ld32a(q);
        w[1] = ld32a(q + 4);
        w[2] = ld32a(q + 8);
        w[3] = ld32a(q + 12);
        const std::uint32_t sh = ld16(bp + 2);
        const int ls = static_cast<int>(((bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) |
                                        (((sh >> (2 * ib)) & 3u) << 4));
        w[4] = ld16(bp) | (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(ls - 32))) << 16);
    } else if constexpr (T == kTypeQ2_K) {
        const std::uint8_t* q = bp + 16 + 32 * (ib >> 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(q + 4 * k);
        w[8] = ld32a(bp + 80);
        w[9] = ld16(bp + 2 * ib) | (static_cast<std::uint32_t>(ib & 3) << 16);
    } else if constexpr (T == kTypeQ3_K) {
        const std::uint8_t* q = bp + 32 + 32 * (ib >> 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(q + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[8 + k] = ld32a(bp + 4 * k);
        const int sc0 = q3k_scale_byte(bp + 96, 2 * ib);
        const int sc1 = q3k_scale_byte(bp + 96, 2 * ib + 1);
        w[16] = ld16(bp + 108) |
                (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(sc0))) << 16) |
                (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(sc1))) << 24);
        w[17] = static_cast<std::uint32_t>(ib);
    } else if constexpr (T == kTypeQ4_K) {
        const std::uint8_t* q = bp + 16 + 32 * (ib >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(q + 4 * k);
        w[8] = ld32a(bp);
        const std::uint8_t* sc = bp + 4;
        w[9] = (ib < 4) ? (static_cast<std::uint32_t>(sc[ib]) | (static_cast<std::uint32_t>(sc[ib + 4]) << 8))
                        : (static_cast<std::uint32_t>(sc[ib + 4]) | (static_cast<std::uint32_t>(sc[ib - 4]) << 8) |
                           (static_cast<std::uint32_t>(sc[ib]) << 16));
        w[9] |= static_cast<std::uint32_t>(ib) << 24;
    } else if constexpr (T == kTypeQ5_K) {
        const std::uint8_t* q = bp + 48 + 32 * (ib >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(q + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[8 + k] = ld32a(bp + 16 + 4 * k);
        w[16] = ld32a(bp);
        const std::uint8_t* sc = bp + 4;
        w[17] = (ib < 4) ? (static_cast<std::uint32_t>(sc[ib]) | (static_cast<std::uint32_t>(sc[ib + 4]) << 8))
                         : (static_cast<std::uint32_t>(sc[ib + 4]) | (static_cast<std::uint32_t>(sc[ib - 4]) << 8) |
                            (static_cast<std::uint32_t>(sc[ib]) << 16));
        w[17] |= static_cast<std::uint32_t>(ib) << 24;
    } else if constexpr (T == kTypeQ6_K) {
        const int n = ib >> 2, r = ib & 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 64 * n + 32 * (r & 1) + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[8 + k] = ld32(bp + 128 + 32 * n + 4 * k);
        w[16] = ld16(bp + 208) | (ld16(bp + 192 + 8 * n + 2 * r) << 16);
        w[17] = static_cast<std::uint32_t>(r);
    }
}

// Register-lean K-quant cooperative load (2 adjacent lanes per row share 32B payloads via half-warp shuffle).
template <int T, int NW>
__device__ __forceinline__ void load_klean(const std::uint8_t* bp, int ib, int uj, std::uint32_t (&w)[NW]) {
    if constexpr (T == kTypeQ2_K) {
        const std::uint8_t* q = bp + 16 + 32 * (ib >> 2) + 16 * uj;
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(q + 4 * k);
        w[4] = ld32a(bp + 80);
        w[5] = ld16(bp + 2 * ib) | (static_cast<std::uint32_t>(ib & 3) << 16);
    } else if constexpr (T == kTypeQ3_K) {
        const std::uint8_t* q = bp + 32 + 32 * (ib >> 2) + 16 * uj;
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(q + 4 * k);
        const int sc0 = q3k_scale_byte(bp + 96, 2 * ib);
        const int sc1 = q3k_scale_byte(bp + 96, 2 * ib + 1);
        w[4] = ld16(bp + 108) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(sc0))) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(sc1))) << 24);
        w[5] = static_cast<std::uint32_t>(ib);
#pragma unroll
        for (int k = 0; k < 4; ++k) w[6 + k] = ld32a(bp + 16 * uj + 4 * k);
    } else if constexpr (T == kTypeQ4_K) {
        const std::uint8_t* q = bp + 16 + 32 * (ib >> 1) + 16 * uj;
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(q + 4 * k);
        w[4] = ld32a(bp);
        const std::uint8_t* sc = bp + 4;
        w[5] = (ib < 4) ? (static_cast<std::uint32_t>(sc[ib]) | (static_cast<std::uint32_t>(sc[ib + 4]) << 8))
                        : (static_cast<std::uint32_t>(sc[ib + 4]) | (static_cast<std::uint32_t>(sc[ib - 4]) << 8) |
                           (static_cast<std::uint32_t>(sc[ib]) << 16));
        w[5] |= static_cast<std::uint32_t>(ib) << 24;
    } else if constexpr (T == kTypeQ5_K) {
        const std::uint8_t* q = bp + 48 + 32 * (ib >> 1) + 16 * uj;
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(q + 4 * k);
        w[4] = ld32a(bp);
        const std::uint8_t* sc = bp + 4;
        w[5] = (ib < 4) ? (static_cast<std::uint32_t>(sc[ib]) | (static_cast<std::uint32_t>(sc[ib + 4]) << 8))
                        : (static_cast<std::uint32_t>(sc[ib + 4]) | (static_cast<std::uint32_t>(sc[ib - 4]) << 8) |
                           (static_cast<std::uint32_t>(sc[ib]) << 16));
        w[5] |= static_cast<std::uint32_t>(ib) << 24;
#pragma unroll
        for (int k = 0; k < 4; ++k) w[6 + k] = ld32a(bp + 16 + 16 * uj + 4 * k);
    } else if constexpr (T == kTypeQ6_K) {
        const int n = ib >> 2, r = ib & 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 64 * n + 32 * (r & 1) + 4 * k);
#pragma unroll
        for (int k = 0; k < 4; ++k) w[8 + k] = ld32(bp + 128 + 32 * n + 16 * uj + 4 * k);
        w[12] = ld16(bp + 208) | (ld16(bp + 192 + 8 * n + 2 * r) << 16);
        w[13] = static_cast<std::uint32_t>(r);
    }
}

template <int T, int NW>
__device__ __forceinline__ void expand_klean(const std::uint32_t (&w)[NW], int uj, unsigned mask,
                                             std::uint32_t (&f)[fmt_raw_words(T)]) {
    if constexpr (T == kTypeQ2_K || T == kTypeQ4_K) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t o = __shfl_xor_sync(mask, w[k], 1);
            f[k]     = uj ? o : w[k];
            f[4 + k] = uj ? w[k] : o;
        }
        f[8] = w[4];
        f[9] = w[5];
    } else if constexpr (T == kTypeQ3_K || T == kTypeQ5_K) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t o = __shfl_xor_sync(mask, w[k], 1);
            f[k]     = uj ? o : w[k];
            f[4 + k] = uj ? w[k] : o;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t o = __shfl_xor_sync(mask, w[6 + k], 1);
            f[8 + k]  = uj ? o : w[6 + k];
            f[12 + k] = uj ? w[6 + k] : o;
        }
        f[16] = w[4];
        f[17] = w[5];
    } else if constexpr (T == kTypeQ6_K) {
#pragma unroll
        for (int k = 0; k < 8; ++k) f[k] = w[k];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t o = __shfl_xor_sync(mask, w[8 + k], 1);
            f[8 + k]  = uj ? o : w[8 + k];
            f[12 + k] = uj ? w[8 + k] : o;
        }
        f[16] = w[12];
        f[17] = w[13];
    }
}

template <int T, int NW>
__device__ __forceinline__ void decode_unit(const std::uint32_t (&w)[NW], const std::uint8_t* grid,
                                            std::uint32_t (&q)[8], float& s0, float& s1) {
    if constexpr (T == kTypeQ1_0) {
        const std::uint32_t bits = w[0];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t nib = (bits >> (4 * k)) & 0x0Fu;
            const std::uint32_t z   = (~nib) & 0x0Fu;
            const std::uint32_t z01 = (z * 0x00204081u) & 0x01010101u;
            q[k] = (z01 * 0xFEu) | 0x01010101u;
        }
        s0 = s1 = half_at(w[1]);
    } else if constexpr (T == kTypeIQ2_XXS) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255u];
            const std::uint32_t v = (w[1] >> (7 * l)) & 127u;
            const std::uint32_t sb = v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
            signed8_nz(e.x, e.y, sb, q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[2]) * static_cast<float>((w[1] >> 27) | 1u) * 0.125f;
    } else if constexpr (T == kTypeIQ2_XS) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t q16 = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFFu;
            const uint2 e = g[q16 & 511u];
            const std::uint32_t v = (q16 >> 9) & 127u;
            const std::uint32_t sb = v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
            signed8_nz(e.x, e.y, sb, q[2 * l], q[2 * l + 1]);
        }
        const float d = half_at(w[2]);
        const std::uint32_t sc = (w[2] >> 16) & 255u;
        s0 = d * static_cast<float>(2u * (sc & 15u) + 1u) * 0.125f;
        s1 = d * static_cast<float>(2u * ((sc >> 4) & 15u) + 1u) * 0.125f;
    } else if constexpr (T == kTypeIQ2_S) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
        const std::uint32_t qh = (w[2] >> 16) & 255u;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u)];
            signed8_nz(e.x, e.y, (w[1] >> (8 * l)) & 255u, q[2 * l], q[2 * l + 1]);
        }
        const float d = half_at(w[2]);
        const std::uint32_t sc = w[2] >> 24;
        s0 = d * static_cast<float>(2u * (sc & 15u) + 1u) * 0.125f;
        s1 = d * static_cast<float>(2u * ((sc >> 4) & 15u) + 1u) * 0.125f;
    } else if constexpr (T == kTypeIQ3_XXS) {
        const std::uint32_t* g = reinterpret_cast<const std::uint32_t*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255u;
            const std::uint32_t i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255u;
            const std::uint32_t v = (w[2] >> (7 * l)) & 127u;
            const std::uint32_t sb = v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
            signed8_nz(g[i0], g[i1], sb, q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[3]) * static_cast<float>(2u * (w[2] >> 28) + 1u) * 0.25f;
    } else if constexpr (T == kTypeIQ3_S) {
        const std::uint32_t* g = reinterpret_cast<const std::uint32_t*>(grid);
        const std::uint32_t qh = (w[3] >> 16) & 255u;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255u;
            const std::uint32_t i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255u;
            signed8_nz(g[i0 | ((qh << (8 - 2 * l)) & 256u)], g[i1 | ((qh << (7 - 2 * l)) & 256u)],
                       (w[2] >> (8 * l)) & 255u, q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[3]) * static_cast<float>(1u + 2u * (w[3] >> 24));
    } else if constexpr (T == kTypeIQ4_XS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t x = w[k];
            const std::uint32_t b0 = static_cast<std::uint8_t>(qtab::kvalues_iq4nl[x & 0x0Fu]);
            const std::uint32_t b1 = static_cast<std::uint8_t>(qtab::kvalues_iq4nl[(x >> 8) & 0x0Fu]);
            const std::uint32_t b2 = static_cast<std::uint8_t>(qtab::kvalues_iq4nl[(x >> 16) & 0x0Fu]);
            const std::uint32_t b3 = static_cast<std::uint8_t>(qtab::kvalues_iq4nl[(x >> 24) & 0x0Fu]);
            q[k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const std::uint32_t h0 = static_cast<std::uint8_t>(qtab::kvalues_iq4nl[(x >> 4) & 0x0Fu]);
            const std::uint32_t h1 = static_cast<std::uint8_t>(qtab::kvalues_iq4nl[(x >> 12) & 0x0Fu]);
            const std::uint32_t h2 = static_cast<std::uint8_t>(qtab::kvalues_iq4nl[(x >> 20) & 0x0Fu]);
            const std::uint32_t h3 = static_cast<std::uint8_t>(qtab::kvalues_iq4nl[(x >> 28) & 0x0Fu]);
            q[4 + k] = h0 | (h1 << 8) | (h2 << 16) | (h3 << 24);
        }
        s0 = s1 = half_at(w[4]) * static_cast<float>(static_cast<std::int8_t>((w[4] >> 16) & 0xFFu));
    } else if constexpr (T == kTypeQ2_K) {
        // Bit-exact 0-ULP Q2_K int8_t fold: q[0..3] = sc0 * q_raw, q[4..7] = sc1 * q_raw in [0, 45].
        // Runs full-depth m16n8k32; packs (dmin_u16 | m0<<16 | m1<<20) into s1.
        const int sh = 2 * static_cast<int>((w[9] >> 16) & 3u);
        const std::uint32_t sc0 = w[9] & 0xFu, m0 = (w[9] >> 4) & 0xFu;
        const std::uint32_t sc1 = (w[9] >> 8) & 0xFu, m1 = (w[9] >> 12) & 0xFu;
#pragma unroll
        for (int k = 0; k < 4; ++k) q[k] = fold2_u32(w[k] >> sh, sc0);
#pragma unroll
        for (int k = 4; k < 8; ++k) q[k] = fold2_u32(w[k] >> sh, sc1);
        s0 = half_at(w[8]);
        s1 = __uint_as_float((w[8] >> 16) | (m0 << 16) | (m1 << 20));
    } else if constexpr (T == kTypeQ3_K) {
        // Bit-exact 0-ULP Q3_K int8_t fold: q[0..3] = -sc0 * q, q[4..7] = -sc1 * q in [-128, +124].
        // Runs full-depth m16n8k32; superblock scale negated once (s0 = s1 = -d).
        const int ib = static_cast<int>(w[17]), sh = 2 * (ib & 3);
        const Fold3Params fp0 = make_fold3(static_cast<int>(static_cast<std::int8_t>((w[16] >> 16) & 0xFFu)));
        const Fold3Params fp1 = make_fold3(static_cast<int>(static_cast<std::int8_t>((w[16] >> 24) & 0xFFu)));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t r4 = ((w[k] >> sh) & 0x03030303u) | (((w[8 + k] >> ib) & 0x01010101u) << 2);
            q[k] = fold3_apply(r4, fp0);
        }
#pragma unroll
        for (int k = 4; k < 8; ++k) {
            const std::uint32_t r4 = ((w[k] >> sh) & 0x03030303u) | (((w[8 + k] >> ib) & 0x01010101u) << 2);
            q[k] = fold3_apply(r4, fp1);
        }
        s0 = s1 = -half_at(w[16]);
    } else if constexpr (T == kTypeQ4_K) {
        const int ib = static_cast<int>(w[9] >> 24), sh = 4 * (ib & 1);
        std::uint32_t sc, mn;
        if (ib < 4) {
            sc = w[9] & 63u;
            mn = (w[9] >> 8) & 63u;
        } else {
            sc = (w[9] & 0xFu) | (((w[9] >> 8) & 0xC0u) >> 2);
            mn = ((w[9] >> 4) & 0xFu) | (((w[9] >> 16) & 0xC0u) >> 2);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = (w[k] >> sh) & 0x0F0F0F0Fu;
        s0 = half_at(w[8]) * static_cast<float>(sc);
        s1 = -(half_at(w[8] >> 16) * static_cast<float>(mn));
    } else if constexpr (T == kTypeQ5_K) {
        const int ib = static_cast<int>(w[17] >> 24), sh = 4 * (ib & 1);
        std::uint32_t sc, mn;
        if (ib < 4) {
            sc = w[17] & 63u;
            mn = (w[17] >> 8) & 63u;
        } else {
            sc = (w[17] & 0xFu) | (((w[17] >> 8) & 0xC0u) >> 2);
            mn = ((w[17] >> 4) & 0xFu) | (((w[17] >> 16) & 0xC0u) >> 2);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = ((w[k] >> sh) & 0x0F0F0F0Fu) | (((w[8 + k] >> ib) & 0x01010101u) << 4);
        }
        s0 = half_at(w[16]) * static_cast<float>(sc);
        s1 = -(half_at(w[16] >> 16) * static_cast<float>(mn));
    } else if constexpr (T == kTypeQ6_K) {
        const int r = static_cast<int>(w[17]), sl = 4 * (r >> 1), sh = 2 * r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t a = ((w[k] >> sl) & 0x0F0F0F0Fu) | (((w[8 + k] >> sh) & 0x03030303u) << 4);
            q[k] = ((a | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        const float d = half_at(w[16]);
        s0 = d * static_cast<float>(static_cast<std::int8_t>(w[16] >> 16));
        s1 = d * static_cast<float>(static_cast<std::int8_t>(w[16] >> 24));
    }
}

__device__ __forceinline__ const std::uint8_t* resolve_expert_gate(const WeightSource& ws, int e) {
    if (ws.gate_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.gate_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]);
    return static_cast<const std::uint8_t*>(ws.gate_base) + static_cast<std::size_t>(e) * ws.gate_stride;
}

__device__ __forceinline__ const std::uint8_t* resolve_expert_up(const WeightSource& ws, int e) {
    if (ws.up_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.up_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]) + ws.blob_up_off;
    return static_cast<const std::uint8_t*>(ws.up_base) + static_cast<std::size_t>(e) * ws.up_stride;
}

__device__ __forceinline__ const std::uint8_t* resolve_expert_down(const WeightSource& ws, int e) {
    if (ws.down_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.down_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]) + ws.blob_down_off;
    return static_cast<const std::uint8_t*>(ws.down_base) + static_cast<std::size_t>(e) * ws.down_stride;
}

// Coalesced SMEM-staged down epilogue aliasing retired wt double-buffer (1,152 B/warp, 0 bank conflicts).
template <int WW, bool DM16>
__device__ __forceinline__ void down_epilogue_coalesced(std::uint8_t* __restrict__ smem_base, void* __restrict__ dm,
                                                        const float (&acc)[4][2][4], int row0, int nrows, int rbase,
                                                        int dim) {
    const int ep_tid   = threadIdx.x;
    const int ep_lane  = ep_tid & 31;
    const int ep_warp  = ep_tid >> 5;
    const int ep_g     = ep_lane >> 2;
    const int ep_tig   = ep_lane & 3;
    const int ep_wf    = ep_warp % WW;
    const int ep_nb0   = 16 * (ep_warp / WW);
    const bool ep_on1  = ep_nb0 + 8 < nrows;
    float* ep32        = reinterpret_cast<float*>(smem_base + ep_warp * kDownEpBytes);
    const int col_base = rbase + 64 * ep_wf;
    const int c_lane   = ep_lane & 7;
    const int r_off    = ep_lane >> 3;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        if (n == 0 || ep_on1) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        ep32[(2 * ep_tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + ep_g] = acc[2 * p + ii][n][q];
                    }
                }
                __syncwarp();
                const int col = col_base + 32 * p + 4 * c_lane;
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int lr = r_off + 4 * rh;
                    const int r  = ep_nb0 + 8 * n + lr;
                    if (r < nrows) {
                        const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                        if constexpr (DM16) {
                            const float x0 = fminf(fmaxf(v4.x, -65504.0f), 65504.0f);
                            const float x1 = fminf(fmaxf(v4.y, -65504.0f), 65504.0f);
                            const float x2 = fminf(fmaxf(v4.z, -65504.0f), 65504.0f);
                            const float x3 = fminf(fmaxf(v4.w, -65504.0f), 65504.0f);
                            const __half2 lo = __floats2half2_rn(x0, x1);
                            const __half2 hi = __floats2half2_rn(x2, x3);
                            uint2 pk;
                            pk.x = *reinterpret_cast<const std::uint32_t*>(&lo);
                            pk.y = *reinterpret_cast<const std::uint32_t*>(&hi);
                            *reinterpret_cast<uint2*>(reinterpret_cast<std::uint16_t*>(dm) +
                                                      static_cast<std::size_t>(row0 + r) * dim + col) = pk;
                        } else {
                            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dm) +
                                                       static_cast<std::size_t>(row0 + r) * dim + col) = v4;
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// ---------------------------------------------------------------------------------------------------------------
// Core Fused MoE Prefill v2 Kernel (sm_80..sm_121)
//   - GU=true:  Fused Gate + Up + Clamped SwiGLU + In-Register Q8_1 quantization -> ha
//   - GU=false: Down projection -> coalesced SMEM-staged DM16 (FP16) or DM32 (FP32)
//   - WW=2:     TR=128, WR=128, AST=3, SWT=2 (reads tiles128)
//   - WW=4:     TR=64,  WR=256, AST=4, SWT=false + pf_l2 (reads tiles64)

template <int WT_G, int WT_U, bool GU, int WW, bool DM16 = false>
__global__ void __launch_bounds__(kThreads, 1)
fused_moe_v2_kernel(WeightSource ws_src, GroupTables tb, int e0, int e1, int dim, int hidden,
                    std::size_t g_row_bytes, std::size_t u_row_bytes, std::size_t d_row_bytes,
                    const std::uint8_t* __restrict__ act, std::uint8_t* __restrict__ ha_out,
                    void* __restrict__ dm_out, float swiglu_clamp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool MIXED = GU && (WT_G != WT_U);
    constexpr bool SWT = fmt_use_swt<WT_G, WT_U, GU, WW>();
    constexpr int WR = weight_rows(WW);
    constexpr int TR = tile_rows(WW);
    constexpr int AST = SWT ? kSwAst : kUnstagedAst;
    constexpr int WT_BYTES  = WR * kWLD;
    constexpr int WS_FLOATS = WR * 4;
    constexpr int ACT_STAGE = TR * kAB;
    constexpr int GRID_G_B  = fmt_grid_bytes(WT_G);
    constexpr int GRID_U_B  = MIXED ? fmt_grid_bytes(WT_U) : 0;
    constexpr int SW_NCH    = MIXED ? max_int(fmt_sw_chunks(WT_G), fmt_sw_chunks(WT_U)) : fmt_sw_chunks(WT_G);
    constexpr int SW_ROW    = 16 * SW_NCH;
    constexpr int SW_SPB    = MIXED ? 4 : fmt_sw_spb(WT_G);  // MIXED covers GSQ-RCO (IQ2_XXS/IQ2_S/Q2_K/Q3_K): all SPB=4!
    constexpr bool KLEAN_G  = fmt_is_klean(WT_G);
    constexpr bool KLEAN_U  = fmt_is_klean(WT_U);
    constexpr int RAW_G     = KLEAN_G ? fmt_lean_words(WT_G) : fmt_raw_words(WT_G);
    constexpr int RAW_U     = KLEAN_U ? fmt_lean_words(WT_U) : fmt_raw_words(WT_U);
    constexpr int RAW       = max_int(MIXED ? max_int(RAW_G, RAW_U) : RAW_G, 5);
    constexpr bool K16_G    = fmt_per16(WT_G);
    constexpr bool K16_U    = fmt_per16(WT_U);
    constexpr bool ANY_Q2K  = (WT_G == kTypeQ2_K) || (MIXED && WT_U == kTypeQ2_K);
    constexpr bool ANY_MIN  = fmt_has_min32(WT_G) || (MIXED && fmt_has_min32(WT_U));

    static_assert(kernel_smem_bytes<WT_G, WT_U, GU, WW>() <= kSmemOptIn, "fused_moe_v2 SMEM exceeds 99 KiB opt-in cap");
    static_assert(2 * WR <= kThreads, "every decode unit maps to a thread");

    extern __shared__ __align__(16) std::uint8_t smem[];
    std::uint8_t* wt      = smem;                                       // [2][WR][kWLD]
    float*        ws      = reinterpret_cast<float*>(wt + 2 * WT_BYTES);// [2][WR][4]
    std::uint8_t* stages  = reinterpret_cast<std::uint8_t*>(ws + 2 * WS_FLOATS); // [AST][TR][kAB]
    std::int32_t* srow    = reinterpret_cast<std::int32_t*>(stages + AST * ACT_STAGE); // [TR]
    std::uint8_t* sgrid_g = reinterpret_cast<std::uint8_t*>(srow + TR);
    std::uint8_t* sgrid_u = sgrid_g + GRID_G_B;
    std::uint8_t* sraw    = sgrid_u + GRID_U_B;                         // [2][WR][SW_ROW] when SWT

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int wf   = warp % WW;
    const int nb0  = 16 * (warp / WW);
    const int lm   = lane >> 3;
    const int l8   = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * kWLD + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * kAB + 16 * (lm & 1);

    if constexpr (GRID_G_B > 0) {
        const auto* gs = reinterpret_cast<const std::uint32_t*>(fmt_grid_src<WT_G>());
        for (int i = tid; i < GRID_G_B / 4; i += kThreads) reinterpret_cast<std::uint32_t*>(sgrid_g)[i] = gs[i];
    }
    if constexpr (GRID_U_B > 0) {
        const auto* gs = reinterpret_cast<const std::uint32_t*>(fmt_grid_src<WT_U>());
        for (int i = tid; i < GRID_U_B / 4; i += kThreads) reinterpret_cast<std::uint32_t*>(sgrid_u)[i] = gs[i];
    }

    const bool dec    = (tid < 2 * WR);
    const int  ur     = dec ? (tid >> 1) : 0;
    const int  uj     = tid & 1;
    const bool is_up  = GU && ((ur & 8) != 0);
    // Half-warp mask matching bit 4 of lane == bit 3 of ur (deadlock-free for mixed gate/up shuffles).
    const unsigned hmask = MIXED ? ((lane & 16) ? 0xFFFF0000u : 0x0000FFFFu) : 0xFFFFFFFFu;
    // Rotate copy threads onto non-decode warps when WW=2 (SWT=true) for better load/decode overlap.
    const int copy_tid = SWT ? (tid ^ (kThreads / 2)) : tid;

    const int rows_k = GU ? dim : hidden;
    const int rows_n = GU ? (2 * hidden) : dim;
    const int NS     = rows_k >> 6;           // 64-value stages along K
    const int NFB    = rows_n / WR;
    const int ACT_LD = NS * kAB;
    const int H_ROW_BYTES = (hidden >> 6) * kAB;

    const std::int32_t* ts_arr = (WW == 2) ? tb.ts128 : tb.ts64;
    const int2* tiles_arr      = reinterpret_cast<const int2*>((WW == 2) ? tb.tiles128 : tb.tiles64);
    const int t0    = ts_arr[e0];
    const int nwork = (ts_arr[e1] - t0) * NFB;
    if (nwork <= 0) return;

    __syncthreads();  // ensure codebooks are visible

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl    = tiles_arr[t0 + w / NFB];
        const int  fb    = w % NFB;
        const int  e     = tl.x;
        const int  row0  = tl.y;
        const int  nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const std::uint8_t* g_base = GU ? resolve_expert_gate(ws_src, e) : nullptr;
        const std::uint8_t* u_base = GU ? resolve_expert_up(ws_src, e)   : nullptr;
        const std::uint8_t* d_base = GU ? nullptr : resolve_expert_down(ws_src, e);
        const int rbase = fb * WR;

        auto row_ptr = [&](int rr) -> const std::uint8_t* {
            if constexpr (GU) {
                const int feat = fb * (WR / 2) + 8 * (rr >> 4) + (rr & 7);
                return (rr & 8) ? (u_base + static_cast<std::size_t>(feat) * u_row_bytes)
                                : (g_base + static_cast<std::size_t>(feat) * g_row_bytes);
            } else {
                return d_base + static_cast<std::size_t>(rbase + rr) * d_row_bytes;
            }
        };
        const std::uint8_t* const wrow = dec ? row_ptr(ur) : nullptr;

        // Weight staging (SWT=true for WW=2)
        auto sw_copy = [&](int j) {
            if constexpr (SWT) {
                if (j >= NS / SW_SPB) return;
                std::uint8_t* dst_slot = sraw + (j & 1) * (WR * SW_ROW);
                for (int c = copy_tid; c < WR * SW_NCH; c += kThreads) {
                    const int rr = c / SW_NCH;
                    const int k  = c - SW_NCH * rr;
                    const std::uint8_t* rp = row_ptr(rr);
                    if constexpr (!MIXED && WT_G == kTypeQ6_K) {
                        const std::uint8_t* bb = rp + static_cast<std::size_t>(j >> 1) * 210u;
                        const int n = j & 1;
                        const std::uint8_t *a, *en;
                        int dk;
                        if (k < 5)      { a = bb + 64 * n;           en = a + 64;   dk = k; }
                        else if (k < 8) { a = bb + 128 + 32 * n;     en = a + 32;   dk = k - 5; }
                        else            { a = bb + 192 + 8 * n;      en = bb + 210; dk = k - 8; }
                        const std::uint8_t* cs = reinterpret_cast<const std::uint8_t*>(
                            reinterpret_cast<std::uintptr_t>(a) & ~std::uintptr_t(15)) + 16 * dk;
                        if (cs < en) cp16(dst_slot + rr * SW_ROW + 16 * k, cs);
                    } else {
                        const int bs = (MIXED && (rr & 8)) ? fmt_block_bytes(WT_U) : fmt_block_bytes(WT_G);
                        const std::uint8_t* a = rp + static_cast<std::size_t>(j) * static_cast<std::size_t>(bs);
                        const std::uint8_t* cs = reinterpret_cast<const std::uint8_t*>(
                            reinterpret_cast<std::uintptr_t>(a) & ~std::uintptr_t(15)) + 16 * k;
                        if (cs < a + bs) cp16(dst_slot + rr * SW_ROW + 16 * k, cs);
                    }
                }
            }
        };

        auto load_stage_raw = [&](int s, std::uint32_t (&w_reg)[RAW]) {
            if (!dec) return;
            const int ib = 2 * (s & 3) + uj;
            if constexpr (SWT) {
                if constexpr (!MIXED && WT_G == kTypeQ6_K) {
                    const int j = s >> 1, n = j & 1, r = ib & 3;
                    const std::uint8_t* slot = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW;
                    const std::uint8_t* bb   = wrow + static_cast<std::size_t>(j >> 1) * 210u;
                    const std::uint8_t* pa   = slot + (reinterpret_cast<std::uintptr_t>(bb + 64 * n) & 15u);
                    const std::uint8_t* pb   = slot + 80 + (reinterpret_cast<std::uintptr_t>(bb + 128 + 32 * n) & 15u);
                    const std::uint8_t* pq   = slot + 128 + (reinterpret_cast<std::uintptr_t>(bb + 192 + 8 * n) & 15u);
#pragma unroll
                    for (int k = 0; k < 8; ++k) w_reg[k] = ld32(pa + 32 * (r & 1) + 4 * k);
#pragma unroll
                    for (int k = 0; k < 4; ++k) w_reg[8 + k] = ld32(pb + 16 * uj + 4 * k);
                    w_reg[12] = ld16(pq + 16 - 8 * n) | (ld16(pq + 2 * r) << 16);
                    w_reg[13] = static_cast<std::uint32_t>(r);
                } else {
                    const int j = s >> 2;
                    if constexpr (MIXED) {
                        if (is_up) {
                            const std::uint8_t* p0 = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW +
                                (reinterpret_cast<std::uintptr_t>(wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_U)) & 15u);
                            if constexpr (KLEAN_U) load_klean<WT_U>(p0, ib, uj, w_reg);
                            else                   load_unit_raw<WT_U>(p0, ib, w_reg);
                        } else {
                            const std::uint8_t* p0 = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW +
                                (reinterpret_cast<std::uintptr_t>(wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_G)) & 15u);
                            if constexpr (KLEAN_G) load_klean<WT_G>(p0, ib, uj, w_reg);
                            else                   load_unit_raw<WT_G>(p0, ib, w_reg);
                        }
                    } else {
                        const std::uint8_t* p0 = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW +
                            (reinterpret_cast<std::uintptr_t>(wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_G)) & 15u);
                        if constexpr (KLEAN_G) load_klean<WT_G>(p0, ib, uj, w_reg);
                        else                   load_unit_raw<WT_G>(p0, ib, w_reg);
                    }
                }
            } else {
                const int j = s >> 2;
                if constexpr (MIXED) {
                    if (is_up) {
                        const std::uint8_t* bp = wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_U);
                        if constexpr (KLEAN_U) load_klean<WT_U>(bp, ib, uj, w_reg);
                        else                   load_unit_raw<WT_U>(bp, ib, w_reg);
                    } else {
                        const std::uint8_t* bp = wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_G);
                        if constexpr (KLEAN_G) load_klean<WT_G>(bp, ib, uj, w_reg);
                        else                   load_unit_raw<WT_G>(bp, ib, w_reg);
                    }
                } else {
                    const std::uint8_t* bp = wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_G);
                    if constexpr (KLEAN_G) load_klean<WT_G>(bp, ib, uj, w_reg);
                    else                   load_unit_raw<WT_G>(bp, ib, w_reg);
                }
            }
        };

        auto put_decoded = [&](const std::uint32_t (&w_reg)[RAW], int buf) {
            if (!dec) return;
            std::uint32_t q[8];
            float s0 = 0.0f, s1 = 0.0f;
            if constexpr (MIXED) {
                if (is_up) {
                    if constexpr (KLEAN_U) {
                        std::uint32_t full[fmt_raw_words(WT_U)];
                        expand_klean<WT_U>(w_reg, uj, hmask, full);
                        decode_unit<WT_U>(full, sgrid_u, q, s0, s1);
                    } else {
                        decode_unit<WT_U>(w_reg, sgrid_u, q, s0, s1);
                    }
                } else {
                    if constexpr (KLEAN_G) {
                        std::uint32_t full[fmt_raw_words(WT_G)];
                        expand_klean<WT_G>(w_reg, uj, hmask, full);
                        decode_unit<WT_G>(full, sgrid_g, q, s0, s1);
                    } else {
                        decode_unit<WT_G>(w_reg, sgrid_g, q, s0, s1);
                    }
                }
            } else {
                if constexpr (KLEAN_G) {
                    std::uint32_t full[fmt_raw_words(WT_G)];
                    expand_klean<WT_G>(w_reg, uj, 0xffffffffu, full);
                    decode_unit<WT_G>(full, sgrid_g, q, s0, s1);
                } else {
                    decode_unit<WT_G>(w_reg, sgrid_g, q, s0, s1);
                }
            }
            uint4* dst = reinterpret_cast<uint4*>(wt + buf * WT_BYTES + ur * kWLD + 32 * uj);
            dst[0] = make_uint4(q[0], q[1], q[2], q[3]);
            dst[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *reinterpret_cast<float2*>(ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
        };

        auto prefetch_sb = [&](int sb) {
            if constexpr (!SWT) {
                if (dec && sb < (NS >> 2)) {
                    const int bs = (MIXED && is_up) ? fmt_block_bytes(WT_U) : fmt_block_bytes(WT_G);
                    pf_l2(wrow + static_cast<std::size_t>(sb) * bs + (uj ? (bs - 1) : 0));
                }
            }
        };

        __syncthreads();  // previous work item finished with SMEM
        if (tid < TR) {
            srow[tid] = (tid < nrows) ? (GU ? tb.src[row0 + tid] : (row0 + tid)) : -1;
        }
        if constexpr (!SWT) {
            prefetch_sb(0);
            prefetch_sb(1);
        }
        __syncthreads();

        auto load_act = [&](int s, int slot) {
            std::uint8_t* st = stages + slot * ACT_STAGE;
            for (int c = copy_tid; c < TR * 5; c += kThreads) {
                const int r = c / 5;
                const int q = c - 5 * r;
                if (r < nrows) {
                    cp16(st + r * kAB + q * 16,
                         act + static_cast<std::size_t>(srow[r]) * ACT_LD + static_cast<std::size_t>(s) * kAB + q * 16);
                }
            }
        };

        // Prologue: fill AST - 1 activation stages + initial 2 raw weight slots (when SWT=true).
#pragma unroll
        for (int s = 0; s < AST - 1; ++s) {
            if (s < NS) load_act(s, s);
            if constexpr (SWT) {
                if (s < 2) sw_copy(s);
            }
            cp_commit();
        }
        if constexpr (SWT) {
            if constexpr (SW_SPB == 2) cp_wait<0>();
            else                       cp_wait<AST - 2>();
            __syncthreads();
        }

        // When SWT=true (WW=2), raw weights live in fast SMEM (sraw), so we decode on-the-fly after MMA
        // instead of holding raw[RAW] live across the MMA loop (saves 10-14 regs -> 0 spills on sm_86/89/120!).
        // When SWT=false (WW=4), raw[RAW] prefetches next stage from global DRAM across the MMA loop.
        std::uint32_t raw[SWT ? 1 : RAW] = {};
        if constexpr (SWT) {
            std::uint32_t raw0[RAW];
            load_stage_raw(0, raw0);
            put_decoded(raw0, 0);
        } else {
            load_stage_raw(0, raw);
            put_decoded(raw, 0);
            if (1 < NS) load_stage_raw(1, raw);
        }

        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        int cur_slot = 0;
        for (int s = 0; s < NS; ++s) {
            const int cs = (AST == 3) ? cur_slot : (s & (AST - 1));
            const int ls = (AST == 3) ? (cs == 0 ? 2 : cs - 1) : ((s + AST - 1) & (AST - 1));
            cp_wait<AST - 2>();
            __syncthreads();
            if (s + AST - 1 < NS) load_act(s + AST - 1, ls);
            if constexpr (SWT) {
                if ((s % SW_SPB) == (SW_SPB - 1)) sw_copy(s / SW_SPB + 2);
            }
            cp_commit();
            if constexpr (!SWT) {
                if ((s & 3) == 0) prefetch_sb((s >> 2) + 2);
            }

            if (on0) {
                const std::uint8_t* W  = wt + (s & 1) * WT_BYTES;
                const float*        S  = ws + (s & 1) * WS_FLOATS;
                const std::uint8_t* sa = stages + cs * ACT_STAGE;
#pragma unroll 1
                for (int h = 0; h < 2; ++h) {
                    float dxh[2][2];
                    float sxh[2][2];
#pragma unroll
                    for (int n = 0; n < 2; ++n)
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) {
                            const int r_act = min(nb0 + 8 * n + 2 * tig + cc, nrows - 1);
                            const float d = *reinterpret_cast<const float*>(sa + r_act * kAB + 64 + 4 * h);
                            dxh[n][cc] = d;
                            if constexpr (ANY_MIN) {
                                sxh[n][cc] = d * (*reinterpret_cast<const float*>(sa + r_act * kAB + 72 + 4 * h));
                            }
                        }
                    std::uint32_t bq[4];
                    ldsm4(bq, sa + b_off + 32 * h);

                    int q2_u0[2][2], q2_u1[2][2];
                    if constexpr (ANY_Q2K) {
#pragma unroll
                        for (int nn = 0; nn < 2; ++nn) {
                            int t0 = __dp4a(static_cast<int>(bq[2 * nn]), 0x01010101, 0);
                            int t1 = __dp4a(static_cast<int>(bq[2 * nn + 1]), 0x01010101, 0);
                            t0 += __shfl_xor_sync(0xffffffffu, t0, 1);
                            t0 += __shfl_xor_sync(0xffffffffu, t0, 2);
                            t1 += __shfl_xor_sync(0xffffffffu, t1, 1);
                            t1 += __shfl_xor_sync(0xffffffffu, t1, 2);
                            q2_u0[nn][0] = __shfl_sync(0xffffffffu, t0, 8 * tig);
                            q2_u0[nn][1] = __shfl_sync(0xffffffffu, t0, 8 * tig + 4);
                            q2_u1[nn][0] = __shfl_sync(0xffffffffu, t1, 8 * tig);
                            q2_u1[nn][1] = __shfl_sync(0xffffffffu, t1, 8 * tig + 4);
                        }
                    }

#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        std::uint32_t a[4];
                        ldsm4(a, W + a_off + 16 * i * kWLD + 32 * h);
                        const float2 swa = *reinterpret_cast<const float2*>(S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                        const float2 swb = *reinterpret_cast<const float2*>(S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                        const float wa0 = swa.x, wa1 = swa.y, wb0 = swb.x, wb1 = swb.y;

                        float da_min = 0.0f, db_min = 0.0f;
                        int ma0 = 0, ma1 = 0, mb0 = 0, mb1 = 0;
                        if constexpr (WT_G == kTypeQ2_K) {
                            const std::uint32_t pa = __float_as_uint(wa1);
                            da_min = half_at(pa);
                            ma0 = static_cast<int>((pa >> 16) & 15u);
                            ma1 = static_cast<int>((pa >> 20) & 15u);
                        }
                        if constexpr ((!MIXED && WT_G == kTypeQ2_K) || (MIXED && WT_U == kTypeQ2_K)) {
                            const std::uint32_t pb = __float_as_uint(wb1);
                            db_min = half_at(pb);
                            mb0 = static_cast<int>((pb >> 16) & 15u);
                            mb1 = static_cast<int>((pb >> 20) & 15u);
                        }

#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            if constexpr (!MIXED) {
                                if constexpr (K16_G) {
                                    int d0[4], d1[4];
                                    mma16(d0, a[0], a[1], bq[2 * n]);
                                    mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const float v = fmaf(q < 2 ? wa1 : wb1, dotf(d1[q]),
                                                             (q < 2 ? wa0 : wb0) * dotf(d0[q]));
                                        acc[i][n][q] = fmaf(dxh[n][q & 1], v, acc[i][n][q]);
                                    }
                                } else if constexpr (WT_G == kTypeQ2_K) {
                                    int d[4];
                                    mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const int cc = q & 1;
                                        const int b_min = (q < 2) ? (ma0 * q2_u0[n][cc] + ma1 * q2_u1[n][cc])
                                                                  : (mb0 * q2_u0[n][cc] + mb1 * q2_u1[n][cc]);
                                        const float v = (q < 2 ? wa0 : wb0) * dotf(d[q]) -
                                                        (q < 2 ? da_min : db_min) * static_cast<float>(b_min);
                                        acc[i][n][q] = fmaf(dxh[n][cc], v, acc[i][n][q]);
                                    }
                                } else {
                                    int d[4];
                                    mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const float p = (q < 2 ? wa0 : wb0) * dxh[n][q & 1];
                                        acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                                        if constexpr (fmt_has_min32(WT_G)) {
                                            acc[i][n][q] = fmaf(q < 2 ? wa1 : wb1, sxh[n][q & 1], acc[i][n][q]);
                                        }
                                    }
                                }
                            } else {
                                // Mixed Gate (q < 2, WT_G) + Up (q >= 2, WT_U) in one fused MMA tile!
                                if constexpr (K16_G || K16_U) {
                                    int d0[4], d1[4];
                                    mma16(d0, a[0], a[1], bq[2 * n]);
                                    mma16(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const int cc = q & 1;
                                        if (q < 2) {
                                            if constexpr (K16_G) {
                                                const float v = fmaf(wa1, dotf(d1[q]), wa0 * dotf(d0[q]));
                                                acc[i][n][q] = fmaf(dxh[n][cc], v, acc[i][n][q]);
                                            } else if constexpr (WT_G == kTypeQ2_K) {
                                                const float df = dotf(d0[q]) + dotf(d1[q]);
                                                const int bm = ma0 * q2_u0[n][cc] + ma1 * q2_u1[n][cc];
                                                const float v = wa0 * df - da_min * static_cast<float>(bm);
                                                acc[i][n][q] = fmaf(dxh[n][cc], v, acc[i][n][q]);
                                            } else {
                                                const float df = dotf(d0[q]) + dotf(d1[q]);
                                                acc[i][n][q] = fmaf(wa0 * dxh[n][cc], df, acc[i][n][q]);
                                                if constexpr (fmt_has_min32(WT_G))
                                                    acc[i][n][q] = fmaf(wa1, sxh[n][cc], acc[i][n][q]);
                                            }
                                        } else {
                                            if constexpr (K16_U) {
                                                const float v = fmaf(wb1, dotf(d1[q]), wb0 * dotf(d0[q]));
                                                acc[i][n][q] = fmaf(dxh[n][cc], v, acc[i][n][q]);
                                            } else if constexpr (WT_U == kTypeQ2_K) {
                                                const float df = dotf(d0[q]) + dotf(d1[q]);
                                                const int bm = mb0 * q2_u0[n][cc] + mb1 * q2_u1[n][cc];
                                                const float v = wb0 * df - db_min * static_cast<float>(bm);
                                                acc[i][n][q] = fmaf(dxh[n][cc], v, acc[i][n][q]);
                                            } else {
                                                const float df = dotf(d0[q]) + dotf(d1[q]);
                                                acc[i][n][q] = fmaf(wb0 * dxh[n][cc], df, acc[i][n][q]);
                                                if constexpr (fmt_has_min32(WT_U))
                                                    acc[i][n][q] = fmaf(wb1, sxh[n][cc], acc[i][n][q]);
                                            }
                                        }
                                    }
                                } else {
                                    int d[4];
                                    mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const int cc = q & 1;
                                        if (q < 2) {
                                            if constexpr (WT_G == kTypeQ2_K) {
                                                const int bm = ma0 * q2_u0[n][cc] + ma1 * q2_u1[n][cc];
                                                const float v = wa0 * dotf(d[q]) - da_min * static_cast<float>(bm);
                                                acc[i][n][q] = fmaf(dxh[n][cc], v, acc[i][n][q]);
                                            } else {
                                                acc[i][n][q] = fmaf(wa0 * dxh[n][cc], dotf(d[q]), acc[i][n][q]);
                                                if constexpr (fmt_has_min32(WT_G))
                                                    acc[i][n][q] = fmaf(wa1, sxh[n][cc], acc[i][n][q]);
                                            }
                                        } else {
                                            if constexpr (WT_U == kTypeQ2_K) {
                                                const int bm = mb0 * q2_u0[n][cc] + mb1 * q2_u1[n][cc];
                                                const float v = wb0 * dotf(d[q]) - db_min * static_cast<float>(bm);
                                                acc[i][n][q] = fmaf(dxh[n][cc], v, acc[i][n][q]);
                                            } else {
                                                acc[i][n][q] = fmaf(wb0 * dxh[n][cc], dotf(d[q]), acc[i][n][q]);
                                                if constexpr (fmt_has_min32(WT_U))
                                                    acc[i][n][q] = fmaf(wb1, sxh[n][cc], acc[i][n][q]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (s + 1 < NS) {
                if constexpr (SWT) {
                    std::uint32_t raw_next[RAW];
                    load_stage_raw(s + 1, raw_next);
                    put_decoded(raw_next, (s + 1) & 1);
                } else {
                    put_decoded(raw, (s + 1) & 1);
                    if (s + 2 < NS) load_stage_raw(s + 2, raw);
                }
            }
            if constexpr (AST == 3) {
                if (++cur_slot == 3) cur_slot = 0;
            }
        }

        // Drain any remaining cp.async groups before aliasing SMEM or advancing to next work item.
        cp_wait<0>();

        if constexpr (GU) {
            if (on0) {
                const int blk = WW * fb + wf;
                const int hh  = blk & 1;
                const bool use_clamp = (swiglu_clamp > 0.0f);
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        float h_val[4];
                        float am = 0.0f;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float gt = acc[i][n][c];
                            float up = acc[i][n][2 + c];
                            if (use_clamp) {
                                gt = gt < swiglu_clamp ? gt : swiglu_clamp;
                                up = up < -swiglu_clamp ? -swiglu_clamp : (up > swiglu_clamp ? swiglu_clamp : up);
                            }
                            const float hv = __fdividef(gt, 1.0f + __expf(-gt)) * up;
                            h_val[i] = isfinite(hv) ? hv : 0.0f;
                            am = fmaxf(am, fabsf(h_val[i]));
                        }
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                        const bool live = (am >= kActFlush && isfinite(am));
                        const float inv = live ? (127.0f / am) : 0.0f;
                        int code[4];
                        int cs = 0;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            code[i] = live ? max(-127, min(127, __float2int_rn(h_val[i] * inv))) : 0;
                            cs += code[i];
                        }
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            std::uint8_t* o = ha_out + static_cast<std::size_t>(row0 + r) * H_ROW_BYTES +
                                              static_cast<std::size_t>(blk >> 1) * kAB;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                o[32 * hh + 8 * i + g] = static_cast<std::uint8_t>(static_cast<std::int8_t>(code[i]));
                            }
                            if (g == 0) {
                                *reinterpret_cast<float*>(o + 64 + 4 * hh) = live ? (am / 127.0f) : 0.0f;
                                *reinterpret_cast<float*>(o + 72 + 4 * hh) = static_cast<float>(cs);
                            }
                        }
                    }
                }
            }
        } else {
            __syncthreads();
            if (on0) {
                down_epilogue_coalesced<WW, DM16>(smem, dm_out, acc, row0, nrows, rbase, dim);
            }
            __syncthreads();
        }
    }
#else
    (void) ws_src; (void) tb; (void) e0; (void) e1; (void) dim; (void) hidden;
    (void) g_row_bytes; (void) u_row_bytes; (void) d_row_bytes;
    (void) act; (void) ha_out; (void) dm_out; (void) swiglu_clamp;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Device capability & dynamic SMEM attribute cache

struct DevCaps {
    bool valid = false;
    int major  = 0;
    int minor  = 0;
    int sms    = 0;
    int occ_w2 = 1;
    int occ_w4 = 1;
};

constexpr int kMaxDev = 32;

const DevCaps& get_dev_caps(int dev) {
    static std::mutex mu;
    static DevCaps caps[kMaxDev];
    static bool init[kMaxDev] = {};
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            cudaGetLastError();
            static const DevCaps none{};
            return none;
        }
    }
    if (dev < 0 || dev >= kMaxDev) {
        static const DevCaps none{};
        return none;
    }
    std::lock_guard<std::mutex> lock(mu);
    if (!init[dev]) {
        DevCaps c{};
        int maj = 0, min = 0, sms = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            c.major = maj;
            c.minor = min;
            c.sms   = sms;
            c.valid = (maj >= 8 && sms > 0);
        } else {
            cudaGetLastError();
        }
        caps[dev] = c;
        init[dev] = true;
    }
    return caps[dev];
}

template <int WT_G, int WT_U, bool GU, int WW, bool DM16 = false>
bool launch_int8_inst(const LaunchParams& p, const GroupTables& tb, int e0, int e1, int sms,
                      std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                      const void* xa, void* ha, void* dm, cudaStream_t st) {
    constexpr std::size_t sm = kernel_smem_bytes<WT_G, WT_U, GU, WW>();
    static std::atomic<unsigned> attr_done{0};
    int dev = 0;
    cudaGetDevice(&dev);
    const unsigned bit = 1u << (dev & 31);
    if (!(attr_done.load(std::memory_order_acquire) & bit)) {
        if (sm > 48u * 1024u) {
            if (cudaFuncSetAttribute(fused_moe_v2_kernel<WT_G, WT_U, GU, WW, DM16>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(sm)) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        attr_done.fetch_or(bit, std::memory_order_release);
    }
    const int nfb = (GU ? (2 * p.hidden) : p.dim) / weight_rows(WW);
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;
    const std::int64_t max_tiles = (WW == 2) ? (n_ent / 65 + 1) : static_cast<std::int64_t>(e1 - e0);
    const std::int64_t max_work = std::max<std::int64_t>(1, max_tiles * nfb);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>(max_work, static_cast<std::int64_t>(sms) * 2));
    fused_moe_v2_kernel<WT_G, WT_U, GU, WW, DM16><<<grid, kThreads, sm, st>>>(
        p.weights, tb, e0, e1, p.dim, p.hidden, g_rb, u_rb, d_rb,
        static_cast<const std::uint8_t*>(GU ? xa : ha),
        static_cast<std::uint8_t*>(ha), dm, p.swiglu_clamp);
    return cudaGetLastError() == cudaSuccess;
}

template <int WT_G, int WT_U>
bool launch_gu_pair(const LaunchParams& p, const GroupTables& tb, int e0, int e1, int sms,
                    std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                    const void* xa, void* ha, cudaStream_t st) {
    bool ok128 = launch_int8_inst<WT_G, WT_U, true, 2, false>(p, tb, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    bool ok64  = launch_int8_inst<WT_G, WT_U, true, 4, false>(p, tb, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    if (ok128 && ok64) {
        g_int8_gu_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_G == kTypeQ3_K || WT_U == kTypeQ3_K) g_q3k_folded_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_G == kTypeQ2_K || WT_U == kTypeQ2_K) g_q2k_folded_launches.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}

template <int WT_D>
bool launch_down_type(const LaunchParams& p, const GroupTables& tb, int e0, int e1, int sms,
                      std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                      void* ha, void* dm, cudaStream_t st) {
    bool ok = false;
    if (p.dm16) {
        ok = launch_int8_inst<WT_D, WT_D, false, 2, true>(p, tb, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st) &&
             launch_int8_inst<WT_D, WT_D, false, 4, true>(p, tb, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    } else {
        ok = launch_int8_inst<WT_D, WT_D, false, 2, false>(p, tb, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st) &&
             launch_int8_inst<WT_D, WT_D, false, 4, false>(p, tb, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    }
    if (ok) {
        g_int8_down_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_D == kTypeQ3_K) g_q3k_folded_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_D == kTypeQ2_K) g_q2k_folded_launches.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

bool is_gsq_rco_core(int t) {
    return t == kTypeIQ2_XXS || t == kTypeIQ2_S || t == kTypeQ2_K || t == kTypeQ3_K;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Public API

bool supported_type(int quant_type) { return fmt_block_bytes(quant_type) > 0; }

bool supported_gu_pair(int gate_type, int up_type) {
    if (!supported_type(gate_type) || !supported_type(up_type)) return false;
    if (gate_type == up_type) return true;
    return is_gsq_rco_core(gate_type) && is_gsq_rco_core(up_type);
}

bool supported_triplet(int gate_type, int up_type, int down_type) {
    return supported_gu_pair(gate_type, up_type) && supported_type(down_type);
}

std::size_t block_bytes(int quant_type) { return static_cast<std::size_t>(fmt_block_bytes(quant_type)); }

std::size_t row_bytes(int quant_type, int cols) {
    if (!supported_type(quant_type) || cols <= 0 || (cols % 256) != 0) return 0u;
    return static_cast<std::size_t>(cols / 256) * block_bytes(quant_type);
}

std::size_t matrix_bytes(int quant_type, int rows, int cols) {
    if (rows <= 0) return 0u;
    return static_cast<std::size_t>(rows) * row_bytes(quant_type, cols);
}

std::size_t act_bytes(std::int64_t rows, int cols) {
    if (rows <= 0 || cols <= 0 || (cols % 64) != 0) return 0u;
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 64) * kAB;
}

std::size_t group_scratch_bytes(std::int64_t n_ent, int n_slot) {
    if (n_ent <= 0 || n_slot <= 0) return 0u;
    const std::size_t max_t128 = static_cast<std::size_t>(n_ent / 65 + 2);
    const std::size_t max_t64  = static_cast<std::size_t>(n_slot + 1);
    std::size_t b = 0;
    b += align16(static_cast<std::size_t>(n_slot) * 4u);          // cnt
    b += align16(static_cast<std::size_t>(n_slot + 1) * 4u);      // off
    b += align16(static_cast<std::size_t>(n_slot) * 4u);          // fill
    b += align16(static_cast<std::size_t>(n_slot + 1) * 4u);      // ts128
    b += align16(static_cast<std::size_t>(n_slot + 1) * 4u);      // ts64
    b += align16(max_t128 * 8u);                                  // tiles128
    b += align16(max_t64 * 8u);                                   // tiles64
    b += align16(static_cast<std::size_t>(n_ent) * 4u);           // slot
    b += align16(static_cast<std::size_t>(n_ent) * 4u);           // src
    return b;
}

GroupTables group_tables_view(void* scratch, std::int64_t n_ent, int n_slot) {
    GroupTables tb{};
    if (scratch == nullptr || n_ent <= 0 || n_slot <= 0) return tb;
    auto* p = static_cast<std::uint8_t*>(scratch);
    const auto take = [&p](std::size_t bytes) -> std::int32_t* {
        auto* out = reinterpret_cast<std::int32_t*>(p);
        p += align16(bytes);
        return out;
    };
    const std::size_t max_t128 = static_cast<std::size_t>(n_ent / 65 + 2);
    const std::size_t max_t64  = static_cast<std::size_t>(n_slot + 1);
    tb.cnt      = take(static_cast<std::size_t>(n_slot) * 4u);
    tb.off      = take(static_cast<std::size_t>(n_slot + 1) * 4u);
    tb.fill     = take(static_cast<std::size_t>(n_slot) * 4u);
    tb.ts128    = take(static_cast<std::size_t>(n_slot + 1) * 4u);
    tb.ts64     = take(static_cast<std::size_t>(n_slot + 1) * 4u);
    tb.tiles128 = take(max_t128 * 8u);
    tb.tiles64  = take(max_t64 * 8u);
    tb.slot     = take(static_cast<std::size_t>(n_ent) * 4u);
    tb.src      = take(static_cast<std::size_t>(n_ent) * 4u);
    return tb;
}

std::size_t scratch_bytes(int dim, int hidden, int n_slot, int top_k, int n_tok, bool dm16) {
    if (dim <= 0 || hidden <= 0 || n_slot <= 0 || top_k <= 0 || n_tok <= 0) return 0u;
    const std::int64_t n_ent = static_cast<std::int64_t>(n_tok) * top_k;
    std::size_t b = 0;
    b += align16(group_scratch_bytes(n_ent, n_slot));
    b += align16(act_bytes(n_tok, dim));                                                    // xa (1x tokens!)
    b += align16(act_bytes(n_ent, hidden));                                                 // ha (in-reg Q8/FP8)
    b += align16(static_cast<std::size_t>(n_ent) * static_cast<std::size_t>(dim) * (dm16 ? 2u : 4u)); // dm
    return b + 256u;
}

bool int8_available(int dev) { return get_dev_caps(dev).valid; }

const char* active_backend_name(Backend req, int dev) {
    if (req == Backend::Mxfp8Sm120) return mxfp8_available(dev) ? "mxfp8_sm120" : "unavailable";
    if (req == Backend::Int8Tc) return int8_available(dev) ? "int8_tc_v2" : "unavailable";
    if (mxfp8_recommended(dev)) return "mxfp8_sm120";
    if (int8_available(dev)) return "int8_tc_v2";
    return "unavailable";
}

bool can_run(const LaunchParams& p, int dev) {
    if (!supported_triplet(p.gate_type, p.up_type, p.down_type)) return false;
    if (p.dim <= 0 || p.hidden <= 0 || (p.dim % 256) != 0 || (p.hidden % 256) != 0) return false;
    if (p.n_expert <= 0 || p.top_k <= 0 || p.n_tok <= 0) return false;
    if (p.routed_in == nullptr || p.ids == nullptr || p.rw == nullptr || p.latent_out == nullptr || p.scratch == nullptr)
        return false;
    const int n_slot = p.n_slot > 0 ? p.n_slot : p.n_expert;
    if (p.scratch_bytes < scratch_bytes(p.dim, p.hidden, n_slot, p.top_k, p.n_tok, p.dm16)) return false;
    const bool has_w =
        (p.weights.gate_ptrs != nullptr && p.weights.up_ptrs != nullptr && p.weights.down_ptrs != nullptr) ||
        (p.weights.blob_ptrs != nullptr) ||
        (p.weights.gate_base != nullptr && p.weights.up_base != nullptr && p.weights.down_base != nullptr);
    if (!has_w) return false;
    if (p.backend == Backend::Mxfp8Sm120) return mxfp8_available(dev);
    if (p.backend == Backend::Int8Tc) return int8_available(dev);
    return mxfp8_recommended(dev) || int8_available(dev);
}

bool fused_group_gpu(const std::int32_t* ids, std::int64_t n_ent, int top_k, int n_expert,
                     const std::int32_t* slot_of, int n_slot, void* scratch, void* stream) {
    if (ids == nullptr || scratch == nullptr || n_ent <= 0 || top_k <= 0 || n_expert <= 0 ||
        n_slot <= 0 || n_slot > 4096)
        return false;
    const auto st = static_cast<cudaStream_t>(stream);
    GroupTables tb = group_tables_view(scratch, n_ent, n_slot);
    if (cudaMemsetAsync(tb.cnt, 0, static_cast<std::size_t>(n_slot) * sizeof(std::int32_t), st) != cudaSuccess)
        return false;

    const unsigned blk = 256u;
    const unsigned g_cnt = static_cast<unsigned>(std::min<std::int64_t>((n_ent + blk - 1) / blk, 2048));
    const std::size_t sm_cnt = static_cast<std::size_t>(n_slot) * sizeof(std::int32_t);
    group_count_k<<<g_cnt, blk, sm_cnt, st>>>(ids, n_ent, n_expert, slot_of, n_slot, tb.cnt);

    if (n_slot <= 1024) {
        int sblk = 32;
        while (sblk < n_slot) sblk <<= 1;
        group_scan_bucketed_k<<<1, static_cast<unsigned>(sblk), 0, st>>>(tb, n_slot);
    } else {
        group_scan_bucketed_large_k<<<1, 1, 0, st>>>(tb, n_slot);
    }

    const unsigned g_plc = static_cast<unsigned>((n_ent + blk - 1) / blk);
    const std::size_t sm_plc = static_cast<std::size_t>(n_slot) * 2u * sizeof(std::int32_t);
    group_place_k<<<g_plc, blk, sm_plc, st>>>(ids, n_ent, top_k, n_expert, slot_of, n_slot, tb);

    g_group_launches.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

void quantize_tokens_q8(const float* x, std::int64_t n_tok, int cols, void* xa, void* stream) {
    if (x == nullptr || xa == nullptr || n_tok <= 0 || cols <= 0 || (cols % 64) != 0) return;
    const std::int64_t nblk = n_tok * (cols / 64);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((nblk + 7) / 8, 65535));
    quant_tokens_q8_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, nblk, static_cast<std::uint8_t*>(xa));
}

void combine_rows_v2(const void* dm, bool dm16, const std::int32_t* slot, const float* rw, int top_k, int dim,
                     int n_tok, float* latent, bool accumulate, void* stream) {
    if (dm == nullptr || slot == nullptr || rw == nullptr || latent == nullptr || n_tok <= 0 || dim <= 0 ||
        (dim & 3) != 0)
        return;
    const int dim4 = dim >> 2;
    const std::int64_t total = static_cast<std::int64_t>(n_tok) * dim4;
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
    const auto st = static_cast<cudaStream_t>(stream);
    if (dm16) {
        if (accumulate) combine_rows_v2_k<true, true><<<grid, 256, 0, st>>>(dm, slot, rw, top_k, dim4, n_tok, latent);
        else            combine_rows_v2_k<true, false><<<grid, 256, 0, st>>>(dm, slot, rw, top_k, dim4, n_tok, latent);
        g_combine_dm16_launches.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (accumulate) combine_rows_v2_k<false, true><<<grid, 256, 0, st>>>(dm, slot, rw, top_k, dim4, n_tok, latent);
        else            combine_rows_v2_k<false, false><<<grid, 256, 0, st>>>(dm, slot, rw, top_k, dim4, n_tok, latent);
        g_combine_dm32_launches.fetch_add(1, std::memory_order_relaxed);
    }
}

bool run_int8_experts(const LaunchParams& p, const GroupTables& tb, const void* xa, void* ha, void* dm, void* stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    const DevCaps& caps = get_dev_caps(dev);
    if (!caps.valid) return false;
    if (!supported_triplet(p.gate_type, p.up_type, p.down_type)) return false;

    const int n_slot = p.n_slot > 0 ? p.n_slot : p.n_expert;
    const int e0 = p.e0;
    const int e1 = p.e1 > 0 ? p.e1 : n_slot;
    if (e0 < 0 || e1 <= e0 || e1 > n_slot) return false;

    const std::size_t g_rb = row_bytes(p.gate_type, p.dim);
    const std::size_t u_rb = row_bytes(p.up_type, p.dim);
    const std::size_t d_rb = row_bytes(p.down_type, p.hidden);
    const auto st = static_cast<cudaStream_t>(stream);

    bool ok_gu = false;
    if (p.gate_type == p.up_type) {
        switch (p.gate_type) {
            case kTypeQ1_0:    ok_gu = launch_gu_pair<kTypeQ1_0,    kTypeQ1_0   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeIQ2_XXS: ok_gu = launch_gu_pair<kTypeIQ2_XXS, kTypeIQ2_XXS>(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeIQ2_XS:  ok_gu = launch_gu_pair<kTypeIQ2_XS,  kTypeIQ2_XS >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeIQ2_S:   ok_gu = launch_gu_pair<kTypeIQ2_S,   kTypeIQ2_S  >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeQ2_K:    ok_gu = launch_gu_pair<kTypeQ2_K,    kTypeQ2_K   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeQ3_K:    ok_gu = launch_gu_pair<kTypeQ3_K,    kTypeQ3_K   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeIQ3_XXS: ok_gu = launch_gu_pair<kTypeIQ3_XXS, kTypeIQ3_XXS>(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeIQ3_S:   ok_gu = launch_gu_pair<kTypeIQ3_S,   kTypeIQ3_S  >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeIQ4_XS:  ok_gu = launch_gu_pair<kTypeIQ4_XS,  kTypeIQ4_XS >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeQ4_K:    ok_gu = launch_gu_pair<kTypeQ4_K,    kTypeQ4_K   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeQ5_K:    ok_gu = launch_gu_pair<kTypeQ5_K,    kTypeQ5_K   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            case kTypeQ6_K:    ok_gu = launch_gu_pair<kTypeQ6_K,    kTypeQ6_K   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break;
            default: return false;
        }
    } else {
        // Mixed gate_type != up_type across all 4 official GSQ-RCO quants (12 cross pairs)
        const int key = (p.gate_type << 8) | p.up_type;
#define CASE_MIX(G, U) case ((G) << 8) | (U): ok_gu = launch_gu_pair<G, U>(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, xa, ha, st); break
        switch (key) {
            CASE_MIX(kTypeIQ2_XXS, kTypeIQ2_S);
            CASE_MIX(kTypeIQ2_XXS, kTypeQ2_K);
            CASE_MIX(kTypeIQ2_XXS, kTypeQ3_K);
            CASE_MIX(kTypeIQ2_S,   kTypeIQ2_XXS);
            CASE_MIX(kTypeIQ2_S,   kTypeQ2_K);
            CASE_MIX(kTypeIQ2_S,   kTypeQ3_K);
            CASE_MIX(kTypeQ2_K,    kTypeIQ2_XXS);
            CASE_MIX(kTypeQ2_K,    kTypeIQ2_S);
            CASE_MIX(kTypeQ2_K,    kTypeQ3_K);
            CASE_MIX(kTypeQ3_K,    kTypeIQ2_XXS);
            CASE_MIX(kTypeQ3_K,    kTypeIQ2_S);
            CASE_MIX(kTypeQ3_K,    kTypeQ2_K);
            default: return false;
        }
#undef CASE_MIX
    }
    if (!ok_gu) return false;

    switch (p.down_type) {
        case kTypeQ1_0:    return launch_down_type<kTypeQ1_0   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeIQ2_XXS: return launch_down_type<kTypeIQ2_XXS>(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeIQ2_XS:  return launch_down_type<kTypeIQ2_XS >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeIQ2_S:   return launch_down_type<kTypeIQ2_S  >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ2_K:    return launch_down_type<kTypeQ2_K   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ3_K:    return launch_down_type<kTypeQ3_K   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeIQ3_XXS: return launch_down_type<kTypeIQ3_XXS>(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeIQ3_S:   return launch_down_type<kTypeIQ3_S  >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeIQ4_XS:  return launch_down_type<kTypeIQ4_XS >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ4_K:    return launch_down_type<kTypeQ4_K   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ5_K:    return launch_down_type<kTypeQ5_K   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ6_K:    return launch_down_type<kTypeQ6_K   >(p, tb, e0, e1, caps.sms, g_rb, u_rb, d_rb, ha, dm, st);
        default: return false;
    }
}

bool run_fused_moe(const LaunchParams& p, void* stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (!can_run(p, dev)) return false;

    const int n_slot = p.n_slot > 0 ? p.n_slot : p.n_expert;
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;

    auto* base = static_cast<std::uint8_t*>(p.scratch);
    const std::size_t grp_b = align16(group_scratch_bytes(n_ent, n_slot));
    const std::size_t xa_b  = align16(act_bytes(p.n_tok, p.dim));
    const std::size_t ha_b  = align16(act_bytes(n_ent, p.hidden));

    void* grp_ptr = base;
    void* xa_ptr  = base + grp_b;
    void* ha_ptr  = base + grp_b + xa_b;
    void* dm_ptr  = base + grp_b + xa_b + ha_b;

    if (!fused_group_gpu(p.ids, n_ent, p.top_k, p.n_expert, p.slot_of, n_slot, grp_ptr, stream)) return false;
    const GroupTables tb = group_tables_view(grp_ptr, n_ent, n_slot);

    const bool use_mxfp8 =
        ((p.backend == Backend::Mxfp8Sm120) || (p.backend == Backend::Auto && mxfp8_recommended(dev))) &&
        mxfp8_available(dev) && mxfp8_supports_triplet(p.gate_type, p.up_type, p.down_type);

    bool ok = false;
    if (use_mxfp8) {
        quantize_tokens_mxfp8(p.routed_in, p.n_tok, p.dim, xa_ptr, stream);
        ok = run_mxfp8_experts(p, tb, xa_ptr, ha_ptr, dm_ptr, stream);
    } else {
        quantize_tokens_q8(p.routed_in, p.n_tok, p.dim, xa_ptr, stream);
        ok = run_int8_experts(p, tb, xa_ptr, ha_ptr, dm_ptr, stream);
    }
    if (!ok) return false;

    combine_rows_v2(dm_ptr, p.dm16, tb.slot, p.rw, p.top_k, p.dim, p.n_tok, p.latent_out, p.accumulate, stream);
    return cudaGetLastError() == cudaSuccess;
}

Stats stats() {
    return Stats{
        g_group_launches.load(std::memory_order_relaxed),
        g_int8_gu_launches.load(std::memory_order_relaxed),
        g_int8_down_launches.load(std::memory_order_relaxed),
        g_q3k_folded_launches.load(std::memory_order_relaxed),
        g_q2k_folded_launches.load(std::memory_order_relaxed),
        g_mxfp8_gu_launches.load(std::memory_order_relaxed),
        g_mxfp8_down_launches.load(std::memory_order_relaxed),
        g_combine_dm16_launches.load(std::memory_order_relaxed),
        g_combine_dm32_launches.load(std::memory_order_relaxed),
    };
}

void reset_stats() {
    g_group_launches.store(0, std::memory_order_relaxed);
    g_int8_gu_launches.store(0, std::memory_order_relaxed);
    g_int8_down_launches.store(0, std::memory_order_relaxed);
    g_q3k_folded_launches.store(0, std::memory_order_relaxed);
    g_q2k_folded_launches.store(0, std::memory_order_relaxed);
    g_mxfp8_gu_launches.store(0, std::memory_order_relaxed);
    g_mxfp8_down_launches.store(0, std::memory_order_relaxed);
    g_combine_dm16_launches.store(0, std::memory_order_relaxed);
    g_combine_dm32_launches.store(0, std::memory_order_relaxed);
}

namespace detail {
void record_mxfp8_gu() { g_mxfp8_gu_launches.fetch_add(1, std::memory_order_relaxed); }
void record_mxfp8_down() { g_mxfp8_down_launches.fetch_add(1, std::memory_order_relaxed); }
}  // namespace detail

}  // namespace strata::hy4_flash::fused_moe_v2
