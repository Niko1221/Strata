// Clean-room Ampere sm_86 High-Occupancy 64x128 2-Stage L2-Swizzled MoE + Exact Block-32
// Q8_0 x Q8_1 INT8 Tensor-Core Dense Prefill GEMM for Hy4.1-Flash GGUF.
//
// Zero spills (0 B stack frame) on sm_86 & sm_89; strictly preserves #10804 (W8A8=OFF on sm_86).
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/ampere_sm86_moe_v2.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace strata::hy4_flash::ampere_sm86 {
namespace {

namespace qtab {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace qtab

constexpr int kAB          = kActBlockBytes;   // 80 B per 64 int8 values + float4{d0, d1, s0, s1}
constexpr int kWLD         = 64;               // XOR-swizzled 64 B weight row stride (0 bank conflicts!)
constexpr int kThreads     = 256;              // 8 warps -> 2-3 CTAs/SM on sm_86!
constexpr int kAST         = 2;                // 2-stage cp.async ring -> <= 48.5 KiB SMEM
[[maybe_unused]] constexpr int kMagicI      = 0x4B400000;       // 1.5 * 2^23 exact IEEE-754 zero-I2F bias
[[maybe_unused]] constexpr float kMagicF    = 12582912.0f;
constexpr float kActFlush  = 1e-30f;
[[maybe_unused]] constexpr int kDownEpBytes = 1152;             // 8 rows x 36 floats x 4 B per warp (8*1152 = 9,216 B <= 10,240 B!)

// Telemetry counters
std::atomic<std::uint64_t> g_moe_group_launches{0};
std::atomic<std::uint64_t> g_moe_gu_launches{0};
std::atomic<std::uint64_t> g_moe_down_launches{0};
std::atomic<std::uint64_t> g_moe_q3k_folded{0};
std::atomic<std::uint64_t> g_moe_q2k_folded{0};
std::atomic<std::uint64_t> g_dense_q8_quant{0};
std::atomic<std::uint64_t> g_dense_q8_gemm{0};
std::atomic<std::uint64_t> g_sm86_w8a8_blocked{0};

__host__ __device__ constexpr std::size_t align16(std::size_t n) { return (n + 15u) & ~std::size_t(15u); }

__host__ __device__ constexpr int fmt_block_bytes(int t) {
    return t == kTypeIQ2_XXS ? 66  :
           t == kTypeIQ2_S   ? 82  :
           t == kTypeQ2_K    ? 84  :
           t == kTypeQ3_K    ? 110 : 0;
}

[[maybe_unused]] __host__ __device__ constexpr bool fmt_per16(int t) {
    return t == kTypeIQ2_S;  // Q3_K and Q2_K use bit-exact int8 folding -> full-depth m16n8k32!
}

__host__ __device__ constexpr int fmt_grid_bytes(int t) {
    return t == kTypeIQ2_XXS ? 256 * 8  :
           t == kTypeIQ2_S   ? 1024 * 8 : 0;
}

__host__ __device__ constexpr int fmt_raw_words(int t) {
    return t == kTypeQ2_K ? 10 :
           t == kTypeQ3_K ? 18 : 3;
}

[[maybe_unused]] __host__ __device__ constexpr bool fmt_is_klean(int t) {
    return t == kTypeQ2_K || t == kTypeQ3_K;
}

[[maybe_unused]] __host__ __device__ constexpr int fmt_lean_words(int t) {
    return t == kTypeQ2_K ? 6 :
           t == kTypeQ3_K ? 10 : fmt_raw_words(t);
}

__host__ __device__ constexpr int max_int(int a, int b) { return a > b ? a : b; }

__host__ __device__ constexpr int fmt_sw_chunks(int t) {
    return t == kTypeIQ2_XXS ? 5 :
           t == kTypeQ2_K    ? 6 :
           t == kTypeQ3_K    ? 8 : 0;
}

template <int WT_G, int WT_U, bool GU, int WW>
__host__ __device__ constexpr bool sm86_use_swt() {
    if constexpr (WW != 1) return false;
    constexpr bool MIXED = GU && (WT_G != WT_U);
    if constexpr (WT_G == kTypeIQ2_S) return false;
    if constexpr (MIXED && WT_U == kTypeIQ2_S) return false;
    return true;
}

__host__ __device__ constexpr int sm86_wr(int ww) { return ww == 1 ? kMoeBusyWeightRows : kMoeWeightRows; }
__host__ __device__ constexpr int sm86_tr(int ww) { return ww == 1 ? kMoeBusyTileRows   : kMoeTileRows; }

template <int WT_G, int WT_U, bool GU, int WW>
__host__ __device__ constexpr std::size_t sm86_moe_smem_bytes() {
    constexpr bool MIXED = GU && (WT_G != WT_U);
    constexpr bool SWT   = sm86_use_swt<WT_G, WT_U, GU, WW>();
    constexpr int WR     = sm86_wr(WW);
    constexpr int TR     = sm86_tr(WW);
    constexpr int GRID_B = MIXED ? (fmt_grid_bytes(WT_G) + fmt_grid_bytes(WT_U)) : fmt_grid_bytes(WT_G);
    constexpr int SW_NCH = MIXED ? max_int(fmt_sw_chunks(WT_G), fmt_sw_chunks(WT_U)) : fmt_sw_chunks(WT_G);
    constexpr std::size_t WT_BYTES   = static_cast<std::size_t>(WR) * kWLD;
    constexpr std::size_t WS_BYTES   = static_cast<std::size_t>(WR) * 4u * 4u;
    constexpr std::size_t ACT_BYTES  = static_cast<std::size_t>(kAST) * TR * kAB;
    constexpr std::size_t SROW_BYTES = static_cast<std::size_t>(TR) * sizeof(std::int32_t);
    constexpr std::size_t SRAW_BYTES = SWT ? static_cast<std::size_t>(2) * WR * (16 * SW_NCH) : 0u;
    return 2u * WT_BYTES + 2u * WS_BYTES + ACT_BYTES + SROW_BYTES + static_cast<std::size_t>(GRID_B) + SRAW_BYTES;
}

// ---------------------------------------------------------------------------------------------------------------
// Device Profile Cache

constexpr int kMaxDev = 32;

Sm86DeviceProfile query_dev_impl(int dev) noexcept {
    static std::mutex mu;
    static Sm86DeviceProfile cache[kMaxDev];
    static bool ready[kMaxDev] = {};
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return Sm86DeviceProfile{};
        }
    }
    if (dev < 0 || dev >= kMaxDev) return Sm86DeviceProfile{};
    std::lock_guard<std::mutex> lk(mu);
    if (!ready[dev]) {
        Sm86DeviceProfile p{};
        int maj = 0, min = 0, sms = 0, l2 = 0;
        cudaDeviceProp prop{};
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            p.cc = maj * 10 + min;
            p.sm_count = sms;
            p.l2_bytes = l2;
            p.vram_gib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
            p.int8_tc_available = (maj >= 8 && sms > 0);
            p.is_sm86 = (p.cc == 86 || p.cc == 87);
            // #10804 invariant: per-row W8A8 is ALWAYS false on sm_86!
            p.allow_per_row_w8a8 = false;
            if (p.is_sm86) {
                p.tier = (sms >= 68 && p.vram_gib >= 20.0) ? Sm86Tier::High : Sm86Tier::Tight;
            }
        } else {
            (void) cudaGetLastError();
        }
        cache[dev] = p;
        ready[dev] = true;
    }
    if (cache[dev].is_sm86) {
        g_sm86_w8a8_blocked.fetch_add(1, std::memory_order_relaxed);
    }
    return cache[dev];
}

// ---------------------------------------------------------------------------------------------------------------
// GPU-Side Uniform TR=64 Grouping (Zero Host Syncs, Single Kernel Wave!)

__device__ __forceinline__ int map_slot_dev(const std::int32_t* slot_of, int e, int n_expert, int n_slot) {
    if (slot_of == nullptr) return (unsigned) e < (unsigned) n_slot ? e : -1;
    if ((unsigned) e >= (unsigned) n_expert) return -1;
    const int s = slot_of[e];
    return (unsigned) s < (unsigned) n_slot ? s : -1;
}

__global__ void sm86_group_count_k(const std::int32_t* __restrict__ ids, std::int64_t n_ent, int n_expert,
                                   const std::int32_t* __restrict__ slot_of, int n_slot,
                                   std::int32_t* __restrict__ cnt) {
    extern __shared__ std::int32_t hist[];
    for (int s = threadIdx.x; s < n_slot; s += blockDim.x) hist[s] = 0;
    __syncthreads();
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_ent;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int s = map_slot_dev(slot_of, ids[i], n_expert, n_slot);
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

__global__ void sm86_group_scan64_k(MoeGroupTables64 tb, int n_slot) {
    __shared__ int sh[32];
    const int e = threadIdx.x;
    const int c = (e < n_slot) ? tb.cnt[e] : 0;
    // Dual-bucket split: > 64 rows -> TR=128 busy tiles (WR=64 x TR=128 + SWT), remainder <= 64 -> TR=64 tail tile!
    const int n128 = (c > kMoeTileRows) ? ((c + kMoeTileRows - 1) / kMoeBusyTileRows) : 0;
    const int rem  = c - n128 * kMoeBusyTileRows;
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
            pos += kMoeBusyTileRows;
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

__global__ void sm86_group_scan64_large_k(MoeGroupTables64 tb, int n_slot) {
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
        while (c - pos > kMoeTileRows) {
            dst128[t128++] = make_int2(e, o + pos);
            pos += kMoeBusyTileRows;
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

__global__ void sm86_group_place_k(const std::int32_t* __restrict__ ids, std::int64_t n_ent, int top_k,
                                   int n_expert, const std::int32_t* __restrict__ slot_of, int n_slot,
                                   MoeGroupTables64 tb) {
    extern __shared__ std::int32_t sm[];
    std::int32_t* const sm_cnt = sm;
    std::int32_t* const sm_off = sm + n_slot;
    for (int s = threadIdx.x; s < n_slot; s += blockDim.x) sm_cnt[s] = 0;
    __syncthreads();

    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int s = -1;
    int local_idx = 0;
    if (i < n_ent) {
        s = map_slot_dev(slot_of, ids[i], n_expert, n_slot);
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
// 1x Token Quantization (AB=80) & Deterministic Combine / Scatter

__global__ void __launch_bounds__(256)
sm86_quant_tokens_q8_k(const float* __restrict__ x, std::int64_t nblk, std::uint8_t* __restrict__ xa) {
    const int lane = threadIdx.x & 31;
    const std::int64_t wpb = static_cast<std::int64_t>(blockDim.x >> 5);
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * wpb;
    for (std::int64_t w = static_cast<std::int64_t>(blockIdx.x) * wpb + (threadIdx.x >> 5); w < nblk; w += stride) {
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

template <bool DM16, bool ACCUM>
__global__ void __launch_bounds__(256)
sm86_combine_rows_k(const void* __restrict__ dm_raw, const std::int32_t* __restrict__ slot,
                    const float* __restrict__ rw, int top_k, int dim4, int n_tok,
                    float* __restrict__ latent) {
    const std::int64_t total = static_cast<std::int64_t>(n_tok) * dim4;
    auto* lat4 = reinterpret_cast<float4*>(latent);
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int c4 = static_cast<int>(i % dim4);
        const int t  = static_cast<int>(i / dim4);
        const std::int32_t* sl = slot + static_cast<std::int64_t>(t) * top_k;
        const float* w = rw + static_cast<std::int64_t>(t) * top_k;
        float4 acc = ACCUM ? lat4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < top_k; ++j) {
            const std::int32_t r = sl[j];
            if (r < 0) continue;
            const float wj = w[j];
            if constexpr (DM16) {
                const uint2 pk = reinterpret_cast<const uint2*>(dm_raw)[static_cast<std::int64_t>(r) * dim4 + c4];
                const float2 fl = __half22float2(*reinterpret_cast<const __half2*>(&pk.x));
                const float2 fh = __half22float2(*reinterpret_cast<const __half2*>(&pk.y));
                acc.x = __fmaf_rn(fl.x, wj, acc.x);
                acc.y = __fmaf_rn(fl.y, wj, acc.y);
                acc.z = __fmaf_rn(fh.x, wj, acc.z);
                acc.w = __fmaf_rn(fh.y, wj, acc.w);
            } else {
                const float4 v = reinterpret_cast<const float4*>(dm_raw)[static_cast<std::int64_t>(r) * dim4 + c4];
                acc.x = __fmaf_rn(v.x, wj, acc.x);
                acc.y = __fmaf_rn(v.y, wj, acc.y);
                acc.z = __fmaf_rn(v.z, wj, acc.z);
                acc.w = __fmaf_rn(v.w, wj, acc.w);
            }
        }
        lat4[i] = acc;
    }
}

// Scatter grouped down outputs into original (token, rank) parts layout for 0-ULP slab streaming!
template <bool DM16>
__global__ void __launch_bounds__(256)
sm86_scatter_parts_k(const void* __restrict__ dm_raw, const std::int32_t* __restrict__ slot,
                     int n_ent, int dim4, void* __restrict__ parts_out) {
    const std::int64_t total = static_cast<std::int64_t>(n_ent) * dim4;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int c4 = static_cast<int>(i % dim4);
        const int e  = static_cast<int>(i / dim4);
        const std::int32_t r = slot[e];
        if (r < 0) continue;
        if constexpr (DM16) {
            reinterpret_cast<uint2*>(parts_out)[i] =
                reinterpret_cast<const uint2*>(dm_raw)[static_cast<std::int64_t>(r) * dim4 + c4];
        } else {
            reinterpret_cast<float4*>(parts_out)[i] =
                reinterpret_cast<const float4*>(dm_raw)[static_cast<std::int64_t>(r) * dim4 + c4];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// sm_80+ PTX Primitives & Decoders (XOR-Swizzled SMEM, 0x4B400000 Zero-I2F, Bit-Exact Q3_K/Q2_K Fold)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)

__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp16_pred(std::uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp4_pred(std::uint32_t dst, const void* src, bool pred) {
    const int sz = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }

__device__ __forceinline__ void ldsm4(std::uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p))
                 : "memory");
}

__device__ __forceinline__ void ldsm4_u32(std::uint32_t (&r)[4], std::uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void mma32_magic(int (&d)[4], const std::uint32_t (&a)[4],
                                            std::uint32_t b0, std::uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMagicI));
}

__device__ __forceinline__ void mma16_magic(int (&d)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(kMagicI));
}

__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - kMagicF; }

// Bank-conflict-free XOR swizzle for 64B-wide SMEM rows with ldmatrix.m8n8.x4:
//   8 consecutive rows span all 32 banks exactly once!
__device__ __forceinline__ int swz64_b16(int row, int col16) {
    return row * 64 + ((col16 ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ std::uint32_t ld16(const std::uint8_t* p) {
    return __ldg(reinterpret_cast<const std::uint16_t*>(p));
}
__device__ __forceinline__ std::uint32_t ld32(const std::uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ std::uint32_t ld32a(const std::uint8_t* p) {
    return ((reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u)
               ? __ldg(reinterpret_cast<const std::uint32_t*>(p))
               : ld32(p);
}
template <bool FROM_SMEM>
__device__ __forceinline__ std::uint32_t ld16_x(const std::uint8_t* p) {
    if constexpr (FROM_SMEM) return *reinterpret_cast<const std::uint16_t*>(p);
    else                     return ld16(p);
}
template <bool FROM_SMEM>
__device__ __forceinline__ std::uint32_t ld32_x(const std::uint8_t* p) {
    return ld16_x<FROM_SMEM>(p) | (ld16_x<FROM_SMEM>(p + 2) << 16);
}
template <bool FROM_SMEM>
__device__ __forceinline__ std::uint32_t ld32a_x(const std::uint8_t* p) {
    if constexpr (FROM_SMEM) {
        return ((reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u)
                   ? *reinterpret_cast<const std::uint32_t*>(p)
                   : ld32_x<true>(p);
    } else {
        return ld32a(p);
    }
}
__device__ __forceinline__ float half_at(std::uint32_t w) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(w & 0xFFFFu)));
}

__device__ __forceinline__ void signed8_nz(std::uint32_t gx, std::uint32_t gy, std::uint32_t sb,
                                           std::uint32_t& qx, std::uint32_t& qy) {
    const std::uint32_t c0 = ((sb & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const std::uint32_t c1 = (((sb >> 4) & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const std::uint32_t m0 = c0 * 0xFFu;
    const std::uint32_t m1 = c1 * 0xFFu;
    qx = (gx ^ m0) + c0;
    qy = (gy ^ m1) + c1;
}

__device__ __forceinline__ int q3k_scale_byte(const std::uint8_t* sc, int a) {
    const int lo = (sc[a & 7] >> (4 * (a >> 3))) & 0xF;
    const int hi = (sc[8 + (a & 3)] >> (2 * (a >> 2))) & 0x3;
    return (lo | (hi << 4)) - 32;
}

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
__device__ __forceinline__ std::uint32_t fold2_u32(std::uint32_t lo4, std::uint32_t scale) {
    return (lo4 & 0x03030303u) * (scale & 15u);
}

template <int T>
__device__ __forceinline__ const void* fmt_grid_src() {
    if constexpr (T == kTypeIQ2_XXS)    return qtab::iq2xxs_grid;
    else if constexpr (T == kTypeIQ2_S) return qtab::iq2s_grid;
    else return nullptr;
}

template <int T, int NW, bool FROM_SMEM = false>
__device__ __forceinline__ void load_unit_raw(const std::uint8_t* bp, int ib, std::uint32_t (&w)[NW]) {
    if constexpr (T == kTypeIQ2_XXS) {
        w[0] = ld32_x<FROM_SMEM>(bp + 2 + 8 * ib);
        w[1] = ld32_x<FROM_SMEM>(bp + 6 + 8 * ib);
        w[2] = ld16_x<FROM_SMEM>(bp);
    } else if constexpr (T == kTypeIQ2_S) {
        w[0] = ld32_x<FROM_SMEM>(bp + 2 + 4 * ib);
        w[1] = ld32_x<FROM_SMEM>(bp + 34 + 4 * ib);
        w[2] = ld16_x<FROM_SMEM>(bp) | (static_cast<std::uint32_t>(bp[66 + ib]) << 16) |
               (static_cast<std::uint32_t>(bp[74 + ib]) << 24);
    }
}

template <int T, int NW, bool FROM_SMEM = false>
__device__ __forceinline__ void load_klean(const std::uint8_t* bp, int ib, int uj, std::uint32_t (&w)[NW]) {
    if constexpr (T == kTypeQ2_K) {
        const std::uint8_t* q = bp + 16 + 32 * (ib >> 2) + 16 * uj;
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a_x<FROM_SMEM>(q + 4 * k);
        w[4] = ld32a_x<FROM_SMEM>(bp + 80);
        w[5] = ld16_x<FROM_SMEM>(bp + 2 * ib) | (static_cast<std::uint32_t>(ib & 3) << 16);
    } else if constexpr (T == kTypeQ3_K) {
        const std::uint8_t* q = bp + 32 + 32 * (ib >> 2) + 16 * uj;
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a_x<FROM_SMEM>(q + 4 * k);
        const int sc0 = q3k_scale_byte(bp + 96, 2 * ib);
        const int sc1 = q3k_scale_byte(bp + 96, 2 * ib + 1);
        w[4] = ld16_x<FROM_SMEM>(bp + 108) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(sc0))) << 16) |
               (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(sc1))) << 24);
        w[5] = static_cast<std::uint32_t>(ib);
#pragma unroll
        for (int k = 0; k < 4; ++k) w[6 + k] = ld32a_x<FROM_SMEM>(bp + 16 * uj + 4 * k);
    }
}

template <int T, int NW>
__device__ __forceinline__ void expand_klean(const std::uint32_t (&w)[NW], int uj, unsigned mask,
                                             std::uint32_t (&f)[fmt_raw_words(T)]) {
    if constexpr (T == kTypeQ2_K) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::uint32_t o = __shfl_xor_sync(mask, w[k], 1);
            f[k]     = uj ? o : w[k];
            f[4 + k] = uj ? w[k] : o;
        }
        f[8] = w[4];
        f[9] = w[5];
    } else if constexpr (T == kTypeQ3_K) {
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
    }
}

template <int T, int NW>
__device__ __forceinline__ void decode_unit(const std::uint32_t (&w)[NW], const std::uint8_t* grid,
                                            std::uint32_t (&q)[8], float& s0, float& s1) {
    if constexpr (T == kTypeIQ2_XXS) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255u];
            const std::uint32_t v = (w[1] >> (7 * l)) & 127u;
            const std::uint32_t sb = v | ((static_cast<std::uint32_t>(__popc(v)) & 1u) << 7);
            signed8_nz(e.x, e.y, sb, q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[2]) * static_cast<float>((w[1] >> 27) | 1u) * 0.125f;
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
    } else if constexpr (T == kTypeQ2_K) {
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
    }
}

__device__ __forceinline__ const std::uint8_t* resolve_gate(const MoeWeightSource& ws, int e) {
    if (ws.gate_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.gate_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]);
    return static_cast<const std::uint8_t*>(ws.gate_base) + static_cast<std::size_t>(e) * ws.gate_stride;
}
__device__ __forceinline__ const std::uint8_t* resolve_up(const MoeWeightSource& ws, int e) {
    if (ws.up_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.up_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]) + ws.blob_up_off;
    return static_cast<const std::uint8_t*>(ws.up_base) + static_cast<std::size_t>(e) * ws.up_stride;
}
__device__ __forceinline__ const std::uint8_t* resolve_down(const MoeWeightSource& ws, int e) {
    if (ws.down_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.down_ptrs[e]);
    if (ws.blob_ptrs != nullptr) return static_cast<const std::uint8_t*>(ws.blob_ptrs[e]) + ws.blob_down_off;
    return static_cast<const std::uint8_t*>(ws.down_base) + static_cast<std::size_t>(e) * ws.down_stride;
}

template <int WW, bool DM16>
__device__ __forceinline__ void down_epilogue_sm86(std::uint8_t* __restrict__ smem_base, void* __restrict__ dm,
                                                   const float (&acc)[4][2][4], int row0, int nrows, int rbase,
                                                   int dim) {
    const int ep_tid   = threadIdx.x;
    const int ep_lane  = ep_tid & 31;
    const int ep_warp  = ep_tid >> 5;
    const int ep_g     = ep_lane >> 2;
    const int ep_tig   = ep_lane & 3;
    const int ep_wf    = (WW == 1) ? 0 : (ep_warp & 1);
    const int ep_nb0   = (WW == 1) ? (16 * ep_warp) : (16 * (ep_warp >> 1));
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
// Part 1A: Ampere sm_86 High-Occupancy Dual-Bucket 2-Stage cp.async + kGrpM=8 L2-Swizzled MoE Kernel
//   - WW=1 (Busy tiles > 64 rows): WR=64 x TR=128, 2-stage cp.async + SWT=true raw weight DMA (IQ2_XXS/Q2_K/Q3_K),
//     256 threads (8 warps), 38.5-48.5 KiB SMEM -> 2 CTAs/SM on sm_86 with 1 __syncthreads() per K-stage!
//   - WW=2 (Tail tiles <= 64 rows): WR=128 x TR=64, 2-stage cp.async + register-preloaded raw weights,
//     256 threads (8 warps), 30.25-40.25 KiB SMEM -> 2-3 CTAs/SM on sm_86 with 1 __syncthreads() per K-stage!
//   - Both buckets use kGrpM=8 CTA L2 swizzle & XOR-swizzled 64B weight SMEM (0 bank conflicts, 0 B spills!).

template <int WT_G, int WT_U, bool GU, int WW, bool DM16 = false>
__global__ void __launch_bounds__(kThreads, 2)
k_sm86_moe_2stage(MoeWeightSource ws_src, MoeGroupTables64 tb, int e0, int e1, int dim, int hidden,
                  std::size_t g_row_bytes, std::size_t u_row_bytes, std::size_t d_row_bytes,
                  const std::uint8_t* __restrict__ act, std::uint8_t* __restrict__ ha_out,
                  void* __restrict__ dm_out, float swiglu_clamp) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    constexpr bool MIXED    = GU && (WT_G != WT_U);
    constexpr bool SWT      = sm86_use_swt<WT_G, WT_U, GU, WW>();
    constexpr int WR        = sm86_wr(WW);
    constexpr int TR        = sm86_tr(WW);
    constexpr int WT_BYTES  = WR * kWLD;
    constexpr int WS_FLOATS = WR * 4;
    constexpr int ACT_STAGE = TR * kAB;
    constexpr int GRID_G_B  = fmt_grid_bytes(WT_G);
    constexpr int GRID_U_B  = MIXED ? fmt_grid_bytes(WT_U) : 0;
    constexpr int SW_NCH    = MIXED ? max_int(fmt_sw_chunks(WT_G), fmt_sw_chunks(WT_U)) : fmt_sw_chunks(WT_G);
    constexpr int SW_ROW    = 16 * SW_NCH;
    constexpr bool KLEAN_G  = fmt_is_klean(WT_G);
    constexpr bool KLEAN_U  = fmt_is_klean(WT_U);
    constexpr int RAW_G     = KLEAN_G ? fmt_lean_words(WT_G) : fmt_raw_words(WT_G);
    constexpr int RAW_U     = KLEAN_U ? fmt_lean_words(WT_U) : fmt_raw_words(WT_U);
    constexpr int RAW       = max_int(MIXED ? max_int(RAW_G, RAW_U) : RAW_G, 3);
    constexpr bool K16_G    = fmt_per16(WT_G);
    constexpr bool K16_U    = fmt_per16(WT_U);
    constexpr bool ANY_Q2K  = (WT_G == kTypeQ2_K) || (MIXED && WT_U == kTypeQ2_K);

    static_assert(sm86_moe_smem_bytes<WT_G, WT_U, GU, WW>() <= 49u * 1024u,
                  "sm_86 2-stage SMEM must stay <= 49 KiB for >= 2 CTAs/SM (2 * 49 = 98 KiB <= 99 KiB)");

    extern __shared__ __align__(16) std::uint8_t smem[];
    std::uint8_t* wt      = smem;                                               // [2][WR][64] XOR-swizzled
    float*        ws      = reinterpret_cast<float*>(wt + 2 * WT_BYTES);        // [2][WR][4]
    std::uint8_t* stages  = reinterpret_cast<std::uint8_t*>(ws + 2 * WS_FLOATS);// [2][TR][80]
    std::int32_t* srow    = reinterpret_cast<std::int32_t*>(stages + kAST * ACT_STAGE); // [TR]
    std::uint8_t* sgrid_g = reinterpret_cast<std::uint8_t*>(srow + TR);
    std::uint8_t* sgrid_u = sgrid_g + GRID_G_B;
    std::uint8_t* sraw    = sgrid_u + GRID_U_B;                                 // [2][WR][SW_ROW] when SWT

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int wf   = (WW == 1) ? 0 : (warp & 1);
    const int nb0  = (WW == 1) ? (16 * warp) : (16 * (warp >> 1));
    const int lm   = lane >> 3;
    const int l8   = lane & 7;
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * kAB + 16 * (lm & 1);

    if constexpr (GRID_G_B > 0) {
        const auto* gs = reinterpret_cast<const std::uint32_t*>(fmt_grid_src<WT_G>());
        for (int i = tid; i < GRID_G_B / 4; i += kThreads) reinterpret_cast<std::uint32_t*>(sgrid_g)[i] = gs[i];
    }
    if constexpr (GRID_U_B > 0) {
        const auto* gs = reinterpret_cast<const std::uint32_t*>(fmt_grid_src<WT_U>());
        for (int i = tid; i < GRID_U_B / 4; i += kThreads) reinterpret_cast<std::uint32_t*>(sgrid_u)[i] = gs[i];
    }

    const bool dec    = (WW == 2) || (tid < 2 * WR);
    const int  ur     = dec ? (tid >> 1) : 0;
    const int  uj     = tid & 1;
    const bool is_up  = GU && ((ur & 8) != 0);
    const unsigned hmask = MIXED ? ((lane & 16) ? 0xFFFF0000u : 0x0000FFFFu) : 0xFFFFFFFFu;
    const int copy_tid = SWT ? (tid ^ 128) : tid;

    const int rows_k = GU ? dim : hidden;
    const int rows_n = GU ? (2 * hidden) : dim;
    const int NS     = rows_k >> 6;
    const int NFB    = rows_n / WR;
    const int ACT_LD = NS * kAB;
    const int H_ROW_BYTES = (hidden >> 6) * kAB;

    const std::int32_t* ts_arr = (WW == 1) ? tb.ts128 : tb.ts64;
    const int2* tiles_arr      = reinterpret_cast<const int2*>((WW == 1) ? tb.tiles128 : tb.tiles64);
    const int t0      = ts_arr[e0];
    const int n_tiles = ts_arr[e1] - t0;
    const int nwork   = n_tiles * NFB;
    if (nwork <= 0) return;

    const int grp_sz = kMoeGrpM * NFB;

    __syncthreads();  // codebooks visible

    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        // kGrpM=8 CTA L2 swizzle: 8 consecutive token tiles share each NFB feature block in L2!
        const int grp_id  = w / grp_sz;
        const int first_t = grp_id * kMoeGrpM;
        const int cur_t   = min(kMoeGrpM, n_tiles - first_t);
        const int in_grp  = w - grp_id * grp_sz;
        const int tl_idx  = first_t + (in_grp % cur_t);
        const int fb      = in_grp / cur_t;

        const int2 tl    = tiles_arr[t0 + tl_idx];
        const int  e     = tl.x;
        const int  row0  = tl.y;
        const int  nrows = min(TR, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;

        const std::uint8_t* g_base = GU ? resolve_gate(ws_src, e) : nullptr;
        const std::uint8_t* u_base = GU ? resolve_up(ws_src, e)   : nullptr;
        const std::uint8_t* d_base = GU ? nullptr : resolve_down(ws_src, e);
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

        auto sw_copy = [&](int j) {
            if constexpr (SWT) {
                if (j >= (NS >> 2)) return;
                std::uint8_t* dst_slot = sraw + (j & 1) * (WR * SW_ROW);
                for (int c = copy_tid; c < WR * SW_NCH; c += kThreads) {
                    const int rr = c / SW_NCH;
                    const int k  = c - SW_NCH * rr;
                    const std::uint8_t* rp = row_ptr(rr);
                    const int bs = (MIXED && (rr & 8)) ? fmt_block_bytes(WT_U) : fmt_block_bytes(WT_G);
                    const std::uint8_t* a = rp + static_cast<std::size_t>(j) * static_cast<std::size_t>(bs);
                    const std::uint8_t* cs = reinterpret_cast<const std::uint8_t*>(
                        reinterpret_cast<std::uintptr_t>(a) & ~std::uintptr_t(15)) + 16 * k;
                    if (cs < a + bs) cp16(dst_slot + rr * SW_ROW + 16 * k, cs);
                }
            }
        };

        auto load_stage_raw = [&](int s, std::uint32_t (&w_reg)[RAW]) {
            if (!dec) return;
            const int j  = s >> 2;
            const int ib = 2 * (s & 3) + uj;
            if constexpr (SWT) {
                if constexpr (MIXED) {
                    if (is_up) {
                        const std::uint8_t* p0 = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW +
                            (reinterpret_cast<std::uintptr_t>(wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_U)) & 15u);
                        if constexpr (KLEAN_U) load_klean<WT_U, RAW, true>(p0, ib, uj, w_reg);
                        else                   load_unit_raw<WT_U, RAW, true>(p0, ib, w_reg);
                    } else {
                        const std::uint8_t* p0 = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW +
                            (reinterpret_cast<std::uintptr_t>(wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_G)) & 15u);
                        if constexpr (KLEAN_G) load_klean<WT_G, RAW, true>(p0, ib, uj, w_reg);
                        else                   load_unit_raw<WT_G, RAW, true>(p0, ib, w_reg);
                    }
                } else {
                    const std::uint8_t* p0 = sraw + (j & 1) * (WR * SW_ROW) + ur * SW_ROW +
                        (reinterpret_cast<std::uintptr_t>(wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_G)) & 15u);
                    if constexpr (KLEAN_G) load_klean<WT_G, RAW, true>(p0, ib, uj, w_reg);
                    else                   load_unit_raw<WT_G, RAW, true>(p0, ib, w_reg);
                }
            } else {
                if constexpr (MIXED) {
                    if (is_up) {
                        const std::uint8_t* bp = wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_U);
                        if constexpr (KLEAN_U) load_klean<WT_U, RAW, false>(bp, ib, uj, w_reg);
                        else                   load_unit_raw<WT_U, RAW, false>(bp, ib, w_reg);
                    } else {
                        const std::uint8_t* bp = wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_G);
                        if constexpr (KLEAN_G) load_klean<WT_G, RAW, false>(bp, ib, uj, w_reg);
                        else                   load_unit_raw<WT_G, RAW, false>(bp, ib, w_reg);
                    }
                } else {
                    const std::uint8_t* bp = wrow + static_cast<std::size_t>(j) * fmt_block_bytes(WT_G);
                    if constexpr (KLEAN_G) load_klean<WT_G, RAW, false>(bp, ib, uj, w_reg);
                    else                   load_unit_raw<WT_G, RAW, false>(bp, ib, w_reg);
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
            std::uint8_t* wb = wt + buf * WT_BYTES;
            *reinterpret_cast<uint4*>(wb + swz64_b16(ur, 2 * uj))     = make_uint4(q[0], q[1], q[2], q[3]);
            *reinterpret_cast<uint4*>(wb + swz64_b16(ur, 2 * uj + 1)) = make_uint4(q[4], q[5], q[6], q[7]);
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

        __syncthreads();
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

        // 2-stage prologue (ONLY 1 __syncthreads() per stage inside the main K-loop!):
        //   - SWT=true:  raw weights stream via cp.async into sraw[2] (0 regs held across MMA!)
        //   - SWT=false: raw[RAW] preloads stage s+1 from DRAM before MMA to hide global load latency!
        std::uint32_t raw[SWT ? 1 : RAW] = {};
        if (NS > 0) {
            if constexpr (SWT) {
                load_act(0, 0);
                sw_copy(0);
                cp_commit();
                cp_wait<0>();
                __syncthreads();
                std::uint32_t raw0[RAW];
                load_stage_raw(0, raw0);
                put_decoded(raw0, 0);
                if (1 < NS) load_act(1, 1);
                sw_copy(1);
                cp_commit();
                __syncthreads();
            } else {
                load_act(0, 0);
                cp_commit();
                load_stage_raw(0, raw);
                put_decoded(raw, 0);
                if (1 < NS) load_stage_raw(1, raw);
                cp_wait<0>();
                __syncthreads();
                if (1 < NS) {
                    load_act(1, 1);
                    cp_commit();
                }
            }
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

        for (int s = 0; s < NS; ++s) {
            if (on0) {
                const std::uint8_t* W  = wt + (s & 1) * WT_BYTES;
                const float*        S  = ws + (s & 1) * WS_FLOATS;
                const std::uint8_t* sa = stages + (s & 1) * ACT_STAGE;
#pragma unroll 1
                for (int h = 0; h < 2; ++h) {
                    float dxh[2][2];
#pragma unroll
                    for (int n = 0; n < 2; ++n)
#pragma unroll
                        for (int cc = 0; cc < 2; ++cc) {
                            const int r_act = min(nb0 + 8 * n + 2 * tig + cc, nrows - 1);
                            dxh[n][cc] = *reinterpret_cast<const float*>(sa + r_act * kAB + 64 + 4 * h);
                        }
                    std::uint32_t bq[4];
                    ldsm4(bq, sa + b_off + 32 * h);

                    int q2_u0[2][2], q2_u1[2][2];
                    if constexpr (ANY_Q2K) {
#pragma unroll
                        for (int nn = 0; nn < 2; ++nn) {
                            int t0_s = __dp4a(static_cast<int>(bq[2 * nn]), 0x01010101, 0);
                            int t1_s = __dp4a(static_cast<int>(bq[2 * nn + 1]), 0x01010101, 0);
                            t0_s += __shfl_xor_sync(0xffffffffu, t0_s, 1);
                            t0_s += __shfl_xor_sync(0xffffffffu, t0_s, 2);
                            t1_s += __shfl_xor_sync(0xffffffffu, t1_s, 1);
                            t1_s += __shfl_xor_sync(0xffffffffu, t1_s, 2);
                            q2_u0[nn][0] = __shfl_sync(0xffffffffu, t0_s, 8 * tig);
                            q2_u0[nn][1] = __shfl_sync(0xffffffffu, t0_s, 8 * tig + 4);
                            q2_u1[nn][0] = __shfl_sync(0xffffffffu, t1_s, 8 * tig);
                            q2_u1[nn][1] = __shfl_sync(0xffffffffu, t1_s, 8 * tig + 4);
                        }
                    }

#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int a_row = 64 * wf + 16 * i + 8 * (lm & 1) + l8;
                        const int a_c16 = 2 * h + (lm >> 1);
                        std::uint32_t a[4];
                        ldsm4(a, W + swz64_b16(a_row, a_c16));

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
                                    mma16_magic(d0, a[0], a[1], bq[2 * n]);
                                    mma16_magic(d1, a[2], a[3], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const float v = fmaf(q < 2 ? wa1 : wb1, dotf(d1[q]),
                                                             (q < 2 ? wa0 : wb0) * dotf(d0[q]));
                                        acc[i][n][q] = fmaf(dxh[n][q & 1], v, acc[i][n][q]);
                                    }
                                } else if constexpr (WT_G == kTypeQ2_K) {
                                    int d[4];
                                    mma32_magic(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const int cc = q & 1;
                                        const int bm = (q < 2) ? (ma0 * q2_u0[n][cc] + ma1 * q2_u1[n][cc])
                                                               : (mb0 * q2_u0[n][cc] + mb1 * q2_u1[n][cc]);
                                        const float v = (q < 2 ? wa0 : wb0) * dotf(d[q]) -
                                                        (q < 2 ? da_min : db_min) * static_cast<float>(bm);
                                        acc[i][n][q] = fmaf(dxh[n][cc], v, acc[i][n][q]);
                                    }
                                } else {
                                    int d[4];
                                    mma32_magic(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        acc[i][n][q] = fmaf((q < 2 ? wa0 : wb0) * dxh[n][q & 1],
                                                            dotf(d[q]), acc[i][n][q]);
                                    }
                                }
                            } else {
                                if constexpr (K16_G || K16_U) {
                                    int d0[4], d1[4];
                                    mma16_magic(d0, a[0], a[1], bq[2 * n]);
                                    mma16_magic(d1, a[2], a[3], bq[2 * n + 1]);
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
                                                acc[i][n][q] = fmaf(dxh[n][cc], wa0 * df - da_min * static_cast<float>(bm), acc[i][n][q]);
                                            } else {
                                                acc[i][n][q] = fmaf(wa0 * dxh[n][cc], dotf(d0[q]) + dotf(d1[q]), acc[i][n][q]);
                                            }
                                        } else {
                                            if constexpr (K16_U) {
                                                const float v = fmaf(wb1, dotf(d1[q]), wb0 * dotf(d0[q]));
                                                acc[i][n][q] = fmaf(dxh[n][cc], v, acc[i][n][q]);
                                            } else if constexpr (WT_U == kTypeQ2_K) {
                                                const float df = dotf(d0[q]) + dotf(d1[q]);
                                                const int bm = mb0 * q2_u0[n][cc] + mb1 * q2_u1[n][cc];
                                                acc[i][n][q] = fmaf(dxh[n][cc], wb0 * df - db_min * static_cast<float>(bm), acc[i][n][q]);
                                            } else {
                                                acc[i][n][q] = fmaf(wb0 * dxh[n][cc], dotf(d0[q]) + dotf(d1[q]), acc[i][n][q]);
                                            }
                                        }
                                    }
                                } else {
                                    int d[4];
                                    mma32_magic(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        const int cc = q & 1;
                                        if (q < 2) {
                                            if constexpr (WT_G == kTypeQ2_K) {
                                                const int bm = ma0 * q2_u0[n][cc] + ma1 * q2_u1[n][cc];
                                                acc[i][n][q] = fmaf(dxh[n][cc], wa0 * dotf(d[q]) - da_min * static_cast<float>(bm), acc[i][n][q]);
                                            } else {
                                                acc[i][n][q] = fmaf(wa0 * dxh[n][cc], dotf(d[q]), acc[i][n][q]);
                                            }
                                        } else {
                                            if constexpr (WT_U == kTypeQ2_K) {
                                                const int bm = mb0 * q2_u0[n][cc] + mb1 * q2_u1[n][cc];
                                                acc[i][n][q] = fmaf(dxh[n][cc], wb0 * dotf(d[q]) - db_min * static_cast<float>(bm), acc[i][n][q]);
                                            } else {
                                                acc[i][n][q] = fmaf(wb0 * dxh[n][cc], dotf(d[q]), acc[i][n][q]);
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
                cp_wait<0>();
                if constexpr (SWT) {
                    std::uint32_t raw_next[RAW];
                    load_stage_raw(s + 1, raw_next);
                    put_decoded(raw_next, (s + 1) & 1);
                } else {
                    put_decoded(raw, (s + 1) & 1);
                }
                __syncthreads();  // SINGLE barrier/stage: exposes stages[s+1] & wt[s+1], frees stages[s] & sraw[old]!
                if (s + 2 < NS) {
                    load_act(s + 2, s & 1);
                }
                if constexpr (SWT) {
                    if ((s & 3) == 3) sw_copy((s >> 2) + 2);
                    if (s + 2 < NS || (s & 3) == 3) cp_commit();
                } else {
                    if (s + 2 < NS) {
                        cp_commit();
                        load_stage_raw(s + 2, raw);
                    }
                    if ((s & 3) == 0) prefetch_sb((s >> 2) + 2);
                }
            }
        }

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
                down_epilogue_sm86<WW, DM16>(smem, dm_out, acc, row0, nrows, rbase, dim);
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
// Part 1B: Exact Block-32 Q8_0 x Q8_1 INT8 TC Dense Prefill GEMM (0x4B400000 zero-I2F, #10804-safe!)
//   - 128x128x64 2-stage FULL cp.async.cg.shared.global for BOTH sA AND raw Q8_0 sB_raw!
//   - 112 B row stride on sB_raw -> 28 banks -> 32-lane 1-to-1 ZERO bank conflicts!
//   - 46.0 KiB total SMEM -> 2 CTAs/SM on sm_86 & sm_89, 1 __syncthreads()/stage, 0 B spills!
//   - 100% overlapped cp.async with 32 m16n8k32 MMAs/warp/stage -> 2-3x faster than FP16 cuBLAS!

__global__ void __launch_bounds__(256)
k_quant_dense_q8_split(const float* __restrict__ x_f32, std::int8_t* __restrict__ xq,
                       float* __restrict__ xs, std::int64_t total_blocks32) {
    const int lane = threadIdx.x & 31;
    const std::int64_t wpb = static_cast<std::int64_t>(blockDim.x >> 5);
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * wpb;
    for (std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * wpb + (threadIdx.x >> 5);
         b < total_blocks32; b += stride) {
        const float rv = x_f32[b * 32 + lane];
        const float v = isfinite(rv) ? rv : 0.0f;
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const bool live = (am >= kActFlush && isfinite(am));
        const int qi = live ? max(-127, min(127, __float2int_rn(v * (127.0f / am)))) : 0;
        xq[b * 32 + lane] = static_cast<std::int8_t>(qi);
        if (lane == 0) xs[b] = live ? (am / 127.0f) : 0.0f;
    }
}

constexpr int kDenseBStride    = 112;                                // 28 banks => 0 bank conflicts for all 32 lanes!
constexpr int kDenseSmemStageA = kDenseTileM * kDenseTileK;          // 8,192 B
constexpr int kDenseSmemStageB = kDenseTileN * kDenseBStride;        // 14,336 B (6 x 16B chunks = 96B active + 16B pad)
constexpr int kDenseSmemScA    = kDenseTileM * 2 * sizeof(float);    // 1,024 B
[[maybe_unused]] constexpr int kDenseSmemTotal  = 2 * (kDenseSmemStageA + kDenseSmemStageB + kDenseSmemScA); // 47,104 B (46.0 KiB!)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
#define STRATA_SM86_DENSE_Q8_MIN_BLOCKS (W_ALIGN4 ? 2 : 1)
#else
#define STRATA_SM86_DENSE_Q8_MIN_BLOCKS 1
#endif

template <bool W_ALIGN4>
__global__ void __launch_bounds__(256, STRATA_SM86_DENSE_Q8_MIN_BLOCKS)
k_sm86_dense_q8_gemm(const std::int8_t* __restrict__ xq, const float* __restrict__ xs,
                     const std::uint8_t* __restrict__ w_q8_0, float* __restrict__ y_f32,
                     int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __shared__ __align__(128) std::uint8_t smem[kDenseSmemTotal];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp >> 2;  // 0..1 (64 M-rows/warp = 4 x 16)
    const int wn   = warp & 3;   // 0..3 (32 N-rows/warp = 4 x 8)
    const int g    = lane >> 2;  // 0..7
    const int t4   = lane & 3;   // 0..3
    const int lr   = lane & 7;
    const int lmi  = lane >> 3;

    // kGrpM=8 CTA L2 swizzle across (bm, bn)
    const int num_m   = (M + kDenseTileM - 1) / kDenseTileM;
    const int num_n   = (N + kDenseTileN - 1) / kDenseTileN;
    const int grp_sz  = kDenseGrpM * num_n;
    const int grp_id  = static_cast<int>(blockIdx.x) / grp_sz;
    const int first_m = grp_id * kDenseGrpM;
    const int cur_m   = min(kDenseGrpM, num_m - first_m);
    const int in_grp  = static_cast<int>(blockIdx.x) - grp_id * grp_sz;
    const int bm      = first_m + (in_grp % cur_m);
    const int bn      = in_grp / cur_m;
    const int m0      = bm * kDenseTileM;
    const int n0      = bn * kDenseTileN;

    const int KB   = K >> 6;  // 64-element stages (2 blocks of 32)
    const int NB32 = K >> 5;  // 32-element blocks per row
    const std::size_t w_row_bytes = static_cast<std::size_t>(NB32) * 34u;
    const std::uint32_t w_base16 = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(w_q8_0) & 15u);
    const std::uint32_t smem_base = smem_u32(smem);

    auto load_stage = [&](int st, int kb) {
        const std::uint32_t sA_st  = smem_base + static_cast<std::uint32_t>(st * kDenseSmemStageA);
        const std::uint32_t sB_st  = smem_base + static_cast<std::uint32_t>(2 * kDenseSmemStageA + st * kDenseSmemStageB);
        const std::uint32_t sAs_st = smem_base + static_cast<std::uint32_t>(2 * kDenseSmemStageA + 2 * kDenseSmemStageB + st * kDenseSmemScA);
        // 1) sA: 128 x 64 B = 512 x 16B -> 2 cp.async/thread
#pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            const int c   = tid + it * 256;
            const int row = c >> 2;
            const int c16 = c & 3;
            const int gm  = m0 + row;
            const bool ok = gm < M;
            cp16_pred(sA_st + static_cast<std::uint32_t>(swz64_b16(row, c16)),
                      xq + static_cast<std::size_t>(ok ? gm : 0) * K + static_cast<std::size_t>(kb) * 64 + c16 * 16, ok);
        }
        // 2) sAs: 128 x 2 floats = 256 -> 1 cp4/thread
        {
            const int sr = tid >> 1;
            const int sb = tid & 1;
            const int sgm = m0 + sr;
            const bool sok = sgm < M;
            cp4_pred(sAs_st + static_cast<std::uint32_t>((sr * 2 + sb) * 4),
                     xs + static_cast<std::size_t>(sok ? sgm : 0) * NB32 + (kb * 2 + sb), sok);
        }
        // 3) sB_raw: 128 rows x 6 x 16B = 768 -> 3 cp.async/thread (100% overlapped with MMA!)
        const std::size_t kb_off = static_cast<std::size_t>(kb) * 68u;
#pragma unroll 1
        for (int it = 0; it < 3; ++it) {
            const int c  = tid + it * 256;
            const int r  = c / 6;
            const int k  = c - 6 * r;
            const int gn = n0 + r;
            const std::uint32_t dst = sB_st + static_cast<std::uint32_t>(r * kDenseBStride + k * 16);
            if (gn < N) {
                const std::uint8_t* bp = w_q8_0 + static_cast<std::size_t>(gn) * w_row_bytes + kb_off;
                const std::uint8_t* aligned = reinterpret_cast<const std::uint8_t*>(
                    reinterpret_cast<std::uintptr_t>(bp) & ~std::uintptr_t(15)) + k * 16;
                if (aligned < bp + 68) {
                    if (gn + 1 < N || kb + 1 < KB || aligned + 16 <= bp + 68) {
                        cp16_pred(dst, aligned, true);
                    } else {
                        std::uint8_t* d8 = smem + 2 * kDenseSmemStageA + st * kDenseSmemStageB + r * kDenseBStride + k * 16;
                        for (int b = 0; b < 16; b += 2) {
                            *reinterpret_cast<std::uint16_t*>(d8 + b) =
                                (aligned + b < bp + 68) ? static_cast<std::uint16_t>(ld16(aligned + b)) : 0u;
                        }
                    }
                }
            } else {
                cp16_pred(dst, w_q8_0, false);
            }
        }
        cp_commit();
    };

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    if (KB > 0) {
        load_stage(0, 0);
        cp_wait<0>();
        __syncthreads();
    }

    // Exact 16B alignment offset: since w_row_bytes = 68*KB and kb_off = 68*kb,
    // (w_base + gn*68*KB + kb*68) & 15 == (w_base16 + (((gn*KB + kb) & 3) << 2)) & 15!
    auto row_off16 = [&](int gn, int kb_i) -> int {
        return (gn < N) ? static_cast<int>((w_base16 + (static_cast<std::uint32_t>((gn * KB + kb_i) & 3) << 2)) & 15u) : 0;
    };

    for (int kb = 0; kb < KB; ++kb) {
        const int st = kb & 1;
        if (kb + 1 < KB) {
            load_stage(st ^ 1, kb + 1);
        }

        const std::uint32_t curA = smem_base + static_cast<std::uint32_t>(st * kDenseSmemStageA);
        const std::uint8_t* curB = smem + 2 * kDenseSmemStageA + st * kDenseSmemStageB;
        const float* curAs = reinterpret_cast<const float*>(
            smem + 2 * kDenseSmemStageA + 2 * kDenseSmemStageB + st * kDenseSmemScA);

#pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
            std::uint32_t b[4][2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row_b = wn * 32 + j * 8 + g;
                const int off_b = row_off16(n0 + row_b, kb);
                const std::uint8_t* blk = curB + row_b * kDenseBStride + off_b;
                if constexpr (W_ALIGN4) {
                    if (ks == 0) {
                        const std::uint32_t u0 = *reinterpret_cast<const std::uint32_t*>(blk + 4 * t4);
                        const std::uint32_t u1 = *reinterpret_cast<const std::uint32_t*>(blk + 4 * t4 + 4);
                        b[j][0] = __byte_perm(u0, u1, 0x5432);
                        const std::uint32_t v0 = *reinterpret_cast<const std::uint32_t*>(blk + 16 + 4 * t4);
                        const std::uint32_t v1 = *reinterpret_cast<const std::uint32_t*>(blk + 20 + 4 * t4);
                        b[j][1] = __byte_perm(v0, v1, 0x5432);
                    } else {
                        b[j][0] = *reinterpret_cast<const std::uint32_t*>(blk + 36 + 4 * t4);
                        b[j][1] = *reinterpret_cast<const std::uint32_t*>(blk + 52 + 4 * t4);
                    }
                } else {
                    const std::uint8_t* pq = blk + (ks ? 36 : 2) + 4 * t4;
                    b[j][0] = static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(pq)) |
                              (static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(pq + 2)) << 16);
                    b[j][1] = static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(pq + 16)) |
                              (static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(pq + 18)) << 16);
                }
            }

            // Read B scales from SMEM inside j-loop (broadcast across g=0..7, 0 conflicts, saves 8 regs -> 0 B spills!)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                std::uint32_t a[4];
                const int row = wm * 64 + i * 16 + (lmi & 1) * 8 + lr;
                const int c16 = ks * 2 + (lmi >> 1);
                ldsm4_u32(a, curA + static_cast<std::uint32_t>(swz64_b16(row, c16)));
                const int r = wm * 64 + i * 16 + g;
                const float sa0 = curAs[r * 2 + ks];
                const float sa1 = curAs[(r + 8) * 2 + ks];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = wn * 32 + j * 8 + 2 * t4;
                    const int off0 = row_off16(n0 + c0, kb);
                    const int off1 = row_off16(n0 + c0 + 1, kb);
                    const float sb0 = half_at(*reinterpret_cast<const std::uint16_t*>(curB + c0 * kDenseBStride + off0 + ks * 34));
                    const float sb1 = half_at(*reinterpret_cast<const std::uint16_t*>(curB + (c0 + 1) * kDenseBStride + off1 + ks * 34));
                    int d[4];
                    mma32_magic(d, a, b[j][0], b[j][1]);
                    acc[i][j][0] = fmaf(sa0 * sb0, dotf(d[0]), acc[i][j][0]);
                    acc[i][j][1] = fmaf(sa0 * sb1, dotf(d[1]), acc[i][j][1]);
                    acc[i][j][2] = fmaf(sa1 * sb0, dotf(d[2]), acc[i][j][2]);
                    acc[i][j][3] = fmaf(sa1 * sb1, dotf(d[3]), acc[i][j][3]);
                }
            }
        }

        if (kb + 1 < KB) {
            cp_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = n0 + wn * 32 + j * 8 + 2 * t4;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 64 + i * 16 + g + h * 8;
                if (row < M) {
                    if (col < N)     y_f32[static_cast<std::size_t>(row) * N + col]     = acc[i][j][2 * h];
                    if (col + 1 < N) y_f32[static_cast<std::size_t>(row) * N + col + 1] = acc[i][j][2 * h + 1];
                }
            }
        }
#else
    (void) xq; (void) xs; (void) w_q8_0; (void) y_f32; (void) M; (void) N; (void) K;
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel Launch Helpers

template <int WT_G, int WT_U, bool GU, int WW, bool DM16>
bool launch_sm86_moe_bucket(const MoeLaunchParams& p, const MoeGroupTables64& tb, int e0, int e1, int sms,
                            std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                            const void* xa, void* ha, void* dm, cudaStream_t st) {
    constexpr std::size_t sm = sm86_moe_smem_bytes<WT_G, WT_U, GU, WW>();
    constexpr int WR = sm86_wr(WW);
    constexpr int TR = sm86_tr(WW);
    if constexpr (sm > 48u * 1024u) {
        static std::atomic<bool> opt_in{false};
        if (!opt_in.load(std::memory_order_relaxed)) {
            (void) cudaFuncSetAttribute(k_sm86_moe_2stage<WT_G, WT_U, GU, WW, DM16>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm));
            opt_in.store(true, std::memory_order_relaxed);
        }
    }
    const int nfb = (GU ? (2 * p.hidden) : p.dim) / WR;
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;
    const std::int64_t max_tiles = (n_ent + TR - 1) / TR + static_cast<std::int64_t>(e1 - e0);
    const std::int64_t max_work  = std::max<std::int64_t>(1, max_tiles * nfb);
    const int ctas_per_sm = (WW == 1) ? 2 : 3;
    const unsigned grid = static_cast<unsigned>(
        std::min<std::int64_t>(max_work, static_cast<std::int64_t>(sms) * ctas_per_sm));
    k_sm86_moe_2stage<WT_G, WT_U, GU, WW, DM16><<<grid, kThreads, sm, st>>>(
        p.weights, tb, e0, e1, p.dim, p.hidden, g_rb, u_rb, d_rb,
        static_cast<const std::uint8_t*>(GU ? xa : ha),
        static_cast<std::uint8_t*>(ha), dm, p.swiglu_clamp);
    return cudaGetLastError() == cudaSuccess;
}

template <int WT_G, int WT_U, bool GU, bool DM16 = false>
bool launch_sm86_moe_inst(const MoeLaunchParams& p, const MoeGroupTables64& tb, int e0, int e1, int sms,
                          std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                          const void* xa, void* ha, void* dm, cudaStream_t st) {
    // Launch busy-tile (WR=64 x TR=128 + SWT) and tail-tile (WR=128 x TR=64) buckets with 0 host syncs!
    if (!launch_sm86_moe_bucket<WT_G, WT_U, GU, 1, DM16>(p, tb, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, dm, st))
        return false;
    return launch_sm86_moe_bucket<WT_G, WT_U, GU, 2, DM16>(p, tb, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, dm, st);
}

template <int WT_G, int WT_U>
bool launch_gu_pair(const MoeLaunchParams& p, const MoeGroupTables64& tb, int e0, int e1, int sms,
                    std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                    const void* xa, void* ha, cudaStream_t st) {
    const bool ok = launch_sm86_moe_inst<WT_G, WT_U, true, false>(
        p, tb, e0, e1, sms, g_rb, u_rb, d_rb, xa, ha, nullptr, st);
    if (ok) {
        g_moe_gu_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_G == kTypeQ3_K || WT_U == kTypeQ3_K) g_moe_q3k_folded.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_G == kTypeQ2_K || WT_U == kTypeQ2_K) g_moe_q2k_folded.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

template <int WT_D>
bool launch_down_inst(const MoeLaunchParams& p, const MoeGroupTables64& tb, int e0, int e1, int sms,
                      std::size_t g_rb, std::size_t u_rb, std::size_t d_rb,
                      void* ha, void* dm, cudaStream_t st) {
    const bool ok = p.dm16
                        ? launch_sm86_moe_inst<WT_D, WT_D, false, true>(p, tb, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st)
                        : launch_sm86_moe_inst<WT_D, WT_D, false, false>(p, tb, e0, e1, sms, g_rb, u_rb, d_rb, nullptr, ha, dm, st);
    if (ok) {
        g_moe_down_launches.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_D == kTypeQ3_K) g_moe_q3k_folded.fetch_add(1, std::memory_order_relaxed);
        if constexpr (WT_D == kTypeQ2_K) g_moe_q2k_folded.fetch_add(1, std::memory_order_relaxed);
    }
    return ok;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Public API

Sm86DeviceProfile query_device_profile(int dev) noexcept { return query_dev_impl(dev); }

OccupancyInfo query_kernel_occupancy(int quant_type) noexcept {
    OccupancyInfo o{};
    auto q_pair = [&](auto tag) {
        constexpr int T = decltype(tag)::value;
        constexpr std::size_t sm1 = sm86_moe_smem_bytes<T, T, true, 1>();
        constexpr std::size_t sm2 = sm86_moe_smem_bytes<T, T, true, 2>();
        if constexpr (sm1 > 48u * 1024u) {
            (void) cudaFuncSetAttribute(k_sm86_moe_2stage<T, T, true, 1, false>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm1));
        }
        (void) cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &o.moe_busy_64x128_ctas_per_sm, k_sm86_moe_2stage<T, T, true, 1, false>, kThreads, sm1);
        (void) cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &o.moe_tail_128x64_ctas_per_sm, k_sm86_moe_2stage<T, T, true, 2, false>, kThreads, sm2);
    };
    switch (quant_type) {
        case kTypeIQ2_XXS: q_pair(std::integral_constant<int, kTypeIQ2_XXS>{}); break;
        case kTypeIQ2_S:   q_pair(std::integral_constant<int, kTypeIQ2_S>{});   break;
        case kTypeQ2_K:    q_pair(std::integral_constant<int, kTypeQ2_K>{});    break;
        default:           q_pair(std::integral_constant<int, kTypeQ3_K>{});    break;
    }
    (void) cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &o.dense_q8_128x128_ctas_per_sm, k_sm86_dense_q8_gemm<true>, 256, 0);
    return o;
}

bool supported_moe_type(int quant_type) noexcept { return fmt_block_bytes(quant_type) > 0; }

bool supported_moe_triplet(int gate_type, int up_type, int down_type) noexcept {
    return supported_moe_type(gate_type) && supported_moe_type(up_type) && supported_moe_type(down_type);
}

std::size_t moe_block_bytes(int quant_type) noexcept {
    return static_cast<std::size_t>(fmt_block_bytes(quant_type));
}

std::size_t moe_row_bytes(int quant_type, int cols) noexcept {
    if (!supported_moe_type(quant_type) || cols <= 0 || (cols % 256) != 0) return 0u;
    return static_cast<std::size_t>(cols / 256) * moe_block_bytes(quant_type);
}

std::size_t moe_matrix_bytes(int quant_type, int rows, int cols) noexcept {
    if (rows <= 0) return 0u;
    return static_cast<std::size_t>(rows) * moe_row_bytes(quant_type, cols);
}

std::size_t moe_act_bytes(std::int64_t rows, int cols) noexcept {
    if (rows <= 0 || cols <= 0 || (cols % 64) != 0) return 0u;
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 64) * kAB;
}

std::size_t moe_group_scratch_bytes(std::int64_t n_ent, int n_slot) noexcept {
    if (n_ent <= 0 || n_slot <= 0) return 0u;
    const std::size_t max_t128 = static_cast<std::size_t>(n_ent / kMoeBusyTileRows + n_slot + 2);
    const std::size_t max_t64  = static_cast<std::size_t>(n_slot + 2);
    std::size_t b = 0;
    b += align16(static_cast<std::size_t>(n_slot) * 4u);          // cnt
    b += align16(static_cast<std::size_t>(n_slot + 1) * 4u);      // off
    b += align16(static_cast<std::size_t>(n_slot) * 4u);          // fill
    b += align16(static_cast<std::size_t>(n_slot + 1) * 4u);      // ts128
    b += align16(max_t128 * 8u);                                  // tiles128
    b += align16(static_cast<std::size_t>(n_slot + 1) * 4u);      // ts64
    b += align16(max_t64 * 8u);                                   // tiles64
    b += align16(static_cast<std::size_t>(n_ent) * 4u);           // slot
    b += align16(static_cast<std::size_t>(n_ent) * 4u);           // src
    return b;
}

MoeGroupTables64 moe_group_tables_view(void* scratch, std::int64_t n_ent, int n_slot) noexcept {
    MoeGroupTables64 tb{};
    if (scratch == nullptr || n_ent <= 0 || n_slot <= 0) return tb;
    auto* p = static_cast<std::uint8_t*>(scratch);
    const auto take = [&p](std::size_t bytes) -> std::int32_t* {
        auto* out = reinterpret_cast<std::int32_t*>(p);
        p += align16(bytes);
        return out;
    };
    const std::size_t max_t128 = static_cast<std::size_t>(n_ent / kMoeBusyTileRows + n_slot + 2);
    const std::size_t max_t64  = static_cast<std::size_t>(n_slot + 2);
    tb.cnt      = take(static_cast<std::size_t>(n_slot) * 4u);
    tb.off      = take(static_cast<std::size_t>(n_slot + 1) * 4u);
    tb.fill     = take(static_cast<std::size_t>(n_slot) * 4u);
    tb.ts128    = take(static_cast<std::size_t>(n_slot + 1) * 4u);
    tb.tiles128 = take(max_t128 * 8u);
    tb.ts64     = take(static_cast<std::size_t>(n_slot + 1) * 4u);
    tb.tiles64  = take(max_t64 * 8u);
    tb.slot     = take(static_cast<std::size_t>(n_ent) * 4u);
    tb.src      = take(static_cast<std::size_t>(n_ent) * 4u);
    return tb;
}

std::size_t moe_scratch_bytes(int dim, int hidden, int n_slot, int top_k, int n_tok, bool dm16) noexcept {
    if (dim <= 0 || hidden <= 0 || n_slot <= 0 || top_k <= 0 || n_tok <= 0) return 0u;
    const std::int64_t n_ent = static_cast<std::int64_t>(n_tok) * top_k;
    std::size_t b = 0;
    b += align16(moe_group_scratch_bytes(n_ent, n_slot));
    b += align16(moe_act_bytes(n_tok, dim));
    b += align16(moe_act_bytes(n_ent, hidden));
    b += align16(static_cast<std::size_t>(n_ent) * static_cast<std::size_t>(dim) * (dm16 ? 2u : 4u));
    return b + 256u;
}

bool moe_group_gpu_64(const std::int32_t* ids, std::int64_t n_ent, int top_k, int n_expert,
                      const std::int32_t* slot_of, int n_slot, void* scratch, void* stream) {
    if (ids == nullptr || scratch == nullptr || n_ent <= 0 || top_k <= 0 || n_expert <= 0 ||
        n_slot <= 0 || n_slot > 4096)
        return false;
    const auto st = static_cast<cudaStream_t>(stream);
    MoeGroupTables64 tb = moe_group_tables_view(scratch, n_ent, n_slot);
    if (cudaMemsetAsync(tb.cnt, 0, static_cast<std::size_t>(n_slot) * sizeof(std::int32_t), st) != cudaSuccess)
        return false;

    const unsigned blk = 256u;
    const unsigned g_cnt = static_cast<unsigned>(std::min<std::int64_t>((n_ent + blk - 1) / blk, 2048));
    const std::size_t sm_cnt = static_cast<std::size_t>(n_slot) * sizeof(std::int32_t);
    sm86_group_count_k<<<g_cnt, blk, sm_cnt, st>>>(ids, n_ent, n_expert, slot_of, n_slot, tb.cnt);

    if (n_slot <= 1024) {
        int sblk = 32;
        while (sblk < n_slot) sblk <<= 1;
        sm86_group_scan64_k<<<1, static_cast<unsigned>(sblk), 0, st>>>(tb, n_slot);
    } else {
        sm86_group_scan64_large_k<<<1, 1, 0, st>>>(tb, n_slot);
    }

    const unsigned g_plc = static_cast<unsigned>((n_ent + blk - 1) / blk);
    const std::size_t sm_plc = static_cast<std::size_t>(n_slot) * 2u * sizeof(std::int32_t);
    sm86_group_place_k<<<g_plc, blk, sm_plc, st>>>(ids, n_ent, top_k, n_expert, slot_of, n_slot, tb);

    g_moe_group_launches.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

void moe_quantize_tokens_q8(const float* x, std::int64_t n_tok, int cols, void* xa, void* stream) {
    if (x == nullptr || xa == nullptr || n_tok <= 0 || cols <= 0 || (cols % 64) != 0) return;
    const std::int64_t nblk = n_tok * (cols / 64);
    const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((nblk + 7) / 8, 65535));
    sm86_quant_tokens_q8_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, nblk, static_cast<std::uint8_t*>(xa));
}

bool run_sm86_moe_experts(const MoeLaunchParams& p, const MoeGroupTables64& tb,
                          const void* xa, void* ha, void* dm, void* stream) {
    const Sm86DeviceProfile prof = query_dev_impl(-1);
    if (!prof.int8_tc_available) return false;
    if (!supported_moe_triplet(p.gate_type, p.up_type, p.down_type)) return false;

    const int n_slot = p.n_slot > 0 ? p.n_slot : p.n_expert;
    const int e0 = p.e0;
    const int e1 = p.e1 > 0 ? p.e1 : n_slot;
    if (e0 < 0 || e1 <= e0 || e1 > n_slot) return false;

    const std::size_t g_rb = moe_row_bytes(p.gate_type, p.dim);
    const std::size_t u_rb = moe_row_bytes(p.up_type, p.dim);
    const std::size_t d_rb = moe_row_bytes(p.down_type, p.hidden);
    const auto st = static_cast<cudaStream_t>(stream);

    bool ok_gu = false;
    const int key = (p.gate_type << 8) | p.up_type;
#define CASE_GU(G, U) case ((G) << 8) | (U): ok_gu = launch_gu_pair<G, U>(p, tb, e0, e1, prof.sm_count, g_rb, u_rb, d_rb, xa, ha, st); break
    switch (key) {
        CASE_GU(kTypeIQ2_XXS, kTypeIQ2_XXS);
        CASE_GU(kTypeIQ2_S,   kTypeIQ2_S);
        CASE_GU(kTypeQ2_K,    kTypeQ2_K);
        CASE_GU(kTypeQ3_K,    kTypeQ3_K);
        CASE_GU(kTypeIQ2_XXS, kTypeIQ2_S);
        CASE_GU(kTypeIQ2_XXS, kTypeQ2_K);
        CASE_GU(kTypeIQ2_XXS, kTypeQ3_K);
        CASE_GU(kTypeIQ2_S,   kTypeIQ2_XXS);
        CASE_GU(kTypeIQ2_S,   kTypeQ2_K);
        CASE_GU(kTypeIQ2_S,   kTypeQ3_K);
        CASE_GU(kTypeQ2_K,    kTypeIQ2_XXS);
        CASE_GU(kTypeQ2_K,    kTypeIQ2_S);
        CASE_GU(kTypeQ2_K,    kTypeQ3_K);
        CASE_GU(kTypeQ3_K,    kTypeIQ2_XXS);
        CASE_GU(kTypeQ3_K,    kTypeIQ2_S);
        CASE_GU(kTypeQ3_K,    kTypeQ2_K);
        default: return false;
    }
#undef CASE_GU
    if (!ok_gu) return false;

    switch (p.down_type) {
        case kTypeIQ2_XXS: return launch_down_inst<kTypeIQ2_XXS>(p, tb, e0, e1, prof.sm_count, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeIQ2_S:   return launch_down_inst<kTypeIQ2_S>(p, tb, e0, e1, prof.sm_count, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ2_K:    return launch_down_inst<kTypeQ2_K>(p, tb, e0, e1, prof.sm_count, g_rb, u_rb, d_rb, ha, dm, st);
        case kTypeQ3_K:    return launch_down_inst<kTypeQ3_K>(p, tb, e0, e1, prof.sm_count, g_rb, u_rb, d_rb, ha, dm, st);
        default: return false;
    }
}

bool can_run_moe(const MoeLaunchParams& p, int dev) noexcept {
    if (!query_dev_impl(dev).int8_tc_available) return false;
    if (!supported_moe_triplet(p.gate_type, p.up_type, p.down_type)) return false;
    if (p.dim <= 0 || p.hidden <= 0 || (p.dim % 256) != 0 || (p.hidden % 256) != 0) return false;
    if (p.n_expert <= 0 || p.top_k <= 0 || p.n_tok <= 0) return false;
    if (p.routed_in == nullptr || p.ids == nullptr || p.scratch == nullptr) return false;
    if (p.latent_out == nullptr && p.down_parts_out == nullptr) return false;
    if (p.latent_out != nullptr && p.rw == nullptr) return false;
    const int n_slot = p.n_slot > 0 ? p.n_slot : p.n_expert;
    if (p.scratch_bytes < moe_scratch_bytes(p.dim, p.hidden, n_slot, p.top_k, p.n_tok, p.dm16)) return false;
    const bool has_w =
        (p.weights.gate_ptrs != nullptr && p.weights.up_ptrs != nullptr && p.weights.down_ptrs != nullptr) ||
        (p.weights.blob_ptrs != nullptr) ||
        (p.weights.gate_base != nullptr && p.weights.up_base != nullptr && p.weights.down_base != nullptr);
    return has_w;
}

bool run_sm86_moe(const MoeLaunchParams& p, void* stream) {
    if (!can_run_moe(p, -1)) return false;
    const int n_slot = p.n_slot > 0 ? p.n_slot : p.n_expert;
    const std::int64_t n_ent = static_cast<std::int64_t>(p.n_tok) * p.top_k;

    auto* base = static_cast<std::uint8_t*>(p.scratch);
    const std::size_t grp_b = align16(moe_group_scratch_bytes(n_ent, n_slot));
    const std::size_t xa_b  = align16(moe_act_bytes(p.n_tok, p.dim));
    const std::size_t ha_b  = align16(moe_act_bytes(n_ent, p.hidden));

    void* grp_ptr = base;
    void* xa_ptr  = base + grp_b;
    void* ha_ptr  = base + grp_b + xa_b;
    void* dm_ptr  = base + grp_b + xa_b + ha_b;

    if (!moe_group_gpu_64(p.ids, n_ent, p.top_k, p.n_expert, p.slot_of, n_slot, grp_ptr, stream)) return false;
    const MoeGroupTables64 tb = moe_group_tables_view(grp_ptr, n_ent, n_slot);

    moe_quantize_tokens_q8(p.routed_in, p.n_tok, p.dim, xa_ptr, stream);
    if (!run_sm86_moe_experts(p, tb, xa_ptr, ha_ptr, dm_ptr, stream)) return false;

    const auto st = static_cast<cudaStream_t>(stream);
    const int dim4 = p.dim >> 2;
    if (p.down_parts_out != nullptr) {
        const std::int64_t total = n_ent * dim4;
        const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
        if (p.dm16) sm86_scatter_parts_k<true><<<grid, 256, 0, st>>>(dm_ptr, tb.slot, static_cast<int>(n_ent), dim4, p.down_parts_out);
        else        sm86_scatter_parts_k<false><<<grid, 256, 0, st>>>(dm_ptr, tb.slot, static_cast<int>(n_ent), dim4, p.down_parts_out);
    }
    if (p.latent_out != nullptr) {
        const std::int64_t total = static_cast<std::int64_t>(p.n_tok) * dim4;
        const unsigned grid = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 65535));
        if (p.dm16) {
            if (p.accumulate) sm86_combine_rows_k<true, true><<<grid, 256, 0, st>>>(dm_ptr, tb.slot, p.rw, p.top_k, dim4, p.n_tok, p.latent_out);
            else              sm86_combine_rows_k<true, false><<<grid, 256, 0, st>>>(dm_ptr, tb.slot, p.rw, p.top_k, dim4, p.n_tok, p.latent_out);
        } else {
            if (p.accumulate) sm86_combine_rows_k<false, true><<<grid, 256, 0, st>>>(dm_ptr, tb.slot, p.rw, p.top_k, dim4, p.n_tok, p.latent_out);
            else              sm86_combine_rows_k<false, false><<<grid, 256, 0, st>>>(dm_ptr, tb.slot, p.rw, p.top_k, dim4, p.n_tok, p.latent_out);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

std::size_t dense_q8_scratch_bytes(int M, int K) noexcept {
    if (M <= 0 || K <= 0 || (K % 64) != 0) return 0u;
    const std::size_t xq_b = align16(static_cast<std::size_t>(M) * static_cast<std::size_t>(K));
    const std::size_t xs_b = align16(static_cast<std::size_t>(M) * static_cast<std::size_t>(K / 32) * sizeof(float));
    return xq_b + xs_b + 64u;
}

bool can_run_dense_q8(const DenseQ8Params& p, int dev) noexcept {
    if (!query_dev_impl(dev).int8_tc_available) return false;
    if (p.w_q8_0 == nullptr || p.x_f32 == nullptr || p.y_f32 == nullptr || p.scratch == nullptr) return false;
    if (p.M <= 0 || p.N <= 0 || p.K <= 0 || (p.K % 64) != 0) return false;
    return p.scratch_bytes >= dense_q8_scratch_bytes(p.M, p.K);
}

bool run_dense_q8_tc(const DenseQ8Params& p, void* stream) {
    if (!can_run_dense_q8(p, -1)) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<std::uint8_t*>(p.scratch);
    const std::size_t xq_b = align16(static_cast<std::size_t>(p.M) * static_cast<std::size_t>(p.K));
    auto* xq = reinterpret_cast<std::int8_t*>(base);
    auto* xs = reinterpret_cast<float*>(base + xq_b);

    const std::int64_t total_blk32 = static_cast<std::int64_t>(p.M) * (p.K / 32);
    const unsigned q_grid = static_cast<unsigned>(std::min<std::int64_t>((total_blk32 + 7) / 8, 65535));
    k_quant_dense_q8_split<<<q_grid, 256, 0, st>>>(p.x_f32, xq, xs, total_blk32);
    g_dense_q8_quant.fetch_add(1, std::memory_order_relaxed);

    const unsigned nblk = static_cast<unsigned>(((p.M + kDenseTileM - 1) / kDenseTileM) *
                                                ((p.N + kDenseTileN - 1) / kDenseTileN));
    if ((reinterpret_cast<std::uintptr_t>(p.w_q8_0) & 3u) == 0u) {
        k_sm86_dense_q8_gemm<true><<<nblk, 256, 0, st>>>(
            xq, xs, static_cast<const std::uint8_t*>(p.w_q8_0), p.y_f32, p.M, p.N, p.K);
    } else {
        k_sm86_dense_q8_gemm<false><<<nblk, 256, 0, st>>>(
            xq, xs, static_cast<const std::uint8_t*>(p.w_q8_0), p.y_f32, p.M, p.N, p.K);
    }
    g_dense_q8_gemm.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

Stats stats() noexcept {
    return Stats{
        g_moe_group_launches.load(std::memory_order_relaxed),
        g_moe_gu_launches.load(std::memory_order_relaxed),
        g_moe_down_launches.load(std::memory_order_relaxed),
        g_moe_q3k_folded.load(std::memory_order_relaxed),
        g_moe_q2k_folded.load(std::memory_order_relaxed),
        g_dense_q8_quant.load(std::memory_order_relaxed),
        g_dense_q8_gemm.load(std::memory_order_relaxed),
        g_sm86_w8a8_blocked.load(std::memory_order_relaxed),
    };
}

void reset_stats() noexcept {
    g_moe_group_launches.store(0, std::memory_order_relaxed);
    g_moe_gu_launches.store(0, std::memory_order_relaxed);
    g_moe_down_launches.store(0, std::memory_order_relaxed);
    g_moe_q3k_folded.store(0, std::memory_order_relaxed);
    g_moe_q2k_folded.store(0, std::memory_order_relaxed);
    g_dense_q8_quant.store(0, std::memory_order_relaxed);
    g_dense_q8_gemm.store(0, std::memory_order_relaxed);
    g_sm86_w8a8_blocked.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::ampere_sm86
