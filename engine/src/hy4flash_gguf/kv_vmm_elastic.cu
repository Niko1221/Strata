// Cleanroom C7: Elastic VMM (cuMemCreate) 16K -> 131K KV Cache + TierPool Chunk Loaning
// + Standalone 8 GB Budget Planner + Golden-36-Gated FP8 E4M3 MLA KV Helper.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/kv_vmm_elastic.hpp"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <vector>

namespace strata::hy4_flash::vmm_kv {
namespace {

std::atomic<std::uint64_t> g_arenas_vmm{0};
std::atomic<std::uint64_t> g_arenas_fallback{0};
std::atomic<std::uint64_t> g_vmm_grows{0};
std::atomic<std::uint64_t> g_vmm_shrinks{0};
std::atomic<std::uint64_t> g_vmm_chunks_created{0};
std::atomic<std::uint64_t> g_vmm_chunks_loaned{0};
std::atomic<std::uint64_t> g_vmm_chunks_reclaimed{0};
std::atomic<std::uint64_t> g_fp8_append_calls{0};
std::atomic<std::uint64_t> g_fp8_attend_calls{0};
std::atomic<std::uint64_t> g_reclaimed_vram_bytes{0};

struct DriverVmmTable {
    bool ok = false;
    decltype(&cuDeviceGetAttribute)          dev_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) get_gran = nullptr;
    decltype(&cuMemAddressReserve)           reserve  = nullptr;
    decltype(&cuMemAddressFree)              free_va  = nullptr;
    decltype(&cuMemCreate)                   create   = nullptr;
    decltype(&cuMemRelease)                  release  = nullptr;
    decltype(&cuMemMap)                      map      = nullptr;
    decltype(&cuMemUnmap)                    unmap    = nullptr;
    decltype(&cuMemSetAccess)                access   = nullptr;

    template <class Fn>
    static bool resolve(const char* sym, Fn& out) {
        cudaDriverEntryPointQueryResult q{};
        void* p = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
        const cudaError_t e = cudaGetDriverEntryPointByVersion(sym, &p, 12000, cudaEnableDefault, &q);
#else
        const cudaError_t e = cudaGetDriverEntryPoint(sym, &p, cudaEnableDefault, &q);
#endif
        if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
        out = reinterpret_cast<Fn>(p);
        return true;
    }

    static const DriverVmmTable& get() {
        static DriverVmmTable t;
        static std::once_flag once;
        std::call_once(once, [] {
            if (resolve("cuDeviceGetAttribute", t.dev_attr) &&
                resolve("cuMemGetAllocationGranularity", t.get_gran) &&
                resolve("cuMemAddressReserve", t.reserve) &&
                resolve("cuMemAddressFree", t.free_va) &&
                resolve("cuMemCreate", t.create) &&
                resolve("cuMemRelease", t.release) &&
                resolve("cuMemMap", t.map) &&
                resolve("cuMemUnmap", t.unmap) &&
                resolve("cuMemSetAccess", t.access)) {
                t.ok = true;
            }
        });
        return t;
    }
};

struct VmmRegion {
    CUdeviceptr base = 0;
    std::size_t reserved_bytes = 0;
    std::size_t mapped_chunks = 0;
    std::vector<CUmemGenericAllocationHandle> handles;
    void* fallback_ptr = nullptr;
    std::size_t fallback_bytes = 0;
};

constexpr std::size_t round_up(std::size_t x, std::size_t a) noexcept {
    return a > 0 ? ((x + a - 1u) / a) * a : x;
}

// -------------------------------------------------------------------------------------------------
// Cleanroom FP8 E4M3FN Device Encoders / Decoders (sm_80..sm_120a, 0 B stack spills)
// -------------------------------------------------------------------------------------------------

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ std::uint8_t fp8_e4m3_encode_scalar(float v) {
    const std::uint32_t bits = __float_as_uint(v);
    const std::uint32_t sign = (bits >> 24) & 0x80u;
    const std::uint32_t ab   = bits & 0x7FFFFFFFu;
    if (ab >= 0x7F800000u) return static_cast<std::uint8_t>(sign);
    const float a = __uint_as_float(ab);
    if (a >= 448.0f) return static_cast<std::uint8_t>(sign | 0x7Eu);
    if (a < 0.0009765625f) return static_cast<std::uint8_t>(sign);
    int e_unb = 0;
    const float m_frac = frexpf(a, &e_unb);
    const int e = e_unb - 1 + 7;
    if (e <= 0) {
        int m = __float2int_rn(ldexpf(a, 9));
        if (m < 0) m = 0;
        if (m > 7) return static_cast<std::uint8_t>(sign | 0x08u);
        return static_cast<std::uint8_t>(sign | static_cast<std::uint32_t>(m));
    }
    int m = __float2int_rn((m_frac * 2.0f - 1.0f) * 8.0f);
    int ee = e;
    if (m >= 8) { m = 0; ++ee; }
    if (ee >= 15 && m >= 7) { ee = 15; m = 6; }
    return static_cast<std::uint8_t>(sign | (static_cast<std::uint32_t>(ee) << 3) | static_cast<std::uint32_t>(m & 7));
}

__device__ __forceinline__ __half fp8_e4m3_decode_half_scalar(std::uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int e = (b >> 3) & 0x0Fu;
    const int m = b & 0x07u;
    if (e == 15 && m == 7) return __float2half_rn(0.0f);
    if (e == 0) return __float2half_rn(sign * ldexpf(static_cast<float>(m), -9));
    return __float2half_rn(sign * ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7));
}
#endif

__device__ __forceinline__ std::uint16_t fp8_e4m3x2_encode(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    std::uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(v0), "f"(v1));
    return out;
#else
    return static_cast<std::uint16_t>(fp8_e4m3_encode_scalar(v0)) |
           (static_cast<std::uint16_t>(fp8_e4m3_encode_scalar(v1)) << 8);
#endif
}

__device__ __forceinline__ float2 fp8_e4m3x2_to_float2(std::uint16_t packed, const __half* s_lut) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    (void) s_lut;
    std::uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2_bits) : "h"(packed));
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h2_bits);
    return __half22float2(h2);
#else
    return make_float2(__half2float(s_lut[packed & 0xFFu]),
                       __half2float(s_lut[(packed >> 8) & 0xFFu]));
#endif
}

/// Append `n_tok` rows into VMM-backed FP8 E4M3FN `[kv_lora + n_rot]` codes + `float` row scale.
/// 1 warp per token; 2^-14 power-of-2 scale floor keeps small attention-sink rows exact!
__global__ void __launch_bounds__(256) k_fp8_kv_append_v2(
    std::uint8_t* __restrict__ dst_codes,
    float* __restrict__ dst_scales,
    const float* __restrict__ src_lat,
    const float* __restrict__ src_pe,
    int kv_lora, int n_rot, int n_tok,
    const std::int32_t* __restrict__ d_at,
    int h_at) {
    const int base_pos = d_at != nullptr ? *d_at : h_at;
    const int dim = kv_lora + n_rot;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp_id = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) +
                        (static_cast<int>(threadIdx.x) >> 5);
    const int n_warps = static_cast<int>(gridDim.x) * (static_cast<int>(blockDim.x) >> 5);

    for (int t = warp_id; t < n_tok; t += n_warps) {
        const float* lat = src_lat + static_cast<std::size_t>(t) * static_cast<std::size_t>(kv_lora);
        const float* pe  = src_pe  + static_cast<std::size_t>(t) * static_cast<std::size_t>(n_rot);
        std::uint32_t max_fin = 0u;
        for (int i = lane; i < dim; i += 32) {
            const float v = (i < kv_lora) ? lat[i] : pe[i - kv_lora];
            const std::uint32_t ab = __float_as_uint(v) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u && ab > max_fin) max_fin = ab;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            max_fin = max(max_fin, __shfl_xor_sync(0xffffffffu, max_fin, o));
        }
        const bool all_zero = (max_fin == 0u);
        std::uint32_t f = 127u;
        if (!all_zero) {
            const float amax = __uint_as_float(max_fin);
            const float req  = amax * (1.0f / 448.0f);
            const std::uint32_t sb = __float_as_uint(req);
            f = (sb + 0x007FFFFFu) >> 23;
            constexpr std::uint32_t kMinExp = 127u - 14u;
            if (f < kMinExp) f = kMinExp;
            if (f > 253u) f = 253u;
        }
        const float scale = all_zero ? 1.0f : __uint_as_float(f << 23);
        const float inv   = all_zero ? 0.0f : __uint_as_float((254u - f) << 23);

        const std::size_t slot = static_cast<std::size_t>(base_pos + t);
        std::uint16_t* row16 = reinterpret_cast<std::uint16_t*>(
            dst_codes + slot * static_cast<std::size_t>(dim));
        const int half_lat = kv_lora >> 1;
        const int half_rot = n_rot >> 1;
        for (int p = lane; p < half_lat; p += 32) {
            const float raw0 = lat[2 * p];
            const float raw1 = lat[2 * p + 1];
            const float s0 = ((__float_as_uint(raw0) & 0x7FFFFFFFu) < 0x7F800000u) ? (raw0 * inv) : 0.0f;
            const float s1 = ((__float_as_uint(raw1) & 0x7FFFFFFFu) < 0x7F800000u) ? (raw1 * inv) : 0.0f;
            row16[p] = fp8_e4m3x2_encode(s0, s1);
        }
        for (int p = lane; p < half_rot; p += 32) {
            const float raw0 = pe[2 * p];
            const float raw1 = pe[2 * p + 1];
            const float s0 = ((__float_as_uint(raw0) & 0x7FFFFFFFu) < 0x7F800000u) ? (raw0 * inv) : 0.0f;
            const float s1 = ((__float_as_uint(raw1) & 0x7FFFFFFFu) < 0x7F800000u) ? (raw1 * inv) : 0.0f;
            row16[half_lat + p] = fp8_e4m3x2_encode(s0, s1);
        }
        if (lane == 0) dst_scales[slot] = scale;
    }
}

/// Warp-cooperative FP8 E4M3 MLA attention over VMM-backed [576] E4M3FN + float scale rows.
/// 128 threads (4 warps) per `(head, token)`: each thread owns 4 latent dims (`512 / 128 = 4`) in
/// registers (`q_lat[4]` + `acc[4]` = 8 regs -> 0 B spills!).
__global__ void __launch_bounds__(128) k_mla_fp8_kv_attend_v2(
    const float* __restrict__ q_abs,
    const float* __restrict__ q_pe,
    const std::uint8_t* __restrict__ fp8_codes,
    const float* __restrict__ fp8_scales,
    const float* __restrict__ sinks,
    int n_head, int n_tok, int n_kv_static,
    const std::int32_t* __restrict__ d_n_kv,
    const std::int32_t* __restrict__ q_pos,
    const std::int32_t* __restrict__ sel_slots,
    int n_sel, float kq_scale,
    float* __restrict__ out) {
    __shared__ float s_qpe[64];
    __shared__ float s_wsum[4];
    __shared__ __half s_lut[256];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pair = tid;       // 0..127 -> 2 pairs = 4 latent dims per thread
    const int d0   = 2 * pair;  // 0..254 (even)
    const int d1   = 256 + 2 * pair; // 256..510 (even)

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
    s_lut[tid] = fp8_e4m3_decode_half_scalar(static_cast<std::uint8_t>(tid));
    s_lut[tid + 128] = fp8_e4m3_decode_half_scalar(static_cast<std::uint8_t>(tid + 128));
#else
    (void) s_lut;
#endif

    const int ht = blockIdx.x;
    const int t  = ht % n_tok;
    const int h  = ht / n_tok;
    if (h >= n_head) return;

    const float* q_row = q_abs + (static_cast<std::size_t>(h) * n_tok + t) * 512u;
    const float q0 = q_row[d0];
    const float q1 = q_row[d0 + 1];
    const float q2 = q_row[d1];
    const float q3 = q_row[d1 + 1];

    if (tid < 64) {
        s_qpe[tid] = q_pe[(static_cast<std::size_t>(t) * n_head + h) * 64u + tid];
    }
    __syncthreads();

    const int n_kv_live = (d_n_kv != nullptr) ? *d_n_kv : n_kv_static;
    const int q_limit   = (q_pos != nullptr) ? q_pos[t] : (n_kv_live - 1);
    const bool sparse   = (sel_slots != nullptr && n_sel > 0);
    const int n_iters   = sparse ? n_sel : n_kv_live;
    const std::int32_t* my_sel = sparse ? (sel_slots + static_cast<std::size_t>(t) * n_sel) : nullptr;

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int it = 0; it < n_iters; ++it) {
        const int slot = sparse ? my_sel[it] : it;
        if (slot < 0 || slot >= n_kv_live || slot > q_limit) continue;

        const std::uint8_t* row = fp8_codes + static_cast<std::size_t>(slot) * 576u;
        const float scale = fp8_scales[slot];

        const std::uint16_t p0 = *reinterpret_cast<const std::uint16_t*>(row + d0);
        const std::uint16_t p1 = *reinterpret_cast<const std::uint16_t*>(row + d1);
        const float2 k01 = fp8_e4m3x2_to_float2(p0, s_lut);
        const float2 k23 = fp8_e4m3x2_to_float2(p1, s_lut);

        float partial = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
        if (tid < 32) {
            const std::uint16_t rp = *reinterpret_cast<const std::uint16_t*>(row + 512 + 2 * tid);
            const float2 r2 = fp8_e4m3x2_to_float2(rp, s_lut);
            partial = fmaf(s_qpe[2 * tid], r2.x, fmaf(s_qpe[2 * tid + 1], r2.y, partial));
        }

#pragma unroll
        for (int o = 16; o > 0; o >>= 1) partial += __shfl_xor_sync(0xffffffffu, partial, o);
        if (lane == 0) s_wsum[warp] = partial;
        __syncthreads();

        const float dot_raw = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
        const float score = dot_raw * scale * kq_scale;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float beta  = expf(score - m_new);
        const float bs    = beta * scale;
        l_sum = l_sum * alpha + beta;
        a0 = a0 * alpha + bs * k01.x;
        a1 = a1 * alpha + bs * k01.y;
        a2 = a2 * alpha + bs * k23.x;
        a3 = a3 * alpha + bs * k23.y;
        m_max = m_new;
    }

    if (sinks != nullptr) {
        const float sk = sinks[h];
        const float m_new = fmaxf(m_max, sk);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float s_beta = expf(sk - m_new);
        l_sum = l_sum * alpha + s_beta;
        a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* out_row = out + (static_cast<std::size_t>(h) * n_tok + t) * 512u;
    out_row[d0]     = a0 * inv_l;
    out_row[d0 + 1] = a1 * inv_l;
    out_row[d1]     = a2 * inv_l;
    out_row[d1 + 1] = a3 * inv_l;
}

}  // namespace

VmmCaps probe_vmm_caps(int device) {
    VmmCaps c{};
    const auto& api = DriverVmmTable::get();
    c.driver_api_ok = api.ok;
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return c;
        }
    }
    c.device_id = dev;
    if (!api.ok) return c;

    int supported = 0;
    if (api.dev_attr(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                     static_cast<CUdevice>(dev)) != CUDA_SUCCESS || supported == 0) {
        return c;
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    std::size_t min_g = 0, rec_g = 0;
    if (api.get_gran(&min_g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || min_g == 0) {
        return c;
    }
    if (api.get_gran(&rec_g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || rec_g == 0) {
        rec_g = min_g;
    }
    c.vmm_supported = true;
    c.min_granularity = min_g;
    c.rec_granularity = rec_g;
    return c;
}

std::size_t lat_row_bytes(int kv_lora, int format, int n_rot) noexcept {
    switch (format) {
        case kFmtQ8:    return static_cast<std::size_t>(kv_lora) + static_cast<std::size_t>(kv_lora / 32) * 2u;
        case kFmtQ5:    return static_cast<std::size_t>(kv_lora / 2) + static_cast<std::size_t>(kv_lora / 8) + static_cast<std::size_t>(kv_lora / 32) * 2u;
        case kFmtQ4:    return static_cast<std::size_t>(kv_lora / 2) + static_cast<std::size_t>(kv_lora / 32) * 2u;
        case kFmtNvfp4: return static_cast<std::size_t>(kv_lora / 2) + static_cast<std::size_t>(kv_lora / 16);
        case kFmtFp8:   return static_cast<std::size_t>(kv_lora + n_rot);
        case kFmtF16:   return static_cast<std::size_t>(kv_lora) * 2u;
        default:        return static_cast<std::size_t>(kv_lora) * 4u;
    }
}

std::size_t pe_row_bytes(int n_rot, int format) noexcept {
    if (format == kFmtFp8) return sizeof(float);
    return static_cast<std::size_t>(n_rot) * (format == kFmtF32 ? 4u : 2u);
}

int staircase_target_tokens(int needed_tokens, int max_tokens) noexcept {
    if (needed_tokens <= 0) return std::min(kElasticStep16K, max_tokens);
    if (needed_tokens >= max_tokens) return max_tokens;
    constexpr int kSteps[] = {kElasticStep16K, kElasticStep32K, kElasticStep64K, kElasticStep131K};
    for (int s : kSteps) {
        if (s >= needed_tokens) return std::min(s, max_tokens);
    }
    return max_tokens;
}

ElasticBudgetPlan plan_elastic_kv_budget(std::size_t vram_total_bytes, int format,
                                         int max_tokens, int initial_tokens,
                                         bool dfly_iq4_nl, bool include_indexer_pool) noexcept {
    ElasticBudgetPlan p{};
    p.vram_total_bytes = vram_total_bytes;

    // Hy4.1-Flash physical constants (verified in 20-BLACKWELL-GAP-AUDIT-HY41.md):
    //   - DENSE_ARENA (42 layers dense trunk + token_embd Q8_0 375 MiB + output.weight BF16 708 MiB) = 5,340 MiB
    //   - On <= 32 GB GPUs: host-pinned token_embd reclaims 375 MiB (BF16: 708 MiB).
    //   - On < 16 GB GPUs (8 GB 5060 Ti / 12 GB 5070): Q8_0 output.weight reclaims 332 MiB.
    //   - DFly2.1 weights + compact scratch: 495 MiB (IQ4_NL) vs 1,010 MiB (Q8_0).
    //   - SWA 30 rings x 528 slots x row_bytes (~18.3 MiB for F16, ~9.2 MiB for FP8).
    constexpr std::size_t kMiB = 1024ull * 1024ull;
    const bool tight_host_embd = (vram_total_bytes <= 36ull * 1024ull * kMiB);
    const bool ultra_tight_lm  = (vram_total_bytes <  15ull * 1024ull * kMiB);
    p.recommend_host_embd = tight_host_embd;
    p.recommend_q8_lm_head = ultra_tight_lm;

    std::size_t dense = 5340ull * kMiB;
    if (tight_host_embd) dense -= 375ull * kMiB;
    if (ultra_tight_lm)  dense -= 332ull * kMiB;
    p.dense_arena_bytes = dense;

    p.dfly_bytes = (dfly_iq4_nl ? 495ull : 1010ull) * kMiB;

    const std::size_t row_b = lat_row_bytes(512, format, 64) + pe_row_bytes(64, format);
    const std::size_t idx_row_b = include_indexer_pool ? (128u * sizeof(float) / 4u) : 0u;  // kpool=4 => 128 B/tok
    p.swa_rings_bytes = 30ull * 528ull * (row_b + sizeof(std::int32_t));

    // Upfront 131K sparse KV + Indexer pooled keys (12 sparse blocks)
    const std::size_t gran = 2ull * kMiB;
    const std::size_t lat_rb = lat_row_bytes(512, format, 64);
    const std::size_t pe_rb  = pe_row_bytes(64, format);
    const std::size_t idx_pool_upfront = include_indexer_pool
        ? (12ull * round_up(static_cast<std::size_t>(max_tokens / 4) * 128u * sizeof(float), gran))
        : 0ull;
    const std::size_t idx_pool_init = include_indexer_pool
        ? (12ull * round_up(static_cast<std::size_t>(initial_tokens / 4) * 128u * sizeof(float), gran))
        : 0ull;

    p.upfront_131k_kv_bytes =
        12ull * (round_up(static_cast<std::size_t>(max_tokens) * lat_rb, gran) +
                 round_up(static_cast<std::size_t>(max_tokens) * pe_rb, gran)) +
        idx_pool_upfront;

    p.elastic_initial_kv_bytes =
        12ull * (round_up(static_cast<std::size_t>(initial_tokens) * lat_rb, gran) +
                 round_up(static_cast<std::size_t>(initial_tokens) * pe_rb, gran)) +
        idx_pool_init;
    (void) idx_row_b;

    p.reclaimed_kv_bytes = (p.upfront_131k_kv_bytes > p.elastic_initial_kv_bytes)
                               ? (p.upfront_131k_kv_bytes - p.elastic_initial_kv_bytes)
                               : 0ull;

    // DM16 scratch + CUDA context / safety reserve (tighter 512 MiB floor on <= 12 GB cards).
    p.scratch_and_reserve_bytes = (vram_total_bytes <= 10ull * 1024ull * kMiB) ? (576ull * kMiB) : (768ull * kMiB);

    p.startup_fixed_bytes = p.dense_arena_bytes + p.dfly_bytes + p.swa_rings_bytes +
                            p.elastic_initial_kv_bytes + p.scratch_and_reserve_bytes;
    if (vram_total_bytes > p.startup_fixed_bytes) {
        p.hot_expert_pool_bytes = vram_total_bytes - p.startup_fixed_bytes;
        p.hot_iq2_xxs_experts = static_cast<int>(p.hot_expert_pool_bytes / (1782579ull)); // 1.70 MiB
        p.hot_q3_k_s_experts  = static_cast<int>(p.hot_expert_pool_bytes / (3040870ull)); // 2.90 MiB
        p.fits_standalone = (p.hot_iq2_xxs_experts >= 256);
    }
    return p;
}

// -------------------------------------------------------------------------------------------------
// ElasticVmmKvArena Implementation
// -------------------------------------------------------------------------------------------------

struct ElasticVmmKvArena::Impl {
    ElasticVmmConfig cfg{};
    int dev_id = 0;
    bool vmm_active = false;
    std::size_t gran = 0;
    std::size_t lat_rb = 0;
    std::size_t pe_rb = 0;
    std::size_t idx_pool_row_b = 0;
    int mapped_tok = 0;
    std::vector<VmmRegion> lat;
    std::vector<VmmRegion> pe;
    std::vector<VmmRegion> idx;
    std::vector<CUmemGenericAllocationHandle> free_handles;

    CUmemAllocationProp make_prop() const noexcept {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev_id;
        return prop;
    }

    CUmemAccessDesc make_access() const noexcept {
        CUmemAccessDesc acc{};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id = dev_id;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        return acc;
    }

    bool acquire_handle(CUmemGenericAllocationHandle& out, std::string& err) {
        if (!free_handles.empty()) {
            out = free_handles.back();
            free_handles.pop_back();
            g_vmm_chunks_reclaimed.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        const auto& api = DriverVmmTable::get();
        CUmemAllocationProp prop = make_prop();
        if (api.create(&out, gran, &prop, 0) != CUDA_SUCCESS) {
            err = "ElasticVmmKvArena: cuMemCreate failed (out of VRAM)";
            return false;
        }
        g_vmm_chunks_created.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool grow_region_vec(std::vector<VmmRegion>& vec, std::size_t need_bytes, bool& did_clear, std::string& err) {
        const auto& api = DriverVmmTable::get();
        const CUmemAccessDesc acc = make_access();
        const std::size_t need_chunks = std::max<std::size_t>(1, (need_bytes + gran - 1u) / gran);
        for (auto& r : vec) {
            if (r.base == 0) continue;
            while (r.mapped_chunks < need_chunks) {
                const std::size_t ci = r.mapped_chunks;
                if ((ci + 1u) * gran > r.reserved_bytes) {
                    err = "ElasticVmmKvArena: exceeded virtual address reservation";
                    return false;
                }
                CUmemGenericAllocationHandle h = 0;
                if (!acquire_handle(h, err)) return false;
                const CUdeviceptr addr = r.base + ci * gran;
                if (api.map(addr, gran, 0, h, 0) != CUDA_SUCCESS) {
                    api.release(h);
                    err = "ElasticVmmKvArena: cuMemMap failed";
                    return false;
                }
                if (api.access(addr, gran, &acc, 1) != CUDA_SUCCESS) {
                    api.unmap(addr, gran);
                    api.release(h);
                    err = "ElasticVmmKvArena: cuMemSetAccess failed";
                    return false;
                }
                if (cudaMemset(reinterpret_cast<void*>(addr), 0, gran) != cudaSuccess) {
                    (void) cudaGetLastError();
                    api.unmap(addr, gran);
                    api.release(h);
                    err = "ElasticVmmKvArena: cudaMemset failed on newly mapped chunk";
                    return false;
                }
                did_clear = true;
                r.handles.push_back(h);
                ++r.mapped_chunks;
            }
        }
        return true;
    }

    void shrink_region_vec(std::vector<VmmRegion>& vec, std::size_t keep_bytes, bool retain) {
        const auto& api = DriverVmmTable::get();
        const std::size_t keep_chunks = std::max<std::size_t>(1, (keep_bytes + gran - 1u) / gran);
        for (auto& r : vec) {
            if (r.base == 0) continue;
            while (r.mapped_chunks > keep_chunks) {
                const std::size_t ci = r.mapped_chunks - 1u;
                api.unmap(r.base + ci * gran, gran);
                if (ci < r.handles.size() && r.handles[ci] != 0) {
                    if (retain) free_handles.push_back(r.handles[ci]);
                    else api.release(r.handles[ci]);
                }
                r.handles.pop_back();
                --r.mapped_chunks;
            }
        }
    }

    void destroy_all() {
        const auto& api = DriverVmmTable::get();
        auto cleanup_vec = [&](std::vector<VmmRegion>& vec) {
            for (auto& r : vec) {
                if (vmm_active && api.ok) {
                    for (std::size_t i = 0; i < r.handles.size(); ++i) {
                        if (r.handles[i] != 0) {
                            api.unmap(r.base + i * gran, gran);
                            api.release(r.handles[i]);
                        }
                    }
                    if (r.base != 0 && r.reserved_bytes > 0) api.free_va(r.base, r.reserved_bytes);
                } else if (r.fallback_ptr != nullptr) {
                    cudaFree(r.fallback_ptr);
                }
                r = VmmRegion{};
            }
            vec.clear();
        };
        cleanup_vec(lat);
        cleanup_vec(pe);
        cleanup_vec(idx);
        if (api.ok) {
            for (auto h : free_handles) {
                if (h != 0) api.release(h);
            }
        }
        free_handles.clear();
        mapped_tok = 0;
        vmm_active = false;
    }

    ~Impl() { destroy_all(); }
};

ElasticVmmKvArena::~ElasticVmmKvArena() { release(); }

void ElasticVmmKvArena::release() {
    delete impl_;
    impl_ = nullptr;
}

bool ElasticVmmKvArena::init(const ElasticVmmConfig& cfg, std::string& err, int device) {
    release();
    if (cfg.n_sparse_blocks <= 0 || cfg.kv_lora <= 0 || cfg.n_rot <= 0 || cfg.max_tokens <= 0) {
        err = "ElasticVmmKvArena::init: invalid positive dimensions";
        return false;
    }
    const VmmCaps caps = probe_vmm_caps(device);
    auto* st = new Impl();
    st->cfg = cfg;
    st->dev_id = caps.device_id;
    st->lat_rb = lat_row_bytes(cfg.kv_lora, cfg.format, cfg.n_rot);
    st->pe_rb  = pe_row_bytes(cfg.n_rot, cfg.format);
    st->idx_pool_row_b = static_cast<std::size_t>(cfg.idx_key_dim) * sizeof(float);
    st->lat.resize(static_cast<std::size_t>(cfg.n_sparse_blocks));
    st->pe.resize(static_cast<std::size_t>(cfg.n_sparse_blocks));
    if (cfg.include_indexer_pool && cfg.idx_kpool > 0) {
        st->idx.resize(static_cast<std::size_t>(cfg.n_sparse_blocks));
    }

    const bool try_vmm = !cfg.force_fallback && caps.vmm_supported && caps.min_granularity > 0;
    if (try_vmm) {
        const auto& api = DriverVmmTable::get();
        st->gran = caps.min_granularity;
        const std::size_t lat_res = round_up(static_cast<std::size_t>(cfg.max_tokens) * st->lat_rb, st->gran);
        const std::size_t pe_res  = round_up(static_cast<std::size_t>(cfg.max_tokens) * st->pe_rb, st->gran);
        const std::size_t max_pools = static_cast<std::size_t>((cfg.max_tokens + cfg.idx_kpool - 1) / std::max(1, cfg.idx_kpool));
        const std::size_t idx_res = cfg.include_indexer_pool ? round_up(max_pools * st->idx_pool_row_b, st->gran) : 0u;

        bool va_ok = true;
        for (int b = 0; b < cfg.n_sparse_blocks && va_ok; ++b) {
            const std::size_t bi = static_cast<std::size_t>(b);
            if (api.reserve(&st->lat[bi].base, lat_res, st->gran, 0, 0) != CUDA_SUCCESS) {
                va_ok = false; break;
            }
            st->lat[bi].reserved_bytes = lat_res;
            if (api.reserve(&st->pe[bi].base, pe_res, st->gran, 0, 0) != CUDA_SUCCESS) {
                va_ok = false; break;
            }
            st->pe[bi].reserved_bytes = pe_res;
            if (cfg.include_indexer_pool) {
                if (api.reserve(&st->idx[bi].base, idx_res, st->gran, 0, 0) != CUDA_SUCCESS) {
                    va_ok = false; break;
                }
                st->idx[bi].reserved_bytes = idx_res;
            }
        }
        if (va_ok) {
            st->vmm_active = true;
            impl_ = st;
            const int init_tok = std::clamp(cfg.initial_tokens, 1, cfg.max_tokens);
            if (!ensure_mapped(init_tok, err, /*use_staircase=*/false)) {
                release();
                return false;
            }
            g_arenas_vmm.fetch_add(1, std::memory_order_relaxed);
            g_reclaimed_vram_bytes.fetch_add(reclaimed_vs_upfront_bytes(), std::memory_order_relaxed);
            return true;
        }
        st->vmm_active = true;  // allow destroy_all to free partial VAs cleanly
        st->destroy_all();
        st->lat.resize(static_cast<std::size_t>(cfg.n_sparse_blocks));
        st->pe.resize(static_cast<std::size_t>(cfg.n_sparse_blocks));
        if (cfg.include_indexer_pool) st->idx.resize(static_cast<std::size_t>(cfg.n_sparse_blocks));
    }

    // Graceful cudaMalloc fallback (e.g. WDDM non-VMM driver or forced fallback test).
    st->vmm_active = false;
    st->gran = 0;
    const std::size_t lat_b = static_cast<std::size_t>(cfg.max_tokens) * st->lat_rb;
    const std::size_t pe_b  = static_cast<std::size_t>(cfg.max_tokens) * st->pe_rb;
    const std::size_t idx_b = cfg.include_indexer_pool
        ? static_cast<std::size_t>((cfg.max_tokens + cfg.idx_kpool - 1) / std::max(1, cfg.idx_kpool)) * st->idx_pool_row_b
        : 0u;
    for (int b = 0; b < cfg.n_sparse_blocks; ++b) {
        const std::size_t bi = static_cast<std::size_t>(b);
        if (cudaMalloc(&st->lat[bi].fallback_ptr, lat_b) != cudaSuccess ||
            cudaMalloc(&st->pe[bi].fallback_ptr, pe_b) != cudaSuccess ||
            (idx_b > 0 && cudaMalloc(&st->idx[bi].fallback_ptr, idx_b) != cudaSuccess)) {
            (void) cudaGetLastError();
            err = "ElasticVmmKvArena::init: cudaMalloc fallback out of VRAM";
            delete st;
            return false;
        }
        st->lat[bi].fallback_bytes = lat_b;
        st->pe[bi].fallback_bytes  = pe_b;
        cudaMemset(st->lat[bi].fallback_ptr, 0, lat_b);
        cudaMemset(st->pe[bi].fallback_ptr, 0, pe_b);
        if (idx_b > 0) {
            st->idx[bi].fallback_bytes = idx_b;
            cudaMemset(st->idx[bi].fallback_ptr, 0, idx_b);
        }
    }
    cudaStreamSynchronize(0);
    st->mapped_tok = cfg.max_tokens;
    impl_ = st;
    g_arenas_fallback.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ElasticVmmKvArena::ensure_mapped(int needed_tokens, std::string& err, bool use_staircase) {
    if (!impl_) { err = "ElasticVmmKvArena::ensure_mapped: not initialized"; return false; }
    auto& st = *impl_;
    if (needed_tokens > st.cfg.max_tokens) {
        err = "ElasticVmmKvArena::ensure_mapped: requested tokens exceed max_tokens";
        return false;
    }
    if (!st.vmm_active || needed_tokens <= st.mapped_tok) return true;
    const int target = use_staircase ? staircase_target_tokens(needed_tokens, st.cfg.max_tokens) : needed_tokens;
    bool did_clear = false;
    const std::size_t lat_need = static_cast<std::size_t>(target) * st.lat_rb;
    const std::size_t pe_need  = static_cast<std::size_t>(target) * st.pe_rb;
    if (!st.grow_region_vec(st.lat, lat_need, did_clear, err) ||
        !st.grow_region_vec(st.pe, pe_need, did_clear, err)) {
        return false;
    }
    if (st.cfg.include_indexer_pool && !st.idx.empty()) {
        const std::size_t pools = static_cast<std::size_t>((target + st.cfg.idx_kpool - 1) / std::max(1, st.cfg.idx_kpool));
        if (!st.grow_region_vec(st.idx, pools * st.idx_pool_row_b, did_clear, err)) return false;
    }
    if (did_clear && cudaStreamSynchronize(0) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "ElasticVmmKvArena::ensure_mapped: stream clear sync failed";
        return false;
    }
    if (st.mapped_tok > 0) g_vmm_grows.fetch_add(1, std::memory_order_relaxed);
    st.mapped_tok = target;
    return true;
}

bool ElasticVmmKvArena::shrink(int keep_tokens, bool retain_for_loan) {
    if (!impl_ || !impl_->vmm_active) return true;
    auto& st = *impl_;
    const int clamped = std::clamp(keep_tokens, 1, st.cfg.max_tokens);
    if (clamped >= st.mapped_tok) return true;
    cudaDeviceSynchronize();
    st.shrink_region_vec(st.lat, static_cast<std::size_t>(clamped) * st.lat_rb, retain_for_loan);
    st.shrink_region_vec(st.pe,  static_cast<std::size_t>(clamped) * st.pe_rb, retain_for_loan);
    if (st.cfg.include_indexer_pool && !st.idx.empty()) {
        const std::size_t pools = static_cast<std::size_t>((clamped + st.cfg.idx_kpool - 1) / std::max(1, st.cfg.idx_kpool));
        st.shrink_region_vec(st.idx, pools * st.idx_pool_row_b, retain_for_loan);
    }
    st.mapped_tok = clamped;
    g_vmm_shrinks.fetch_add(1, std::memory_order_relaxed);
    return true;
}

std::size_t ElasticVmmKvArena::loan_physical_chunks(std::size_t max_bytes,
                                                    std::vector<LoanedVmmChunk>& out_chunks,
                                                    std::string& err) {
    if (!impl_ || !impl_->vmm_active || impl_->gran == 0) return 0;
    auto& st = *impl_;
    const std::size_t avail_budget = reclaimed_vs_upfront_bytes();
    const std::size_t want_bytes = std::min(max_bytes, avail_budget);
    const std::size_t want_chunks = want_bytes / st.gran;
    std::size_t loaned = 0;
    for (std::size_t i = 0; i < want_chunks; ++i) {
        CUmemGenericAllocationHandle h = 0;
        if (!st.acquire_handle(h, err)) break;
        LoanedVmmChunk ch{};
        ch.handle = static_cast<std::uint64_t>(h);
        ch.bytes  = st.gran;
        out_chunks.push_back(ch);
        loaned += st.gran;
        g_vmm_chunks_loaned.fetch_add(1, std::memory_order_relaxed);
    }
    return loaned;
}

void ElasticVmmKvArena::return_loaned_chunks(std::vector<LoanedVmmChunk>& chunks) {
    if (!impl_ || !impl_->vmm_active) { chunks.clear(); return; }
    for (auto& ch : chunks) {
        if (ch.mapped_in_peer) (void) unmap_chunk_from_va(ch);
        if (ch.handle != 0) {
            impl_->free_handles.push_back(static_cast<CUmemGenericAllocationHandle>(ch.handle));
        }
    }
    chunks.clear();
}

bool ElasticVmmKvArena::map_chunk_into_va(LoanedVmmChunk& chunk, void* dst_va, std::string& err) const {
    if (!impl_ || !impl_->vmm_active || chunk.handle == 0 || dst_va == nullptr) {
        err = "ElasticVmmKvArena::map_chunk_into_va: invalid state or null VA";
        return false;
    }
    const auto& api = DriverVmmTable::get();
    const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(dst_va);
    const CUmemAccessDesc acc = impl_->make_access();
    if (api.map(va, chunk.bytes, 0, static_cast<CUmemGenericAllocationHandle>(chunk.handle), 0) != CUDA_SUCCESS) {
        err = "ElasticVmmKvArena::map_chunk_into_va: cuMemMap failed";
        return false;
    }
    if (api.access(va, chunk.bytes, &acc, 1) != CUDA_SUCCESS) {
        api.unmap(va, chunk.bytes);
        err = "ElasticVmmKvArena::map_chunk_into_va: cuMemSetAccess failed";
        return false;
    }
    chunk.mapped_in_peer = true;
    chunk.peer_va = dst_va;
    return true;
}

bool ElasticVmmKvArena::unmap_chunk_from_va(LoanedVmmChunk& chunk) const {
    if (!impl_ || !impl_->vmm_active || !chunk.mapped_in_peer || chunk.peer_va == nullptr) return true;
    const auto& api = DriverVmmTable::get();
    const bool ok = (api.unmap(reinterpret_cast<CUdeviceptr>(chunk.peer_va), chunk.bytes) == CUDA_SUCCESS);
    chunk.mapped_in_peer = false;
    chunk.peer_va = nullptr;
    return ok;
}

bool ElasticVmmKvArena::is_vmm_active() const noexcept { return impl_ != nullptr && impl_->vmm_active; }
int ElasticVmmKvArena::mapped_tokens() const noexcept { return impl_ ? impl_->mapped_tok : 0; }
int ElasticVmmKvArena::max_tokens() const noexcept { return impl_ ? impl_->cfg.max_tokens : 0; }
int ElasticVmmKvArena::n_sparse_blocks() const noexcept { return impl_ ? impl_->cfg.n_sparse_blocks : 0; }
int ElasticVmmKvArena::format() const noexcept { return impl_ ? impl_->cfg.format : kFmtF16; }
std::size_t ElasticVmmKvArena::granularity() const noexcept { return impl_ ? impl_->gran : 0; }

std::size_t ElasticVmmKvArena::reserved_virtual_bytes() const noexcept {
    if (!impl_) return 0;
    std::size_t tot = 0;
    auto add = [&](const std::vector<VmmRegion>& v) {
        for (const auto& r : v) tot += impl_->vmm_active ? r.reserved_bytes : r.fallback_bytes;
    };
    add(impl_->lat); add(impl_->pe); add(impl_->idx);
    return tot;
}

std::size_t ElasticVmmKvArena::mapped_physical_bytes() const noexcept {
    if (!impl_) return 0;
    std::size_t tot = 0;
    auto add = [&](const std::vector<VmmRegion>& v) {
        for (const auto& r : v) tot += impl_->vmm_active ? (r.mapped_chunks * impl_->gran) : r.fallback_bytes;
    };
    add(impl_->lat); add(impl_->pe); add(impl_->idx);
    return tot;
}

std::size_t ElasticVmmKvArena::reclaimed_vs_upfront_bytes() const noexcept {
    const std::size_t res = reserved_virtual_bytes();
    const std::size_t map = mapped_physical_bytes();
    return res > map ? (res - map) : 0;
}

void* ElasticVmmKvArena::kv_cmpr(int sparse_block) const noexcept {
    if (!impl_ || sparse_block < 0 || static_cast<std::size_t>(sparse_block) >= impl_->lat.size()) return nullptr;
    const auto& r = impl_->lat[static_cast<std::size_t>(sparse_block)];
    return impl_->vmm_active ? reinterpret_cast<void*>(r.base) : r.fallback_ptr;
}

void* ElasticVmmKvArena::k_pe(int sparse_block) const noexcept {
    if (!impl_ || sparse_block < 0 || static_cast<std::size_t>(sparse_block) >= impl_->pe.size()) return nullptr;
    const auto& r = impl_->pe[static_cast<std::size_t>(sparse_block)];
    return impl_->vmm_active ? reinterpret_cast<void*>(r.base) : r.fallback_ptr;
}

float* ElasticVmmKvArena::idx_pooled(int sparse_block) const noexcept {
    if (!impl_ || sparse_block < 0 || static_cast<std::size_t>(sparse_block) >= impl_->idx.size()) return nullptr;
    const auto& r = impl_->idx[static_cast<std::size_t>(sparse_block)];
    return static_cast<float*>(impl_->vmm_active ? reinterpret_cast<void*>(r.base) : r.fallback_ptr);
}

bool fp8_kv_append_v2(void* fp8_codes_dst, float* fp8_scales_dst,
                      const float* kv_cmpr_in, const float* k_pe_in,
                      int kv_lora, int n_rot, int n_tok,
                      const std::int32_t* d_at, int h_at, void* stream) {
    if (!fp8_codes_dst || !fp8_scales_dst || !kv_cmpr_in || !k_pe_in || n_tok <= 0 || ((kv_lora + n_rot) & 1) != 0) {
        return false;
    }
    const int blocks = std::min(1024, (n_tok + 7) / 8);
    k_fp8_kv_append_v2<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<std::uint8_t*>(fp8_codes_dst), fp8_scales_dst,
        kv_cmpr_in, k_pe_in, kv_lora, n_rot, n_tok, d_at, h_at);
    g_fp8_append_calls.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

bool mla_fp8_kv_attend_v2(const MlaFp8KvV2Args& args, void* stream) {
    if (!args.q_absorbed || !args.q_pe || !args.fp8_codes || !args.fp8_scales || !args.latent_out) return false;
    if (args.kv_lora != 512 || args.n_rot != 64 || args.n_head <= 0 || args.n_tok <= 0 || args.n_kv <= 0) return false;
    const int grid = args.n_head * args.n_tok;
    k_mla_fp8_kv_attend_v2<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        args.q_absorbed, args.q_pe, static_cast<const std::uint8_t*>(args.fp8_codes),
        args.fp8_scales, args.sinks, args.n_head, args.n_tok, args.n_kv,
        args.d_n_kv, args.q_pos, args.sel_slots, args.n_sel, args.kq_scale, args.latent_out);
    g_fp8_attend_calls.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

Fp8KvQualityReport evaluate_fp8_kv_quality_gate(const float* ref_out, const float* fp8_out,
                                                int n_rows, int dim,
                                                const float* ref_logits, const float* fp8_logits,
                                                int n_logit_rows, int vocab) noexcept {
    Fp8KvQualityReport r{};
    if (!ref_out || !fp8_out || n_rows <= 0 || dim <= 0) return r;
    double min_cos = 1.0, sum_cos = 0.0, max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (int i = 0; i < n_rows; ++i) {
        double dot = 0.0, nr = 0.0, nf = 0.0;
        const float* a = ref_out + static_cast<std::size_t>(i) * dim;
        const float* b = fp8_out + static_cast<std::size_t>(i) * dim;
        for (int j = 0; j < dim; ++j) {
            const double av = a[j], bv = b[j];
            const double diff = std::fabs(av - bv);
            if (diff > max_abs) max_abs = diff;
            sum_sq_err += diff * diff;
            sum_sq_ref += av * av;
            dot += av * bv;
            nr += av * av;
            nf += bv * bv;
        }
        const double cos = (nr > 0.0 && nf > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(nf))) : 1.0;
        if (cos < min_cos) min_cos = cos;
        sum_cos += cos;
    }
    r.min_cosine  = min_cos;
    r.mean_cosine = sum_cos / static_cast<double>(n_rows);
    r.max_abs_err = max_abs;
    r.rms_rel_err = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;

    if (ref_logits && fp8_logits && n_logit_rows > 0 && vocab > 0) {
        double sum_kld = 0.0, max_kld = 0.0;
        for (int row = 0; row < n_logit_rows; ++row) {
            const float* lr = ref_logits + static_cast<std::size_t>(row) * vocab;
            const float* lf = fp8_logits + static_cast<std::size_t>(row) * vocab;
            double mr = -1e30, mf = -1e30;
            for (int v = 0; v < vocab; ++v) {
                if (lr[v] > mr) mr = lr[v];
                if (lf[v] > mf) mf = lf[v];
            }
            double zr = 0.0, zf = 0.0;
            for (int v = 0; v < vocab; ++v) {
                zr += std::exp(static_cast<double>(lr[v]) - mr);
                zf += std::exp(static_cast<double>(lf[v]) - mf);
            }
            const double log_zr = std::log(zr), log_zf = std::log(zf);
            double kld = 0.0;
            for (int v = 0; v < vocab; ++v) {
                const double log_p = (static_cast<double>(lr[v]) - mr) - log_zr;
                const double log_q = (static_cast<double>(lf[v]) - mf) - log_zf;
                const double p = std::exp(log_p);
                if (p > 1e-15) kld += p * (log_p - log_q);
            }
            if (kld < 0.0) kld = 0.0;
            sum_kld += kld;
            if (kld > max_kld) max_kld = kld;
        }
        r.mean_kld_nats = sum_kld / static_cast<double>(n_logit_rows);
        r.max_kld_nats  = max_kld;
    }
    r.passes_default_on_gate = (r.min_cosine >= 0.999) && (r.max_kld_nats < 0.005);
    return r;
}

ElasticVmmStats stats() noexcept {
    ElasticVmmStats s{};
    s.arenas_vmm_active    = g_arenas_vmm.load(std::memory_order_relaxed);
    s.arenas_fallback      = g_arenas_fallback.load(std::memory_order_relaxed);
    s.vmm_grows            = g_vmm_grows.load(std::memory_order_relaxed);
    s.vmm_shrinks          = g_vmm_shrinks.load(std::memory_order_relaxed);
    s.vmm_chunks_created   = g_vmm_chunks_created.load(std::memory_order_relaxed);
    s.vmm_chunks_loaned    = g_vmm_chunks_loaned.load(std::memory_order_relaxed);
    s.vmm_chunks_reclaimed = g_vmm_chunks_reclaimed.load(std::memory_order_relaxed);
    s.fp8_append_calls     = g_fp8_append_calls.load(std::memory_order_relaxed);
    s.fp8_attend_calls     = g_fp8_attend_calls.load(std::memory_order_relaxed);
    s.reclaimed_vram_bytes = g_reclaimed_vram_bytes.load(std::memory_order_relaxed);
    return s;
}

void reset_stats() noexcept {
    g_arenas_vmm.store(0, std::memory_order_relaxed);
    g_arenas_fallback.store(0, std::memory_order_relaxed);
    g_vmm_grows.store(0, std::memory_order_relaxed);
    g_vmm_shrinks.store(0, std::memory_order_relaxed);
    g_vmm_chunks_created.store(0, std::memory_order_relaxed);
    g_vmm_chunks_loaned.store(0, std::memory_order_relaxed);
    g_vmm_chunks_reclaimed.store(0, std::memory_order_relaxed);
    g_fp8_append_calls.store(0, std::memory_order_relaxed);
    g_fp8_attend_calls.store(0, std::memory_order_relaxed);
    g_reclaimed_vram_bytes.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::vmm_kv
