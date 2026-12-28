// src/hy4flash_gguf/kv_cache.cu - the latent KV cache with 30x512 SWA ring buffers,
// prompt-tile staging and compact speculative rollback journal.
#include "strata/hy4flash_gguf/kv_cache.hpp"

#include "strata/kernels/pdl.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

#include <mutex>

namespace strata::hy4_flash {

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
namespace {
struct KvVmmApi {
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

    template <class F>
    static bool resolve(const char* name, F& f) {
        cudaDriverEntryPointQueryResult q{};
        void* p = nullptr;
#if CUDART_VERSION >= 12050
        const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
        const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
        if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
            (void)cudaGetLastError();
            return false;
        }
        f = reinterpret_cast<F>(p);
        return true;
    }

    static const KvVmmApi& get() {
        static KvVmmApi a;
        static std::once_flag once;
        std::call_once(once, [] {
            if (resolve("cuDeviceGetAttribute", a.dev_attr) &&
                resolve("cuMemGetAllocationGranularity", a.get_gran) &&
                resolve("cuMemAddressReserve", a.reserve) &&
                resolve("cuMemAddressFree", a.free_va) &&
                resolve("cuMemCreate", a.create) &&
                resolve("cuMemRelease", a.release) &&
                resolve("cuMemMap", a.map) &&
                resolve("cuMemUnmap", a.unmap) &&
                resolve("cuMemSetAccess", a.access)) {
                a.ok = true;
            }
        });
        return a;
    }
};

struct KvVmmBuf {
    CUdeviceptr base = 0;
    std::size_t reserved = 0;
    std::size_t mapped_chunks = 0;
    std::vector<CUmemGenericAllocationHandle> handles;
};
}  // namespace

struct KvCache::VmmState {
    int dev_id = 0;
    std::size_t gran = 0;
    std::size_t lat_row_bytes = 0;
    std::size_t pe_row_bytes = 0;
    int mapped_tokens = 0;
    std::vector<KvVmmBuf> lat;
    std::vector<KvVmmBuf> pe;

    void release_all() {
        const auto& a = KvVmmApi::get();
        if (!a.ok) return;
        auto free_vec = [&](std::vector<KvVmmBuf>& v) {
            for (auto& b : v) {
                for (std::size_t i = 0; i < b.handles.size(); ++i) {
                    if (b.handles[i] != 0) {
                        a.unmap(b.base + i * gran, gran);
                        a.release(b.handles[i]);
                    }
                }
                if (b.base != 0 && b.reserved > 0) a.free_va(b.base, b.reserved);
                b.base = 0; b.reserved = 0; b.mapped_chunks = 0; b.handles.clear();
            }
            v.clear();
        };
        free_vec(lat);
        free_vec(pe);
        mapped_tokens = 0;
    }
    ~VmmState() { release_all(); }
};
#else
struct KvCache::VmmState {
    ~VmmState() = default;
};
#endif

namespace {

void free_cache_buffers(KvCache& c) {
    if (c.vmm != nullptr) {
        for (std::size_t b = 0; b < c.kv_cmpr.size(); ++b) {
            const bool is_vmm_block = !c.block_is_ring((int) b);
            if (!is_vmm_block) {
                if (c.kv_cmpr[b]) cudaFree(c.kv_cmpr[b]);
                if (b < c.k_pe.size() && c.k_pe[b]) cudaFree(c.k_pe[b]);
            }
        }
        delete c.vmm;
        c.vmm = nullptr;
        c.elastic = false;
    } else if (c.resident_streaming) {
        for (std::size_t b = 0; b < c.kv_cmpr.size(); ++b) {
            if (c.block_is_ring((int) b)) {
                if (c.kv_cmpr[b]) cudaFree(c.kv_cmpr[b]);
                if (b < c.k_pe.size() && c.k_pe[b]) cudaFree(c.k_pe[b]);
            }
        }
    } else {
        for (void* p : c.kv_cmpr)
            if (p) cudaFree(p);
        for (void* p : c.k_pe)
            if (p) cudaFree(p);
    }
    for (void* p : c.host_kv_cmpr)
        if (p) cudaFreeHost(p);
    for (void* p : c.host_k_pe)
        if (p) cudaFreeHost(p);
    for (void* p : c.res_kv_cmpr)
        if (p) cudaFree(p);
    for (void* p : c.res_k_pe)
        if (p) cudaFree(p);
    if (c.res_stage_lat) cudaFree(c.res_stage_lat);
    if (c.res_stage_pe) cudaFree(c.res_stage_pe);
    for (void* p : c.sm120_q8_codes)
        if (p) cudaFree(p);
    for (void* p : c.sm120_q8_scales)
        if (p) cudaFree(p);
    for (int32_t* p : c.ring_kv_pos)
        if (p) cudaFree(p);
    for (void* p : c.rb_lat)
        if (p) cudaFree(p);
    for (void* p : c.rb_pe)
        if (p) cudaFree(p);
    for (int32_t* p : c.rb_pos)
        if (p) cudaFree(p);
    if (c.stage_lat) cudaFree(c.stage_lat);
    if (c.stage_pe) cudaFree(c.stage_pe);
    if (c.stage_pos) cudaFree(c.stage_pos);
    c.kv_cmpr.clear();
    c.k_pe.clear();
    c.host_kv_cmpr.clear();
    c.host_k_pe.clear();
    c.res_kv_cmpr.clear();
    c.res_k_pe.clear();
    c.res_stage_lat = nullptr;
    c.res_stage_pe = nullptr;
    c.res_stage_cap = 0;
    c.resident_streaming = false;
    c.resident_cells = 0;
    c.sm120_q8_codes.clear();
    c.sm120_q8_scales.clear();
    c.sm120_planar_q8 = false;
    c.block_cap.clear();
    c.is_ring.clear();
    c.ring_kv_pos.clear();
    c.rb_lat.clear();
    c.rb_pe.clear();
    c.rb_pos.clear();
    c.stage_lat = nullptr;
    c.stage_pe = nullptr;
    c.stage_pos = nullptr;
    c.stage_cap = 0;
    c.rb_base = -1;
    c.rb_count = 0;
}

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

__global__ void fill_i32_k(int32_t* dst, int n, int32_t val) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void truncate_ring_pos_k(int32_t* ring_pos, int cap, int32_t keep_len, int32_t invalid_pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cap && ring_pos[i] >= keep_len) ring_pos[i] = invalid_pos;
}

/// Append latent and rotary key rows in the same launch (linear or modulo ring).
template <class T>
__global__ void append_pair_k(T* d1_, const float* s1_, int w1,
                              T* d2_, const float* s2_, int w2, int n_tok,
                              const int32_t* at_, int h_at,
                              int ring_cap, int32_t* ring_pos_) {
    T* STRATA_PDL_RESTRICT d1 = d1_;
    const float* STRATA_PDL_RESTRICT s1 = s1_;
    T* STRATA_PDL_RESTRICT d2 = d2_;
    const float* STRATA_PDL_RESTRICT s2 = s2_;
    const int32_t* STRATA_PDL_RESTRICT at = at_;
    int32_t* STRATA_PDL_RESTRICT ring_pos = ring_pos_;
    pdl_trigger();
    pdl_wait();
    const long long n1 = (long long) w1 * n_tok, n2 = (long long) w2 * n_tok;
    const long long pos = at != nullptr ? (long long) *at : (long long) h_at;
    for (long long x = blockIdx.x * (long long) blockDim.x + threadIdx.x; x < n1 + n2;
         x += (long long) gridDim.x * blockDim.x) {
        if (x < n1) {
            const int t = (int) (x / w1), c = (int) (x - (long long) t * w1);
            const long long p = pos + t;
            const long long slot = ring_cap > 0 ? (p % ring_cap) : p;
            d1[slot * w1 + c] = (T) s1[x];
        } else {
            const long long y = x - n1;
            const int t = (int) (y / w2), c = (int) (y - (long long) t * w2);
            const long long p = pos + t;
            const long long slot = ring_cap > 0 ? (p % ring_cap) : p;
            d2[slot * w2 + c] = (T) s2[y];
        }
    }
    if (ring_pos != nullptr && blockIdx.x == 0) {
        for (int t = threadIdx.x; t < n_tok; t += blockDim.x) {
            const long long p = pos + t;
            ring_pos[p % ring_cap] = (int32_t) p;
        }
    }
}

/// Quantize 32 latent values per warp and store the scale in FP16.
__device__ __forceinline__ void q8_group(unsigned char* row, const float* src, int kv_lora, int grp,
                                         int lane) {
    const float x = src[grp * 32 + lane];
    float amax = fabsf(x);
#pragma unroll
    for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m, 32));
    const __half dh = __float2half_rn(amax / 127.0f);
    const float d = __half2float(dh);
    const int q = d > 0.f ? max(-127, min(127, __float2int_rn(x / d))) : 0;
    reinterpret_cast<int8_t*>(row)[grp * 32 + lane] = (int8_t) q;
    if (lane == 0) reinterpret_cast<__half*>(row + kv_lora)[grp] = dh;
}

/// Q8_0 latent + F16 rope key append (linear or modulo ring).
__global__ void append_q8_pair_k(unsigned char* d1_, const float* s1_, int kv_lora, __half* d2_,
                                 const float* s2_, int n_rot, int n_tok, const int32_t* d_at_, int h_at,
                                 int ring_cap, int32_t* ring_pos_) {
    unsigned char* STRATA_PDL_RESTRICT d1 = d1_;
    const float* STRATA_PDL_RESTRICT s1 = s1_;
    __half* STRATA_PDL_RESTRICT d2 = d2_;
    const float* STRATA_PDL_RESTRICT s2 = s2_;
    const int32_t* STRATA_PDL_RESTRICT d_at = d_at_;
    int32_t* STRATA_PDL_RESTRICT ring_pos = ring_pos_;
    pdl_trigger();
    pdl_wait();
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    const int groups = kv_lora / 32;
    const std::size_t row_bytes = (std::size_t) kv_lora + (std::size_t) kv_lora / 16;
    const long long n_q = (long long) groups * n_tok;
    const long long n_pe = ((long long) n_rot * n_tok + 31) / 32;
    const int lane = (int) (threadIdx.x & 31);
    const long long warps = (long long) gridDim.x * (blockDim.x / 32);
    for (long long w = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < n_q + n_pe;
         w += warps) {
        if (w < n_q) {
            const int t = (int) (w / groups), grp = (int) (w % groups);
            const long long p = pos + t;
            const long long slot = ring_cap > 0 ? (p % ring_cap) : p;
            q8_group(d1 + (std::size_t) slot * row_bytes, s1 + (long long) t * kv_lora, kv_lora, grp, lane);
        } else {
            const long long x = (w - n_q) * 32 + lane;
            if (x < (long long) n_rot * n_tok) {
                const int t = (int) (x / n_rot), c = (int) (x - (long long) t * n_rot);
                const long long p = pos + t;
                const long long slot = ring_cap > 0 ? (p % ring_cap) : p;
                d2[slot * n_rot + c] = __float2half_rn(s2[x]);
            }
        }
    }
    if (ring_pos != nullptr && blockIdx.x == 0) {
        for (int t = threadIdx.x; t < n_tok; t += blockDim.x) {
            const long long p = pos + t;
            ring_pos[p % ring_cap] = (int32_t) p;
        }
    }
}

/// Quantize 32 latent values to Q5_0 (ql[w/2] + qh[w/8] + f16 scales[w/32]).
__device__ __forceinline__ void q5_group(unsigned char* row, const float* src, int kv_lora, int grp, int lane) {
    const float x = src[grp * 32 + lane];
    float amax = fabsf(x);
#pragma unroll
    for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m, 32));
    const __half dh = __float2half_rn(amax / 15.0f);
    const float d = __half2float(dh);
    const int q = d > 0.f ? max(-16, min(15, __float2int_rn(x / d))) : 0;
    const unsigned u = (unsigned)(q + 16);
    const unsigned lo = u & 0x0Fu;
    const unsigned hi = (u >> 4) & 1u;
    const unsigned mate = __shfl_down_sync(0xffffffffu, lo, 1);
    if ((lane & 1) == 0) row[grp * 16 + (lane >> 1)] = (unsigned char)(lo | (mate << 4));
    const unsigned hmask = __ballot_sync(0xffffffffu, hi != 0);
    if (lane == 0) {
        reinterpret_cast<uint32_t*>(row + kv_lora / 2)[grp] = hmask;
        reinterpret_cast<__half*>(row + kv_lora / 2 + kv_lora / 8)[grp] = dh;
    }
}

/// Quantize 32 latent values to Q4_0 (qs[w/2] + f16 scales[w/32]).
__device__ __forceinline__ void q4_group(unsigned char* row, const float* src, int kv_lora, int grp, int lane) {
    const float x = src[grp * 32 + lane];
    float amax = fabsf(x);
#pragma unroll
    for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m, 32));
    const __half dh = __float2half_rn(amax / 7.0f);
    const float d = __half2float(dh);
    const int q = d > 0.f ? max(-8, min(7, __float2int_rn(x / d))) : 0;
    const unsigned u = (unsigned)(q + 8);
    const unsigned mate = __shfl_down_sync(0xffffffffu, u, 1);
    if ((lane & 1) == 0) row[grp * 16 + (lane >> 1)] = (unsigned char)(u | (mate << 4));
    if (lane == 0) reinterpret_cast<__half*>(row + kv_lora / 2)[grp] = dh;
}

__device__ __forceinline__ uint8_t kv_ue4m3_encode(float val) {
    if (val <= 0.0f) return 0u;
    if (val >= 448.0f) return 0x7Eu;
    int exp_unbiased = 0;
    const float mant = frexpf(val, &exp_unbiased);
    const int e = exp_unbiased - 1 + 7;
    if (e <= 0) {
        int m = __float2int_rn(ldexpf(val, 9));
        if (m < 0) m = 0;
        if (m > 7) return 0x08u;
        return (uint8_t)m;
    }
    if (e >= 15) return 0x7Eu;
    int m = __float2int_rn((mant * 2.0f - 1.0f) * 8.0f);
    int ee = e;
    if (m >= 8) { m = 0; ++ee; }
    if (ee >= 15 && m >= 7) { ee = 15; m = 6; }
    return (uint8_t)((ee << 3) | (m & 7));
}

__device__ __forceinline__ float kv_ue4m3_decode(uint8_t raw) {
    const int e = (raw >> 3) & 0x0Fu, m = raw & 7;
    if (e == 0) return ldexpf(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
}

__device__ __forceinline__ unsigned kv_fp4_e2m1_encode(float v) {
    const unsigned sign = v < 0.0f ? 8u : 0u;
    const float a = fabsf(v);
    unsigned code;
    if      (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.50f) code = 4u;
    else if (a < 3.50f) code = 5u;
    else if (a < 5.00f) code = 6u;
    else                code = 7u;
    return sign | code;
}

/// Quantize 32 latent values (two 16-elem micro-blocks) to NVFP4 (qs[w/2] + ue4m3 scales[w/16]).
__device__ __forceinline__ void nvfp4_group(unsigned char* row, const float* src, int kv_lora, int grp, int lane) {
    const float x = src[grp * 32 + lane];
    float amax = fabsf(x);
#pragma unroll
    for (int m = 8; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m, 16));
    const uint8_t sc_raw = kv_ue4m3_encode(amax / 6.0f);
    const float sc = kv_ue4m3_decode(sc_raw);
    const unsigned u = sc > 0.0f ? kv_fp4_e2m1_encode(x / sc) : 0u;
    const unsigned mate = __shfl_down_sync(0xffffffffu, u, 1);
    if ((lane & 1) == 0) row[grp * 16 + (lane >> 1)] = (unsigned char)(u | (mate << 4));
    if ((lane & 15) == 0) row[kv_lora / 2 + grp * 2 + (lane >> 4)] = sc_raw;
}

/// Q5_0 / Q4_0 / NVFP4 latent + F16 rope key append (linear or modulo ring).
template <int FMT>
__global__ void append_quant_pair_k(unsigned char* d1_, const float* s1_, int kv_lora, __half* d2_,
                                    const float* s2_, int n_rot, int n_tok, const int32_t* d_at_, int h_at,
                                    int ring_cap, int32_t* ring_pos_) {
    unsigned char* STRATA_PDL_RESTRICT d1 = d1_;
    const float* STRATA_PDL_RESTRICT s1 = s1_;
    __half* STRATA_PDL_RESTRICT d2 = d2_;
    const float* STRATA_PDL_RESTRICT s2 = s2_;
    const int32_t* STRATA_PDL_RESTRICT d_at = d_at_;
    int32_t* STRATA_PDL_RESTRICT ring_pos = ring_pos_;
    pdl_trigger();
    pdl_wait();
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    const int groups = kv_lora / 32;
    const std::size_t row_bytes = (FMT == kKvQ5)
                                      ? ((std::size_t) (kv_lora / 2) + (std::size_t) (kv_lora / 8) + (std::size_t) (kv_lora / 16))
                                      : ((std::size_t) (kv_lora / 2) + (std::size_t) (kv_lora / 16));
    const long long n_q = (long long) groups * n_tok;
    const long long n_pe = ((long long) n_rot * n_tok + 31) / 32;
    const int lane = (int) (threadIdx.x & 31);
    const long long warps = (long long) gridDim.x * (blockDim.x / 32);
    for (long long w = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < n_q + n_pe;
         w += warps) {
        if (w < n_q) {
            const int t = (int) (w / groups), grp = (int) (w % groups);
            const long long p = pos + t;
            const long long slot = ring_cap > 0 ? (p % ring_cap) : p;
            unsigned char* row = d1 + (std::size_t) slot * row_bytes;
            const float* src = s1 + (long long) t * kv_lora;
            if constexpr (FMT == kKvQ5) q5_group(row, src, kv_lora, grp, lane);
            else if constexpr (FMT == kKvQ4) q4_group(row, src, kv_lora, grp, lane);
            else nvfp4_group(row, src, kv_lora, grp, lane);
        } else {
            const long long x = (w - n_q) * 32 + lane;
            if (x < (long long) n_rot * n_tok) {
                const int t = (int) (x / n_rot), c = (int) (x - (long long) t * n_rot);
                const long long p = pos + t;
                const long long slot = ring_cap > 0 ? (p % ring_cap) : p;
                d2[slot * n_rot + c] = __float2half_rn(s2[x]);
            }
        }
    }
    if (ring_pos != nullptr && blockIdx.x == 0) {
        for (int t = threadIdx.x; t < n_tok; t += blockDim.x) {
            const long long p = pos + t;
            ring_pos[p % ring_cap] = (int32_t) p;
        }
    }
}

/// Cleanroom FP8 E4M3FN encoder (matches IEEE/CUDA E4M3FN with finite clamp at +-448, never emits NaN 0x7F/0xFF).
__device__ __forceinline__ uint8_t kv_fp8_e4m3_encode(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t ab = bits & 0x7FFFFFFFu;
    if (ab >= 0x7F800000u) return static_cast<uint8_t>(sign);  // sanitize NaN/Inf -> 0
    float a = __uint_as_float(ab);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a < 0.0009765625f) return static_cast<uint8_t>(sign);  // < 2^-10 -> 0
    int e_unb = 0;
    const float m_frac = frexpf(a, &e_unb);  // a = m_frac * 2^e_unb, m_frac in [0.5, 1)
    const int e = e_unb - 1 + 7;             // biased exponent (bias 7)
    if (e <= 0) {
        int m = __float2int_rn(ldexpf(a, 9));
        if (m < 0) m = 0;
        if (m > 7) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint32_t>(m));
    }
    int m = __float2int_rn((m_frac * 2.0f - 1.0f) * 8.0f);
    int ee = e;
    if (m >= 8) { m = 0; ++ee; }
    if (ee >= 15 && m >= 7) { ee = 15; m = 6; }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(ee) << 3) | static_cast<uint32_t>(m & 7));
}

/// Decision #3 / Task 18c: FP8 E4M3 packed [kv_lora + n_rot] + float[1] scale append kernel.
/// Uses integer bit-max NaN guard + 2^-14 scale floor (matching Wave-0 Patch 4 in kv_fp8_sm120.cuh).
__global__ void append_fp8_pair_k(unsigned char* d1_, const float* s1_, int kv_lora,
                                  float* d2_, const float* s2_, int n_rot, int n_tok,
                                  const int32_t* d_at_, int h_at,
                                  int ring_cap, int32_t* ring_pos_) {
    unsigned char* STRATA_PDL_RESTRICT d1 = d1_;
    const float* STRATA_PDL_RESTRICT s1 = s1_;
    float* STRATA_PDL_RESTRICT d2 = d2_;
    const float* STRATA_PDL_RESTRICT s2 = s2_;
    const int32_t* STRATA_PDL_RESTRICT d_at = d_at_;
    int32_t* STRATA_PDL_RESTRICT ring_pos = ring_pos_;
    pdl_trigger();
    pdl_wait();
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    const int dim = kv_lora + n_rot;
    const int lane = (int) (threadIdx.x & 31);
    const long long n_warps = (long long) gridDim.x * (blockDim.x / 32);
    for (long long t = (long long) blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
         t < (long long) n_tok; t += n_warps) {
        const float* lat = s1 + t * kv_lora;
        const float* pe = s2 + t * n_rot;
        uint32_t max_fin = 0u;
        for (int i = lane; i < dim; i += 32) {
            const float v = i < kv_lora ? lat[i] : pe[i - kv_lora];
            const uint32_t ab = __float_as_uint(v) & 0x7FFFFFFFu;
            if (ab < 0x7F800000u && ab > max_fin) max_fin = ab;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) max_fin = max(max_fin, __shfl_xor_sync(0xffffffffu, max_fin, o));
        const bool all_zero = (max_fin == 0u);
        uint32_t f = 127u;
        if (!all_zero) {
            const float amax = __uint_as_float(max_fin);
            const float scaled = amax * (1.0f / 448.0f);
            const uint32_t sb = __float_as_uint(scaled);
            f = (sb + 0x007FFFFFu) >> 23;
            // 2^-14 V-scale floor (Wave 0 Patch 4): keep tiny sink rows accurate in FP8 softmax!
            constexpr uint32_t kMinFloorExp = 127u - 14u;
            if (f < kMinFloorExp) f = kMinFloorExp;
            if (f > 253u) f = 253u;
        }
        const float scale = all_zero ? 1.0f : __uint_as_float(f << 23);
        const float inv = all_zero ? 0.0f : __uint_as_float((254u - f) << 23);
        const long long p = pos + t;
        const long long slot = ring_cap > 0 ? (p % ring_cap) : p;
        unsigned char* row = d1 + (std::size_t) slot * (std::size_t) dim;
        for (int i = lane; i < dim; i += 32) {
            const float v = i < kv_lora ? lat[i] : pe[i - kv_lora];
            const uint32_t ab = __float_as_uint(v) & 0x7FFFFFFFu;
            row[i] = ab < 0x7F800000u ? kv_fp8_e4m3_encode(v * inv) : 0u;
        }
        if (lane == 0) {
            d2[slot] = scale;
            if (ring_pos != nullptr) ring_pos[slot] = (int32_t) p;
        }
    }
}

/// Task 18c: Blackwell planar Q8_0 mirror append (`codes[slot][576]` + `scales[slot][18]`).
__global__ void append_sm120_planar_q8_k(std::int8_t* codes_, __half* scales_,
                                         const float* s1_, int kv_lora,
                                         const float* s2_, int n_rot, int n_tok,
                                         const int32_t* d_at_, int h_at, int ring_cap) {
    const long long pos = d_at_ != nullptr ? (long long) *d_at_ : (long long) h_at;
    const int dim = kv_lora + n_rot;
    const int groups = dim / 32;
    const int lane = (int) (threadIdx.x & 31);
    const long long total = (long long) groups * n_tok;
    const long long warps = (long long) gridDim.x * (blockDim.x / 32);
    for (long long w = (long long) blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32); w < total; w += warps) {
        const int t = (int) (w / groups);
        const int grp = (int) (w % groups);
        const int col = grp * 32 + lane;
        const float x = col < kv_lora ? s1_[(long long) t * kv_lora + col]
                                      : s2_[(long long) t * n_rot + (col - kv_lora)];
        float amax = fabsf(x);
#pragma unroll
        for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m, 32));
        const __half dh = __float2half_ru(amax * (1.0f / 127.0f));
        const float d = __half2float(dh);
        const int q = d > 0.f ? max(-127, min(127, __float2int_rn(x / d))) : 0;
        const long long p = pos + t;
        const long long slot = ring_cap > 0 ? (p % ring_cap) : p;
        codes_[(std::size_t) slot * (std::size_t) dim + col] = static_cast<std::int8_t>(q);
        if (lane == 0) scales_[(std::size_t) slot * (std::size_t) groups + grp] = dh;
    }
}

/// Mirror `n_tok` rows starting at `pos` from authoritative `src_*` to compact VRAM `res_*` when `p < res_cells`.
/// Single tiny device-side kernel (CUDA-graph-capturable for decode & verify!).
__global__ void mirror_resident_rows_k(const unsigned char* src_lat, const unsigned char* src_pe,
                                       unsigned char* dst_lat, unsigned char* dst_pe,
                                       std::size_t lat_rb, std::size_t pe_rb,
                                       const int32_t* d_at, int h_at, int n_tok, int res_cells) {
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    const int t = (int) blockIdx.x;
    if (t >= n_tok) return;
    const long long p = pos + t;
    if (p < 0 || p >= (long long) res_cells) return;
    const unsigned char* sl = src_lat + (std::size_t) p * lat_rb;
    unsigned char* dl = dst_lat + (std::size_t) p * lat_rb;
    for (std::size_t i = threadIdx.x; i < lat_rb; i += blockDim.x) dl[i] = sl[i];
    const unsigned char* sp = src_pe + (std::size_t) p * pe_rb;
    unsigned char* dp = dst_pe + (std::size_t) p * pe_rb;
    for (std::size_t i = threadIdx.x; i < pe_rb; i += blockDim.x) dp[i] = sp[i];
}

/// Copy `count` ring rows starting at logical position `start_pos` between ring and a linear buffer.
/// dir == 0: ring[(start_pos + t) % cap] -> linear[dst_off + t]
/// dir == 1: linear[dst_off + t] -> ring[(start_pos + t) % cap]
__global__ void ring_transfer_k(unsigned char* ring_lat, unsigned char* ring_pe, int32_t* ring_pos,
                                unsigned char* lin_lat, unsigned char* lin_pe, int32_t* lin_pos,
                                std::size_t lat_rb, std::size_t pe_rb,
                                int start_pos, int dst_off, int count, int ring_cap, int dir) {
    const int t = blockIdx.x;
    if (t >= count) return;
    const int p = start_pos + t;
    const int slot = p % ring_cap;
    const int lin = dst_off + t;
    unsigned char* rl = ring_lat + (std::size_t) slot * lat_rb;
    unsigned char* ll = lin_lat + (std::size_t) lin * lat_rb;
    for (std::size_t i = threadIdx.x; i < lat_rb; i += blockDim.x) {
        if (dir == 0) ll[i] = rl[i];
        else rl[i] = ll[i];
    }
    unsigned char* rp = ring_pe + (std::size_t) slot * pe_rb;
    unsigned char* lp = lin_pe + (std::size_t) lin * pe_rb;
    for (std::size_t i = threadIdx.x; i < pe_rb; i += blockDim.x) {
        if (dir == 0) lp[i] = rp[i];
        else rp[i] = lp[i];
    }
    if (threadIdx.x == 0) {
        if (dir == 0) {
            if (lin_pos != nullptr) lin_pos[lin] = ring_pos != nullptr ? ring_pos[slot] : p;
        } else {
            if (ring_pos != nullptr) ring_pos[slot] = lin_pos != nullptr ? lin_pos[lin] : p;
        }
    }
}

__global__ void iota_offset_k(int32_t* dst, int base, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = base + i;
}

}  // namespace

KvCache::~KvCache() {
    free_cache_buffers(*this);
}

std::size_t kv_cache_bytes(int n_blocks, int kv_lora, int n_rot, int max_tokens, int format) {
    if (n_blocks <= 0 || max_tokens <= 0) return 0;
    return (std::size_t) n_blocks * (std::size_t) max_tokens *
           (kv_cache_lat_row_bytes(kv_lora, format, n_rot) + kv_cache_pe_row_bytes(n_rot, format));
}

std::size_t kv_cache_bytes_swa(int n_blocks, int n_swa_blocks, int sliding_window, int kv_lora, int n_rot,
                               int max_tokens, int format) {
    if (n_blocks <= 0 || max_tokens <= 0) return 0;
    const int swa_cap = sliding_window > 0 ? sliding_window + KvCache::kSwaVerifyMargin : max_tokens;
    const int active_swa = (sliding_window > 0 && max_tokens > swa_cap) ? std::min(n_blocks, std::max(0, n_swa_blocks)) : 0;
    const int sparse = n_blocks - active_swa;
    const std::size_t row = kv_cache_lat_row_bytes(kv_lora, format, n_rot) + kv_cache_pe_row_bytes(n_rot, format);
    const std::size_t sparse_bytes = (std::size_t) sparse * (std::size_t) max_tokens * row;
    const std::size_t swa_bytes = (std::size_t) active_swa *
                                  ((std::size_t) swa_cap * (row + sizeof(int32_t)) +
                                   (std::size_t) KvCache::kSwaVerifyMargin * (row + sizeof(int32_t)));
    return sparse_bytes + swa_bytes;
}

bool kv_cache_parse_format(const char* name, int& out) {
    if (name == nullptr) return false;
    const std::string f(name);
    if (f == "q8_0" || f == "q8" || f == "Q8_0" || f == "Q8") { out = (int) kKvQ8; return true; }
    if (f == "q5_0" || f == "q5" || f == "Q5_0" || f == "Q5") { out = (int) kKvQ5; return true; }
    if (f == "q4_0" || f == "q4" || f == "Q4_0" || f == "Q4") { out = (int) kKvQ4; return true; }
    if (f == "nvfp4" || f == "NVFP4" || f == "fp4" || f == "FP4") { out = (int) kKvNvfp4; return true; }
    if (f == "fp8" || f == "FP8" || f == "e4m3" || f == "E4M3") { out = (int) kKvFp8; return true; }
    if (f == "f16" || f == "fp16" || f == "F16") { out = (int) kKvF16; return true; }
    if (f == "f32" || f == "fp32" || f == "F32") { out = (int) kKvF32; return true; }
    return false;
}

uint64_t kv_host_pin_ceiling_bytes() {
    uint64_t avail = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        avail = static_cast<uint64_t>(static_cast<double>(ms.ullAvailPhys) * 0.55);
    }
#else
    {
        std::ifstream mi("/proc/meminfo");
        std::string k, unit;
        uint64_t v = 0;
        while (mi >> k >> v >> unit) {
            if (k == "MemAvailable:") {
                avail = v * 1024ull;
                break;
            }
        }
    }
    auto read_u64 = [](const char* path, uint64_t& out) -> bool {
        std::ifstream f(path);
        std::string s;
        if (!(f >> s) || s == "max") return false;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out = static_cast<uint64_t>(v);
        return true;
    };
    uint64_t lim = 0, cur = 0;
    const bool cg_v2 = read_u64("/sys/fs/cgroup/memory.max", lim) && read_u64("/sys/fs/cgroup/memory.current", cur);
    const bool cg_v1 = !cg_v2 && read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes", lim) &&
                       read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes", cur);
    if ((cg_v2 || cg_v1) && lim > 0 && lim < (1ull << 60)) {
        uint64_t reclaimable = 0;
        std::ifstream st(cg_v2 ? "/sys/fs/cgroup/memory.stat" : "/sys/fs/cgroup/memory/memory.stat");
        std::string k;
        uint64_t v = 0;
        while (st >> k >> v) {
            if (cg_v2) {
                if (k == "inactive_file" || k == "file") reclaimable = std::max(reclaimable, v);
            } else {
                if (k == "total_cache" || k == "cache" || k == "total_inactive_file" || k == "inactive_file")
                    reclaimable = std::max(reclaimable, v);
            }
        }
        const uint64_t eff_used = cur > reclaimable ? cur - reclaimable : 0;
        const uint64_t cg_avail = lim > eff_used ? (lim - eff_used) : 0;
        if (avail == 0 || cg_avail < avail) avail = cg_avail;
    }
    avail = static_cast<uint64_t>(static_cast<double>(avail) * 0.75);
#endif
    return avail;
}

KvResidentDecision kv_resident_plan(double vram_total_gib, double vram_free_gib, int max_tokens,
                                    int n_sparse_blocks, int kv_lora, int n_rot, int format,
                                    bool integrated, int cli_kv_resident, bool elastic_requested) {
    constexpr int kMinResident = 4096;  // 2x sparse top-k=2048 window floor
    KvResidentDecision d;
    if (max_tokens <= 256 || n_sparse_blocks <= 0) return d;
    const uint64_t row_b = kv_cache_lat_row_bytes(kv_lora, format, n_rot) + kv_cache_pe_row_bytes(n_rot, format);
    d.full_host_bytes = static_cast<uint64_t>(n_sparse_blocks) * static_cast<uint64_t>(max_tokens) * row_b;
    const uint64_t pin_cap = kv_host_pin_ceiling_bytes();

    if (cli_kv_resident == 0) {
        d.reason = "disabled (--kv-resident 0)";
        return d;
    }
    if (cli_kv_resident > 0) {
        // Explicit `--kv-resident <cells>`: allow down to 256 for unit/parity tests, rounded to 64.
        const int cells = std::min(max_tokens, std::max(256, (cli_kv_resident + 63) & ~63));
        if (cells >= max_tokens) {
            d.reason = "resident >= ctx (using VRAM KV)";
            return d;
        }
        if (pin_cap > 0 && d.full_host_bytes > pin_cap) {
            d.reason = "host pin ceiling too tight";
            return d;
        }
        d.enabled = true;
        d.resident_cells = cells;
        d.vram_res_bytes = static_cast<uint64_t>(n_sparse_blocks) * static_cast<uint64_t>(cells) * row_b;
        d.reason = "explicit (--kv-resident)";
        return d;
    }
    // Auto OOTB mode: engage on tight discrete GPUs at >= 128K context when full sparse KV would eat
    // >= 18% of VRAM (or >= 1.25 GiB on <= 24.5 GiB cards) and host pinned RAM has >= 2 GiB headroom.
    if (integrated || elastic_requested) {
        d.reason = integrated ? "integrated/UMA" : "explicit --elastic";
        return d;
    }
    if (max_tokens < 131072 || vram_total_gib <= 0.0) return d;
    const double full_kv_gib = static_cast<double>(d.full_host_bytes) / 1073741824.0;
    const bool tight = (full_kv_gib >= 0.18 * vram_total_gib) ||
                       (vram_total_gib <= 24.5 && full_kv_gib >= 1.25) ||
                       (vram_free_gib > 0.0 && full_kv_gib + 11.0 > vram_free_gib);
    if (!tight) return d;
    if (pin_cap < d.full_host_bytes + (2ull << 30)) {
        d.reason = "auto skipped (host pin ceiling)";
        return d;
    }
    const int cells = (vram_total_gib <= 12.5) ? 8192 : std::max(kMinResident, 16384);
    if (cells >= max_tokens) return d;
    d.enabled = true;
    d.resident_cells = cells;
    d.vram_res_bytes = static_cast<uint64_t>(n_sparse_blocks) * static_cast<uint64_t>(cells) * row_b;
    d.reason = "auto (tight VRAM 128K-1M ctx)";
    return d;
}

int kv_cache_format_default() {
    static const int format = [] {
        if (const char* v = std::getenv("STRATA_HY4_FLASH_KV")) {
            int parsed = (int) kKvF16;
            if (kv_cache_parse_format(v, parsed)) return parsed;
            std::fprintf(stderr, "hy4_flash: STRATA_HY4_FLASH_KV=%s is not q8_0, q5_0, q4_0, nvfp4, f16 or f32; using f16\n", v);
            return (int) kKvF16;
        }
        const char* v = std::getenv("STRATA_HY4_FLASH_KV_F32");
        if (v != nullptr && std::atoi(v) != 0) return (int) kKvF32;
        return (int) kKvF16;
    }();
    return format;
}

bool kv_cache_elastic_default() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ELASTIC");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

bool kv_cache_ensure_mapped(KvCache& c, int needed_tokens, std::string& err) {
    if (!c.elastic || c.vmm == nullptr) return true;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    auto& st = *c.vmm;
    if (needed_tokens <= st.mapped_tokens) return true;
    if (needed_tokens > c.max_tokens) {
        err = "kv_cache_ensure_mapped: " + std::to_string(needed_tokens) + " exceeds max_tokens " +
              std::to_string(c.max_tokens);
        return false;
    }
    const auto& a = KvVmmApi::get();
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = st.dev_id;
    CUmemAccessDesc acc{};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    bool did_memset = false;
    auto grow = [&](std::vector<KvVmmBuf>& vec, std::size_t row_bytes) -> bool {
        const std::size_t need_bytes = (std::size_t) needed_tokens * row_bytes;
        const std::size_t need_chunks = (need_bytes + st.gran - 1) / st.gran;
        for (auto& b : vec) {
            if (b.base == 0) continue;   // SWA ring block backed by cudaMalloc
            while (b.mapped_chunks < need_chunks) {
                const std::size_t ci = b.mapped_chunks;
                if ((ci + 1) * st.gran > b.reserved) {
                    err = "kv_cache_ensure_mapped: exceeded VMM reservation";
                    return false;
                }
                CUmemGenericAllocationHandle h = 0;
                if (a.create(&h, st.gran, &prop, 0) != CUDA_SUCCESS) {
                    err = "kv_cache_ensure_mapped: cuMemCreate failed (out of VRAM)";
                    return false;
                }
                if (a.map(b.base + ci * st.gran, st.gran, 0, h, 0) != CUDA_SUCCESS) {
                    a.release(h);
                    err = "kv_cache_ensure_mapped: cuMemMap failed";
                    return false;
                }
                if (a.access(b.base + ci * st.gran, st.gran, &acc, 1) != CUDA_SUCCESS) {
                    a.unmap(b.base + ci * st.gran, st.gran);
                    a.release(h);
                    err = "kv_cache_ensure_mapped: cuMemSetAccess failed";
                    return false;
                }
                if (cudaMemset(reinterpret_cast<void*>(b.base + ci * st.gran), 0, st.gran) != cudaSuccess) {
                    (void) cudaGetLastError();
                    a.unmap(b.base + ci * st.gran, st.gran);
                    a.release(h);
                    err = "kv_cache_ensure_mapped: cudaMemset failed";
                    return false;
                }
                did_memset = true;
                b.handles.push_back(h);
                ++b.mapped_chunks;
            }
        }
        return true;
    };
    if (!grow(st.lat, st.lat_row_bytes) || !grow(st.pe, st.pe_row_bytes)) return false;
    // Complete stream-0 clears before any non-blocking compute stream appends into newly mapped chunks.
    if (did_memset && cudaStreamSynchronize(0) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "kv_cache_ensure_mapped: clear sync failed";
        return false;
    }
    st.mapped_tokens = needed_tokens;
#else
    (void) needed_tokens; (void) err;
#endif
    return true;
}

void kv_cache_shrink(KvCache& c, int keep_tokens) {
    if (!c.elastic || c.vmm == nullptr) return;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    auto& st = *c.vmm;
    if (keep_tokens < 1) keep_tokens = 1;
    if (keep_tokens >= st.mapped_tokens) return;
    const auto& a = KvVmmApi::get();
    if (!a.ok) return;
    cudaDeviceSynchronize();
    auto shrink_vec = [&](std::vector<KvVmmBuf>& vec, std::size_t row_bytes) {
        const std::size_t keep_bytes = (std::size_t) keep_tokens * row_bytes;
        const std::size_t keep_chunks = std::max<std::size_t>(1, (keep_bytes + st.gran - 1) / st.gran);
        for (auto& b : vec) {
            if (b.base == 0) continue;
            while (b.mapped_chunks > keep_chunks) {
                const std::size_t ci = b.mapped_chunks - 1;
                a.unmap(b.base + ci * st.gran, st.gran);
                if (ci < b.handles.size() && b.handles[ci] != 0) a.release(b.handles[ci]);
                b.handles.pop_back();
                --b.mapped_chunks;
            }
        }
    };
    shrink_vec(st.lat, st.lat_row_bytes);
    shrink_vec(st.pe, st.pe_row_bytes);
    st.mapped_tokens = keep_tokens;
#else
    (void) keep_tokens;
#endif
}

std::size_t kv_cache_mapped_bytes(const KvCache& c) {
    if (!c.elastic || c.vmm == nullptr)
        return kv_cache_bytes(c.n_blocks, c.kv_lora, c.n_rot, c.max_tokens, c.format);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    std::size_t total = 0;
    for (const auto& b : c.vmm->lat) total += b.mapped_chunks * c.vmm->gran;
    for (const auto& b : c.vmm->pe) total += b.mapped_chunks * c.vmm->gran;
    return total;
#else
    return 0;
#endif
}

bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, std::string& err) {
    return kv_cache_init(c, n_blocks, kv_lora, n_rot, max_tokens, kv_cache_format_default(), err,
                         kv_cache_elastic_default());
}

bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format,
                   std::string& err, bool elastic, int resident_cells) {
    const std::vector<uint8_t> no_swa((std::size_t) std::max(0, n_blocks), 0);
    return kv_cache_init_swa(c, n_blocks, kv_lora, n_rot, max_tokens, format, no_swa, 0, err, elastic, resident_cells);
}

bool kv_cache_init_swa(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format,
                       const std::vector<uint8_t>& sliding_mask, int sliding_window, std::string& err,
                       bool elastic, int resident_cells) {
    if (n_blocks <= 0 || kv_lora <= 0 || n_rot <= 0 || max_tokens <= 0) {
        err = "kv_cache_init: positive extents";
        return false;
    }
    free_cache_buffers(c);
    c.n_blocks = n_blocks;
    c.kv_lora = kv_lora;
    c.n_rot = n_rot;
    c.max_tokens = max_tokens;
    c.len = 0;
    c.format = format;
    c.q8 = format == kKvQ8;
    const bool is_quant = format == kKvQ8 || format == kKvQ5 || format == kKvQ4 || format == kKvNvfp4;
    if (is_quant && kv_lora % 32 != 0) {
        err = "kv_cache_init: quantized latent (" + std::string(kv_format_name(format)) +
              ") needs kv_lora divisible by 32, not " + std::to_string(kv_lora);
        return false;
    }
    if (format == kKvFp8 && ((kv_lora + n_rot) % 16 != 0)) {
        err = "kv_cache_init: FP8 KV needs (kv_lora + n_rot) divisible by 16";
        return false;
    }
    c.fp16 = format != kKvF32;
    const bool allow_ring = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_SWA_RING");
        return e == nullptr || std::atoi(e) != 0;
    }();
    const int ring_cap = (allow_ring && sliding_window > 0 && max_tokens > sliding_window + KvCache::kSwaVerifyMargin)
                             ? (sliding_window + KvCache::kSwaVerifyMargin)
                             : 0;
    c.swa_window = ring_cap > 0 ? sliding_window : 0;

    c.kv_cmpr.assign((std::size_t) n_blocks, nullptr);
    c.k_pe.assign((std::size_t) n_blocks, nullptr);
    c.block_cap.assign((std::size_t) n_blocks, max_tokens);
    c.is_ring.assign((std::size_t) n_blocks, 0);
    c.ring_kv_pos.assign((std::size_t) n_blocks, nullptr);
    c.rb_lat.assign((std::size_t) n_blocks, nullptr);
    c.rb_pe.assign((std::size_t) n_blocks, nullptr);
    c.rb_pos.assign((std::size_t) n_blocks, nullptr);

    const std::size_t lat_rb = kv_cache_lat_row_bytes(kv_lora, format, n_rot);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(n_rot, format);
    int n_swa = 0;
    for (int b = 0; b < n_blocks; ++b) {
        const bool ring = ring_cap > 0 && (std::size_t) b < sliding_mask.size() && sliding_mask[(std::size_t) b] != 0;
        c.block_cap[(std::size_t) b] = ring ? ring_cap : max_tokens;
        c.is_ring[(std::size_t) b] = ring ? 1 : 0;
        if (ring) ++n_swa;
    }

    // --kv-resident <cells>: sparse blocks live in pinned device-mapped host RAM with a hot VRAM resident window
    // of `resident_cells` cells (100% bit-exact with full-VRAM KV, works seamlessly alongside SWA rings).
    const bool want_resident_stream = (resident_cells > 0 && resident_cells < max_tokens && n_swa < n_blocks);
    if (want_resident_stream) {
        c.host_kv_cmpr.assign((std::size_t) n_blocks, nullptr);
        c.host_k_pe.assign((std::size_t) n_blocks, nullptr);
        c.res_kv_cmpr.assign((std::size_t) n_blocks, nullptr);
        c.res_k_pe.assign((std::size_t) n_blocks, nullptr);
        bool ok = true;
        const unsigned hflags = cudaHostAllocMapped | cudaHostAllocPortable;
        for (int b = 0; b < n_blocks && ok; ++b) {
            if (c.is_ring[(std::size_t) b]) continue;
            const std::size_t full_lat = lat_rb * (std::size_t) max_tokens;
            const std::size_t full_pe = pe_rb * (std::size_t) max_tokens;
            const std::size_t res_lat = lat_rb * (std::size_t) resident_cells;
            const std::size_t res_pe = pe_rb * (std::size_t) resident_cells;
            if (cudaHostAlloc(&c.host_kv_cmpr[(std::size_t) b], full_lat, hflags) != cudaSuccess ||
                cudaHostAlloc(&c.host_k_pe[(std::size_t) b], full_pe, hflags) != cudaSuccess ||
                cudaHostGetDevicePointer(&c.kv_cmpr[(std::size_t) b], c.host_kv_cmpr[(std::size_t) b], 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&c.k_pe[(std::size_t) b], c.host_k_pe[(std::size_t) b], 0) != cudaSuccess ||
                cudaMalloc(&c.res_kv_cmpr[(std::size_t) b], res_lat) != cudaSuccess ||
                cudaMalloc(&c.res_k_pe[(std::size_t) b], res_pe) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
                break;
            }
            std::memset(c.host_kv_cmpr[(std::size_t) b], 0, full_lat);
            std::memset(c.host_k_pe[(std::size_t) b], 0, full_pe);
            cudaMemset(c.res_kv_cmpr[(std::size_t) b], 0, res_lat);
            cudaMemset(c.res_k_pe[(std::size_t) b], 0, res_pe);
        }
        if (ok) {
            c.resident_streaming = true;
            c.resident_cells = resident_cells;
            elastic = false;  // host-pinned streaming supersedes VMM on sparse blocks
            const double host_mib = double(n_blocks - n_swa) * double(max_tokens) * double(lat_rb + pe_rb) / 1048576.0;
            const double vram_mib = double(n_blocks - n_swa) * double(resident_cells) * double(lat_rb + pe_rb) / 1048576.0;
            std::fprintf(stderr,
                         "HY4_FLASH_KV_RESIDENT enabled: %s, %d sparse blocks x %d max_pos in pinned host RAM (%.1f MiB) "
                         "+ %d-cell VRAM hot window (%.1f MiB VRAM)\n",
                         kv_format_name(format), n_blocks - n_swa, max_tokens, host_mib, resident_cells, vram_mib);
        } else {
            for (void* p : c.host_kv_cmpr) if (p) cudaFreeHost(p);
            for (void* p : c.host_k_pe) if (p) cudaFreeHost(p);
            for (void* p : c.res_kv_cmpr) if (p) cudaFree(p);
            for (void* p : c.res_k_pe) if (p) cudaFree(p);
            c.host_kv_cmpr.clear(); c.host_k_pe.clear();
            c.res_kv_cmpr.clear(); c.res_k_pe.clear();
            for (int b = 0; b < n_blocks; ++b) {
                if (!c.is_ring[(std::size_t) b]) { c.kv_cmpr[(std::size_t) b] = nullptr; c.k_pe[(std::size_t) b] = nullptr; }
            }
            std::fprintf(stderr, "hy4_flash: --kv-resident allocation failed, falling back to VRAM KV\n");
        }
    }

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (elastic && n_swa < n_blocks) {
        const auto& a = KvVmmApi::get();
        int dev_id = 0;
        cudaGetDevice(&dev_id);
        int vmm_ok = 0;
        std::size_t gran = 0;
        if (a.ok && a.dev_attr(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) dev_id) == CUDA_SUCCESS && vmm_ok) {
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_id;
            if (a.get_gran(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) gran = 0;
        }
        if (gran > 0) {
            auto* st = new KvCache::VmmState();
            st->dev_id = dev_id;
            st->gran = gran;
            st->lat_row_bytes = lat_rb;
            st->pe_row_bytes = pe_rb;
            st->lat.resize((std::size_t) n_blocks);
            st->pe.resize((std::size_t) n_blocks);
            const std::size_t lat_res = ((lat_rb * (std::size_t) max_tokens + gran - 1) / gran) * gran;
            const std::size_t pe_res = ((pe_rb * (std::size_t) max_tokens + gran - 1) / gran) * gran;
            bool ok = true;
            for (int b = 0; b < n_blocks && ok; ++b) {
                if (c.is_ring[(std::size_t) b]) continue;
                CUdeviceptr pl = 0, pp = 0;
                if (a.reserve(&pl, lat_res, gran, 0, 0) != CUDA_SUCCESS ||
                    a.reserve(&pp, pe_res, gran, 0, 0) != CUDA_SUCCESS) {
                    if (pl != 0) a.free_va(pl, lat_res);
                    if (pp != 0) a.free_va(pp, pe_res);
                    ok = false;
                    break;
                }
                st->lat[(std::size_t) b].base = pl;
                st->lat[(std::size_t) b].reserved = lat_res;
                st->pe[(std::size_t) b].base = pp;
                st->pe[(std::size_t) b].reserved = pe_res;
                c.kv_cmpr[(std::size_t) b] = reinterpret_cast<void*>(pl);
                c.k_pe[(std::size_t) b] = reinterpret_cast<void*>(pp);
            }
            if (ok) {
                c.vmm = st;
                c.elastic = true;
                const int initial_tok = max_tokens < 256 ? max_tokens : 256;
                if (!kv_cache_ensure_mapped(c, initial_tok, err)) {
                    free_cache_buffers(c);
                    return false;
                }
                std::fprintf(stderr,
                             "HY4_FLASH_KV_ELASTIC enabled: %s, %d VMM blocks x %d max_pos (gran %zu MiB, initial mapped %.1f MiB / %.1f MiB virtual)\n",
                             kv_format_name(format), n_blocks - n_swa, max_tokens, gran >> 20,
                             double(kv_cache_mapped_bytes(c)) / (1024.0 * 1024.0),
                             double(kv_cache_bytes(n_blocks - n_swa, kv_lora, n_rot, max_tokens, format)) / (1024.0 * 1024.0));
            } else {
                delete st;
                for (int b = 0; b < n_blocks; ++b) {
                    if (!c.is_ring[(std::size_t) b]) {
                        c.kv_cmpr[(std::size_t) b] = nullptr;
                        c.k_pe[(std::size_t) b] = nullptr;
                    }
                }
                std::fprintf(stderr, "hy4_flash: --elastic VMM reservation failed, falling back to cudaMalloc\n");
            }
        } else {
            std::fprintf(stderr, "hy4_flash: --elastic requested but CUDA VMM is unavailable on this device; using cudaMalloc\n");
        }
    }
#else
    (void) elastic;
#endif

    for (int b = 0; b < n_blocks; ++b) {
        const bool ring = c.is_ring[(std::size_t) b] != 0;
        const int cap = c.block_cap[(std::size_t) b];
        const std::size_t lat = lat_rb * (std::size_t) cap;
        const std::size_t pe = pe_rb * (std::size_t) cap;
        if (ring || (!c.elastic && !c.resident_streaming)) {
            if (cudaMalloc(&c.kv_cmpr[(std::size_t) b], lat) != cudaSuccess ||
                cudaMalloc(&c.k_pe[(std::size_t) b], pe) != cudaSuccess) {
                err = "kv_cache_init: no room for " +
                      std::to_string(kv_cache_bytes_swa(n_blocks, n_swa, sliding_window, kv_lora, n_rot, max_tokens, format) >> 20) +
                      " MiB of cache";
                free_cache_buffers(c);
                return false;
            }
            cudaMemset(c.kv_cmpr[(std::size_t) b], 0, lat);
            cudaMemset(c.k_pe[(std::size_t) b], 0, pe);
        }
        if (ring) {
            if (cudaMalloc(&c.ring_kv_pos[(std::size_t) b], (std::size_t) cap * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&c.rb_lat[(std::size_t) b], (std::size_t) KvCache::kSwaVerifyMargin * lat_rb) != cudaSuccess ||
                cudaMalloc(&c.rb_pe[(std::size_t) b], (std::size_t) KvCache::kSwaVerifyMargin * pe_rb) != cudaSuccess ||
                cudaMalloc(&c.rb_pos[(std::size_t) b], (std::size_t) KvCache::kSwaVerifyMargin * sizeof(int32_t)) != cudaSuccess) {
                err = "kv_cache_init: failed to allocate SWA ring metadata/rollback journal";
                free_cache_buffers(c);
                return false;
            }
            fill_i32_k<<<(cap + 255) / 256, 256>>>(c.ring_kv_pos[(std::size_t) b], cap, KvCache::kInvalidPos);
        }
    }
    if (cudaStreamSynchronize(0) != cudaSuccess) {
        err = "kv_cache_init: clear sync failed";
        free_cache_buffers(c);
        return false;
    }
    // Task 18c: optional planar Q8_0 mirror on Blackwell (STRATA_HY4_FLASH_SM120_KV_Q8=1) for kv_fp16_q8_sm120.cuh.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (format == kKvQ8 && kv_lora == 512 && n_rot == 64 && !c.resident_streaming) {
        const char* pq_env = std::getenv("STRATA_HY4_FLASH_SM120_KV_Q8");
        int dev = 0, maj = 0;
        if (pq_env && std::atoi(pq_env) != 0 && cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 12) {
            c.sm120_q8_codes.assign((std::size_t) n_blocks, nullptr);
            c.sm120_q8_scales.assign((std::size_t) n_blocks, nullptr);
            bool pq_ok = true;
            for (int b = 0; b < n_blocks && pq_ok; ++b) {
                const int cap = c.block_cap[(std::size_t) b];
                if (cudaMalloc(&c.sm120_q8_codes[(std::size_t) b], (std::size_t) cap * 576u) != cudaSuccess ||
                    cudaMalloc(&c.sm120_q8_scales[(std::size_t) b], (std::size_t) cap * 18u * sizeof(__half)) != cudaSuccess) {
                    (void) cudaGetLastError();
                    pq_ok = false;
                } else {
                    if (cudaMemset(c.sm120_q8_codes[(std::size_t) b], 0, (std::size_t) cap * 576u) != cudaSuccess ||
                        cudaMemset(c.sm120_q8_scales[(std::size_t) b], 0, (std::size_t) cap * 18u * sizeof(__half)) != cudaSuccess) {
                        (void) cudaGetLastError();
                        pq_ok = false;
                    }
                }
            }
            if (pq_ok && cudaStreamSynchronize(0) != cudaSuccess) {
                (void) cudaGetLastError();
                pq_ok = false;
            }
            if (pq_ok) {
                c.sm120_planar_q8 = true;
                std::fprintf(stderr, "HY4_FLASH_SM120_KV_Q8 planar mirror enabled (%d blocks)\n", n_blocks);
            } else {
                for (void* p : c.sm120_q8_codes) if (p) cudaFree(p);
                for (void* p : c.sm120_q8_scales) if (p) cudaFree(p);
                c.sm120_q8_codes.clear();
                c.sm120_q8_scales.clear();
            }
        }
    }
#endif
    if (c.q8) std::fprintf(stderr, "HY4_FLASH_KV_Q8 enabled: %d blocks x %d positions\n", n_blocks, max_tokens);
    else if (format == kKvQ5 || format == kKvQ4 || format == kKvNvfp4 || format == kKvFp8)
        std::fprintf(stderr, "HY4_FLASH_KV_%s enabled: %d blocks x %d positions\n", kv_format_name(format), n_blocks, max_tokens);
    if (n_swa > 0) {
        const std::size_t full_b = kv_cache_bytes(n_blocks, kv_lora, n_rot, max_tokens, format);
        const std::size_t ring_b = kv_cache_bytes_swa(n_blocks, n_swa, sliding_window, kv_lora, n_rot, max_tokens, format);
        std::fprintf(stderr,
                     "HY4_FLASH_SWA_RING enabled: %d SWA blocks x %d ring (%d window + %d margin), %d sparse x %d "
                     "(%.1f MiB vs %.1f MiB linear, saved %.1f MiB)\n",
                     n_swa, ring_cap, sliding_window, KvCache::kSwaVerifyMargin, n_blocks - n_swa, max_tokens,
                     (double) ring_b / (1024.0 * 1024.0), (double) full_b / (1024.0 * 1024.0),
                     (double) (full_b - ring_b) / (1024.0 * 1024.0));
    }
    return true;
}

bool kv_cache_reset(KvCache& c, void* stream) {
    c.len = 0;
    c.rb_base = -1;
    c.rb_count = 0;
    const auto st = static_cast<cudaStream_t>(stream);
    for (int b = 0; b < c.n_blocks; ++b) {
        if (!c.block_is_ring(b)) continue;
        const int cap = c.block_cap[(std::size_t) b];
        fill_i32_k<<<(cap + 255) / 256, 256, 0, st>>>(c.ring_kv_pos[(std::size_t) b], cap, KvCache::kInvalidPos);
    }
    if (c.elastic) kv_cache_shrink(c, 256);
    return cudaGetLastError() == cudaSuccess;
}

bool kv_cache_swa_truncate(KvCache& c, int keep_len, void* stream) {
    c.rb_base = -1;
    c.rb_count = 0;
    if (!c.has_rings()) return true;
    const auto st = static_cast<cudaStream_t>(stream);
    for (int b = 0; b < c.n_blocks; ++b) {
        if (!c.block_is_ring(b)) continue;
        const int cap = c.block_cap[(std::size_t) b];
        truncate_ring_pos_k<<<(cap + 255) / 256, 256, 0, st>>>(
            c.ring_kv_pos[(std::size_t) b], cap, keep_len, KvCache::kInvalidPos);
    }
    return cudaGetLastError() == cudaSuccess;
}

constexpr int kMaxSwaBatchRings = 32;
struct SwaRingBatch {
    unsigned char* lat[kMaxSwaBatchRings];
    unsigned char* pe[kMaxSwaBatchRings];
    int32_t* pos[kMaxSwaBatchRings];
    unsigned char* rb_lat[kMaxSwaBatchRings];
    unsigned char* rb_pe[kMaxSwaBatchRings];
    int32_t* rb_pos[kMaxSwaBatchRings];
    int cap[kMaxSwaBatchRings];
    int n_rings;
};

__global__ void __launch_bounds__(256) ring_transfer_batch_k(
    SwaRingBatch b, std::size_t lat_rb, std::size_t pe_rb,
    int start_pos, int lin_off, int count, int dir) {
    const int i = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (i >= count || r >= b.n_rings) return;
    const int cap = b.cap[r];
    const int pos = start_pos + i;
    const int slot = pos % cap;
    const std::size_t ring_lat_off = static_cast<std::size_t>(slot) * lat_rb;
    const std::size_t ring_pe_off  = static_cast<std::size_t>(slot) * pe_rb;
    const std::size_t lin_lat_off  = static_cast<std::size_t>(lin_off + i) * lat_rb;
    const std::size_t lin_pe_off   = static_cast<std::size_t>(lin_off + i) * pe_rb;
    if (dir == 0) {
        for (std::size_t k = threadIdx.x; k < lat_rb; k += blockDim.x)
            b.rb_lat[r][lin_lat_off + k] = b.lat[r][ring_lat_off + k];
        for (std::size_t k = threadIdx.x; k < pe_rb; k += blockDim.x)
            b.rb_pe[r][lin_pe_off + k] = b.pe[r][ring_pe_off + k];
        if (threadIdx.x == 0) b.rb_pos[r][lin_off + i] = b.pos[r][slot];
    } else {
        for (std::size_t k = threadIdx.x; k < lat_rb; k += blockDim.x)
            b.lat[r][ring_lat_off + k] = b.rb_lat[r][lin_lat_off + k];
        for (std::size_t k = threadIdx.x; k < pe_rb; k += blockDim.x)
            b.pe[r][ring_pe_off + k] = b.rb_pe[r][lin_pe_off + k];
        if (threadIdx.x == 0) b.pos[r][slot] = b.rb_pos[r][lin_off + i];
    }
}

bool kv_cache_swa_snapshot(KvCache& c, int base, int count, void* stream) {
    if (!c.has_rings() || count <= 0) {
        c.rb_base = -1;
        c.rb_count = 0;
        return true;
    }
    if (count > KvCache::kSwaVerifyMargin) return false;
    const int format = kv_format(c);
    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, format, c.n_rot);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, format);
    const auto st = static_cast<cudaStream_t>(stream);
    SwaRingBatch batch{};
    for (int b = 0; b < c.n_blocks; ++b) {
        if (!c.block_is_ring(b)) continue;
        if (batch.n_rings < kMaxSwaBatchRings) {
            const int r = batch.n_rings++;
            batch.lat[r] = static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) b]);
            batch.pe[r] = static_cast<unsigned char*>(c.k_pe[(std::size_t) b]);
            batch.pos[r] = c.ring_kv_pos[(std::size_t) b];
            batch.rb_lat[r] = static_cast<unsigned char*>(c.rb_lat[(std::size_t) b]);
            batch.rb_pe[r] = static_cast<unsigned char*>(c.rb_pe[(std::size_t) b]);
            batch.rb_pos[r] = c.rb_pos[(std::size_t) b];
            batch.cap[r] = c.block_cap[(std::size_t) b];
        } else {
            ring_transfer_k<<<count, 256, 0, st>>>(
                static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) b]),
                static_cast<unsigned char*>(c.k_pe[(std::size_t) b]),
                c.ring_kv_pos[(std::size_t) b],
                static_cast<unsigned char*>(c.rb_lat[(std::size_t) b]),
                static_cast<unsigned char*>(c.rb_pe[(std::size_t) b]),
                c.rb_pos[(std::size_t) b],
                lat_rb, pe_rb, base, 0, count, c.block_cap[(std::size_t) b], 0);
        }
    }
    if (batch.n_rings > 0) {
        ring_transfer_batch_k<<<dim3((unsigned) count, (unsigned) batch.n_rings), 256, 0, st>>>(
            batch, lat_rb, pe_rb, base, 0, count, 0);
    }
    c.rb_base = base;
    c.rb_count = count;
    return cudaGetLastError() == cudaSuccess;
}

bool kv_cache_swa_rollback(KvCache& c, int keep_len, void* stream) {
    if (!c.has_rings() || c.rb_base < 0 || c.rb_count <= 0) return true;
    const int end = c.rb_base + c.rb_count;
    if (keep_len >= end) {
        c.rb_base = -1;
        c.rb_count = 0;
        return true;
    }
    if (keep_len < c.rb_base) return false;
    const int start_pos = keep_len;
    const int off = keep_len - c.rb_base;
    const int count = end - keep_len;
    const int format = kv_format(c);
    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, format, c.n_rot);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, format);
    const auto st = static_cast<cudaStream_t>(stream);
    SwaRingBatch batch{};
    for (int b = 0; b < c.n_blocks; ++b) {
        if (!c.block_is_ring(b)) continue;
        if (batch.n_rings < kMaxSwaBatchRings) {
            const int r = batch.n_rings++;
            batch.lat[r] = static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) b]);
            batch.pe[r] = static_cast<unsigned char*>(c.k_pe[(std::size_t) b]);
            batch.pos[r] = c.ring_kv_pos[(std::size_t) b];
            batch.rb_lat[r] = static_cast<unsigned char*>(c.rb_lat[(std::size_t) b]);
            batch.rb_pe[r] = static_cast<unsigned char*>(c.rb_pe[(std::size_t) b]);
            batch.rb_pos[r] = c.rb_pos[(std::size_t) b];
            batch.cap[r] = c.block_cap[(std::size_t) b];
        } else {
            ring_transfer_k<<<count, 256, 0, st>>>(
                static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) b]),
                static_cast<unsigned char*>(c.k_pe[(std::size_t) b]),
                c.ring_kv_pos[(std::size_t) b],
                static_cast<unsigned char*>(c.rb_lat[(std::size_t) b]),
                static_cast<unsigned char*>(c.rb_pe[(std::size_t) b]),
                c.rb_pos[(std::size_t) b],
                lat_rb, pe_rb, start_pos, off, count, c.block_cap[(std::size_t) b], 1);
        }
    }
    if (batch.n_rings > 0) {
        ring_transfer_batch_k<<<dim3((unsigned) count, (unsigned) batch.n_rings), 256, 0, st>>>(
            batch, lat_rb, pe_rb, start_pos, off, count, 1);
    }
    c.rb_base = -1;
    c.rb_count = 0;
    return cudaGetLastError() == cudaSuccess;
}

bool kv_cache_swa_stage_prefill(KvCache& c, int block, int base_pos, const float* kv_cmpr, const float* k_pe,
                                int n_tok, int& out_n_kv, std::string& err, void* stream) {
    if (!c.block_is_ring(block)) {
        err = "kv_cache_swa_stage_prefill: block is not a ring";
        return false;
    }
    const int prev = std::min(base_pos, std::max(0, c.swa_window - 1));
    const int total = prev + n_tok;
    const int format = kv_format(c);
    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, format, c.n_rot);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, format);
    if (total > c.stage_cap) {
        if (c.stage_lat) cudaFree(c.stage_lat);
        if (c.stage_pe) cudaFree(c.stage_pe);
        if (c.stage_pos) cudaFree(c.stage_pos);
        c.stage_lat = nullptr;
        c.stage_pe = nullptr;
        c.stage_pos = nullptr;
        c.stage_cap = 0;
        const int cap = std::max(total, c.swa_window + 1024);
        if (cudaMalloc(&c.stage_lat, (std::size_t) cap * lat_rb) != cudaSuccess ||
            cudaMalloc(&c.stage_pe, (std::size_t) cap * pe_rb) != cudaSuccess ||
            cudaMalloc(&c.stage_pos, (std::size_t) cap * sizeof(int32_t)) != cudaSuccess) {
            err = "kv_cache_swa_stage_prefill: out of device memory for prompt-tile staging";
            return false;
        }
        c.stage_cap = cap;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    if (prev > 0) {
        ring_transfer_k<<<prev, 256, 0, st>>>(
            static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]),
            static_cast<unsigned char*>(c.k_pe[(std::size_t) block]),
            c.ring_kv_pos[(std::size_t) block],
            static_cast<unsigned char*>(c.stage_lat),
            static_cast<unsigned char*>(c.stage_pe),
            c.stage_pos,
            lat_rb, pe_rb, base_pos - prev, 0, prev, c.block_cap[(std::size_t) block], 0);
    }
    const int threads = 256;
    const auto blocks = [&](long long n) {
        long long b = (n + threads - 1) / threads;
        return (unsigned) (b < 1 ? 1 : (b > 65535 ? 65535 : b));
    };
    const long long both = (long long) (c.kv_lora + c.n_rot) * n_tok;
    const long long q_warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;
    if (c.format == kKvQ8) {
        append_q8_pair_k<<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.stage_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.stage_pe), k_pe, c.n_rot, n_tok, nullptr, prev, 0, nullptr);
    } else if (c.format == kKvQ5) {
        append_quant_pair_k<kKvQ5><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.stage_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.stage_pe), k_pe, c.n_rot, n_tok, nullptr, prev, 0, nullptr);
    } else if (c.format == kKvQ4) {
        append_quant_pair_k<kKvQ4><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.stage_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.stage_pe), k_pe, c.n_rot, n_tok, nullptr, prev, 0, nullptr);
    } else if (c.format == kKvNvfp4) {
        append_quant_pair_k<kKvNvfp4><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.stage_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.stage_pe), k_pe, c.n_rot, n_tok, nullptr, prev, 0, nullptr);
    } else if (c.format == kKvFp8) {
        append_fp8_pair_k<<<blocks((long long) n_tok * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.stage_lat), kv_cmpr, c.kv_lora,
            static_cast<float*>(c.stage_pe), k_pe, c.n_rot, n_tok, nullptr, prev, 0, nullptr);
    } else if (c.fp16) {
        append_pair_k<__half><<<blocks(both), threads, 0, st>>>(
            static_cast<__half*>(c.stage_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.stage_pe), k_pe, c.n_rot, n_tok, nullptr, prev, 0, nullptr);
    } else {
        append_pair_k<float><<<blocks(both), threads, 0, st>>>(
            static_cast<float*>(c.stage_lat), kv_cmpr, c.kv_lora,
            static_cast<float*>(c.stage_pe), k_pe, c.n_rot, n_tok, nullptr, prev, 0, nullptr);
    }
    iota_offset_k<<<(n_tok + 255) / 256, 256, 0, st>>>(c.stage_pos + prev, base_pos, n_tok);
    out_n_kv = total;
    if (cudaGetLastError() != cudaSuccess) {
        err = "kv_cache_swa_stage_prefill: staging failed";
        return false;
    }
    return true;
}

bool kv_cache_swa_commit_prefill(KvCache& c, int block, int base_pos, int n_tok, std::string& err, void* stream) {
    if (!c.block_is_ring(block)) return true;
    const int prev = std::min(base_pos, std::max(0, c.swa_window - 1));
    const int total = prev + n_tok;
    const int cap = c.block_cap[(std::size_t) block];
    const int keep = std::min(cap, total);
    const int lin_off = total - keep;
    const int start_pos = base_pos + n_tok - keep;
    const int format = kv_format(c);
    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, format, c.n_rot);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, format);
    const auto st = static_cast<cudaStream_t>(stream);
    ring_transfer_k<<<keep, 256, 0, st>>>(
        static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]),
        static_cast<unsigned char*>(c.k_pe[(std::size_t) block]),
        c.ring_kv_pos[(std::size_t) block],
        static_cast<unsigned char*>(c.stage_lat),
        static_cast<unsigned char*>(c.stage_pe),
        c.stage_pos,
        lat_rb, pe_rb, start_pos, lin_off, keep, cap, 1);
    if (cudaGetLastError() != cudaSuccess) {
        err = "kv_cache_swa_commit_prefill: commit failed";
        return false;
    }
    return true;
}

bool kv_cache_append_dev(KvCache& c, int block, const int32_t* d_at, const float* kv_cmpr,
                         const float* k_pe, int n_tok, std::string& err, void* stream) {
    if (block < 0 || block >= c.n_blocks) {
        err = "kv_cache_append_dev: block " + std::to_string(block) + " of " + std::to_string(c.n_blocks);
        return false;
    }
    const int threads = 256;
    const auto blocks = [&](long long n) {
        long long b = (n + threads - 1) / threads;
        return (unsigned) (b < 1 ? 1 : (b > 65535 ? 65535 : b));
    };
    const auto st = static_cast<cudaStream_t>(stream);
    const long long both = (long long) (c.kv_lora + c.n_rot) * n_tok;
    const int ring_cap = c.block_is_ring(block) ? c.block_cap[(std::size_t) block] : 0;
    int32_t* ring_pos = ring_cap > 0 ? c.ring_kv_pos[(std::size_t) block] : nullptr;
    const long long q_warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;
    if (c.format == kKvQ8) {
        launch_pdl(append_q8_pair_k, blocks(q_warps * 32), threads, 0, st,
                   static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0,
                   ring_cap, ring_pos);
        if (c.sm120_planar_q8 && static_cast<std::size_t>(block) < c.sm120_q8_codes.size() && c.sm120_q8_codes[(std::size_t) block]) {
            const long long pq_w = (long long) ((c.kv_lora + c.n_rot) / 32) * n_tok;
            append_sm120_planar_q8_k<<<blocks(pq_w * 32), threads, 0, st>>>(
                static_cast<std::int8_t*>(c.sm120_q8_codes[(std::size_t) block]),
                static_cast<__half*>(c.sm120_q8_scales[(std::size_t) block]),
                kv_cmpr, c.kv_lora, k_pe, c.n_rot, n_tok, d_at, 0, ring_cap);
        }
    } else if (c.format == kKvQ5) {
        launch_pdl(append_quant_pair_k<kKvQ5>, blocks(q_warps * 32), threads, 0, st,
                   static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0,
                   ring_cap, ring_pos);
    } else if (c.format == kKvQ4) {
        launch_pdl(append_quant_pair_k<kKvQ4>, blocks(q_warps * 32), threads, 0, st,
                   static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0,
                   ring_cap, ring_pos);
    } else if (c.format == kKvNvfp4) {
        launch_pdl(append_quant_pair_k<kKvNvfp4>, blocks(q_warps * 32), threads, 0, st,
                   static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0,
                   ring_cap, ring_pos);
    } else if (c.format == kKvFp8) {
        launch_pdl(append_fp8_pair_k, blocks((long long) n_tok * 32), threads, 0, st,
                   static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<float*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0,
                   ring_cap, ring_pos);
    } else if (c.fp16) {
        launch_pdl(append_pair_k<__half>, blocks(both), threads, 0, st,
                   static_cast<__half*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0,
                   ring_cap, ring_pos);
    } else {
        launch_pdl(append_pair_k<float>, blocks(both), threads, 0, st,
                   static_cast<float*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<float*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0,
                   ring_cap, ring_pos);
    }
    if (c.resident_streaming && ring_cap == 0 && static_cast<std::size_t>(block) < c.res_kv_cmpr.size() &&
        c.res_kv_cmpr[(std::size_t) block] != nullptr && n_tok > 0) {
        const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, c.format, c.n_rot);
        const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, c.format);
        mirror_resident_rows_k<<<(unsigned) n_tok, 256, 0, st>>>(
            static_cast<const unsigned char*>(c.kv_cmpr[(std::size_t) block]),
            static_cast<const unsigned char*>(c.k_pe[(std::size_t) block]),
            static_cast<unsigned char*>(c.res_kv_cmpr[(std::size_t) block]),
            static_cast<unsigned char*>(c.res_k_pe[(std::size_t) block]),
            lat_rb, pe_rb, d_at, 0, n_tok, c.resident_cells);
    }
    if (cudaGetLastError() != cudaSuccess) {
        err = "kv_cache_append_dev: the copy failed at block " + std::to_string(block);
        return false;
    }
    return true;
}

bool kv_cache_append(KvCache& c, int block, int at, const float* kv_cmpr, const float* k_pe, int n_tok,
                     std::string& err, void* stream) {
    if (block < 0 || block >= c.n_blocks) {
        err = "kv_cache_append: block " + std::to_string(block) + " of " + std::to_string(c.n_blocks);
        return false;
    }
    if (at < 0 || n_tok < 0 || at + n_tok > c.max_tokens) {
        err = "kv_cache_append: " + std::to_string(at) + " + " + std::to_string(n_tok) + " exceeds the " +
              std::to_string(c.max_tokens) + " positions reserved";
        return false;
    }
    const int threads = 256;
    const auto blocks = [&](long long n) {
        long long b = (n + threads - 1) / threads;
        return (unsigned) (b < 1 ? 1 : (b > 65535 ? 65535 : b));
    };
    const auto st = static_cast<cudaStream_t>(stream);
    const long long both = (long long) (c.kv_lora + c.n_rot) * n_tok;
    const int ring_cap = c.block_is_ring(block) ? c.block_cap[(std::size_t) block] : 0;
    int32_t* ring_pos = ring_cap > 0 ? c.ring_kv_pos[(std::size_t) block] : nullptr;
    const long long q_warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;

    // --kv-resident bulk prompt DMA unstage (T > 1): write to compact one-layer VRAM stage first,
    // then flush to authoritative pinned host RAM via one stream-ordered D2H DMA + D2D mirror to res_*.
    const bool use_bulk_stage = c.resident_streaming && ring_cap == 0 && n_tok > 1 &&
                                static_cast<std::size_t>(block) < c.host_kv_cmpr.size() &&
                                c.host_kv_cmpr[(std::size_t) block] != nullptr;
    void* dst_lat = c.kv_cmpr[(std::size_t) block];
    void* dst_pe = c.k_pe[(std::size_t) block];
    int write_at = at;
    if (use_bulk_stage) {
        const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, c.format, c.n_rot);
        const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, c.format);
        if (n_tok > c.res_stage_cap) {
            if (c.res_stage_lat) cudaFree(c.res_stage_lat);
            if (c.res_stage_pe) cudaFree(c.res_stage_pe);
            c.res_stage_lat = c.res_stage_pe = nullptr;
            c.res_stage_cap = 0;
            const int cap = std::max(n_tok, 1024);
            if (cudaMalloc(&c.res_stage_lat, (std::size_t) cap * lat_rb) == cudaSuccess &&
                cudaMalloc(&c.res_stage_pe, (std::size_t) cap * pe_rb) == cudaSuccess) {
                c.res_stage_cap = cap;
            } else {
                (void) cudaGetLastError();
                if (c.res_stage_lat) { cudaFree(c.res_stage_lat); c.res_stage_lat = nullptr; }
                if (c.res_stage_pe) { cudaFree(c.res_stage_pe); c.res_stage_pe = nullptr; }
            }
        }
        if (c.res_stage_lat && c.res_stage_pe && n_tok <= c.res_stage_cap) {
            dst_lat = c.res_stage_lat;
            dst_pe = c.res_stage_pe;
            write_at = 0;
        }
    }

    if (c.format == kKvQ8) {
        append_q8_pair_k<<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            ring_cap, ring_pos);
        if (c.sm120_planar_q8 && static_cast<std::size_t>(block) < c.sm120_q8_codes.size() && c.sm120_q8_codes[(std::size_t) block]) {
            const long long pq_w = (long long) ((c.kv_lora + c.n_rot) / 32) * n_tok;
            append_sm120_planar_q8_k<<<blocks(pq_w * 32), threads, 0, st>>>(
                static_cast<std::int8_t*>(c.sm120_q8_codes[(std::size_t) block]),
                static_cast<__half*>(c.sm120_q8_scales[(std::size_t) block]),
                kv_cmpr, c.kv_lora, k_pe, c.n_rot, n_tok, nullptr, at, ring_cap);
        }
    } else if (c.format == kKvQ5) {
        append_quant_pair_k<kKvQ5><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            ring_cap, ring_pos);
    } else if (c.format == kKvQ4) {
        append_quant_pair_k<kKvQ4><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            ring_cap, ring_pos);
    } else if (c.format == kKvNvfp4) {
        append_quant_pair_k<kKvNvfp4><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            ring_cap, ring_pos);
    } else if (c.format == kKvFp8) {
        append_fp8_pair_k<<<blocks((long long) n_tok * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<float*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            ring_cap, ring_pos);
    } else if (c.fp16) {
        append_pair_k<__half><<<blocks(both), threads, 0, st>>>(
            static_cast<__half*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            ring_cap, ring_pos);
    } else {
        append_pair_k<float><<<blocks(both), threads, 0, st>>>(
            static_cast<float*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<float*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            ring_cap, ring_pos);
    }
    if (c.resident_streaming && ring_cap == 0 && n_tok > 0) {
        const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, c.format, c.n_rot);
        const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, c.format);
        if (dst_lat == c.res_stage_lat) {
            // Stream-ordered bulk D2H unstage to authoritative pinned host + D2D mirror to hot VRAM window.
            cudaMemcpyAsync(static_cast<unsigned char*>(c.host_kv_cmpr[(std::size_t) block]) + (std::size_t) at * lat_rb,
                            c.res_stage_lat, (std::size_t) n_tok * lat_rb, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(static_cast<unsigned char*>(c.host_k_pe[(std::size_t) block]) + (std::size_t) at * pe_rb,
                            c.res_stage_pe, (std::size_t) n_tok * pe_rb, cudaMemcpyDeviceToHost, st);
            if (at < c.resident_cells) {
                const int rT = std::min(n_tok, c.resident_cells - at);
                cudaMemcpyAsync(static_cast<unsigned char*>(c.res_kv_cmpr[(std::size_t) block]) + (std::size_t) at * lat_rb,
                                c.res_stage_lat, (std::size_t) rT * lat_rb, cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(static_cast<unsigned char*>(c.res_k_pe[(std::size_t) block]) + (std::size_t) at * pe_rb,
                                c.res_stage_pe, (std::size_t) rT * pe_rb, cudaMemcpyDeviceToDevice, st);
            }
        } else if (at < c.resident_cells) {
            mirror_resident_rows_k<<<(unsigned) n_tok, 256, 0, st>>>(
                static_cast<const unsigned char*>(c.kv_cmpr[(std::size_t) block]),
                static_cast<const unsigned char*>(c.k_pe[(std::size_t) block]),
                static_cast<unsigned char*>(c.res_kv_cmpr[(std::size_t) block]),
                static_cast<unsigned char*>(c.res_k_pe[(std::size_t) block]),
                lat_rb, pe_rb, nullptr, at, n_tok, c.resident_cells);
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        err = "kv_cache_append: the copy failed at block " + std::to_string(block);
        return false;
    }
    return true;
}

}  // namespace strata::hy4_flash
