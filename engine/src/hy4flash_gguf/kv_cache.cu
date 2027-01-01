// src/hy4flash_gguf/kv_cache.cu - the latent KV cache with 30x512 SWA ring buffers,
// prompt-tile staging and compact speculative rollback journal.
#include "strata/hy4flash_gguf/kv_cache.hpp"

#include "strata/hy4flash_gguf/kv_vmm_elastic.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/memory/kv_format.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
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
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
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
struct KvCache::VmmState {
    vmm_kv::ElasticVmmKvArena arena;
    std::vector<int> block_to_sparse;
    int initial_tokens = 256;

    void release_all() {
        arena.release();
        block_to_sparse.clear();
    }
    ~VmmState() { release_all(); }
};
#else
struct KvCache::VmmState {
    ~VmmState() = default;
};
#endif

struct KvCache::SsdSpillState {
    std::vector<int> block_to_sparse;
    int n_sparse = 0;
    int max_tokens = 0;
    std::size_t lat_rb = 0;
    std::size_t pe_rb = 0;
    std::size_t row_bytes = 0;
    std::string path;
#if defined(_WIN32)
    HANDLE fh = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    void* fetch_host_lat = nullptr;   ///< pinned [kGatherCap * lat_rb]
    void* fetch_host_pe = nullptr;    ///< pinned [kGatherCap * pe_rb]
    void* fetch_dev_lat = nullptr;    ///< device-mapped view of fetch_host_lat
    void* fetch_dev_pe = nullptr;     ///< device-mapped view of fetch_host_pe
    int32_t* fetch_slot_map = nullptr;///< device [kGatherCap]: slot in fetch_dev_* or -1
    int32_t* host_sel_buf = nullptr;  ///< pinned [kGatherCap] host copy of sel_slots
    int32_t* host_map_buf = nullptr;  ///< pinned [kGatherCap] host copy of fetch_slot_map

    bool open_file(const std::string& dir, std::string& err) {
        const std::string base = dir.empty() ?
#if defined(_WIN32)
            "."
#else
            "/tmp"
#endif
            : dir;
        static std::atomic<uint64_t> seq{0};
        const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
#if defined(_WIN32)
        path = base + "\\strata_hy4_kv_spill_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(id) + ".bin";
        fh = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                         FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (fh == INVALID_HANDLE_VALUE) {
            err = "E12 kv_ssd_spill: CreateFile failed at " + path;
            return false;
        }
#else
        path = base + "/strata_hy4_kv_spill_" + std::to_string(getpid()) + "_" + std::to_string(id) + ".bin";
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) {
            err = "E12 kv_ssd_spill: open failed at " + path;
            return false;
        }
        (void) ::unlink(path.c_str()); // auto-reclaim disk space on close/crash
#endif
        return true;
    }

    bool pwrite_at(uint64_t off, const void* buf, std::size_t n) const {
        if (n == 0) return true;
        const auto* p = static_cast<const unsigned char*>(buf);
        std::size_t done = 0;
        while (done < n) {
#if defined(_WIN32)
            OVERLAPPED ov{};
            const uint64_t cur = off + done;
            ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
            DWORD wrote = 0;
            const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(n - done, 64u << 20));
            if (!WriteFile(fh, p + done, chunk, &wrote, &ov) || wrote == 0) return false;
            done += wrote;
#else
            const ssize_t w = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
            if (w <= 0) return false;
            done += static_cast<std::size_t>(w);
#endif
        }
        return true;
    }

    bool pread_at(uint64_t off, void* buf, std::size_t n) const {
        if (n == 0) return true;
        auto* p = static_cast<unsigned char*>(buf);
        std::size_t done = 0;
        while (done < n) {
#if defined(_WIN32)
            OVERLAPPED ov{};
            const uint64_t cur = off + done;
            ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
            DWORD got = 0;
            const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(n - done, 64u << 20));
            if (!ReadFile(fh, p + done, chunk, &got, &ov) || got == 0) return false;
            done += got;
#else
            const ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
            if (r <= 0) return false;
            done += static_cast<std::size_t>(r);
#endif
        }
        return true;
    }

    uint64_t row_offset(int sparse_idx, int pos) const noexcept {
        return (static_cast<uint64_t>(sparse_idx) * static_cast<uint64_t>(max_tokens) + static_cast<uint64_t>(pos)) *
               static_cast<uint64_t>(row_bytes);
    }

    ~SsdSpillState() {
        if (fetch_host_lat) cudaFreeHost(fetch_host_lat);
        if (fetch_host_pe) cudaFreeHost(fetch_host_pe);
        if (fetch_slot_map) cudaFree(fetch_slot_map);
        if (host_sel_buf) cudaFreeHost(host_sel_buf);
        if (host_map_buf) cudaFreeHost(host_map_buf);
#if defined(_WIN32)
        if (fh != INVALID_HANDLE_VALUE) { CloseHandle(fh); fh = INVALID_HANDLE_VALUE; }
#else
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    }
};

namespace {

std::atomic<uint64_t> g_kv3z_gather_calls{0};
std::atomic<uint64_t> g_kv3z_dfly_slab_hits{0};
std::atomic<uint64_t> g_kv3z_l0_l1_rows{0};
std::atomic<uint64_t> g_kv3z_pcie_rows{0};
std::atomic<uint64_t> g_kv_ssd_pages_written{0};
std::atomic<uint64_t> g_kv_ssd_pages_fetched{0};
std::atomic<uint64_t> g_kv_ssd_bytes_read{0};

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
    for (int32_t* p : c.res_l1_pos)
        if (p) cudaFree(p);
    if (c.gather_lat) cudaFree(c.gather_lat);
    if (c.gather_pe) cudaFree(c.gather_pe);
    if (c.gather_pos) cudaFree(c.gather_pos);
    if (c.gather_ht_key) cudaFree(c.gather_ht_key);
    if (c.gather_ht_val) cudaFree(c.gather_ht_val);
    if (c.gather_unique) cudaFree(c.gather_unique);
    if (c.gather_sel_local) cudaFree(c.gather_sel_local);
    if (c.gather_n_unique) cudaFree(c.gather_n_unique);
    if (c.gather_pq_n_kv) cudaFree(c.gather_pq_n_kv);
    for (int i = 0; i < KvCache::kDflySlabLayers; ++i) {
        if (c.dfly_slab_lat[i]) { cudaFree(c.dfly_slab_lat[i]); c.dfly_slab_lat[i] = nullptr; }
        if (c.dfly_slab_pe[i])  { cudaFree(c.dfly_slab_pe[i]);  c.dfly_slab_pe[i] = nullptr; }
        if (c.dfly_slab_pos[i]) { cudaFree(c.dfly_slab_pos[i]); c.dfly_slab_pos[i] = nullptr; }
        c.dfly_slab_n[i] = 0;
        c.dfly_slab_anchor_pos[i] = -1;
    }
    if (c.ssd) { delete c.ssd; c.ssd = nullptr; }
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
    c.res_l1_pos.clear();
    c.gather_lat = nullptr;
    c.gather_pe = nullptr;
    c.gather_pos = nullptr;
    c.gather_cap = 0;
    c.gather_ht_key = nullptr;
    c.gather_ht_val = nullptr;
    c.gather_unique = nullptr;
    c.gather_sel_local = nullptr;
    c.gather_n_unique = nullptr;
    c.gather_pq_n_kv = nullptr;
    c.res_stage_lat = nullptr;
    c.res_stage_pe = nullptr;
    c.res_stage_cap = 0;
    c.resident_streaming = false;
    c.resident_cells = 0;
    c.res_l0_cells = 0;
    c.res_l1_cells = 0;
    c.ssd_spill = false;
    c.ssd_ram_cells = 0;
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

/// W2-2: Mirror `n_tok` rows starting at `pos` from authoritative `src_*` into 3-Zone VRAM:
///   - Zone L0 `[0 .. l0_cells)`: permanent prefix anchor slots `[0..l0)`
///   - Zone L1 `[l0_cells .. l0_cells + l1_cells)`: circular recent-token ring tagged by `l1_pos`!
/// Single CUDA-graph-capturable kernel (`0` host syncs).
__global__ void mirror_resident_rows_k(const unsigned char* src_lat, const unsigned char* src_pe,
                                       unsigned char* dst_lat, unsigned char* dst_pe,
                                       int32_t* l1_pos,
                                       std::size_t lat_rb, std::size_t pe_rb,
                                       const int32_t* d_at, int h_at, int n_tok,
                                       int l0_cells, int l1_cells, int src_ring_cap) {
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    const int t = (int) blockIdx.x;
    if (t >= n_tok) return;
    const long long p = pos + t;
    if (p < 0) return;
    long long dst_slot = -1;
    if (p < (long long) l0_cells) {
        dst_slot = p;
    } else if (l1_cells > 0) {
        const int rslot = (int) ((p - (long long) l0_cells) % (long long) l1_cells);
        dst_slot = (long long) l0_cells + rslot;
        if (threadIdx.x == 0 && l1_pos != nullptr) l1_pos[rslot] = (int32_t) p;
    } else {
        return;
    }
    const long long src_slot = (src_ring_cap > 0) ? (p % (long long) src_ring_cap) : p;
    const unsigned char* sl = src_lat + (std::size_t) src_slot * lat_rb;
    unsigned char* dl = dst_lat + (std::size_t) dst_slot * lat_rb;
    const std::size_t lat16 = lat_rb >> 4;
    for (std::size_t i = threadIdx.x; i < lat16; i += blockDim.x)
        reinterpret_cast<uint4*>(dl)[i] = reinterpret_cast<const uint4*>(sl)[i];
    for (std::size_t i = (lat16 << 4) + threadIdx.x; i < lat_rb; i += blockDim.x) dl[i] = sl[i];
    const unsigned char* sp = src_pe + (std::size_t) src_slot * pe_rb;
    unsigned char* dp = dst_pe + (std::size_t) dst_slot * pe_rb;
    for (std::size_t i = threadIdx.x; i < pe_rb; i += blockDim.x) dp[i] = sp[i];
}

/// W2-2 + E12: Coalesced uint4 3-Zone Tiered DSA Gather kernel.
/// For each selected slot `i` (`p = sel_slots[i]`):
///   1. If `p < l0_cells`: VRAM->VRAM uint4 copy from Zone L0 (`0` PCIe bytes!)
///   2. Else if `l1_pos[(p - l0_cells) % l1_cells] == p`: VRAM->VRAM uint4 copy from Zone L1 (`0` PCIe bytes!)
///   3. Else if `ssd_fetch_map && ssd_fetch_map[i] >= 0`: coalesced uint4 copy from E12 SSD fetch staging!
///   4. Else: single coalesced uint4 PCIe read from pinned host RAM (`host_lat/host_pe`)!
/// Writes compact contiguous VRAM slab (`dst_lat[i]`, `dst_pe[i]`, `dst_pos[i] = p`) so all 32 attention
/// heads read 100% from VRAM (`0` scattered PCIe traffic!).
__global__ void __launch_bounds__(128) kv_3zone_gather_k(
    const unsigned char* __restrict__ res_lat, const unsigned char* __restrict__ res_pe,
    const int32_t* __restrict__ l1_pos,
    const unsigned char* __restrict__ host_lat, const unsigned char* __restrict__ host_pe,
    const unsigned char* __restrict__ ssd_lat, const unsigned char* __restrict__ ssd_pe,
    const int32_t* __restrict__ ssd_map,
    const int32_t* __restrict__ sel_slots, int n_sel,
    unsigned char* __restrict__ dst_lat, unsigned char* __restrict__ dst_pe,
    int32_t* __restrict__ dst_pos,
    std::size_t lat_rb, std::size_t pe_rb,
    int l0_cells, int l1_cells, int host_ring_cap, int max_valid_pos) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= n_sel) return;
    const int p = sel_slots[i];
    if (p < 0 || (max_valid_pos > 0 && p >= max_valid_pos)) {
        if (threadIdx.x == 0) dst_pos[i] = KvCache::kInvalidPos;
        return;
    }
    const unsigned char* sl = nullptr;
    const unsigned char* sp = nullptr;
    if (p < l0_cells) {
        sl = res_lat + static_cast<std::size_t>(p) * lat_rb;
        sp = res_pe + static_cast<std::size_t>(p) * pe_rb;
    } else if (l1_cells > 0 && l1_pos != nullptr) {
        const int rslot = (p - l0_cells) % l1_cells;
        if (l1_pos[rslot] == p) {
            const std::size_t vslot = static_cast<std::size_t>(l0_cells + rslot);
            sl = res_lat + vslot * lat_rb;
            sp = res_pe + vslot * pe_rb;
        }
    }
    if (sl == nullptr) {
        const int sm = (ssd_map != nullptr) ? ssd_map[i] : -1;
        if (sm >= 0 && ssd_lat != nullptr && ssd_pe != nullptr) {
            sl = ssd_lat + static_cast<std::size_t>(sm) * lat_rb;
            sp = ssd_pe + static_cast<std::size_t>(sm) * pe_rb;
        } else {
            const std::size_t hslot = (host_ring_cap > 0) ? static_cast<std::size_t>(p % host_ring_cap)
                                                          : static_cast<std::size_t>(p);
            sl = host_lat + hslot * lat_rb;
            sp = host_pe + hslot * pe_rb;
        }
    }
    unsigned char* dl = dst_lat + static_cast<std::size_t>(i) * lat_rb;
    unsigned char* dp = dst_pe + static_cast<std::size_t>(i) * pe_rb;
    const std::size_t lat16 = lat_rb >> 4;
    for (std::size_t k = threadIdx.x; k < lat16; k += blockDim.x)
        reinterpret_cast<uint4*>(dl)[k] = reinterpret_cast<const uint4*>(sl)[k];
    for (std::size_t k = (lat16 << 4) + threadIdx.x; k < lat_rb; k += blockDim.x) dl[k] = sl[k];
    const std::size_t pe16 = pe_rb >> 4;
    for (std::size_t k = threadIdx.x; k < pe16; k += blockDim.x)
        reinterpret_cast<uint4*>(dp)[k] = reinterpret_cast<const uint4*>(sp)[k];
    for (std::size_t k = (pe16 << 4) + threadIdx.x; k < pe_rb; k += blockDim.x) dp[k] = sp[k];
    if (threadIdx.x == 0) dst_pos[i] = p;
}

/// W2-2: Copy `w` newly projected draft KV rows `[a .. a + w)` from Zone L0/L1 VRAM into DFly slab tail
/// `[dst_base .. dst_base + w)` so DFly2.1 executes with 0 PCIe bytes at 512K-1M context!
__global__ void __launch_bounds__(128) kv_dfly_slab_append_tail_k(
    const unsigned char* __restrict__ res_lat, const unsigned char* __restrict__ res_pe,
    const int32_t* __restrict__ l1_pos,
    const unsigned char* __restrict__ host_lat, const unsigned char* __restrict__ host_pe,
    unsigned char* __restrict__ dst_lat, unsigned char* __restrict__ dst_pe,
    int32_t* __restrict__ dst_pos,
    std::size_t lat_rb, std::size_t pe_rb,
    int a, int w, int dst_base, int l0_cells, int l1_cells, int host_ring_cap) {
    const int j = static_cast<int>(blockIdx.x);
    if (j >= w) return;
    const int p = a + j;
    const unsigned char* sl = nullptr;
    const unsigned char* sp = nullptr;
    if (p < l0_cells) {
        sl = res_lat + static_cast<std::size_t>(p) * lat_rb;
        sp = res_pe + static_cast<std::size_t>(p) * pe_rb;
    } else if (l1_cells > 0 && l1_pos != nullptr) {
        const int rslot = (p - l0_cells) % l1_cells;
        if (l1_pos[rslot] == p) {
            const std::size_t vslot = static_cast<std::size_t>(l0_cells + rslot);
            sl = res_lat + vslot * lat_rb;
            sp = res_pe + vslot * pe_rb;
        }
    }
    if (sl == nullptr) {
        const std::size_t hslot = (host_ring_cap > 0) ? static_cast<std::size_t>(p % host_ring_cap)
                                                      : static_cast<std::size_t>(p);
        sl = host_lat + hslot * lat_rb;
        sp = host_pe + hslot * pe_rb;
    }
    const int out_i = dst_base + j;
    unsigned char* dl = dst_lat + static_cast<std::size_t>(out_i) * lat_rb;
    unsigned char* dp = dst_pe + static_cast<std::size_t>(out_i) * pe_rb;
    const std::size_t lat16 = lat_rb >> 4;
    for (std::size_t k = threadIdx.x; k < lat16; k += blockDim.x)
        reinterpret_cast<uint4*>(dl)[k] = reinterpret_cast<const uint4*>(sl)[k];
    for (std::size_t k = (lat16 << 4) + threadIdx.x; k < lat_rb; k += blockDim.x) dl[k] = sl[k];
    for (std::size_t k = threadIdx.x; k < pe_rb; k += blockDim.x) dp[k] = sp[k];
    if (threadIdx.x == 0) dst_pos[out_i] = p;
}

/// W2-2: Clear L2-resident 32K dedup hash table + unique counter for batch 3-zone gather (`n_tok = 2..8`).
__global__ void __launch_bounds__(256) kv_3zone_dedup_clear_k(int32_t* __restrict__ ht_key,
                                                              int32_t* __restrict__ d_n_unique) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < KvCache::kGatherHashSize) ht_key[i] = -1;
    if (i == 0) d_n_unique[0] = 0;
}

/// W2-2: Insert unique valid logical positions from `sel[0..total_sel)` into the L2-resident hash table.
__global__ void __launch_bounds__(256) kv_3zone_dedup_insert_k(
    const int32_t* __restrict__ sel, int total_sel, int active_len,
    int32_t* __restrict__ ht_key, int32_t* __restrict__ ht_val,
    int32_t* __restrict__ unique_pos, int32_t* __restrict__ d_n_unique, int max_unique) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= total_sel) return;
    const int p = sel[x];
    if (p < 0 || (active_len > 0 && p >= active_len)) return;
    constexpr uint32_t kMask = static_cast<uint32_t>(KvCache::kGatherHashSize - 1);
    uint32_t slot = (static_cast<uint32_t>(p) * 2654435761u) & kMask;
    for (int probe = 0; probe < KvCache::kGatherHashSize; ++probe) {
        const int32_t old = atomicCAS(&ht_key[slot], -1, p);
        if (old == -1) {
            const int u = atomicAdd(d_n_unique, 1);
            if (u < max_unique) {
                unique_pos[u] = p;
                ht_val[slot] = u;
            } else {
                ht_val[slot] = -1;
            }
            return;
        }
        if (old == p) return;
        slot = (slot + 1u) & kMask;
    }
}

/// W2-2: Remap `sel[0..total_sel)` logical positions -> local gather slab indices `[0..n_unique)`.
__global__ void __launch_bounds__(256) kv_3zone_dedup_remap_k(
    const int32_t* __restrict__ sel, int total_sel, int active_len,
    const int32_t* __restrict__ ht_key, const int32_t* __restrict__ ht_val,
    int32_t* __restrict__ sel_local) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (x >= total_sel) return;
    const int p = sel[x];
    if (p < 0 || (active_len > 0 && p >= active_len)) {
        sel_local[x] = -1;
        return;
    }
    constexpr uint32_t kMask = static_cast<uint32_t>(KvCache::kGatherHashSize - 1);
    uint32_t slot = (static_cast<uint32_t>(p) * 2654435761u) & kMask;
    for (int probe = 0; probe < KvCache::kGatherHashSize; ++probe) {
        const int32_t k = ht_key[slot];
        if (k == p) {
            sel_local[x] = ht_val[slot];
            return;
        }
        if (k == -1) break;
        slot = (slot + 1u) & kMask;
    }
    sel_local[x] = -1;
}

/// W2-2 + E12: Persistent coalesced uint4 3-Zone gather over deduplicated `unique_pos[0..*d_n_unique)`.
__global__ void __launch_bounds__(128) kv_3zone_gather_unique_k(
    const unsigned char* __restrict__ res_lat, const unsigned char* __restrict__ res_pe,
    const int32_t* __restrict__ l1_pos,
    const unsigned char* __restrict__ host_lat, const unsigned char* __restrict__ host_pe,
    const unsigned char* __restrict__ ssd_lat, const unsigned char* __restrict__ ssd_pe,
    const int32_t* __restrict__ ssd_map,
    const int32_t* __restrict__ unique_pos, const int32_t* __restrict__ d_n_unique, int max_unique,
    unsigned char* __restrict__ dst_lat, unsigned char* __restrict__ dst_pe,
    int32_t* __restrict__ dst_pos,
    std::size_t lat_rb, std::size_t pe_rb,
    int l0_cells, int l1_cells, int host_ring_cap, int max_valid_pos) {
    const int n_u = min(*d_n_unique, max_unique);
    const std::size_t lat16 = lat_rb >> 4;
    const std::size_t pe16 = pe_rb >> 4;
    for (int i = static_cast<int>(blockIdx.x); i < n_u; i += static_cast<int>(gridDim.x)) {
        const int p = unique_pos[i];
        if (p < 0 || (max_valid_pos > 0 && p >= max_valid_pos)) {
            if (threadIdx.x == 0) dst_pos[i] = KvCache::kInvalidPos;
            continue;
        }
        const unsigned char* sl = nullptr;
        const unsigned char* sp = nullptr;
        if (p < l0_cells) {
            sl = res_lat + static_cast<std::size_t>(p) * lat_rb;
            sp = res_pe + static_cast<std::size_t>(p) * pe_rb;
        } else if (l1_cells > 0 && l1_pos != nullptr) {
            const int rslot = (p - l0_cells) % l1_cells;
            if (l1_pos[rslot] == p) {
                const std::size_t vslot = static_cast<std::size_t>(l0_cells + rslot);
                sl = res_lat + vslot * lat_rb;
                sp = res_pe + vslot * pe_rb;
            }
        }
        if (sl == nullptr) {
            const int sm = (ssd_map != nullptr) ? ssd_map[i] : -1;
            if (sm >= 0 && ssd_lat != nullptr && ssd_pe != nullptr) {
                sl = ssd_lat + static_cast<std::size_t>(sm) * lat_rb;
                sp = ssd_pe + static_cast<std::size_t>(sm) * pe_rb;
            } else {
                const std::size_t hslot = (host_ring_cap > 0) ? static_cast<std::size_t>(p % host_ring_cap)
                                                              : static_cast<std::size_t>(p);
                sl = host_lat + hslot * lat_rb;
                sp = host_pe + hslot * pe_rb;
            }
        }
        unsigned char* dl = dst_lat + static_cast<std::size_t>(i) * lat_rb;
        unsigned char* dp = dst_pe + static_cast<std::size_t>(i) * pe_rb;
        for (std::size_t k = threadIdx.x; k < lat16; k += blockDim.x)
            reinterpret_cast<uint4*>(dl)[k] = reinterpret_cast<const uint4*>(sl)[k];
        for (std::size_t k = (lat16 << 4) + threadIdx.x; k < lat_rb; k += blockDim.x) dl[k] = sl[k];
        for (std::size_t k = threadIdx.x; k < pe16; k += blockDim.x)
            reinterpret_cast<uint4*>(dp)[k] = reinterpret_cast<const uint4*>(sp)[k];
        for (std::size_t k = (pe16 << 4) + threadIdx.x; k < pe_rb; k += blockDim.x) dp[k] = sp[k];
        if (threadIdx.x == 0) dst_pos[i] = p;
    }
}

/// W2-2: Copy token `nt - 1`'s selected rows from VRAM gather slab -> 6.8 MiB DFly VRAM slab (0 PCIe bytes!).
__global__ void __launch_bounds__(128) kv_3zone_copy_dfly_slab_k(
    const unsigned char* __restrict__ src_lat, const unsigned char* __restrict__ src_pe,
    const int32_t* __restrict__ src_pos, const int32_t* __restrict__ last_sel_local, int n_sel,
    unsigned char* __restrict__ dst_lat, unsigned char* __restrict__ dst_pe,
    int32_t* __restrict__ dst_pos, std::size_t lat_rb, std::size_t pe_rb) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= n_sel) return;
    const int u = last_sel_local[i];
    if (u < 0) {
        if (threadIdx.x == 0) dst_pos[i] = KvCache::kInvalidPos;
        return;
    }
    const unsigned char* sl = src_lat + static_cast<std::size_t>(u) * lat_rb;
    const unsigned char* sp = src_pe + static_cast<std::size_t>(u) * pe_rb;
    unsigned char* dl = dst_lat + static_cast<std::size_t>(i) * lat_rb;
    unsigned char* dp = dst_pe + static_cast<std::size_t>(i) * pe_rb;
    const std::size_t lat16 = lat_rb >> 4;
    for (std::size_t k = threadIdx.x; k < lat16; k += blockDim.x)
        reinterpret_cast<uint4*>(dl)[k] = reinterpret_cast<const uint4*>(sl)[k];
    for (std::size_t k = (lat16 << 4) + threadIdx.x; k < lat_rb; k += blockDim.x) dl[k] = sl[k];
    for (std::size_t k = threadIdx.x; k < pe_rb; k += blockDim.x) dp[k] = sp[k];
    if (threadIdx.x == 0) dst_pos[i] = src_pos[u];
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
    std::string f(name);
    // Preserve the CLI's all-lower or all-upper spelling when using shared aliases.
    bool lower = false, upper = false;
    for (char& ch : f) {
        const auto c = static_cast<unsigned char>(ch);
        lower |= std::islower(c) != 0;
        upper |= std::isupper(c) != 0;
        ch = static_cast<char>(std::tolower(c));
    }
    if (lower && upper) return false;
    if (f == "half") return false;  // preserve exact Hy4 CLI token grammar (only f16/fp16)
    if (f == "i8") { out = (int) kKvQ8; return true; }
    if (f == "e4m3") { out = (int) kKvFp8; return true; }
    const auto fmt = strata::memory::kv_format_from_alias(f);
    if (!fmt) return false;
    using F = strata::memory::KvFormat;
    struct Entry { F k; int v; };
    static constexpr Entry kMap[] = {
        {F::Q8_0, kKvQ8}, {F::Int8, kKvQ8}, {F::K8V8, kKvQ8}, {F::Q5_0, kKvQ5},
        {F::Q4_0, kKvQ4}, {F::NvFp4, kKvNvfp4}, {F::Fp8, kKvFp8}, {F::Fp16, kKvF16}, {F::Fp32, kKvF32},
    };
    for (const auto& e : kMap) if (*fmt == e.k) { out = e.v; return true; }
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
            // E12: Automatic DSA-indexed cold-KV SSD spill for <=16-24 GB RAM PCs!
            d.enabled = true;
            d.ssd_spill = true;
            d.resident_cells = cells;
            d.vram_res_bytes = static_cast<uint64_t>(n_sparse_blocks) * static_cast<uint64_t>(cells) * row_b;
            d.reason = "explicit --kv-resident + auto E12 DSA cold-KV SSD spill";
            return d;
        }
        d.enabled = true;
        d.resident_cells = cells;
        d.vram_res_bytes = static_cast<uint64_t>(n_sparse_blocks) * static_cast<uint64_t>(cells) * row_b;
        d.reason = "explicit (--kv-resident)";
        return d;
    }
    // Auto OOTB mode: engage on tight discrete GPUs at >= 128K context when full sparse KV would eat
    // >= 18% of VRAM (or >= 1.25 GiB on <= 24.5 GiB cards). If host pinned RAM cannot fit all sparse KV
    // (<=16-24 GB RAM PCs), engage E12 DSA-indexed cold-KV SSD spill automatically!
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
    const int cells = (vram_total_gib <= 12.5) ? 8192 : std::max(kMinResident, 16384);
    if (cells >= max_tokens) return d;
    d.enabled = true;
    d.resident_cells = cells;
    d.vram_res_bytes = static_cast<uint64_t>(n_sparse_blocks) * static_cast<uint64_t>(cells) * row_b;
    if (pin_cap < d.full_host_bytes + (2ull << 30)) {
        d.ssd_spill = true;
        d.reason = "auto E12 DSA cold-KV SSD spill (<=24 GB RAM)";
    } else {
        d.reason = "auto (tight VRAM 128K-1M ctx)";
    }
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
    if (needed_tokens > c.max_tokens) {
        err = "kv_cache_ensure_mapped: " + std::to_string(needed_tokens) + " exceeds max_tokens " +
              std::to_string(c.max_tokens);
        return false;
    }
    // C7 staircase growth (16K -> 32K -> 64K -> 131K) with 0 base-pointer invalidation!
    return c.vmm->arena.ensure_mapped(needed_tokens, err, /*use_staircase=*/true);
#else
    (void) needed_tokens; (void) err;
    return true;
#endif
}

void kv_cache_shrink(KvCache& c, int keep_tokens) {
    if (!c.elastic || c.vmm == nullptr) return;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    const int floor_tok = std::max(1, keep_tokens);
    (void) c.vmm->arena.shrink(floor_tok, /*retain_for_loan=*/false);
#else
    (void) keep_tokens;
#endif
}

std::size_t kv_cache_mapped_bytes(const KvCache& c) {
    if (!c.elastic || c.vmm == nullptr)
        return kv_cache_bytes(c.n_blocks, c.kv_lora, c.n_rot, c.max_tokens, c.format);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    return c.vmm->arena.mapped_physical_bytes();
#else
    return 0;
#endif
}

std::size_t kv_cache_unmapped_bytes(const KvCache& c) {
    if (!c.elastic || c.vmm == nullptr) return 0;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    return c.vmm->arena.reclaimed_vs_upfront_bytes();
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
                       bool elastic, int resident_cells, bool ssd_spill, const std::string& ssd_dir) {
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

    // --kv-resident <cells>: W2-2 3-zone tiered VRAM (L0 prefix + L1 recent ring + coalesced gather slab
    // + 6.8 MiB DFly-paired VRAM slabs) backed by pinned host RAM or E12 DSA-indexed cold-KV SSD spill!
    const bool want_resident_stream = (resident_cells > 0 && resident_cells < max_tokens && n_swa < n_blocks);
    if (want_resident_stream) {
        c.host_kv_cmpr.assign((std::size_t) n_blocks, nullptr);
        c.host_k_pe.assign((std::size_t) n_blocks, nullptr);
        c.res_kv_cmpr.assign((std::size_t) n_blocks, nullptr);
        c.res_k_pe.assign((std::size_t) n_blocks, nullptr);
        c.res_l1_pos.assign((std::size_t) n_blocks, nullptr);
        const int l0_cells = std::min(4096, std::max(1, resident_cells / 2));
        const int l1_cells = std::max(0, resident_cells - l0_cells);
        const int host_cells = ssd_spill ? std::min(max_tokens, std::max(resident_cells, 4096)) : max_tokens;
        bool ok = true;
        const unsigned hflags = cudaHostAllocMapped | cudaHostAllocPortable;
        KvCache::SsdSpillState* ssd_st = nullptr;
        if (ssd_spill) {
            ssd_st = new KvCache::SsdSpillState();
            ssd_st->block_to_sparse.assign((std::size_t) n_blocks, -1);
            int sidx = 0;
            for (int b = 0; b < n_blocks; ++b)
                if (!c.is_ring[(std::size_t) b]) ssd_st->block_to_sparse[(std::size_t) b] = sidx++;
            ssd_st->n_sparse = sidx;
            ssd_st->max_tokens = max_tokens;
            ssd_st->lat_rb = lat_rb;
            ssd_st->pe_rb = pe_rb;
            ssd_st->row_bytes = lat_rb + pe_rb;
            std::string serr;
            if (!ssd_st->open_file(ssd_dir, serr) ||
                cudaHostAlloc(&ssd_st->fetch_host_lat, (std::size_t) KvCache::kGatherBatchCap * lat_rb, hflags) != cudaSuccess ||
                cudaHostAlloc(&ssd_st->fetch_host_pe, (std::size_t) KvCache::kGatherBatchCap * pe_rb, hflags) != cudaSuccess ||
                cudaHostGetDevicePointer(&ssd_st->fetch_dev_lat, ssd_st->fetch_host_lat, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&ssd_st->fetch_dev_pe, ssd_st->fetch_host_pe, 0) != cudaSuccess ||
                cudaMalloc(&ssd_st->fetch_slot_map, (std::size_t) KvCache::kGatherBatchCap * sizeof(int32_t)) != cudaSuccess ||
                cudaHostAlloc(&ssd_st->host_sel_buf, (std::size_t) KvCache::kGatherBatchCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&ssd_st->host_map_buf, (std::size_t) KvCache::kGatherBatchCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
                (void) cudaGetLastError();
                delete ssd_st;
                ssd_st = nullptr;
                ok = false;
            }
        }
        for (int b = 0; b < n_blocks && ok; ++b) {
            if (c.is_ring[(std::size_t) b]) continue;
            const std::size_t full_lat = lat_rb * (std::size_t) host_cells;
            const std::size_t full_pe = pe_rb * (std::size_t) host_cells;
            const std::size_t res_lat = lat_rb * (std::size_t) resident_cells;
            const std::size_t res_pe = pe_rb * (std::size_t) resident_cells;
            if (cudaHostAlloc(&c.host_kv_cmpr[(std::size_t) b], full_lat, hflags) != cudaSuccess ||
                cudaHostAlloc(&c.host_k_pe[(std::size_t) b], full_pe, hflags) != cudaSuccess ||
                cudaHostGetDevicePointer(&c.kv_cmpr[(std::size_t) b], c.host_kv_cmpr[(std::size_t) b], 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&c.k_pe[(std::size_t) b], c.host_k_pe[(std::size_t) b], 0) != cudaSuccess ||
                cudaMalloc(&c.res_kv_cmpr[(std::size_t) b], res_lat) != cudaSuccess ||
                cudaMalloc(&c.res_k_pe[(std::size_t) b], res_pe) != cudaSuccess ||
                (l1_cells > 0 && cudaMalloc(&c.res_l1_pos[(std::size_t) b], (std::size_t) l1_cells * sizeof(int32_t)) != cudaSuccess)) {
                (void) cudaGetLastError();
                ok = false;
                break;
            }
            std::memset(c.host_kv_cmpr[(std::size_t) b], 0, full_lat);
            std::memset(c.host_k_pe[(std::size_t) b], 0, full_pe);
            cudaMemset(c.res_kv_cmpr[(std::size_t) b], 0, res_lat);
            cudaMemset(c.res_k_pe[(std::size_t) b], 0, res_pe);
            if (l1_cells > 0) {
                fill_i32_k<<<(l1_cells + 255) / 256, 256>>>(c.res_l1_pos[(std::size_t) b], l1_cells, KvCache::kInvalidPos);
            }
        }
        // Allocate W2-2 shared coalesced batch gather slab (16384 slots, ~8.5 MiB Q8_0)
        // + 5 persistent DFly-paired VRAM slabs (2080 slots each, 6.8 MiB Q8_0!).
        if (ok) {
            const int gcap = KvCache::kGatherBatchCap;
            const int dcap = KvCache::kGatherCap;
            if (cudaMalloc(&c.gather_lat, (std::size_t) gcap * lat_rb) == cudaSuccess &&
                cudaMalloc(&c.gather_pe, (std::size_t) gcap * pe_rb) == cudaSuccess &&
                cudaMalloc(&c.gather_pos, (std::size_t) gcap * sizeof(int32_t)) == cudaSuccess &&
                cudaMalloc(&c.gather_ht_key, (std::size_t) KvCache::kGatherHashSize * sizeof(int32_t)) == cudaSuccess &&
                cudaMalloc(&c.gather_ht_val, (std::size_t) KvCache::kGatherHashSize * sizeof(int32_t)) == cudaSuccess &&
                cudaMalloc(&c.gather_unique, (std::size_t) gcap * sizeof(int32_t)) == cudaSuccess &&
                cudaMalloc(&c.gather_sel_local, (std::size_t) (8 * dcap) * sizeof(int32_t)) == cudaSuccess &&
                cudaMalloc(&c.gather_n_unique, sizeof(int32_t)) == cudaSuccess &&
                cudaMalloc(&c.gather_pq_n_kv, 8u * sizeof(int32_t)) == cudaSuccess) {
                c.gather_cap = gcap;
                fill_i32_k<<<1, 32>>>(c.gather_pq_n_kv, 8, gcap);
                for (int di = 0; di < KvCache::kDflySlabLayers; ++di) {
                    if (cudaMalloc(&c.dfly_slab_lat[di], (std::size_t) dcap * lat_rb) != cudaSuccess ||
                        cudaMalloc(&c.dfly_slab_pe[di], (std::size_t) dcap * pe_rb) != cudaSuccess ||
                        cudaMalloc(&c.dfly_slab_pos[di], (std::size_t) dcap * sizeof(int32_t)) != cudaSuccess) {
                        (void) cudaGetLastError();
                        if (c.dfly_slab_lat[di]) { cudaFree(c.dfly_slab_lat[di]); c.dfly_slab_lat[di] = nullptr; }
                        if (c.dfly_slab_pe[di])  { cudaFree(c.dfly_slab_pe[di]);  c.dfly_slab_pe[di] = nullptr; }
                        if (c.dfly_slab_pos[di]) { cudaFree(c.dfly_slab_pos[di]); c.dfly_slab_pos[di] = nullptr; }
                    }
                    c.dfly_slab_n[di] = 0;
                    c.dfly_slab_anchor_pos[di] = -1;
                }
            } else {
                (void) cudaGetLastError();
                if (c.gather_lat) { cudaFree(c.gather_lat); c.gather_lat = nullptr; }
                if (c.gather_pe)  { cudaFree(c.gather_pe);  c.gather_pe = nullptr; }
                if (c.gather_pos) { cudaFree(c.gather_pos); c.gather_pos = nullptr; }
                if (c.gather_ht_key) { cudaFree(c.gather_ht_key); c.gather_ht_key = nullptr; }
                if (c.gather_ht_val) { cudaFree(c.gather_ht_val); c.gather_ht_val = nullptr; }
                if (c.gather_unique) { cudaFree(c.gather_unique); c.gather_unique = nullptr; }
                if (c.gather_sel_local) { cudaFree(c.gather_sel_local); c.gather_sel_local = nullptr; }
                if (c.gather_n_unique) { cudaFree(c.gather_n_unique); c.gather_n_unique = nullptr; }
                if (c.gather_pq_n_kv) { cudaFree(c.gather_pq_n_kv); c.gather_pq_n_kv = nullptr; }
            }
        }
        if (ok) {
            c.resident_streaming = true;
            c.resident_cells = resident_cells;
            c.res_l0_cells = l0_cells;
            c.res_l1_cells = l1_cells;
            c.ssd_spill = (ssd_st != nullptr);
            c.ssd_ram_cells = c.ssd_spill ? host_cells : 0;
            c.ssd = ssd_st;
            elastic = false;  // host-pinned/SSD streaming supersedes VMM on sparse blocks
            const double host_mib = double(n_blocks - n_swa) * double(host_cells) * double(lat_rb + pe_rb) / 1048576.0;
            const double vram_mib = double(n_blocks - n_swa) * double(resident_cells) * double(lat_rb + pe_rb) / 1048576.0;
            const double dfly_slab_mib = (c.dfly_slab_lat[0] != nullptr)
                ? (double(KvCache::kDflySlabLayers) * double(KvCache::kGatherCap) * double(lat_rb + pe_rb) / 1048576.0) : 0.0;
            std::fprintf(stderr,
                         "HY4_FLASH_KV_RESIDENT enabled: %s, %d sparse blocks x %d max_pos in %s (%.1f MiB RAM) "
                         "+ 3-zone VRAM [L0=%d prefix + L1=%d ring = %.1f MiB, dfly_slab=%.2f MiB]%s\n",
                         kv_format_name(format), n_blocks - n_swa, max_tokens,
                         c.ssd_spill ? "E12 DSA SSD spill" : "pinned host RAM",
                         host_mib, l0_cells, l1_cells, vram_mib, dfly_slab_mib,
                         c.ssd_spill ? " [E12_SSD_SPILL=1]" : "");
        } else {
            if (ssd_st) delete ssd_st;
            for (void* p : c.host_kv_cmpr) if (p) cudaFreeHost(p);
            for (void* p : c.host_k_pe) if (p) cudaFreeHost(p);
            for (void* p : c.res_kv_cmpr) if (p) cudaFree(p);
            for (void* p : c.res_k_pe) if (p) cudaFree(p);
            for (int32_t* p : c.res_l1_pos) if (p) cudaFree(p);
            c.host_kv_cmpr.clear(); c.host_k_pe.clear();
            c.res_kv_cmpr.clear(); c.res_k_pe.clear(); c.res_l1_pos.clear();
            for (int b = 0; b < n_blocks; ++b) {
                if (!c.is_ring[(std::size_t) b]) { c.kv_cmpr[(std::size_t) b] = nullptr; c.k_pe[(std::size_t) b] = nullptr; }
            }
            std::fprintf(stderr, "hy4_flash: --kv-resident allocation failed, falling back to VRAM KV\n");
        }
    }

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (elastic && n_swa < n_blocks) {
        int dev_id = 0;
        cudaGetDevice(&dev_id);
        const vmm_kv::VmmCaps caps = vmm_kv::probe_vmm_caps(dev_id);
        if (caps.vmm_supported && caps.min_granularity > 0) {
            std::size_t vfree = 0, vtotal = 0;
            (void) cudaMemGetInfo(&vfree, &vtotal);
            const int n_sparse = n_blocks - n_swa;
            // C7 Elastic VMM: start at minimal 1-chunk floor (256 tok = 2 MiB/region, maximizing
            // startup VRAM reclamation and honoring kv_cache_shrink(c, 256) == init_mapped) and
            // grow along the 16K -> 32K -> 64K -> 131K staircase on demand with 0 base-pointer change!
            const int initial_tok = max_tokens < 256 ? max_tokens : 256;

            auto* st = new KvCache::VmmState();
            st->initial_tokens = initial_tok;
            st->block_to_sparse.assign((std::size_t) n_blocks, -1);
            int sidx = 0;
            for (int b = 0; b < n_blocks; ++b) {
                if (!c.is_ring[(std::size_t) b]) st->block_to_sparse[(std::size_t) b] = sidx++;
            }
            vmm_kv::ElasticVmmConfig vcfg{};
            vcfg.n_sparse_blocks = n_sparse;
            vcfg.kv_lora = kv_lora;
            vcfg.n_rot = n_rot;
            vcfg.max_tokens = max_tokens;
            vcfg.initial_tokens = initial_tok;
            vcfg.format = format;
            vcfg.include_indexer_pool = false;
            std::string verr;
            if (st->arena.init(vcfg, verr, dev_id) && st->arena.is_vmm_active()) {
                for (int b = 0; b < n_blocks; ++b) {
                    const int sp = st->block_to_sparse[(std::size_t) b];
                    if (sp >= 0) {
                        c.kv_cmpr[(std::size_t) b] = st->arena.kv_cmpr(sp);
                        c.k_pe[(std::size_t) b] = st->arena.k_pe(sp);
                    }
                }
                c.vmm = st;
                c.elastic = true;
                std::fprintf(stderr,
                             "HY4_FLASH_KV_ELASTIC enabled: %s, %d VMM blocks x %d max_pos (init %d tok, gran %zu MiB, "
                             "mapped %.1f MiB / %.1f MiB virtual, reclaimed %.1f MiB)\n",
                             kv_format_name(format), n_sparse, max_tokens, initial_tok,
                             st->arena.granularity() >> 20,
                             double(st->arena.mapped_physical_bytes()) / (1024.0 * 1024.0),
                             double(st->arena.reserved_virtual_bytes()) / (1024.0 * 1024.0),
                             double(st->arena.reclaimed_vs_upfront_bytes()) / (1024.0 * 1024.0));
            } else {
                delete st;
                std::fprintf(stderr, "hy4_flash: --elastic VMM init declined (%s), falling back to cudaMalloc\n",
                             verr.c_str());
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
    c.ring_valid_lo = 0;
    c.rb_base = -1;
    c.rb_count = 0;
    const auto st = static_cast<cudaStream_t>(stream);
    for (int b = 0; b < c.n_blocks; ++b) {
        if (c.block_is_ring(b)) {
            const int cap = c.block_cap[(std::size_t) b];
            fill_i32_k<<<(cap + 255) / 256, 256, 0, st>>>(c.ring_kv_pos[(std::size_t) b], cap, KvCache::kInvalidPos);
        } else if (c.resident_streaming && c.res_l1_cells > 0 &&
                   (std::size_t) b < c.res_l1_pos.size() && c.res_l1_pos[(std::size_t) b] != nullptr) {
            fill_i32_k<<<(c.res_l1_cells + 255) / 256, 256, 0, st>>>(
                c.res_l1_pos[(std::size_t) b], c.res_l1_cells, KvCache::kInvalidPos);
        }
    }
    for (int i = 0; i < KvCache::kDflySlabLayers; ++i) {
        c.dfly_slab_n[i] = 0;
        c.dfly_slab_anchor_pos[i] = -1;
    }
    // M9: Wait for GPU ring-clear kernels before shrinking elastic VMM backing or returning to caller.
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    if (c.elastic && c.vmm != nullptr) {
        kv_cache_shrink(c, 256);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool kv_cache_swa_truncate(KvCache& c, int keep_len, void* stream) {
    c.rb_base = -1;
    c.rb_count = 0;
    if (keep_len <= 0) c.ring_valid_lo = 0;
    const auto st = static_cast<cudaStream_t>(stream);
    for (int b = 0; b < c.n_blocks; ++b) {
        if (c.block_is_ring(b)) {
            const int cap = c.block_cap[(std::size_t) b];
            truncate_ring_pos_k<<<(cap + 255) / 256, 256, 0, st>>>(
                c.ring_kv_pos[(std::size_t) b], cap, keep_len, KvCache::kInvalidPos);
        } else if (c.resident_streaming && c.res_l1_cells > 0 &&
                   (std::size_t) b < c.res_l1_pos.size() && c.res_l1_pos[(std::size_t) b] != nullptr) {
            truncate_ring_pos_k<<<(c.res_l1_cells + 255) / 256, 256, 0, st>>>(
                c.res_l1_pos[(std::size_t) b], c.res_l1_cells, keep_len, KvCache::kInvalidPos);
        }
    }
    for (int i = 0; i < KvCache::kDflySlabLayers; ++i) {
        if (c.dfly_slab_anchor_pos[i] >= keep_len) {
            c.dfly_slab_n[i] = 0;
            c.dfly_slab_anchor_pos[i] = -1;
        }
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
    const int ring_cap = c.block_is_ring(block) ? c.block_cap[(std::size_t) block]
                                                : (c.ssd_spill ? c.ssd_ram_cells : 0);
    int32_t* ring_pos = c.block_is_ring(block) ? c.ring_kv_pos[(std::size_t) block] : nullptr;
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
    if (c.resident_streaming && !c.block_is_ring(block) && static_cast<std::size_t>(block) < c.res_kv_cmpr.size() &&
        c.res_kv_cmpr[(std::size_t) block] != nullptr && n_tok > 0) {
        const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, c.format, c.n_rot);
        const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, c.format);
        mirror_resident_rows_k<<<(unsigned) n_tok, 256, 0, st>>>(
            static_cast<const unsigned char*>(c.kv_cmpr[(std::size_t) block]),
            static_cast<const unsigned char*>(c.k_pe[(std::size_t) block]),
            static_cast<unsigned char*>(c.res_kv_cmpr[(std::size_t) block]),
            static_cast<unsigned char*>(c.res_k_pe[(std::size_t) block]),
            c.res_l1_pos[(std::size_t) block],
            lat_rb, pe_rb, d_at, 0, n_tok, c.res_l0_cells, c.res_l1_cells,
            c.ssd_spill ? c.ssd_ram_cells : 0);
        // E12: Flush newly written sparse KV rows to SSD backing file when ssd_spill is active.
        if (c.ssd_spill && c.ssd != nullptr && c.ssd->block_to_sparse[(std::size_t) block] >= 0) {
            int32_t h_at = 0;
            if (cudaStreamSynchronize(st) == cudaSuccess &&
                cudaMemcpy(&h_at, d_at, sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
                const int sp_i = c.ssd->block_to_sparse[(std::size_t) block];
                std::vector<unsigned char> row_buf(c.ssd->row_bytes);
                for (int t = 0; t < n_tok; ++t) {
                    const int p = h_at + t;
                    const int hslot = p % c.ssd_ram_cells;
                    std::memcpy(row_buf.data(),
                                static_cast<const unsigned char*>(c.host_kv_cmpr[(std::size_t) block]) + (std::size_t) hslot * lat_rb,
                                lat_rb);
                    std::memcpy(row_buf.data() + lat_rb,
                                static_cast<const unsigned char*>(c.host_k_pe[(std::size_t) block]) + (std::size_t) hslot * pe_rb,
                                pe_rb);
                    (void) c.ssd->pwrite_at(c.ssd->row_offset(sp_i, p), row_buf.data(), c.ssd->row_bytes);
                }
                g_kv_ssd_pages_written.fetch_add(static_cast<uint64_t>((n_tok + 3) / 4), std::memory_order_relaxed);
            }
        }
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
    const int ring_cap = c.block_is_ring(block) ? c.block_cap[(std::size_t) block]
                                                : (c.ssd_spill ? c.ssd_ram_cells : 0);
    int32_t* ring_pos = c.block_is_ring(block) ? c.ring_kv_pos[(std::size_t) block] : nullptr;
    const long long q_warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;

    // --kv-resident bulk prompt DMA unstage (T > 1): write to compact one-layer VRAM stage first,
    // then flush to authoritative pinned host RAM via one stream-ordered D2H DMA + D2D mirror to L0/L1.
    const bool use_bulk_stage = c.resident_streaming && !c.block_is_ring(block) && !c.ssd_spill && n_tok > 1 &&
                                static_cast<std::size_t>(block) < c.host_kv_cmpr.size() &&
                                c.host_kv_cmpr[(std::size_t) block] != nullptr;
    const int eff_ring_cap = c.block_is_ring(block) ? ring_cap : (c.ssd_spill ? c.ssd_ram_cells : 0);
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
            eff_ring_cap, ring_pos);
        if (c.sm120_planar_q8 && static_cast<std::size_t>(block) < c.sm120_q8_codes.size() && c.sm120_q8_codes[(std::size_t) block]) {
            const long long pq_w = (long long) ((c.kv_lora + c.n_rot) / 32) * n_tok;
            append_sm120_planar_q8_k<<<blocks(pq_w * 32), threads, 0, st>>>(
                static_cast<std::int8_t*>(c.sm120_q8_codes[(std::size_t) block]),
                static_cast<__half*>(c.sm120_q8_scales[(std::size_t) block]),
                kv_cmpr, c.kv_lora, k_pe, c.n_rot, n_tok, nullptr, at, eff_ring_cap);
        }
    } else if (c.format == kKvQ5) {
        append_quant_pair_k<kKvQ5><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            eff_ring_cap, ring_pos);
    } else if (c.format == kKvQ4) {
        append_quant_pair_k<kKvQ4><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            eff_ring_cap, ring_pos);
    } else if (c.format == kKvNvfp4) {
        append_quant_pair_k<kKvNvfp4><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            eff_ring_cap, ring_pos);
    } else if (c.format == kKvFp8) {
        append_fp8_pair_k<<<blocks((long long) n_tok * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<float*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            eff_ring_cap, ring_pos);
    } else if (c.fp16) {
        append_pair_k<__half><<<blocks(both), threads, 0, st>>>(
            static_cast<__half*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            eff_ring_cap, ring_pos);
    } else {
        append_pair_k<float><<<blocks(both), threads, 0, st>>>(
            static_cast<float*>(dst_lat), kv_cmpr, c.kv_lora,
            static_cast<float*>(dst_pe), k_pe, c.n_rot, n_tok, nullptr, write_at,
            eff_ring_cap, ring_pos);
    }
    if (c.resident_streaming && !c.block_is_ring(block) && n_tok > 0) {
        const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, c.format, c.n_rot);
        const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, c.format);
        if (dst_lat == c.res_stage_lat) {
            // Stream-ordered bulk D2H unstage to authoritative pinned host + mirror L0 prefix & L1 tail ring.
            cudaMemcpyAsync(static_cast<unsigned char*>(c.host_kv_cmpr[(std::size_t) block]) + (std::size_t) at * lat_rb,
                            c.res_stage_lat, (std::size_t) n_tok * lat_rb, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(static_cast<unsigned char*>(c.host_k_pe[(std::size_t) block]) + (std::size_t) at * pe_rb,
                            c.res_stage_pe, (std::size_t) n_tok * pe_rb, cudaMemcpyDeviceToHost, st);
            if (at < c.res_l0_cells) {
                const int rT = std::min(n_tok, c.res_l0_cells - at);
                cudaMemcpyAsync(static_cast<unsigned char*>(c.res_kv_cmpr[(std::size_t) block]) + (std::size_t) at * lat_rb,
                                c.res_stage_lat, (std::size_t) rT * lat_rb, cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(static_cast<unsigned char*>(c.res_k_pe[(std::size_t) block]) + (std::size_t) at * pe_rb,
                                c.res_stage_pe, (std::size_t) rT * pe_rb, cudaMemcpyDeviceToDevice, st);
            }
            if (c.res_l1_cells > 0 && at + n_tok > c.res_l0_cells) {
                const int beg = std::max(at, std::max(c.res_l0_cells, at + n_tok - c.res_l1_cells));
                const int cnt = (at + n_tok) - beg;
                if (cnt > 0) {
                    mirror_resident_rows_k<<<(unsigned) cnt, 256, 0, st>>>(
                        static_cast<const unsigned char*>(c.kv_cmpr[(std::size_t) block]),
                        static_cast<const unsigned char*>(c.k_pe[(std::size_t) block]),
                        static_cast<unsigned char*>(c.res_kv_cmpr[(std::size_t) block]),
                        static_cast<unsigned char*>(c.res_k_pe[(std::size_t) block]),
                        c.res_l1_pos[(std::size_t) block],
                        lat_rb, pe_rb, nullptr, beg, cnt, c.res_l0_cells, c.res_l1_cells, 0);
                }
            }
        } else {
            mirror_resident_rows_k<<<(unsigned) n_tok, 256, 0, st>>>(
                static_cast<const unsigned char*>(c.kv_cmpr[(std::size_t) block]),
                static_cast<const unsigned char*>(c.k_pe[(std::size_t) block]),
                static_cast<unsigned char*>(c.res_kv_cmpr[(std::size_t) block]),
                static_cast<unsigned char*>(c.res_k_pe[(std::size_t) block]),
                c.res_l1_pos[(std::size_t) block],
                lat_rb, pe_rb, nullptr, at, n_tok, c.res_l0_cells, c.res_l1_cells,
                c.ssd_spill ? c.ssd_ram_cells : 0);
            if (c.ssd_spill && c.ssd != nullptr && c.ssd->block_to_sparse[(std::size_t) block] >= 0) {
                if (cudaStreamSynchronize(st) == cudaSuccess) {
                    const int sp_i = c.ssd->block_to_sparse[(std::size_t) block];
                    std::vector<unsigned char> row_buf(c.ssd->row_bytes);
                    for (int t = 0; t < n_tok; ++t) {
                        const int p = at + t;
                        const int hslot = p % c.ssd_ram_cells;
                        std::memcpy(row_buf.data(),
                                    static_cast<const unsigned char*>(c.host_kv_cmpr[(std::size_t) block]) + (std::size_t) hslot * lat_rb,
                                    lat_rb);
                        std::memcpy(row_buf.data() + lat_rb,
                                    static_cast<const unsigned char*>(c.host_k_pe[(std::size_t) block]) + (std::size_t) hslot * pe_rb,
                                    pe_rb);
                        (void) c.ssd->pwrite_at(c.ssd->row_offset(sp_i, p), row_buf.data(), c.ssd->row_bytes);
                    }
                    g_kv_ssd_pages_written.fetch_add(static_cast<uint64_t>((n_tok + 3) / 4), std::memory_order_relaxed);
                }
            }
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        err = "kv_cache_append: the copy failed at block " + std::to_string(block);
        return false;
    }
    return true;
}

KvResident3ZoneStats kv_resident_3zone_stats() {
    return KvResident3ZoneStats{
        g_kv3z_gather_calls.load(std::memory_order_relaxed),
        g_kv3z_dfly_slab_hits.load(std::memory_order_relaxed),
        g_kv3z_l0_l1_rows.load(std::memory_order_relaxed),
        g_kv3z_pcie_rows.load(std::memory_order_relaxed),
        g_kv_ssd_pages_written.load(std::memory_order_relaxed),
        g_kv_ssd_pages_fetched.load(std::memory_order_relaxed),
        g_kv_ssd_bytes_read.load(std::memory_order_relaxed),
    };
}

bool kv_cache_3zone_gather(KvCache& c, int block, const int32_t* sel_slots, int n_sel, int active_len,
                           const void*& out_lat, const void*& out_pe, const int32_t*& out_pos, int& out_n_kv,
                           void* stream, int dfly_anchor_pos) {
    if (!c.resident_streaming || c.block_is_ring(block) || sel_slots == nullptr || n_sel <= 0 ||
        n_sel > c.gather_cap || c.gather_lat == nullptr) {
        return false;
    }
    const int dfly_i = (dfly_anchor_pos >= 0 && n_sel <= KvCache::kGatherCap) ? kv_dfly_slab_index(block) : -1;
    const bool use_dfly_slab = (dfly_i >= 0 && c.dfly_slab_lat[dfly_i] != nullptr);
    void* dst_lat = use_dfly_slab ? c.dfly_slab_lat[dfly_i] : c.gather_lat;
    void* dst_pe = use_dfly_slab ? c.dfly_slab_pe[dfly_i] : c.gather_pe;
    int32_t* dst_pos = use_dfly_slab ? c.dfly_slab_pos[dfly_i] : c.gather_pos;

    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, c.format, c.n_rot);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, c.format);
    const auto st = static_cast<cudaStream_t>(stream);

    const unsigned char* ssd_lat_dev = nullptr;
    const unsigned char* ssd_pe_dev = nullptr;
    const int32_t* ssd_map_dev = nullptr;
    if (c.ssd_spill && c.ssd != nullptr && c.ssd->block_to_sparse[(std::size_t) block] >= 0) {
        const int sp_i = c.ssd->block_to_sparse[(std::size_t) block];
        if (cudaMemcpyAsync(c.ssd->host_sel_buf, sel_slots, (std::size_t) n_sel * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            return false;
        }
        int fetched_rows = 0;
        uint64_t pages_read = 0;
        uint64_t bytes_read = 0;
        const int ram_lo = std::max(0, active_len - c.ssd_ram_cells);
        std::vector<unsigned char> page_buf(4u * c.ssd->row_bytes);
        int i = 0;
        while (i < n_sel) {
            const int p = c.ssd->host_sel_buf[i];
            if (p < 0 || p >= active_len || p < c.res_l0_cells || p >= ram_lo) {
                c.ssd->host_map_buf[i++] = -1;
                continue;
            }
            // Coalesce contiguous 4-token DSA pool page [p .. p + run) into ONE pread()!
            int run = 1;
            while (run < 4 && (i + run) < n_sel && c.ssd->host_sel_buf[i + run] == p + run &&
                   (p + run) < ram_lo && (p + run) < active_len) {
                ++run;
            }
            const std::size_t nbytes = static_cast<std::size_t>(run) * c.ssd->row_bytes;
            if (!c.ssd->pread_at(c.ssd->row_offset(sp_i, p), page_buf.data(), nbytes)) return false;
            ++pages_read;
            bytes_read += nbytes;
            for (int r = 0; r < run; ++r) {
                const int fslot = fetched_rows++;
                std::memcpy(static_cast<unsigned char*>(c.ssd->fetch_host_lat) + (std::size_t) fslot * lat_rb,
                            page_buf.data() + (std::size_t) r * c.ssd->row_bytes, lat_rb);
                std::memcpy(static_cast<unsigned char*>(c.ssd->fetch_host_pe) + (std::size_t) fslot * pe_rb,
                            page_buf.data() + (std::size_t) r * c.ssd->row_bytes + lat_rb, pe_rb);
                c.ssd->host_map_buf[i + r] = fslot;
            }
            i += run;
        }
        if (cudaMemcpyAsync(c.ssd->fetch_slot_map, c.ssd->host_map_buf, (std::size_t) n_sel * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        if (pages_read > 0) {
            g_kv_ssd_pages_fetched.fetch_add(pages_read, std::memory_order_relaxed);
            g_kv_ssd_bytes_read.fetch_add(bytes_read, std::memory_order_relaxed);
        }
        ssd_lat_dev = static_cast<const unsigned char*>(c.ssd->fetch_dev_lat);
        ssd_pe_dev = static_cast<const unsigned char*>(c.ssd->fetch_dev_pe);
        ssd_map_dev = c.ssd->fetch_slot_map;
    }

    kv_3zone_gather_k<<<(unsigned) n_sel, 128, 0, st>>>(
        static_cast<const unsigned char*>(c.res_kv_cmpr[(std::size_t) block]),
        static_cast<const unsigned char*>(c.res_k_pe[(std::size_t) block]),
        c.res_l1_pos[(std::size_t) block],
        static_cast<const unsigned char*>(c.kv_cmpr[(std::size_t) block]),
        static_cast<const unsigned char*>(c.k_pe[(std::size_t) block]),
        ssd_lat_dev, ssd_pe_dev, ssd_map_dev,
        sel_slots, n_sel,
        static_cast<unsigned char*>(dst_lat),
        static_cast<unsigned char*>(dst_pe),
        dst_pos,
        lat_rb, pe_rb, c.res_l0_cells, c.res_l1_cells,
        c.ssd_spill ? c.ssd_ram_cells : 0, active_len);
    if (cudaGetLastError() != cudaSuccess) return false;

    g_kv3z_gather_calls.fetch_add(1, std::memory_order_relaxed);
    if (use_dfly_slab) {
        c.dfly_slab_n[dfly_i] = n_sel;
        c.dfly_slab_anchor_pos[dfly_i] = dfly_anchor_pos;
    }
    out_lat = dst_lat;
    out_pe = dst_pe;
    out_pos = dst_pos;
    out_n_kv = n_sel;
    return true;
}

bool kv_cache_3zone_gather_batch(KvCache& c, int block, const int32_t* sel_slots, int n_sel, int n_tok,
                                 int active_len, int dfly_anchor_pos,
                                 const void*& out_lat, const void*& out_pe, const int32_t*& out_pos,
                                 const int32_t*& out_sel_local, const int32_t*& out_pq_n_kv, int& out_stride,
                                 void* stream) {
    if (!c.resident_streaming || c.block_is_ring(block) || sel_slots == nullptr || n_sel <= 0 ||
        n_tok < 2 || n_tok > 8 || n_sel > KvCache::kGatherCap ||
        n_sel * n_tok > c.gather_cap || c.gather_lat == nullptr || c.gather_ht_key == nullptr) {
        return false;
    }
    const int total_sel = n_sel * n_tok;
    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, c.format, c.n_rot);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, c.format);
    const auto st = static_cast<cudaStream_t>(stream);

    // 1. Deduplicate sel[0..total_sel) into unique_pos[0..n_unique) + sel_local[0..total_sel) (zero host sync!).
    kv_3zone_dedup_clear_k<<<(KvCache::kGatherHashSize + 255) / 256, 256, 0, st>>>(
        c.gather_ht_key, c.gather_n_unique);
    kv_3zone_dedup_insert_k<<<(total_sel + 255) / 256, 256, 0, st>>>(
        sel_slots, total_sel, active_len, c.gather_ht_key, c.gather_ht_val,
        c.gather_unique, c.gather_n_unique, c.gather_cap);
    kv_3zone_dedup_remap_k<<<(total_sel + 255) / 256, 256, 0, st>>>(
        sel_slots, total_sel, active_len, c.gather_ht_key, c.gather_ht_val, c.gather_sel_local);

    const unsigned char* ssd_lat_dev = nullptr;
    const unsigned char* ssd_pe_dev = nullptr;
    const int32_t* ssd_map_dev = nullptr;
    if (c.ssd_spill && c.ssd != nullptr && c.ssd->block_to_sparse[(std::size_t) block] >= 0) {
        const int sp_i = c.ssd->block_to_sparse[(std::size_t) block];
        int32_t h_n_u = 0;
        if (cudaMemcpyAsync(&h_n_u, c.gather_n_unique, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            return false;
        }
        h_n_u = std::min(h_n_u, c.gather_cap);
        if (h_n_u > 0) {
            if (cudaMemcpyAsync(c.ssd->host_sel_buf, c.gather_unique, (std::size_t) h_n_u * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                return false;
            }
            int fetched_rows = 0;
            uint64_t pages_read = 0;
            uint64_t bytes_read = 0;
            const int ram_lo = std::max(0, active_len - c.ssd_ram_cells);
            std::vector<unsigned char> page_buf(4u * c.ssd->row_bytes);
            int i = 0;
            while (i < h_n_u) {
                const int p = c.ssd->host_sel_buf[i];
                if (p < 0 || p >= active_len || p < c.res_l0_cells || p >= ram_lo) {
                    c.ssd->host_map_buf[i++] = -1;
                    continue;
                }
                int run = 1;
                while (run < 4 && (i + run) < h_n_u && c.ssd->host_sel_buf[i + run] == p + run &&
                       (p + run) < ram_lo && (p + run) < active_len) {
                    ++run;
                }
                const std::size_t nbytes = static_cast<std::size_t>(run) * c.ssd->row_bytes;
                if (!c.ssd->pread_at(c.ssd->row_offset(sp_i, p), page_buf.data(), nbytes)) return false;
                ++pages_read;
                bytes_read += nbytes;
                for (int r = 0; r < run; ++r) {
                    const int fslot = fetched_rows++;
                    std::memcpy(static_cast<unsigned char*>(c.ssd->fetch_host_lat) + (std::size_t) fslot * lat_rb,
                                page_buf.data() + (std::size_t) r * c.ssd->row_bytes, lat_rb);
                    std::memcpy(static_cast<unsigned char*>(c.ssd->fetch_host_pe) + (std::size_t) fslot * pe_rb,
                                page_buf.data() + (std::size_t) r * c.ssd->row_bytes + lat_rb, pe_rb);
                    c.ssd->host_map_buf[i + r] = fslot;
                }
                i += run;
            }
            if (cudaMemcpyAsync(c.ssd->fetch_slot_map, c.ssd->host_map_buf, (std::size_t) h_n_u * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess) {
                return false;
            }
            if (pages_read > 0) {
                g_kv_ssd_pages_fetched.fetch_add(pages_read, std::memory_order_relaxed);
                g_kv_ssd_bytes_read.fetch_add(bytes_read, std::memory_order_relaxed);
            }
            ssd_lat_dev = static_cast<const unsigned char*>(c.ssd->fetch_dev_lat);
            ssd_pe_dev = static_cast<const unsigned char*>(c.ssd->fetch_dev_pe);
            ssd_map_dev = c.ssd->fetch_slot_map;
        }
    }

    // 2. Coalesced uint4 3-zone gather of ONLY the deduplicated unique rows (1x PCIe transfer for all 32 heads x nt!).
    kv_3zone_gather_unique_k<<<512u, 128u, 0, st>>>(
        static_cast<const unsigned char*>(c.res_kv_cmpr[(std::size_t) block]),
        static_cast<const unsigned char*>(c.res_k_pe[(std::size_t) block]),
        c.res_l1_pos[(std::size_t) block],
        static_cast<const unsigned char*>(c.kv_cmpr[(std::size_t) block]),
        static_cast<const unsigned char*>(c.k_pe[(std::size_t) block]),
        ssd_lat_dev, ssd_pe_dev, ssd_map_dev,
        c.gather_unique, c.gather_n_unique, c.gather_cap,
        static_cast<unsigned char*>(c.gather_lat),
        static_cast<unsigned char*>(c.gather_pe),
        c.gather_pos,
        lat_rb, pe_rb, c.res_l0_cells, c.res_l1_cells,
        c.ssd_spill ? c.ssd_ram_cells : 0, active_len);

    // 3. Mirror token (n_tok - 1)'s selected rows into the 6.8 MiB DFly VRAM slab on layers {25,29,33,37,41}!
    const int dfly_i = (dfly_anchor_pos >= 0) ? kv_dfly_slab_index(block) : -1;
    if (dfly_i >= 0 && c.dfly_slab_lat[dfly_i] != nullptr) {
        kv_3zone_copy_dfly_slab_k<<<(unsigned) n_sel, 128u, 0, st>>>(
            static_cast<const unsigned char*>(c.gather_lat),
            static_cast<const unsigned char*>(c.gather_pe),
            c.gather_pos,
            c.gather_sel_local + (std::size_t) (n_tok - 1) * n_sel, n_sel,
            static_cast<unsigned char*>(c.dfly_slab_lat[dfly_i]),
            static_cast<unsigned char*>(c.dfly_slab_pe[dfly_i]),
            c.dfly_slab_pos[dfly_i],
            lat_rb, pe_rb);
        c.dfly_slab_n[dfly_i] = n_sel;
        c.dfly_slab_anchor_pos[dfly_i] = dfly_anchor_pos;
    }

    if (cudaGetLastError() != cudaSuccess) return false;
    g_kv3z_gather_calls.fetch_add(1, std::memory_order_relaxed);
    out_lat = c.gather_lat;
    out_pe = c.gather_pe;
    out_pos = c.gather_pos;
    out_sel_local = c.gather_sel_local;
    out_pq_n_kv = c.gather_pq_n_kv;
    out_stride = c.gather_cap;
    return true;
}

bool kv_cache_dfly_slab_bind(KvCache& c, int block, int dfly_idx, int source_pos, int a, int w,
                             const int32_t* ctx_sel, int n_ctx,
                             const void*& out_lat, const void*& out_pe, const int32_t*& out_pos, int& out_n_kv,
                             void* stream) {
    if (!c.resident_streaming || dfly_idx < 0 || dfly_idx >= KvCache::kDflySlabLayers ||
        c.dfly_slab_lat[dfly_idx] == nullptr || n_ctx <= 0 || n_ctx + w > KvCache::kGatherCap) {
        return false;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, c.format, c.n_rot);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, c.format);

    // Zero-PCIe hit if the target layer just populated this DFly VRAM slab for `source_pos`!
    // Otherwise, run ONE coalesced 3-zone gather into this DFly VRAM slab (eliminating 32*w scattered PCIe reads!).
    if (c.dfly_slab_anchor_pos[dfly_idx] != source_pos || c.dfly_slab_n[dfly_idx] != n_ctx) {
        if (ctx_sel == nullptr) return false;
        const void* tmp_l = nullptr;
        const void* tmp_p = nullptr;
        const int32_t* tmp_pos = nullptr;
        int tmp_n = 0;
        if (!kv_cache_3zone_gather(c, block, ctx_sel, n_ctx, a, tmp_l, tmp_p, tmp_pos, tmp_n, stream, source_pos)) {
            return false;
        }
    }
    kv_dfly_slab_append_tail_k<<<(unsigned) w, 128, 0, st>>>(
        static_cast<const unsigned char*>(c.res_kv_cmpr[(std::size_t) block]),
        static_cast<const unsigned char*>(c.res_k_pe[(std::size_t) block]),
        c.res_l1_pos[(std::size_t) block],
        static_cast<const unsigned char*>(c.kv_cmpr[(std::size_t) block]),
        static_cast<const unsigned char*>(c.k_pe[(std::size_t) block]),
        static_cast<unsigned char*>(c.dfly_slab_lat[dfly_idx]),
        static_cast<unsigned char*>(c.dfly_slab_pe[dfly_idx]),
        c.dfly_slab_pos[dfly_idx],
        lat_rb, pe_rb, a, w, n_ctx, c.res_l0_cells, c.res_l1_cells,
        c.ssd_spill ? c.ssd_ram_cells : 0);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_kv3z_dfly_slab_hits.fetch_add(1, std::memory_order_relaxed);
    out_lat = c.dfly_slab_lat[dfly_idx];
    out_pe = c.dfly_slab_pe[dfly_idx];
    out_pos = c.dfly_slab_pos[dfly_idx];
    out_n_kv = n_ctx + w;
    return true;
}

bool kv_ssd_spill_selftest(std::string& err) {
    // End-to-end E12 + W2-2 parity test: write 512 tokens into Q8_0 KV with L0=64, L1=64, ssd_ram=128
    // so tokens [64..384) are EVICTED from both VRAM L0/L1 and Host RAM ring and live ONLY on SSD!
    // Gather DSA selection spanning L0 + cold SSD + L1 and verify 100% byte-exact match against full-VRAM KV!
    constexpr int kBlocks = 1, kLora = 512, kRot = 64, kMaxTok = 512, kRes = 128;
    const std::vector<uint8_t> no_swa(kBlocks, 0);
    KvCache ref_kv, ssd_kv;
    if (!kv_cache_init_swa(ref_kv, kBlocks, kLora, kRot, kMaxTok, kKvQ8, no_swa, 0, err, false, 0)) return false;
    if (!kv_cache_init_swa(ssd_kv, kBlocks, kLora, kRot, kMaxTok, kKvQ8, no_swa, 0, err, false, kRes, true)) return false;
    // Shrink ssd_ram_cells to 128 so [64..384) is strictly SSD-only!
    ssd_kv.ssd_ram_cells = 128;

    std::vector<float> h_lat((std::size_t) kMaxTok * kLora), h_pe((std::size_t) kMaxTok * kRot);
    for (int t = 0; t < kMaxTok; ++t) {
        for (int i = 0; i < kLora; ++i) h_lat[(std::size_t) t * kLora + i] = std::sin(0.013f * (t * 7 + i));
        for (int i = 0; i < kRot; ++i)  h_pe[(std::size_t) t * kRot + i]   = std::cos(0.019f * (t * 5 + i));
    }
    float *d_lat = nullptr, *d_pe = nullptr;
    int32_t* d_sel = nullptr;
    if (cudaMalloc(&d_lat, h_lat.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_pe, h_pe.size() * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_pe, h_pe.data(), h_pe.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (d_lat) cudaFree(d_lat);
        if (d_pe) cudaFree(d_pe);
        err = "kv_ssd_spill_selftest: alloc failed";
        return false;
    }
    for (int pos = 0; pos < kMaxTok; pos += 64) {
        if (!kv_cache_append(ref_kv, 0, pos, d_lat + (std::size_t) pos * kLora, d_pe + (std::size_t) pos * kRot, 64, err, nullptr) ||
            !kv_cache_append(ssd_kv, 0, pos, d_lat + (std::size_t) pos * kLora, d_pe + (std::size_t) pos * kRot, 64, err, nullptr)) {
            cudaFree(d_lat); cudaFree(d_pe);
            return false;
        }
    }
    // Select 32 cells spanning L0 [0..15], strictly SSD-only [120..127] & [240..247], and L1 [504..511]!
    const std::vector<int32_t> sel = {
        0, 1, 2, 3, 12, 13, 14, 15,
        120, 121, 122, 123, 240, 241, 242, 243,
        244, 245, 246, 247, 300, 301, 302, 303,
        504, 505, 506, 507, 508, 509, 510, 511
    };
    const uint64_t before_pages = g_kv_ssd_pages_fetched.load(std::memory_order_relaxed);
    if (cudaMalloc(&d_sel, sel.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaMemcpy(d_sel, sel.data(), sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_lat); cudaFree(d_pe); if (d_sel) cudaFree(d_sel);
        err = "kv_ssd_spill_selftest: d_sel alloc failed";
        return false;
    }
    const void *g_lat = nullptr, *g_pe = nullptr;
    const int32_t* g_pos = nullptr;
    int g_n = 0;
    const bool ok = kv_cache_3zone_gather(ssd_kv, 0, d_sel, (int) sel.size(), kMaxTok, g_lat, g_pe, g_pos, g_n, nullptr);
    const std::size_t lat_rb = kv_cache_lat_row_bytes(kLora, kKvQ8, kRot);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(kRot, kKvQ8);
    std::vector<unsigned char> got_lat(sel.size() * lat_rb), got_pe(sel.size() * pe_rb);
    std::vector<unsigned char> ref_all_lat((std::size_t) kMaxTok * lat_rb), ref_all_pe((std::size_t) kMaxTok * pe_rb);
    std::vector<int32_t> got_pos(sel.size());
    bool match = ok && g_n == (int) sel.size() &&
                 cudaDeviceSynchronize() == cudaSuccess &&
                 cudaMemcpy(got_lat.data(), g_lat, got_lat.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(got_pe.data(), g_pe, got_pe.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(got_pos.data(), g_pos, got_pos.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(ref_all_lat.data(), ref_kv.kv_cmpr[0], ref_all_lat.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                 cudaMemcpy(ref_all_pe.data(), ref_kv.k_pe[0], ref_all_pe.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (match) {
        for (std::size_t i = 0; i < sel.size(); ++i) {
            const int p = sel[i];
            if (got_pos[i] != p ||
                std::memcmp(got_lat.data() + i * lat_rb, ref_all_lat.data() + (std::size_t) p * lat_rb, lat_rb) != 0 ||
                std::memcmp(got_pe.data() + i * pe_rb, ref_all_pe.data() + (std::size_t) p * pe_rb, pe_rb) != 0) {
                match = false;
                err = "kv_ssd_spill_selftest: byte mismatch at logical pos " + std::to_string(p);
                break;
            }
        }
    }
    const uint64_t after_pages = g_kv_ssd_pages_fetched.load(std::memory_order_relaxed);
    if (match && after_pages <= before_pages) {
        match = false;
        err = "kv_ssd_spill_selftest: expected SSD pages fetched > 0";
    }
    cudaFree(d_lat); cudaFree(d_pe); cudaFree(d_sel);
    return match;
}

}  // namespace strata::hy4_flash
