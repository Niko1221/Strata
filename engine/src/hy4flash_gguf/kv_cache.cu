// src/hy4flash_gguf/kv_cache.cu - the latent KV cache with 30x512 SWA ring buffers,
// prompt-tile staging and compact speculative rollback journal.
#include "strata/hy4flash_gguf/kv_cache.hpp"

#include "strata/kernels/pdl.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

namespace strata::hy4_flash {

namespace {

void free_cache_buffers(KvCache& c) {
    for (void* p : c.kv_cmpr)
        if (p) cudaFree(p);
    for (void* p : c.k_pe)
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
           (kv_cache_lat_row_bytes(kv_lora, format) + kv_cache_pe_row_bytes(n_rot, format));
}

std::size_t kv_cache_bytes_swa(int n_blocks, int n_swa_blocks, int sliding_window, int kv_lora, int n_rot,
                               int max_tokens, int format) {
    if (n_blocks <= 0 || max_tokens <= 0) return 0;
    const int swa_cap = sliding_window > 0 ? sliding_window + KvCache::kSwaVerifyMargin : max_tokens;
    const int active_swa = (sliding_window > 0 && max_tokens > swa_cap) ? std::min(n_blocks, std::max(0, n_swa_blocks)) : 0;
    const int sparse = n_blocks - active_swa;
    const std::size_t row = kv_cache_lat_row_bytes(kv_lora, format) + kv_cache_pe_row_bytes(n_rot, format);
    const std::size_t sparse_bytes = (std::size_t) sparse * (std::size_t) max_tokens * row;
    const std::size_t swa_bytes = (std::size_t) active_swa *
                                  ((std::size_t) swa_cap * (row + sizeof(int32_t)) +
                                   (std::size_t) KvCache::kSwaVerifyMargin * (row + sizeof(int32_t)));
    return sparse_bytes + swa_bytes;
}

int kv_cache_format_default() {
    static const int format = [] {
        if (const char* v = std::getenv("STRATA_HY4_FLASH_KV")) {
            const std::string f(v);
            if (f == "q8_0" || f == "q8" || f == "Q8_0") return (int) kKvQ8;
            if (f == "f16" || f == "fp16" || f == "F16") return (int) kKvF16;
            if (f == "f32" || f == "fp32" || f == "F32") return (int) kKvF32;
            std::fprintf(stderr, "hy4_flash: STRATA_HY4_FLASH_KV=%s is not q8_0, f16 or f32; using f16\n", v);
            return (int) kKvF16;
        }
        const char* v = std::getenv("STRATA_HY4_FLASH_KV_F32");
        if (v != nullptr && std::atoi(v) != 0) return (int) kKvF32;
        return (int) kKvF16;
    }();
    return format;
}

bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, std::string& err) {
    return kv_cache_init(c, n_blocks, kv_lora, n_rot, max_tokens, kv_cache_format_default(), err);
}

bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format,
                   std::string& err) {
    const std::vector<uint8_t> no_swa((std::size_t) std::max(0, n_blocks), 0);
    return kv_cache_init_swa(c, n_blocks, kv_lora, n_rot, max_tokens, format, no_swa, 0, err);
}

bool kv_cache_init_swa(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format,
                       const std::vector<uint8_t>& sliding_mask, int sliding_window, std::string& err) {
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
    c.q8 = format == kKvQ8;
    if (c.q8 && kv_lora % 32 != 0) {
        err = "kv_cache_init: a Q8_0 latent needs kv_lora divisible by 32, not " + std::to_string(kv_lora);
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

    const std::size_t lat_rb = kv_cache_lat_row_bytes(kv_lora, format);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(n_rot, format);
    int n_swa = 0;
    for (int b = 0; b < n_blocks; ++b) {
        const bool ring = ring_cap > 0 && (std::size_t) b < sliding_mask.size() && sliding_mask[(std::size_t) b] != 0;
        const int cap = ring ? ring_cap : max_tokens;
        c.block_cap[(std::size_t) b] = cap;
        c.is_ring[(std::size_t) b] = ring ? 1 : 0;
        if (ring) ++n_swa;
        const std::size_t lat = lat_rb * (std::size_t) cap;
        const std::size_t pe = pe_rb * (std::size_t) cap;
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
    if (c.q8) std::fprintf(stderr, "HY4_FLASH_KV_Q8 enabled: %d blocks x %d positions\n", n_blocks, max_tokens);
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

bool kv_cache_swa_snapshot(KvCache& c, int base, int count, void* stream) {
    if (!c.has_rings() || count <= 0) {
        c.rb_base = -1;
        c.rb_count = 0;
        return true;
    }
    if (count > KvCache::kSwaVerifyMargin) return false;
    const int format = kv_format(c);
    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, format);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, format);
    const auto st = static_cast<cudaStream_t>(stream);
    for (int b = 0; b < c.n_blocks; ++b) {
        if (!c.block_is_ring(b)) continue;
        ring_transfer_k<<<count, 256, 0, st>>>(
            static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) b]),
            static_cast<unsigned char*>(c.k_pe[(std::size_t) b]),
            c.ring_kv_pos[(std::size_t) b],
            static_cast<unsigned char*>(c.rb_lat[(std::size_t) b]),
            static_cast<unsigned char*>(c.rb_pe[(std::size_t) b]),
            c.rb_pos[(std::size_t) b],
            lat_rb, pe_rb, base, 0, count, c.block_cap[(std::size_t) b], 0);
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
    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, format);
    const std::size_t pe_rb = kv_cache_pe_row_bytes(c.n_rot, format);
    const auto st = static_cast<cudaStream_t>(stream);
    for (int b = 0; b < c.n_blocks; ++b) {
        if (!c.block_is_ring(b)) continue;
        ring_transfer_k<<<count, 256, 0, st>>>(
            static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) b]),
            static_cast<unsigned char*>(c.k_pe[(std::size_t) b]),
            c.ring_kv_pos[(std::size_t) b],
            static_cast<unsigned char*>(c.rb_lat[(std::size_t) b]),
            static_cast<unsigned char*>(c.rb_pe[(std::size_t) b]),
            c.rb_pos[(std::size_t) b],
            lat_rb, pe_rb, start_pos, off, count, c.block_cap[(std::size_t) b], 1);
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
    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, format);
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
    if (c.q8) {
        const long long warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;
        append_q8_pair_k<<<blocks(warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.stage_lat), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.stage_pe), k_pe, c.n_rot, n_tok, nullptr, prev, 0, nullptr);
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
    const std::size_t lat_rb = kv_cache_lat_row_bytes(c.kv_lora, format);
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
    if (c.q8) {
        const long long warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;
        launch_pdl(append_q8_pair_k, blocks(warps * 32), threads, 0, st,
                   static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0,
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
    if (c.q8) {
        const long long warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;
        append_q8_pair_k<<<blocks(warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, nullptr, at,
            ring_cap, ring_pos);
    } else if (c.fp16) {
        append_pair_k<__half><<<blocks(both), threads, 0, st>>>(
            static_cast<__half*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, nullptr, at,
            ring_cap, ring_pos);
    } else {
        append_pair_k<float><<<blocks(both), threads, 0, st>>>(
            static_cast<float*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
            static_cast<float*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, nullptr, at,
            ring_cap, ring_pos);
    }
    if (cudaGetLastError() != cudaSuccess) {
        err = "kv_cache_append: the copy failed at block " + std::to_string(block);
        return false;
    }
    return true;
}

}  // namespace strata::hy4_flash
