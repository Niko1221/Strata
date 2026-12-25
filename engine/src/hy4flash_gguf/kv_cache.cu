// src/hy4flash_gguf/kv_cache.cu - the latent KV cache. See include/strata/hy4flash_gguf/kv_cache.hpp.
#include "strata/hy4flash_gguf/kv_cache.hpp"

#include "strata/kernels/pdl.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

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

KvCache::~KvCache() {
    if (vmm != nullptr) {
        delete vmm;
        vmm = nullptr;
        kv_cmpr.clear();
        k_pe.clear();
        return;
    }
    for (void* p : kv_cmpr)
        if (p) cudaFree(p);
    for (void* p : k_pe)
        if (p) cudaFree(p);
}

std::size_t kv_cache_bytes(int n_blocks, int kv_lora, int n_rot, int max_tokens, int format) {
    if (n_blocks <= 0 || max_tokens <= 0) return 0;
    return (std::size_t) n_blocks * (std::size_t) max_tokens *
           (kv_cache_lat_row_bytes(kv_lora, format) + kv_cache_pe_row_bytes(n_rot, format));
}

bool kv_cache_parse_format(const char* name, int& out) {
    if (name == nullptr) return false;
    const std::string f(name);
    if (f == "q8_0" || f == "q8" || f == "Q8_0" || f == "Q8") { out = (int) kKvQ8; return true; }
    if (f == "q5_0" || f == "q5" || f == "Q5_0" || f == "Q5") { out = (int) kKvQ5; return true; }
    if (f == "q4_0" || f == "q4" || f == "Q4_0" || f == "Q4") { out = (int) kKvQ4; return true; }
    if (f == "nvfp4" || f == "NVFP4" || f == "fp4" || f == "FP4") { out = (int) kKvNvfp4; return true; }
    if (f == "f16" || f == "fp16" || f == "F16") { out = (int) kKvF16; return true; }
    if (f == "f32" || f == "fp32" || f == "F32") { out = (int) kKvF32; return true; }
    return false;
}

/// Select latent storage with STRATA_HY4_FLASH_KV.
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

bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, std::string& err) {
    return kv_cache_init(c, n_blocks, kv_lora, n_rot, max_tokens, kv_cache_format_default(), err,
                         kv_cache_elastic_default());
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

    auto grow = [&](std::vector<KvVmmBuf>& vec, std::size_t row_bytes) -> bool {
        const std::size_t need_bytes = (std::size_t) needed_tokens * row_bytes;
        const std::size_t need_chunks = (need_bytes + st.gran - 1) / st.gran;
        for (auto& b : vec) {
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
                cudaMemset(reinterpret_cast<void*>(b.base + ci * st.gran), 0, st.gran);
                b.handles.push_back(h);
                ++b.mapped_chunks;
            }
        }
        return true;
    };
    if (!grow(st.lat, st.lat_row_bytes) || !grow(st.pe, st.pe_row_bytes)) return false;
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

bool kv_cache_init(KvCache& c, int n_blocks, int kv_lora, int n_rot, int max_tokens, int format,
                   std::string& err, bool elastic) {
    if (n_blocks <= 0 || kv_lora <= 0 || n_rot <= 0 || max_tokens <= 0) {
        err = "kv_cache_init: positive extents";
        return false;
    }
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
    c.fp16 = format != kKvF32;
    const std::size_t lat_row = kv_cache_lat_row_bytes(kv_lora, format);
    const std::size_t pe_row = kv_cache_pe_row_bytes(n_rot, format);
    const std::size_t lat = lat_row * (std::size_t) max_tokens;
    const std::size_t pe = pe_row * (std::size_t) max_tokens;
    c.kv_cmpr.assign((std::size_t) n_blocks, nullptr);
    c.k_pe.assign((std::size_t) n_blocks, nullptr);
    c.elastic = false;

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (elastic) {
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
            st->lat_row_bytes = lat_row;
            st->pe_row_bytes = pe_row;
            st->lat.resize((std::size_t) n_blocks);
            st->pe.resize((std::size_t) n_blocks);
            const std::size_t lat_res = ((lat + gran - 1) / gran) * gran;
            const std::size_t pe_res = ((pe + gran - 1) / gran) * gran;
            bool ok = true;
            for (int b = 0; b < n_blocks && ok; ++b) {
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
                    delete c.vmm; c.vmm = nullptr; c.elastic = false;
                    c.kv_cmpr.assign((std::size_t) n_blocks, nullptr);
                    c.k_pe.assign((std::size_t) n_blocks, nullptr);
                    return false;
                }
                std::fprintf(stderr, "HY4_FLASH_KV_ELASTIC enabled: %s, %d blocks x %d max_pos (gran %zu MiB, initial mapped %.1f MiB / %.1f MiB virtual)\n",
                             kv_format_name(format), n_blocks, max_tokens, gran >> 20,
                             double(kv_cache_mapped_bytes(c)) / (1024.0 * 1024.0),
                             double(kv_cache_bytes(n_blocks, kv_lora, n_rot, max_tokens, format)) / (1024.0 * 1024.0));
            } else {
                delete st;
                std::fprintf(stderr, "hy4_flash: --elastic VMM reservation failed, falling back to cudaMalloc\n");
            }
        } else {
            std::fprintf(stderr, "hy4_flash: --elastic requested but CUDA VMM is unavailable on this device; using cudaMalloc\n");
        }
    }
#else
    (void) elastic;
#endif

    if (!c.elastic) {
        for (int b = 0; b < n_blocks; ++b) {
            if (cudaMalloc(&c.kv_cmpr[(std::size_t) b], lat) != cudaSuccess ||
                cudaMalloc(&c.k_pe[(std::size_t) b], pe) != cudaSuccess) {
                err = "kv_cache_init: no room for " +
                      std::to_string(kv_cache_bytes(n_blocks, kv_lora, n_rot, max_tokens, format) >> 20) +
                      " MiB of cache";
                return false;
            }
            cudaMemset(c.kv_cmpr[(std::size_t) b], 0, lat);
            cudaMemset(c.k_pe[(std::size_t) b], 0, pe);
        }
    }
    // The launcher looks for this string in the binary to know the build has the Q8_0 cache.
    if (c.q8) std::fprintf(stderr, "HY4_FLASH_KV_Q8 enabled: %d blocks x %d positions\n", n_blocks, max_tokens);
    else if (format == kKvQ5 || format == kKvQ4 || format == kKvNvfp4)
        std::fprintf(stderr, "HY4_FLASH_KV_%s enabled: %d blocks x %d positions\n", kv_format_name(format), n_blocks, max_tokens);
    return true;
}

namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

/// Read the KV destination offset on device so the graph can replay at new positions.
template <class T>
__global__ void append_k(T* __restrict__ dst, const float* __restrict__ src, int width, int n_tok,
                         const int32_t* __restrict__ at) {
    const long long total = (long long) width * n_tok;
    const long long base = (long long) (*at) * width;
    for (long long x = blockIdx.x * (long long) blockDim.x + threadIdx.x; x < total;
         x += (long long) gridDim.x * blockDim.x)
        dst[base + x] = (T) src[x];
}

/// The host-offset form, which also has to CONVERT when the rows are F16 - a memcpy cannot.
template <class T>
__global__ void append_at_k(T* __restrict__ dst, const float* __restrict__ src, int width, int n_tok,
                            int at) {
    const long long total = (long long) width * n_tok;
    const long long base = (long long) at * width;
    for (long long x = blockIdx.x * (long long) blockDim.x + threadIdx.x; x < total;
         x += (long long) gridDim.x * blockDim.x)
        dst[base + x] = (T) src[x];
}

/// Append latent and rotary key rows in the same launch.
template <class T>
__global__ void append_pair_k(T* d1_, const float* s1_, int w1,
                              T* d2_, const float* s2_, int w2, int n_tok,
                              const int32_t* at_) {
    T* STRATA_PDL_RESTRICT d1 = d1_;
    const float* STRATA_PDL_RESTRICT s1 = s1_;
    T* STRATA_PDL_RESTRICT d2 = d2_;
    const float* STRATA_PDL_RESTRICT s2 = s2_;
    const int32_t* STRATA_PDL_RESTRICT at = at_;
    pdl_trigger();
    pdl_wait();
    const long long n1 = (long long) w1 * n_tok, n2 = (long long) w2 * n_tok;
    const long long pos = *at;
    for (long long x = blockIdx.x * (long long) blockDim.x + threadIdx.x; x < n1 + n2;
         x += (long long) gridDim.x * blockDim.x) {
        if (x < n1) d1[pos * w1 + x] = (T) s1[x];
        else d2[pos * w2 + (x - n1)] = (T) s2[x - n1];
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

/// The Q8_0 form of `append_pair_k`: the latent quantised a warp a group, the rope key converted to F16 a
/// lane an element, in one launch. `at` is on the device when `d_at` is given, the host value otherwise.
__global__ void append_q8_pair_k(unsigned char* d1_, const float* s1_, int kv_lora, __half* d2_,
                                 const float* s2_, int n_rot, int n_tok, const int32_t* d_at_, int h_at) {
    unsigned char* STRATA_PDL_RESTRICT d1 = d1_;
    const float* STRATA_PDL_RESTRICT s1 = s1_;
    __half* STRATA_PDL_RESTRICT d2 = d2_;
    const float* STRATA_PDL_RESTRICT s2 = s2_;
    const int32_t* STRATA_PDL_RESTRICT d_at = d_at_;
    pdl_trigger();
    pdl_wait();
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    const int groups = kv_lora / 32;
    const std::size_t row_bytes = (std::size_t) kv_lora + (std::size_t) kv_lora / 16;   // kv_cache_lat_row_bytes
    const long long n_q = (long long) groups * n_tok;                    // warps of latent
    const long long n_pe = ((long long) n_rot * n_tok + 31) / 32;        // warps of rope key
    const int lane = (int) (threadIdx.x & 31);
    const long long warps = (long long) gridDim.x * (blockDim.x / 32);
    for (long long w = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < n_q + n_pe;
         w += warps) {
        if (w < n_q) {
            const int t = (int) (w / groups), grp = (int) (w % groups);
            q8_group(d1 + (std::size_t) (pos + t) * row_bytes, s1 + (long long) t * kv_lora, kv_lora, grp,
                     lane);
        } else {
            const long long x = (w - n_q) * 32 + lane;
            if (x < (long long) n_rot * n_tok) d2[pos * n_rot + x] = __float2half_rn(s2[x]);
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
    const float mant = frexpf(val, &exp_unbiased); // val = mant * 2^exp_unbiased, mant in [0.5, 1)
    const int e = exp_unbiased - 1 + 7;
    if (e <= 0) {
        int m = __float2int_rn(ldexpf(val, 9));
        if (m < 0) m = 0;
        if (m > 7) return 0x08u; // smallest normal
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

template <int FMT>
__global__ void append_quant_pair_k(unsigned char* d1_, const float* s1_, int kv_lora, __half* d2_,
                                    const float* s2_, int n_rot, int n_tok, const int32_t* d_at_, int h_at) {
    unsigned char* STRATA_PDL_RESTRICT d1 = d1_;
    const float* STRATA_PDL_RESTRICT s1 = s1_;
    __half* STRATA_PDL_RESTRICT d2 = d2_;
    const float* STRATA_PDL_RESTRICT s2 = s2_;
    const int32_t* STRATA_PDL_RESTRICT d_at = d_at_;
    pdl_trigger();
    pdl_wait();
    const long long pos = d_at != nullptr ? (long long) *d_at : (long long) h_at;
    const int groups = kv_lora / 32;
    const std::size_t row_bytes = (FMT == kKvQ5) ? ((std::size_t)(kv_lora / 2) + (std::size_t)(kv_lora / 8) + (std::size_t)(kv_lora / 16))
                                                 : ((std::size_t)(kv_lora / 2) + (std::size_t)(kv_lora / 16));
    const long long n_q = (long long) groups * n_tok;
    const long long n_pe = ((long long) n_rot * n_tok + 31) / 32;
    const int lane = (int) (threadIdx.x & 31);
    const long long warps = (long long) gridDim.x * (blockDim.x / 32);
    for (long long w = (long long) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < n_q + n_pe;
         w += warps) {
        if (w < n_q) {
            const int t = (int) (w / groups), grp = (int) (w % groups);
            unsigned char* row = d1 + (std::size_t) (pos + t) * row_bytes;
            const float* src = s1 + (long long) t * kv_lora;
            if constexpr (FMT == kKvQ5) q5_group(row, src, kv_lora, grp, lane);
            else if constexpr (FMT == kKvQ4) q4_group(row, src, kv_lora, grp, lane);
            else nvfp4_group(row, src, kv_lora, grp, lane);
        } else {
            const long long x = (w - n_q) * 32 + lane;
            if (x < (long long) n_rot * n_tok) d2[pos * n_rot + x] = __float2half_rn(s2[x]);
        }
    }
}

}  // namespace

bool kv_cache_append_dev(KvCache& c, int block, const int32_t* d_at, const float* kv_cmpr,
                         const float* k_pe, int n_tok, std::string& err, void* stream) {
    if (block < 0 || block >= c.n_blocks) {
        err = "kv_cache_append_dev: block " + std::to_string(block) + " of " + std::to_string(c.n_blocks);
        return false;
    }
    // No bound check here: the position is on the device. The caller checks it against max_tokens before
    // the pass, which is where it can still refuse rather than wrap.
    const int threads = 256;
    const auto blocks = [&](long long n) {
        long long b = (n + threads - 1) / threads;
        return (unsigned) (b < 1 ? 1 : (b > 65535 ? 65535 : b));
    };
    const auto st = static_cast<cudaStream_t>(stream);
    const long long both = (long long) (c.kv_lora + c.n_rot) * n_tok;
    const long long q_warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;
    if (c.format == kKvQ8) {
        launch_pdl(append_q8_pair_k, blocks(q_warps * 32), threads, 0, st,
                   static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0);
    } else if (c.format == kKvQ5) {
        launch_pdl(append_quant_pair_k<kKvQ5>, blocks(q_warps * 32), threads, 0, st,
                   static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0);
    } else if (c.format == kKvQ4) {
        launch_pdl(append_quant_pair_k<kKvQ4>, blocks(q_warps * 32), threads, 0, st,
                   static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0);
    } else if (c.format == kKvNvfp4) {
        launch_pdl(append_quant_pair_k<kKvNvfp4>, blocks(q_warps * 32), threads, 0, st,
                   static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at, 0);
    } else if (c.fp16) {
        launch_pdl(append_pair_k<__half>, blocks(both), threads, 0, st,
                   static_cast<__half*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at);
    } else {
        launch_pdl(append_pair_k<float>, blocks(both), threads, 0, st,
                   static_cast<float*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
                   static_cast<float*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, d_at);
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
        // Refused rather than wrapped: this cache has no eviction, so running off the end means the caller
        // asked for a longer context than it reserved, and silently overwriting position 0 would be worse.
        err = "kv_cache_append: " + std::to_string(at) + " + " + std::to_string(n_tok) + " exceeds the " +
              std::to_string(c.max_tokens) + " positions reserved";
        return false;
    }
    // Both tensors are [width, n_tok] contiguous and the cache rows are [width, max_tokens], so the
    // destination is the slice starting at `at`. A kernel rather than a memcpy, because F16 rows have to be
    // converted and one path is better than two.
    const int threads = 256;
    const auto blocks = [&](long long n) {
        long long b = (n + threads - 1) / threads;
        return (unsigned) (b < 1 ? 1 : (b > 65535 ? 65535 : b));
    };
    const auto st = static_cast<cudaStream_t>(stream);
    const long long q_warps = (long long) c.kv_lora / 32 * n_tok + ((long long) c.n_rot * n_tok + 31) / 32;
    if (c.format == kKvQ8) {
        append_q8_pair_k<<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, nullptr, at);
    } else if (c.format == kKvQ5) {
        append_quant_pair_k<kKvQ5><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, nullptr, at);
    } else if (c.format == kKvQ4) {
        append_quant_pair_k<kKvQ4><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, nullptr, at);
    } else if (c.format == kKvNvfp4) {
        append_quant_pair_k<kKvNvfp4><<<blocks(q_warps * 32), threads, 0, st>>>(
            static_cast<unsigned char*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora,
            static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, nullptr, at);
    } else if (c.fp16) {
        append_at_k<__half><<<blocks((long long) c.kv_lora * n_tok), threads, 0, st>>>(
            static_cast<__half*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora, n_tok, at);
        append_at_k<__half><<<blocks((long long) c.n_rot * n_tok), threads, 0, st>>>(
            static_cast<__half*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, at);
    } else {
        append_at_k<float><<<blocks((long long) c.kv_lora * n_tok), threads, 0, st>>>(
            static_cast<float*>(c.kv_cmpr[(std::size_t) block]), kv_cmpr, c.kv_lora, n_tok, at);
        append_at_k<float><<<blocks((long long) c.n_rot * n_tok), threads, 0, st>>>(
            static_cast<float*>(c.k_pe[(std::size_t) block]), k_pe, c.n_rot, n_tok, at);
    }
    if (cudaGetLastError() != cudaSuccess) {
        err = "kv_cache_append: the copy failed at block " + std::to_string(block);
        return false;
    }
    return true;
}

}  // namespace strata::hy4_flash
