// engine/src/inkling2/hip/ink_hip_backend.hip.cpp
// Complete Multi-Gen AMD ROCm/HIP Backend for strata-inkling (Inkling-2-Mini 24->48 Looped MoE + DSpark + Vision).
// Supports:
//   - RDNA4 (gfx1200/1201): Wave32 half8 + 2x-rate iu8 WMMA
//   - RDNA3 / RDNA3.5 (gfx1100/1101/1102, gfx1103 Radeon 780M iGPU, gfx1150 Strix Point 890M, gfx1151 Strix Halo)
//   - RDNA2 (gfx1030/1031/1032): zero-WMMA Wave32 sdot4 + fdot2 tiled GEMM & SIMT Flash-SWA/GQA
//   - Zero-OOM iGPU UMA coherent GTT fallback (512 MB - 4 GB BIOS carveout -> full 32/60/128 GB UMA!)
//   - Windows WDDM TDR & Linux amdgpu MES <= 1.0s dispatch/chunk safety guard
//   - B = 1..64 multi-request continuous batching, paged 64-tok SWA-1024 & Global KV (FP16 & FP8_E4M3)
//   - Persistent on-GPU DSpark Block-8 Recurrent Markov drafter & GPU 23-layer BF16 Vision ViT
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.

#define INKLING_NO_STBI_IMPL
#include "ink_backend.h"
#include "ink_gguf_transcode.h"
#include "../ink_cold_store.hpp"
#include "ink_vision.h"
#include "ink_hip_ops.hip.h"
#include "ink_hip_tree.hip.h"
#include "ink_hip_moe_topup.hip.h"
#include "ink_hip_blaslt.hpp"
#include "ink_hip_hybrid.hpp"
#include "ink_hip_r9700_state.hpp"
#include "ink_hip_strixhalo_megakernel.hip.h"
#include "ink_hip_df2.hip.h"
#include "strata/core/ink_kv_rule.hpp"
#include "strata/hip_uma_guard.hpp"
#include "strata/inkling2/inkling2_loop.hpp"
#include "strata/platform/cgroup_mem.hpp"
#include "strata/platform/commit.hpp"
#include "strata/quant/sk_codecs.hpp"
#if defined(__linux__)
#include "strata/platform/numa_balancing.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ink2 {
namespace {

using namespace strata::inkling2;
using namespace strata::inkling2::hip;
using namespace strata::hip_uma;
using namespace strata::quant::sk;

struct DeviceMemoryInfo {
    char device_name[256]{};
    char arch_name[128]{};
    AmdGen gen = AmdGen::Unknown;
    int cu_count = 0;
    bool is_uma = false;
    uint64_t carveout_free_bytes = 0;
    uint64_t carveout_total_bytes = 0;
    uint64_t effective_free_bytes = 0;
    uint64_t effective_total_bytes = 0;
    uint64_t reserve_bytes = 0;
};

static DeviceMemoryInfo query_device_memory(int gpu_index) noexcept {
    DeviceMemoryInfo info{};
    hipDeviceProp_t dp{};
    if (hipGetDeviceProperties(&dp, gpu_index) == hipSuccess) {
        std::snprintf(info.device_name, sizeof(info.device_name), "%s", dp.name);
        std::snprintf(info.arch_name, sizeof(info.arch_name), "%s", dp.gcnArchName);
        info.gen = classify_amd_gen(dp.gcnArchName);
        info.cu_count = dp.multiProcessorCount;
        info.is_uma = (dp.integrated != 0) || is_known_amd_igpu_arch(dp.gcnArchName);
    }
    size_t fr = 0, tot = 0;
    if (hipMemGetInfo(&fr, &tot) == hipSuccess) {
        info.carveout_free_bytes = fr;
        info.carveout_total_bytes = tot;
    }
    effective_uma_memory(info.is_uma, info.carveout_free_bytes, info.carveout_total_bytes,
                         info.effective_free_bytes, info.effective_total_bytes);
    info.reserve_bytes = info.is_uma ? (1024ULL << 20) : (512ULL << 20);
    return info;
}

static inline void hip_ign(hipError_t) noexcept {}

__global__ void __launch_bounds__(256) k_bf16_to_f32_vec(const uint16_t* src, float* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = strata::inkling2::hip::bf16_to_f32(src[i]);
}

__global__ void __launch_bounds__(256) k_f32_to_bf16_vec(const float* src, uint16_t* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = strata::inkling2::hip::f32_to_bf16(src[i]);
}

__global__ void __launch_bounds__(256) k_f32_to_bf16_vec4(const float* __restrict__ src, uint16_t* __restrict__ dst, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    reinterpret_cast<uint2*>(dst)[i] = make_uint2(
        static_cast<uint32_t>(strata::inkling2::hip::f32_to_bf16(v.x)) | (static_cast<uint32_t>(strata::inkling2::hip::f32_to_bf16(v.y)) << 16),
        static_cast<uint32_t>(strata::inkling2::hip::f32_to_bf16(v.z)) | (static_cast<uint32_t>(strata::inkling2::hip::f32_to_bf16(v.w)) << 16));
}

__global__ void __launch_bounds__(256) k_add_bias_rows(float* Y, const float* bias, int M, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) Y[idx] += bias[idx % N];
}

__global__ void __launch_bounds__(256) k_fill_dspark_masks(const float* mask_e, float* dst_rows, int n_masks, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_masks * D) dst_rows[idx] = mask_e[idx % D];
}

// Batched DSpark context scatter: copies [B, cols] FP32 -> per-slot BF16 ring at pos[b] in 1 kernel launch!
__global__ void __launch_bounds__(256) k_dspark_ctx_scatter(
    const float* __restrict__ src,         // [B, cols]
    uint16_t* const* __restrict__ dst_tbl, // [max_slots] per-slot base pointers
    const int32_t* __restrict__ slot_ids,  // [B]
    const int32_t* __restrict__ pos,       // [B]
    int B, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= cols || b >= B) return;
    uint16_t* dst = dst_tbl[slot_ids[b]] + static_cast<size_t>(pos[b]) * cols;
    dst[c] = strata::inkling2::hip::f32_to_bf16(src[static_cast<size_t>(b) * cols + c]);
}

// Single-launch batched ShortConv clear across ALL n_visits for a pair of contiguous pools [n_visits, max_slots, 3, C]!
__global__ void __launch_bounds__(256) k_sconv_clear_pair(
    uint16_t* __restrict__ pool_a,
    uint16_t* __restrict__ pool_b,
    int slot, int max_slots, int n_visits, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y;
    if (c >= C || v >= n_visits) return;
    const size_t base = (static_cast<size_t>(v) * max_slots + slot) * 3 * C;
    uint16_t* da = pool_a + base;
    uint16_t* db = pool_b + base;
    da[0 * C + c] = 0; da[1 * C + c] = 0; da[2 * C + c] = 0;
    db[0 * C + c] = 0; db[1 * C + c] = 0; db[2 * C + c] = 0;
}

// Single-launch batched ShortConv snapshot across ALL n_visits (replaces 96 hipMemcpyAsync calls with 1 kernel!)
__global__ void __launch_bounds__(256) k_sconv_snapshot_pair(
    const uint16_t* __restrict__ pool_a,  // [n_visits, max_slots, 3, C]
    const uint16_t* __restrict__ pool_b,  // [n_visits, max_slots, 3, C]
    uint16_t* __restrict__ snap_a,        // [n_visits, 3, C]
    uint16_t* __restrict__ snap_b,        // [n_visits, 3, C]
    int slot, int max_slots, int n_visits, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y;
    if (c >= C || v >= n_visits) return;
    const size_t sbase = (static_cast<size_t>(v) * max_slots + slot) * 3 * C;
    const size_t dbase = static_cast<size_t>(v) * 3 * C;
    for (int lag = 0; lag < 3; ++lag) {
        snap_a[dbase + lag * C + c] = pool_a[sbase + lag * C + c];
        snap_b[dbase + lag * C + c] = pool_b[sbase + lag * C + c];
    }
}

// Single-launch batched ShortConv exact rollback across ALL n_visits for keep_steps in [0..8]
// (replaces 96 k_sconv_rollback_exact launches with 1 kernel -> 2 total launches instead of 192 per DSpark round!)
__global__ void __launch_bounds__(256) k_sconv_rollback_pair(
    const uint16_t* __restrict__ snap_a,  // [n_visits, 3, C]
    const uint16_t* __restrict__ rec_a,   // [n_visits, 8, C]
    uint16_t* __restrict__ pool_a,        // [n_visits, max_slots, 3, C]
    const uint16_t* __restrict__ snap_b,  // [n_visits, 3, C]
    const uint16_t* __restrict__ rec_b,   // [n_visits, 8, C]
    uint16_t* __restrict__ pool_b,        // [n_visits, max_slots, 3, C]
    int slot, int max_slots, int n_visits, int keep_steps, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y;
    if (c >= C || v >= n_visits) return;
    const size_t dbase = (static_cast<size_t>(v) * max_slots + slot) * 3 * C;
    const size_t sbase = static_cast<size_t>(v) * 3 * C;
    const size_t rbase = static_cast<size_t>(v) * 8 * C;
    for (int lag = 0; lag < 3; ++lag) {
        const int t = keep_steps - 3 + lag;
        pool_a[dbase + lag * C + c] = (t < 0) ? snap_a[sbase + (t + 3) * C + c] : rec_a[rbase + t * C + c];
        pool_b[dbase + lag * C + c] = (t < 0) ? snap_b[sbase + (t + 3) * C + c] : rec_b[rbase + t * C + c];
    }
}

// Decode any Section 1 tensor format into FP32 on host (exact match to ink_cpu_backend.cpp)
static std::vector<float> decode_sec1_f32(const uint8_t* sec1, const TInfo& ti) {
    const size_t n = static_cast<size_t>(ti.numel());
    std::vector<float> out(n, 0.0f);
    const uint8_t* src = sec1 + ti.off;
    if (ti.fmt == F_F32) {
        std::memcpy(out.data(), src, n * sizeof(float));
    } else if (ti.fmt == F_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = ink2::bf16_to_f32(p[i]);
    } else if (ti.fmt == F_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = ink2::fp16_to_f32(p[i]);
    } else if (ti.fmt == F_Q8ROW) {
        const size_t rows = static_cast<size_t>(ti.rows());
        const size_t cols = static_cast<size_t>(ti.cols());
        const float* scales = reinterpret_cast<const float*>(src);
        const int8_t* qs = reinterpret_cast<const int8_t*>(src + rows * sizeof(float));
        for (size_t r = 0; r < rows; ++r) {
            const float sc = scales[r];
            for (size_t c = 0; c < cols; ++c) out[r * cols + c] = static_cast<float>(qs[r * cols + c]) * sc;
        }
    } else {
        dequant_sk_row(src, static_cast<SkCode>(ti.fmt), out.data(), n);
    }
    return out;
}

static std::vector<uint16_t> f32_vec_to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = ink2::f32_to_bf16(v[i]);
    return out;
}

static bool hip_ok(hipError_t e, const char* ctx, std::string& err) {
    if (e == hipSuccess) return true;
    err = std::string("[ink-hip] ") + ctx + ": " + hipGetErrorString(e);
    return false;
}

// Growable on-demand GPU Paged KV Pool for ONE visit (SWA or Global) across all max_slots!
struct VisitKvPool {
    bool is_swa = true;
    bool is_fp8 = false;
    bool is_uma = false;
    bool host_offload = false;
    int max_slots = 1;
    int max_pages_per_slot = 16;
    int kv_dim = 1024;
    int cap_pages = 0;
    int used_pages = 0;
    uint64_t pool_gen = 0;

    std::vector<int32_t> free_pages;
    std::vector<int32_t> h_pt;  // [max_slots * max_pages_per_slot], -1 = unallocated
    bool pt_dirty = true;

    GpuBuffer d_pt;
    GpuBuffer k_pool;
    GpuBuffer v_pool;
    GpuBuffer k_scales;
    GpuBuffer v_scales;

    void release() {
        free_gpu_buffer(d_pt);
        free_gpu_buffer(k_pool);
        free_gpu_buffer(v_pool);
        free_gpu_buffer(k_scales);
        free_gpu_buffer(v_scales);
        free_pages.clear();
        h_pt.clear();
        cap_pages = used_pages = 0;
        host_offload = false;
    }

    bool init(bool swa, bool fp8, bool uma, int n_slots, int max_pages, int kvd, std::string& err) {
        release();
        is_swa = swa;
        is_fp8 = fp8;
        is_uma = uma;
        host_offload = false;
        max_slots = n_slots;
        max_pages_per_slot = std::max(1, max_pages);
        kv_dim = kvd;
        h_pt.assign(static_cast<size_t>(max_slots) * max_pages_per_slot, -1);
        pt_dirty = true;
        return hip_ok(alloc_gpu_buffer(d_pt, h_pt.size() * sizeof(int32_t), is_uma), "kv d_pt alloc", err);
    }

    void free_slot_pages(int slot) {
        if (slot < 0 || slot >= max_slots) return;
        int32_t* row = h_pt.data() + static_cast<size_t>(slot) * max_pages_per_slot;
        for (int p = 0; p < max_pages_per_slot; ++p) {
            if (row[p] >= 0) {
                free_pages.push_back(row[p]);
                row[p] = -1;
                pt_dirty = true;
            }
        }
    }

    bool try_alloc_pool_buffers(int cap, bool use_host_mapped, GpuBuffer& nk, GpuBuffer& nv, GpuBuffer& nks, GpuBuffer& nvs) {
        const size_t elem_b = is_fp8 ? 1u : 2u;
        const size_t page_b = static_cast<size_t>(kKvPageTokens) * kv_dim * elem_b;
        const size_t kv_b = static_cast<size_t>(cap) * page_b;
        if (alloc_gpu_buffer(nk, kv_b, use_host_mapped, /*prefer_uma_coherent=*/use_host_mapped) != hipSuccess) {
            return false;
        }
        if (alloc_gpu_buffer(nv, kv_b, use_host_mapped, /*prefer_uma_coherent=*/use_host_mapped) != hipSuccess) {
            free_gpu_buffer(nk);
            return false;
        }
        if (is_fp8) {
            const size_t sc_b = static_cast<size_t>(cap) * kKvPageTokens * sizeof(float);
            if (alloc_gpu_buffer(nks, sc_b, use_host_mapped, /*prefer_uma_coherent=*/use_host_mapped) != hipSuccess ||
                alloc_gpu_buffer(nvs, sc_b, use_host_mapped, /*prefer_uma_coherent=*/use_host_mapped) != hipSuccess) {
                free_gpu_buffer(nk); free_gpu_buffer(nv); free_gpu_buffer(nks); free_gpu_buffer(nvs);
                return false;
            }
        }
        return true;
    }

    bool grow_pool(int min_pages, hipStream_t st, std::string& err, size_t min_vram_headroom = 0) {
        const int max_total_pages = std::max(min_pages, max_slots * max_pages_per_slot);
        const size_t elem_b = is_fp8 ? 1u : 2u;
        const size_t page_b = static_cast<size_t>(kKvPageTokens) * kv_dim * elem_b;

        int new_cap = std::min(max_total_pages, std::max(min_pages, std::max(16, cap_pages * 2)));
        size_t vfree = 0, vtot = 0;
        const bool have_vinfo = (!is_uma && !host_offload && hipMemGetInfo(&vfree, &vtot) == hipSuccess);
        bool force_spill = false;
        if (have_vinfo) {
            // Avoid 3x doubling OOM spike on tight-VRAM 16 GB discrete GPUs (#6613 / #6621):
            // step conservatively when free VRAM < 1.5 GiB or when doubling exceeds 70% of remaining VRAM.
            const size_t need_bytes = static_cast<size_t>(new_cap) * page_b * 2u;
            if (min_vram_headroom == 0 && (vfree < (1536ULL << 20) || need_bytes > (vfree * 7u) / 10u)) {
                const int step = (vfree < (512ULL << 20)) ? 8 : 32;
                new_cap = std::min(max_total_pages, std::max(min_pages, cap_pages + step));
            }
            if (min_vram_headroom > 0) {
                const int step_cap = std::min(max_total_pages, std::max(min_pages, cap_pages + std::max(128, max_slots * 8)));
                if (new_cap > step_cap) new_cap = step_cap;
                const size_t sc_b = is_fp8 ? (static_cast<size_t>(new_cap) * kKvPageTokens * sizeof(float) * 2u) : 0u;
                const size_t need_step = static_cast<size_t>(new_cap) * page_b * 2u + sc_b;
                if (vfree <= min_vram_headroom + need_step) {
                    new_cap = min_pages;
                    const size_t sc_min = is_fp8 ? (static_cast<size_t>(new_cap) * kKvPageTokens * sizeof(float) * 2u) : 0u;
                    const size_t need_min = static_cast<size_t>(new_cap) * page_b * 2u + sc_min;
                    if (vfree <= min_vram_headroom + need_min) force_spill = true;
                }
            }
        }

        GpuBuffer nk, nv, nks, nvs;
        bool use_host = (is_uma || host_offload);
        if (force_spill || !try_alloc_pool_buffers(new_cap, use_host, nk, nv, nks, nvs)) {
            if (!force_spill) {
                // Retry with exact min_pages before falling back to host-mapped pinned KV.
                if (new_cap > min_pages) {
                    new_cap = min_pages;
                    if (!try_alloc_pool_buffers(new_cap, use_host, nk, nv, nks, nvs)) {
                        (void)hipGetLastError();
                    }
                } else {
                    (void)hipGetLastError();
                }
            }
            if (!nk.dev_ptr && !use_host) {
                // VRAM exhausted: seamlessly fall back to host-mapped pinned KV (zero kernel changes, zero OOM!).
                use_host = true;
                new_cap = std::min(max_total_pages, std::max(min_pages, cap_pages + 32));
                if (!try_alloc_pool_buffers(new_cap, true, nk, nv, nks, nvs)) {
                    new_cap = min_pages;
                    if (!try_alloc_pool_buffers(new_cap, true, nk, nv, nks, nvs)) {
                        err = "[ink-hip] kv grow failed in both VRAM and host-mapped pinned memory";
                        return false;
                    }
                }
                host_offload = true;
                std::fprintf(stderr,
                             "[ink-hip] %s KV pool VRAM tight (free=%.0f MiB) -> spilled to host-mapped pinned KV (cap=%d pages, fp8=%d)\n",
                             is_swa ? "SWA" : "Global", have_vinfo ? (vfree / 1048576.0) : 0.0, new_cap, (int)is_fp8);
            } else if (!nk.dev_ptr) {
                err = "[ink-hip] kv grow allocation failed";
                return false;
            }
        }

        if (cap_pages > 0) {
            const size_t old_b = static_cast<size_t>(cap_pages) * page_b;
            if (!hip_ok(hipMemcpyAsync(nk.dev_ptr, k_pool.dev_ptr, old_b, hipMemcpyDefault, st), "kv copy k", err)) {
                free_gpu_buffer(nk); free_gpu_buffer(nv); free_gpu_buffer(nks); free_gpu_buffer(nvs);
                return false;
            }
            if (!hip_ok(hipMemcpyAsync(nv.dev_ptr, v_pool.dev_ptr, old_b, hipMemcpyDefault, st), "kv copy v", err)) {
                free_gpu_buffer(nk); free_gpu_buffer(nv); free_gpu_buffer(nks); free_gpu_buffer(nvs);
                return false;
            }
            if (is_fp8) {
                const size_t old_sc = static_cast<size_t>(cap_pages) * kKvPageTokens * sizeof(float);
                if (!hip_ok(hipMemcpyAsync(nks.dev_ptr, k_scales.dev_ptr, old_sc, hipMemcpyDefault, st), "kv copy ks", err) ||
                    !hip_ok(hipMemcpyAsync(nvs.dev_ptr, v_scales.dev_ptr, old_sc, hipMemcpyDefault, st), "kv copy vs", err)) {
                    free_gpu_buffer(nk); free_gpu_buffer(nv); free_gpu_buffer(nks); free_gpu_buffer(nvs);
                    return false;
                }
            }
            if (!hip_ok(hipStreamSynchronize(st), "kv grow sync", err)) {
                free_gpu_buffer(nk); free_gpu_buffer(nv); free_gpu_buffer(nks); free_gpu_buffer(nvs);
                return false;
            }
        }
        free_gpu_buffer(k_pool); free_gpu_buffer(v_pool);
        free_gpu_buffer(k_scales); free_gpu_buffer(v_scales);
        k_pool = nk; v_pool = nv; k_scales = nks; v_scales = nvs;
        cap_pages = new_cap;
        ++pool_gen;
        return true;
    }

    bool ensure_page(int slot, int logical_page, hipStream_t st, std::string& err, size_t min_vram_headroom = 0) {
        if (logical_page < 0 || logical_page >= max_pages_per_slot) {
            err = "KV logical page out of range (" + std::to_string(logical_page) + " >= " + std::to_string(max_pages_per_slot) + ")";
            return false;
        }
        int32_t& entry = h_pt[static_cast<size_t>(slot) * max_pages_per_slot + logical_page];
        if (entry >= 0) return true;
        int phys = -1;
        if (!free_pages.empty()) {
            phys = free_pages.back();
            free_pages.pop_back();
        } else {
            if (used_pages >= cap_pages) {
                if (!grow_pool(used_pages + 1, st, err, min_vram_headroom)) return false;
            }
            phys = used_pages++;
        }
        entry = phys;
        pt_dirty = true;
        return true;
    }

    bool sync_pt(hipStream_t st, std::string& err) {
        if (!pt_dirty) return true;
        pt_dirty = false;
        return hip_ok(hipMemcpyAsync(d_pt.dev_ptr, h_pt.data(), h_pt.size() * sizeof(int32_t),
                                     hipMemcpyHostToDevice, st),
                      "kv sync d_pt", err);
    }

    size_t allocated_bytes() const noexcept {
        return d_pt.bytes + k_pool.bytes + v_pool.bytes + k_scales.bytes + v_scales.bytes;
    }
};

struct GpuSlotMeta {
    bool allocated = false;
    int max_ctx = 0;
    int seq_len = 0;
    int snap_seq_len = 0;
    bool has_snap = false;
    // Per-slot ShortConv snapshot buffer on GPU (3.83 MiB) + 8-step verify input ring (5.1 MiB) for exact partial rollback
    GpuBuffer sconv_snap_k;
    GpuBuffer sconv_snap_v;
    GpuBuffer sconv_snap_attn;
    GpuBuffer sconv_snap_mlp;
    GpuBuffer sconv_rec_k;
    GpuBuffer sconv_rec_v;
    GpuBuffer sconv_rec_attn;
    GpuBuffer sconv_rec_mlp;
    int sconv_rec_n = 0;
    // Per-slot DSpark context KV (3 layers BF16) + f_rnn (BF16), grown on demand
    GpuBuffer dspark_k[3];
    GpuBuffer dspark_v[3];
    GpuBuffer dspark_frnn;
    int dspark_cap = 0;
    int dspark_len = 0;
    // Adaptive EMA DSpark acceptance tracker (zero regression on low-accept chat prompts!)
    float dspark_ema_acc = 0.50f;
    int dspark_last_draft = 0;
    int dspark_last_anchor = -1;
    int dspark_skip_rem = 0;
    bool dspark_had_rollback = false;
    // Wave-7D: Realized-gain adaptive tree cooldown (zero regression on high-entropy chat!)
    float tree_ema_gain = 1.25f;
    int tree_cool_rem = 0;

    void release() {
        free_gpu_buffer(sconv_snap_k);
        free_gpu_buffer(sconv_snap_v);
        free_gpu_buffer(sconv_snap_attn);
        free_gpu_buffer(sconv_snap_mlp);
        free_gpu_buffer(sconv_rec_k);
        free_gpu_buffer(sconv_rec_v);
        free_gpu_buffer(sconv_rec_attn);
        free_gpu_buffer(sconv_rec_mlp);
        sconv_rec_n = 0;
        for (int i = 0; i < 3; ++i) {
            free_gpu_buffer(dspark_k[i]);
            free_gpu_buffer(dspark_v[i]);
        }
        free_gpu_buffer(dspark_frnn);
        dspark_cap = dspark_len = 0;
        dspark_ema_acc = 0.50f;
        dspark_last_draft = 0;
        dspark_last_anchor = -1;
        dspark_skip_rem = 0;
        dspark_had_rollback = false;
        tree_ema_gain = 1.25f;
        tree_cool_rem = 0;
        allocated = false;
        has_snap = false;
        seq_len = snap_seq_len = 0;
    }
};

struct GpuPackedTensor {
    TInfo info;
    GpuBuffer buf;
};

struct GpuVisionState {
    bool loaded = false;
    VisionShardInfo info;
    std::unordered_map<std::string, GpuBuffer> w_bf16;
    std::unordered_map<std::string, GpuBuffer> w_f32;
    std::vector<float> h_cls;
    std::vector<float> h_cls_pos;
    std::vector<float> h_pos_emb;

    void release() {
        for (auto& kv : w_bf16) free_gpu_buffer(kv.second);
        for (auto& kv : w_f32) free_gpu_buffer(kv.second);
        w_bf16.clear();
        w_f32.clear();
        loaded = false;
    }
};

class HipBackend final : public InkBackend {
public:
    ~HipBackend() override { cleanup(); }

    const char* backend_name() const noexcept override { return ep2_active_ ? "hip-ep2" : "hip"; }

    int effective_max_ctx() const override { return max_ctx_; }
    // compact GGUF (GSQ-RCO) on a card of 13 GB or less runs 256-token prefill chunks so that every expert fits in the card (STRATA_INK_GGUF_CHUNK256=0 turns it off)
    // (the R9700 and Strix Halo opt-ins keep their own chunk when they are active; the compact-GGUF chunk applies to every other run)
    int effective_chunk() const override {
        if (r9700_ && r9700_->cfg.prefill_chunk > 0) return r9700_->cfg.prefill_chunk;
        if (halo_ && halo_->cfg.prefill_chunk > 0) return halo_->cfg.prefill_chunk;
        return hip_eff_chunk_;
    }
    int hip_eff_chunk_ = 0;

    bool dspark_ready() const override { return has_dspark_ || has_df2_; }

    // Opt-in router tail skip (cuda/ink_tail_skip.cuh): the HIP router reads the process-wide setting at every launch; the direct MoE path applies it.
    bool set_tail_skip(const std::string& spec, std::string& err) override {
        strata::ink::InkTailCfg c;
        if (!strata::ink::ink_tail_parse(spec, c, err)) return false;
        (void)strata::ink::ink_tail_cfg();
        strata::ink::ink_tail_cfg_ref() = c;
        return true;
    }

    bool supports_candidates() const noexcept override {
        return r9700_ != nullptr && r9700_->cfg.cand_rows;
    }

    bool supports_sampled_spec() const noexcept override {
        if (r9700_ != nullptr) return r9700_->cfg.spec_opt && has_dspark_;
        return halo_ && halo_->cfg.sampled_tree && has_dspark_;
    }

    // The one batched multi-slot speculative hook of the shared serve loop (ink_backend.h); the R9700 and the Strix Halo each implement it.
    bool supports_batched_dspark() const noexcept override {
        // The default set runs the 0.2.23 batched multi-slot drafter step (copied from base 8db8753d5; it needs the candidate rows); p620: without it the DFlash 2 default is 17% slower in steady C64 decode than base. EXACT does not.
        if (r9700_ != nullptr) return !r9700_->cfg.exact && r9700_->cfg.spec_opt && max_slots_ > 1 && (r9700_v2() || r9700_->cfg.cand_rows);
        return halo_ && halo_->cfg.c64_spec && !halo_->cfg.exact_mode && has_dspark_;
    }

    int max_macro_prefill_tokens() const noexcept override {
        if (r9700_v2() && r9700_->cfg.prefill_chunk > 0) return r9700_->cfg.prefill_chunk;
        return 0;
    }

    bool prefers_async_prompt_ckpt() const noexcept override {
        if (r9700_ != nullptr) return r9700_->cfg.async_ckpt;
        return halo_ && halo_->cfg.async_ckpt;
    }

    int preferred_prefill_cap_with_decoders() const noexcept override {
        if (r9700_ != nullptr) {
            if (r9700_v2() && max_slots_ >= 16 && r9700_->cfg.prefill_chunk > 0) return r9700_->cfg.prefill_chunk;
            if (r9700_->cfg.async_ckpt) return 256;
        }
        return 0;
    }

    bool supports_bco_prewarm() const noexcept override {
        return r9700_ != nullptr && r9700_->cfg.async_ckpt;
    }

    bool bco_prewarm(int slot, const int32_t* ids, int count, std::string& err) override {
        if (!r9700_ || slot < 0 || slot >= max_slots_ || !slots_[slot].allocated) return false;
        const int target_ctx = std::max(64, count);
        const int swa_pages = std::min(16, (swa_ring_ + kKvPageTokens - 1) / kKvPageTokens);
        const int glob_pages = std::min(16, (target_ctx + kKvPageTokens - 1) / kKvPageTokens);
        for (int lp = 0; lp < swa_pages; ++lp) {
            for (auto& p : swa_pools_) { if (!p.ensure_page(slot, lp, stream_, err)) return false; }
        }
        for (int lp = 0; lp < glob_pages; ++lp) {
            for (auto& p : glob_pools_) { if (!p.ensure_page(slot, lp, stream_, err)) return false; }
        }
        for (auto& p : swa_pools_) { if (!p.sync_pt(stream_, err)) return false; }
        for (auto& p : glob_pools_) { if (!p.sync_pt(stream_, err)) return false; }
        if (ids && count > 0) {
            const int chunk = std::max(1, effective_chunk());
            StepBatch batch;
            int pos = 0;
            while (pos < count) {
                const int take = std::min(chunk, count - pos);
                batch.clear();
                for (int k = 0; k < take; ++k) batch.push(slot, pos + k, ids[pos + k], false);
                if (!forward_batch(batch, nullptr, nullptr, err)) return false;
                pos += take;
            }
        }
        return true;
    }

    std::string device_info() const override {
        char buf[512];
        if (ep2_active_) {
            std::snprintf(buf, sizeof(buf),
                          "%s (%s, %d CUs) + %s (%s, %d CUs) [EP-2GPU split=%.2f, p2p=%s, eff=%.2f GiB, chunk<=%d, blasLt=%d, hybrid=%d]",
                          mem_info_.device_name, mem_info_.arch_name, mem_info_.cu_count,
                          peer_mem_info_.device_name, peer_mem_info_.arch_name, peer_mem_info_.cu_count,
                          ep_split_, ep2_p2p_ ? "on" : "pinned",
                          static_cast<double>(mem_info_.effective_total_bytes + peer_mem_info_.effective_total_bytes) / 1073741824.0,
                          guard_.max_prefill_chunk,
                          blaslt_.ready() ? 1 : 0,
                          hybrid_.active() ? 1 : 0);
        } else if (halo_) {
            std::snprintf(buf, sizeof(buf),
                          "%s (%s, %d CUs, UMA=%d, eff=%.2f GiB, chunk<=%d, blasLt=%d, hybrid=%d, StrixHalo=%s)",
                          mem_info_.device_name, mem_info_.arch_name, mem_info_.cu_count,
                          mem_info_.is_uma ? 1 : 0,
                          static_cast<double>(mem_info_.effective_total_bytes) / 1073741824.0,
                          guard_.max_prefill_chunk,
                          blaslt_.ready() ? 1 : 0,
                          hybrid_.active() ? 1 : 0,
                          halo_->cfg.exact_mode ? "exact" : "fast");
        } else {
            if (r9700_) {
                std::snprintf(buf, sizeof(buf), "%s (%s, %d CUs, UMA=%d, eff=%.2f GiB, chunk<=%d, blasLt=%d, hybrid=%d, r9700=%s)",
                              mem_info_.device_name, mem_info_.arch_name, mem_info_.cu_count,
                              mem_info_.is_uma ? 1 : 0,
                              static_cast<double>(mem_info_.effective_total_bytes) / 1073741824.0,
                              guard_.max_prefill_chunk,
                              blaslt_.ready() ? 1 : 0,
                              hybrid_.active() ? 1 : 0,
                              r9700_->cfg.exact ? "exact" : "fast");
            } else {
                std::snprintf(buf, sizeof(buf), "%s (%s, %d CUs, UMA=%d, eff=%.2f GiB, chunk<=%d, blasLt=%d, hybrid=%d)",
                              mem_info_.device_name, mem_info_.arch_name, mem_info_.cu_count,
                              mem_info_.is_uma ? 1 : 0,
                              static_cast<double>(mem_info_.effective_total_bytes) / 1073741824.0,
                              guard_.max_prefill_chunk,
                              blaslt_.ready() ? 1 : 0,
                              hybrid_.active() ? 1 : 0);
            }
        }
        return std::string(buf);
    }

    // The main card's memory alone (the picture-reader rule, ink_vision_policy.h; stats() adds the second card's in ep2).
    size_t primary_device_bytes() const override { return mem_info_.effective_total_bytes; }

    BackendStats stats() const override {
        BackendStats st;
        st.vram_experts_loaded = vram_experts_loaded_;
        st.ram_experts_loaded = ram_experts_loaded_;
        st.total_experts = !adj_dir_.empty() ? adj_dir_.size() : (model_ ? model_->expert_directory().size() : 0);
        st.vram_used_bytes = vram_used_bytes() + (ep2_active_ ? peer_expert_gpu_arena_.bytes : 0)
                           + (halo_ ? halo_->slab_arena.total_allocated_bytes : 0);
        st.vram_total_bytes = mem_info_.effective_total_bytes + (ep2_active_ ? peer_mem_info_.effective_total_bytes : 0);
        st.max_slots = max_slots_;
        for (const auto& s : slots_) if (s.allocated) ++st.active_slots;
        st.kv_dtype = default_kv_dtype_;
        return st;
    }

    bool init(const InkModelFile& model, const BackendOpts& opts, std::string& err) override {
        cleanup();
#if defined(__linux__)
        if (const std::string nb = strata::platform::numa_balancing::keep_scanner_off(); !nb.empty()) {
            std::fprintf(stderr, "%s\n", nb.c_str());
        }
#endif
        model_ = &model;
        opts_ = opts;
        c_ = model.m.c;
        dspark_cfg_ = model.m.dspark;
        // Debug only (--spec-check): STRATA_INK_TAP_VISITS=a,b,c,d takes the four host taps after those visits instead of the
        // drafter's [5, 23, 41, 48]; the drafter reads the same taps, so use it with --draft off or in a check run only.
        if (const char* tv = std::getenv("STRATA_INK_TAP_VISITS"); tv && tv[0] && dspark_cfg_.target_visits.size() >= 4) {
            std::vector<int> vv;
            for (const char* q = tv; *q;) {
                char* ee = nullptr;
                const long x = std::strtol(q, &ee, 10);
                if (ee == q) break;
                vv.push_back(static_cast<int>(x));
                q = (*ee == ',') ? ee + 1 : ee;
            }
            if (vv.size() == 4) for (int i = 0; i < 4; ++i) dspark_cfg_.target_visits[i] = vv[i];
        }

        if (kv_dtype_is_int_quant(opts.kv_dtype)) {
            err = "[ink-hip] --kv k8v4/k8v8 is not supported on the HIP backend (allocates fp16-sized pages); use --kv fp8 or fp16";
            return false;
        }
        int dev_count = 0;
        if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count < 1) {
            err = "[ink-hip] no HIP devices visible";
            return false;
        }
        gpu0_id_ = (!opts.gpu_ids.empty()) ? opts.gpu_ids[0] : opts.gpu_index;
        gpu0_id_ = std::max(0, std::min(gpu0_id_, dev_count - 1));
        gpu1_id_ = -1;
        ep2_active_ = false;
        ep2_p2p_ = false;
        ep_split_ = std::clamp(opts.ep_split, 0.1, 0.9);

        if (!hip_ok(hipSetDevice(gpu0_id_), "hipSetDevice", err)) return false;
        if (!hip_ok(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "hipStreamCreate", err)) return false;

        mem_info_ = query_device_memory(gpu0_id_);
#if defined(__linux__)
        if (mem_info_.is_uma) {
            if (std::FILE* osf = std::fopen("/proc/sys/kernel/osrelease", "r")) {
                char osrel[256] = {0};
                if (std::fgets(osrel, sizeof(osrel), osf) &&
                    (std::strstr(osrel, "microsoft") || std::strstr(osrel, "Microsoft") || std::strstr(osrel, "WSL"))) {
                    std::fprintf(stderr,
                                 "[ink-hip] WARNING: WSL2 on integrated Ryzen APU (%s) hits ROCm 10.2 #10097 aperture faults; "
                                 "use native Windows HIP or bounded bounce buffers\n",
                                 mem_info_.arch_name);
                }
                std::fclose(osf);
            }
        }
#endif

        // Dual-GPU Expert Parallelism setup (--gpus 2 / --gpus 0,1 / --devices 0,1)
        if ((opts.gpus >= 2 || opts.gpu_ids.size() >= 2) && dev_count >= 2) {
            int g1 = -1;
            if (opts.gpu_ids.size() >= 2) {
                for (size_t k = 1; k < opts.gpu_ids.size(); ++k) {
                    if (opts.gpu_ids[k] >= 0 && opts.gpu_ids[k] < dev_count && opts.gpu_ids[k] != gpu0_id_) {
                        g1 = opts.gpu_ids[k];
                        break;
                    }
                }
            }
            if (g1 < 0) g1 = (gpu0_id_ == 0) ? 1 : 0;
            if (g1 >= 0 && g1 < dev_count && g1 != gpu0_id_) {
                gpu1_id_ = g1;
                if (!hip_ok(hipSetDevice(gpu1_id_), "hipSetDevice peer", err)) return false;
                peer_mem_info_ = query_device_memory(gpu1_id_);
                if (!hip_ok(hipStreamCreateWithFlags(&peer_stream_, hipStreamNonBlocking), "hipStreamCreate peer", err) ||
                    !hip_ok(hipEventCreateWithFlags(&ev_g1_done_, hipEventDisableTiming), "hipEventCreate peer", err)) {
                    (void)hipSetDevice(gpu0_id_);
                    return false;
                }
                if (!hip_ok(hipSetDevice(gpu0_id_), "hipSetDevice restore0", err) ||
                    !hip_ok(hipEventCreateWithFlags(&ev_g0_to_g1_, hipEventDisableTiming), "hipEventCreate g0", err)) {
                    return false;
                }
                // Probe P2P with a 16-byte hardware roundtrip check; fall back to host-pinned bounce if unsupported or broken!
                const char* force_pinned = std::getenv("INK_HIP_PEER_PINNED");
                if (!(force_pinned && force_pinned[0] == '1')) {
                    int p01 = 0, p10 = 0;
                    if (hipDeviceCanAccessPeer(&p01, gpu0_id_, gpu1_id_) == hipSuccess &&
                        hipDeviceCanAccessPeer(&p10, gpu1_id_, gpu0_id_) == hipSuccess &&
                        p01 && p10) {
                        (void)hipSetDevice(gpu0_id_);
                        hipError_t e1 = hipDeviceEnablePeerAccess(gpu1_id_, 0);
                        if (e1 == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); e1 = hipSuccess; }
                        (void)hipSetDevice(gpu1_id_);
                        hipError_t e2 = hipDeviceEnablePeerAccess(gpu0_id_, 0);
                        if (e2 == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); e2 = hipSuccess; }
                        if (e1 == hipSuccess && e2 == hipSuccess) {
                            uint32_t h_tx[4] = {0x12345678u, 0xCAFEBABEu, 0xA5A55A5Au, 0xDEADBEEFu};
                            uint32_t h_rx01[4] = {0, 0, 0, 0};
                            uint32_t h_rx10[4] = {0, 0, 0, 0};
                            uint32_t *d0 = nullptr, *d1 = nullptr;
                            (void)hipSetDevice(gpu0_id_);
                            hipError_t a0 = hipMalloc(&d0, sizeof(h_tx));
                            (void)hipSetDevice(gpu1_id_);
                            hipError_t a1 = hipMalloc(&d1, sizeof(h_tx));
                            bool hw_ok = false;
                            if (a0 == hipSuccess && a1 == hipSuccess) {
                                (void)hipSetDevice(gpu0_id_);
                                (void)hipMemcpy(d0, h_tx, sizeof(h_tx), hipMemcpyHostToDevice);
                                (void)hipSetDevice(gpu1_id_);
                                (void)hipMemset(d1, 0, sizeof(h_tx));
                                hipError_t c01 = hipMemcpyPeer(d1, gpu1_id_, d0, gpu0_id_, sizeof(h_tx));
                                (void)hipMemcpy(h_rx01, d1, sizeof(h_tx), hipMemcpyDeviceToHost);
                                (void)hipSetDevice(gpu0_id_);
                                (void)hipMemset(d0, 0, sizeof(h_tx));
                                hipError_t c10 = hipMemcpyPeer(d0, gpu0_id_, d1, gpu1_id_, sizeof(h_tx));
                                (void)hipMemcpy(h_rx10, d0, sizeof(h_tx), hipMemcpyDeviceToHost);
                                hw_ok = (c01 == hipSuccess && c10 == hipSuccess &&
                                         std::memcmp(h_tx, h_rx01, sizeof(h_tx)) == 0 &&
                                         std::memcmp(h_tx, h_rx10, sizeof(h_tx)) == 0);
                            }
                            if (d0) { (void)hipSetDevice(gpu0_id_); (void)hipFree(d0); }
                            if (d1) { (void)hipSetDevice(gpu1_id_); (void)hipFree(d1); }
                            if (hw_ok) {
                                ep2_p2p_ = true;
                            } else {
                                std::fprintf(stderr,
                                             "[ink-hip] Hardware P2P roundtrip probe FAILED (GPU%d<->GPU%d); using pinned-host DMA fallback\n",
                                             gpu0_id_, gpu1_id_);
                                (void)hipSetDevice(gpu0_id_);
                                if (hipDeviceDisablePeerAccess(gpu1_id_) != hipSuccess) (void)hipGetLastError();
                                (void)hipSetDevice(gpu1_id_);
                                if (hipDeviceDisablePeerAccess(gpu0_id_) != hipSuccess) (void)hipGetLastError();
                            }
                        }
                    }
                }
                (void)hipSetDevice(gpu0_id_);
                ep2_active_ = true;
            }
        }
        guard_ = compute_dispatch_guard(mem_info_.arch_name, mem_info_.cu_count, mem_info_.is_uma,
#if defined(_WIN32)
                                        true
#else
                                        false
#endif
        );
        // HIP reports WGPs, not CUs, on RDNA (an R9700's 64 CUs read as 32), so a big discrete card lands in the <= 36 class (2048).
        // STRATA_INK_MAX_PREFILL_CHUNK=N sets the cap by hand.
        if (const char* ev = std::getenv("STRATA_INK_MAX_PREFILL_CHUNK"); ev && std::atoi(ev) >= 64) {
            guard_.max_prefill_chunk = std::atoi(ev);
        }
        std::fprintf(stderr, "[ink-hip] dispatch guard: max_prefill_chunk %d (cu_count %d as HIP reports it)\n",
                     guard_.max_prefill_chunk, mem_info_.cu_count);

        // Opt-in AMD Radeon AI PRO R9700 32GB (gfx1201) fast/exact path (STRICTLY OFF by default!)
        if (r9700::master_requested()) {
            const r9700::Config rcfg = r9700::resolve_config(gpu0_id_, ep2_active_, gpu1_id_);
            if (rcfg.enabled) {
                r9700_ = std::make_unique<r9700::R9700State>();
                r9700_->cfg = rcfg;
                // The DEFAULT set (the 0.2.23 set: not EXACT, no fast kernel set) has a memory-safe chunk rule (owner 2026-11-30, measured on p620 at 32K prompts):
                //  - STRATA_INK_R9700_CHUNK written out: honored (up to 16384), no rule, no guard.
                //  - 16 and more slots: 512 per step, as 0.2.23 and base 8db8753d5 (the big chunk gave no speed at P=16: 1277 s against 1275 s, and cost VRAM).
                //  - 2..15 slots: 2048 per step, as 0.2.23 and base.
                //  - one slot: 8192 (0.2.23 ran 8192 as well; prompts read 1.74x faster than 0.2.23 through the chunk attention, same tokens), unless the VRAM guard below (after the load, one slot only)
                //    says the card is too full.
                const bool r9700_default_set = !r9700_->cfg.exact && !r9700_->cfg.v2;
                const bool r9700_chunk_explicit = r9700::detail::env_set("STRATA_INK_R9700_CHUNK");
                // Candidate rows (the on-GPU top-128 rows): the same slot split as the chunk rule (owner 2026-11-30, p620). Off at 1..4 slots, where they cost 1.6% of DFlash 2 decode against base
                // with identical tokens; on above 4 slots, where they are worth 7 to 9% at C64 (the fast kernel set and EXACT keep them on). STRATA_INK_R9700_CAND written out always wins.
                if (!r9700_->cfg.exact && !r9700_->cfg.fast_kernels) {
                    if (r9700::detail::env_set("STRATA_INK_R9700_CAND")) r9700_cand_note_ = std::string("candidate rows ") + (r9700_->cfg.cand_rows ? "on" : "off") + " (STRATA_INK_R9700_CAND written out)";
                    else {
                        r9700_->cfg.cand_rows = r9700_->cfg.v2 || opts.parallel > 1;   // v2: a fast switch set by hand keeps them on, as before
                        r9700_cand_note_ = std::string("candidate rows ") + (r9700_->cfg.cand_rows ? "on" : "off") + (opts.parallel > 1 ? " (2 or more slots: the batched drafter step needs them)" : " (one slot)");
                    }
                } else {
                    r9700_cand_note_ = std::string("candidate rows ") + (r9700_->cfg.cand_rows ? "on" : "off") + (r9700_->cfg.exact ? " (EXACT)" : " (fast kernel set)");
                }
                if (r9700_default_set && rcfg.prefill_chunk > 0) {
                    if (r9700_chunk_explicit) {
                        r9700_->cfg.prefill_chunk = rcfg.prefill_chunk;
                        guard_.max_prefill_chunk = std::max(guard_.max_prefill_chunk, rcfg.prefill_chunk);
                        std::fprintf(stderr, "[ink-hip] R9700 prefill chunk %d per step: STRATA_INK_R9700_CHUNK written out wins over the default rule; %s\n", rcfg.prefill_chunk, r9700_cand_note_.c_str());
                    } else if (opts.parallel >= 16) {
                        r9700_->cfg.prefill_chunk = std::min(rcfg.prefill_chunk, 512);
                        guard_.max_prefill_chunk = std::min(guard_.max_prefill_chunk, 512);
                        std::fprintf(stderr, "[ink-hip] R9700 prefill chunk 512 per step (default rule: 16 or more parallel slots, as 0.2.23; STRATA_INK_R9700_CHUNK=N written out or --fast-kernels changes it); %s\n", r9700_cand_note_.c_str());
                    } else {
                        const int big = (opts.parallel > 1) ? std::min(rcfg.prefill_chunk, 2048) : rcfg.prefill_chunk;
                        r9700_->cfg.prefill_chunk = big;
                        guard_.max_prefill_chunk = std::max(guard_.max_prefill_chunk, big);
                        if (opts.parallel == 1 && big > 512) r9700_chunk_pending_ = big;   // the VRAM guard decides after the load, where the free VRAM is known; it logs the mode
                        else std::fprintf(stderr, "[ink-hip] R9700 prefill chunk %d per step (default rule: %d parallel slot%s, as 0.2.23); %s\n", big, opts.parallel, opts.parallel == 1 ? "" : "s", r9700_cand_note_.c_str());
                    }
                } else if (opts.parallel >= 16) {
                    if (r9700_->cfg.exact || !r9700_->cfg.v2) {   // EXACT: 512 per step at 16+ users, as in 0.2.23
                        r9700_->cfg.prefill_chunk = std::min(r9700_->cfg.prefill_chunk, 512);
                        guard_.max_prefill_chunk = std::min(guard_.max_prefill_chunk, 512);
                    } else {
                        // One step's scratch is about 0.45 MiB per token (7.5 GiB at 16384 tokens, allocated after the experts took the card): the default is 2048 tokens
                        // (about 1 GiB), as for 2..15 users. STRATA_INK_R9700_CHUNK set explicitly (up to 16384) is honored, and a failed scratch allocation
                        // retries in smaller pieces (shrink_cuts_after_oom).
                        const int cap_c = std::min(rcfg.prefill_chunk, r9700::detail::env_set("STRATA_INK_R9700_CHUNK") ? 16384 : 2048);
                        r9700_->cfg.prefill_chunk = cap_c;
                        guard_.max_prefill_chunk = std::max(guard_.max_prefill_chunk, cap_c);
                    }
                } else if (rcfg.prefill_chunk > 0) {
                    const int cap_c = (opts.parallel > 1) ? std::min(rcfg.prefill_chunk, 2048) : rcfg.prefill_chunk;
                    r9700_->cfg.prefill_chunk = cap_c;
                    guard_.max_prefill_chunk = std::max(guard_.max_prefill_chunk, cap_c);
                }
                std::fprintf(stderr,
                             "[ink-hip] R9700 opt-in active (mode=%s, q8_trunk=%d, gqa4=%d, kcoal=%d, q4_scr=%d, df2_fast=%d, fp8_moe=%d, chunk=%d)\n",
                             r9700_->cfg.exact ? "EXACT" : (r9700_->cfg.v2 ? "FAST" : "DEFAULT (0.2.23 set)"),
                             (int)r9700_->cfg.q8_trunk, (int)r9700_->cfg.gqa4_attn, (int)r9700_->cfg.kcoal_moe,
                             (int)r9700_->cfg.q4_screen, (int)r9700_->cfg.df2_fast, (int)r9700_->cfg.fp8_moe,
                             r9700_->cfg.prefill_chunk);
            }
        }

        // Opt-in AMD Strix Halo (gfx1151) specialization: zero HIP calls & zero drift when STRATA_INK_STRIXHALO is OFF!
        // (The two opt-ins are for different cards and never both active: R9700 is gfx1201 discrete, Strix Halo is gfx1151 UMA.)
        if (r9700_ == nullptr)
        if (const StrixHaloCfg hcfg = query_strixhalo_cfg(gpu0_id_, ep2_active_, gpu1_id_); hcfg.enabled) {
            halo_ = std::make_unique<StrixHaloState>();
            halo_->cfg = hcfg;
            (void)halo_->tdr_slicer.init();
            if (hcfg.tri_engine) halo_->npu_probe.init();
            if (hcfg.prefill_chunk > 0) guard_.max_prefill_chunk = hcfg.prefill_chunk;
            if (hcfg.wddm_flush_stride >= 0) guard_.visit_flush_stride = hcfg.wddm_flush_stride;
            if (hcfg.zen5_l3) pin_zen5_physical_core_high_qos(0);
            if (!hcfg.default_set) std::fprintf(stderr,
                         "[ink-halo] Strix %s %s mode ACTIVE (chunk=%d flush=%d slab=%d swa_fused=%d "
                         "pass0=%d(%d) tree16=%d sample=%d u4=%d pld=%d c64=%d | pf_i8=%d pf_iu4=%d q8_trunk=%d fp8_c64=%d turbo=%d | "
                         "DirectML=%d XRT=%d)\n",
                         mem_info_.arch_name,
                         hcfg.exact_mode ? "EXACT" : "FAST",
                         guard_.max_prefill_chunk, guard_.visit_flush_stride,
                         (int)hcfg.slab_arena, (int)hcfg.swa_fused,
                         (int)hcfg.pass0_prune, hcfg.pass0_survive,
                         (int)hcfg.tree16, (int)hcfg.sampled_tree, (int)hcfg.screen_u4,
                         (int)hcfg.pld, (int)hcfg.c64_opt,
                         (int)hcfg.pf_i8_64, (int)hcfg.pf_iu4, (int)hcfg.trunk_q8, (int)hcfg.fp8_kv_c64, (int)hcfg.turbo_tail_skip,
                         (int)halo_->npu_probe.directml_present, (int)halo_->npu_probe.xrt_present);
        }

        // The K/V type for `--kv auto`: the 0.2.23 rule, unchanged (owner, 2026-12-01: FP16 on AMD, because FP8 costs the R9700 7% decode at 4K and 17% at 32K): FP16, and FP8 from 16 slots
        // on a card of 36 GiB or less (strata/core/ink_kv_rule.hpp states it). The 0.2.23 extras stay: STRATA_HIP_KV_FP8_SMALL=1 gives the 13 GiB and smaller discrete cards the FP8 K/V,
        // the Strix Halo FP8_KV_C64 set takes it from 16 slots, and the post-load check below still picks FP8 when the FP16 K/V does not fit. An explicit --kv wins.
        default_kv_dtype_ = opts.kv_dtype;
        std::string kv_why = "--kv given";
        if (opts.kv_dtype_auto) {
            strata::core::InkKvAutoIn ai;
            ai.parallel = opts.parallel;
            ai.vram_bytes = static_cast<unsigned long long>(mem_info_.effective_total_bytes);
            ai.fp8_by_default = false;
            ai.fp8_from_slots = strata::core::kKvManySlots;
            ai.fp8_slots_card_cap = strata::core::kKvManySlotsCardBytes;
            ai.fp16_why = "AMD default: FP16 (FP8 from 16 slots on a card of 36 GiB or less; --kv fp8 asks for it)";
            const strata::core::InkKvAutoOut ao = strata::core::ink_kv_auto_rule(ai);
            default_kv_dtype_ = ao.kind == strata::core::InkKvKind::FP8 ? KvDtype::FP8_E4M3 : KvDtype::FP16;
            kv_why = ao.why;
            const bool kv_fp8_small = std::getenv("STRATA_HIP_KV_FP8_SMALL") && std::getenv("STRATA_HIP_KV_FP8_SMALL")[0] == '1';
            if (default_kv_dtype_ == KvDtype::FP16 && kv_fp8_small && !mem_info_.is_uma && mem_info_.effective_total_bytes <= 13ULL * 1073741824ULL) {
                default_kv_dtype_ = KvDtype::FP8_E4M3;
                kv_why = "STRATA_HIP_KV_FP8_SMALL=1 on a card of 13 GiB or less";
            } else if (default_kv_dtype_ == KvDtype::FP16 && halo_ && halo_->cfg.fp8_kv_c64 && opts.parallel >= 16) {
                default_kv_dtype_ = KvDtype::FP8_E4M3;
                kv_why = "Strix Halo FP8_KV_C64 set, --parallel " + std::to_string(opts.parallel) + " >= 16";
            }
        }
        std::fprintf(stderr, "%s\n", strata::core::ink_kv_choice_line("hip", default_kv_dtype_ == KvDtype::FP8_E4M3 ? strata::core::InkKvKind::FP8 : strata::core::InkKvKind::FP16,
                                                                      !opts.kv_dtype_auto, kv_why).c_str());
        max_slots_ = std::max(1, std::min(kMaxParallelSlots, opts.parallel));
        max_ctx_ = std::max(256, opts.max_ctx);
        // SWA KV ring. forward_batch_chunk stores K/V of all B batch tokens before attention reads the ring, so a
        // ring of exactly swa_win positions lets a later token of the same batch overwrite a key that an earlier
        // query of that batch still needs (ring slot (p - swa_win + j) % swa_win == (p + j) % swa_win).
        // A ring of swa_win + S positions is safe for any batch whose per-slot position span is <= S + 1, so the
        // ring gets the prefill chunk as margin (as the CUDA backend: swa_ring = kInkSwaWin + max_batch,
        // cuda/ink_runner.cuh) and forward_batch splits larger batches at S. Rounded to whole 64-token pages, capped
        // at max_ctx (positions below the ring size never wrap). STRATA_INK_SWA_RING=N overrides the ring size
        // (N = swa_win restores the old exact-window ring and its overwrite, for A/B checks only).
        if (halo_ && halo_->cfg.swa_fused) {
            // Fixed SWA ring = swa_win + 64 (1088) regardless of prefill_chunk=8192:
            //  - B >= 64 contiguous single-slot prefill reads intra-chunk K/V from k_cv/v_cv & commits only tail min(B, swa_ring_)
            //  - B < 64 batches stay 100% safe inside the 64-token ring margin!
            const int win = std::max(1, c_.swa_win);
            const int ctx_cap = (std::max(max_ctx_, win) + kKvPageTokens - 1) / kKvPageTokens * kKvPageTokens;
            swa_ring_ = std::max(win, std::min(win + kKvPageTokens, ctx_cap));
            swa_span_cap_ = (swa_ring_ > win && swa_ring_ < ctx_cap) ? (swa_ring_ - win) : 0;
            std::fprintf(stderr, "[ink-halo] Fixed SWA KV ring %d positions (intra-chunk FlashAttn handles chunk<=%d)\n",
                         swa_ring_, guard_.max_prefill_chunk);
        } else {
            const int win = std::max(1, c_.swa_win);
            const char* env_ring = std::getenv("STRATA_INK_SWA_RING");
            if (r9700_ && r9700_->cfg.fixed_swa_ring && !(env_ring && *env_ring)) {
                // Fixed swa_ring_=1024: contiguous prefill chunks read intra-chunk K/V directly from contiguous buffers
                // and commit only the final min(B, 1024) tail AFTER attention -> zero ring overwrite & saves GiBs at C64!
                swa_ring_ = (win + kKvPageTokens - 1) / kKvPageTokens * kKvPageTokens;
                swa_span_cap_ = 0;
                std::fprintf(stderr, "[ink-hip] R9700 fixed SWA KV ring %d positions (window %d, intra-chunk decoupled)\n",
                             swa_ring_, win);
            } else {
                int ring = win + std::max(opts.chunk, 64);
                if (env_ring && *env_ring) {
                    const int v = std::atoi(env_ring);
                    if (v >= win) ring = v;
                }
                ring = (ring + kKvPageTokens - 1) / kKvPageTokens * kKvPageTokens;
                const int ctx_cap = (std::max(max_ctx_, win) + kKvPageTokens - 1) / kKvPageTokens * kKvPageTokens;
                swa_ring_ = std::max(win, std::min(ring, ctx_cap));
                swa_span_cap_ = (swa_ring_ > win && swa_ring_ < ctx_cap) ? (swa_ring_ - win) : 0;
                std::fprintf(stderr, "[ink-hip] SWA KV ring %d positions (window %d, forward_batch span cap %d)\n",
                             swa_ring_, win, swa_span_cap_);
            }
        }

        if (const char* ev = std::getenv("STRATA_INK_EXACT_ROWS")) exact_verify_enabled_ = !(ev[0] == '0');
        if (const char* ev = std::getenv("STRATA_INK_HASH"); ev && ev[0] == '1') {
            dbg_hash_on_ = alloc_gpu_buffer(d_dbg_hash_, static_cast<size_t>(kTreeMaxM) * kDbgSlots * 8, mem_info_.is_uma) == hipSuccess;
        }
        // Initialize dynamic hipBLASLt Tensile runner (RDNA3/3.5/4; cleanly falls back on RDNA2 or missing DLL/SO)
        (void)blaslt_.init(mem_info_.is_uma, mem_info_.gen);
        blaslt_.warmup(mem_info_.is_uma, stream_);
        // M >= 8 unlocks hipBLASLt for B=8 DSpark verify, DSpark 3L drafter, and c=8..64 batching!
        blaslt_min_m_ = 8;
        if (const char* ev = std::getenv("STRATA_HIPBLASLT_MIN_M")) {
            const int v = std::atoi(ev);
            if (v >= 1) blaslt_min_m_ = v;
        }
        // Fused zero-DRAM-write 2-launch INT8/FP16 WMMA Grouped-MoE beats unpack-once on both R9700 & Strix Halo
        // (10x less memory traffic, 300x fewer launches!). Keep unpack-once env-tunable via STRATA_HIPBLASLT_MOE_MIN_B.
        blaslt_moe_min_b_ = 999999;
        if (const char* ev = std::getenv("STRATA_HIPBLASLT_MOE_MIN_B")) {
            const int v = std::atoi(ev);
            if (v >= 16) blaslt_moe_min_b_ = v;
        }
        // RDNA4 (gfx120x) has true 2x-rate 16x16x32 iu8 WMMA; RDNA3/3.5 (gfx11xx) wins with double-buffered FP16 WMMA!
        use_i8_moe_wmma_ = (mem_info_.gen == AmdGen::Rdna4);
        if (const char* ev = std::getenv("STRATA_HIP_MOE_I8")) {
            use_i8_moe_wmma_ = (std::atoi(ev) != 0);
        }
        if (blaslt_.ready() && blaslt_moe_min_b_ < 999999) {
            const size_t w13_b = static_cast<size_t>(2 * c_.inter) * c_.hidden * sizeof(half_t);
            const size_t w2_b  = static_cast<size_t>(c_.hidden) * c_.inter * sizeof(half_t);
            (void)alloc_gpu_buffer(d_exp_w13_f16_, w13_b, mem_info_.is_uma);
            (void)alloc_gpu_buffer(d_exp_w2_f16_,  w2_b,  mem_info_.is_uma);
        }

        // 1. Load Section 1 trunk + DSpark arena (supports .strata v1.1, .gguf, and .safetensors!)
        std::vector<uint8_t> sec1;
        if (!model.read_section1(sec1, err)) return false;

        const std::string embed_k = "model.llm.embed.weight";
        const std::string unemb_k = "model.llm.unembed.weight";

        for (const auto& kv : model.m.trunk) {
            const std::string& name = kv.first;
            const TInfo& ti = kv.second;
            if (name == embed_k || name == unemb_k) {
                GpuPackedTensor pt;
                pt.info = ti;
                if (name == embed_k && model.m.embed_host_tail && ti.bytes > 0) {
                    // compact GGUF trunk (GSQ-RCO files): the 0.9 GB embedding table stays in pinned mapped host RAM, a lookup reads one 4.6 KB row over PCIe
                    if (!hip_ok(alloc_gpu_buffer(pt.buf, ti.bytes, true, true), "alloc host embed", err)) return false;
                    std::memcpy(pt.buf.host_ptr, sec1.data() + ti.off, ti.bytes);
                } else if (!upload_raw(pt.buf, sec1.data() + ti.off, ti.bytes, err)) return false;
                packed_trunk_[name] = pt;
            } else if (is_large_2d_matmul(name, ti)) {
                auto f32 = decode_sec1_f32(sec1.data(), ti);
                auto bf16 = f32_vec_to_bf16(f32);
                GpuBuffer b;
                if (!upload_raw(b, bf16.data(), bf16.size() * sizeof(uint16_t), err)) return false;
                trunk_bf16_[name] = b;
            } else {
                auto f32 = decode_sec1_f32(sec1.data(), ti);
                // Keep small host copy for cross-pass queries and static ShortConv preprocessing
                if (name == "model.llm.middle_cycle_cross_pass_queries" ||
                    name == "model.llm.middle_cycle_cross_pass_kv_queries" ||
                    name.find("sconv") != std::string::npos) {
                    host_tmp_[name] = f32;
                }
                GpuBuffer b;
                if (!upload_raw(b, f32.data(), f32.size() * sizeof(float), err)) return false;
                trunk_f32_[name] = b;
                if (name.find(".mlp.gate.weight") != std::string::npos) {
                    auto bf16 = f32_vec_to_bf16(f32);
                    GpuBuffer gb;
                    if (!upload_raw(gb, bf16.data(), bf16.size() * sizeof(uint16_t), err)) return false;
                    trunk_bf16_[name] = gb;
                }
            }
        }

        // Precompute stacked cross-pass msg_queries [4, D] per core layer -> upload to GPU
        {
            const auto& q_cp = host_tmp_.at("model.llm.middle_cycle_cross_pass_queries");
            const auto& kv_cp = host_tmp_.at("model.llm.middle_cycle_cross_pass_kv_queries");
            const int core_len = c_.core_end - c_.core_start;
            d_msg_queries_.resize(c_.n_phys);
            for (int i = 0; i < core_len; ++i) {
                std::vector<float> mq(4u * c_.hidden);
                std::memcpy(mq.data() + 0 * c_.hidden, q_cp.data()  + (2 * i + 0) * c_.hidden, c_.hidden * sizeof(float));
                std::memcpy(mq.data() + 1 * c_.hidden, kv_cp.data() + (2 * i + 0) * c_.hidden, c_.hidden * sizeof(float));
                std::memcpy(mq.data() + 2 * c_.hidden, kv_cp.data() + (2 * i + 1) * c_.hidden, c_.hidden * sizeof(float));
                std::memcpy(mq.data() + 3 * c_.hidden, q_cp.data()  + (2 * i + 1) * c_.hidden, c_.hidden * sizeof(float));
                if (!upload_raw(d_msg_queries_[c_.core_start + i], mq.data(), mq.size() * sizeof(float), err)) return false;
            }
        }

        // Pre-normalize static ShortConv weights to [C, 4] (lag 3..0) -> upload to GPU
        // Prefill chunks of 64 <= B <= STRATA_INK_TOPUP_MAXB rows: int8 grouped-MoE kernels with 8 waves across the
        // columns (bit-identical to the BM=128 int8 kernels). STRATA_INK_TOPUP_MOE=1 enables (default off).
        topup_moe_ = false;
        if (const char* ev = std::getenv("STRATA_INK_TOPUP_MOE")) topup_moe_ = (std::atoi(ev) != 0);
        topup_maxb_ = 256;
        if (const char* ev = std::getenv("STRATA_INK_TOPUP_MAXB")) topup_maxb_ = std::max(64, std::atoi(ev));
        if (topup_moe_)
            std::fprintf(stderr, "[ink-hip] STRATA_INK_TOPUP_MOE: prefill chunks of 64..%d rows use the 8-wave int8 grouped MoE kernels\n", topup_maxb_);
        for (int il = 0; il < c_.n_phys; ++il) {
            const std::string p = "model.llm.layers." + std::to_string(il);
            auto upload_sc = [&](const std::string& key, const std::vector<float>& vec) -> bool {
                GpuBuffer b;
                if (!upload_raw(b, vec.data(), vec.size() * sizeof(float), err)) return false;
                static_sconv_[key] = b;
                return true;
            };
            if (!upload_sc(p + ".attn_sconv", host_tmp_.at(p + ".attn_sconv.weight"))) return false;
            if (!upload_sc(p + ".mlp_sconv",  host_tmp_.at(p + ".mlp_sconv.weight"))) return false;
            if (c_.is_swa[il]) {
                if (!upload_sc(p + ".k_sconv", host_tmp_.at(p + ".attn.k_sconv.weight"))) return false;
                if (!upload_sc(p + ".v_sconv", host_tmp_.at(p + ".attn.v_sconv.weight"))) return false;
            } else {
                const int kv_dim = c_.n_kv * c_.head_dim;
                const auto& kw = host_tmp_.at(p + ".attn.k_sconv.static_w");
                const auto& vw = host_tmp_.at(p + ".attn.v_sconv.static_w");
                std::vector<float> kt(kv_dim * 4), vt(kv_dim * 4);
                for (int c = 0; c < kv_dim; ++c) {
                    for (int lag = 0; lag < 4; ++lag) {
                        kt[c * 4 + (3 - lag)] = kw[lag * kv_dim + c];
                        vt[c * 4 + (3 - lag)] = vw[lag * kv_dim + c];
                    }
                }
                if (!upload_sc(p + ".k_sconv", kt)) return false;
                if (!upload_sc(p + ".v_sconv", vt)) return false;
            }
        }
        host_tmp_.clear();

        // Concatenate [wq(q_dim); wr(r_dim); gate_a(q_dim); wk(kv_dim); wv(kv_dim)] per layer into 1 contiguous BF16 matrix
        // (0 extra VRAM — frees the 5 individual BF16 buffers immediately -> 1 GEMM instead of 5 per visit!)
        trunk_qkvrg_.resize(c_.n_phys);
        for (int il = 0; il < c_.n_phys; ++il) {
            const std::string p = "model.llm.layers." + std::to_string(il) + ".attn.";
            const std::string ks[5] = {
                p + "wq_du.weight", p + "wr_du.weight", p + "gate_attn.weight",
                p + "wk_dv.weight", p + "wv_dv.weight"
            };
            bool all_bf = true;
            size_t tot_b = 0;
            for (int j = 0; j < 5; ++j) {
                auto it = trunk_bf16_.find(ks[j]);
                if (it == trunk_bf16_.end()) { all_bf = false; break; }
                tot_b += it->second.bytes;
            }
            if (all_bf && tot_b > 0) {
                GpuBuffer cat;
                if (alloc_gpu_buffer(cat, tot_b, mem_info_.is_uma) == hipSuccess) {
                    size_t off = 0;
                    for (int j = 0; j < 5; ++j) {
                        auto& b = trunk_bf16_.at(ks[j]);
                        (void)hipMemcpy(cat.dev_ptr + off, b.dev_ptr, b.bytes, hipMemcpyDeviceToDevice);
                        off += b.bytes;
                    }
                    for (int j = 0; j < 5; ++j) {
                        free_gpu_buffer(trunk_bf16_.at(ks[j]));
                        trunk_bf16_.erase(ks[j]);
                    }
                    trunk_qkvrg_[il] = cat;
                }
            }
        }

        // R9700 FAST v2: Outlier-Protected Q8_g32 + Exact Col-2027 Dense Trunk (saves 586-704 MiB VRAM BEFORE DFlash 2 & expert arena!)
        // + Full-200K Q4_g32 Unembed Screen (259 MiB, shared by target decode, C64 CandRows, tree verify, and DFlash 2 head!)
        if (r9700_v2() && c_.hidden == 2304 &&
            ((c_.n_head * c_.head_dim) & 63) == 0 && (c_.n_head * c_.head_dim) <= 4096) {
            const int D_tr = c_.hidden;
            const int q_d = c_.n_head * c_.head_dim;
            const int r_d = c_.n_head * c_.d_rel;
            const int kv_d = c_.n_kv * c_.head_dim;
            const int tot_qkvrg = 2 * q_d + r_d + 2 * kv_d;
            if (r9700_->cfg.q8_trunk) {
                r9700_->q8_qkvrg.resize(c_.n_phys);
                r9700_->q8_wo.resize(c_.n_phys);
                bool all_q8_ok = true;
                auto build_q8_pin = [&](const uint16_t* bf_p, int N, int K, int pin_col, r9700::Q8PinMatrix& out) -> bool {
                    if (!bf_p || (K & 31) != 0) return false;
                    if (alloc_gpu_buffer(out.d_q8, static_cast<size_t>(N) * K, false) != hipSuccess ||
                        alloc_gpu_buffer(out.d_sc, static_cast<size_t>(N) * (K >> 5) * sizeof(half_t), false) != hipSuccess ||
                        alloc_gpu_buffer(out.d_pin, static_cast<size_t>(N) * sizeof(float), false) != hipSuccess) {
                        (void)hipGetLastError();
                        out.release();
                        return false;
                    }
                    r9700::k_r9700_quant_bf16_to_q8_pin<<<N, 256, 0, stream_>>>(
                        bf_p, reinterpret_cast<int8_t*>(out.d_q8.dev_ptr),
                        reinterpret_cast<half_t*>(out.d_sc.dev_ptr),
                        reinterpret_cast<float*>(out.d_pin.dev_ptr), N, K, pin_col);
                    out.N = N; out.K = K; out.pin_col = pin_col; out.ready = true;
                    return true;
                };
                for (int il = 0; il < c_.n_phys && all_q8_ok; ++il) {
                    const std::string wo_k = "model.llm.layers." + std::to_string(il) + ".attn.wo_ud.weight";
                    auto it_wo = trunk_bf16_.find(wo_k);
                    if (!trunk_qkvrg_[il].dev_ptr || it_wo == trunk_bf16_.end() || !it_wo->second.dev_ptr) {
                        all_q8_ok = false;
                        break;
                    }
                    if (!build_q8_pin(reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr), tot_qkvrg, D_tr, 2027, r9700_->q8_qkvrg[il]) ||
                        !build_q8_pin(reinterpret_cast<const uint16_t*>(it_wo->second.dev_ptr), D_tr, q_d, -1, r9700_->q8_wo[il])) {
                        all_q8_ok = false;
                        break;
                    }
                }
                (void)hipStreamSynchronize(stream_);
                if (all_q8_ok) {
                    r9700_->q8_trunk_ready = true;
                    if (r9700_->cfg.sf4_trunk) {
                        r9700_->sf4_qkvrg.resize(c_.n_phys);
                        r9700_->sf4_wo.resize(c_.n_phys);
                        bool all_sf4_ok = true;
                        auto build_sf4_pin = [&](const uint16_t* bf_p, int N, int K, int pin_col, r9700::Sf4PinMatrix& out) -> bool {
                            if (!bf_p || (K & 31) != 0) return false;
                            if (alloc_gpu_buffer(out.d_p, static_cast<size_t>(N) * (K >> 1), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_s, static_cast<size_t>(N) * (K >> 4), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_outer, static_cast<size_t>(N) * sizeof(float), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_pin, static_cast<size_t>(N) * sizeof(float), false) != hipSuccess) {
                                (void)hipGetLastError();
                                out.release();
                                return false;
                            }
                            r9700::k_r9700_quant_bf16_to_sf4_pin<<<N, 256, 0, stream_>>>(
                                bf_p, out.d_p.dev_ptr, out.d_s.dev_ptr,
                                reinterpret_cast<float*>(out.d_outer.dev_ptr),
                                reinterpret_cast<float*>(out.d_pin.dev_ptr), N, K, pin_col);
                            out.N = N; out.K = K; out.pin_col = pin_col; out.ready = true;
                            return true;
                        };
                        for (int il = 0; il < c_.n_phys && all_sf4_ok; ++il) {
                            // Keep drafter-tapped physical layers (5, 11, 17, 23) in Q8_g32 so DFlash 2 acceptance stays 100%!
                            if (il == 5 || il == 11 || il == 17 || il == 23) continue;
                            const std::string wo_k = "model.llm.layers." + std::to_string(il) + ".attn.wo_ud.weight";
                            auto it_wo = trunk_bf16_.find(wo_k);
                            if (!trunk_qkvrg_[il].dev_ptr || it_wo == trunk_bf16_.end() || !it_wo->second.dev_ptr ||
                                !build_sf4_pin(reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr), tot_qkvrg, D_tr, 2027, r9700_->sf4_qkvrg[il]) ||
                                !build_sf4_pin(reinterpret_cast<const uint16_t*>(it_wo->second.dev_ptr), D_tr, q_d, -1, r9700_->sf4_wo[il])) {
                                all_sf4_ok = false;
                                break;
                            }
                        }
                        (void)hipStreamSynchronize(stream_);
                        if (all_sf4_ok) {
                            r9700_->sf4_trunk_ready = true;
                        } else {
                            for (auto& sm : r9700_->sf4_qkvrg) sm.release();
                            for (auto& sm : r9700_->sf4_wo) sm.release();
                            r9700_->sf4_qkvrg.clear();
                            r9700_->sf4_wo.clear();
                        }
                    }
                    if (!r9700_->sf4_trunk_ready && r9700_->cfg.q4_gvwo && max_slots_ <= 16) {
                        r9700_->q4_gv.resize(c_.n_phys);
                        r9700_->q4_wo.resize(c_.n_phys);
                        bool all_q4_ok = true;
                        auto build_q4_wo = [&](const uint16_t* bf_p, int N, int K, int pin_col, r9700::Q4PinMatrix& out) -> bool {
                            if (!bf_p || (K & 31) != 0) return false;
                            if (alloc_gpu_buffer(out.d_q4, static_cast<size_t>(N) * (K >> 1), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_sc, static_cast<size_t>(N) * (K >> 5) * sizeof(half_t), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_pin, static_cast<size_t>(N) * sizeof(float), false) != hipSuccess) {
                                (void)hipGetLastError();
                                out.release();
                                return false;
                            }
                            r9700::k_r9700_quant_bf16_to_q4_pin<<<N, 256, 0, stream_>>>(
                                bf_p, out.d_q4.dev_ptr, reinterpret_cast<half_t*>(out.d_sc.dev_ptr),
                                reinterpret_cast<float*>(out.d_pin.dev_ptr), N, K, pin_col);
                            out.N = N; out.K = K; out.pin_col = pin_col; out.ready = true;
                            return true;
                        };
                        auto build_q4_gv = [&](const uint16_t* bf_cat, r9700::Q4PinMatrix& out) -> bool {
                            if (!bf_cat || (D_tr & 31) != 0) return false;
                            const int N_gv = q_d + kv_d;
                            if (alloc_gpu_buffer(out.d_q4, static_cast<size_t>(N_gv) * (D_tr >> 1), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_sc, static_cast<size_t>(N_gv) * (D_tr >> 5) * sizeof(half_t), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_pin, static_cast<size_t>(N_gv) * sizeof(float), false) != hipSuccess) {
                                (void)hipGetLastError();
                                out.release();
                                return false;
                            }
                            // Rows [0, q_d): gate_attn (starts at q_d + r_d in trunk_qkvrg_)
                            r9700::k_r9700_quant_bf16_to_q4_pin<<<q_d, 256, 0, stream_>>>(
                                bf_cat + static_cast<size_t>(q_d + r_d) * D_tr,
                                out.d_q4.dev_ptr,
                                reinterpret_cast<half_t*>(out.d_sc.dev_ptr),
                                reinterpret_cast<float*>(out.d_pin.dev_ptr),
                                q_d, D_tr, 2027);
                            // Rows [q_d, q_d + kv_d): wv_dv (starts at 2*q_d + r_d + kv_d in trunk_qkvrg_)
                            r9700::k_r9700_quant_bf16_to_q4_pin<<<kv_d, 256, 0, stream_>>>(
                                bf_cat + static_cast<size_t>(2 * q_d + r_d + kv_d) * D_tr,
                                out.d_q4.dev_ptr + static_cast<size_t>(q_d) * (D_tr >> 1),
                                reinterpret_cast<half_t*>(out.d_sc.dev_ptr) + static_cast<size_t>(q_d) * (D_tr >> 5),
                                reinterpret_cast<float*>(out.d_pin.dev_ptr) + q_d,
                                kv_d, D_tr, 2027);
                            out.N = N_gv; out.K = D_tr; out.pin_col = 2027; out.ready = true;
                            return true;
                        };
                        for (int il = 0; il < c_.n_phys && all_q4_ok; ++il) {
                            // Keep drafter-tapped physical layers (5, 11, 17, 23) 100% in Q8_g32!
                            if (il == 5 || il == 11 || il == 17 || il == 23) continue;
                            const std::string wo_k = "model.llm.layers." + std::to_string(il) + ".attn.wo_ud.weight";
                            auto it_wo = trunk_bf16_.find(wo_k);
                            if (!trunk_qkvrg_[il].dev_ptr || it_wo == trunk_bf16_.end() || !it_wo->second.dev_ptr ||
                                !build_q4_gv(reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr), r9700_->q4_gv[il]) ||
                                !build_q4_wo(reinterpret_cast<const uint16_t*>(it_wo->second.dev_ptr), D_tr, q_d, -1, r9700_->q4_wo[il])) {
                                all_q4_ok = false;
                                break;
                            }
                        }
                        (void)hipStreamSynchronize(stream_);
                        if (all_q4_ok) {
                            r9700_->q4_gvwo_ready = true;
                        } else {
                            for (auto& fm : r9700_->q4_gv) fm.release();
                            for (auto& fm : r9700_->q4_wo) fm.release();
                            r9700_->q4_gv.clear();
                            r9700_->q4_wo.clear();
                        }
                    }
                    if (!r9700_->sf4_trunk_ready && !r9700_->q4_gvwo_ready && r9700_->cfg.q4_gatea && max_slots_ <= 16) {
                        r9700_->q4_gatea.resize(c_.n_phys);
                        bool all_q4ga_ok = true;
                        if (r9700_->cfg.q6_trunk && max_slots_ <= 8) all_q4ga_ok = false;
                        for (int il = 0; il < c_.n_phys && all_q4ga_ok; ++il) {
                            if (il == 5 || il == 11 || il == 17 || il == 23) continue;
                            if (!trunk_qkvrg_[il].dev_ptr) { all_q4ga_ok = false; break; }
                            auto& out = r9700_->q4_gatea[il];
                            if (alloc_gpu_buffer(out.d_q4, static_cast<size_t>(q_d) * (D_tr >> 1), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_sc, static_cast<size_t>(q_d) * (D_tr >> 5) * sizeof(half_t), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_pin, static_cast<size_t>(q_d) * sizeof(float), false) != hipSuccess) {
                                (void)hipGetLastError();
                                out.release();
                                all_q4ga_ok = false;
                                break;
                            }
                            const uint16_t* bf_ga = reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr) + static_cast<size_t>(q_d + r_d) * D_tr;
                            r9700::k_r9700_quant_bf16_to_q4_pin<<<q_d, 256, 0, stream_>>>(
                                bf_ga, out.d_q4.dev_ptr, reinterpret_cast<half_t*>(out.d_sc.dev_ptr),
                                reinterpret_cast<float*>(out.d_pin.dev_ptr), q_d, D_tr, 2027);
                            out.N = q_d; out.K = D_tr; out.pin_col = 2027; out.ready = true;
                        }
                        (void)hipStreamSynchronize(stream_);
                        if (all_q4ga_ok) {
                            r9700_->q4_gatea_ready = true;
                        } else {
                            for (auto& fm : r9700_->q4_gatea) fm.release();
                            r9700_->q4_gatea.clear();
                        }
                    }
                    if (!r9700_->sf4_trunk_ready && !r9700_->q4_gvwo_ready && !r9700_->q4_gatea_ready &&
                        r9700_->cfg.q6_trunk && max_slots_ <= 8) {
                        const bool want_q5    = r9700_->cfg.q5_trunk;
                        const bool want_q5_wo = r9700_->cfg.q5_wo;
                        if (want_q5)    r9700_->q5_qkvrg.resize(c_.n_phys);
                        else            r9700_->q6_qkvrg.resize(c_.n_phys);
                        if (want_q5_wo) r9700_->q5_wo.resize(c_.n_phys);
                        else            r9700_->q6_wo.resize(c_.n_phys);
                        bool all_q6_ok = true;
                        auto build_q5_pin = [&](const uint16_t* bf_p, int N, int K, int pin_col, r9700::Q5PinMatrix& out) -> bool {
                            if (!bf_p || (K & 31) != 0) return false;
                            const int n_rblk  = (N + 7) / 8;
                            const int n_kstep = ((K >> 5) + 7) / 8;
                            const size_t n_cells = static_cast<size_t>(n_rblk) * static_cast<size_t>(n_kstep) * 64u;
                            if (alloc_gpu_buffer(out.d_lo, n_cells * 16u, false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_hi, n_cells * 4u, false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_sc, n_cells * sizeof(half_t), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_pin, static_cast<size_t>(n_rblk * 8) * sizeof(float), false) != hipSuccess) {
                                (void)hipGetLastError();
                                out.release();
                                return false;
                            }
                            (void)hipMemsetAsync(out.d_lo.dev_ptr, 0, out.d_lo.bytes, stream_);
                            (void)hipMemsetAsync(out.d_hi.dev_ptr, 0, out.d_hi.bytes, stream_);
                            (void)hipMemsetAsync(out.d_sc.dev_ptr, 0, out.d_sc.bytes, stream_);
                            (void)hipMemsetAsync(out.d_pin.dev_ptr, 0, out.d_pin.bytes, stream_);
                            r9700::k_r9700_quant_bf16_to_q5_pin_tiled<8, 8><<<N, 256, 0, stream_>>>(
                                bf_p, out.d_lo.dev_ptr, out.d_hi.dev_ptr,
                                reinterpret_cast<half_t*>(out.d_sc.dev_ptr),
                                reinterpret_cast<float*>(out.d_pin.dev_ptr), N, K, pin_col);
                            out.N = N; out.K = K; out.pin_col = pin_col; out.ready = true;
                            return true;
                        };
                        auto build_q6_pin = [&](const uint16_t* bf_p, int N, int K, int pin_col,
                                                int r_cta, int k_lanes, int q4_r0, int q4_r1,
                                                r9700::Q6PinMatrix& out) -> bool {
                            if (!bf_p || (K & 31) != 0) return false;
                            const int n_rblk   = (N + r_cta - 1) / r_cta;
                            const int n_kstep  = ((K >> 5) + k_lanes - 1) / k_lanes;
                            const int q4_rblks = (q4_r1 > q4_r0) ? ((q4_r1 - q4_r0) / r_cta) : 0;
                            const int n_hi_rb  = std::max(1, n_rblk - q4_rblks);
                            const size_t n_cells    = static_cast<size_t>(n_rblk) * static_cast<size_t>(n_kstep) * 64u;
                            const size_t n_hi_cells = static_cast<size_t>(n_hi_rb) * static_cast<size_t>(n_kstep) * 64u;
                            if (alloc_gpu_buffer(out.d_lo, n_cells * 16u, false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_hi, n_hi_cells * 8u, false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_sc, n_cells * sizeof(half_t), false) != hipSuccess ||
                                alloc_gpu_buffer(out.d_pin, static_cast<size_t>(n_rblk * r_cta) * sizeof(float), false) != hipSuccess) {
                                (void)hipGetLastError();
                                out.release();
                                return false;
                            }
                            (void)hipMemsetAsync(out.d_lo.dev_ptr, 0, out.d_lo.bytes, stream_);
                            (void)hipMemsetAsync(out.d_hi.dev_ptr, 0, out.d_hi.bytes, stream_);
                            (void)hipMemsetAsync(out.d_sc.dev_ptr, 0, out.d_sc.bytes, stream_);
                            (void)hipMemsetAsync(out.d_pin.dev_ptr, 0, out.d_pin.bytes, stream_);
                            if (r_cta == 4 && k_lanes == 16) {
                                r9700::k_r9700_quant_bf16_to_q6_pin_tiled<4, 16><<<N, 256, 0, stream_>>>(
                                    bf_p, out.d_lo.dev_ptr, out.d_hi.dev_ptr,
                                    reinterpret_cast<half_t*>(out.d_sc.dev_ptr),
                                    reinterpret_cast<float*>(out.d_pin.dev_ptr), N, K, pin_col, q4_r0, q4_r1);
                            } else {
                                r9700::k_r9700_quant_bf16_to_q6_pin_tiled<8, 8><<<N, 256, 0, stream_>>>(
                                    bf_p, out.d_lo.dev_ptr, out.d_hi.dev_ptr,
                                    reinterpret_cast<half_t*>(out.d_sc.dev_ptr),
                                    reinterpret_cast<float*>(out.d_pin.dev_ptr), N, K, pin_col, q4_r0, q4_r1);
                            }
                            out.N = N; out.K = K; out.pin_col = pin_col; out.ready = true;
                            return true;
                        };
                        const bool q6_taps = r9700::detail::parse_env_truthy("STRATA_INK_R9700_Q6_TAPS", false);
                        for (int il = 0; il < c_.n_phys && all_q6_ok; ++il) {
                            const bool is_tap_il = (il == 5 || il == 11 || il == 17 || il == 23);
                            if (il == 23 || (!q6_taps && is_tap_il)) continue;
                            const std::string wo_k = "model.llm.layers." + std::to_string(il) + ".attn.wo_ud.weight";
                            auto it_wo = trunk_bf16_.find(wo_k);
                            if (!trunk_qkvrg_[il].dev_ptr || it_wo == trunk_bf16_.end() || !it_wo->second.dev_ptr) {
                                all_q6_ok = false;
                                break;
                            }
                            const bool ga_q4_il = (!want_q5 && r9700_->cfg.q4_gatea && !is_tap_il && ((q_d & 7) == 0) && ((r_d & 7) == 0));
                            const bool qkv_ok = want_q5
                                ? build_q5_pin(reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr), tot_qkvrg, D_tr, 2027, r9700_->q5_qkvrg[il])
                                : build_q6_pin(reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr), tot_qkvrg, D_tr, 2027,
                                               8, 8, ga_q4_il ? (q_d + r_d) : -1, ga_q4_il ? (2 * q_d + r_d) : -1, r9700_->q6_qkvrg[il]);
                            const bool wo_ok = want_q5_wo
                                ? build_q5_pin(reinterpret_cast<const uint16_t*>(it_wo->second.dev_ptr), D_tr, q_d, -1, r9700_->q5_wo[il])
                                : build_q6_pin(reinterpret_cast<const uint16_t*>(it_wo->second.dev_ptr), D_tr, q_d, -1,
                                               4, 16, -1, -1, r9700_->q6_wo[il]);
                            if (!qkv_ok || !wo_ok) {
                                all_q6_ok = false;
                                break;
                            }
                        }
                        (void)hipStreamSynchronize(stream_);
                        if (all_q6_ok) {
                            r9700_->q6_trunk_ready = true;
                            r9700_->q5_trunk_ready = want_q5;
                            r9700_->q5_wo_ready    = want_q5_wo;
                            if (!want_q5 && r9700_->cfg.q4_gatea && ((q_d & 7) == 0) && ((r_d & 7) == 0)) {
                                r9700_->q4_gatea_ready = true;
                            }
                        } else {
                            for (auto& q5 : r9700_->q5_qkvrg) q5.release();
                            for (auto& q5 : r9700_->q5_wo) q5.release();
                            for (auto& q6 : r9700_->q6_qkvrg) q6.release();
                            for (auto& q6 : r9700_->q6_wo) q6.release();
                            r9700_->q5_qkvrg.clear();
                            r9700_->q5_wo.clear();
                            r9700_->q6_qkvrg.clear();
                            r9700_->q6_wo.clear();
                        }
                    }
                    // Build Q8_g32 + exact Col-2027 Router [128, 2304] & Q8_g32 Loop Controllers [64, 4608] / [2304, 128]
                    if (D_tr == 2304 && c_.n_experts == 128) {
                        r9700_->q8_router.resize(c_.n_phys);
                        bool router_ok = true;
                        for (int il = 0; il < c_.n_phys && router_ok; ++il) {
                            const std::string gk = "model.llm.layers." + std::to_string(il) + ".mlp.gate.weight";
                            auto it_g = trunk_bf16_.find(gk);
                            if (it_g == trunk_bf16_.end() || !it_g->second.dev_ptr ||
                                !build_q8_pin(reinterpret_cast<const uint16_t*>(it_g->second.dev_ptr), c_.n_experts, D_tr, 2027, r9700_->q8_router[il])) {
                                router_ok = false;
                            }
                        }
                        (void)hipStreamSynchronize(stream_);
                        if (router_ok) {
                            r9700_->q8_router_ready = true;
                        } else {
                            for (auto& qr : r9700_->q8_router) qr.release();
                            r9700_->q8_router.clear();
                        }
                    }
                    if (D_tr == 2304 && c_.gate_rank == 64 && c_.core_end > c_.core_start) {
                        r9700_->q8_ctrl_down.resize(4 * c_.n_phys);
                        r9700_->q8_ctrl_gf.resize(4 * c_.n_phys);
                        bool ctrl_ok = true;
                        const char* cnames[4] = {"attn", "k", "v", "mlp"};
                        for (int il = c_.core_start; il < c_.core_end && ctrl_ok; ++il) {
                            for (int ch = 0; ch < 4 && ctrl_ok; ++ch) {
                                const std::string cp = "model.llm.layers." + std::to_string(il) + ".controllers." + cnames[ch];
                                auto it_d = trunk_bf16_.find(cp + ".down_weight");
                                auto it_g = trunk_bf16_.find(cp + ".gain_weight");
                                auto it_f = trunk_bf16_.find(cp + ".forget_weight");
                                if (it_d == trunk_bf16_.end() || it_g == trunk_bf16_.end() || it_f == trunk_bf16_.end()) {
                                    ctrl_ok = false;
                                    break;
                                }
                                if (!build_q8_pin(reinterpret_cast<const uint16_t*>(it_d->second.dev_ptr), 64, 2 * D_tr, -1, r9700_->q8_ctrl_down[4 * il + ch])) {
                                    ctrl_ok = false;
                                    break;
                                }
                                auto& gf = r9700_->q8_ctrl_gf[4 * il + ch];
                                if (alloc_gpu_buffer(gf.d_q8, static_cast<size_t>(D_tr) * 128u, false) != hipSuccess ||
                                    alloc_gpu_buffer(gf.d_sc, static_cast<size_t>(D_tr) * sizeof(float4), false) != hipSuccess) {
                                    (void)hipGetLastError();
                                    gf.release();
                                    ctrl_ok = false;
                                    break;
                                }
                                r9700::k_r9700_quant_ctrl_gf_q8<<<D_tr, 64, 0, stream_>>>(
                                    reinterpret_cast<const uint16_t*>(it_g->second.dev_ptr),
                                    reinterpret_cast<const uint16_t*>(it_f->second.dev_ptr),
                                    reinterpret_cast<int8_t*>(gf.d_q8.dev_ptr),
                                    reinterpret_cast<float4*>(gf.d_sc.dev_ptr), D_tr);
                                gf.D = D_tr; gf.rank = 64; gf.ready = true;
                            }
                        }
                        (void)hipStreamSynchronize(stream_);
                        if (ctrl_ok) {
                            r9700_->q8_ctrl_ready = true;
                        } else {
                            for (auto& cd : r9700_->q8_ctrl_down) cd.release();
                            for (auto& cg : r9700_->q8_ctrl_gf) cg.release();
                            r9700_->q8_ctrl_down.clear();
                            r9700_->q8_ctrl_gf.clear();
                        }
                    }
                    for (int il = 0; il < c_.n_phys; ++il) {
                        free_gpu_buffer(trunk_qkvrg_[il]);
                        const std::string wo_k = "model.llm.layers." + std::to_string(il) + ".attn.wo_ud.weight";
                        auto it_wo = trunk_bf16_.find(wo_k);
                        if (it_wo != trunk_bf16_.end()) {
                            free_gpu_buffer(it_wo->second);
                            trunk_bf16_.erase(it_wo);
                        }
                    }
                } else {
                    for (auto& qm : r9700_->q8_qkvrg) qm.release();
                    for (auto& qm : r9700_->q8_wo) qm.release();
                    r9700_->q8_qkvrg.clear();
                    r9700_->q8_wo.clear();
                }
            }
            if (r9700_->cfg.q4_screen && packed_trunk_.count("model.llm.unembed.weight") > 0) {
                const int V_u = c_.vocab_unpadded;
                const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
                if (alloc_gpu_buffer(r9700_->d_screen_q4_full, static_cast<size_t>(V_u) * (D_tr >> 1), false) == hipSuccess &&
                    alloc_gpu_buffer(r9700_->d_screen_sc32_full, static_cast<size_t>(V_u) * (D_tr >> 5) * sizeof(half_t), false) == hipSuccess) {
                    r9700::k_r9700_build_unembed_q4_g32<<<(V_u + 7) / 8, 256, 0, stream_>>>(
                        unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                        r9700_->d_screen_q4_full.dev_ptr,
                        reinterpret_cast<half_t*>(r9700_->d_screen_sc32_full.dev_ptr),
                        V_u, D_tr);
                    (void)hipStreamSynchronize(stream_);
                    r9700_->screen_q4_full_vocab = V_u;
                    (void)r9700_->ensure_q8_act(64);
                    (void)r9700_->ensure_scr_cand(64);
                } else {
                    (void)hipGetLastError();
                    free_gpu_buffer(r9700_->d_screen_q4_full);
                    free_gpu_buffer(r9700_->d_screen_sc32_full);
                    r9700_->screen_q4_full_vocab = 0;
                }
            }
            std::fprintf(stderr, "[ink-hip] R9700 FAST v15 init: q8_trunk=%d q6_trunk=%d q4_gatea=%d q5_trunk=%d q5_wo=%d w2_1exp=%d q8_router=%d q8_ctrl=%d coda_sf4=%d (q_dim=%d, inter=%d, gqa=%d) q4_screen_vocab=%d\n",
                         r9700_->q8_trunk_ready ? 1 : 0, r9700_->q6_trunk_ready ? 1 : 0, r9700_->q4_gatea_ready ? 1 : 0, r9700_->q5_trunk_ready ? 1 : 0,
                         r9700_->q5_wo_ready ? 1 : 0, r9700_->cfg.w2_1exp ? 1 : 0,
                         r9700_->q8_router_ready ? 1 : 0, r9700_->q8_ctrl_ready ? 1 : 0,
                         r9700_->cfg.coda_sf4 ? 1 : 0,
                         q_d, c_.inter, (c_.n_kv > 0 ? c_.n_head / c_.n_kv : 0), r9700_->screen_q4_full_vocab);
        }

        // 2. Load embedded DSpark tensors to GPU if present & enabled
        has_dspark_ = opts.enable_dspark && ink2::dormant_dspark_allowed() && dspark_cfg_.present;   // DFlash 2 is the only drafter: no embedded DSpark until its HIP port lands
        if (has_dspark_) {
            for (const auto& kv : model.m.dspark_tensors) {
                std::string k = kv.first;
                if (k.rfind("dspark.", 0) == 0) k = k.substr(7);
                auto f32 = decode_sec1_f32(sec1.data(), kv.second);
                if (k == "fuse_weight" || k.find("fuse") != std::string::npos) {
                    h_dspark_fuse_ = f32;
                }
                const bool store_bf16 = (kv.second.shape.size() == 2) &&
                    (k.find("layers.") == 0 ||
                     k == "markov_head.rnn_proj.weight" ||
                     k == "markov_head.hidden_out.weight");
                if (store_bf16) {
                    auto bf16 = f32_vec_to_bf16(f32);
                    GpuBuffer b;
                    if (!upload_raw(b, bf16.data(), bf16.size() * sizeof(uint16_t), err)) return false;
                    dspark_bf16_[k] = b;
                } else {
                    GpuBuffer b;
                    if (!upload_raw(b, f32.data(), f32.size() * sizeof(float), err)) return false;
                    dspark_f32_[k] = b;
                }
            }
            if (!hip_ok(alloc_gpu_buffer(d_dspark_state_, static_cast<size_t>(dspark_cfg_.markov_rank) * 4, mem_info_.is_uma), "dspark state", err) ||
                !hip_ok(alloc_gpu_buffer(d_dspark_state2_, static_cast<size_t>(dspark_cfg_.markov_rank) * 4, mem_info_.is_uma), "dspark state2", err) ||
                !hip_ok(alloc_gpu_buffer(d_dspark_latent_, static_cast<size_t>(dspark_cfg_.markov_rank) * 4, mem_info_.is_uma), "dspark latent", err) ||
                !hip_ok(alloc_gpu_buffer(d_dspark_corr_, static_cast<size_t>(dspark_cfg_.hidden) * 4, mem_info_.is_uma), "dspark corr", err) ||
                !hip_ok(alloc_gpu_buffer(d_dspark_toks_, 16 * sizeof(int32_t), mem_info_.is_uma), "dspark toks", err) ||
                !hip_ok(alloc_gpu_buffer(d_dspark_blk_v_, 1024 * sizeof(float), mem_info_.is_uma), "dspark blkv", err) ||
                !hip_ok(alloc_gpu_buffer(d_dspark_blk_i_, 1024 * sizeof(int32_t), mem_info_.is_uma), "dspark blki", err) ||
                !hip_ok(alloc_gpu_buffer(d_dspark_cand_v_, 7u * 1024u * sizeof(float), mem_info_.is_uma), "dspark candv", err) ||
                !hip_ok(alloc_gpu_buffer(d_dspark_cand_i_, 7u * 1024u * sizeof(int32_t), mem_info_.is_uma), "dspark candi", err)) {
                return false;
            }
            // Concatenate DSpark [q_proj; k_proj; v_proj] and [gate_proj; up_proj] per layer (0 extra VRAM -> 1 GEMM instead of 3/2!)
            dspark_qkv_.resize(dspark_cfg_.n_layers);
            dspark_gu_.resize(dspark_cfg_.n_layers);
            for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
                const std::string p = "layers." + std::to_string(il);
                const std::string qk[3] = {
                    p + ".self_attn.q_proj.weight", p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight"
                };
                if (dspark_bf16_.count(qk[0]) && dspark_bf16_.count(qk[1]) && dspark_bf16_.count(qk[2])) {
                    const size_t tb = dspark_bf16_[qk[0]].bytes + dspark_bf16_[qk[1]].bytes + dspark_bf16_[qk[2]].bytes;
                    GpuBuffer cat;
                    if (alloc_gpu_buffer(cat, tb, mem_info_.is_uma) == hipSuccess) {
                        size_t off = 0;
                        for (int j = 0; j < 3; ++j) {
                            auto& b = dspark_bf16_.at(qk[j]);
                            (void)hipMemcpy(cat.dev_ptr + off, b.dev_ptr, b.bytes, hipMemcpyDeviceToDevice);
                            off += b.bytes;
                            free_gpu_buffer(b);
                            dspark_bf16_.erase(qk[j]);
                        }
                        dspark_qkv_[il] = cat;
                    }
                }
                const std::string gk[2] = { p + ".mlp.gate_proj.weight", p + ".mlp.up_proj.weight" };
                if (dspark_bf16_.count(gk[0]) && dspark_bf16_.count(gk[1])) {
                    const size_t tb = dspark_bf16_[gk[0]].bytes + dspark_bf16_[gk[1]].bytes;
                    GpuBuffer cat;
                    if (alloc_gpu_buffer(cat, tb, mem_info_.is_uma) == hipSuccess) {
                        size_t off = 0;
                        for (int j = 0; j < 2; ++j) {
                            auto& b = dspark_bf16_.at(gk[j]);
                            (void)hipMemcpy(cat.dev_ptr + off, b.dev_ptr, b.bytes, hipMemcpyDeviceToDevice);
                            off += b.bytes;
                            free_gpu_buffer(b);
                            dspark_bf16_.erase(gk[j]);
                        }
                        dspark_gu_[il] = cat;
                    }
                }
            }
        }

        // 2b. DFlash 2, the Inkling drafter on every backend (ink_hip_df2.hip.h): its sidecar next to the model; loaded before the experts so the arena plan sees its VRAM
        df2_try_init(model, opts);

        // 3. Load Section 4 experts in 3x loop-weighted vram_load_order priority!
        // Uses strata::hip_uma::alloc_gpu_buffer so 780M (gfx1103) & 890M (gfx1150) with small 512M-4G BIOS carveout
        // seamlessly allocate coherent GTT UMA memory and fit SQ-10 (9.75 GiB) & SQ-15 (13.36 GiB) 100% on GPU!
        // For community .gguf (GGUF_RAW), preserve native lossless GGUF_RAW bytes for all 14 supported GGML types
        // (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ3_XXS/IQ4_NL/Q4_0/Q3_K/Q2_K/MXFP4/BF16/F16/F32) for zero transcode overhead
        // and zero double-quant loss on VRAM, Peer GPU, AND RAM-spilled hybrid experts!
        const bool force_sk_tc = (std::getenv("INK_HIP_FORCE_SK_TRANSCODE") && std::atoi(std::getenv("INK_HIP_FORCE_SK_TRANSCODE")) != 0);
        adj_dir_ = model.expert_directory();
        expert_native_gguf_.assign(adj_dir_.size(), 0);
        size_t n_native_gguf = 0;
        if (model.kind == ModelSourceKind::Gguf && model.gguf_adapter) {
            const size_t hidden_sz = static_cast<size_t>(c_.hidden);
            const size_t inter_sz  = static_cast<size_t>(c_.inter);
            for (size_t idx = 0; idx < adj_dir_.size(); ++idx) {
                auto& e = adj_dir_[idx];
                if (e.gu_code_id != CODE_GGUF_RAW && e.dn_code_id != CODE_GGUF_RAW) continue;
                const int il = static_cast<int>(idx) / c_.n_experts;
                if (il < 0 || il >= static_cast<int>(model.gguf_adapter->layers.size())) continue;
                const auto& lm = model.gguf_adapter->layers[il];
                if (!force_sk_tc && gguf_type_has_hip_kernel(lm.gu_type) && gguf_type_has_hip_kernel(lm.dn_type)) {
                    expert_native_gguf_[idx] = 1;
                    ++n_native_gguf;
                } else {
                    const SkCode gu_c = transcode::choose_sk_code_for_ggml(lm.gu_type);
                    const SkCode dn_c = transcode::choose_sk_code_for_ggml(lm.dn_type);
                    uint32_t dn_off = 0, body_b = 0;
                    transcode::transcoded_sk_expert_layout(gu_c, dn_c, hidden_sz, inter_sz, dn_off, body_b);
                    e.gu_code_id = static_cast<uint8_t>(gu_c);
                    e.dn_code_id = static_cast<uint8_t>(dn_c);
                    e.dn_offset  = dn_off;
                    e.body_bytes = body_b;
                }
            }
            if (n_native_gguf > 0) {
                std::fprintf(stderr, "[ink-hip] native lossless GGUF_RAW GPU kernels active for %zu/%zu experts (zero S_K transcode)\n",
                             n_native_gguf, adj_dir_.size());
            }
        }
        const auto& dir = adj_dir_;
        const size_t n_dir = dir.size();
        expert_gpu_offset_.assign(n_dir, static_cast<size_t>(-1));
        expert_ram_bodies_.resize(n_dir);
        expert_sf4_outer_.assign(n_dir, {1.0f, 1.0f});

        size_t vram_budget = 0;
        bool budget_free_limited = false;   // the budget is what is free now (so the drafter loaded above took it from the experts)
        if (opts.vram_experts_gb >= 0.0) {
            vram_budget = static_cast<size_t>(opts.vram_experts_gb * 1073741824.0);
        } else {
            const size_t trunk_now = vram_used_bytes();
            // Reserve headroom for KV + activations + OS/desktop (always keep at least OS reserve + 768 MiB)
            // The K/V of every slot that will run and the batch scratch of the biggest step are reserved BEFORE the card is filled with experts (no cap
            // at a quarter of the card: 32 clients need 32 slots; a plan without them ended with "scratch alloc: out of memory" at the first batch).
            // (#6878: a slot's SWA pools grow past position swa_win up to the ring, which the slot estimate does not count.)
            const bool est_dspark_kv = has_dspark_ && !(r9700_ && max_slots_ >= 16);
            const int est_ctx_cap = (r9700_v2() && max_slots_ >= 16 && default_kv_dtype_ == KvDtype::FP8_E4M3) ? 1536 : 4096;
            const size_t kv_est =
                (estimate_slot_bytes(std::min(max_ctx_, est_ctx_cap), default_kv_dtype_, est_dspark_kv).total_bytes() +
                 static_cast<size_t>(c_.n_swa_visits) * static_cast<size_t>(std::max(0, std::min(swa_ring_, std::min(max_ctx_, est_ctx_cap)) - c_.swa_win)) *
                     2u * static_cast<size_t>(c_.n_kv * c_.head_dim) * (default_kv_dtype_ == KvDtype::FP8_E4M3 ? 1u : 2u)) *
                static_cast<size_t>(max_slots_);
            ink2::BatchGeom bg;
            bg.hidden = c_.hidden; bg.n_head = c_.n_head; bg.head_dim = c_.head_dim; bg.n_kv = c_.n_kv; bg.d_rel = c_.d_rel;
            bg.rel_extent = c_.rel_extent; bg.inter = c_.inter; bg.n_experts = c_.n_experts; bg.top_k = c_.top_k;
            hip_eff_chunk_ = 0;
            if (model.m.embed_host_tail) {
                std::fprintf(stderr, "[ink-hip] compact GGUF trunk: embedding in pinned host RAM, trunk in the card %.0f MiB\n", static_cast<double>(trunk_now) / 1048576.0);
            }
            if (model.m.embed_host_tail && !mem_info_.is_uma && mem_info_.effective_total_bytes <= 13ULL * 1073741824ULL && opts.chunk_auto &&
                !(std::getenv("STRATA_INK_GGUF_CHUNK256") && std::getenv("STRATA_INK_GGUF_CHUNK256")[0] == '0')) {
                hip_eff_chunk_ = 256;
                std::fprintf(stderr, "[ink-hip] compact GGUF on a card of %.1f GiB: prefill chunk 256 (STRATA_INK_GGUF_CHUNK256=0 or --chunk N overrides)\n",
                             static_cast<double>(mem_info_.effective_total_bytes) / 1073741824.0);
            }
            const int plan_chunk_cap = hip_eff_chunk_ > 0 ? hip_eff_chunk_ : 512;
            const size_t scratch_est = estimate_batch_scratch_bytes(bg, std::max(max_slots_, std::min(guard_.max_prefill_chunk, plan_chunk_cap)));
            vram_budget = plan_expert_vram_budget(mem_info_.effective_total_bytes, mem_info_.reserve_bytes, trunk_now, kv_est, scratch_est, 768ULL << 20);
            // #6711: the budget above is the card's TOTAL minus what this engine holds. The desktop, the browser and other programs hold VRAM too (3 GB on the
            // reporter's R9700 with 29 GB free), so the single arena allocation failed "out of memory" before any model line. What is free NOW (the trunk is
            // already in it) bounds the arena as well, like the CUDA backend's free-VRAM sizing.
            size_t fr_now = 0, tot_now = 0;
            if (hipMemGetInfo(&fr_now, &tot_now) == hipSuccess) {
                uint64_t eff_fr = fr_now, eff_tot = tot_now;
                effective_uma_memory(mem_info_.is_uma, fr_now, tot_now, eff_fr, eff_tot);
                // The OS / desktop reserve stays in (it was 0 for R9700 FAST at --parallel >= 16): on a card that other programs share, the arena must leave it free. The KV estimate
                // of 1536 tokens per slot (FP8 KV, >= 16 slots) is kept: it is what lets all experts stay in the card, and a KV pool that outgrows it ends the run with the pool's own error.
                const size_t keep = mem_info_.reserve_bytes + kv_est + scratch_est + (768ULL << 20);
                const size_t by_free = eff_fr > keep ? static_cast<size_t>(eff_fr - keep) : 0u;
                if (by_free < vram_budget) {
                    std::fprintf(stderr, "[ink-hip] expert arena budget %.2f GiB -> %.2f GiB: only %.2f GiB of the card is free now (other programs hold the rest)\n",
                                 static_cast<double>(vram_budget) / 1073741824.0, static_cast<double>(by_free) / 1073741824.0,
                                 static_cast<double>(eff_fr) / 1073741824.0);
                    vram_budget = by_free;
                    budget_free_limited = true;
                }
            }
        }

        // Check whether all experts fit in vram_budget; if hybrid (partial VRAM), reserve elastic VRAM cache inside budget!
        size_t total_all_exp_bytes = 0;
        size_t max_exp_bytes = 0;
        for (uint16_t idx : model.vram_load_order) {
            if (idx >= n_dir) continue;
            const size_t aligned = (dir[idx].body_bytes + 63u) & ~size_t(63u);
            total_all_exp_bytes += aligned;
            max_exp_bytes = std::max(max_exp_bytes, aligned);
        }
        // Residency first (coordinator, 11-26): a drafter whose VRAM takes the model out of full residency (every expert in the card) costs more than it brings (the engine leaves the
        // all-GPU path for the hybrid one: 7900 XT, SQ-20: decode -20%, prefill -54%). Then DFlash 2 is not loaded unless `--draft on` (or STRATA_INK_DFLASH2_FORCE=1) asks for it.
        if (has_df2_ && budget_free_limited && opts.vram_experts_gb < 0.0 && !opts.draft_forced && !std::getenv("STRATA_INK_DFLASH2_FORCE") && total_all_exp_bytes > vram_budget) {
            const size_t df2_bytes = df2_->footprint_bytes();
            if (total_all_exp_bytes <= vram_budget + df2_bytes) {
                std::fprintf(stderr,
                             "[ink-hip] DFlash 2 not loaded: it would move part of the model off the card (the experts need %.2f GiB, %.2f GiB fit with the drafter's %.0f MiB, %.2f GiB without it): "
                             "decode and prompt reading get slower than the drafter's gain. `--draft on` loads it anyway.\n",
                             static_cast<double>(total_all_exp_bytes) / 1073741824.0, static_cast<double>(vram_budget) / 1073741824.0, static_cast<double>(df2_bytes) / 1048576.0,
                             static_cast<double>(vram_budget + df2_bytes) / 1073741824.0);
                df2_->free_all();
                df2_.reset();
                has_df2_ = false;
                vram_budget += df2_bytes;
            }
        }
        // part of the experts on the host (hybrid path): a verify row costs more there (the host experts of every row run on the CPU / over the link), so the window model takes a larger
        // MoE share (RX 6700 XT, SQ-10: json +18%, prose / code +2% against 4.2; the all-GPU 7900 XT is flat between 2 and 8)
        if (has_df2_ && !df2_ratio_set_ && total_all_exp_bytes > vram_budget) df2_ratio_ = 8.0;
        size_t hybrid_cache_budget = 0;
        size_t static_vram_budget = vram_budget;
        if (total_all_exp_bytes > vram_budget && max_exp_bytes > 0) {
            const size_t stage2_b = 2u * max_exp_bytes;
            if (static_vram_budget > stage2_b + 16u * max_exp_bytes) {
                hybrid_cache_budget = std::min<size_t>(256ULL << 20, std::max<size_t>(16u * max_exp_bytes, static_vram_budget / 10));
                static_vram_budget -= (hybrid_cache_budget + stage2_b);
            } else if (static_vram_budget > stage2_b) {
                static_vram_budget -= stage2_b;
            }
        }

        // Plan contiguous GPU arena(s) for all experts fitting in GPU 0 (+ GPU 1 when Dual-GPU EP is active)
        peer_expert_gpu_offset_.assign(n_dir, static_cast<size_t>(-1));
        size_t peer_vram_budget = 0;
        if (ep2_active_) {
            const size_t peer_oh = peer_mem_info_.reserve_bytes + (768ULL << 20);
            if (peer_mem_info_.effective_total_bytes > peer_oh) {
                peer_vram_budget = peer_mem_info_.effective_total_bytes - peer_oh;
            }
            if (opts.vram_experts_gb >= 0.0) {
                peer_vram_budget = std::min(peer_vram_budget, static_cast<size_t>(opts.vram_experts_gb * 1073741824.0));
            }
        }
        size_t arena_bytes = 0;
        size_t peer_arena_bytes = 0;
        std::vector<uint16_t> gpu_plan;
        std::vector<uint16_t> peer_gpu_plan;
        std::vector<uint16_t> ram_plan;
        size_t ram_cap = (opts.ssd_experts || opts.ram_experts_gb == 0.0)
            ? 0u
            : ((opts.ram_experts_gb > 0.0)
                ? static_cast<size_t>(strata::platform::cgroup_mem::gib_to_bytes(opts.ram_experts_gb))
                : static_cast<size_t>(-1));
        if (opts.ram_experts_gb < 0.0 && !opts.ssd_experts) {
            // Auto-cap RAM experts to safe available host memory so cold SSD streaming activates automatically on tight-RAM hosts!
            uint64_t host_avail = 0;
#ifdef __linux__
            if (FILE* fp = std::fopen("/proc/meminfo", "r")) {
                char key[64];
                unsigned long long kb = 0;
                char unit[32];
                while (std::fscanf(fp, "%63[^:]: %llu %31s\n", key, &kb, unit) == 3) {
                    if (std::strcmp(key, "MemAvailable") == 0) { host_avail = kb * 1024ull; break; }
                }
                std::fclose(fp);
            }
#elif defined(_WIN32)
            {   // #6748: Windows had no cap at all here (ram_cap stayed unlimited): the free RAM and the commit left bound the host experts
                MEMORYSTATUSEX ms{};
                ms.dwLength = sizeof(ms);
                if (GlobalMemoryStatusEx(&ms)) {
                    const uint64_t commit = strata::platform::commit_available(static_cast<uint64_t>(ms.ullAvailPageFile),
                                                                                 strata::platform::commit_growth(static_cast<uint64_t>(ms.ullTotalPhys)));
                    host_avail = strata::platform::host_ram_budget(static_cast<uint64_t>(ms.ullAvailPhys), commit);
                }
            }
#endif
            if (host_avail > 0) {
                const uint64_t os_res = std::max<uint64_t>(2ULL << 30, std::min<uint64_t>(host_avail / 4, 4ULL << 30));
                const size_t safe_host = static_cast<size_t>(host_avail > os_res ? (host_avail - os_res) : 0);
                if (ram_cap > safe_host) ram_cap = safe_host;
            }
        }
        {
            const auto cg = strata::platform::cgroup_mem::probe_cgroup_room(strata::platform::cgroup_mem::kUnlimited);
            if (cg.limited && cg.available_bytes != strata::platform::cgroup_mem::kUnlimited && cg.available_bytes > 0) {
                const uint64_t reserve = std::min<uint64_t>(cg.available_bytes / 8, 2ULL << 30);
                const size_t cg_cap = static_cast<size_t>(
                    cg.available_bytes > reserve ? cg.available_bytes - reserve : 0);
                if (ram_cap > cg_cap) ram_cap = cg_cap;
            }
        }
        size_t ram_bytes = 0;

        for (uint16_t idx : model.vram_load_order) {
            if (idx >= n_dir) continue;
            const size_t sz = dir[idx].body_bytes;
            const size_t aligned = (sz + 63u) & ~size_t(63u);
            if (ep2_active_) {
                const int il = static_cast<int>(idx) / c_.n_experts;
                const int eid = static_cast<int>(dir[idx].expert_id);
                const uint32_t hh = (static_cast<uint32_t>(eid) * 2654435761u + static_cast<uint32_t>(il) * 40503u) >> 8;
                const int pref = ((hh % 10000u) < static_cast<uint32_t>(ep_split_ * 10000.0)) ? 1 : 0;
                if (pref == 1 && peer_arena_bytes + aligned <= peer_vram_budget) {
                    peer_expert_gpu_offset_[idx] = peer_arena_bytes;
                    peer_arena_bytes += aligned;
                    peer_gpu_plan.push_back(idx);
                } else if (arena_bytes + aligned <= static_vram_budget) {
                    expert_gpu_offset_[idx] = arena_bytes;
                    arena_bytes += aligned;
                    gpu_plan.push_back(idx);
                } else if (peer_arena_bytes + aligned <= peer_vram_budget) {
                    peer_expert_gpu_offset_[idx] = peer_arena_bytes;
                    peer_arena_bytes += aligned;
                    peer_gpu_plan.push_back(idx);
                } else if (ram_bytes + sz <= ram_cap) {
                    ram_bytes += sz;
                    ram_plan.push_back(idx);
                }
            } else {
                if (arena_bytes + aligned <= static_vram_budget) {
                    expert_gpu_offset_[idx] = arena_bytes;
                    arena_bytes += aligned;
                    gpu_plan.push_back(idx);
                } else if (ram_bytes + sz <= ram_cap) {
                    ram_bytes += sz;
                    ram_plan.push_back(idx);
                }
            }
        }
        // A GGUF whose experts need a transcode (types without a HIP kernel: IQ1_S, IQ2_*, IQ3_S ...) grows when it is
        // transcoded to S_K, so the planner's file-size budget can leave experts that fit neither VRAM nor RAM. They would
        // be re-read from the file and re-transcoded on every token (0.3 tok/s, #6729). Keep them in RAM when RAM allows.
        if (model.kind != ModelSourceKind::Strata && !opts.ssd_experts && !ep2_active_) {
            std::vector<char> in_ram(n_dir, 0);
            for (uint16_t idx : ram_plan) in_ram[idx] = 1;
            std::vector<uint16_t> left;
            size_t left_bytes = 0;
            for (uint16_t idx : model.vram_load_order) {
                if (idx >= n_dir || in_ram[idx] || expert_gpu_offset_[idx] != static_cast<size_t>(-1)) continue;
                left.push_back(idx);
                left_bytes += dir[idx].body_bytes;
            }
            if (!left.empty()) {
                uint64_t host_avail = 0;
#ifdef __linux__
                if (FILE* fp = std::fopen("/proc/meminfo", "r")) {
                    char key[64];
                    unsigned long long kb = 0;
                    char unit[32];
                    while (std::fscanf(fp, "%63[^:]: %llu %31s\n", key, &kb, unit) == 3) {
                        if (std::strcmp(key, "MemAvailable") == 0) { host_avail = kb * 1024ull; break; }
                    }
                    std::fclose(fp);
                }
#endif
                const uint64_t os_res = std::max<uint64_t>(2ULL << 30, std::min<uint64_t>(host_avail / 4, 4ULL << 30));
                const size_t safe_host = static_cast<size_t>(host_avail > os_res ? (host_avail - os_res) : 0);
                if (host_avail == 0 || left_bytes + ram_bytes <= safe_host) {
                    for (uint16_t idx : left) ram_plan.push_back(idx);
                    std::fprintf(stderr, "[ink-hip] %zu experts (%.2f GiB, transcoded) did not fit --vram-experts-gb / --ram-experts-gb: keeping them in RAM "
                                         "instead of re-reading and re-transcoding them from the file on every token\n",
                                 left.size(), static_cast<double>(left_bytes) / 1073741824.0);
                } else {
                    std::fprintf(stderr, "[ink-hip] WARNING: %zu experts (%.2f GiB, transcoded) fit neither VRAM nor RAM here: they are re-read and "
                                         "re-transcoded from the file on every token, so decode will be very slow. Use a smaller GGUF or a quant with a native HIP kernel.\n",
                                 left.size(), static_cast<double>(left_bytes) / 1073741824.0);
                }
            }
        }
        if (ep2_active_ && peer_gpu_plan.empty()) {
            ep2_active_ = false;
        }

        const int tc_threads = transcode::default_transcode_threads();
        if (arena_bytes > 0 && halo_ && halo_->cfg.slab_arena) {
            if (!halo_->slab_arena.alloc_experts(dir, gpu_plan, mem_info_.is_uma, err)) return false;
            UmaSlabArena::log_vgm_telemetry(mem_info_.carveout_total_bytes, mem_info_.effective_total_bytes,
                                            halo_->slab_arena.carveout_slabs, halo_->slab_arena.mapped_slabs);
            if (model.kind == ModelSourceKind::Strata) {
                std::vector<uint8_t> tmp;
                for (uint16_t idx : gpu_plan) {
                    if (!model.rd.read_expert_body(idx, tmp, err)) return false;
                    if ((dir[idx].gu_code_id == CODE_SF4 || dir[idx].dn_code_id == CODE_SF4) && tmp.size() >= 16) {
                        float hdr[4];
                        std::memcpy(hdr, tmp.data(), 16);
                        expert_sf4_outer_[idx] = {hdr[0] / hdr[1], hdr[2] / hdr[3]};
                    }
                    if (!hip_ok(hipMemcpy(halo_->slab_arena.h_dev_ptrs[idx], tmp.data(),
                                          tmp.size(), hipMemcpyHostToDevice),
                                "halo slab expert H2D", err)) {
                        return false;
                    }
                }
            } else {
                const size_t kBatch = 16;
                for (size_t b0 = 0; b0 < gpu_plan.size(); b0 += kBatch) {
                    const size_t bn = std::min(kBatch, gpu_plan.size() - b0);
                    std::vector<std::vector<uint8_t>> bufs(bn);
                    std::vector<uint32_t> dn_offs(bn, 0);
                    std::vector<uint8_t> gu_c(bn, 0), dn_c(bn, 0);
                    bool ok = transcode::parallel_run(bn, tc_threads, [&](size_t j, std::string& lerr) -> bool {
                        return read_expert_for_hip(gpu_plan[b0 + j], bufs[j], dn_offs[j], gu_c[j], dn_c[j], lerr);
                    }, err);
                    if (!ok) return false;
                    for (size_t j = 0; j < bn; ++j) {
                        const uint16_t idx = gpu_plan[b0 + j];
                        if ((gu_c[j] == CODE_SF4 || dn_c[j] == CODE_SF4) && bufs[j].size() >= 16) {
                            float hdr[4];
                            std::memcpy(hdr, bufs[j].data(), 16);
                            expert_sf4_outer_[idx] = {hdr[0] / hdr[1], hdr[2] / hdr[3]};
                        }
                        if (!hip_ok(hipMemcpy(halo_->slab_arena.h_dev_ptrs[idx], bufs[j].data(),
                                              bufs[j].size(), hipMemcpyHostToDevice),
                                    "halo slab expert H2D", err)) {
                            return false;
                        }
                    }
                }
            }
        } else if (arena_bytes > 0) {
            // #6711: one contiguous arena can still fail on a discrete card whose free VRAM is fragmented or capped by the driver (Windows WDDM). Give up the
            // coldest GPU-planned experts in 5% steps (they go to the RAM tier, or the SSD tier when RAM is short) and try again, instead of failing the start.
            hipError_t arena_err = alloc_gpu_buffer(expert_gpu_arena_, arena_bytes, mem_info_.is_uma);
            while (arena_err == hipErrorOutOfMemory && !mem_info_.is_uma && !gpu_plan.empty() && arena_bytes > (1ULL << 30)) {
                (void)hipGetLastError();
                const size_t target = arena_bytes - std::max<size_t>(arena_bytes / 20, 256ULL << 20);
                size_t dropped = 0;
                while (!gpu_plan.empty()) {
                    const uint16_t di = gpu_plan.back();
                    const size_t end = expert_gpu_offset_[di] + ((dir[di].body_bytes + 63u) & ~size_t(63u));
                    if (end <= target) break;
                    expert_gpu_offset_[di] = static_cast<size_t>(-1);
                    if (ram_bytes + dir[di].body_bytes <= ram_cap) {
                        ram_bytes += dir[di].body_bytes;
                        ram_plan.push_back(di);
                    }
                    gpu_plan.pop_back();
                    ++dropped;
                }
                arena_bytes = gpu_plan.empty() ? 0 : expert_gpu_offset_[gpu_plan.back()] + ((dir[gpu_plan.back()].body_bytes + 63u) & ~size_t(63u));
                std::fprintf(stderr, "[ink-hip] expert GPU arena did not fit: %zu experts move to the RAM/SSD tier, arena now %.2f GiB\n",
                             dropped, static_cast<double>(arena_bytes) / 1073741824.0);
                if (arena_bytes == 0) { arena_err = hipSuccess; break; }
                arena_err = alloc_gpu_buffer(expert_gpu_arena_, arena_bytes, mem_info_.is_uma);
            }
            if (!hip_ok(arena_err, "expert GPU arena alloc", err)) {
                return false;
            }
            if (model.kind == ModelSourceKind::Strata) {
                std::vector<uint8_t> tmp;
                for (uint16_t idx : gpu_plan) {
                    if (!model.rd.read_expert_body(idx, tmp, err)) return false;
                    if ((dir[idx].gu_code_id == CODE_SF4 || dir[idx].dn_code_id == CODE_SF4) && tmp.size() >= 16) {
                        float hdr[4];
                        std::memcpy(hdr, tmp.data(), 16);
                        expert_sf4_outer_[idx] = {hdr[0] / hdr[1], hdr[2] / hdr[3]};
                    }
                    if (!hip_ok(hipMemcpy(expert_gpu_arena_.dev_ptr + expert_gpu_offset_[idx], tmp.data(),
                                          tmp.size(), hipMemcpyHostToDevice),
                                "expert H2D", err)) {
                        return false;
                    }
                }
            } else {
                // Multi-threaded streaming transcode in bounded 16-expert batches (< 128 MiB scratch, 0 temp files)
                const size_t kBatch = 16;
                for (size_t b0 = 0; b0 < gpu_plan.size(); b0 += kBatch) {
                    const size_t bn = std::min(kBatch, gpu_plan.size() - b0);
                    std::vector<std::vector<uint8_t>> bufs(bn);
                    std::vector<uint32_t> dn_offs(bn, 0);
                    std::vector<uint8_t> gu_c(bn, 0), dn_c(bn, 0);
                    bool ok = transcode::parallel_run(bn, tc_threads, [&](size_t j, std::string& lerr) -> bool {
                        return read_expert_for_hip(gpu_plan[b0 + j], bufs[j], dn_offs[j], gu_c[j], dn_c[j], lerr);
                    }, err);
                    if (!ok) return false;
                    for (size_t j = 0; j < bn; ++j) {
                        const uint16_t idx = gpu_plan[b0 + j];
                        if ((gu_c[j] == CODE_SF4 || dn_c[j] == CODE_SF4) && bufs[j].size() >= 16) {
                            float hdr[4];
                            std::memcpy(hdr, bufs[j].data(), 16);
                            expert_sf4_outer_[idx] = {hdr[0] / hdr[1], hdr[2] / hdr[3]};
                        }
                        if (!hip_ok(hipMemcpy(expert_gpu_arena_.dev_ptr + expert_gpu_offset_[idx], bufs[j].data(),
                                              bufs[j].size(), hipMemcpyHostToDevice),
                                    "expert H2D", err)) {
                            return false;
                        }
                    }
                }
            }
        }
        if (ep2_active_ && peer_arena_bytes > 0) {
            if (!hip_ok(hipSetDevice(gpu1_id_), "hipSetDevice peer arena", err)) return false;
            if (!hip_ok(alloc_gpu_buffer(peer_expert_gpu_arena_, peer_arena_bytes, peer_mem_info_.is_uma), "peer expert GPU arena alloc", err)) {
                (void)hipSetDevice(gpu0_id_);
                return false;
            }
            if (model.kind == ModelSourceKind::Strata) {
                std::vector<uint8_t> tmp;
                for (uint16_t idx : peer_gpu_plan) {
                    if (!model.rd.read_expert_body(idx, tmp, err)) {
                        (void)hipSetDevice(gpu0_id_);
                        return false;
                    }
                    if ((dir[idx].gu_code_id == CODE_SF4 || dir[idx].dn_code_id == CODE_SF4) && tmp.size() >= 16) {
                        float hdr[4];
                        std::memcpy(hdr, tmp.data(), 16);
                        expert_sf4_outer_[idx] = {hdr[0] / hdr[1], hdr[2] / hdr[3]};
                    }
                    if (!hip_ok(hipMemcpy(peer_expert_gpu_arena_.dev_ptr + peer_expert_gpu_offset_[idx], tmp.data(),
                                          tmp.size(), hipMemcpyHostToDevice),
                                "peer expert H2D", err)) {
                        (void)hipSetDevice(gpu0_id_);
                        return false;
                    }
                }
            } else {
                const size_t kBatch = 16;
                for (size_t b0 = 0; b0 < peer_gpu_plan.size(); b0 += kBatch) {
                    const size_t bn = std::min(kBatch, peer_gpu_plan.size() - b0);
                    std::vector<std::vector<uint8_t>> bufs(bn);
                    std::vector<uint32_t> dn_offs(bn, 0);
                    std::vector<uint8_t> gu_c(bn, 0), dn_c(bn, 0);
                    bool ok = transcode::parallel_run(bn, tc_threads, [&](size_t j, std::string& lerr) -> bool {
                        return read_expert_for_hip(peer_gpu_plan[b0 + j], bufs[j], dn_offs[j], gu_c[j], dn_c[j], lerr);
                    }, err);
                    if (!ok) { (void)hipSetDevice(gpu0_id_); return false; }
                    for (size_t j = 0; j < bn; ++j) {
                        const uint16_t idx = peer_gpu_plan[b0 + j];
                        if ((gu_c[j] == CODE_SF4 || dn_c[j] == CODE_SF4) && bufs[j].size() >= 16) {
                            float hdr[4];
                            std::memcpy(hdr, bufs[j].data(), 16);
                            expert_sf4_outer_[idx] = {hdr[0] / hdr[1], hdr[2] / hdr[3]};
                        }
                        if (!hip_ok(hipMemcpy(peer_expert_gpu_arena_.dev_ptr + peer_expert_gpu_offset_[idx], bufs[j].data(),
                                              bufs[j].size(), hipMemcpyHostToDevice),
                                    "peer expert H2D", err)) {
                            (void)hipSetDevice(gpu0_id_);
                            return false;
                        }
                    }
                }
            }
            if (!hip_ok(hipSetDevice(gpu0_id_), "hipSetDevice restore0 after peer arena", err)) return false;
        }
        vram_experts_loaded_ = gpu_plan.size() + peer_gpu_plan.size();
        if (!ram_plan.empty()) {
            if (model.kind == ModelSourceKind::Strata) {
                for (uint16_t idx : ram_plan) {
                    if (!model.rd.read_expert_body(idx, expert_ram_bodies_[idx], err)) return false;
                    if ((dir[idx].gu_code_id == CODE_SF4 || dir[idx].dn_code_id == CODE_SF4) && expert_ram_bodies_[idx].size() >= 16) {
                        float hdr[4];
                        std::memcpy(hdr, expert_ram_bodies_[idx].data(), 16);
                        expert_sf4_outer_[idx] = {hdr[0] / hdr[1], hdr[2] / hdr[3]};
                    }
                }
            } else {
                bool ok = transcode::parallel_run(ram_plan.size(), tc_threads, [&](size_t k, std::string& lerr) -> bool {
                    const uint16_t idx = ram_plan[k];
                    uint32_t dn_off = 0;
                    uint8_t gu_c = 0, dn_c = 0;
                    if (!read_expert_for_hip(idx, expert_ram_bodies_[idx], dn_off, gu_c, dn_c, lerr)) {
                        return false;
                    }
                    if ((gu_c == CODE_SF4 || dn_c == CODE_SF4) && expert_ram_bodies_[idx].size() >= 16) {
                        float hdr[4];
                        std::memcpy(hdr, expert_ram_bodies_[idx].data(), 16);
                        expert_sf4_outer_[idx] = {hdr[0] / hdr[1], hdr[2] / hdr[3]};
                    }
                    return true;
                }, err);
                if (!ok) return false;
            }
        }
        ram_experts_loaded_ = ram_plan.size();
        if (model.kind == ModelSourceKind::Strata && vram_experts_loaded_ + ram_experts_loaded_ < n_dir && max_exp_bytes > 0) {
            std::vector<InkColdExpertDesc> cdescs(n_dir);
            const uint64_t sec4_off = model.rd.header().sections[4].file_offset;
            for (size_t i = 0; i < n_dir; ++i) {
                cdescs[i].file_off   = sec4_off + dir[i].body_offset;
                cdescs[i].body_bytes = dir[i].body_bytes;
                cdescs[i].dn_off     = dir[i].dn_offset;
                cdescs[i].gu_code    = dir[i].gu_code_id;
                cdescs[i].dn_code    = dir[i].dn_code_id;
            }
            const size_t ring_b = 512ULL << 20;
            std::string cerr;
            if (cold_store_.open(model.path, std::move(cdescs), max_exp_bytes, ring_b, 4, cerr)) {
                std::fprintf(stderr, "[inkling-hip] GPU+SSD streaming active: %zu VRAM, %zu RAM, %zu SSD-only "
                                     "(%d-slot ColdStore = %.0f MiB, direct=%d)\n",
                             vram_experts_loaded_, ram_experts_loaded_,
                             n_dir - vram_experts_loaded_ - ram_experts_loaded_,
                             cold_store_.num_slots(), (double)cold_store_.pool_bytes() / 1048576.0,
                             (int)cold_store_.is_direct());
            }
        }

        if (max_exp_bytes > 0 && vram_experts_loaded_ < n_dir) {
            if (!hip_ok(alloc_gpu_buffer(d_exp_stage_, max_exp_bytes, mem_info_.is_uma), "expert stage alloc", err)) {
                return false;
            }
            if (!hybrid_.init(n_dir, max_exp_bytes, hybrid_cache_budget, mem_info_.is_uma, opts.threads, err)) {
                return false;
            }
        }

        // Build per-layer GPU expert descriptor tables [128] & per-layer codec class (0=all S_K, 1=all SF4, 2=all MX8, 3=mixed)
        d_layer_exps_.resize(c_.n_phys);
        h_layer_exps_.resize(c_.n_phys);
        peer_d_layer_exps_.resize(ep2_active_ ? c_.n_phys : 0);
        layer_all_gpu_.assign(c_.n_phys, true);
        layer_all_ep2_.assign(c_.n_phys, true);
        layer_gu_class_.assign(c_.n_phys, 3);
        layer_dn_class_.assign(c_.n_phys, 3);
        layer_gu_sk23_.assign(c_.n_phys, 0);
        layer_dn_sk23_.assign(c_.n_phys, 0);
        layer_gu_gguf_type_.assign(c_.n_phys, 0);
        layer_dn_gguf_type_.assign(c_.n_phys, 0);
        for (int il = 0; il < c_.n_phys; ++il) {
            std::vector<GpuExpertDesc> tbl(c_.n_experts);
            std::vector<GpuExpertDesc> peer_tbl(ep2_active_ ? c_.n_experts : 0);
            bool all_gu_sk = true, all_gu_sf4 = true, all_gu_mx8 = true, all_gu_sk23 = true, all_gu_gguf = true;
            bool all_dn_sk = true, all_dn_sf4 = true, all_dn_mx8 = true, all_dn_sk23 = true, all_dn_gguf = true;
            for (int e = 0; e < c_.n_experts; ++e) {
                const int dir_idx = model.dir_index_of[il * c_.n_experts + e];
                GpuExpertDesc d{};
                GpuExpertDesc pd{};
                if (dir_idx >= 0 && expert_gpu_offset_[dir_idx] != static_cast<size_t>(-1)) {
                    d.body = (halo_ && halo_->cfg.slab_arena && static_cast<size_t>(dir_idx) < halo_->slab_arena.h_dev_ptrs.size() &&
                              halo_->slab_arena.h_dev_ptrs[dir_idx] != nullptr)
                                 ? halo_->slab_arena.h_dev_ptrs[dir_idx]
                                 : (expert_gpu_arena_.dev_ptr + expert_gpu_offset_[dir_idx]);
                    d.dn_offset = dir[dir_idx].dn_offset;
                    d.gu_code = dir[dir_idx].gu_code_id;
                    d.dn_code = dir[dir_idx].dn_code_id;
                    if (d.gu_code != CODE_SF4) all_gu_sf4 = false;
                    if (d.gu_code != CODE_MX8) all_gu_mx8 = false;
                    if (d.gu_code == CODE_SF4 || d.gu_code == CODE_MX8 || d.gu_code == CODE_GGUF_RAW) all_gu_sk = false;
                    if (d.gu_code != CODE_S2_K && d.gu_code != CODE_S3_K) all_gu_sk23 = false;
                    if (d.gu_code != CODE_GGUF_RAW) all_gu_gguf = false;
                    if (d.dn_code != CODE_SF4) all_dn_sf4 = false;
                    if (d.dn_code != CODE_MX8) all_dn_mx8 = false;
                    if (d.dn_code == CODE_SF4 || d.dn_code == CODE_MX8 || d.dn_code == CODE_GGUF_RAW) all_dn_sk = false;
                    if (d.dn_code != CODE_S2_K && d.dn_code != CODE_S3_K) all_dn_sk23 = false;
                    if (d.dn_code != CODE_GGUF_RAW) all_dn_gguf = false;
                } else if (ep2_active_ && dir_idx >= 0 && peer_expert_gpu_offset_[dir_idx] != static_cast<size_t>(-1)) {
                    pd.body = peer_expert_gpu_arena_.dev_ptr + peer_expert_gpu_offset_[dir_idx];
                    pd.dn_offset = dir[dir_idx].dn_offset;
                    pd.gu_code = dir[dir_idx].gu_code_id;
                    pd.dn_code = dir[dir_idx].dn_code_id;
                    layer_all_gpu_[il] = false;
                    all_gu_sk = all_gu_sf4 = all_gu_mx8 = all_gu_sk23 = all_gu_gguf = false;
                    all_dn_sk = all_dn_sf4 = all_dn_mx8 = all_dn_sk23 = all_dn_gguf = false;
                } else {
                    layer_all_gpu_[il] = false;
                    layer_all_ep2_[il] = false;
                    all_gu_sk = all_gu_sf4 = all_gu_mx8 = all_gu_sk23 = all_gu_gguf = false;
                    all_dn_sk = all_dn_sf4 = all_dn_mx8 = all_dn_sk23 = all_dn_gguf = false;
                }
                tbl[e] = d;
                if (ep2_active_) peer_tbl[e] = pd;
            }
            layer_gu_class_[il] = all_gu_sk ? 0 : (all_gu_sf4 ? 1 : (all_gu_mx8 ? 2 : 3));
            layer_dn_class_[il] = all_dn_sk ? 0 : (all_dn_sf4 ? 1 : (all_dn_mx8 ? 2 : 3));
            layer_gu_sk23_[il] = all_gu_sk23 ? 1 : 0;
            layer_dn_sk23_[il] = all_dn_sk23 ? 1 : 0;
            if (model.kind == ModelSourceKind::Gguf && model.gguf_adapter &&
                il < static_cast<int>(model.gguf_adapter->layers.size())) {
                if (all_gu_gguf) layer_gu_gguf_type_[il] = model.gguf_adapter->layers[il].gu_type;
                if (all_dn_gguf) layer_dn_gguf_type_[il] = model.gguf_adapter->layers[il].dn_type;
            }
            h_layer_exps_[il] = tbl;
            if (!upload_raw(d_layer_exps_[il], tbl.data(), tbl.size() * sizeof(GpuExpertDesc), err)) return false;
            if (ep2_active_) {
                if (!hip_ok(hipSetDevice(gpu1_id_), "hipSetDevice peer tbl", err)) return false;
                if (!hip_ok(alloc_gpu_buffer(peer_d_layer_exps_[il], peer_tbl.size() * sizeof(GpuExpertDesc), peer_mem_info_.is_uma), "peer tbl alloc", err) ||
                    !hip_ok(hipMemcpy(peer_d_layer_exps_[il].dev_ptr, peer_tbl.data(), peer_tbl.size() * sizeof(GpuExpertDesc), hipMemcpyHostToDevice), "peer tbl H2D", err)) {
                    (void)hipSetDevice(gpu0_id_);
                    return false;
                }
                if (!hip_ok(hipSetDevice(gpu0_id_), "hipSetDevice restore0 tbl", err)) return false;
            }
        }
        {   // which expert codecs the layers have (the FP8 prompt-row MoE and the K-coalesced decode MoE run on the SF4 / MX8 layers only): one line, nothing else changes
            int cg[4] = {0, 0, 0, 0}, cd[4] = {0, 0, 0, 0};
            for (int il = 0; il < c_.n_phys; ++il) { ++cg[layer_gu_class_[il] & 3]; ++cd[layer_dn_class_[il] & 3]; }
            std::fprintf(stderr, "[ink-hip] expert codec classes over %d layers: gate_up S_K %d / SF4 %d / MX8 %d / other (GGUF or mixed) %d; down S_K %d / SF4 %d / MX8 %d / other %d\n",
                         (int)c_.n_phys, cg[0], cg[1], cg[2], cg[3], cd[0], cd[1], cd[2], cd[3]);
        }
        if (ep2_active_) {
            std::fprintf(stderr,
                         "[ink-hip] Dual-GPU EP2 active: GPU%d (%s, %zu exp, %.2f GiB) + GPU%d (%s, %zu exp, %.2f GiB), RAM=%zu | split=%.2f p2p=%s\n",
                         gpu0_id_, mem_info_.device_name, gpu_plan.size(), arena_bytes / 1073741824.0,
                         gpu1_id_, peer_mem_info_.device_name, peer_gpu_plan.size(), peer_arena_bytes / 1073741824.0,
                         ram_plan.size(), ep_split_, ep2_p2p_ ? "on" : "pinned");
        }

        // Opt-in R9700 load-time MX8 -> CODE_SF4 in-place transcode on non-tapped Coda layers (L20..22, preserves L23 in MX8!)
        if (r9700_v2() && r9700_->cfg.coda_sf4 && !ep2_active_ &&
            (c_.hidden & 31) == 0 && (c_.inter & 31) == 0) {
            const int D_e = c_.hidden;
            const int I_e = c_.inter;
            const int N13 = 2 * I_e;
            const size_t sf4_gu_b = static_cast<size_t>(N13) * (D_e >> 1) + static_cast<size_t>(N13) * (D_e >> 4);
            const size_t sf4_dn_off = 16u + sf4_gu_b;
            const size_t sf4_dn_b = static_cast<size_t>(D_e) * (I_e >> 1) + static_cast<size_t>(D_e) * (I_e >> 4);
            const size_t sf4_tot_b = sf4_dn_off + sf4_dn_b;
            const size_t mx8_tot_b = static_cast<size_t>(N13) * D_e + static_cast<size_t>(N13) * (D_e >> 5) +
                                     static_cast<size_t>(D_e) * I_e + static_cast<size_t>(D_e) * (I_e >> 5);
            GpuBuffer d_tmp_sf4, d_max_bits;
            if (sf4_tot_b <= mx8_tot_b &&
                alloc_gpu_buffer(d_tmp_sf4, sf4_tot_b, false) == hipSuccess &&
                alloc_gpu_buffer(d_max_bits, 2 * sizeof(uint32_t), false) == hipSuccess) {
                int n_transcoded = 0;
                for (int il = 0; il < c_.n_phys; ++il) {
                    if (il == 5 || il == 11 || il == 17 || il == 23) continue;
                    if (!layer_all_gpu_[il] || layer_gu_class_[il] != 2 || layer_dn_class_[il] != 2) continue;
                    for (int e = 0; e < c_.n_experts; ++e) {
                        auto& gd = h_layer_exps_[il][e];
                        const uint8_t* w13_m = gd.body;
                        const uint8_t* s13_m = w13_m + static_cast<size_t>(N13) * D_e;
                        const uint8_t* w2_m  = gd.body + gd.dn_offset;
                        const uint8_t* s2_m  = w2_m + static_cast<size_t>(D_e) * I_e;
                        uint32_t* mb = reinterpret_cast<uint32_t*>(d_max_bits.dev_ptr);
                        float* hdr_p = reinterpret_cast<float*>(d_tmp_sf4.dev_ptr);
                        uint8_t* p13 = d_tmp_sf4.dev_ptr + 16;
                        uint8_t* c13 = p13 + static_cast<size_t>(N13) * (D_e >> 1);
                        uint8_t* p2  = d_tmp_sf4.dev_ptr + sf4_dn_off;
                        uint8_t* c2  = p2 + static_cast<size_t>(D_e) * (I_e >> 1);
                        (void)hipMemsetAsync(mb, 0, 2 * sizeof(uint32_t), stream_);
                        r9700::k_r9700_mx8_find_max<<<N13, 256, 0, stream_>>>(w13_m, s13_m, mb + 0, N13, D_e);
                        r9700::k_r9700_mx8_find_max<<<D_e, 256, 0, stream_>>>(w2_m, s2_m, mb + 1, D_e, I_e);
                        r9700::k_r9700_mx8_to_sf4<<<N13, 256, 0, stream_>>>(w13_m, s13_m, mb + 0, hdr_p + 0, p13, c13, N13, D_e);
                        r9700::k_r9700_mx8_to_sf4<<<D_e, 256, 0, stream_>>>(w2_m, s2_m, mb + 1, hdr_p + 2, p2, c2, D_e, I_e);
                        (void)hipMemcpyAsync(const_cast<uint8_t*>(gd.body), d_tmp_sf4.dev_ptr, sf4_tot_b, hipMemcpyDeviceToDevice, stream_);
                        gd.dn_offset = static_cast<uint32_t>(sf4_dn_off);
                        gd.gu_code = CODE_SF4;
                        gd.dn_code = CODE_SF4;
                    }
                    (void)hipMemcpyAsync(d_layer_exps_[il].dev_ptr, h_layer_exps_[il].data(),
                                         h_layer_exps_[il].size() * sizeof(GpuExpertDesc), hipMemcpyHostToDevice, stream_);
                    layer_gu_class_[il] = 1;
                    layer_dn_class_[il] = 1;
                    ++n_transcoded;
                }
                (void)hipStreamSynchronize(stream_);
                if (n_transcoded > 0) {
                    std::fprintf(stderr, "[ink-hip] R9700 coda_sf4 transcoded %d non-tapped Coda layers in-place (0 extra VRAM)\n", n_transcoded);
                }
            } else {
                (void)hipGetLastError();
            }
            free_gpu_buffer(d_tmp_sf4);
            free_gpu_buffer(d_max_bits);
        }

        // 4. Initialize GPU Paged KV pools & 48-Visit ShortConv BF16 pools
        const int kv_dim = c_.n_kv * c_.head_dim;
        const int max_swa_pages = (swa_ring_ + kKvPageTokens - 1) / kKvPageTokens;
        const int max_glob_pages = (max_ctx_ + kKvPageTokens - 1) / kKvPageTokens;

        // Post-load VRAM check (#6613 / #6621): auto-select FP8_E4M3 KV & cap max_prefill_chunk when remaining VRAM
        // is tight (e.g. 16 GB RX 9070 XT running 14.35 GB SQ-15 at 32K or Windows RX 9060 XT 16 GB SQ-10 at 256K).
        if (!mem_info_.is_uma) {
            size_t post_free = 0, post_tot = 0;
            if (hipMemGetInfo(&post_free, &post_tot) == hipSuccess) {
                const size_t fp16_page_kv_b = static_cast<size_t>(kKvPageTokens) * kv_dim * 2u * 2u;  // K + V in FP16
                const size_t fp16_kv_need =
                    (static_cast<size_t>(c_.n_swa_visits) * max_slots_ * max_swa_pages +
                     static_cast<size_t>(c_.n_global_visits) * max_slots_ * max_glob_pages) * fp16_page_kv_b;
                const size_t sconv_need =
                    static_cast<size_t>(c_.n_visits) * max_slots_ * 3u * (2u * kv_dim + 2u * c_.hidden) * sizeof(uint16_t);
#if defined(_WIN32)
                // Reserve 1.5 GiB on Windows WDDM so dedicated VRAM never crosses the ~92% PCIe paging cliff (#6621).
                const size_t kv_headroom = (1536ULL << 20);
#else
                const size_t kv_headroom = (512ULL << 20);
#endif
                if (opts.kv_dtype_auto && default_kv_dtype_ == KvDtype::FP16 &&
                    post_free < fp16_kv_need + sconv_need + kv_headroom) {
                    default_kv_dtype_ = KvDtype::FP8_E4M3;
                    std::fprintf(stderr,
                                 "[ink-hip] Auto-selected FP8_E4M3 KV cache (post-load free=%.0f MiB, FP16 KV need=%.0f MiB for ctx=%d x slots=%d)\n",
                                 post_free / 1048576.0, fp16_kv_need / 1048576.0, max_ctx_, max_slots_);
                    std::fprintf(stderr, "%s\n", strata::core::ink_kv_choice_line("hip", strata::core::InkKvKind::FP8, false, "the FP16 K/V does not fit next to the experts").c_str());
                }
                const bool tight_vram = (post_free < (2560ULL << 20))
#if defined(_WIN32)
                    || (post_tot <= (17ULL << 30) && post_free < (4096ULL << 20))
#endif
                    ;
                if (tight_vram) {
                    const int tight_chunk = (post_free < (1536ULL << 20)) ? 256 : 512;
                    if (guard_.max_prefill_chunk > tight_chunk) {
                        guard_.max_prefill_chunk = tight_chunk;
                        std::fprintf(stderr,
                                     "[ink-hip] Capped max_prefill_chunk=%d (post-load free=%.0f MiB) to avoid batch scratch VRAM spike\n",
                                     tight_chunk, post_free / 1048576.0);
                    }
                }
                // R9700 default-set VRAM guard: the big prefill chunk needs more scratch than the 512 one (measured 5.66 GiB at chunk 8192, one slot, 32K prompt: peak 26.21 against 20.55 GiB;
                // about 0.9 GiB at chunk 2048 and 4 slots). Keep it only when the free VRAM after start-up covers that extra scratch (5.7 GiB scaled by the extra tokens) plus 2 GiB.
                if (r9700_ && r9700_chunk_pending_ > 0) {
                    const int big = r9700_chunk_pending_;
                    r9700_chunk_pending_ = 0;
                    const double free_gib = static_cast<double>(post_free) / 1073741824.0;
                    const double need_gib = 5.7 * static_cast<double>(big - 512) / (8192.0 - 512.0) + 2.0;
                    if (free_gib < need_gib) {
                        r9700_->cfg.prefill_chunk = 512;
                        guard_.max_prefill_chunk = std::min(guard_.max_prefill_chunk, 512);
                        std::fprintf(stderr, "[ink-hip] R9700 prefill chunk 512 per step (VRAM guard: %.2f GiB free after start-up, the chunk of %d needs %.2f GiB; STRATA_INK_R9700_CHUNK=N written out overrides); %s\n",
                                     free_gib, big, need_gib, r9700_cand_note_.c_str());
                    } else {
                        std::fprintf(stderr, "[ink-hip] R9700 prefill chunk %d per step (default rule: %d parallel slot%s, %.2f GiB free after start-up, needs %.2f GiB); %s\n",
                                     big, opts.parallel, opts.parallel == 1 ? "" : "s", free_gib, need_gib, r9700_cand_note_.c_str());
                    }
                }
            }
        }
        if (r9700_ && r9700_chunk_pending_ > 0) {   // free VRAM could not be read: keep the big chunk, say so
            std::fprintf(stderr, "[ink-hip] R9700 prefill chunk %d per step (default rule: %d parallel slot%s, free VRAM not readable); %s\n",
                         r9700_chunk_pending_, opts.parallel, opts.parallel == 1 ? "" : "s", r9700_cand_note_.c_str());
            r9700_chunk_pending_ = 0;
        }
        const bool is_fp8 = (default_kv_dtype_ == KvDtype::FP8_E4M3);

        swa_pools_.resize(c_.n_swa_visits);
        for (int i = 0; i < c_.n_swa_visits; ++i) {
            if (!swa_pools_[i].init(true, is_fp8, mem_info_.is_uma, max_slots_, max_swa_pages, kv_dim, err)) return false;
        }
        glob_pools_.resize(c_.n_global_visits);
        for (int i = 0; i < c_.n_global_visits; ++i) {
            if (!glob_pools_[i].init(false, is_fp8, mem_info_.is_uma, max_slots_, max_glob_pages, kv_dim, err)) return false;
        }

        const size_t kv_all_b = static_cast<size_t>(c_.n_visits) * max_slots_ * 3 * kv_dim * sizeof(uint16_t);
        const size_t h_all_b  = static_cast<size_t>(c_.n_visits) * max_slots_ * 3 * c_.hidden * sizeof(uint16_t);
        if (!hip_ok(alloc_gpu_buffer(d_sconv_k_all_, kv_all_b, mem_info_.is_uma), "sconv k all", err) ||
            !hip_ok(alloc_gpu_buffer(d_sconv_v_all_, kv_all_b, mem_info_.is_uma), "sconv v all", err) ||
            !hip_ok(alloc_gpu_buffer(d_sconv_attn_all_, h_all_b, mem_info_.is_uma), "sconv attn all", err) ||
            !hip_ok(alloc_gpu_buffer(d_sconv_mlp_all_, h_all_b, mem_info_.is_uma), "sconv mlp all", err)) {
            return false;
        }
        HIP_ZERO(d_sconv_k_all_); HIP_ZERO(d_sconv_v_all_);
        HIP_ZERO(d_sconv_attn_all_); HIP_ZERO(d_sconv_mlp_all_);

        slots_.resize(max_slots_);

        // Opt-in R9700 post-init setup (ZERO work or allocations when r9700_ == nullptr!)
        if (r9700_) {
            r9700_->pld.resize(max_slots_);
            r9700_->rng_ctr.assign(max_slots_, 1ULL);
            r9700_->slot_rec16.resize(max_slots_);
            if (max_slots_ > 1) {
                // Pre-allocate sc_logits_ for C16..C64 BEFORE paged KV fills VRAM -> zero mid-decode OOM!
                const size_t pre_lb = static_cast<size_t>(max_slots_) * c_.vocab_unpadded * sizeof(float);
                if (sc_logits_.bytes < pre_lb) {
                    free_gpu_buffer(sc_logits_);
                    if (alloc_gpu_buffer(sc_logits_, pre_lb, false) != hipSuccess) {
                        (void)hipGetLastError();
                        (void)alloc_gpu_buffer(sc_logits_, pre_lb, true);
                    }
                }
            }

            if (r9700_->cfg.async_ckpt) {
                (void)hipStreamCreateWithFlags(&r9700_->dma_stream, hipStreamNonBlocking);
                (void)hipEventCreateWithFlags(&r9700_->ev_ckpt_ready, hipEventDisableTiming);
                r9700_->pend_ckpt.resize(std::min(max_slots_, kPromptCkptMaxSlots));
                for (auto& pc : r9700_->pend_ckpt) {
                    (void)hipEventCreateWithFlags(&pc.ev_dma_done, hipEventDisableTiming);
                }
            }

            // 1. Pre-transpose RelPos projection [d_rel, rel_extent] -> [rel_extent, 16] FP16 (787 KB total!)
            if (r9700_->cfg.fused_rel_attn && c_.d_rel <= 16) {
                r9700_->rel_proj_t_f16.resize(c_.n_phys);
                const int tot = c_.rel_extent * 16;
                for (int il = 0; il < c_.n_phys; ++il) {
                    const std::string key = "model.llm.layers." + std::to_string(il) + ".attn.rel_logits_proj.proj";
                    auto it = trunk_f32_.find(key);
                    if (it != trunk_f32_.end() &&
                        alloc_gpu_buffer(r9700_->rel_proj_t_f16[il], static_cast<size_t>(tot) * sizeof(half_t), false) == hipSuccess) {
                        r9700::k_r9700_transpose_rel_proj_f16<<<(tot + 255) / 256, 256, 0, stream_>>>(
                            reinterpret_cast<const float*>(it->second.dev_ptr),
                            reinterpret_cast<half_t*>(r9700_->rel_proj_t_f16[il].dev_ptr),
                            c_.d_rel, c_.rel_extent);
                    }
                }
            }

            // 2. Native FP8_E4M3FN dense trunk (legacy fallback only when Q8_g32 trunk is disabled)
            size_t free_now = 0, tot_now = 0;
            (void)hipMemGetInfo(&free_now, &tot_now);
            if (!r9700_->q8_trunk_ready && r9700_->cfg.fp8_trunk && free_now >= (1536ULL << 20)) {
                if (r9700_->fp8_blaslt.init(stream_)) {
                    std::fprintf(stderr, "[ink-hip] R9700 FP8 hipBLASLt Tensile GEMM active (233 TFLOP/s gfx1201)\n");
                }
                const int D = c_.hidden;
                const int q_dim = c_.n_head * c_.head_dim;
                const int r_dim = c_.n_head * c_.d_rel;
                const int kv_dim = c_.n_kv * c_.head_dim;
                const int tot_qkvrg = 2 * q_dim + r_dim + 2 * kv_dim;
                const int qrg_n = 2 * q_dim + r_dim;
                auto quant_add = [&](const uint16_t* bf_ptr, int N, int K, bool register_kv_slices) {
                    if (!bf_ptr || N < 64 || K < 64 || (K & 15) != 0) return;
                    r9700::Fp8TrunkOwned ow;
                    if (alloc_gpu_buffer(ow.w, static_cast<size_t>(N) * K, false) != hipSuccess ||
                        alloc_gpu_buffer(ow.sc, static_cast<size_t>(N) * sizeof(float), false) != hipSuccess) {
                        (void)hipGetLastError();
                        free_gpu_buffer(ow.w); free_gpu_buffer(ow.sc);
                        return;
                    }
                    r9700::k_r9700_quant_bf16_to_fp8_row<<<N, 256, 0, stream_>>>(
                        bf_ptr, ow.w.dev_ptr, reinterpret_cast<float*>(ow.sc.dev_ptr), N, K);
                    const uint8_t* wp = ow.w.dev_ptr;
                    const float* sp = reinterpret_cast<const float*>(ow.sc.dev_ptr);
                    r9700_->fp8_owned.push_back(ow);
                    r9700_->fp8_map[bf_ptr] = r9700::Fp8TrunkEntry{wp, sp, N, K};
                    if (register_kv_slices && N == tot_qkvrg) {
                        r9700_->fp8_map[bf_ptr + static_cast<size_t>(qrg_n) * K] =
                            r9700::Fp8TrunkEntry{wp + static_cast<size_t>(qrg_n) * K, sp + qrg_n, kv_dim, K};
                        r9700_->fp8_map[bf_ptr + static_cast<size_t>(qrg_n + kv_dim) * K] =
                            r9700::Fp8TrunkEntry{wp + static_cast<size_t>(qrg_n + kv_dim) * K, sp + qrg_n + kv_dim, kv_dim, K};
                    }
                };
                for (int il = 0; il < c_.n_phys; ++il) {
                    const bool tapped_il = r9700_tap_layer(il);
                    if (tapped_il && max_slots_ <= 16 && !r9700_taps_fp8_env()) continue;
                    if (trunk_qkvrg_[il].dev_ptr) {
                        quant_add(reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr), tot_qkvrg, D, true);
                        if (tapped_il && !r9700_taps_fp8_env()) { const uint16_t* wq = reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr); r9700_tap_ws_.insert(wq); r9700_tap_ws_.insert(wq + static_cast<size_t>(qrg_n) * D); r9700_tap_ws_.insert(wq + static_cast<size_t>(qrg_n + kv_dim) * D); }
                    }
                    const std::string wo_k = "model.llm.layers." + std::to_string(il) + ".attn.wo_ud.weight";
                    auto it_wo = trunk_bf16_.find(wo_k);
                    if (it_wo != trunk_bf16_.end() && it_wo->second.dev_ptr) {
                        quant_add(reinterpret_cast<const uint16_t*>(it_wo->second.dev_ptr), D, q_dim, false);
                        if (tapped_il && !r9700_taps_fp8_env()) r9700_tap_ws_.insert(reinterpret_cast<const uint16_t*>(it_wo->second.dev_ptr));
                    }
                }
            }

            // 3. Persistent BM=16/64/128 active-tile & K-coalesced MoE queue buffers + self-resetting CTA sync counters
            if (r9700_->cfg.fp8_moe || r9700_->cfg.kcoal_moe || r9700_->cfg.spec_opt) {
                (void)alloc_gpu_buffer(r9700_->d_moe_tiles, 4096u * sizeof(r9700::MoeTile16), false);
                (void)alloc_gpu_buffer(r9700_->d_moe_small_eids, 128u * sizeof(int32_t), false);
                (void)alloc_gpu_buffer(r9700_->d_moe_meta, 8u * sizeof(int32_t), false);
            }
            if (r9700_v2()) {
                if (alloc_gpu_buffer(r9700_->d_sync_cnt, 256u * sizeof(uint32_t), false) == hipSuccess) {
                    (void)hipMemsetAsync(r9700_->d_sync_cnt.dev_ptr, 0, r9700_->d_sync_cnt.bytes, stream_);
                }
                if (alloc_gpu_buffer(r9700_->d_ctrl_ss, 64u * sizeof(float), false) == hipSuccess) {
                    (void)hipMemsetAsync(r9700_->d_ctrl_ss.dev_ptr, 0, r9700_->d_ctrl_ss.bytes, stream_);
                }
                const int core_len = c_.core_end - c_.core_start;
                if (r9700_->q8_ctrl_ready && core_len == 12 && c_.hidden == 2304) {
                    const size_t mq_one = 4u * static_cast<size_t>(c_.hidden) * sizeof(float);
                    if (alloc_gpu_buffer(r9700_->d_core_msg_q, 12u * mq_one, false) == hipSuccess) {
                        for (int i = 0; i < 12; ++i) {
                            (void)hipMemcpyAsync(r9700_->d_core_msg_q.dev_ptr + static_cast<size_t>(i) * mq_one,
                                                 d_msg_queries_[c_.core_start + i].dev_ptr, mq_one,
                                                 hipMemcpyDeviceToDevice, stream_);
                        }
                    } else {
                        (void)hipGetLastError();
                    }
                    (void)hipMemGetInfo(&free_now, &tot_now);
                    if (max_slots_ <= 16 && free_now >= (128ULL << 20)) {
                        (void)r9700_->ensure_pass_msgs(16);
                    } else if (max_slots_ > 16 && free_now >= (512ULL << 20)) {
                        (void)r9700_->ensure_pass_msgs(64);
                    }
                }
            }

            // 4. WinPath16 buffers (used by both DSpark AND DFlash 2 on-GPU tree verify!)
            if (r9700_->cfg.spec_opt && (has_dspark_ || has_df2_)) {
                (void)hipMemGetInfo(&free_now, &tot_now);
                const int V = c_.vocab_unpadded;
                const int D = c_.hidden;
                const char* scr_env = std::getenv("STRATA_INK_R9700_INT4_SCREEN");
                const bool want_int4_screen = scr_env && (std::atoi(scr_env) != 0);
                if (has_dspark_ && want_int4_screen && !r9700_->cfg.exact && max_slots_ <= 8 && free_now >= (1024ULL << 20) && (D & 63) == 0) {
                    const int V_scr = std::min(V, 32768);
                    const size_t q4_b = static_cast<size_t>(V_scr) * (D >> 1);
                    const size_t sc_b = static_cast<size_t>(V_scr) * (D >> 6) * sizeof(half_t);
                    if (alloc_gpu_buffer(r9700_->d_screen_q4, q4_b, false) == hipSuccess &&
                        alloc_gpu_buffer(r9700_->d_screen_sc64, sc_b, false) == hipSuccess) {
                        const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
                        r9700::k_r9700_build_unembed_int4_screen<<<(V_scr + 7) / 8, 256, 0, stream_>>>(
                            unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                            r9700_->d_screen_q4.dev_ptr,
                            reinterpret_cast<half_t*>(r9700_->d_screen_sc64.dev_ptr),
                            V_scr, D);
                        r9700_->screen_q4_vocab = V_scr;
                    } else {
                        (void)hipGetLastError();
                        free_gpu_buffer(r9700_->d_screen_q4);
                        free_gpu_buffer(r9700_->d_screen_sc64);
                        r9700_->screen_q4_vocab = 0;
                    }
                }
                (void)alloc_gpu_buffer(r9700_->d_st_tok, 16u * sizeof(int32_t), false);
                (void)alloc_gpu_buffer(r9700_->d_st_par, 16u * sizeof(int32_t), false);
                (void)alloc_gpu_buffer(r9700_->d_st_qprob, 16u * sizeof(float), false);
                (void)alloc_gpu_buffer(r9700_->d_winpath, sizeof(r9700::WinPath16), false);
                for (int k = 0; k < 4; ++k) {
                    (void)alloc_gpu_buffer(r9700_->d_tree16_taps_win[k], 16u * static_cast<size_t>(D) * sizeof(float), false);
                }
            }
            // 5. Pre-grow SWA & Global KV pools at init on single/low-concurrency R9700 so grow_pool NEVER stalls mid-prefill or mid-decode!
            if (r9700_v2() && max_slots_ <= 4 && !mem_info_.is_uma) {
                (void)hipMemGetInfo(&free_now, &tot_now);
                const size_t elem_b = is_fp8 ? 1u : 2u;
                const size_t sc_b   = is_fp8 ? (static_cast<size_t>(kKvPageTokens) * sizeof(float) * 2u) : 0u;
                const size_t page_tot_b = static_cast<size_t>(kKvPageTokens) * kv_dim * elem_b * 2u + sc_b;
                const size_t tot_pages =
                    static_cast<size_t>(c_.n_swa_visits) * max_slots_ * max_swa_pages +
                    static_cast<size_t>(c_.n_global_visits) * max_slots_ * max_glob_pages;
                const size_t full_kv_b = tot_pages * page_tot_b;
                if (free_now >= full_kv_b + (2560ULL << 20)) {
                    std::string gerr;
                    for (auto& p : swa_pools_)  (void)p.grow_pool(max_slots_ * max_swa_pages, stream_, gerr, 0);
                    for (auto& p : glob_pools_) (void)p.grow_pool(max_slots_ * max_glob_pages, stream_, gerr, 0);
                }
            }
            (void)hipStreamSynchronize(stream_);
        }

        // Strix Halo opt-in init-time resources (ONLY when halo_ != nullptr -> ZERO allocs when OFF!)
        if (halo_) {
            if (halo_->cfg.pld) halo_->pld.resize(max_slots_);
            halo_->slot_ewma_acc.assign(max_slots_, 2.0f);
            if (halo_->cfg.swa_fused && c_.d_rel <= 16) {
                halo_->rel_proj_f16.resize(c_.n_phys);
                const size_t rpt_bytes = static_cast<size_t>(c_.rel_extent) * 16u * sizeof(half_t);
                const int rpt_n = c_.rel_extent * 16;
                for (int il = 0; il < c_.n_phys; ++il) {
                    const std::string rp_key = "model.llm.layers." + std::to_string(il) + ".attn.rel_logits_proj.proj";
                    if (trunk_f32_.count(rp_key) > 0 &&
                        alloc_gpu_buffer(halo_->rel_proj_f16[il], rpt_bytes, mem_info_.is_uma) == hipSuccess) {
                        k_transpose_rel_proj_f16_halo<<<(rpt_n + 255) / 256, 256, 0, stream_>>>(
                            f32_ptr(rp_key),
                            reinterpret_cast<half_t*>(halo_->rel_proj_f16[il].dev_ptr),
                            c_.d_rel, c_.rel_extent);
                    } else {
                        free_gpu_buffer(halo_->rel_proj_f16[il]);
                        (void)hipGetLastError();
                    }
                }
            }
            if (!hip_ok(alloc_gpu_buffer(halo_->d_orig_node_map, 16 * sizeof(int32_t), mem_info_.is_uma), "halo orig_map", err) ||
                !hip_ok(alloc_gpu_buffer(halo_->d_draft_q, 16 * sizeof(float), mem_info_.is_uma), "halo draft_q", err) ||
                !hip_ok(alloc_gpu_buffer(halo_->d_cum_prior, 16 * sizeof(float), mem_info_.is_uma), "halo cum_prior", err) ||
                !hip_ok(alloc_gpu_buffer(halo_->d_step_params, sizeof(HaloStepParams), mem_info_.is_uma), "halo step_params", err) ||
                !hip_ok(alloc_gpu_buffer(halo_->d_win_path, sizeof(WinPath16), mem_info_.is_uma), "halo win_path", err) ||
                !hip_ok(alloc_gpu_buffer(halo_->d_q8_xq, 48u * static_cast<size_t>(std::max(c_.hidden, c_.n_head * c_.head_dim)), mem_info_.is_uma), "halo q8 xq", err) ||
                !hip_ok(alloc_gpu_buffer(halo_->d_q8_xd, 48u * static_cast<size_t>(std::max(c_.hidden, c_.n_head * c_.head_dim) >> 5) * sizeof(float), mem_info_.is_uma), "halo q8 xd", err) ||
                !hip_ok(alloc_gpu_buffer(halo_->d_bspec_rec_ptrs, 4u * static_cast<size_t>(std::max(max_slots_, 64)) * sizeof(uint16_t*), mem_info_.is_uma), "halo bspec rec", err) ||
                !hip_ok(alloc_gpu_buffer(halo_->d_active_eids, 129 * sizeof(int32_t), mem_info_.is_uma), "halo active eids", err)) {
                return false;
            }
            if (halo_->cfg.screen_u4 && has_dspark_ && packed_trunk_.count("model.llm.unembed.weight") > 0 && (c_.hidden & 63) == 0) {
                const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
                const int V = c_.vocab_unpadded;
                const int D = c_.hidden;
                const size_t q4_b = static_cast<size_t>(V) * (D >> 3) * sizeof(uint32_t);
                const size_t sc_b = static_cast<size_t>(V) * (D >> 6) * sizeof(half_t);
                if (alloc_gpu_buffer(halo_->screen_u4.d_q4, q4_b, mem_info_.is_uma) == hipSuccess &&
                    alloc_gpu_buffer(halo_->screen_u4.d_sc, sc_b, mem_info_.is_uma) == hipSuccess) {
                    const int tot_g = V * (D >> 6);
                    k_build_unembed_screen_u4<<<(tot_g + 255) / 256, 256, 0, stream_>>>(
                        unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                        reinterpret_cast<uint32_t*>(halo_->screen_u4.d_q4.dev_ptr),
                        reinterpret_cast<half_t*>(halo_->screen_u4.d_sc.dev_ptr),
                        V, D);
                    halo_->screen_u4.V = V;
                    halo_->screen_u4.D = D;
                    halo_->screen_u4.ready = true;
                } else {
                    halo_->screen_u4.release();
                    (void)hipGetLastError();
                }
            }
            // Wave-8 Layer A1: SF4 + Outlier-16 Dense Trunk (pins Goodfire d_2027 + top-15 channels in exact FP16!)
            if (halo_->cfg.sf4_trunk && !halo_->cfg.exact_mode && (c_.hidden & 31) == 0 && ((c_.n_head * c_.head_dim) & 31) == 0) {
                const int D = c_.hidden;
                const int q_dim = c_.n_head * c_.head_dim;
                const int kv_dim = c_.n_kv * c_.head_dim;
                const int r_dim = c_.n_head * c_.d_rel;
                const int tot_qkvrg = 2 * q_dim + r_dim + 2 * kv_dim;
                const int max_k = std::max(D, q_dim);

                GpuBuffer d_qkv_en, d_wo_en;
                bool ok_sf4 = (alloc_gpu_buffer(d_qkv_en, static_cast<size_t>(D) * sizeof(float), mem_info_.is_uma) == hipSuccess &&
                               alloc_gpu_buffer(d_wo_en, static_cast<size_t>(q_dim) * sizeof(float), mem_info_.is_uma) == hipSuccess &&
                               alloc_gpu_buffer(halo_->d_qkv_cols16, 16 * sizeof(int32_t), mem_info_.is_uma) == hipSuccess &&
                               alloc_gpu_buffer(halo_->d_wo_cols16, 16 * sizeof(int32_t), mem_info_.is_uma) == hipSuccess &&
                               alloc_gpu_buffer(halo_->d_sf4_x_f16, 48u * static_cast<size_t>(max_k) * sizeof(half_t), mem_info_.is_uma) == hipSuccess &&
                               alloc_gpu_buffer(halo_->d_sf4_x_o16, 48u * 16u * sizeof(float), mem_info_.is_uma) == hipSuccess);
                if (ok_sf4) {
                    (void)hipMemsetAsync(d_qkv_en.dev_ptr, 0, d_qkv_en.bytes, stream_);
                    (void)hipMemsetAsync(d_wo_en.dev_ptr, 0, d_wo_en.bytes, stream_);
                    for (int il = 0; il < c_.n_phys; ++il) {
                        if (trunk_qkvrg_[il].dev_ptr && trunk_qkvrg_[il].bytes == static_cast<size_t>(tot_qkvrg) * D * sizeof(uint16_t)) {
                            k_halo_accum_col_energy_bf16<<<(D + 255) / 256, 256, 0, stream_>>>(
                                reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr),
                                reinterpret_cast<float*>(d_qkv_en.dev_ptr), tot_qkvrg, D);
                        }
                        const std::string wo_k = "model.llm.layers." + std::to_string(il) + ".attn.wo_ud.weight";
                        if (trunk_bf16_.count(wo_k) > 0 && trunk_bf16_[wo_k].bytes == static_cast<size_t>(D) * q_dim * sizeof(uint16_t)) {
                            k_halo_accum_col_energy_bf16<<<(q_dim + 255) / 256, 256, 0, stream_>>>(
                                reinterpret_cast<const uint16_t*>(trunk_bf16_[wo_k].dev_ptr),
                                reinterpret_cast<float*>(d_wo_en.dev_ptr), D, q_dim);
                        }
                    }
                    std::vector<float> h_qkv_en(D, 0.0f), h_wo_en(q_dim, 0.0f);
                    (void)hipMemcpyAsync(h_qkv_en.data(), d_qkv_en.dev_ptr, h_qkv_en.size() * sizeof(float), hipMemcpyDeviceToHost, stream_);
                    (void)hipMemcpyAsync(h_wo_en.data(), d_wo_en.dev_ptr, h_wo_en.size() * sizeof(float), hipMemcpyDeviceToHost, stream_);
                    (void)hipStreamSynchronize(stream_);

                    auto pick_top16 = [](const std::vector<float>& en, int pin_col) {
                        std::vector<int32_t> cols;
                        cols.reserve(16);
                        if (pin_col >= 0 && pin_col < static_cast<int>(en.size())) cols.push_back(pin_col);
                        std::vector<int32_t> ord(en.size());
                        for (size_t i = 0; i < en.size(); ++i) ord[i] = static_cast<int32_t>(i);
                        std::partial_sort(ord.begin(), ord.begin() + std::min<size_t>(20, ord.size()), ord.end(),
                                          [&](int32_t a, int32_t b) { return en[a] > en[b]; });
                        for (int32_t c : ord) {
                            if (cols.size() >= 16) break;
                            if (c == pin_col) continue;
                            cols.push_back(c);
                        }
                        while (cols.size() < 16) cols.push_back(-1);
                        return cols;
                    };
                    // Explicitly pin Goodfire d_2027 (+32.4 RMS cross-loop channel) at slot 0!
                    const std::vector<int32_t> qkv_c16 = pick_top16(h_qkv_en, (D > 2027) ? 2027 : -1);
                    const std::vector<int32_t> wo_c16  = pick_top16(h_wo_en, -1);
                    (void)hipMemcpy(halo_->d_qkv_cols16.dev_ptr, qkv_c16.data(), 16 * sizeof(int32_t), hipMemcpyHostToDevice);
                    (void)hipMemcpy(halo_->d_wo_cols16.dev_ptr, wo_c16.data(), 16 * sizeof(int32_t), hipMemcpyHostToDevice);

                    halo_->sf4_qkvrg.resize(c_.n_phys);
                    halo_->sf4_wo.resize(c_.n_phys);
                    size_t sf4_bytes_tot = 0;
                    bool all_layers_sf4_trunk = true;
                    for (int il = 0; il < c_.n_phys; ++il) {
                        // The drafter taps the hidden states after layers 5, 11, 17 and 23 (visits 5, 23, 41 and the last): 4-bit weights there cut its acceptance
                        // (TRUNK4, 45% -> 32% with 4-bit everywhere, 46% with these layers kept). They stay in their shipped format.
                        if (halo_sf4_keeps_layer(il)) continue;
                        if (trunk_qkvrg_[il].dev_ptr && trunk_qkvrg_[il].bytes == static_cast<size_t>(tot_qkvrg) * D * sizeof(uint16_t)) {
                            auto& sm = halo_->sf4_qkvrg[il];
                            if (alloc_gpu_buffer(sm.d_p, static_cast<size_t>(tot_qkvrg) * (D >> 1), mem_info_.is_uma) == hipSuccess &&
                                alloc_gpu_buffer(sm.d_s, static_cast<size_t>(tot_qkvrg) * (D >> 4), mem_info_.is_uma) == hipSuccess &&
                                alloc_gpu_buffer(sm.d_row_outer, static_cast<size_t>(tot_qkvrg) * sizeof(float), mem_info_.is_uma) == hipSuccess &&
                                alloc_gpu_buffer(sm.d_out16, static_cast<size_t>(tot_qkvrg) * 16u * sizeof(half_t), mem_info_.is_uma) == hipSuccess) {
                                k_quant_bf16_to_sf4_out16<<<tot_qkvrg, 256, 0, stream_>>>(
                                    reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr),
                                    reinterpret_cast<const int32_t*>(halo_->d_qkv_cols16.dev_ptr),
                                    sm.d_p.dev_ptr, sm.d_s.dev_ptr,
                                    reinterpret_cast<float*>(sm.d_row_outer.dev_ptr),
                                    reinterpret_cast<uint16_t*>(sm.d_out16.dev_ptr),
                                    tot_qkvrg, D);
                                sm.N = tot_qkvrg; sm.K = D; sm.ready = true;
                                sf4_bytes_tot += sm.d_p.bytes + sm.d_s.bytes + sm.d_row_outer.bytes + sm.d_out16.bytes;
                            } else { sm.release(); all_layers_sf4_trunk = false; (void)hipGetLastError(); }
                        } else { all_layers_sf4_trunk = false; }

                        const std::string wo_k = "model.llm.layers." + std::to_string(il) + ".attn.wo_ud.weight";
                        if (trunk_bf16_.count(wo_k) > 0 && trunk_bf16_[wo_k].bytes == static_cast<size_t>(D) * q_dim * sizeof(uint16_t)) {
                            auto& sm = halo_->sf4_wo[il];
                            if (alloc_gpu_buffer(sm.d_p, static_cast<size_t>(D) * (q_dim >> 1), mem_info_.is_uma) == hipSuccess &&
                                alloc_gpu_buffer(sm.d_s, static_cast<size_t>(D) * (q_dim >> 4), mem_info_.is_uma) == hipSuccess &&
                                alloc_gpu_buffer(sm.d_row_outer, static_cast<size_t>(D) * sizeof(float), mem_info_.is_uma) == hipSuccess &&
                                alloc_gpu_buffer(sm.d_out16, static_cast<size_t>(D) * 16u * sizeof(half_t), mem_info_.is_uma) == hipSuccess) {
                                k_quant_bf16_to_sf4_out16<<<D, 256, 0, stream_>>>(
                                    reinterpret_cast<const uint16_t*>(trunk_bf16_[wo_k].dev_ptr),
                                    reinterpret_cast<const int32_t*>(halo_->d_wo_cols16.dev_ptr),
                                    sm.d_p.dev_ptr, sm.d_s.dev_ptr,
                                    reinterpret_cast<float*>(sm.d_row_outer.dev_ptr),
                                    reinterpret_cast<uint16_t*>(sm.d_out16.dev_ptr),
                                    D, q_dim);
                                sm.N = D; sm.K = q_dim; sm.ready = true;
                                sf4_bytes_tot += sm.d_p.bytes + sm.d_s.bytes + sm.d_row_outer.bytes + sm.d_out16.bytes;
                            } else { sm.release(); all_layers_sf4_trunk = false; (void)hipGetLastError(); }
                        } else { all_layers_sf4_trunk = false; }
                    }
                    halo_->sf4_trunk_ready = all_layers_sf4_trunk;
                    std::fprintf(stderr, "[ink-hip-halo] SF4+Outlier16 dense trunk: ready=%d (%.1f MiB, pin0=%d, top3=[%d,%d,%d])\n",
                                 (int)halo_->sf4_trunk_ready, sf4_bytes_tot / 1048576.0,
                                 qkv_c16[0], qkv_c16[1], qkv_c16[2], qkv_c16[3]);
                }
                free_gpu_buffer(d_qkv_en);
                free_gpu_buffer(d_wo_en);

                // Wave-8 Layer A2: Uniform SF4 Coda Experts (transcode MX8 L20..23 -> CODE_SF4, -45% BW!)
                if (!ep2_active_ && (c_.hidden & 31) == 0 && (c_.inter & 31) == 0) {
                    const size_t gu_p_b = static_cast<size_t>(2 * c_.inter) * (D >> 1);
                    const size_t gu_s_b = static_cast<size_t>(2 * c_.inter) * (D >> 4);
                    const uint32_t sf4_dn_off = static_cast<uint32_t>((16u + gu_p_b + gu_s_b + 15u) & ~size_t(15u));
                    const size_t dn_p_b = static_cast<size_t>(D) * (c_.inter >> 1);
                    const size_t dn_s_b = static_cast<size_t>(D) * (c_.inter >> 4);
                    const size_t sf4_body_b = (sf4_dn_off + dn_p_b + dn_s_b + 63u) & ~size_t(63u);

                    GpuBuffer d_max_bits;
                    int n_coda_tc = 0;
                    if (alloc_gpu_buffer(d_max_bits, sizeof(uint32_t), mem_info_.is_uma) == hipSuccess) {
                        for (int il = 0; il < c_.n_phys; ++il) {
                            if (!layer_all_gpu_[il] || (layer_gu_class_[il] != 2 && layer_dn_class_[il] != 2)) continue;
                            if (halo_sf4_keeps_layer(il)) continue;   // layer 23 ends the last drafter tap: its experts stay MX8
                            GpuBuffer lbuf;
                            if (alloc_gpu_buffer(lbuf, static_cast<size_t>(c_.n_experts) * sf4_body_b, mem_info_.is_uma) != hipSuccess) {
                                (void)hipGetLastError();
                                break;
                            }
                            bool layer_ok = true;
                            for (int e = 0; e < c_.n_experts; ++e) {
                                const auto& old = h_layer_exps_[il][e];
                                if (!old.body || old.gu_code != CODE_MX8 || old.dn_code != CODE_MX8) { layer_ok = false; break; }
                                uint8_t* dst = lbuf.dev_ptr + static_cast<size_t>(e) * sf4_body_b;
                                float* hdr = reinterpret_cast<float*>(dst);
                                const uint8_t* old_gu_w = old.body;
                                const uint8_t* old_gu_s = old_gu_w + static_cast<size_t>(2 * c_.inter) * D;
                                (void)hipMemsetAsync(d_max_bits.dev_ptr, 0, sizeof(uint32_t), stream_);
                                k_mx8_find_max_halo<<<2 * c_.inter, 256, 0, stream_>>>(
                                    old_gu_w, old_gu_s, reinterpret_cast<uint32_t*>(d_max_bits.dev_ptr), 2 * c_.inter, D);
                                k_mx8_to_sf4_halo<<<2 * c_.inter, 256, 0, stream_>>>(
                                    old_gu_w, old_gu_s, reinterpret_cast<const uint32_t*>(d_max_bits.dev_ptr),
                                    hdr, dst + 16, dst + 16 + gu_p_b, 2 * c_.inter, D);

                                const uint8_t* old_dn_w = old.body + old.dn_offset;
                                const uint8_t* old_dn_s = old_dn_w + static_cast<size_t>(D) * c_.inter;
                                (void)hipMemsetAsync(d_max_bits.dev_ptr, 0, sizeof(uint32_t), stream_);
                                k_mx8_find_max_halo<<<D, 256, 0, stream_>>>(
                                    old_dn_w, old_dn_s, reinterpret_cast<uint32_t*>(d_max_bits.dev_ptr), D, c_.inter);
                                k_mx8_to_sf4_halo<<<D, 256, 0, stream_>>>(
                                    old_dn_w, old_dn_s, reinterpret_cast<const uint32_t*>(d_max_bits.dev_ptr),
                                    hdr + 2, dst + sf4_dn_off, dst + sf4_dn_off + dn_p_b, D, c_.inter);

                                h_layer_exps_[il][e].body = dst;
                                h_layer_exps_[il][e].dn_offset = sf4_dn_off;
                                h_layer_exps_[il][e].gu_code = CODE_SF4;
                                h_layer_exps_[il][e].dn_code = CODE_SF4;
                            }
                            if (layer_ok) {
                                halo_->sf4_coda_exps.push_back(lbuf);
                                (void)hipMemcpyAsync(d_layer_exps_[il].dev_ptr, h_layer_exps_[il].data(),
                                                     h_layer_exps_[il].size() * sizeof(GpuExpertDesc),
                                                     hipMemcpyHostToDevice, stream_);
                                layer_gu_class_[il] = 1;
                                layer_dn_class_[il] = 1;
                                n_coda_tc += c_.n_experts;
                            } else {
                                free_gpu_buffer(lbuf);
                            }
                        }
                        (void)hipStreamSynchronize(stream_);
                        free_gpu_buffer(d_max_bits);
                    }
                    if (n_coda_tc > 0) {
                        std::fprintf(stderr, "[ink-hip-halo] Uniform SF4 Coda transcode: %d MX8 experts -> CODE_SF4 (%.2f MiB/exp)\n",
                                     n_coda_tc, sf4_body_b / 1048576.0);
                    }
                }
            }
            if (halo_->cfg.trunk_q8 && !halo_->cfg.exact_mode && !halo_->sf4_trunk_ready && (c_.hidden & 31) == 0) {
                const int D = c_.hidden;
                const int q_dim = c_.n_head * c_.head_dim;
                const int kv_dim = c_.n_kv * c_.head_dim;
                const int r_dim = c_.n_head * c_.d_rel;
                const int tot_qkvrg = 2 * q_dim + r_dim + 2 * kv_dim;
                halo_->q8_qkvrg.resize(c_.n_phys);
                halo_->q8_wo.resize(c_.n_phys);
                for (int il = 0; il < c_.n_phys; ++il) {
                    if (trunk_qkvrg_[il].dev_ptr != nullptr &&
                        trunk_qkvrg_[il].bytes == static_cast<size_t>(tot_qkvrg) * D * sizeof(uint16_t)) {
                        auto& qm = halo_->q8_qkvrg[il];
                        if (alloc_gpu_buffer(qm.d_q8, static_cast<size_t>(tot_qkvrg) * D, mem_info_.is_uma) == hipSuccess &&
                            alloc_gpu_buffer(qm.d_sc, static_cast<size_t>(tot_qkvrg) * (D >> 5) * sizeof(half_t), mem_info_.is_uma) == hipSuccess) {
                            const int ng = tot_qkvrg * (D >> 5);
                            k_quant_bf16_to_q8_g32<<<(ng + 255) / 256, 256, 0, stream_>>>(
                                reinterpret_cast<const uint16_t*>(trunk_qkvrg_[il].dev_ptr),
                                reinterpret_cast<int8_t*>(qm.d_q8.dev_ptr),
                                reinterpret_cast<half_t*>(qm.d_sc.dev_ptr),
                                tot_qkvrg, D);
                            qm.N = tot_qkvrg; qm.K = D; qm.ready = true;
                        } else { qm.release(); (void)hipGetLastError(); }
                    }
                    const std::string wo_k = "model.llm.layers." + std::to_string(il) + ".attn.wo_ud.weight";
                    if (trunk_bf16_.count(wo_k) > 0 && (q_dim & 31) == 0 &&
                        trunk_bf16_[wo_k].bytes == static_cast<size_t>(D) * q_dim * sizeof(uint16_t)) {
                        auto& qm = halo_->q8_wo[il];
                        if (alloc_gpu_buffer(qm.d_q8, static_cast<size_t>(D) * q_dim, mem_info_.is_uma) == hipSuccess &&
                            alloc_gpu_buffer(qm.d_sc, static_cast<size_t>(D) * (q_dim >> 5) * sizeof(half_t), mem_info_.is_uma) == hipSuccess) {
                            const int ng = D * (q_dim >> 5);
                            k_quant_bf16_to_q8_g32<<<(ng + 255) / 256, 256, 0, stream_>>>(
                                reinterpret_cast<const uint16_t*>(trunk_bf16_[wo_k].dev_ptr),
                                reinterpret_cast<int8_t*>(qm.d_q8.dev_ptr),
                                reinterpret_cast<half_t*>(qm.d_sc.dev_ptr),
                                D, q_dim);
                            qm.N = D; qm.K = q_dim; qm.ready = true;
                        } else { qm.release(); (void)hipGetLastError(); }
                    }
                }
            }
            if (!hip_ok(hipStreamSynchronize(stream_), "halo init transcode sync", err)) return false;
        }
        return true;
    }

    bool alloc_slot(int slot, int max_ctx, KvDtype /*kv_dtype*/, std::string& err) override {
        if (slot < 0 || slot >= max_slots_) {
            err = "hip: slot index out of range";
            return false;
        }
        auto& sl = slots_[slot];
        sl.release();
        if (has_df2_) { df2_->reset_slot(slot, 0); df2_skip_[slot] = df2_plain_run_[slot] = 0; }
        sl.allocated = true;
        sl.max_ctx = max_ctx;
        sl.seq_len = 0;
        clear_slot_sconv(slot);
        if (r9700_v2() && max_slots_ == 1 && slot == 0 && !swa_pools_.empty()) {
            if (static_cast<int>(ckpts_.size()) < max_slots_) ckpts_.resize(max_slots_);
            PromptCkpt& ck = ckpts_[0];
            const int n_pools = static_cast<int>(swa_pools_.size());
            const int mpp = swa_pools_[0].max_pages_per_slot;
            const bool fp8 = swa_pools_[0].is_fp8;
            const size_t page_b = static_cast<size_t>(kKvPageTokens) * swa_pools_[0].kv_dim * (fp8 ? 1u : 2u);
            const size_t sc_page_b = static_cast<size_t>(kKvPageTokens) * sizeof(float);
            const size_t need_kvb = static_cast<size_t>(n_pools) * mpp * page_b;
            const size_t need_scb = fp8 ? static_cast<size_t>(n_pools) * mpp * sc_page_b : 0;
            if (!(!mem_info_.is_uma && !swa_pools_[0].host_offload && ck.alloc_dev(need_kvb, need_scb))) {
                (void)ck.alloc_host(need_kvb, need_scb);
            }
            if (!ck.sc_k.dev_ptr) {
                const int kvd = c_.n_kv * c_.head_dim;
                const size_t kv_one = 3u * kvd * sizeof(uint16_t);
                const size_t h_one  = 3u * c_.hidden * sizeof(uint16_t);
                if (alloc_gpu_buffer(ck.sc_k, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma) != hipSuccess ||
                    alloc_gpu_buffer(ck.sc_v, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma) != hipSuccess ||
                    alloc_gpu_buffer(ck.sc_attn, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma) != hipSuccess ||
                    alloc_gpu_buffer(ck.sc_mlp, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma) != hipSuccess) {
                    (void)hipGetLastError();
                    ck.release();
                }
            }
            if (max_ctx >= 1024 && !r9700_->graphs_prewarmed) {
                prewarm_r9700_slot0_graphs(max_ctx);
            }
        }
        if (halo_ && halo_->cfg.pld && slot < static_cast<int>(halo_->pld.size())) halo_->pld[slot].clear();
        if (halo_ && slot < static_cast<int>(halo_->slot_ewma_acc.size())) halo_->slot_ewma_acc[slot] = 2.0f;
        return true;
    }

    void free_slot(int slot) override {
        if (slot < 0 || slot >= max_slots_) return;
        for (auto& p : swa_pools_) p.free_slot_pages(slot);
        for (auto& p : glob_pools_) p.free_slot_pages(slot);
        slots_[slot].release();
        if (slot < static_cast<int>(ckpts_.size())) ckpts_[slot].valid = false;  // its SWA pages are unmapped
        if (r9700_) {
            if (slot < static_cast<int>(r9700_->pld.size())) r9700_->pld[slot].clear();
            if (slot < static_cast<int>(r9700_->slot_rec16.size())) r9700_->slot_rec16[slot].release();
            if (slot < static_cast<int>(r9700_->pend_ckpt.size())) r9700_->pend_ckpt[slot].valid = false;
        }
        if (halo_ && halo_->cfg.pld && slot < static_cast<int>(halo_->pld.size())) halo_->pld[slot].clear();
        if (halo_ && slot < static_cast<int>(halo_->slot_ewma_acc.size())) halo_->slot_ewma_acc[slot] = 2.0f;
    }

    void reset_slot(int slot) override {
        if (slot < 0 || slot >= max_slots_ || !slots_[slot].allocated) return;
        auto& sl = slots_[slot];
        if (has_df2_) { df2_->reset_slot(slot, 0); df2_skip_[slot] = df2_plain_run_[slot] = 0; }
        sl.seq_len = 0;
        sl.dspark_len = 0;
        sl.has_snap = false;
        sl.dspark_ema_acc = 0.50f;
        sl.dspark_last_draft = 0;
        sl.dspark_last_anchor = -1;
        sl.dspark_skip_rem = 0;
        sl.dspark_had_rollback = false;
        sl.tree_ema_gain = 1.25f;
        sl.tree_cool_rem = 0;
        clear_slot_sconv(slot);
        if (slot < static_cast<int>(ckpts_.size())) ckpts_[slot].valid = false;  // as in the CPU and CUDA backends
        if (r9700_) {
            if (slot < static_cast<int>(r9700_->pld.size())) r9700_->pld[slot].clear();
            if (slot < static_cast<int>(r9700_->pend_ckpt.size())) r9700_->pend_ckpt[slot].valid = false;
        }
        if (halo_ && halo_->cfg.pld && slot < static_cast<int>(halo_->pld.size())) halo_->pld[slot].clear();
        if (halo_ && slot < static_cast<int>(halo_->slot_ewma_acc.size())) halo_->slot_ewma_acc[slot] = 2.0f;
    }

    void snapshot_slot(int slot) override {
        if (slot < 0 || slot >= max_slots_ || !slots_[slot].allocated) return;
        auto& sl = slots_[slot];
        const int kv_dim = c_.n_kv * c_.head_dim;
        const size_t kv_one = 3u * kv_dim * sizeof(uint16_t);
        const size_t h_one  = 3u * c_.hidden * sizeof(uint16_t);
        if (!sl.sconv_snap_k.dev_ptr) {
            hip_ign(alloc_gpu_buffer(sl.sconv_snap_k, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma));
            hip_ign(alloc_gpu_buffer(sl.sconv_snap_v, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma));
            hip_ign(alloc_gpu_buffer(sl.sconv_snap_attn, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma));
            hip_ign(alloc_gpu_buffer(sl.sconv_snap_mlp, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma));
            const size_t kv_rec = 8u * kv_dim * sizeof(uint16_t);
            const size_t h_rec  = 8u * c_.hidden * sizeof(uint16_t);
            hip_ign(alloc_gpu_buffer(sl.sconv_rec_k, static_cast<size_t>(c_.n_visits) * kv_rec, mem_info_.is_uma));
            hip_ign(alloc_gpu_buffer(sl.sconv_rec_v, static_cast<size_t>(c_.n_visits) * kv_rec, mem_info_.is_uma));
            hip_ign(alloc_gpu_buffer(sl.sconv_rec_attn, static_cast<size_t>(c_.n_visits) * h_rec, mem_info_.is_uma));
            hip_ign(alloc_gpu_buffer(sl.sconv_rec_mlp, static_cast<size_t>(c_.n_visits) * h_rec, mem_info_.is_uma));
        }
        // 2 batched launches across all 48 visits instead of 192 hipMemcpyAsync calls!
        k_sconv_snapshot_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(d_sconv_k_all_.dev_ptr),
            reinterpret_cast<const uint16_t*>(d_sconv_v_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_snap_k.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_snap_v.dev_ptr),
            slot, max_slots_, c_.n_visits, kv_dim);
        k_sconv_snapshot_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(d_sconv_attn_all_.dev_ptr),
            reinterpret_cast<const uint16_t*>(d_sconv_mlp_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_snap_attn.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_snap_mlp.dev_ptr),
            slot, max_slots_, c_.n_visits, c_.hidden);
        sl.snap_seq_len = sl.seq_len;
        sl.sconv_rec_n = 0;
        sl.has_snap = true;
    }

    void rollback_slot(int slot, int keep_len) override {
        if (slot < 0 || slot >= max_slots_ || !slots_[slot].allocated) return;
        auto& sl = slots_[slot];
        sl.seq_len = keep_len;
        sl.dspark_len = std::min(sl.dspark_len, keep_len);
        if (halo_ && halo_->cfg.pld && slot < static_cast<int>(halo_->pld.size())) halo_->pld[slot].truncate(keep_len);
        if (has_df2_) df2_->rollback(slot, keep_len);   // the rows of rejected draft tokens were ingested with the verify batch: only [0, keep_len) is context
        if (sl.has_snap) {
            const int keep_steps = keep_len - sl.snap_seq_len;
            if (sl.dspark_last_draft > 0 && keep_steps >= 1) {
                const int acc_toks = std::max(0, std::min(sl.dspark_last_draft, keep_steps - 1));
                const float rate = static_cast<float>(acc_toks) / static_cast<float>(sl.dspark_last_draft);
                sl.dspark_ema_acc = 0.70f * sl.dspark_ema_acc + 0.30f * rate;
                sl.dspark_had_rollback = true;
            }
            const int kv_dim = c_.n_kv * c_.head_dim;
            if (keep_steps >= 0 && keep_steps <= sl.sconv_rec_n) {
                if (r9700_ && sl.sconv_rec_n > 8 && slot < static_cast<int>(r9700_->slot_rec16.size()) &&
                    r9700_->slot_rec16[slot].cap >= 16) {
                    auto& r16 = r9700_->slot_rec16[slot];
                    r9700::k_r9700_sconv_rollback_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                        reinterpret_cast<const uint16_t*>(sl.sconv_snap_k.dev_ptr),
                        reinterpret_cast<const uint16_t*>(r16.k.dev_ptr),
                        reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
                        reinterpret_cast<const uint16_t*>(sl.sconv_snap_v.dev_ptr),
                        reinterpret_cast<const uint16_t*>(r16.v.dev_ptr),
                        reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
                        slot, max_slots_, c_.n_visits, keep_steps, 16, kv_dim);
                    r9700::k_r9700_sconv_rollback_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                        reinterpret_cast<const uint16_t*>(sl.sconv_snap_attn.dev_ptr),
                        reinterpret_cast<const uint16_t*>(r16.attn.dev_ptr),
                        reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
                        reinterpret_cast<const uint16_t*>(sl.sconv_snap_mlp.dev_ptr),
                        reinterpret_cast<const uint16_t*>(r16.mlp.dev_ptr),
                        reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
                        slot, max_slots_, c_.n_visits, keep_steps, 16, c_.hidden);
                } else {
                    // 2 batched launches across all 48 visits instead of 192 kernel/memcpy submissions!
                    k_sconv_rollback_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                        reinterpret_cast<const uint16_t*>(sl.sconv_snap_k.dev_ptr),
                        reinterpret_cast<const uint16_t*>(sl.sconv_rec_k.dev_ptr),
                        reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
                        reinterpret_cast<const uint16_t*>(sl.sconv_snap_v.dev_ptr),
                        reinterpret_cast<const uint16_t*>(sl.sconv_rec_v.dev_ptr),
                        reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
                        slot, max_slots_, c_.n_visits, keep_steps, kv_dim);
                    k_sconv_rollback_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                        reinterpret_cast<const uint16_t*>(sl.sconv_snap_attn.dev_ptr),
                        reinterpret_cast<const uint16_t*>(sl.sconv_rec_attn.dev_ptr),
                        reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
                        reinterpret_cast<const uint16_t*>(sl.sconv_snap_mlp.dev_ptr),
                        reinterpret_cast<const uint16_t*>(sl.sconv_rec_mlp.dev_ptr),
                        reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
                        slot, max_slots_, c_.n_visits, keep_steps, c_.hidden);
                }
            }
            sl.has_snap = false;
            sl.sconv_rec_n = 0;
        }
        if (r9700_ && slot < static_cast<int>(r9700_->pld.size())) {
            r9700_->pld[slot].resize_to(keep_len);
        }
    }

    // Prompt checkpoint (save_prompt_checkpoint / restore_prompt_checkpoint in ink_backend.h). The serve saves after
    // reading prompt_len - 1 prompt tokens and restores when a later prompt starts with exactly those tokens, so
    // seq_len is the same token count both times. Saved per slot:
    //  - SWA visits: KV is a ring of swa_ring_ positions (swa_win plus the batch-span margin, #6878) in 64-token pages
    //    (page (p % swa_ring_) / 64, ensure_page), so the slot's mapped ring pages are copied to pinned host memory, one
    //    copy per run of consecutive physical pages: 2 x n_swa_visits x (swa_ring_ / 64) pages x 64 x kv_dim x 2 B, about
    //    160 MiB per slot at BF16 KV with a 1024 ring and 240 MiB with the default 1536 ring (half at FP8, plus the
    //    per-token scales). No VRAM is taken from the KV pools;
    //  - ShortConv state (n_visits x 3 lags) goes to small device buffers through the snapshot_slot copy kernel;
    //  - global-visit KV and the DSpark context are indexed by absolute position and are not written below seq_len
    //    while the checkpoint is valid (forward_batch drops the checkpoint otherwise), so a restore only sets seq_len
    //    back and caps dspark_len.
    // All copies are queued on stream_ in order with the forward passes, so no host sync is needed.
    static constexpr int kPromptCkptMaxSlots = 8;  // bounds pinned host RAM; same slot limit as the CUDA backend

    bool save_prompt_checkpoint(int slot, int seq_len) override {
        if (slot < 0 || slot >= max_slots_ || !slots_[slot].allocated || max_slots_ > kPromptCkptMaxSlots) return false;
        if (swa_pools_.empty() || seq_len <= 0) return false;
        if (static_cast<int>(ckpts_.size()) < max_slots_) ckpts_.resize(max_slots_);
        PromptCkpt& ck = ckpts_[slot];
        ck.valid = false;
        // The SWA ring holds positions [seq_len - swa_win, seq_len) (and older ones up to the ring size) only when nothing past seq_len has been fed.
        // R9700 async_ckpt mode: prefill already ran through seq_len (prompt_len - 1) + 1 token while capturing exact ShortConv state at seq_len!
        const bool use_async_r9700 = (r9700_ && r9700_->cfg.async_ckpt && r9700_->dma_stream != nullptr &&
                                      slot < static_cast<int>(r9700_->pend_ckpt.size()) &&
                                      r9700_->pend_ckpt[slot].valid && r9700_->pend_ckpt[slot].seq_len == seq_len &&
                                      slots_[slot].seq_len == seq_len + 1);
        if (!use_async_r9700 && slots_[slot].seq_len != seq_len) return false;
        const int n_pools = static_cast<int>(swa_pools_.size());
        const int mpp = swa_pools_[0].max_pages_per_slot;
        const bool fp8 = swa_pools_[0].is_fp8;
        const size_t page_b = static_cast<size_t>(kKvPageTokens) * swa_pools_[0].kv_dim * (fp8 ? 1u : 2u);
        const size_t sc_page_b = static_cast<size_t>(kKvPageTokens) * sizeof(float);
        for (const VisitKvPool& kvp : swa_pools_) {
            if (kvp.max_pages_per_slot != mpp || kvp.is_fp8 != fp8 || kvp.kv_dim != swa_pools_[0].kv_dim) return false;
        }
        const size_t need_kvb = static_cast<size_t>(n_pools) * mpp * page_b;
        const size_t need_scb = fp8 ? static_cast<size_t>(n_pools) * mpp * sc_page_b : 0;
        const bool try_vram_ckpt = (r9700_v2() && max_slots_ == 1 && !mem_info_.is_uma && !swa_pools_[0].host_offload);
        if (!(try_vram_ckpt && ck.alloc_dev(need_kvb, need_scb)) && !ck.alloc_host(need_kvb, need_scb)) return false;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const size_t kv_one = 3u * kv_dim * sizeof(uint16_t);
        const size_t h_one  = 3u * c_.hidden * sizeof(uint16_t);
        if (!ck.sc_k.dev_ptr) {
            if (alloc_gpu_buffer(ck.sc_k, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma) != hipSuccess ||
                alloc_gpu_buffer(ck.sc_v, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma) != hipSuccess ||
                alloc_gpu_buffer(ck.sc_attn, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma) != hipSuccess ||
                alloc_gpu_buffer(ck.sc_mlp, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma) != hipSuccess) {
                (void)hipGetLastError();
                ck.release();
                return false;
            }
        }
        hipStream_t copy_st = stream_;
        if (use_async_r9700) {
            copy_st = r9700_->dma_stream;
            (void)hipStreamWaitEvent(copy_st, r9700_->ev_ckpt_ready, 0);
        }
        // Device-to-device fast path when ck.on_dev (0.45 ms vs 38 ms PCIe!), else hipMemcpyDefault.
        bool ok = true;
        uint8_t* dst_k  = ck.on_dev ? ck.d_k.dev_ptr  : ck.h_k;
        uint8_t* dst_v  = ck.on_dev ? ck.d_v.dev_ptr  : ck.h_v;
        uint8_t* dst_ks = ck.on_dev ? ck.d_ks.dev_ptr : ck.h_ks;
        uint8_t* dst_vs = ck.on_dev ? ck.d_vs.dev_ptr : ck.h_vs;
        const hipMemcpyKind mk_save = ck.on_dev ? hipMemcpyDeviceToDevice : hipMemcpyDefault;
        ck.phys.assign(static_cast<size_t>(n_pools) * mpp, -1);
        for (int i = 0; i < n_pools && ok; ++i) {
            const VisitKvPool& kvp = swa_pools_[i];
            const int32_t* row = kvp.h_pt.data() + static_cast<size_t>(slot) * mpp;
            for (int lp = 0; lp < mpp && ok;) {
                const int32_t ph = row[lp];
                if (ph < 0) { ++lp; continue; }
                int n = 1;
                while (lp + n < mpp && row[lp + n] == ph + n) ++n;
                for (int k = 0; k < n; ++k) ck.phys[static_cast<size_t>(i) * mpp + lp + k] = ph + k;
                const size_t hp = static_cast<size_t>(i) * mpp + lp;
                ok = ok && hipMemcpyAsync(dst_k + hp * page_b, static_cast<const uint8_t*>(kvp.k_pool.dev_ptr) + ph * page_b,
                                          n * page_b, mk_save, copy_st) == hipSuccess;
                ok = ok && hipMemcpyAsync(dst_v + hp * page_b, static_cast<const uint8_t*>(kvp.v_pool.dev_ptr) + ph * page_b,
                                          n * page_b, mk_save, copy_st) == hipSuccess;
                if (fp8) {
                    ok = ok && hipMemcpyAsync(dst_ks + hp * sc_page_b, static_cast<const uint8_t*>(kvp.k_scales.dev_ptr) + ph * sc_page_b,
                                              n * sc_page_b, mk_save, copy_st) == hipSuccess;
                    ok = ok && hipMemcpyAsync(dst_vs + hp * sc_page_b, static_cast<const uint8_t*>(kvp.v_scales.dev_ptr) + ph * sc_page_b,
                                              n * sc_page_b, mk_save, copy_st) == hipSuccess;
                }
                lp += n;
            }
        }
        if (!ok) { (void)hipGetLastError(); return false; }
        if (use_async_r9700) {
            auto& pc = r9700_->pend_ckpt[slot];
            ok = ok && hipMemcpyAsync(ck.sc_k.dev_ptr, pc.sc_k.dev_ptr, static_cast<size_t>(c_.n_visits) * kv_one, hipMemcpyDeviceToDevice, copy_st) == hipSuccess;
            ok = ok && hipMemcpyAsync(ck.sc_v.dev_ptr, pc.sc_v.dev_ptr, static_cast<size_t>(c_.n_visits) * kv_one, hipMemcpyDeviceToDevice, copy_st) == hipSuccess;
            ok = ok && hipMemcpyAsync(ck.sc_attn.dev_ptr, pc.sc_attn.dev_ptr, static_cast<size_t>(c_.n_visits) * h_one, hipMemcpyDeviceToDevice, copy_st) == hipSuccess;
            ok = ok && hipMemcpyAsync(ck.sc_mlp.dev_ptr, pc.sc_mlp.dev_ptr, static_cast<size_t>(c_.n_visits) * h_one, hipMemcpyDeviceToDevice, copy_st) == hipSuccess;
            if (!ok) { (void)hipGetLastError(); return false; }
            (void)hipEventRecord(pc.ev_dma_done, copy_st);
            pc.dma_inflight = true;
            pc.valid = false;
        } else {
            k_sconv_snapshot_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<const uint16_t*>(d_sconv_k_all_.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_sconv_v_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(ck.sc_k.dev_ptr),
                reinterpret_cast<uint16_t*>(ck.sc_v.dev_ptr),
                slot, max_slots_, c_.n_visits, kv_dim);
            k_sconv_snapshot_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<const uint16_t*>(d_sconv_attn_all_.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_sconv_mlp_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(ck.sc_attn.dev_ptr),
                reinterpret_cast<uint16_t*>(ck.sc_mlp.dev_ptr),
                slot, max_slots_, c_.n_visits, c_.hidden);
            if (hipGetLastError() != hipSuccess) return false;
        }
        ck.seq_len = seq_len;
        ck.dspark_len = std::min(slots_[slot].dspark_len, seq_len);
        ck.valid = true;
        return true;
    }

    bool restore_prompt_checkpoint(int slot, int seq_len) override {
        if (slot < 0 || slot >= max_slots_ || slot >= static_cast<int>(ckpts_.size()) || !slots_[slot].allocated) return false;
        PromptCkpt& ck = ckpts_[slot];
        if (!ck.valid || ck.seq_len != seq_len || swa_pools_.empty()) return false;
        if (r9700_ && slot < static_cast<int>(r9700_->pend_ckpt.size()) && r9700_->pend_ckpt[slot].dma_inflight) {
            (void)hipStreamWaitEvent(stream_, r9700_->pend_ckpt[slot].ev_dma_done, 0);
            r9700_->pend_ckpt[slot].dma_inflight = false;
        }
        const int n_pools = static_cast<int>(swa_pools_.size());
        const int mpp = swa_pools_[0].max_pages_per_slot;
        if (ck.phys.size() != static_cast<size_t>(n_pools) * mpp) { ck.valid = false; return false; }
        // The slot must still map the saved pages: only free_slot unmaps them, and grow_pool keeps page indices.
        for (int i = 0; i < n_pools; ++i) {
            const int32_t* row = swa_pools_[i].h_pt.data() + static_cast<size_t>(slot) * mpp;
            for (int lp = 0; lp < mpp; ++lp) {
                const int32_t want = ck.phys[static_cast<size_t>(i) * mpp + lp];
                if (want >= 0 && row[lp] != want) { ck.valid = false; return false; }
            }
        }
        const bool fp8 = swa_pools_[0].is_fp8;
        const size_t page_b = static_cast<size_t>(kKvPageTokens) * swa_pools_[0].kv_dim * (fp8 ? 1u : 2u);
        const size_t sc_page_b = static_cast<size_t>(kKvPageTokens) * sizeof(float);
        const uint8_t* src_k  = ck.on_dev ? ck.d_k.dev_ptr  : ck.h_k;
        const uint8_t* src_v  = ck.on_dev ? ck.d_v.dev_ptr  : ck.h_v;
        const uint8_t* src_ks = ck.on_dev ? ck.d_ks.dev_ptr : ck.h_ks;
        const uint8_t* src_vs = ck.on_dev ? ck.d_vs.dev_ptr : ck.h_vs;
        const hipMemcpyKind mk_rest = ck.on_dev ? hipMemcpyDeviceToDevice : hipMemcpyDefault;
        bool ok = true;
        for (int i = 0; i < n_pools && ok; ++i) {
            const VisitKvPool& kvp = swa_pools_[i];
            for (int lp = 0; lp < mpp && ok;) {
                const int32_t ph = ck.phys[static_cast<size_t>(i) * mpp + lp];
                if (ph < 0) { ++lp; continue; }
                int n = 1;
                while (lp + n < mpp && ck.phys[static_cast<size_t>(i) * mpp + lp + n] == ph + n) ++n;
                const size_t hp = static_cast<size_t>(i) * mpp + lp;
                ok = ok && hipMemcpyAsync(static_cast<uint8_t*>(kvp.k_pool.dev_ptr) + ph * page_b, src_k + hp * page_b,
                                          n * page_b, mk_rest, stream_) == hipSuccess;
                ok = ok && hipMemcpyAsync(static_cast<uint8_t*>(kvp.v_pool.dev_ptr) + ph * page_b, src_v + hp * page_b,
                                          n * page_b, mk_rest, stream_) == hipSuccess;
                if (fp8) {
                    ok = ok && hipMemcpyAsync(static_cast<uint8_t*>(kvp.k_scales.dev_ptr) + ph * sc_page_b, src_ks + hp * sc_page_b,
                                              n * sc_page_b, mk_rest, stream_) == hipSuccess;
                    ok = ok && hipMemcpyAsync(static_cast<uint8_t*>(kvp.v_scales.dev_ptr) + ph * sc_page_b, src_vs + hp * sc_page_b,
                                              n * sc_page_b, mk_rest, stream_) == hipSuccess;
                }
                lp += n;
            }
        }
        if (!ok) { (void)hipGetLastError(); ck.valid = false; return false; }
        // keep_steps = 0: all three lags come from the checkpoint (the rec arguments are not read).
        const int kv_dim = c_.n_kv * c_.head_dim;
        k_sconv_rollback_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(ck.sc_k.dev_ptr), reinterpret_cast<const uint16_t*>(ck.sc_k.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
            reinterpret_cast<const uint16_t*>(ck.sc_v.dev_ptr), reinterpret_cast<const uint16_t*>(ck.sc_v.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
            slot, max_slots_, c_.n_visits, 0, kv_dim);
        k_sconv_rollback_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(ck.sc_attn.dev_ptr), reinterpret_cast<const uint16_t*>(ck.sc_attn.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
            reinterpret_cast<const uint16_t*>(ck.sc_mlp.dev_ptr), reinterpret_cast<const uint16_t*>(ck.sc_mlp.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
            slot, max_slots_, c_.n_visits, 0, c_.hidden);
        if (hipGetLastError() != hipSuccess) { ck.valid = false; return false; }
        auto& sl = slots_[slot];
        sl.seq_len = seq_len;  // forward_batch only raises seq_len (std::max), so set it back here
        sl.dspark_len = std::min(sl.dspark_len, ck.dspark_len);
        if (has_df2_) df2_->reset_slot(slot, seq_len);   // a restored conversation starts with an empty drafter ring and drafts from the first ingest on
        sl.has_snap = false;
        sl.sconv_rec_n = 0;
        // DSpark's adaptive draft state restarts as for a fresh prompt (as in reset_slot)
        sl.dspark_ema_acc = 0.50f;
        sl.dspark_last_draft = 0;
        sl.dspark_last_anchor = -1;
        sl.dspark_skip_rem = 0;
        sl.dspark_had_rollback = false;
        sl.tree_ema_gain = 1.25f;
        sl.tree_cool_rem = 0;
        return true;
    }

    // R9700: the new fast kernel paths (--fast-kernels / STRATA_INK_FAST_KERNELS=1 / STRATA_INK_R9700=1, or one of their switches set by hand) may run. False in EXACT and in the 0.2.23 default.
    bool r9700_v2() const noexcept { return r9700_ != nullptr && !r9700_->cfg.exact && r9700_->cfg.v2; }
    bool fast_kernel_set_active() const noexcept override { return r9700_v2(); }

    // Largest batch forward_batch_chunk takes in one go: the TDR / VRAM guard cap, and the SWA ring margin when the
    // batch could overwrite in-window keys: some slot reaches position swa_ring_ (the ring wraps) and its positions in
    // this batch span more than swa_span_cap_. Split sub-batches then hold <= swa_span_cap_ tokens, so each slot's
    // span stays within the margin (a slot's positions are consecutive in batch order).
    int batch_token_cap(const StepBatch& batch) const {
        const int cap = std::max(1, scratch_cap_limit_ > 0 ? std::min(guard_.max_prefill_chunk, scratch_cap_limit_) : guard_.max_prefill_chunk);
        const bool chunk_swa_safe = (halo_ && halo_->cfg.swa_fused) ||
            (r9700_ && !r9700_->cfg.exact && (r9700_->cfg.fixed_swa_ring || r9700_->cfg.fused_rel_attn || r9700_->cfg.gqa4_attn));
        if (chunk_swa_safe && batch.n_tokens >= 64) {
            bool single_contig = true;
            const int s0 = batch.slot_ids[0];
            const int p0 = batch.pos[0];
            for (int b = 1; b < batch.n_tokens; ++b) {
                if (batch.slot_ids[b] != s0 || batch.pos[b] != p0 + b) {
                    single_contig = false;
                    break;
                }
            }
            if (single_contig) {
                // The full cap is only safe when forward_batch_chunk then runs the intra-chunk attention (use_r9700_chunk_attn), which needs the chunk scratch: it reads the chunk's own K/V
                // from the contiguous buffers and writes the ring after attention. Without that scratch the ordinary path stores all B keys into a ring of window + chunk positions
                // first (the overwrite class of FIXED_SWA), so a failed allocation falls through to the span split below.
                if (!r9700_) return cap;   // Strix Halo: its own fused SWA path, unchanged
                const int B_try = std::min(batch.n_tokens, cap);
                if (c_.head_dim == 128 && c_.d_rel <= 16 && B_try >= 64 &&
                    r9700_->ensure_attn_chunk(B_try, c_.n_head, c_.n_kv * c_.head_dim)) {
                    return cap;
                }
            }
        }
        if (swa_span_cap_ <= 0 || batch.n_tokens <= swa_span_cap_) return cap;
        int lo[kMaxParallelSlots], hi[kMaxParallelSlots];
        for (int s = 0; s < kMaxParallelSlots; ++s) { lo[s] = 0x3fffffff; hi[s] = -1; }
        for (int b = 0; b < batch.n_tokens; ++b) {
            const int s = batch.slot_ids[b];
            if (s < 0 || s >= kMaxParallelSlots) return std::min(cap, swa_span_cap_);
            lo[s] = std::min(lo[s], batch.pos[b]);
            hi[s] = std::max(hi[s], batch.pos[b]);
        }
        for (int s = 0; s < kMaxParallelSlots; ++s) {
            if (hi[s] >= swa_ring_ && hi[s] - lo[s] + 1 > swa_span_cap_) return std::min(cap, swa_span_cap_);
        }
        return cap;
    }

    bool forward_batch(const StepBatch& batch, float* logits_out, TapCapture* taps_out, std::string& err) override {
        const int B_tot = batch.n_tokens;
        if (B_tot <= 0) return true;
        // A prompt checkpoint is only valid while nothing below its seq_len is written again.
        if (!ckpts_.empty()) {
            for (int b = 0; b < B_tot; ++b) {
                const int s = batch.slot_ids[b];
                if (s >= 0 && s < static_cast<int>(ckpts_.size()) && ckpts_[s].valid && batch.pos[b] < ckpts_[s].seq_len) {
                    ckpts_[s].valid = false;
                }
            }
        }

        // Enforce <= 1.0s TDR / MES chunk cap automatically on iGPUs & Windows WDDM, and the SWA ring margin
        const int chunk_cap = batch_token_cap(batch);
        if (B_tot > chunk_cap || r9700_fp8_split(batch) > 0 || (r9700_ && B_tot > 256)) {   // a big R9700 step goes through the cuts too: a failed scratch allocation then retries it in pieces
            const int V = c_.vocab_unpadded;
            const int D = c_.hidden;
            if (taps_out) {
                for (int k = 0; k < 4; ++k) taps_out->taps[k].resize(static_cast<size_t>(B_tot) * D);
            }
            size_t logit_cursor = 0;
            std::vector<int> cuts = batch_cuts(batch, chunk_cap);
            for (size_t ci = 0; ci + 1 < cuts.size(); ++ci) {
                const int off = cuts[ci];
                const int sub_n = cuts[ci + 1] - off;
                StepBatch sub;
                sub.n_tokens = sub_n;
                sub.slot_ids.assign(batch.slot_ids.begin() + off, batch.slot_ids.begin() + off + sub_n);
                sub.pos.assign(batch.pos.begin() + off, batch.pos.begin() + off + sub_n);
                sub.token_ids.assign(batch.token_ids.begin() + off, batch.token_ids.begin() + off + sub_n);
                sub.img_embed_idx.assign(batch.img_embed_idx.begin() + off, batch.img_embed_idx.begin() + off + sub_n);
                sub.want_logits.assign(batch.want_logits.begin() + off, batch.want_logits.begin() + off + sub_n);
                sub.img_embeds = batch.img_embeds;
                sub.capture_taps = batch.capture_taps;
                const int sub_want = sub.count_logits();
                float* sub_logits = (logits_out && sub_want > 0) ? (logits_out + logit_cursor * V) : nullptr;
                TapCapture sub_taps;
                scratch_oom_ = false;
                if (!forward_batch_chunk(sub, sub_logits, taps_out ? &sub_taps : nullptr, err)) {
                    if (shrink_cuts_after_oom(batch, sub, off, cuts, ci)) { err.clear(); --ci; continue; }   // ci is a size_t: the loop's ++ci brings it back to this piece
                    return false;
                }
                if (taps_out) {
                    for (int k = 0; k < 4; ++k) {
                        std::memcpy(taps_out->taps[k].data() + static_cast<size_t>(off) * D,
                                    sub_taps.taps[k].data(), static_cast<size_t>(sub_n) * D * sizeof(float));
                    }
                }
                logit_cursor += static_cast<size_t>(sub_want);
            }
            return true;
        }
        const bool fb_ok = forward_batch_chunk(batch, logits_out, taps_out, err);
        if (fb_ok && dbg_hash_on_) dbg_hash_print("fwd", B_tot, batch.pos.data(), -1, nullptr, batch.token_ids.data(), nullptr);
        return fb_ok;
    }

    bool forward_batch_cand(const StepBatch& batch, CandRows& out, std::string& err) override {
        if (!r9700_ || !r9700_->cfg.cand_rows) {
            err = "hip: candidate rows require STRATA_INK_R9700=1";
            return false;
        }
        const int B_tot = batch.n_tokens;
        out.rows = 0;
        out.k = std::min(kInkCandidates, c_.vocab_unpadded);
        out.val.clear();
        out.idx.clear();
        out.finite.clear();
        if (B_tot <= 0) return true;
        if (!ckpts_.empty()) {
            for (int b = 0; b < B_tot; ++b) {
                const int s = batch.slot_ids[b];
                if (s >= 0 && s < static_cast<int>(ckpts_.size()) && ckpts_[s].valid && batch.pos[b] < ckpts_[s].seq_len) {
                    ckpts_[s].valid = false;
                }
            }
        }
        const int chunk_cap = batch_token_cap(batch);
        if (B_tot > chunk_cap || r9700_fp8_split(batch) > 0 || (r9700_ && B_tot > 256)) {   // a big R9700 step goes through the cuts too: a failed scratch allocation then retries it in pieces
            std::vector<int> cuts = batch_cuts(batch, chunk_cap);
            for (size_t ci = 0; ci + 1 < cuts.size(); ++ci) {
                const int off = cuts[ci];
                const int sub_n = cuts[ci + 1] - off;
                StepBatch sub;
                sub.n_tokens = sub_n;
                sub.slot_ids.assign(batch.slot_ids.begin() + off, batch.slot_ids.begin() + off + sub_n);
                sub.pos.assign(batch.pos.begin() + off, batch.pos.begin() + off + sub_n);
                sub.token_ids.assign(batch.token_ids.begin() + off, batch.token_ids.begin() + off + sub_n);
                sub.img_embed_idx.assign(batch.img_embed_idx.begin() + off, batch.img_embed_idx.begin() + off + sub_n);
                sub.want_logits.assign(batch.want_logits.begin() + off, batch.want_logits.begin() + off + sub_n);
                sub.img_embeds = batch.img_embeds;
                sub.capture_taps = batch.capture_taps;
                sub.sampled_rows = batch.sampled_rows;
                CandRows sub_out;
                scratch_oom_ = false;
                if (!forward_batch_chunk(sub, nullptr, nullptr, err, &sub_out)) {
                    if (shrink_cuts_after_oom(batch, sub, off, cuts, ci)) { err.clear(); --ci; continue; }
                    return false;
                }
                if (sub_out.rows > 0) {
                    out.rows += sub_out.rows;
                    out.val.insert(out.val.end(), sub_out.val.begin(), sub_out.val.end());
                    out.idx.insert(out.idx.end(), sub_out.idx.begin(), sub_out.idx.end());
                    out.finite.insert(out.finite.end(), sub_out.finite.begin(), sub_out.finite.end());
                }
            }
            return true;
        }
        return forward_batch_chunk(batch, nullptr, nullptr, err, &out);
    }

    // ---- DFlash 2 (ink_hip_df2.hip.h): the glue to this backend ----
    // Loads the sidecar (dflash2.safetensors beside the model, or STRATA_INK_DFLASH2) when DFlash 2 is the drafter. Silent when it is not wanted; one line when it cannot start.
    void df2_try_init(const InkModelFile& model, const BackendOpts& opts) {
        using namespace strata::ink;
        has_df2_ = false;
        if (!opts.enable_dspark || ink2::dormant_dspark_allowed() || !df2_requested()) return;
        df2_model_path() = model.path;
        const std::string path = df2_resolve_path(model.path);
        if (path.empty()) {
            std::fprintf(stderr, "[ink-hip] DFlash 2: no dflash2.safetensors next to the model: no drafter\n");
            return;
        }
        int wsz = 32;
        (void)hipDeviceGetAttribute(&wsz, hipDeviceAttributeWarpSize, gpu0_id_);
        if (wsz != 32) {
            std::fprintf(stderr, "[ink-hip] DFlash 2: needs a wave32 GPU (RDNA): no drafter\n");
            return;
        }
        const auto it = packed_trunk_.find("model.llm.unembed.weight");
        const auto ie = packed_trunk_.find("model.llm.embed.weight");
        if (it == packed_trunk_.end() || ie == packed_trunk_.end() || c_.hidden != 2304) return;
        const int fmt = it->second.info.fmt;
        if (!(fmt == 100 || fmt == 101 || fmt == 102 || sk_sb_bytes(fmt) > 0)) {
            std::fprintf(stderr, "[ink-hip] DFlash 2: the unembed format %d is not supported by the HIP drafter: no drafter\n", fmt);
            return;
        }
        auto d = std::make_unique<InkHipDFlash2>();
        d->max_slots = max_slots_;
        d->h.stream = stream_;
        d->h.gemm = [this](const uint16_t* W, const float* X, float* Y, int M, int N, int K) { launch_bf16_opt(W, X, nullptr, Y, M, N, K); };
        d->h.embed = [this](const int32_t* d_tok, float* out, int n) {
            const auto& emb_pk = packed_trunk_.at("model.llm.embed.weight");
            k_embed_lookup<<<n, 256, 0, stream_>>>(emb_pk.buf.dev_ptr, emb_pk.info.fmt, static_cast<int>(emb_pk.info.rows()),
                                                   f32_ptr("model.llm.embed_norm.weight"), d_tok, nullptr, nullptr, out, n, c_.hidden, c_.rms_eps);
        };
        d->h.unemb = it->second.buf.dev_ptr;
        d->h.unemb_fmt = fmt;
        d->h.unemb_rows = static_cast<int>(it->second.info.rows());
        d->h.vocab = c_.vocab_unpadded;
        d->h.softcap = c_.logit_softcap;
        d->h.small_vram = !mem_info_.is_uma && mem_info_.effective_total_bytes < (24ull << 30);
        d->h.r9700_fast = (r9700_ != nullptr && !r9700_->cfg.exact && r9700_->cfg.df2_fast);
        d->h.compact_rings = (d->h.r9700_fast && max_slots_ >= 16);
        if (d->h.r9700_fast && r9700_->screen_q4_full_vocab > 0) {
            d->h.head_top16 = [this](const float* d_hd_rows, const int8_t* d_aq_rows, const float* d_as_rows, int n_rows, int32_t* d_cand_out, float* d_tail_out) {
                launch_r9700_q4_head(d_hd_rows, nullptr, n_rows, /*mode=*/2, nullptr, nullptr, nullptr, nullptr, d_cand_out, d_tail_out,
                                     (d_aq_rows != nullptr && d_as_rows != nullptr), d_aq_rows, d_as_rows);
            };
        }
        if (const char* e = std::getenv("STRATA_INK_DFLASH2_RATIO"); e && *e && std::atof(e) > 0.0) { df2_ratio_ = std::atof(e); df2_ratio_set_ = true; }
        else if (opts.spec_cost > 0.0) { df2_ratio_ = opts.spec_cost; df2_ratio_set_ = true; }
        if (opts.spec_plain > 0.0) df2_plain_ = opts.spec_plain;
        if (const char* e = std::getenv("STRATA_INK_DFLASH2_PLAIN"); e && *e) df2_plain_ = std::atof(e);
        size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
        (void)hipMemGetInfo(&f0, &t0);
        std::string e2;
        if (!d->load(path, e2)) {
            std::fprintf(stderr, "[ink-hip] DFlash 2 could not start (%s): no drafter\n", e2.c_str());
            d->free_all();
            return;
        }
        (void)hipMemGetInfo(&f1, &t1);
        std::fprintf(stderr, "[ink-hip] DFlash 2 drafter: %s (weights %.0f MiB, scratch %.0f MiB, %.0f MiB of the card; block weights %s, codebooks %s, window ratio %.2f)\n", path.c_str(),
                     d->bytes_weights / 1048576.0, d->bytes_scratch / 1048576.0, (f0 > f1 ? f0 - f1 : 0) / 1048576.0,
                     d->L[0].kg == 3 ? "pre-quantized mix (Q8 attention, SF4 feed-forward)" : (d->L[0].kg == 0 ? "bf16" : (d->L[0].kg == 2 ? (d->L[0].kq == 2 ? "4-bit" : "Q8 attention, 4-bit feed-forward") : "Q8")), d->host_codebooks ? "host (mapped)" : "GPU", df2_ratio_);
        // the drafter reads the target's taps after visits 5, 23, 41 and the final normed state; a model file without an embedded DSpark does not name them
        if (dspark_cfg_.target_visits.size() < 4) dspark_cfg_.target_visits = {5, 23, 41, c_.n_visits};
        df2_ = std::move(d);
        df2_skip_.assign(max_slots_, 0);
        df2_plain_run_.assign(max_slots_, 0);
        has_df2_ = true;
    }

    // before a forward: the rings of the batch's slots exist (a graph capture must not allocate) and the host knows which rows are ingested
    bool df2_prepare(const StepBatch& batch, std::string& err) {
        const int B = batch.n_tokens;
        for (int b = 0; b < B; ++b) {
            const int s = batch.slot_ids[b];
            if (s >= 0 && s < max_slots_ && !df2_->ensure_slot(s)) { /* that slot has no drafts; its rows are skipped by the ring kernel (null ring) */ }
        }
        // A prompt's rows older than the drafter's window before the prompt's end are never read: a prefill batch starts at its first row that can matter
        // (hint_prompt_len gives the prompt's end; decode batches are never skipped).
        df2_off_ = (B >= 64) ? df2_->skip_prefix(batch.slot_ids.data(), batch.pos.data(), B) : 0;
        df2_->note_ingest(batch.slot_ids.data() + df2_off_, batch.pos.data() + df2_off_, B - df2_off_);
        (void)err;
        return true;
    }

    void hint_prompt_len(int slot, int prompt_len) override {
        if (has_df2_) df2_->hint_prompt(slot, prompt_len);
        if (r9700_ && has_df2_ && max_slots_ <= 16 && slot >= 0 && slot < max_slots_) {
            const int def_tail = (!r9700_->cfg.exact && r9700_->q8_trunk_ready && r9700_->cfg.kcoal_moe) ? 0 : 2304;
            const char* e = std::getenv("STRATA_INK_R9700_FP8_TAIL");
            const int tail = (e && *e) ? std::max(0, std::atoi(e)) : def_tail;
            if (r9700_fp8_until_.size() < static_cast<size_t>(max_slots_)) r9700_fp8_until_.assign(max_slots_, INT32_MAX);
            r9700_fp8_until_[slot] = (tail > 0) ? std::max(0, prompt_len - tail) : INT32_MAX;
        }
    }

    // Offset in the batch where the R9700 FP8 rows end (a single-slot contiguous batch that crosses its slot's FP8 limit), 0 if none; see hint_prompt_len.
    int r9700_fp8_split(const StepBatch& batch) const {
        if (r9700_fp8_until_.empty() || batch.n_tokens < 2) return 0;
        const int s = batch.slot_ids[0];
        if (s < 0 || s >= static_cast<int>(r9700_fp8_until_.size()) || batch.slot_ids[batch.n_tokens - 1] != s ||
            batch.pos[batch.n_tokens - 1] != batch.pos[0] + batch.n_tokens - 1) return 0;
        const int k = r9700_fp8_until_[s] - batch.pos[0];
        return (k > 0 && k < batch.n_tokens) ? k : 0;
    }
    // Start offsets of the sub-batches (plus the end): steps of chunk_cap, with a cut at the FP8 limit.
    std::vector<int> batch_cuts(const StepBatch& batch, int chunk_cap, int from = 0) const {
        const int B_tot = batch.n_tokens;
        const int k = r9700_fp8_split(batch);
        std::vector<int> cuts;
        for (int off = from; off < B_tot; off += chunk_cap) {
            if (k > 0 && off < k && off + chunk_cap > k) { cuts.push_back(off); cuts.push_back(k); }
            else cuts.push_back(off);
        }
        cuts.push_back(B_tot);
        return cuts;
    }

    // A piece [off, off + sub_n) of a batch failed on a scratch allocation (nothing of its step ran): the cuts from there on become pieces of half the size (never under 256
    // tokens, never over what the SWA ring allows), and later batches are cut that small from the start. False when the piece is already small or carries image rows.
    bool shrink_cuts_after_oom(const StepBatch& batch, const StepBatch& sub, int off, std::vector<int>& cuts, size_t ci) {
        const int sub_n = sub.n_tokens;
        if (!scratch_oom_ || sub_n <= 256 || batch.img_embeds != nullptr || ci >= cuts.size()) return false;
        const int cap2 = std::min(std::max(256, sub_n / 2), batch_token_cap(sub));
        if (cap2 >= sub_n) return false;
        scratch_cap_limit_ = cap2;
        std::fprintf(stderr, "[ink-hip] scratch allocation for a step of %d tokens failed (card full): reading in pieces of %d tokens\n", sub_n, cap2);
        const std::vector<int> tail = batch_cuts(batch, cap2, off);
        cuts.resize(ci);
        cuts.insert(cuts.end(), tail.begin(), tail.end());
        scratch_oom_ = false;
        return true;
    }
    int scratch_cap_limit_ = 0;   // 0: none; else the biggest step a scratch allocation has been shown to allow

    // R9700: may this batch use the FP8 trunk / FP8 MoE rows (see hint_prompt_len)? Every row must lie before its slot's FP8 limit (INT32_MAX without a hint).
    bool r9700_fp8_rows_ok(const StepBatch& batch) const {
        if (r9700_fp8_until_.empty()) return true;
        for (int b = 0; b < batch.n_tokens; ++b) {
            const int s = batch.slot_ids[b];
            if (s >= 0 && s < static_cast<int>(r9700_fp8_until_.size()) && batch.pos[b] >= r9700_fp8_until_[s]) return false;
        }
        return true;
    }
    std::vector<int32_t> r9700_fp8_until_;
    bool r9700_fp8_now_ = true;

    void df2_ingest(int B) {
        const int off = df2_off_;
        static const bool no_ingest = std::getenv("STRATA_INK_DFLASH2_NOINGEST") != nullptr;   // ablation: the taps are captured, nothing is ingested
        if (off >= B || no_ingest) return;
        const size_t D = static_cast<size_t>(c_.hidden);
        df2_->ingest_dev(reinterpret_cast<const float*>(sc_taps_[0].dev_ptr) + off * D, reinterpret_cast<const float*>(sc_taps_[1].dev_ptr) + off * D,
                         reinterpret_cast<const float*>(sc_taps_[2].dev_ptr) + off * D, reinterpret_cast<const float*>(sc_taps_[3].dev_ptr) + off * D,
                         reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr) + off, reinterpret_cast<const int32_t*>(sc_pos_.dev_ptr) + off, B - off);
    }
    int df2_off_ = 0;   // first row of the current batch that the drafter ingests

    // One linear chain of up to max_draft tokens. The window follows the expected-tokens-per-cost rule of the CUDA backend: the chain's cumulative confidences are the
    // prefix probabilities, a verify row costs 1 - (15/16)^rows of the MoE share (ratio). Returns the number of draft tokens (0 = a plain step).
    int df2_draft(int slot, int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* out_ids, std::string& err) {
        if (max_draft <= 0 || slot < 0 || slot >= max_slots_ || !slots_[slot].allocated) return 0;
        if (anchor_pos < 1 || df2_->hi[slot] < anchor_pos) return 0;   // no context ingested up to the anchor yet
        if (static_cast<size_t>(slot) < df2_skip_.size() && df2_skip_[slot] > 0 && !df2_noskip_) { --df2_skip_[slot]; return 0; }
        int32_t ids[7] = {};
        float conf[7] = {};
        if (!df2_->draft(slot, anchor_tok, anchor_pos, ids, conf, err)) return 0;
        double pref_p[9];
        pref_p[0] = 1.0;
        double cum = 1.0;
        for (int i = 0; i < 7; ++i) {
            const double c = std::pow(std::max(0.0, std::min(1.0, (double)conf[i])), df2_->conf_pow);
            cum *= c;
            pref_p[i + 1] = pref_p[i] + cum;
        }
        const int want = std::min(8, max_draft + 1);   // nodes: the anchor and the drafts
        int best_m = std::min(3, want);
        double best_rate = -1.0;
        for (int mb = 1; mb <= want; ++mb) {
            if (mb < 3 && df2_plain_ <= 0.0) continue;
            const double e_tok = pref_p[mb - 1];
            const double exp_frac = 1.0 - std::pow(15.0 / 16.0, (double)mb);
            double rate = e_tok / (1.0 + df2_ratio_ * exp_frac);
            if (mb < 3) rate *= df2_plain_;
            if (rate > best_rate) { best_rate = rate; best_m = mb; }
        }
        int nd = best_m - 1;
        static const int fixed_nd = std::getenv("STRATA_INK_DFLASH2_FIXED") ? std::atoi(std::getenv("STRATA_INK_DFLASH2_FIXED")) : 0;   // measurement: always this many drafts
        if (fixed_nd > 0) nd = std::min(fixed_nd, max_draft);
        if (df2_trace_) {
            std::fprintf(stderr, "[df2] pos %d anchor %d -> nd %d  conf", anchor_pos, anchor_tok, nd);
            for (int i = 0; i < 7; ++i) std::fprintf(stderr, " %.2f", conf[i]);
            std::fprintf(stderr, "  ids");
            for (int i = 0; i < 7; ++i) std::fprintf(stderr, " %d", ids[i]);
            std::fprintf(stderr, "\n");
        }
        for (int i = 0; i < nd; ++i) out_ids[i] = ids[i];
        // after a plain decision the next steps do not draft at all (the draft costs 3.4 ms on a 7900 XT, more on RDNA2): 1, 2, 3, 3 steps for 1, 2, 3, 4+ plain decisions in a row
        if (static_cast<size_t>(slot) < df2_skip_.size()) {
            if (nd == 0) { df2_plain_run_[slot] = std::min(df2_plain_run_[slot] + 1, 3); df2_skip_[slot] = df2_plain_run_[slot]; }
            else df2_plain_run_[slot] = 0;
        }
        return nd;
    }

    int dspark_draft(int slot, int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* out_ids, std::string& err) override {
        if (has_df2_) return df2_draft(slot, anchor_tok, anchor_pos, max_draft, out_ids, err);
        if (!has_dspark_ || max_draft <= 0) return 0;
        if (slot < 0 || slot >= max_slots_ || !slots_[slot].allocated) {
            err = "hip dspark: invalid slot";
            return 0;
        }
        auto& sl = slots_[slot];
        if (anchor_pos < 1 || sl.dspark_len < anchor_pos) return 0;

        const int B = dspark_cfg_.block_size;  // 8
        // Adaptive EMA DSpark length control: full K=7 on math/code, graceful backoff K=4->2->0 on low-accept chat!
        if (sl.dspark_last_draft > 0 && !sl.dspark_had_rollback &&
            sl.dspark_last_anchor >= 0 && anchor_pos == sl.dspark_last_anchor + sl.dspark_last_draft + 1) {
            // All drafted tokens were accepted (no rollback called)!
            sl.dspark_ema_acc = 0.70f * sl.dspark_ema_acc + 0.30f * 1.0f;
        }
        sl.dspark_had_rollback = false;
        if (sl.dspark_skip_rem > 0) {
            --sl.dspark_skip_rem;
            sl.dspark_last_draft = 0;
            return 0;
        }
        int adapt_max = B - 1;
        if (sl.dspark_ema_acc < 0.20f) {
            sl.dspark_skip_rem = 6;
            adapt_max = 2;  // periodic probe so chat->code transitions recover immediately with zero chat regression!
        } else if (sl.dspark_ema_acc < 0.25f) {
            adapt_max = 4;
        }
        const int n_draft = std::min(max_draft, adapt_max);
        sl.dspark_last_draft = n_draft;
        sl.dspark_last_anchor = anchor_pos;
        const int D = dspark_cfg_.hidden;
        const int H = dspark_cfg_.n_head;
        const int KV = dspark_cfg_.n_kv;
        const int hd = dspark_cfg_.head_dim;
        const int kv_dim = KV * hd;
        const int q_dim = H * hd;
        const int inter = dspark_cfg_.inter;
        const int rank = dspark_cfg_.markov_rank;

        if (!ensure_dspark_scratch(B, D, q_dim, kv_dim, inter, err)) return 0;

        // Upload 8-byte header {anchor_pos, anchor_tok} into d_dspark_toks_[0..1]
        int32_t* d_toks = reinterpret_cast<int32_t*>(d_dspark_toks_.dev_ptr);
        const int32_t h_in[2] = {anchor_pos, anchor_tok};
        if (!hip_ok(hipMemcpyAsync(d_toks, h_in, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream_), "dspark hdr", err)) return 0;

        const bool ds_prof = (std::getenv("STRATA_HIP_DSPARK_PROF") && std::atoi(std::getenv("STRATA_HIP_DSPARK_PROF")) > 0);
        const bool use_ds_graph = (!ds_prof && n_draft >= 1 && n_draft <= 7 &&
                                   static_cast<int>(dspark_qkv_.size()) == dspark_cfg_.n_layers &&
                                   dspark_qkv_[0].dev_ptr != nullptr && dspark_gu_[0].dev_ptr != nullptr && hd <= 128);

        if (use_ds_graph) {
            hipGraphExec_t& g_exec = graph_dspark_exec_[n_draft];
            if (g_exec != nullptr && ds_graph_slot_[n_draft] == slot && ds_graph_gen_[n_draft] == dspark_ptr_gen_) {
                if (!hip_ok(hipGraphLaunch(g_exec, stream_), "dspark graph launch", err)) return 0;
                if (!hip_ok(hipMemcpyAsync(out_ids, d_toks + 2, static_cast<size_t>(n_draft) * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, stream_), "dspark D2H", err)) return 0;
                if (!hip_ok(hipStreamSynchronize(stream_), "dspark sync", err)) return 0;
                return n_draft;
            }
            if (g_exec != nullptr) { (void)hipGraphExecDestroy(g_exec); g_exec = nullptr; }
            if (!hip_ok(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal), "dspark capture begin", err)) return 0;
        }

        hipEvent_t devt[4]{};
        if (ds_prof) {
            for (int i = 0; i < 4; ++i) (void)hipEventCreate(&devt[i]);
            (void)hipEventRecord(devt[0], stream_);
        }

        // 1. Build draft block [B, D]: row 0 = embed_norm(embed(anchor_tok)), rows 1..B-1 = mask_embed
        const auto& emb_pk = packed_trunk_.at("model.llm.embed.weight");
        k_embed_lookup<<<1, 256, 0, stream_>>>(
            emb_pk.buf.dev_ptr, emb_pk.info.fmt, static_cast<int>(emb_pk.info.rows()),
            f32_ptr("model.llm.embed_norm.weight"),
            d_toks + 1, nullptr, nullptr,
            reinterpret_cast<float*>(ds_cur_.dev_ptr), 1, D, c_.rms_eps);
        const float* mask_e = reinterpret_cast<const float*>(dspark_f32_.at("mask_embed").dev_ptr);
        k_fill_dspark_masks<<<((B - 1) * D + 255) / 256, 256, 0, stream_>>>(
            mask_e, reinterpret_cast<float*>(ds_cur_.dev_ptr) + D, B - 1, D);

        // 2. Run 3 non-causal block-8 attention + SwiGLU layers on GPU (concatenated QKV & GU + fused Norm+RoPE + ZERO res copies!)
        float* cur = reinterpret_cast<float*>(ds_cur_.dev_ptr);
        float* res = reinterpret_cast<float*>(ds_res_.dev_ptr);
        float* h   = reinterpret_cast<float*>(ds_h_.dev_ptr);
        float* q   = reinterpret_cast<float*>(ds_q_.dev_ptr);
        float* kd  = reinterpret_cast<float*>(ds_k_.dev_ptr);
        float* vd  = reinterpret_cast<float*>(ds_v_.dev_ptr);
        float* ao  = reinterpret_cast<float*>(ds_ao_.dev_ptr);
        float* mg  = reinterpret_cast<float*>(ds_mg_.dev_ptr);
        float* mu  = reinterpret_cast<float*>(ds_mu_.dev_ptr);
        float* qkv_cat = reinterpret_cast<float*>(ds_qkv_.dev_ptr);
        float* gu_cat  = reinterpret_cast<float*>(ds_gu_.dev_ptr);

        for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
            const std::string p = "layers." + std::to_string(il);
            k_rms_norm_rows<<<B, 256, 0, stream_>>>(cur, ds_f32(p + ".input_layernorm.weight"), h, B, D, dspark_cfg_.rms_eps);

            if (dspark_qkv_[il].dev_ptr != nullptr && hd <= 128) {
                launch_bf16_opt(reinterpret_cast<const uint16_t*>(dspark_qkv_[il].dev_ptr), h, nullptr, qkv_cat, B, q_dim + 2 * kv_dim, D);
                k_dspark_split_qkv_norm_rope<<<dim3(H + 2 * KV, B), 128, 0, stream_>>>(
                    qkv_cat, ds_f32(p + ".self_attn.q_norm.weight"), ds_f32(p + ".self_attn.k_norm.weight"),
                    d_toks, q, kd, vd, B, H, KV, hd, dspark_cfg_.rms_eps, dspark_cfg_.rope_theta);
            } else {
                launch_bf16_opt(ds_bf16(p + ".self_attn.q_proj.weight"), h, nullptr, q,  B, q_dim,  D);
                launch_bf16_opt(ds_bf16(p + ".self_attn.k_proj.weight"), h, nullptr, kd, B, kv_dim, D);
                launch_bf16_opt(ds_bf16(p + ".self_attn.v_proj.weight"), h, nullptr, vd, B, kv_dim, D);
                k_rms_norm_rows<<<B * H, 256, 0, stream_>>>(q, ds_f32(p + ".self_attn.q_norm.weight"), q, B * H, hd, dspark_cfg_.rms_eps);
                k_rms_norm_rows<<<B * KV, 256, 0, stream_>>>(kd, ds_f32(p + ".self_attn.k_norm.weight"), kd, B * KV, hd, dspark_cfg_.rms_eps);
                k_half_rope<<<dim3(H, B), hd / 2, 0, stream_>>>(q, nullptr, anchor_pos, B, H, hd, dspark_cfg_.rope_theta);
                k_half_rope<<<dim3(KV, B), hd / 2, 0, stream_>>>(kd, nullptr, anchor_pos, B, KV, hd, dspark_cfg_.rope_theta);
            }

            const int swa_w = dspark_cfg_.is_swa[il] ? dspark_cfg_.swa_win : 0;
            k_dspark_block_attn_dyn<<<dim3((H + 3) / 4, B), 128, 0, stream_>>>(
                q, reinterpret_cast<const uint16_t*>(sl.dspark_k[il].dev_ptr),
                reinterpret_cast<const uint16_t*>(sl.dspark_v[il].dev_ptr),
                kd, vd, d_toks, ao, B, H, KV, swa_w);

            launch_bf16_opt(ds_bf16(p + ".self_attn.o_proj.weight"), ao, nullptr, h, B, D, q_dim);
            k_vec_add<<<(B * D + 255) / 256, 256, 0, stream_>>>(cur, h, cur, B * D);

            k_rms_norm_rows<<<B, 256, 0, stream_>>>(cur, ds_f32(p + ".post_attention_layernorm.weight"), h, B, D, dspark_cfg_.rms_eps);
            if (dspark_gu_[il].dev_ptr != nullptr) {
                launch_bf16_opt(reinterpret_cast<const uint16_t*>(dspark_gu_[il].dev_ptr), h, nullptr, gu_cat, B, 2 * inter, D);
                k_swiglu_split_f32<<<(B * inter + 255) / 256, 256, 0, stream_>>>(gu_cat, mg, B, inter);
            } else {
                launch_bf16_opt(ds_bf16(p + ".mlp.gate_proj.weight"), h, nullptr, mg, B, inter, D);
                launch_bf16_opt(ds_bf16(p + ".mlp.up_proj.weight"),   h, nullptr, mu, B, inter, D);
                k_swiglu_f32<<<(B * inter + 255) / 256, 256, 0, stream_>>>(mg, mu, mg, B * inter);
            }
            launch_bf16_opt(ds_bf16(p + ".mlp.down_proj.weight"), mg, nullptr, h, B, D, inter);
            k_vec_add<<<(B * D + 255) / 256, 256, 0, stream_>>>(cur, h, cur, B * D);
        }

        // 3. Final norm + dynamic f_rnn load + Single-Pass Base Unembed Top-512 Screen + Recurrent Markov Head!
        k_rms_norm_rows<<<B, 256, 0, stream_>>>(cur, ds_f32("norm.weight"), cur, B, D, dspark_cfg_.rms_eps);
        k_dspark_load_frnn_zero<<<(std::max(D, rank) + 255) / 256, 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(sl.dspark_frnn.dev_ptr), d_toks,
            res, reinterpret_cast<float*>(d_dspark_state_.dev_ptr), D, rank);
        if (ds_prof) (void)hipEventRecord(devt[1], stream_);

        const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
        const int V = c_.vocab_unpadded;
        constexpr int kScreenBlks = 256;
        constexpr int kNumCand = kScreenBlks * 2;
        constexpr int kCandArgBlks = (kNumCand + 7) / 8;

        // Read unembed[V, D] ONCE across all n_draft steps (2 WG/CU union LDS!)
        k5_dspark_base_top2_screen<<<kScreenBlks, 256, 0, stream_>>>(
            unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
            cur + D,
            reinterpret_cast<float*>(d_dspark_cand_v_.dev_ptr),
            reinterpret_cast<int32_t*>(d_dspark_cand_i_.dev_ptr),
            n_draft, D, V);
        if (ds_prof) (void)hipEventRecord(devt[2], stream_);

        float* st_a = reinterpret_cast<float*>(d_dspark_state_.dev_ptr);
        float* st_b = reinterpret_cast<float*>(d_dspark_state2_.dev_ptr);
        float* d_lat = reinterpret_cast<float*>(d_dspark_latent_.dev_ptr);
        float* d_corr = reinterpret_cast<float*>(d_dspark_corr_.dev_ptr);
        for (int step = 1; step <= n_draft; ++step) {
            float* st_in  = (step & 1) ? st_a : st_b;
            float* st_out = (step & 1) ? st_b : st_a;
            k5_dspark_markov_proj_bf16<<<(rank + 7) / 8, 256, 0, stream_>>>(
                d_toks + step,
                st_in, st_out, d_lat,
                cur + static_cast<size_t>(step) * D,
                res,
                ds_f32("markov_head.markov_w1.weight"),
                ds_bf16("markov_head.rnn_proj.weight"),
                ds_f32("markov_head.rnn_proj.bias"),
                D, rank);
            k5_dspark_markov_corr_bf16<<<(D + 7) / 8, 256, 0, stream_>>>(
                d_lat,
                ds_bf16("markov_head.hidden_out.weight"),
                ds_f32("markov_head.hidden_out.bias"),
                d_corr, D, rank);
            k5_dspark_cand_argmax_stage1<<<kCandArgBlks, 256, 0, stream_>>>(
                unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                reinterpret_cast<const float*>(d_dspark_cand_v_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                reinterpret_cast<const int32_t*>(d_dspark_cand_i_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                d_corr,
                reinterpret_cast<float*>(d_dspark_blk_v_.dev_ptr),
                reinterpret_cast<int32_t*>(d_dspark_blk_i_.dev_ptr),
                kNumCand, D, V);
            k5_dspark_argmax_stage2<<<1, 256, 0, stream_>>>(
                reinterpret_cast<const float*>(d_dspark_blk_v_.dev_ptr),
                reinterpret_cast<const int32_t*>(d_dspark_blk_i_.dev_ptr),
                kCandArgBlks, d_toks + step + 1);
        }
        if (ds_prof) (void)hipEventRecord(devt[3], stream_);

        if (use_ds_graph) {
            hipGraph_t g = nullptr;
            if (!hip_ok(hipStreamEndCapture(stream_, &g), "dspark capture end", err)) return 0;
            hipGraphExec_t& g_exec = graph_dspark_exec_[n_draft];
            hipError_t ie = hipGraphInstantiate(&g_exec, g, nullptr, nullptr, 0);
            (void)hipGraphDestroy(g);
            if (!hip_ok(ie, "dspark graph instantiate", err)) return 0;
            ds_graph_slot_[n_draft] = slot;
            ds_graph_gen_[n_draft] = dspark_ptr_gen_;
            if (!hip_ok(hipGraphLaunch(g_exec, stream_), "dspark graph launch(first)", err)) return 0;
        }

        // Single tiny <=28-byte D2H copy for all drafted tokens!
        if (!hip_ok(hipMemcpyAsync(out_ids, d_toks + 2, static_cast<size_t>(n_draft) * sizeof(int32_t),
                                   hipMemcpyDeviceToHost, stream_), "dspark D2H", err)) return 0;
        if (!hip_ok(hipStreamSynchronize(stream_), "dspark sync", err)) return 0;
        if (ds_prof) {
            float m0 = 0, m1 = 0, m2 = 0, mt = 0;
            (void)hipEventElapsedTime(&m0, devt[0], devt[1]);
            (void)hipEventElapsedTime(&m1, devt[1], devt[2]);
            (void)hipEventElapsedTime(&m2, devt[2], devt[3]);
            (void)hipEventElapsedTime(&mt, devt[0], devt[3]);
            std::fprintf(stderr, "[DSPARK-PROF] K=%d pos=%d tot=%.2fms | 3L=%.2f screen=%.2f markov=%.2f\n",
                         n_draft, anchor_pos, mt, m0, m1, m2);
            for (int i = 0; i < 4; ++i) (void)hipEventDestroy(devt[i]);
        }
        return n_draft;
    }

    // =================================================================================================
    // R9700 FAST v2 Launch Helpers: Outlier-Protected Q8_g32 Trunk, Q4_g32 Screen+Rescore Head,
    // and Zero-Logits-D2H On-GPU DFlash 2 Tree/Chain Speculative Step!
    // =================================================================================================
    static uint64_t r9700_attn_tier(int max_pos) noexcept {
        if (max_pos < 2048) return 0ULL;
        if (max_pos < 8192) return 1ULL;
        if (max_pos < 16384) return 2ULL;
        return 3ULL;
    }

    uint64_t r9700_scratch_gen_mix() const noexcept {
        return r9700_ ? (r9700_->scratch_gen * 0x9e3779b97f4a7c15ULL) : 0ULL;
    }

    static int r9700_pick_gqa_splits(int B, int max_pos, bool is_swa, int swa_win) noexcept {
        if (B > 256) return 1;
        const int eff_keys = is_swa ? std::min(max_pos + 1, swa_win) : (max_pos + 1);
        if (B >= 64 && eff_keys <= 1024) return 1;
        if (B > 16) return (eff_keys <= 2048) ? 2 : 4;
        if (is_swa || max_pos < 2048) return (B <= 2) ? 8 : ((B <= 8) ? 4 : 2);
        if (max_pos < 8192) return (B <= 4) ? 16 : 8;
        if (max_pos < 16384) return (B <= 8) ? 16 : 8;
        return (B <= 8) ? 32 : 16;
    }

    void prewarm_r9700_slot0_graphs(int max_ctx) {
        if (!r9700_v2() || max_slots_ != 1 || r9700_->graphs_prewarmed) return;
        r9700_->graphs_prewarmed = true;
        if (!r9700::detail::parse_env_truthy("STRATA_INK_R9700_PREWARM", true)) return;
        const int hp = std::getenv("STRATA_HIP_PROF") ? std::atoi(std::getenv("STRATA_HIP_PROF")) : 0;
        const int tp = std::getenv("STRATA_HIP_TREE_PROF") ? std::atoi(std::getenv("STRATA_HIP_TREE_PROF")) : 0;
        const int dp = std::getenv("STRATA_INK_DFLASH2_PROF") ? std::atoi(std::getenv("STRATA_INK_DFLASH2_PROF")) : 0;
        if (hp >= 2 || tp >= 2 || dp >= 2) return;
        for (bool ok_l : layer_all_gpu_) if (!ok_l) return;

        std::string werr;
        const int pre_B = std::min(max_ctx, std::max(512, guard_.max_prefill_chunk));
        if (!ensure_batch_scratch(pre_B, werr)) return;
        (void)r9700_->ensure_q8_act(std::min(max_ctx, 16384));
        if (r9700_->cfg.gqa4_attn || r9700_->cfg.fused_rel_attn) (void)r9700_->ensure_r_clip(pre_B, c_.n_head);
        if (r9700_->cfg.gqa4_attn) (void)r9700_->ensure_gqa_part(256, c_.n_head);
        (void)r9700_->ensure_scr_cand(64);
        (void)r9700_->ensure_cand_cap(64);

        const size_t kv_headroom = (768ULL << 20);
        for (auto& p : swa_pools_)  if (!p.ensure_page(0, 0, stream_, werr, kv_headroom)) return;
        for (auto& p : glob_pools_) if (!p.ensure_page(0, 0, stream_, werr, kv_headroom)) return;
        for (auto& p : swa_pools_)  if (!p.sync_pt(stream_, werr)) return;
        for (auto& p : glob_pools_) if (!p.sync_pt(stream_, werr)) return;

        // 1. Pre-warm B=1 plain decode graph (exact CandRows path used by run_serve_loop!)
        StepBatch wb;
        wb.n_tokens = 1;
        wb.slot_ids = {0};
        wb.token_ids = {1};
        wb.pos = {0};
        wb.img_embed_idx = {-1};
        wb.want_logits = {1};
        CandRows wc;
        for (int pass = 0; pass < 2; ++pass) {
            slots_[0].seq_len = 0;
            if (!forward_batch_chunk(wb, nullptr, nullptr, werr, &wc, nullptr)) break;
        }

        // 2. Pre-warm DFlash 2 g_draft + M=2..8 greedy tree-verify graphs before READY!
        if (has_df2_ && df2_ && r9700_->cfg.spec_opt && ensure_tree_scratch(werr)) {
            if (df2_->ensure_slot(0)) {
                df2_->reset_slot(0, 1);
                int32_t dids[7]{};
                float dconf[7]{};
                for (int pass = 0; pass < 2; ++pass) {
                    (void)df2_->draft(0, 1, 1, dids, dconf, werr);
                }
                df2_->n_drafts_run = 0;
                df2_->prof_draft_ms = 0.0;
                for (double& v : df2_->pst) v = 0.0;
            }
            auto& sl = slots_[0];
            if (!sl.sconv_snap_k.dev_ptr) {
                const int trunk_kvd = c_.n_kv * c_.head_dim;
                const size_t kv_one = 3u * trunk_kvd * sizeof(uint16_t);
                const size_t h_one  = 3u * c_.hidden * sizeof(uint16_t);
                const size_t kv_rec = 8u * trunk_kvd * sizeof(uint16_t);
                const size_t h_rec  = 8u * c_.hidden * sizeof(uint16_t);
                (void)alloc_gpu_buffer(sl.sconv_snap_k, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma);
                (void)alloc_gpu_buffer(sl.sconv_snap_v, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma);
                (void)alloc_gpu_buffer(sl.sconv_snap_attn, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma);
                (void)alloc_gpu_buffer(sl.sconv_snap_mlp, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma);
                (void)alloc_gpu_buffer(sl.sconv_rec_k, static_cast<size_t>(c_.n_visits) * kv_rec, mem_info_.is_uma);
                (void)alloc_gpu_buffer(sl.sconv_rec_v, static_cast<size_t>(c_.n_visits) * kv_rec, mem_info_.is_uma);
                (void)alloc_gpu_buffer(sl.sconv_rec_attn, static_cast<size_t>(c_.n_visits) * h_rec, mem_info_.is_uma);
                (void)alloc_gpu_buffer(sl.sconv_rec_mlp, static_cast<size_t>(c_.n_visits) * h_rec, mem_info_.is_uma);
            }
            sl.seq_len = 1;
            uint64_t kv_gen_sum = ((1ULL + dspark_ptr_gen_) ^ (r9700_attn_tier(1) << 58)) ^ r9700_scratch_gen_mix();
            for (const auto& p : swa_pools_)  kv_gen_sum += p.pool_gen;
            for (const auto& p : glob_pools_) kv_gen_sum += p.pool_gen;
            std::vector<KvVisitDesc> h_descs(c_.n_visits);
            for (int v = 0; v < c_.n_visits; ++v) {
                const int ip = (v < c_.core_start) ? v
                    : ((v < c_.core_start + c_.num_passes * (c_.core_end - c_.core_start))
                        ? (c_.core_start + (v - c_.core_start) % (c_.core_end - c_.core_start))
                        : (c_.core_end + (v - c_.core_start - c_.num_passes * (c_.core_end - c_.core_start))));
                const bool is_swa = c_.is_swa[ip] != 0;
                const VisitKvPool& kvp = is_swa ? swa_pools_[c_.visit_kv_slot[v]] : glob_pools_[c_.visit_kv_slot[v]];
                h_descs[v] = {
                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                    reinterpret_cast<float*>(kvp.k_scales.dev_ptr),
                    reinterpret_cast<float*>(kvp.v_scales.dev_ptr),
                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr),
                    kvp.max_pages_per_slot,
                    is_swa ? swa_ring_ : 0
                };
            }
            (void)hipMemcpyAsync(d_tree_kv_descs_.dev_ptr, h_descs.data(),
                                 h_descs.size() * sizeof(KvVisitDesc), hipMemcpyHostToDevice, stream_);
            tree_kv_desc_gen_ = kv_gen_sum;

            TreeMetaDev h_tm{};
            h_tm.base_pos = 1;
            h_tm.slot = 0;
            int32_t h_sids[kTreeMaxM]{}, h_pos[kTreeMaxM]{}, h_tok[kTreeMaxM]{}, h_img[kTreeMaxM]{};
            for (int m = 0; m < 8; ++m) {
                h_tm.anc1[m] = m - 1;
                h_tm.anc2[m] = m - 2;
                h_tm.anc3[m] = m - 3;
                h_tm.mask[m] = (2u << m) - 1u;
                h_sids[m] = 0;
                h_pos[m] = 1 + m;
                h_tok[m] = 1;
                h_img[m] = -1;
            }
            (void)hipMemcpyAsync(d_tree_meta_.dev_ptr, &h_tm, sizeof(TreeMetaDev), hipMemcpyHostToDevice, stream_);
            (void)hipMemcpyAsync(sc_slot_ids_.dev_ptr, h_sids, 8 * 4, hipMemcpyHostToDevice, stream_);
            (void)hipMemcpyAsync(sc_pos_.dev_ptr, h_pos, 8 * 4, hipMemcpyHostToDevice, stream_);
            (void)hipMemcpyAsync(sc_tok_ids_.dev_ptr, h_tok, 8 * 4, hipMemcpyHostToDevice, stream_);
            (void)hipMemcpyAsync(sc_img_idx_.dev_ptr, h_img, 8 * 4, hipMemcpyHostToDevice, stream_);
            for (int M = 2; M <= 8; ++M) {
                r9700_->tgraph_seen_gen[0][M] = kv_gen_sum;
                r9700_->tgraph_seen_slot[0][M] = 0;
                r9700_->tgraph_seen_cnt[0][M] = 999;
                if (!forward_tree_verify(M, 0, kv_gen_sum, werr, false)) break;
            }
        }

        // 3. Scrub page 0 and reset slot 0 to 100% clean initial state before READY!
        auto zero_page0 = [&](VisitKvPool& p) {
            if (p.h_pt.empty() || p.h_pt[0] < 0) return;
            const int32_t ph = p.h_pt[0];
            const size_t pb = static_cast<size_t>(kKvPageTokens) * p.kv_dim * (p.is_fp8 ? 1u : 2u);
            (void)hipMemsetAsync(static_cast<uint8_t*>(p.k_pool.dev_ptr) + ph * pb, 0, pb, stream_);
            (void)hipMemsetAsync(static_cast<uint8_t*>(p.v_pool.dev_ptr) + ph * pb, 0, pb, stream_);
            if (p.is_fp8) {
                const size_t sb = static_cast<size_t>(kKvPageTokens) * sizeof(float);
                (void)hipMemsetAsync(static_cast<uint8_t*>(p.k_scales.dev_ptr) + ph * sb, 0, sb, stream_);
                (void)hipMemsetAsync(static_cast<uint8_t*>(p.v_scales.dev_ptr) + ph * sb, 0, sb, stream_);
            }
        };
        for (auto& p : swa_pools_)  zero_page0(p);
        for (auto& p : glob_pools_) zero_page0(p);
        reset_slot(0);
        (void)hipStreamSynchronize(stream_);
    }

    bool r9700_prepare_fast_scratch(int B_act, int n_scr_rows, bool need_gqa_part, bool need_cand_cap, std::string& err) {
        const bool ok = r9700_prepare_fast_scratch_impl(B_act, n_scr_rows, need_gqa_part, need_cand_cap, err);
        if (!ok) scratch_oom_ = true;
        return ok;
    }

    bool r9700_prepare_fast_scratch_impl(int B_act, int n_scr_rows, bool need_gqa_part, bool need_cand_cap, std::string& err) {
        if (!r9700_v2()) return true;
        const bool need_q8 = (r9700_->q8_trunk_ready || r9700_->cfg.kcoal_moe || r9700_->screen_q4_full_vocab > 0);
        const size_t need_rclip = static_cast<size_t>(B_act) * c_.n_head * 16u * sizeof(half_t);
        if (need_q8 && B_act > r9700_->q8_act_cap) invalidate_graph();
        if (need_gqa_part && ((B_act <= 256 && B_act > r9700_->gqa_part_cap) || r9700_->d_r_clip_f16.bytes < need_rclip)) invalidate_graph();
        if (n_scr_rows > r9700_->scr_cand_cap) invalidate_graph();
        if (need_cand_cap && n_scr_rows > r9700_->cand_cap) invalidate_graph();
        if (need_q8 && !r9700_->ensure_q8_act(B_act)) { err = "[ink-hip] r9700 q8_act alloc failed"; return false; }
        if (need_gqa_part) {
            if (B_act <= 256) {
                if (!r9700_->ensure_gqa_part(B_act, c_.n_head)) { err = "[ink-hip] r9700 gqa_part alloc failed"; return false; }
            } else {
                if (!r9700_->ensure_r_clip(B_act, c_.n_head)) { err = "[ink-hip] r9700 r_clip alloc failed"; return false; }
            }
        }
        if (n_scr_rows > 0 && r9700_->screen_q4_full_vocab > 0 && !r9700_->ensure_scr_cand(n_scr_rows)) {
            err = "[ink-hip] r9700 scr_cand alloc failed"; return false;
        }
        if (need_cand_cap && !r9700_->ensure_cand_cap(n_scr_rows)) { err = "[ink-hip] r9700 cand_cap alloc failed"; return false; }
        return true;
    }

    void launch_r9700_q8_qkvrg(
        int ip, const std::string& p, int B, bool three_in, bool is_swa,
        const float* q_in, const float* k_in, const float* v_in,
        float* q, float* r_raw, float* gatea, float* k_raw, float* v_raw,
        float* sinks, float* k_dyn, float* v_dyn,
        bool& sink_done, bool& kvdyn_done, bool already_quant = false) {
        const auto& qm = r9700_->q8_qkvrg[ip];
        const int D = c_.hidden;
        const int q_dim = c_.n_head * c_.head_dim;
        const int r_dim = c_.n_head * c_.d_rel;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const int qrg_n = 2 * q_dim + r_dim;
        const int tot_n = qrg_n + 2 * kv_dim;
        int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
        float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
        float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
        const int8_t* wq8 = reinterpret_cast<const int8_t*>(qm.d_q8.dev_ptr);
        const half_t* wsc = reinterpret_cast<const half_t*>(qm.d_sc.dev_ptr);
        const float*  wpin = reinterpret_cast<const float*>(qm.d_pin.dev_ptr);

        if (!already_quant) {
            r9700::k_r9700_quant_act_q8_pin<<<dim3(((D >> 5) + 7) / 8, B, three_in ? 3 : 1), 256, 0, stream_>>>(
                q_in, three_in ? k_in : nullptr, three_in ? v_in : nullptr, xq, xs, xp, B, D, qm.pin_col);
        }

        if (B <= 16) {
            const bool sink_f32 = (trunk_bf16_.count(p + ".attn.attn_sink_proj.weight") == 0);
            const bool kvdyn_f32 = (!is_swa &&
                                    trunk_bf16_.count(p + ".attn.k_sconv.weight_proj") == 0 &&
                                    trunk_bf16_.count(p + ".attn.v_sconv.weight_proj") == 0);
            const int ns = sink_f32 ? c_.n_head : 0;
            const int ndyn = kvdyn_f32 ? (c_.n_kv * 4) : 0;
            const float* w_sink = sink_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr;
            const float* w_kd   = kvdyn_f32 ? f32_ptr(p + ".attn.k_sconv.weight_proj") : nullptr;
            const float* w_vd   = kvdyn_f32 ? f32_ptr(p + ".attn.v_sconv.weight_proj") : nullptr;
            const int aux_blks  = (ns + 2 * ndyn + 7) / 8;
            const bool use_sf4  = (r9700_->sf4_trunk_ready && ip < static_cast<int>(r9700_->sf4_qkvrg.size()) && r9700_->sf4_qkvrg[ip].ready);
            const bool use_q4gv = (!use_sf4 && r9700_->q4_gvwo_ready && ip < static_cast<int>(r9700_->q4_gv.size()) && r9700_->q4_gv[ip].ready);
            const bool use_q4ga = (!use_sf4 && !use_q4gv && !r9700_->q6_trunk_ready && r9700_->q4_gatea_ready && ip < static_cast<int>(r9700_->q4_gatea.size()) && r9700_->q4_gatea[ip].ready);
            const bool use_q5   = (!use_sf4 && !use_q4gv && !use_q4ga && B <= 4 && r9700_->q5_trunk_ready && ip < static_cast<int>(r9700_->q5_qkvrg.size()) && r9700_->q5_qkvrg[ip].ready);
            const bool use_q6   = (!use_sf4 && !use_q4gv && !use_q4ga && !use_q5 && B <= 6 && r9700_->q6_trunk_ready && ip < static_cast<int>(r9700_->q6_qkvrg.size()) && r9700_->q6_qkvrg[ip].ready);
            const bool use_wm16 = (!use_sf4 && !use_q4gv && !use_q4ga && !use_q5 && !use_q6 && B >= 5 && ((D & 63) == 0) && (!three_in || (((qrg_n & 31) == 0) && ((kv_dim & 31) == 0))));
            const bool nt_tr    = (r9700_->cfg.mall_pin && B <= 4);
            if (use_wm16) {
                const int gx16 = ((tot_n + 31) / 32) + ((ns + 2 * ndyn + 1) / 2);
                const int gy16 = (B + 15) / 16;
                if (three_in) {
                    r9700::k_r9700_q8pin_wmma_16x32<true, true, false><<<dim3(gx16, gy16), 64, 0, stream_>>>(
                        wq8, wsc, wpin, xq, xs, xp, q_in, k_in, v_in, w_sink, w_kd, w_vd,
                        nullptr, q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, B, tot_n, D, q_dim, r_dim, kv_dim, ns, ndyn);
                } else {
                    r9700::k_r9700_q8pin_wmma_16x32<true, false, false><<<dim3(gx16, gy16), 64, 0, stream_>>>(
                        wq8, wsc, wpin, xq, xs, xp, q_in, nullptr, nullptr, w_sink, w_kd, w_vd,
                        nullptr, q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, B, tot_n, D, q_dim, r_dim, kv_dim, ns, ndyn);
                }
            } else if (use_sf4) {
                const auto& sm = r9700_->sf4_qkvrg[ip];
                const uint8_t* wp  = sm.d_p.dev_ptr;
                const uint8_t* ws  = sm.d_s.dev_ptr;
                const float*   wo5 = reinterpret_cast<const float*>(sm.d_outer.dev_ptr);
                const float*   spn = reinterpret_cast<const float*>(sm.d_pin.dev_ptr);
                const int gx = ((tot_n + 31) / 32) + aux_blks;
                if (three_in) {
                    if (B == 1) {
                        r9700::k_r9700_sf4pin_gemv_qkvrg<1, true><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wp, ws, wo5, spn, xq, xs, xp, q_in, k_in, v_in, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B <= 4) {
                        r9700::k_r9700_sf4pin_gemv_qkvrg<4, true><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wp, ws, wo5, spn, xq, xs, xp, q_in, k_in, v_in, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else {
                        r9700::k_r9700_sf4pin_gemv_qkvrg<8, true><<<dim3(gx, (B + 7) / 8), 256, 0, stream_>>>(
                            wp, ws, wo5, spn, xq, xs, xp, q_in, k_in, v_in, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    }
                } else {
                    if (B == 1) {
                        r9700::k_r9700_sf4pin_gemv_qkvrg<1, false><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wp, ws, wo5, spn, xq, xs, xp, q_in, nullptr, nullptr, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B <= 4) {
                        r9700::k_r9700_sf4pin_gemv_qkvrg<4, false><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wp, ws, wo5, spn, xq, xs, xp, q_in, nullptr, nullptr, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else {
                        r9700::k_r9700_sf4pin_gemv_qkvrg<8, false><<<dim3(gx, (B + 7) / 8), 256, 0, stream_>>>(
                            wp, ws, wo5, spn, xq, xs, xp, q_in, nullptr, nullptr, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    }
                }
            } else if (use_q4gv) {
                const auto& fm = r9700_->q4_gv[ip];
                const uint8_t* wq4  = fm.d_q4.dev_ptr;
                const half_t*  wfsc = reinterpret_cast<const half_t*>(fm.d_sc.dev_ptr);
                const float*   wfpn = reinterpret_cast<const float*>(fm.d_pin.dev_ptr);
                const int gx = ((q_dim + r_dim + 15) / 16) + ((kv_dim + 15) / 16) +
                               ((q_dim + 31) / 32) + ((kv_dim + 31) / 32) + aux_blks;
                if (three_in) {
                    if (B == 1) {
                        r9700::k_r9700_q8q4pin_gemv_qkvrg<1, true><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, k_in, v_in, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B <= 4) {
                        r9700::k_r9700_q8q4pin_gemv_qkvrg<4, true><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, k_in, v_in, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else {
                        r9700::k_r9700_q8q4pin_gemv_qkvrg<8, true><<<dim3(gx, (B + 7) / 8), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, k_in, v_in, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    }
                } else {
                    if (B == 1) {
                        r9700::k_r9700_q8q4pin_gemv_qkvrg<1, false><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, nullptr, nullptr, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B <= 4) {
                        r9700::k_r9700_q8q4pin_gemv_qkvrg<4, false><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, nullptr, nullptr, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else {
                        r9700::k_r9700_q8q4pin_gemv_qkvrg<8, false><<<dim3(gx, (B + 7) / 8), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, nullptr, nullptr, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    }
                }
            } else if (use_q4ga) {
                const auto& fm = r9700_->q4_gatea[ip];
                const uint8_t* wq4  = fm.d_q4.dev_ptr;
                const half_t*  wfsc = reinterpret_cast<const half_t*>(fm.d_sc.dev_ptr);
                const float*   wfpn = reinterpret_cast<const float*>(fm.d_pin.dev_ptr);
                const int gx = ((q_dim + r_dim + 15) / 16) + 2 * ((kv_dim + 15) / 16) + ((q_dim + 31) / 32) + aux_blks;
                if (three_in) {
                    if (B == 1) {
                        r9700::k_r9700_q8q4g_gemv_qkvrg<1, true><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, k_in, v_in, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B <= 4) {
                        r9700::k_r9700_q8q4g_gemv_qkvrg<4, true><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, k_in, v_in, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else {
                        r9700::k_r9700_q8q4g_gemv_qkvrg<8, true><<<dim3(gx, (B + 7) / 8), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, k_in, v_in, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    }
                } else {
                    if (B == 1) {
                        r9700::k_r9700_q8q4g_gemv_qkvrg<1, false><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, nullptr, nullptr, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B <= 4) {
                        r9700::k_r9700_q8q4g_gemv_qkvrg<4, false><<<dim3(gx, 1), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, nullptr, nullptr, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else {
                        r9700::k_r9700_q8q4g_gemv_qkvrg<8, false><<<dim3(gx, (B + 7) / 8), 256, 0, stream_>>>(
                            wq8, wsc, wpin, wq4, wfsc, wfpn, xq, xs, xp, q_in, nullptr, nullptr, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    }
                }
            } else if (use_q5) {
                const auto& q5 = r9700_->q5_qkvrg[ip];
                const uint8_t* wlo = q5.d_lo.dev_ptr;
                const uint8_t* whi = q5.d_hi.dev_ptr;
                const half_t*  w5s = reinterpret_cast<const half_t*>(q5.d_sc.dev_ptr);
                const float*   w5p = reinterpret_cast<const float*>(q5.d_pin.dev_ptr);
                const int gx5 = ((tot_n + 7) / 8) + ((ns + 2 * ndyn + 1) / 2);
                auto run_q5 = [&](auto ti_tag, auto nt_tag) {
                    constexpr bool TI = decltype(ti_tag)::value;
                    constexpr bool NT = decltype(nt_tag)::value;
                    const float* ki = TI ? k_in : nullptr;
                    const float* vi = TI ? v_in : nullptr;
                    if (B == 1) {
                        r9700::k_r9700_q5pin_gemv_qkvrg<1, TI, NT><<<dim3(gx5, 1), 64, 0, stream_>>>(
                            wlo, whi, w5s, w5p, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B == 2) {
                        r9700::k_r9700_q5pin_gemv_qkvrg<2, TI, NT><<<dim3(gx5, 1), 64, 0, stream_>>>(
                            wlo, whi, w5s, w5p, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else {
                        r9700::k_r9700_q5pin_gemv_qkvrg<4, TI, NT><<<dim3(gx5, 1), 64, 0, stream_>>>(
                            wlo, whi, w5s, w5p, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    }
                };
                if (three_in) {
                    if (nt_tr) run_q5(std::true_type{}, std::true_type{});
                    else       run_q5(std::true_type{}, std::false_type{});
                } else {
                    if (nt_tr) run_q5(std::false_type{}, std::true_type{});
                    else       run_q5(std::false_type{}, std::false_type{});
                }
            } else if (use_q6) {
                const auto& q6 = r9700_->q6_qkvrg[ip];
                const uint8_t* wlo = q6.d_lo.dev_ptr;
                const uint8_t* whi = q6.d_hi.dev_ptr;
                const half_t*  w6s = reinterpret_cast<const half_t*>(q6.d_sc.dev_ptr);
                const float*   w6p = reinterpret_cast<const float*>(q6.d_pin.dev_ptr);
                const int gx6 = ((tot_n + 7) / 8) + ((ns + 2 * ndyn + 1) / 2);
                const bool ga_q4_il = (r9700_->q4_gatea_ready && ip != 5 && ip != 11 && ip != 17 && ip != 23);
                auto run_q6 = [&](auto ti_tag, auto nt_tag, auto ga_tag) {
                    constexpr bool TI = decltype(ti_tag)::value;
                    constexpr bool NT = decltype(nt_tag)::value;
                    constexpr bool GA = decltype(ga_tag)::value;
                    const float* ki = TI ? k_in : nullptr;
                    const float* vi = TI ? v_in : nullptr;
                    if (B == 1) {
                        r9700::k_r9700_q6pin_gemv_qkvrg<1, TI, NT, GA><<<dim3(gx6, 1), 64, 0, stream_>>>(
                            wlo, whi, w6s, w6p, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B == 2) {
                        r9700::k_r9700_q6pin_gemv_qkvrg<2, TI, NT, GA><<<dim3(gx6, 1), 64, 0, stream_>>>(
                            wlo, whi, w6s, w6p, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B == 3) {
                        r9700::k_r9700_q6pin_gemv_qkvrg<3, TI, NT, GA><<<dim3(gx6, 1), 64, 0, stream_>>>(
                            wlo, whi, w6s, w6p, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B <= 4) {
                        r9700::k_r9700_q6pin_gemv_qkvrg<4, TI, NT, GA><<<dim3(gx6, 1), 64, 0, stream_>>>(
                            wlo, whi, w6s, w6p, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B <= 6) {
                        r9700::k_r9700_q6pin_gemv_qkvrg<6, TI, false, GA><<<dim3(gx6, 1), 64, 0, stream_>>>(
                            wlo, whi, w6s, w6p, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else {
                        r9700::k_r9700_q6pin_gemv_qkvrg<8, TI, false, GA><<<dim3(gx6, (B + 7) / 8), 64, 0, stream_>>>(
                            wlo, whi, w6s, w6p, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    }
                };
                auto disp_ga = [&](auto ti_tag, auto nt_tag) {
                    if (ga_q4_il) run_q6(ti_tag, nt_tag, std::true_type{});
                    else          run_q6(ti_tag, nt_tag, std::false_type{});
                };
                if (three_in) {
                    if (nt_tr) disp_ga(std::true_type{}, std::true_type{});
                    else       disp_ga(std::true_type{}, std::false_type{});
                } else {
                    if (nt_tr) disp_ga(std::false_type{}, std::true_type{});
                    else       disp_ga(std::false_type{}, std::false_type{});
                }
            } else {
                const int gx = ((tot_n + 7) / 8) + ((ns + 2 * ndyn + 3) / 4);
                auto run_q8 = [&](auto ti_tag, auto nt_tag) {
                    constexpr bool TI = decltype(ti_tag)::value;
                    constexpr bool NT = decltype(nt_tag)::value;
                    const float* ki = TI ? k_in : nullptr;
                    const float* vi = TI ? v_in : nullptr;
                    if (B == 1) {
                        r9700::k_r9700_q8pin_gemv_qkvrg<1, TI, NT><<<dim3(gx, 1), 128, 0, stream_>>>(
                            wq8, wsc, wpin, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B == 2) {
                        r9700::k_r9700_q8pin_gemv_qkvrg<2, TI, NT><<<dim3(gx, 1), 128, 0, stream_>>>(
                            wq8, wsc, wpin, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B == 3) {
                        r9700::k_r9700_q8pin_gemv_qkvrg<3, TI, NT><<<dim3(gx, 1), 128, 0, stream_>>>(
                            wq8, wsc, wpin, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else if (B <= 4) {
                        r9700::k_r9700_q8pin_gemv_qkvrg<4, TI, NT><<<dim3(gx, 1), 128, 0, stream_>>>(
                            wq8, wsc, wpin, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    } else {
                        r9700::k_r9700_q8pin_gemv_qkvrg<8, TI, false><<<dim3(gx, (B + 7) / 8), 128, 0, stream_>>>(
                            wq8, wsc, wpin, xq, xs, xp, q_in, ki, vi, w_sink, w_kd, w_vd,
                            q, r_raw, gatea, k_raw, v_raw, sink_f32 ? sinks : nullptr, kvdyn_f32 ? k_dyn : nullptr, kvdyn_f32 ? v_dyn : nullptr,
                            B, q_dim, r_dim, kv_dim, ns, ndyn, D);
                    }
                };
                if (three_in) {
                    if (nt_tr) run_q8(std::true_type{}, std::true_type{});
                    else       run_q8(std::true_type{}, std::false_type{});
                } else {
                    if (nt_tr) run_q8(std::false_type{}, std::true_type{});
                    else       run_q8(std::false_type{}, std::false_type{});
                }
            }
            sink_done = sink_f32;
            kvdyn_done = kvdyn_f32;
        } else {
            const int n_mb = (B + 63) / 64;
            if (!three_in) {
                r9700::k_r9700_q8pin_wmma_64x128<true><<<n_mb * ((tot_n + 127) / 128), 256, 0, stream_>>>(
                    wq8, wsc, wpin, xq, xs, xp, nullptr, q, r_raw, gatea, k_raw, v_raw, B, tot_n, D, q_dim, r_dim, kv_dim);
            } else {
                const int nb32 = D >> 5;
                r9700::k_r9700_q8pin_wmma_64x128<true><<<n_mb * ((qrg_n + 127) / 128), 256, 0, stream_>>>(
                    wq8, wsc, wpin, xq, xs, xp, nullptr, q, r_raw, gatea, nullptr, nullptr, B, qrg_n, D, q_dim, r_dim, kv_dim);
                r9700::k_r9700_q8pin_wmma_64x128<false><<<n_mb * ((kv_dim + 127) / 128), 256, 0, stream_>>>(
                    wq8 + static_cast<size_t>(qrg_n) * D, wsc + static_cast<size_t>(qrg_n) * nb32, wpin + qrg_n,
                    xq + static_cast<size_t>(B) * D, xs + static_cast<size_t>(B) * nb32, xp + B,
                    k_raw, nullptr, nullptr, nullptr, nullptr, nullptr, B, kv_dim, D, 0, 0, 0);
                r9700::k_r9700_q8pin_wmma_64x128<false><<<n_mb * ((kv_dim + 127) / 128), 256, 0, stream_>>>(
                    wq8 + static_cast<size_t>(qrg_n + kv_dim) * D, wsc + static_cast<size_t>(qrg_n + kv_dim) * nb32, wpin + qrg_n + kv_dim,
                    xq + static_cast<size_t>(2 * B) * D, xs + static_cast<size_t>(2 * B) * nb32, xp + 2 * B,
                    v_raw, nullptr, nullptr, nullptr, nullptr, nullptr, B, kv_dim, D, 0, 0, 0);
            }
        }
    }

    void launch_r9700_q8_wo(
        int ip, int B, const float* aout, float* oproj,
        bool fuse_post, const float* sconv_w, const int32_t* slot_ids_dev,
        uint16_t* hist_visit, float* cur, float* bsave, bool already_quant = false) {
        const auto& qm = r9700_->q8_wo[ip];
        const int D = c_.hidden;
        const int q_dim = c_.n_head * c_.head_dim;
        int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
        float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
        float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
        const int8_t* wq8 = reinterpret_cast<const int8_t*>(qm.d_q8.dev_ptr);
        const half_t* wsc = reinterpret_cast<const half_t*>(qm.d_sc.dev_ptr);
        const float*  wpin = reinterpret_cast<const float*>(qm.d_pin.dev_ptr);

        if (!already_quant) {
            r9700::k_r9700_quant_act_q8_pin<<<dim3(((q_dim >> 5) + 7) / 8, B, 1), 256, 0, stream_>>>(
                aout, nullptr, nullptr, xq, xs, xp, B, q_dim, -1);
        }

        if (B <= 16) {
            const bool use_sf4  = (r9700_->sf4_trunk_ready && ip < static_cast<int>(r9700_->sf4_wo.size()) && r9700_->sf4_wo[ip].ready);
            const bool use_q4wo = (!use_sf4 && r9700_->q4_gvwo_ready && ip < static_cast<int>(r9700_->q4_wo.size()) && r9700_->q4_wo[ip].ready);
            const bool use_q5wo = (!use_sf4 && !use_q4wo && B <= 4 && r9700_->q5_wo_ready && ip < static_cast<int>(r9700_->q5_wo.size()) && r9700_->q5_wo[ip].ready);
            const bool use_q6wo = (!use_sf4 && !use_q4wo && !use_q5wo && B <= 6 && r9700_->q6_trunk_ready && ip < static_cast<int>(r9700_->q6_wo.size()) && r9700_->q6_wo[ip].ready);
            const bool nt_tr    = (r9700_->cfg.mall_pin && B <= 4 && (ip < c_.core_start || ip >= c_.core_end));
            if (!use_sf4 && !use_q4wo && !use_q5wo && !use_q6wo && B >= 7 && (q_dim & 63) == 0) {
                const dim3 g16((D + 31) / 32, (B + 15) / 16);
                if (fuse_post) {
                    r9700::k_r9700_q8pin_wmma_16x32<false, false, true><<<g16, 64, 0, stream_>>>(
                        wq8, wsc, wpin, xq, xs, xp, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        sconv_w, slot_ids_dev, hist_visit, cur, bsave, B, D, q_dim, 0, 0, 0, 0, 0);
                } else {
                    r9700::k_r9700_q8pin_wmma_16x32<false, false, false><<<g16, 64, 0, stream_>>>(
                        wq8, wsc, wpin, xq, xs, xp, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        oproj, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, nullptr, B, D, q_dim, 0, 0, 0, 0, 0);
                }
                return;
            }
            auto launch_gemv = [&](auto maxk_tag) {
                constexpr int MK = decltype(maxk_tag)::value;
                if (use_sf4) {
                    const auto& sm = r9700_->sf4_wo[ip];
                    const uint8_t* wp  = sm.d_p.dev_ptr;
                    const uint8_t* ws  = sm.d_s.dev_ptr;
                    const float*   wo5 = reinterpret_cast<const float*>(sm.d_outer.dev_ptr);
                    const float*   spn = reinterpret_cast<const float*>(sm.d_pin.dev_ptr);
                    const int gx = (D + 31) / 32;
                    if (fuse_post) {
                        if (B == 1) {
                            r9700::k_r9700_sf4pin_gemv_wo<1, true, MK><<<dim3(gx, 1), 256, 0, stream_>>>(
                                wp, ws, wo5, spn, xq, xs, xp, nullptr, sconv_w, slot_ids_dev, hist_visit, cur, bsave, B, D, q_dim);
                        } else if (B <= 4) {
                            r9700::k_r9700_sf4pin_gemv_wo<4, true, MK><<<dim3(gx, 1), 256, 0, stream_>>>(
                                wp, ws, wo5, spn, xq, xs, xp, nullptr, sconv_w, slot_ids_dev, hist_visit, cur, bsave, B, D, q_dim);
                        } else {
                            r9700::k_r9700_sf4pin_gemv_wo<8, true, MK><<<dim3(gx, (B + 7) / 8), 256, 0, stream_>>>(
                                wp, ws, wo5, spn, xq, xs, xp, nullptr, sconv_w, slot_ids_dev, hist_visit, cur, bsave, B, D, q_dim);
                        }
                    } else {
                        if (B == 1) {
                            r9700::k_r9700_sf4pin_gemv_wo<1, false, MK><<<dim3(gx, 1), 256, 0, stream_>>>(
                                wp, ws, wo5, spn, xq, xs, xp, oproj, nullptr, nullptr, nullptr, nullptr, nullptr, B, D, q_dim);
                        } else if (B <= 4) {
                            r9700::k_r9700_sf4pin_gemv_wo<4, false, MK><<<dim3(gx, 1), 256, 0, stream_>>>(
                                wp, ws, wo5, spn, xq, xs, xp, oproj, nullptr, nullptr, nullptr, nullptr, nullptr, B, D, q_dim);
                        } else {
                            r9700::k_r9700_sf4pin_gemv_wo<8, false, MK><<<dim3(gx, (B + 7) / 8), 256, 0, stream_>>>(
                                wp, ws, wo5, spn, xq, xs, xp, oproj, nullptr, nullptr, nullptr, nullptr, nullptr, B, D, q_dim);
                        }
                    }
                } else if (use_q4wo) {
                    const auto& fm = r9700_->q4_wo[ip];
                    const uint8_t* wq4  = fm.d_q4.dev_ptr;
                    const half_t*  wfsc = reinterpret_cast<const half_t*>(fm.d_sc.dev_ptr);
                    const float*   wfpn = reinterpret_cast<const float*>(fm.d_pin.dev_ptr);
                    const int gx = (D + 31) / 32;
                    if (fuse_post) {
                        if (B == 1) {
                            r9700::k_r9700_q4pin_gemv_wo<1, true, MK><<<dim3(gx, 1), 256, 0, stream_>>>(
                                wq4, wfsc, wfpn, xq, xs, xp, nullptr, sconv_w, slot_ids_dev, hist_visit, cur, bsave, B, D, q_dim);
                        } else if (B <= 4) {
                            r9700::k_r9700_q4pin_gemv_wo<4, true, MK><<<dim3(gx, 1), 256, 0, stream_>>>(
                                wq4, wfsc, wfpn, xq, xs, xp, nullptr, sconv_w, slot_ids_dev, hist_visit, cur, bsave, B, D, q_dim);
                        } else {
                            r9700::k_r9700_q4pin_gemv_wo<8, true, MK><<<dim3(gx, (B + 7) / 8), 256, 0, stream_>>>(
                                wq4, wfsc, wfpn, xq, xs, xp, nullptr, sconv_w, slot_ids_dev, hist_visit, cur, bsave, B, D, q_dim);
                        }
                    } else {
                        if (B == 1) {
                            r9700::k_r9700_q4pin_gemv_wo<1, false, MK><<<dim3(gx, 1), 256, 0, stream_>>>(
                                wq4, wfsc, wfpn, xq, xs, xp, oproj, nullptr, nullptr, nullptr, nullptr, nullptr, B, D, q_dim);
                        } else if (B <= 4) {
                            r9700::k_r9700_q4pin_gemv_wo<4, false, MK><<<dim3(gx, 1), 256, 0, stream_>>>(
                                wq4, wfsc, wfpn, xq, xs, xp, oproj, nullptr, nullptr, nullptr, nullptr, nullptr, B, D, q_dim);
                        } else {
                            r9700::k_r9700_q4pin_gemv_wo<8, false, MK><<<dim3(gx, (B + 7) / 8), 256, 0, stream_>>>(
                                wq4, wfsc, wfpn, xq, xs, xp, oproj, nullptr, nullptr, nullptr, nullptr, nullptr, B, D, q_dim);
                        }
                    }
                } else if (use_q5wo) {
                    const auto& q5 = r9700_->q5_wo[ip];
                    const uint8_t* wlo = q5.d_lo.dev_ptr;
                    const uint8_t* whi = q5.d_hi.dev_ptr;
                    const half_t*  w5s = reinterpret_cast<const half_t*>(q5.d_sc.dev_ptr);
                    const float*   w5p = reinterpret_cast<const float*>(q5.d_pin.dev_ptr);
                    const int gx8 = (D + 7) / 8;
                    auto run_q5w = [&](auto fp_tag, auto nt_tag) {
                        constexpr bool FP = decltype(fp_tag)::value;
                        constexpr bool NT = decltype(nt_tag)::value;
                        if (B == 1) {
                            r9700::k_r9700_q5pin_gemv_wo_8x8<1, FP, MK, NT><<<dim3(gx8, 1), 64, 0, stream_>>>(
                                wlo, whi, w5s, w5p, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B == 2) {
                            r9700::k_r9700_q5pin_gemv_wo_8x8<2, FP, MK, NT><<<dim3(gx8, 1), 64, 0, stream_>>>(
                                wlo, whi, w5s, w5p, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else {
                            r9700::k_r9700_q5pin_gemv_wo_8x8<4, FP, MK, NT><<<dim3(gx8, 1), 64, 0, stream_>>>(
                                wlo, whi, w5s, w5p, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        }
                    };
                    if (fuse_post) {
                        if (nt_tr) run_q5w(std::true_type{}, std::true_type{});
                        else       run_q5w(std::true_type{}, std::false_type{});
                    } else {
                        if (nt_tr) run_q5w(std::false_type{}, std::true_type{});
                        else       run_q5w(std::false_type{}, std::false_type{});
                    }
                } else if (use_q6wo) {
                    const auto& q6 = r9700_->q6_wo[ip];
                    const uint8_t* wlo = q6.d_lo.dev_ptr;
                    const uint8_t* whi = q6.d_hi.dev_ptr;
                    const half_t*  w6s = reinterpret_cast<const half_t*>(q6.d_sc.dev_ptr);
                    const float*   w6p = reinterpret_cast<const float*>(q6.d_pin.dev_ptr);
                    const int gx4 = (D + 3) / 4;
                    auto run_q6 = [&](auto fp_tag, auto nt_tag) {
                        constexpr bool FP = decltype(fp_tag)::value;
                        constexpr bool NT = decltype(nt_tag)::value;
                        if (B == 1) {
                            r9700::k_r9700_q6pin_gemv_wo_4x16<1, FP, MK, NT><<<dim3(gx4, 1), 64, 0, stream_>>>(
                                wlo, whi, w6s, w6p, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B == 2) {
                            r9700::k_r9700_q6pin_gemv_wo_4x16<2, FP, MK, NT><<<dim3(gx4, 1), 64, 0, stream_>>>(
                                wlo, whi, w6s, w6p, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B == 3) {
                            r9700::k_r9700_q6pin_gemv_wo_4x16<3, FP, MK, NT><<<dim3(gx4, 1), 64, 0, stream_>>>(
                                wlo, whi, w6s, w6p, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B <= 4) {
                            r9700::k_r9700_q6pin_gemv_wo_4x16<4, FP, MK, NT><<<dim3(gx4, 1), 64, 0, stream_>>>(
                                wlo, whi, w6s, w6p, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B <= 6) {
                            r9700::k_r9700_q6pin_gemv_wo_4x16<6, FP, MK, false><<<dim3(gx4, 1), 64, 0, stream_>>>(
                                wlo, whi, w6s, w6p, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else {
                            r9700::k_r9700_q6pin_gemv_wo_4x16<8, FP, MK, false><<<dim3(gx4, (B + 7) / 8), 64, 0, stream_>>>(
                                wlo, whi, w6s, w6p, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        }
                    };
                    if (fuse_post) {
                        if (nt_tr) run_q6(std::true_type{}, std::true_type{});
                        else       run_q6(std::true_type{}, std::false_type{});
                    } else {
                        if (nt_tr) run_q6(std::false_type{}, std::true_type{});
                        else       run_q6(std::false_type{}, std::false_type{});
                    }
                } else if (D == 2304 && q_dim == 3072 && !nt_tr && B <= 4) {
                    auto run_q8_256 = [&](auto fp_tag) {
                        constexpr bool FP = decltype(fp_tag)::value;
                        if (B == 1) {
                            r9700::k_r9700_q8pin_gemv_wo_256cta<1, FP><<<dim3(256, 1), 128, 0, stream_>>>(
                                wq8, wsc, wpin, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B == 2) {
                            r9700::k_r9700_q8pin_gemv_wo_256cta<2, FP><<<dim3(256, 1), 128, 0, stream_>>>(
                                wq8, wsc, wpin, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B == 3) {
                            r9700::k_r9700_q8pin_gemv_wo_256cta<3, FP><<<dim3(256, 1), 128, 0, stream_>>>(
                                wq8, wsc, wpin, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else {
                            r9700::k_r9700_q8pin_gemv_wo_256cta<4, FP><<<dim3(256, 1), 128, 0, stream_>>>(
                                wq8, wsc, wpin, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        }
                    };
                    if (fuse_post) run_q8_256(std::true_type{});
                    else           run_q8_256(std::false_type{});
                } else {
                    const int gx4 = (D + 3) / 4;
                    auto run_q8 = [&](auto fp_tag, auto nt_tag) {
                        constexpr bool FP = decltype(fp_tag)::value;
                        constexpr bool NT = decltype(nt_tag)::value;
                        if (B == 1) {
                            r9700::k_r9700_q8pin_gemv_wo<1, FP, MK, NT><<<dim3(gx4, 1), 64, 0, stream_>>>(
                                wq8, wsc, wpin, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B == 2) {
                            r9700::k_r9700_q8pin_gemv_wo<2, FP, MK, NT><<<dim3(gx4, 1), 64, 0, stream_>>>(
                                wq8, wsc, wpin, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B == 3) {
                            r9700::k_r9700_q8pin_gemv_wo<3, FP, MK, NT><<<dim3(gx4, 1), 64, 0, stream_>>>(
                                wq8, wsc, wpin, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B <= 4) {
                            r9700::k_r9700_q8pin_gemv_wo<4, FP, MK, NT><<<dim3(gx4, 1), 64, 0, stream_>>>(
                                wq8, wsc, wpin, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else if (B <= 6) {
                            r9700::k_r9700_q8pin_gemv_wo<6, FP, MK, false><<<dim3(gx4, 1), 64, 0, stream_>>>(
                                wq8, wsc, wpin, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        } else {
                            r9700::k_r9700_q8pin_gemv_wo<8, FP, MK, false><<<dim3(gx4, (B + 7) / 8), 64, 0, stream_>>>(
                                wq8, wsc, wpin, xq, xs, xp, FP ? nullptr : oproj, FP ? sconv_w : nullptr,
                                FP ? slot_ids_dev : nullptr, FP ? hist_visit : nullptr, FP ? cur : nullptr, FP ? bsave : nullptr, B, D, q_dim);
                        }
                    };
                    if (fuse_post) {
                        if (nt_tr) run_q8(std::true_type{}, std::true_type{});
                        else       run_q8(std::true_type{}, std::false_type{});
                    } else {
                        if (nt_tr) run_q8(std::false_type{}, std::true_type{});
                        else       run_q8(std::false_type{}, std::false_type{});
                    }
                }
            };
            if (q_dim <= 3072) launch_gemv(std::integral_constant<int, 3072>{});
            else               launch_gemv(std::integral_constant<int, 4096>{});
        } else if (B < 256 && (q_dim & 63) == 0) {
            const int n_tiles = ((B + 31) / 32) * ((D + 63) / 64);
            if (fuse_post) {
                r9700::k_r9700_q8pin_wmma_32x64_wo<true><<<n_tiles, 128, 0, stream_>>>(
                    wq8, wsc, wpin, xq, xs, xp, nullptr, sconv_w, slot_ids_dev, hist_visit, cur, bsave, B, D, q_dim);
            } else {
                r9700::k_r9700_q8pin_wmma_32x64_wo<false><<<n_tiles, 128, 0, stream_>>>(
                    wq8, wsc, wpin, xq, xs, xp, oproj, nullptr, nullptr, nullptr, nullptr, nullptr, B, D, q_dim);
            }
        } else {
            r9700::k_r9700_q8pin_wmma_64x128<false><<<((B + 63) / 64) * ((D + 127) / 128), 256, 0, stream_>>>(
                wq8, wsc, wpin, xq, xs, xp, oproj, nullptr, nullptr, nullptr, nullptr, nullptr, B, D, q_dim, 0, 0, 0);
        }
    }

    // mode 0 = CandRows top-128; mode 1 = greedy argmax; mode 2 = DFlash 2 top-16 + tail LSE!
    void launch_r9700_q4_head(
        const float* h_src, const int32_t* want_idx_dev, int M, int B_src, int mode,
        float* out_val128, int32_t* out_idx128, uint8_t* out_fin,
        int32_t* out_argmax, int32_t* out_df2_cand, float* out_df2_tail,
        bool already_quant = false,
        const int8_t* ext_xq = nullptr, const float* ext_xs = nullptr) {
        const int D = c_.hidden;
        const int V = c_.vocab_unpadded;
        if (M <= 0) return;
        const bool use_ext_q8 = (already_quant && ext_xq != nullptr && ext_xs != nullptr);
        if (!use_ext_q8) (void)r9700_->ensure_q8_act(B_src);
        (void)r9700_->ensure_scr_cand(M);
        int8_t* xq = use_ext_q8 ? const_cast<int8_t*>(ext_xq) : reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
        float*  xs = use_ext_q8 ? const_cast<float*>(ext_xs)  : reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
        float*  xp = use_ext_q8 ? nullptr                     : reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
        int32_t* cand512 = reinterpret_cast<int32_t*>(r9700_->d_scr_cand512.dev_ptr);
        float2*  lse256  = reinterpret_cast<float2*>(r9700_->d_scr_lse256.dev_ptr);
        const uint8_t* wq4 = r9700_->d_screen_q4_full.dev_ptr;
        const half_t*  wsc = reinterpret_cast<const half_t*>(r9700_->d_screen_sc32_full.dev_ptr);

        if (!already_quant) {
            r9700::k_r9700_quant_act_q8_pin<<<dim3(((D >> 5) + 7) / 8, B_src, 1), 256, 0, stream_>>>(
                h_src, nullptr, nullptr, xq, xs, xp, B_src, D, -1);
        }

        const bool nt_scr = (r9700_->cfg.mall_pin && M <= 3);
        const bool df2_fast_merge = (mode == 2 && M >= 4 && M <= 16);
        if (mode == 2) {
            if (M == 1) {
                if (nt_scr) r9700::k_r9700_screen_q4_top2<1, true, true><<<dim3(256, 1), 256, 0, stream_>>>(wq4, wsc, xq, xs, want_idx_dev, cand512, lse256, M, V, D, c_.logit_softcap);
                else        r9700::k_r9700_screen_q4_top2<1, true, false><<<dim3(256, 1), 256, 0, stream_>>>(wq4, wsc, xq, xs, want_idx_dev, cand512, lse256, M, V, D, c_.logit_softcap);
            } else if (M <= 3) {
                if (nt_scr) r9700::k_r9700_screen_q4_top2<4, true, true><<<dim3(256, 1), 256, 0, stream_>>>(wq4, wsc, xq, xs, want_idx_dev, cand512, lse256, M, V, D, c_.logit_softcap);
                else        r9700::k_r9700_screen_q4_top2<4, true, false><<<dim3(256, 1), 256, 0, stream_>>>(wq4, wsc, xq, xs, want_idx_dev, cand512, lse256, M, V, D, c_.logit_softcap);
            } else if (M <= 16) {
                r9700::k_r9700_screen_q4_wmma_16<true, 2><<<dim3(256, (M + 15) / 16), 128, 0, stream_>>>(
                    wq4, wsc, xq, xs, want_idx_dev, cand512, M, V, D, lse256, c_.logit_softcap);
            } else {
                r9700::k_r9700_screen_q4_wmma_64<true><<<dim3(256, (M + 63) / 64), 256, 0, stream_>>>(
                    wq4, wsc, xq, xs, want_idx_dev, cand512, M, V, D, lse256, c_.logit_softcap);
            }
        } else if (M <= 16) {
            if (M == 1) {
                if (nt_scr) r9700::k_r9700_screen_q4_top2<1, false, true><<<dim3(256, 1), 256, 0, stream_>>>(wq4, wsc, xq, xs, want_idx_dev, cand512, nullptr, M, V, D, c_.logit_softcap);
                else        r9700::k_r9700_screen_q4_top2<1, false, false><<<dim3(256, 1), 256, 0, stream_>>>(wq4, wsc, xq, xs, want_idx_dev, cand512, nullptr, M, V, D, c_.logit_softcap);
            } else if (M <= 3) {
                if (nt_scr) r9700::k_r9700_screen_q4_top2<4, false, true><<<dim3(256, 1), 256, 0, stream_>>>(wq4, wsc, xq, xs, want_idx_dev, cand512, nullptr, M, V, D, c_.logit_softcap);
                else        r9700::k_r9700_screen_q4_top2<4, false, false><<<dim3(256, 1), 256, 0, stream_>>>(wq4, wsc, xq, xs, want_idx_dev, cand512, nullptr, M, V, D, c_.logit_softcap);
            } else {
                r9700::k_r9700_screen_q4_wmma_16<false, 2><<<dim3(256, (M + 15) / 16), 128, 0, stream_>>>(
                    wq4, wsc, xq, xs, want_idx_dev, cand512, M, V, D);
            }
        } else {
            r9700::k_r9700_screen_q4_wmma_64<false><<<dim3(256, (M + 63) / 64), 256, 0, stream_>>>(
                wq4, wsc, xq, xs, want_idx_dev, cand512, M, V, D);
        }

        const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
        float* scores512 = reinterpret_cast<float*>(r9700_->d_scr_scores512.dev_ptr);
        if (df2_fast_merge) {
            r9700::k_r9700_rescore_s6k_part<512, true><<<dim3(64, M), 256, 0, stream_>>>(
                unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                h_src, want_idx_dev, cand512, scores512, M, V, D);
            r9700::k_r9700_rescore_df2_top16_512<<<M, 256, 0, stream_>>>(
                cand512, scores512, lse256, out_df2_cand, out_df2_tail, M, V, c_.logit_softcap);
            return;
        }
        r9700::k_r9700_rescore_s6k_part<512, false><<<dim3(64, M), 256, 0, stream_>>>(
            unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
            h_src, want_idx_dev, cand512, scores512, M, V, D);
        if (mode == 0) {
            r9700::k_r9700_rescore_merge<0><<<M, 512, 0, stream_>>>(
                cand512, scores512, nullptr, out_val128, out_idx128, out_fin, nullptr, nullptr, nullptr,
                M, V, c_.logit_softcap);
        } else if (mode == 1) {
            r9700::k_r9700_rescore_argmax_512<<<M, 256, 0, stream_>>>(
                cand512, scores512, out_argmax, M, V);
        } else {
            r9700::k_r9700_rescore_merge<2><<<M, 512, 0, stream_>>>(
                cand512, scores512, lse256, nullptr, nullptr, nullptr, nullptr, out_df2_cand, out_df2_tail,
                M, V, c_.logit_softcap);
        }
    }

    void launch_r9700_q4_head(
        const float* h_src, const int32_t* want_idx_dev, int M, int mode,
        float* out_val128, int32_t* out_idx128, uint8_t* out_fin,
        int32_t* out_argmax, int32_t* out_df2_cand, float* out_df2_tail,
        bool already_quant = false,
        const int8_t* ext_xq = nullptr, const float* ext_xs = nullptr) {
        launch_r9700_q4_head(h_src, want_idx_dev, M, M, mode, out_val128, out_idx128, out_fin, out_argmax, out_df2_cand, out_df2_tail, already_quant, ext_xq, ext_xs);
    }

    int df2_spec_step_greedy_r9700(
        int slot, int32_t anchor_tok, int anchor_pos, int max_emit,
        int32_t* out_emitted, int* out_drafted, std::string& err) {
        if (!r9700_v2() || !r9700_->cfg.spec_opt || !has_df2_ || !df2_ || max_emit <= 1 || out_emitted == nullptr) return 0;
        if (slot < 0 || slot >= max_slots_ || !slots_[slot].allocated) return 0;
        auto& sl = slots_[slot];
        if (anchor_pos < 1 || df2_->hi[slot] < anchor_pos || anchor_pos + kTreeMaxM >= sl.max_ctx) return 0;
        if (c_.head_dim > 128 || c_.d_rel > 16 || (c_.rel_extent & 3) != 0) return 0;
        for (bool ok_l : layer_all_gpu_) if (!ok_l) return 0;
        if (static_cast<size_t>(slot) < df2_skip_.size() && df2_skip_[slot] > 0 && !df2_noskip_) {
            --df2_skip_[slot];
            return 0;
        }

        const int max_draft = std::min(7, max_emit - 1);
        if (max_draft <= 0) return 0;
        int32_t ids[7] = {};
        float conf[7] = {};
        if (!df2_->draft(slot, anchor_tok, anchor_pos, ids, conf, err)) return 0;

        static const double kGreedyPow = [] {
            const char* e = std::getenv("STRATA_INK_R9700_DF2_GPOW");
            return (e && *e) ? std::atof(e) : 0.46;
        }();
        static const double kLowPow = [] {
            const char* e = std::getenv("STRATA_INK_R9700_DF2_LPOW");
            return (e && *e) ? std::atof(e) : 0.85;
        }();
        const double eff_pow = kGreedyPow * df2_->conf_pow;
        const double low_pow = kLowPow * df2_->conf_pow;
        const auto cal_conf = [&](double raw_c) -> double {
            const double rc = std::max(0.0, std::min(1.0, raw_c));
            if (rc >= 0.45) return std::pow(rc, eff_pow);
            return std::pow(0.45, eff_pow) * std::pow(rc / 0.45, low_pow);
        };
        double pref_p[9];
        pref_p[0] = 1.0;
        double cum = 1.0;
        for (int i = 0; i < 7; ++i) {
            cum *= cal_conf(static_cast<double>(conf[i]));
            pref_p[i + 1] = pref_p[i] + cum;
        }
        const int ctx_m_cap = (anchor_pos >= 12288) ? 5 : 8;
        const int want = std::min(ctx_m_cap, max_draft + 1);
        int best_m = std::min(2, want);
        double best_rate = -1.0;
        static constexpr double kVerifyMs[9] = {0.0, 8.4, 12.0, 13.0, 14.1, 15.6, 17.0, 18.6, 20.3};
        if (df2_ratio_set_) {
            for (int mb = 1; mb <= want; ++mb) {
                if (mb < 2 && df2_plain_ <= 0.0) continue;
                const double exp_frac = 1.0 - std::pow(15.0 / 16.0, static_cast<double>(mb));
                double rate = pref_p[mb - 1] / (1.0 + df2_ratio_ * exp_frac);
                if (mb < 2) rate *= df2_plain_;
                if (rate > best_rate) { best_rate = rate; best_m = mb; }
            }
        } else {
            // Calibrated R9700 v18 hardware millisecond cost model (measured B=1..8 GDDR6 expert slope + 1.80ms HIP-graph DFlash 2):
            static const double kDraftMs = [] {
                const char* e = std::getenv("STRATA_INK_R9700_DF2_DMS");
                return (e && *e) ? std::atof(e) : 1.80;
            }();
            static const double kSlopeMul = [] {
                const char* e = std::getenv("STRATA_INK_R9700_DF2_SLOPE");
                return (e && *e) ? std::atof(e) : 1.0;
            }();
            static const int allow_plain = [] {
                const char* e = std::getenv("STRATA_INK_R9700_DF2_PLAIN");
                return (e && *e) ? std::atoi(e) : 0;
            }();
            const double kv_span = static_cast<double>(std::max(0, anchor_pos - 1024));
            if (allow_plain > 0) {
                const double kv_b1 = 0.00010 * kv_span;
                const double r1 = 1.0 / (0.35 * kDraftMs + kVerifyMs[1] + kv_b1);
                if (r1 > best_rate) { best_rate = r1; best_m = 1; }
            }
            for (int mb = 2; mb <= want; ++mb) {
                const double kv_ms = ((mb <= 5) ? 0.00010 : 0.00014) * kv_span;
                const double vms = kVerifyMs[2] + kv_ms + kSlopeMul * (kVerifyMs[mb] - kVerifyMs[2]);
                const double rate = pref_p[mb - 1] / (kDraftMs + vms);
                if (rate > best_rate) { best_rate = rate; best_m = mb; }
            }
        }
        int nd = best_m - 1;
        static const int fixed_nd = std::getenv("STRATA_INK_DFLASH2_FIXED") ? std::atoi(std::getenv("STRATA_INK_DFLASH2_FIXED")) : 0;
        if (fixed_nd > 0) nd = std::min(fixed_nd, max_draft);

        if (nd <= 0) {
            if (static_cast<size_t>(slot) < df2_skip_.size()) {
                df2_plain_run_[slot] = std::min(df2_plain_run_[slot] + 1, 2);
                df2_skip_[slot] = df2_plain_run_[slot];
            }
            return 0;
        }
        if (static_cast<size_t>(slot) < df2_skip_.size()) {
            df2_plain_run_[slot] = 0;
            df2_skip_[slot] = 0;
        }

        int32_t t_tok[kTreeMaxM];
        int32_t t_par[kTreeMaxM];
        int32_t t_dep[kTreeMaxM];
        t_tok[0] = anchor_tok;
        t_par[0] = -1;
        t_dep[0] = 0;
        int M = 1;
        for (int i = 0; i < nd && M < kTreeMaxM; ++i) {
            t_tok[M] = ids[i];
            t_par[M] = M - 1;
            t_dep[M] = i + 1;
            ++M;
        }

        // Graft runner-up sibling ONLY when marginal EV strictly beats marginal verify ms (ev_sib > best_rate * delta_ms)!
        static const int df2_tree_on = [] {
            const char* e = std::getenv("STRATA_INK_R9700_DF2_TREE");
            return (e && *e) ? std::atoi(e) : 1;
        }();
        static const int df2_pld_on = [] {
            const char* e = std::getenv("STRATA_INK_R9700_DF2_PLD");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        const int tree_cap = std::min(ctx_m_cap, max_emit);
        if (df2_tree_on > 0 && df2_->h_ids2 != nullptr && df2_->h_conf2 != nullptr && M < tree_cap) {
            int added = 0;
            double p_reach = 1.0;
            for (int i = 0; i < nd && M < tree_cap && added < 2; ++i) {
                const int32_t id2 = df2_->h_ids2[i];
                const double rc2 = std::max(0.0, std::min(1.0, static_cast<double>(df2_->h_conf2[i])));
                const double ev_sib = p_reach * std::pow(rc2, 0.72);
                const double delta_ms = (M + 1 <= 8) ? (kVerifyMs[M + 1] - kVerifyMs[M]) : 1.6;
                const double min_ev = (!df2_ratio_set_ && best_rate > 0.0) ? std::max(0.21, 0.85 * best_rate * delta_ms) : 0.25;
                if (id2 >= 0 && id2 != ids[i] && ev_sib >= min_ev) {
                    t_tok[M] = id2;
                    t_par[M] = i;
                    t_dep[M] = i + 1;
                    ++M;
                    ++added;
                }
                const double rc1 = std::max(0.0, std::min(1.0, static_cast<double>(conf[i])));
                p_reach *= std::pow(rc1, 0.72);
            }
        }

        // Optional 5-gram+ PLD continuation graft (opt-in via STRATA_INK_R9700_DF2_PLD=1; off by default so JSON schema keys never pollute DFlash 2!)
        if (df2_pld_on > 0 && slot < static_cast<int>(r9700_->pld.size()) && max_emit > M && M < 8) {
            int32_t pld_cont[16];
            int pld_ng = 0;
            const int max_pld_d = std::min(7, max_emit - 1);
            const int n_pld = r9700_->pld[slot].find_continuation(anchor_pos, anchor_tok, max_pld_d, pld_cont, &pld_ng);
            if (pld_ng >= 5 && n_pld >= 2) {
                const int m_cap = std::min(8, max_emit);
                int cur_p = 0;
                for (int k = 0; k < n_pld && M < m_cap; ++k) {
                    int match_node = -1;
                    for (int j = 1; j < M; ++j) {
                        if (t_par[j] == cur_p && t_tok[j] == pld_cont[k]) { match_node = j; break; }
                    }
                    if (match_node >= 0) {
                        cur_p = match_node;
                    } else {
                        t_tok[M] = pld_cont[k];
                        t_par[M] = cur_p;
                        t_dep[M] = k + 1;
                        cur_p = M;
                        ++M;
                    }
                }
            }
        }

        if (!ensure_batch_scratch(kTreeMaxM, err)) return 0;
        if (!ensure_tree_scratch(err)) return 0;
        if (!sl.sconv_snap_k.dev_ptr) {
            const int trunk_kvd = c_.n_kv * c_.head_dim;
            const size_t kv_one = 3u * trunk_kvd * sizeof(uint16_t);
            const size_t h_one  = 3u * c_.hidden * sizeof(uint16_t);
            const size_t kv_rec = 8u * trunk_kvd * sizeof(uint16_t);
            const size_t h_rec  = 8u * c_.hidden * sizeof(uint16_t);
            if (!hip_ok(alloc_gpu_buffer(sl.sconv_snap_k, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma), "df2 snap k", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_v, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma), "df2 snap v", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_attn, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma), "df2 snap a", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_mlp, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma), "df2 snap m", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_k, static_cast<size_t>(c_.n_visits) * kv_rec, mem_info_.is_uma), "df2 rec k", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_v, static_cast<size_t>(c_.n_visits) * kv_rec, mem_info_.is_uma), "df2 rec v", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_attn, static_cast<size_t>(c_.n_visits) * h_rec, mem_info_.is_uma), "df2 rec a", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_mlp, static_cast<size_t>(c_.n_visits) * h_rec, mem_info_.is_uma), "df2 rec m", err)) {
                return 0;
            }
        }

        TreeMetaDev h_tmeta{};
        h_tmeta.base_pos = anchor_pos;
        h_tmeta.slot = slot;
        int max_dep = 0;
        int32_t h_sids[kTreeMaxM], h_pos[kTreeMaxM], h_img[kTreeMaxM];
        for (int m = 0; m < M; ++m) {
            const int a1 = t_par[m];
            const int a2 = (a1 >= 0) ? t_par[a1] : (a1 - 1);
            const int a3 = (a2 >= 0) ? t_par[a2] : (a2 - 1);
            h_tmeta.anc1[m] = a1;
            h_tmeta.anc2[m] = a2;
            h_tmeta.anc3[m] = a3;
            uint32_t msk = (1u << m);
            int p = a1;
            while (p >= 0) { msk |= (1u << p); p = t_par[p]; }
            h_tmeta.mask[m] = msk;
            h_sids[m] = slot;
            h_pos[m] = anchor_pos + t_dep[m];
            h_img[m] = -1;
            max_dep = std::max(max_dep, t_dep[m]);
        }

        const size_t kv_headroom = r9700_ ? (768ULL << 20) : 0u;
        for (int d = 0; d <= max_dep; ++d) {
            const int p = anchor_pos + d;
            const int swa_lp = (p % swa_ring_) >> 6;
            const int glb_lp = p >> 6;
            for (int i = 0; i < c_.n_swa_visits; ++i) {
                if (!swa_pools_[i].ensure_page(slot, swa_lp, stream_, err, kv_headroom)) return 0;
            }
            for (int i = 0; i < c_.n_global_visits; ++i) {
                if (!glob_pools_[i].ensure_page(slot, glb_lp, stream_, err, kv_headroom)) return 0;
            }
        }
        for (auto& p : swa_pools_) if (!p.sync_pt(stream_, err)) return 0;
        for (auto& p : glob_pools_) if (!p.sync_pt(stream_, err)) return 0;

        uint64_t kv_gen_sum = ((1ULL + dspark_ptr_gen_) ^ (r9700_attn_tier(sl.seq_len) << 58)) ^ r9700_scratch_gen_mix();
        for (const auto& p : swa_pools_) kv_gen_sum += p.pool_gen;
        for (const auto& p : glob_pools_) kv_gen_sum += p.pool_gen;
        if (kv_gen_sum != tree_kv_desc_gen_) {
            std::vector<KvVisitDesc> h_descs(c_.n_visits);
            for (int v = 0; v < c_.n_visits; ++v) {
                const int ip = (v < c_.core_start) ? v
                    : ((v < c_.core_start + c_.num_passes * (c_.core_end - c_.core_start))
                        ? (c_.core_start + (v - c_.core_start) % (c_.core_end - c_.core_start))
                        : (c_.core_end + (v - c_.core_start - c_.num_passes * (c_.core_end - c_.core_start))));
                const bool is_swa = c_.is_swa[ip] != 0;
                const VisitKvPool& kvp = is_swa ? swa_pools_[c_.visit_kv_slot[v]] : glob_pools_[c_.visit_kv_slot[v]];
                h_descs[v] = {
                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                    reinterpret_cast<float*>(kvp.k_scales.dev_ptr),
                    reinterpret_cast<float*>(kvp.v_scales.dev_ptr),
                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr),
                    kvp.max_pages_per_slot,
                    is_swa ? swa_ring_ : 0
                };
            }
            if (!hip_ok(hipMemcpyAsync(d_tree_kv_descs_.dev_ptr, h_descs.data(),
                                       h_descs.size() * sizeof(KvVisitDesc), hipMemcpyHostToDevice, stream_),
                        "df2 tree kv descs H2D", err)) return 0;
            tree_kv_desc_gen_ = kv_gen_sum;
        }

        (void)hipMemcpyAsync(d_tree_meta_.dev_ptr, &h_tmeta, sizeof(TreeMetaDev), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_slot_ids_.dev_ptr, h_sids, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_pos_.dev_ptr, h_pos, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_tok_ids_.dev_ptr, t_tok, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_img_idx_.dev_ptr, h_img, M * 4, hipMemcpyHostToDevice, stream_);

        if (!forward_tree_verify(M, slot, kv_gen_sum, err)) return 0;

        int32_t h_argmax[kTreeMaxM];
        if (!hip_ok(hipMemcpyAsync(h_argmax, d_tree_arg_out_.dev_ptr, M * sizeof(int32_t), hipMemcpyDeviceToHost, stream_), "df2 tree argmax D2H", err) ||
            !hip_ok(hipStreamSynchronize(stream_), "df2 tree verify sync", err)) {
            return 0;
        }

        r9700::WinPath16 wp16{};
        WinPath8 wp{};
        wp.n_acc = 0;
        wp16.n_acc = 0;
        int cur_node = 0;
        const int acc_cap = std::min(max_emit, 16);
        while (wp16.n_acc < acc_cap) {
            const int32_t pred = h_argmax[cur_node];
            out_emitted[wp16.n_acc] = pred;
            wp16.idx[wp16.n_acc] = cur_node;
            wp16.emitted[wp16.n_acc] = pred;
            if (wp16.n_acc < 8) { wp.idx[wp16.n_acc] = cur_node; wp.n_acc = wp16.n_acc + 1; }
            ++wp16.n_acc;
            if (wp16.n_acc >= acc_cap) break;
            int next_child = -1;
            for (int j = cur_node + 1; j < M; ++j) {
                if (t_par[j] == cur_node && t_tok[j] == pred) { next_child = j; break; }
            }
            if (next_child < 0) break;
            cur_node = next_child;
        }

        const int n_acc = wp16.n_acc;
        const int trunk_kvd = c_.n_kv * c_.head_dim;
        const bool is_fp8 = (default_kv_dtype_ == KvDtype::FP8_E4M3);

        if (n_acc > 8) {
            auto& r16 = r9700_->slot_rec16[slot];
            if (r16.cap < 16) {
                const size_t kv_r16 = 16u * static_cast<size_t>(trunk_kvd) * sizeof(uint16_t);
                const size_t h_r16  = 16u * static_cast<size_t>(c_.hidden) * sizeof(uint16_t);
                (void)alloc_gpu_buffer(r16.k, static_cast<size_t>(c_.n_visits) * kv_r16, false);
                (void)alloc_gpu_buffer(r16.v, static_cast<size_t>(c_.n_visits) * kv_r16, false);
                (void)alloc_gpu_buffer(r16.attn, static_cast<size_t>(c_.n_visits) * h_r16, false);
                (void)alloc_gpu_buffer(r16.mlp, static_cast<size_t>(c_.n_visits) * h_r16, false);
                r16.cap = 16;
            }
            r9700::k_r9700_sconv_commit_tree16_pair<<<dim3((trunk_kvd + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_k.dev_ptr),
                reinterpret_cast<uint16_t*>(r16.k.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_k_.dev_ptr),
                reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_v.dev_ptr),
                reinterpret_cast<uint16_t*>(r16.v.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_v_.dev_ptr),
                wp16, slot, max_slots_, c_.n_visits, 16, trunk_kvd);
            r9700::k_r9700_sconv_commit_tree16_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_attn.dev_ptr),
                reinterpret_cast<uint16_t*>(r16.attn.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_attn_.dev_ptr),
                reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_mlp.dev_ptr),
                reinterpret_cast<uint16_t*>(r16.mlp.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_mlp_.dev_ptr),
                wp16, slot, max_slots_, c_.n_visits, 16, c_.hidden);
            if (is_fp8) {
                r9700::k_r9700_kv_commit_tree16_all<true><<<dim3(n_acc, c_.n_visits), 256, 0, stream_>>>(
                    reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                    wp16, slot, anchor_pos, c_.n_visits, trunk_kvd);
            } else {
                r9700::k_r9700_kv_commit_tree16_all<false><<<dim3(n_acc, c_.n_visits), 256, 0, stream_>>>(
                    reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                    wp16, slot, anchor_pos, c_.n_visits, trunk_kvd);
            }
        } else {
            k_sconv_commit_tree_pair<<<dim3((trunk_kvd + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_k.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_rec_k.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_k_.dev_ptr),
                reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_v.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_rec_v.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_v_.dev_ptr),
                wp, slot, max_slots_, c_.n_visits, trunk_kvd);
            k_sconv_commit_tree_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_attn.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_rec_attn.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_attn_.dev_ptr),
                reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_mlp.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_rec_mlp.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_mlp_.dev_ptr),
                wp, slot, max_slots_, c_.n_visits, c_.hidden);
            if (is_fp8) {
                k3_kv_commit_tree_all<true><<<dim3(n_acc, c_.n_visits), 256, 0, stream_>>>(
                    reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                    wp, slot, anchor_pos, c_.n_visits, trunk_kvd);
            } else {
                k3_kv_commit_tree_all<false><<<dim3(n_acc, c_.n_visits), 256, 0, stream_>>>(
                    reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                    wp, slot, anchor_pos, c_.n_visits, trunk_kvd);
            }
        }

        // Gather & ingest ONLY the n_acc accepted taps into DFlash 2 context ring (zero rejected-token ingest or rollback!)
        r9700::k_r9700_gather_tree16_taps4<<<dim3((c_.hidden + 255) / 256, n_acc), 256, 0, stream_>>>(
            reinterpret_cast<const float*>(sc_taps_[0].dev_ptr),
            reinterpret_cast<const float*>(sc_taps_[1].dev_ptr),
            reinterpret_cast<const float*>(sc_taps_[2].dev_ptr),
            reinterpret_cast<const float*>(sc_taps_[3].dev_ptr),
            reinterpret_cast<float*>(r9700_->d_tree16_taps_win[0].dev_ptr),
            reinterpret_cast<float*>(r9700_->d_tree16_taps_win[1].dev_ptr),
            reinterpret_cast<float*>(r9700_->d_tree16_taps_win[2].dev_ptr),
            reinterpret_cast<float*>(r9700_->d_tree16_taps_win[3].dev_ptr),
            wp16, c_.hidden);
        k_fill_win_slot_pos<<<1, 32, 0, stream_>>>(
            reinterpret_cast<int32_t*>(sc_slot_ids_.dev_ptr),
            reinterpret_cast<int32_t*>(sc_pos_.dev_ptr),
            slot, anchor_pos, n_acc);
        if (df2_->ensure_slot(slot)) {
            int32_t h_win_sids[16], h_win_pos[16];
            for (int i = 0; i < n_acc; ++i) { h_win_sids[i] = slot; h_win_pos[i] = anchor_pos + i; }
            df2_->note_ingest(h_win_sids, h_win_pos, n_acc);
            static const bool no_ingest = std::getenv("STRATA_INK_DFLASH2_NOINGEST") != nullptr;
            if (!no_ingest) {
                df2_->ingest_dev(
                    reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[0].dev_ptr),
                    reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[1].dev_ptr),
                    reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[2].dev_ptr),
                    reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[3].dev_ptr),
                    reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                    reinterpret_cast<const int32_t*>(sc_pos_.dev_ptr),
                    n_acc);
            }
        }

        if (slot < static_cast<int>(r9700_->pld.size())) {
            r9700_->pld[slot].record(anchor_pos, anchor_tok);
            for (int k = 0; k < n_acc; ++k) r9700_->pld[slot].record(anchor_pos + 1 + k, out_emitted[k]);
        }
        sl.seq_len = anchor_pos + n_acc;
        sl.has_snap = true;
        sl.snap_seq_len = anchor_pos;
        sl.sconv_rec_n = n_acc;
        if (out_drafted) *out_drafted = M - 1;
        return n_acc;
    }

    // Wave-7 Full On-GPU W=4 Multi-Branch Adaptive Beam Tree DSpark Speculative Step (greedy, no penalties)!
    // Matches InkBackend::dspark_spec_step_greedy exact ABI (#398) with zero file overlaps outside hip/.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Winconsistent-missing-override"
#endif
    int dspark_spec_step_greedy(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_emit,
        int32_t* out_emitted,
        int* out_drafted,
        std::string& err) {
#ifdef __clang__
#pragma clang diagnostic pop
#endif
        if (r9700_v2() && r9700_->cfg.spec_opt && has_df2_) {
            return df2_spec_step_greedy_r9700(slot, anchor_tok, anchor_pos, max_emit, out_emitted, out_drafted, err);
        }
        if (!has_dspark_ || max_emit <= 0 || out_emitted == nullptr) return 0;
        if (halo_ && halo_->cfg.tree16) {
            return dspark_spec_step_halo(slot, anchor_tok, anchor_pos, max_emit,
                                         /*sampled=*/false, 0.0f, 0, 1.0f, 0.0f, 0, 0,
                                         out_emitted, out_drafted, err);
        }
        if (slot < 0 || slot >= max_slots_ || !slots_[slot].allocated) return 0;
        auto& sl = slots_[slot];
        if (anchor_pos < 1 || sl.dspark_len < anchor_pos || anchor_pos + kTreeMaxM >= sl.max_ctx) return 0;
        if (c_.head_dim > 128 || c_.d_rel > 16 || (c_.rel_extent & 3) != 0) return 0;
        if (static_cast<int>(dspark_qkv_.size()) != dspark_cfg_.n_layers ||
            dspark_qkv_[0].dev_ptr == nullptr || dspark_gu_[0].dev_ptr == nullptr) return 0;
        for (bool ok_l : layer_all_gpu_) if (!ok_l) return 0;

        const int D = dspark_cfg_.hidden;
        const int H = dspark_cfg_.n_head;
        const int KV = dspark_cfg_.n_kv;
        const int hd = dspark_cfg_.head_dim;
        const int kv_dim = KV * hd;
        const int q_dim = H * hd;
        const int inter = dspark_cfg_.inter;
        const int rank = dspark_cfg_.markov_rank;
        const int B_ds = dspark_cfg_.block_size;  // 8

        if (!ensure_dspark_scratch(B_ds, D, q_dim, kv_dim, inter, err)) return 0;
        if (!ensure_batch_scratch(kTreeMaxM, err)) return 0;
        if (!ensure_tree_scratch(err)) return 0;

        // Ensure slot snapshot & record buffers exist so rollback_slot() stays 100% exact on early EOS!
        if (!sl.sconv_snap_k.dev_ptr) {
            const int trunk_kvd = c_.n_kv * c_.head_dim;
            const size_t kv_one = 3u * trunk_kvd * sizeof(uint16_t);
            const size_t h_one  = 3u * c_.hidden * sizeof(uint16_t);
            const size_t kv_rec = 8u * trunk_kvd * sizeof(uint16_t);
            const size_t h_rec  = 8u * c_.hidden * sizeof(uint16_t);
            if (!hip_ok(alloc_gpu_buffer(sl.sconv_snap_k, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma), "tree snap k", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_v, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma), "tree snap v", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_attn, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma), "tree snap a", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_mlp, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma), "tree snap m", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_k, static_cast<size_t>(c_.n_visits) * kv_rec, mem_info_.is_uma), "tree rec k", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_v, static_cast<size_t>(c_.n_visits) * kv_rec, mem_info_.is_uma), "tree rec v", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_attn, static_cast<size_t>(c_.n_visits) * h_rec, mem_info_.is_uma), "tree rec a", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_mlp, static_cast<size_t>(c_.n_visits) * h_rec, mem_info_.is_uma), "tree rec m", err)) {
                return 0;
            }
        }

        // Pre-ensure DSpark context capacity for anchor_pos + 8 before capturing/launching graphs!
        const int old_ds_cap = sl.dspark_cap;
        if (!ensure_dspark_slot_cap(sl, anchor_pos + 8, err)) return 0;
        if (!d_ds_k_ptrs_[0].dev_ptr || sl.dspark_cap != old_ds_cap) {
            std::vector<uint16_t*> pt(max_slots_, nullptr);
            for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
                for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_k[il].dev_ptr);
                if (!d_ds_k_ptrs_[il].dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_k_ptrs_[il], max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds k ptrs", err)) return 0;
                (void)hipMemcpyAsync(d_ds_k_ptrs_[il].dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
                for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_v[il].dev_ptr);
                if (!d_ds_v_ptrs_[il].dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_v_ptrs_[il], max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds v ptrs", err)) return 0;
                (void)hipMemcpyAsync(d_ds_v_ptrs_[il].dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
            }
            for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_frnn.dev_ptr);
            if (!d_ds_frnn_ptrs_.dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_frnn_ptrs_, max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds frnn ptrs", err)) return 0;
            (void)hipMemcpyAsync(d_ds_frnn_ptrs_.dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
            ++dspark_ptr_gen_;
        }

        // ---- STAGE 1 & 2: Realized-Gain Cooldown + On-GPU W=4 Beam Draft + Sparse-MoE Bayes Tree Sizing ----
        const bool tprof = (std::getenv("STRATA_HIP_TREE_PROF") && std::atoi(std::getenv("STRATA_HIP_TREE_PROF")) > 0);
        hipEvent_t tev[4]{};
        if (tprof) {
            for (int i = 0; i < 4; ++i) (void)hipEventCreate(&tev[i]);
            (void)hipEventRecord(tev[0], stream_);
        }

        int32_t t_tok[kTreeMaxM];
        int32_t t_par[kTreeMaxM];
        int32_t t_dep[kTreeMaxM];
        float   t_prob[kTreeMaxM];
        t_tok[0] = anchor_tok;
        t_par[0] = -1;
        t_dep[0] = 0;
        t_prob[0] = 1.0f;

        int M = 1;
        double chosen_cost_ratio = 1.0;

        if (sl.tree_cool_rem > 0) {
            // Fast cooldown -> fall straight into 100% fused B=1 HIP Graph (graph_exec_) with zero draft overhead!
            --sl.tree_cool_rem;
            sl.dspark_skip_rem = std::max(sl.dspark_skip_rem, 1);
            if (tprof) for (int i = 0; i < 4; ++i) (void)hipEventDestroy(tev[i]);
            return 0;
        }
        {
            int32_t* d_hdr = reinterpret_cast<int32_t*>(d_dspark_toks_.dev_ptr);
            const int32_t h_in[2] = {anchor_pos, anchor_tok};
            if (!hip_ok(hipMemcpyAsync(d_hdr, h_in, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream_), "beam hdr", err)) return 0;

            if (graph_beam_draft_exec_ != nullptr && beam_graph_slot_ == slot && beam_graph_gen_ == dspark_ptr_gen_) {
                if (!hip_ok(hipGraphLaunch(graph_beam_draft_exec_, stream_), "beam graph launch", err)) return 0;
            } else {
                if (graph_beam_draft_exec_ != nullptr) {
                    (void)hipGraphExecDestroy(graph_beam_draft_exec_);
                    graph_beam_draft_exec_ = nullptr;
                }
                if (!hip_ok(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal), "beam capture begin", err)) return 0;

                const auto& emb_pk = packed_trunk_.at("model.llm.embed.weight");
                k_embed_lookup<<<1, 256, 0, stream_>>>(
                    emb_pk.buf.dev_ptr, emb_pk.info.fmt, static_cast<int>(emb_pk.info.rows()),
                    f32_ptr("model.llm.embed_norm.weight"),
                    d_hdr + 1, nullptr, nullptr,
                    reinterpret_cast<float*>(ds_cur_.dev_ptr), 1, D, c_.rms_eps);
                k_fill_dspark_masks<<<((B_ds - 1) * D + 255) / 256, 256, 0, stream_>>>(
                    reinterpret_cast<const float*>(dspark_f32_.at("mask_embed").dev_ptr),
                    reinterpret_cast<float*>(ds_cur_.dev_ptr) + D, B_ds - 1, D);

                float* cur = reinterpret_cast<float*>(ds_cur_.dev_ptr);
                float* res = reinterpret_cast<float*>(ds_res_.dev_ptr);
                float* h   = reinterpret_cast<float*>(ds_h_.dev_ptr);
                float* q   = reinterpret_cast<float*>(ds_q_.dev_ptr);
                float* kd  = reinterpret_cast<float*>(ds_k_.dev_ptr);
                float* vd  = reinterpret_cast<float*>(ds_v_.dev_ptr);
                float* ao  = reinterpret_cast<float*>(ds_ao_.dev_ptr);
                float* mg  = reinterpret_cast<float*>(ds_mg_.dev_ptr);
                float* qkv_cat = reinterpret_cast<float*>(ds_qkv_.dev_ptr);
                float* gu_cat  = reinterpret_cast<float*>(ds_gu_.dev_ptr);

                for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
                    const std::string p = "layers." + std::to_string(il);
                    k_rms_norm_rows<<<B_ds, 256, 0, stream_>>>(cur, ds_f32(p + ".input_layernorm.weight"), h, B_ds, D, dspark_cfg_.rms_eps);
                    launch_bf16_opt(reinterpret_cast<const uint16_t*>(dspark_qkv_[il].dev_ptr), h, nullptr, qkv_cat, B_ds, q_dim + 2 * kv_dim, D);
                    k_dspark_split_qkv_norm_rope<<<dim3(H + 2 * KV, B_ds), 128, 0, stream_>>>(
                        qkv_cat, ds_f32(p + ".self_attn.q_norm.weight"), ds_f32(p + ".self_attn.k_norm.weight"),
                        d_hdr, q, kd, vd, B_ds, H, KV, hd, dspark_cfg_.rms_eps, dspark_cfg_.rope_theta);
                    const int swa_w = dspark_cfg_.is_swa[il] ? dspark_cfg_.swa_win : 0;
                    k_dspark_block_attn_dyn<<<dim3((H + 3) / 4, B_ds), 128, 0, stream_>>>(
                        q, reinterpret_cast<const uint16_t*>(sl.dspark_k[il].dev_ptr),
                        reinterpret_cast<const uint16_t*>(sl.dspark_v[il].dev_ptr),
                        kd, vd, d_hdr, ao, B_ds, H, KV, swa_w);
                    launch_bf16_opt(ds_bf16(p + ".self_attn.o_proj.weight"), ao, nullptr, h, B_ds, D, q_dim);
                    k_vec_add<<<(B_ds * D + 255) / 256, 256, 0, stream_>>>(cur, h, cur, B_ds * D);

                    k_rms_norm_rows<<<B_ds, 256, 0, stream_>>>(cur, ds_f32(p + ".post_attention_layernorm.weight"), h, B_ds, D, dspark_cfg_.rms_eps);
                    launch_bf16_opt(reinterpret_cast<const uint16_t*>(dspark_gu_[il].dev_ptr), h, nullptr, gu_cat, B_ds, 2 * inter, D);
                    k_swiglu_split_f32<<<(B_ds * inter + 255) / 256, 256, 0, stream_>>>(gu_cat, mg, B_ds, inter);
                    launch_bf16_opt(ds_bf16(p + ".mlp.down_proj.weight"), mg, nullptr, h, B_ds, D, inter);
                    k_vec_add<<<(B_ds * D + 255) / 256, 256, 0, stream_>>>(cur, h, cur, B_ds * D);
                }

                k_rms_norm_rows<<<B_ds, 256, 0, stream_>>>(cur, ds_f32("norm.weight"), cur, B_ds, D, dspark_cfg_.rms_eps);
                k_dspark_load_frnn_zero<<<(std::max(D, rank) + 255) / 256, 256, 0, stream_>>>(
                    reinterpret_cast<const uint16_t*>(sl.dspark_frnn.dev_ptr), d_hdr,
                    res, reinterpret_cast<float*>(d_beam_st_a_.dev_ptr), D, rank);

                const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
                const int V = c_.vocab_unpadded;
                constexpr int kScreenBlks = 256;
                constexpr int kNumCand = kScreenBlks * 2;  // 512

                if (r9700_ && r9700_->cfg.spec_opt && r9700_->d_screen_q4.dev_ptr != nullptr && r9700_->screen_q4_vocab > 0 && D == 2304) {
                    r9700::k_r9700_dspark_screen_int4<<<kScreenBlks, 256, 0, stream_>>>(
                        r9700_->d_screen_q4.dev_ptr,
                        reinterpret_cast<const half_t*>(r9700_->d_screen_sc64.dev_ptr),
                        cur + D,
                        reinterpret_cast<float*>(d_dspark_cand_v_.dev_ptr),
                        reinterpret_cast<int32_t*>(d_dspark_cand_i_.dev_ptr),
                        kBeamMaxSteps, D, r9700_->screen_q4_vocab);
                } else {
                    k5_dspark_base_top2_screen<<<kScreenBlks, 256, 0, stream_>>>(
                        unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                        cur + D,
                        reinterpret_cast<float*>(d_dspark_cand_v_.dev_ptr),
                        reinterpret_cast<int32_t*>(d_dspark_cand_i_.dev_ptr),
                        kBeamMaxSteps, D, V);
                }

                BeamTreeNode* d_pool = reinterpret_cast<BeamTreeNode*>(d_beam_pool_.dev_ptr);
                int32_t* d_cnt  = reinterpret_cast<int32_t*>(d_beam_cnt_.dev_ptr);
                int32_t* d_btok = reinterpret_cast<int32_t*>(d_beam_tok_.dev_ptr);
                int32_t* d_bnod = reinterpret_cast<int32_t*>(d_beam_node_.dev_ptr);
                float*   d_blp  = reinterpret_cast<float*>(d_beam_lp_.dev_ptr);
                float*   d_sta  = reinterpret_cast<float*>(d_beam_st_a_.dev_ptr);
                float*   d_stb  = reinterpret_cast<float*>(d_beam_st_b_.dev_ptr);
                float*   d_lat  = reinterpret_cast<float*>(d_beam_lat_.dev_ptr);
                float*   d_cor  = reinterpret_cast<float*>(d_beam_corr_.dev_ptr);
                float*   d_sco  = reinterpret_cast<float*>(d_beam_scores_.dev_ptr);

                k5_beam_init<<<1, 32, 0, stream_>>>(d_hdr, d_pool, d_cnt, d_btok, d_bnod, d_blp);

                for (int step = 1; step <= kBeamMaxSteps; ++step) {
                    const int w_in = (step == 1) ? 1 : kBeamW;
                    k5_beam_markov_proj_bf16<<<dim3((rank + 7) / 8, w_in), 256, 0, stream_>>>(
                        d_btok, d_sta, d_stb, d_lat,
                        cur + static_cast<size_t>(step) * D, res,
                        ds_f32("markov_head.markov_w1.weight"),
                        ds_bf16("markov_head.rnn_proj.weight"),
                        ds_f32("markov_head.rnn_proj.bias"),
                        D, rank);
                    k5_beam_markov_corr_bf16<<<dim3((D + 7) / 8, w_in), 256, 0, stream_>>>(
                        d_lat,
                        ds_bf16("markov_head.hidden_out.weight"),
                        ds_f32("markov_head.hidden_out.bias"),
                        d_cor, D, rank);
                    k5_beam_cand_scores<<<(kNumCand + 7) / 8, 256, 0, stream_>>>(
                        unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                        reinterpret_cast<const float*>(d_dspark_cand_v_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                        reinterpret_cast<const int32_t*>(d_dspark_cand_i_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                        d_cor, d_sco, w_in, kNumCand, D, V);
                    k5_beam_select_step<<<1, 256, 0, stream_>>>(
                        d_sco,
                        reinterpret_cast<const int32_t*>(d_dspark_cand_i_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                        d_stb, d_sta, d_btok, d_bnod, d_blp, d_pool, d_cnt,
                        w_in, kNumCand, step, rank, c_.logit_softcap);
                }

                hipGraph_t g = nullptr;
                if (!hip_ok(hipStreamEndCapture(stream_, &g), "beam capture end", err)) return 0;
                hipError_t ie = hipGraphInstantiate(&graph_beam_draft_exec_, g, nullptr, nullptr, 0);
                (void)hipGraphDestroy(g);
                if (!hip_ok(ie, "beam graph instantiate", err)) return 0;
                beam_graph_slot_ = slot;
                beam_graph_gen_ = dspark_ptr_gen_;
                if (!hip_ok(hipGraphLaunch(graph_beam_draft_exec_, stream_), "beam graph launch(first)", err)) return 0;
            }

            // Download tiny 512-byte candidate pool + 4-byte count
            if (tprof) (void)hipEventRecord(tev[1], stream_);
            BeamTreeNode h_pool[kTreePoolMax];
            int32_t h_cnt = 0;
            if (!hip_ok(hipMemcpyAsync(h_pool, d_beam_pool_.dev_ptr, sizeof(h_pool), hipMemcpyDeviceToHost, stream_), "beam pool D2H", err) ||
                !hip_ok(hipMemcpyAsync(&h_cnt, d_beam_cnt_.dev_ptr, sizeof(int32_t), hipMemcpyDeviceToHost, stream_), "beam cnt D2H", err) ||
                !hip_ok(hipStreamSynchronize(stream_), "beam draft sync", err)) {
                return 0;
            }
            h_cnt = std::max(1, std::min(h_cnt, kTreePoolMax));

            // Build connected prefix-closed tree ordered by descending acceptance probability exp(cum_lp)
            // Keep EXACT mode 100% bit-identical to OFF tree shape (no PLD tree alteration in EXACT!)
            const bool use_r9700_tree = (r9700_ && r9700_->cfg.spec_opt && !r9700_->cfg.exact);
            const int max_depth_allowed = std::min(use_r9700_tree ? 15 : kBeamMaxSteps, max_emit - 1);
            int pool_to_tree[kTreePoolMax];
            for (int i = 0; i < kTreePoolMax; ++i) pool_to_tree[i] = -1;
            pool_to_tree[0] = 0;
            int n_sel = 1;
            int max_tree_sel = 12;
            bool pld_deep = false;

            // R9700 FAST PLD grafting: strict 5-gram match unlocks deep WinPath16 spine (up to 14 tokens, M<=16)
            // for JSON/ToolCall/Code; 4-gram match grafts conservative <=6 tokens; prose stays compact M<=12!
            if (use_r9700_tree && slot < static_cast<int>(r9700_->pld.size())) {
                int32_t pld_cont[16];
                int pld_ng = 0;
                const int n_pld = r9700_->pld[slot].find_continuation(
                    anchor_pos, anchor_tok, std::min(14, max_depth_allowed), pld_cont, &pld_ng);
                if (pld_ng >= 5 && n_pld >= 4) {
                    pld_deep = true;
                    max_tree_sel = 16;
                    int par_idx = 0;
                    float pld_p = 0.88f;
                    for (int k = 0; k < n_pld && n_sel < max_tree_sel; ++k) {
                        t_tok[n_sel] = pld_cont[k];
                        t_par[n_sel] = par_idx;
                        t_dep[n_sel] = k + 1;
                        t_prob[n_sel] = pld_p;
                        par_idx = n_sel;
                        pld_p *= 0.92f;
                        ++n_sel;
                    }
                } else if (n_pld >= 3) {
                    const int lim = std::min(6, n_pld);
                    int par_idx = 0;
                    float pld_p = 0.72f;
                    for (int k = 0; k < lim && n_sel < max_tree_sel; ++k) {
                        t_tok[n_sel] = pld_cont[k];
                        t_par[n_sel] = par_idx;
                        t_dep[n_sel] = k + 1;
                        t_prob[n_sel] = pld_p;
                        par_idx = n_sel;
                        pld_p *= 0.85f;
                        ++n_sel;
                    }
                }
            }

            while (n_sel < max_tree_sel) {
                int best_p = -1;
                float best_lp = -1e29f;
                for (int i = 1; i < h_cnt; ++i) {
                    if (pool_to_tree[i] >= 0) continue;
                    if (h_pool[i].depth > max_depth_allowed) continue;
                    const int par_i = h_pool[i].parent;
                    if (par_i < 0 || par_i >= h_cnt || pool_to_tree[par_i] < 0) continue;
                    if (h_pool[i].cum_lp > best_lp) {
                        best_lp = h_pool[i].cum_lp;
                        best_p = i;
                    }
                }
                if (best_p < 0) break;
                const int par_t = pool_to_tree[h_pool[best_p].parent];
                // Deduplicate against any already-grafted PLD sibling with identical (parent, tok)!
                int dup_idx = -1;
                for (int j = 1; j < n_sel; ++j) {
                    if (t_par[j] == par_t && t_tok[j] == h_pool[best_p].tok) { dup_idx = j; break; }
                }
                if (dup_idx >= 0) {
                    pool_to_tree[best_p] = dup_idx;
                    t_prob[dup_idx] = std::max(t_prob[dup_idx], std::exp(std::max(-40.0f, std::min(0.0f, h_pool[best_p].cum_lp))));
                    continue;
                }
                pool_to_tree[best_p] = n_sel;
                t_tok[n_sel] = h_pool[best_p].tok;
                t_par[n_sel] = par_t;
                t_dep[n_sel] = h_pool[best_p].depth;
                t_prob[n_sel] = std::exp(std::max(-40.0f, std::min(0.0f, h_pool[best_p].cum_lp)));
                ++n_sel;
            }

            // Sparse-MoE Bayes-optimal M* normalized to M=1 (1.0x) plain decode!
            // R9700 FAST uses the true GDDR6 MoE expert-union law: unique experts = 128*(1-(15/16)^M),
            // so Prose falls straight into our ~187 tok/s 1-Graph B=1 path while high-accept Code/ToolCall fire WinPath16!
            static const int kCandMsBase[] = {3, 4, 5, 6, 8, 10, 12};
            static const int kCandMsFast[] = {2, 3, 4, 5, 6, 8, 10, 12};
            static const int kCandMsDeep[] = {2, 3, 4, 5, 6, 8, 10, 12, 16};
            const int* cand_ms = use_r9700_tree ? (pld_deep ? kCandMsDeep : kCandMsFast) : kCandMsBase;
            const int n_cand_ms = use_r9700_tree ? (pld_deep ? 9 : 8) : 7;
            const double min_score = use_r9700_tree ? 1.00 : 0.88;
            int best_M = 1;
            double best_score = min_score;
            double best_cost = 1.0;
            for (int ci = 0; ci < n_cand_ms; ++ci) {
                const int cm = cand_ms[ci];
                if (cm > n_sel) continue;
                double exp_acc = 1.0;
                for (int i = 1; i < cm; ++i) exp_acc += static_cast<double>(t_prob[i]);
                // Empirically calibrated to p620 R9700 real-text M=1 (12.4ms) vs M=8 (37.6ms = 3.04x):
                // M=4 -> 2.05x, M=8 -> 3.04x, M=12 -> 3.80x, M=16 -> 4.39x!
                const double cost = use_r9700_tree
                    ? (0.78 + 5.60 * (1.0 - std::pow(15.0 / 16.0, static_cast<double>(cm))))
                    : (1.0 + 4.2 * (1.0 - std::pow(15.0 / 16.0, static_cast<double>(cm))));
                const double score = exp_acc / cost;
                if (score > best_score) {
                    best_score = score;
                    best_M = cm;
                    best_cost = cost;
                }
            }
            M = best_M;
            chosen_cost_ratio = best_cost;
        }
        if (M < 2) {
            // Low-confidence probe -> fall straight into fused B=1 HIP Graph & enter cooldown!
            const bool fast_gov = (r9700_ && r9700_->cfg.spec_opt && !r9700_->cfg.exact);
            sl.tree_ema_gain = 0.80f * sl.tree_ema_gain + 0.20f * 0.65f;
            if (sl.tree_ema_gain < (fast_gov ? 0.94f : 0.82f)) sl.tree_cool_rem = fast_gov ? 16 : 12;
            sl.dspark_skip_rem = std::max(sl.dspark_skip_rem, 1);
            if (tprof) for (int i = 0; i < 4; ++i) (void)hipEventDestroy(tev[i]);
            return 0;
        }

        // Build TreeMetaDev (anc1, anc2, anc3, uint32_t ancestor bitmask)
        TreeMetaDev h_tmeta{};
        h_tmeta.base_pos = anchor_pos;
        h_tmeta.slot = slot;
        int max_dep = 0;
        int32_t h_sids[kTreeMaxM], h_pos[kTreeMaxM], h_img[kTreeMaxM];
        for (int m = 0; m < M; ++m) {
            const int a1 = t_par[m];
            const int a2 = (a1 >= 0) ? t_par[a1] : (a1 - 1);
            const int a3 = (a2 >= 0) ? t_par[a2] : (a2 - 1);
            h_tmeta.anc1[m] = a1;
            h_tmeta.anc2[m] = a2;
            h_tmeta.anc3[m] = a3;
            uint32_t msk = (1u << m);
            int p = a1;
            while (p >= 0) { msk |= (1u << p); p = t_par[p]; }
            h_tmeta.mask[m] = msk;
            h_sids[m] = slot;
            h_pos[m] = anchor_pos + t_dep[m];
            h_img[m] = -1;
            max_dep = std::max(max_dep, t_dep[m]);
        }

        // Pre-ensure KV pages for all possible committed positions anchor_pos .. anchor_pos + max_dep
        for (int d = 0; d <= max_dep; ++d) {
            const int p = anchor_pos + d;
            const int swa_lp = (p % swa_ring_) >> 6;
            const int glb_lp = p >> 6;
            for (int i = 0; i < c_.n_swa_visits; ++i) {
                if (!swa_pools_[i].ensure_page(slot, swa_lp, stream_, err)) return 0;
            }
            for (int i = 0; i < c_.n_global_visits; ++i) {
                if (!glob_pools_[i].ensure_page(slot, glb_lp, stream_, err)) return 0;
            }
        }
        for (auto& p : swa_pools_) if (!p.sync_pt(stream_, err)) return 0;
        for (auto& p : glob_pools_) if (!p.sync_pt(stream_, err)) return 0;

        uint64_t kv_gen_sum = (dspark_ptr_gen_ ^ (r9700_ ? (r9700_attn_tier(sl.seq_len) << 58) : 0ULL)) ^ r9700_scratch_gen_mix();
        for (const auto& p : swa_pools_) kv_gen_sum += p.pool_gen;
        for (const auto& p : glob_pools_) kv_gen_sum += p.pool_gen;
        if (kv_gen_sum != tree_kv_desc_gen_) {
            std::vector<KvVisitDesc> h_descs(c_.n_visits);
            for (int v = 0; v < c_.n_visits; ++v) {
                const int ip = (v < c_.core_start) ? v
                    : ((v < c_.core_start + c_.num_passes * (c_.core_end - c_.core_start))
                        ? (c_.core_start + (v - c_.core_start) % (c_.core_end - c_.core_start))
                        : (c_.core_end + (v - c_.core_start - c_.num_passes * (c_.core_end - c_.core_start))));
                const bool is_swa = c_.is_swa[ip] != 0;
                const VisitKvPool& kvp = is_swa ? swa_pools_[c_.visit_kv_slot[v]] : glob_pools_[c_.visit_kv_slot[v]];
                h_descs[v] = {
                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                    reinterpret_cast<float*>(kvp.k_scales.dev_ptr),
                    reinterpret_cast<float*>(kvp.v_scales.dev_ptr),
                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr),
                    kvp.max_pages_per_slot,
                    is_swa ? swa_ring_ : 0
                };
            }
            if (!hip_ok(hipMemcpyAsync(d_tree_kv_descs_.dev_ptr, h_descs.data(),
                                       h_descs.size() * sizeof(KvVisitDesc), hipMemcpyHostToDevice, stream_),
                        "tree kv descs H2D", err)) return 0;
            tree_kv_desc_gen_ = kv_gen_sum;
        }

        // ---- STAGE 3: Exact Batched Tree Verify (M tokens) + Zero-Logits-D2H On-GPU Argmax (1 HIP Graph!) ----
        (void)hipMemcpyAsync(d_tree_meta_.dev_ptr, &h_tmeta, sizeof(TreeMetaDev), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_slot_ids_.dev_ptr, h_sids, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_pos_.dev_ptr, h_pos, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_tok_ids_.dev_ptr, t_tok, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_img_idx_.dev_ptr, h_img, M * 4, hipMemcpyHostToDevice, stream_);

        if (!forward_tree_verify(M, slot, kv_gen_sum, err)) return 0;
        if (dbg_hash_on_) dbg_hash_print("tree", M, h_pos, anchor_pos, t_dep, t_tok, t_par);
        if (tprof) (void)hipEventRecord(tev[2], stream_);

        int32_t h_argmax[kTreeMaxM];
        if (!hip_ok(hipMemcpyAsync(h_argmax, d_tree_arg_out_.dev_ptr, M * sizeof(int32_t), hipMemcpyDeviceToHost, stream_), "tree argmax D2H", err) ||
            !hip_ok(hipStreamSynchronize(stream_), "tree verify sync", err)) {
            return 0;
        }

        // ---- STAGE 4: Walk Winning Path + 1-Launch Commit (ShortConv + Paged KV + DSpark Context!) ----
        const bool use_wp16 = (r9700_ && r9700_->cfg.spec_opt);
        r9700::WinPath16 wp16{};
        WinPath8 wp{};
        wp.n_acc = 0;
        wp16.n_acc = 0;
        int cur_node = 0;
        const int acc_cap = use_wp16 ? std::min(max_emit, 16) : std::min(max_emit, 8);
        while (wp16.n_acc < acc_cap) {
            const int32_t pred = h_argmax[cur_node];
            out_emitted[wp16.n_acc] = pred;
            wp16.idx[wp16.n_acc] = cur_node;
            wp16.emitted[wp16.n_acc] = pred;
            if (wp16.n_acc < 8) { wp.idx[wp16.n_acc] = cur_node; wp.n_acc = wp16.n_acc + 1; }
            ++wp16.n_acc;
            if (wp16.n_acc >= acc_cap) break;
            int next_child = -1;
            for (int j = cur_node + 1; j < M; ++j) {
                if (t_par[j] == cur_node && t_tok[j] == pred) {
                    next_child = j;
                    break;
                }
            }
            if (next_child < 0) break;
            cur_node = next_child;
        }

        const int n_acc = wp16.n_acc;
        const int trunk_kvd = c_.n_kv * c_.head_dim;
        const bool is_fp8 = (default_kv_dtype_ == KvDtype::FP8_E4M3);

        // Pre-ensure DSpark context capacity for anchor_pos + n_acc (needed when WinPath16 accepts > 8 tokens!)
        if (n_acc > 8 && !ensure_dspark_slot_cap(sl, anchor_pos + n_acc, err)) return 0;

        // 4a. Commit ShortConv (all 48 visits x 4 pools in 2 launches + populate snap/rec for rollback_slot!)
        if (use_wp16 && n_acc > 8) {
            auto& r16 = r9700_->slot_rec16[slot];
            if (r16.cap < 16) {
                const size_t kv_r16 = 16u * static_cast<size_t>(trunk_kvd) * sizeof(uint16_t);
                const size_t h_r16  = 16u * static_cast<size_t>(c_.hidden) * sizeof(uint16_t);
                (void)alloc_gpu_buffer(r16.k, static_cast<size_t>(c_.n_visits) * kv_r16, false);
                (void)alloc_gpu_buffer(r16.v, static_cast<size_t>(c_.n_visits) * kv_r16, false);
                (void)alloc_gpu_buffer(r16.attn, static_cast<size_t>(c_.n_visits) * h_r16, false);
                (void)alloc_gpu_buffer(r16.mlp, static_cast<size_t>(c_.n_visits) * h_r16, false);
                r16.cap = 16;
            }
            r9700::k_r9700_sconv_commit_tree16_pair<<<dim3((trunk_kvd + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_k.dev_ptr),
                reinterpret_cast<uint16_t*>(r16.k.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_k_.dev_ptr),
                reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_v.dev_ptr),
                reinterpret_cast<uint16_t*>(r16.v.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_v_.dev_ptr),
                wp16, slot, max_slots_, c_.n_visits, 16, trunk_kvd);
            r9700::k_r9700_sconv_commit_tree16_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_attn.dev_ptr),
                reinterpret_cast<uint16_t*>(r16.attn.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_attn_.dev_ptr),
                reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_mlp.dev_ptr),
                reinterpret_cast<uint16_t*>(r16.mlp.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_mlp_.dev_ptr),
                wp16, slot, max_slots_, c_.n_visits, 16, c_.hidden);
            if (is_fp8) {
                r9700::k_r9700_kv_commit_tree16_all<true><<<dim3(n_acc, c_.n_visits), 256, 0, stream_>>>(
                    reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                    wp16, slot, anchor_pos, c_.n_visits, trunk_kvd);
            } else {
                r9700::k_r9700_kv_commit_tree16_all<false><<<dim3(n_acc, c_.n_visits), 256, 0, stream_>>>(
                    reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                    wp16, slot, anchor_pos, c_.n_visits, trunk_kvd);
            }
            r9700::k_r9700_gather_tree16_taps4<<<dim3((c_.hidden + 255) / 256, n_acc), 256, 0, stream_>>>(
                reinterpret_cast<const float*>(sc_taps_[0].dev_ptr),
                reinterpret_cast<const float*>(sc_taps_[1].dev_ptr),
                reinterpret_cast<const float*>(sc_taps_[2].dev_ptr),
                reinterpret_cast<const float*>(sc_taps_[3].dev_ptr),
                reinterpret_cast<float*>(r9700_->d_tree16_taps_win[0].dev_ptr),
                reinterpret_cast<float*>(r9700_->d_tree16_taps_win[1].dev_ptr),
                reinterpret_cast<float*>(r9700_->d_tree16_taps_win[2].dev_ptr),
                reinterpret_cast<float*>(r9700_->d_tree16_taps_win[3].dev_ptr),
                wp16, c_.hidden);
            k_fill_win_slot_pos<<<1, 32, 0, stream_>>>(
                reinterpret_cast<int32_t*>(sc_slot_ids_.dev_ptr),
                reinterpret_cast<int32_t*>(sc_pos_.dev_ptr),
                slot, anchor_pos, n_acc);
            launch_dspark_ctx_kernels_from(
                n_acc,
                reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[0].dev_ptr),
                reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[1].dev_ptr),
                reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[2].dev_ptr),
                reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[3].dev_ptr));
        } else {
            k_sconv_commit_tree_pair<<<dim3((trunk_kvd + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_k.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_rec_k.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_k_.dev_ptr),
                reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_v.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_rec_v.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_v_.dev_ptr),
                wp, slot, max_slots_, c_.n_visits, trunk_kvd);
            k_sconv_commit_tree_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_attn.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_rec_attn.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_attn_.dev_ptr),
                reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_snap_mlp.dev_ptr),
                reinterpret_cast<uint16_t*>(sl.sconv_rec_mlp.dev_ptr),
                reinterpret_cast<const uint16_t*>(d_tree_rec_mlp_.dev_ptr),
                wp, slot, max_slots_, c_.n_visits, c_.hidden);

            // 4b. Commit winning path K/V across ALL 48 visits in 1 launch!
            if (is_fp8) {
                k3_kv_commit_tree_all<true><<<dim3(n_acc, c_.n_visits), 256, 0, stream_>>>(
                    reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                    wp, slot, anchor_pos, c_.n_visits, trunk_kvd);
            } else {
                k3_kv_commit_tree_all<false><<<dim3(n_acc, c_.n_visits), 256, 0, stream_>>>(
                    reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr),
                    reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                    wp, slot, anchor_pos, c_.n_visits, trunk_kvd);
            }

            // 4c. Commit DSpark context K/V/f_rnn ONLY for the n_acc winning tokens (100% async-safe GPU slot/pos + HIP-graphed!)
            k_gather_tree_taps4<<<dim3((c_.hidden + 255) / 256, n_acc), 256, 0, stream_>>>(
                reinterpret_cast<const float*>(sc_taps_[0].dev_ptr),
                reinterpret_cast<const float*>(sc_taps_[1].dev_ptr),
                reinterpret_cast<const float*>(sc_taps_[2].dev_ptr),
                reinterpret_cast<const float*>(sc_taps_[3].dev_ptr),
                reinterpret_cast<float*>(d_tree_taps_win_[0].dev_ptr),
                reinterpret_cast<float*>(d_tree_taps_win_[1].dev_ptr),
                reinterpret_cast<float*>(d_tree_taps_win_[2].dev_ptr),
                reinterpret_cast<float*>(d_tree_taps_win_[3].dev_ptr),
                wp, c_.hidden);
            k_fill_win_slot_pos<<<1, 32, 0, stream_>>>(
                reinterpret_cast<int32_t*>(sc_slot_ids_.dev_ptr),
                reinterpret_cast<int32_t*>(sc_pos_.dev_ptr),
                slot, anchor_pos, n_acc);
            if (graph_tree_ctx_exec_[n_acc] != nullptr && tctx_graph_gen_[n_acc] == dspark_ptr_gen_ && tctx_graph_B_[n_acc] == scratch_B_) {
                (void)hipGraphLaunch(graph_tree_ctx_exec_[n_acc], stream_);
            } else {
                if (graph_tree_ctx_exec_[n_acc]) {
                    (void)hipGraphExecDestroy(graph_tree_ctx_exec_[n_acc]);
                    graph_tree_ctx_exec_[n_acc] = nullptr;
                }
                if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                    launch_dspark_ctx_kernels_from(
                        n_acc,
                        reinterpret_cast<const float*>(d_tree_taps_win_[0].dev_ptr),
                        reinterpret_cast<const float*>(d_tree_taps_win_[1].dev_ptr),
                        reinterpret_cast<const float*>(d_tree_taps_win_[2].dev_ptr),
                        reinterpret_cast<const float*>(d_tree_taps_win_[3].dev_ptr));
                    hipGraph_t cg = nullptr;
                    if (hipStreamEndCapture(stream_, &cg) == hipSuccess) {
                        if (hipGraphInstantiate(&graph_tree_ctx_exec_[n_acc], cg, nullptr, nullptr, 0) == hipSuccess) {
                            tctx_graph_gen_[n_acc] = dspark_ptr_gen_;
                            tctx_graph_B_[n_acc] = scratch_B_;
                            (void)hipGraphLaunch(graph_tree_ctx_exec_[n_acc], stream_);
                        }
                        (void)hipGraphDestroy(cg);
                    }
                } else {
                    launch_dspark_ctx_kernels_from(
                        n_acc,
                        reinterpret_cast<const float*>(d_tree_taps_win_[0].dev_ptr),
                        reinterpret_cast<const float*>(d_tree_taps_win_[1].dev_ptr),
                        reinterpret_cast<const float*>(d_tree_taps_win_[2].dev_ptr),
                        reinterpret_cast<const float*>(d_tree_taps_win_[3].dev_ptr));
                }
            }
        }
        if (use_wp16 && slot < static_cast<int>(r9700_->pld.size())) {
            r9700_->pld[slot].record(anchor_pos, anchor_tok);
            for (int k = 0; k < n_acc; ++k) {
                r9700_->pld[slot].record(anchor_pos + 1 + k, out_emitted[k]);
            }
        }
        if (tprof) {
            (void)hipEventRecord(tev[3], stream_);
            (void)hipEventSynchronize(tev[3]);
            float md = 0, mv = 0, mc = 0;
            (void)hipEventElapsedTime(&md, tev[0], tev[1]);
            (void)hipEventElapsedTime(&mv, tev[1], tev[2]);
            (void)hipEventElapsedTime(&mc, tev[2], tev[3]);
            std::fprintf(stderr, "[TREE-PROF] pos=%d M=%d acc=%d tot=%.2fms | draft=%.2f verify=%.2f commit=%.2f\n",
                         anchor_pos, M, n_acc, md + mv + mc, md, mv, mc);
            for (int i = 0; i < 4; ++i) (void)hipEventDestroy(tev[i]);
        }

        sl.seq_len = anchor_pos + n_acc;
        sl.dspark_len = anchor_pos + n_acc;
        sl.has_snap = true;
        sl.snap_seq_len = anchor_pos;
        sl.sconv_rec_n = n_acc;
        sl.dspark_last_draft = 0;

        // Realized-gain adaptive cooldown: protect high-entropy chat prompts while never starving code/math!
        if (M >= 2) {
            const bool fast_gov = (r9700_ && r9700_->cfg.spec_opt && !r9700_->cfg.exact);
            const float realized = static_cast<float>(n_acc) / static_cast<float>(chosen_cost_ratio);
            sl.tree_ema_gain = 0.80f * sl.tree_ema_gain + 0.20f * realized;
            if (sl.tree_ema_gain < (fast_gov ? 0.94f : 0.82f)) {
                sl.tree_cool_rem = fast_gov ? 16 : 12;
            }
        }

        if (out_drafted) *out_drafted = M - 1;
        return n_acc;
    }

    // One override for the two opt-in HIP cards (they never run in the same process): R9700 (gfx1201) or Strix Halo (gfx1151). Everything else returns 0 at once.
    int dspark_spec_step_sampled(
        int slot, int32_t anchor_tok, int anchor_pos, int max_emit,
        float temperature, int top_k, float top_p, float min_p,
        uint64_t rng_seed, uint64_t rng_offset,
        int32_t* out_emitted, int* out_drafted, std::string& err) override {
        if (r9700_) {
            return dspark_spec_step_sampled_r9700(slot, anchor_tok, anchor_pos, max_emit, temperature, top_k, top_p, min_p,
                                                  rng_seed, rng_offset, out_emitted, out_drafted, err);
        }
        if (!halo_ || !halo_->cfg.sampled_tree || !has_dspark_ || max_emit <= 0 || out_emitted == nullptr) return 0;
        return dspark_spec_step_halo(slot, anchor_tok, anchor_pos, max_emit,
                                     /*sampled=*/true, temperature, top_k, top_p, min_p, rng_seed, rng_offset,
                                     out_emitted, out_drafted, err);
    }

    // The shared serve loop's one batched multi-slot hook (ink_backend.h) -> the R9700 or the Strix Halo step (their own argument order below).
    int dspark_spec_step_batched_greedy(
        int B, const int* slots, const int32_t* anchor_toks, const int* anchor_pos, const int* max_emits,
        int max_stride, int32_t* out_emitted, int* out_n_emit, int* out_drafted, std::string& err) override {
        if (r9700_) {
            return dspark_spec_step_batched_r9700(slots, anchor_toks, anchor_pos, max_emits, B,
                                                  out_emitted, out_n_emit, out_drafted, max_stride, err);
        }
        if (halo_) {
            return dspark_spec_step_batched_halo(slots, anchor_toks, anchor_pos, max_emits, B,
                                                 out_emitted, out_n_emit, out_drafted, max_stride, err);
        }
        return 0;
    }

    // Strix Halo (gfx1151) multi-slot batched speculative step; reached through dspark_spec_step_batched_greedy() below.
    int dspark_spec_step_batched_halo(
        const int* slots,
        const int32_t* anchor_toks,
        const int* anchor_pos,
        const int* max_emit,
        int n_slots,
        int32_t* out_emitted,
        int* out_n_emit,
        int* out_drafted,
        int max_stride,
        std::string& err) {
        if (!halo_ || !halo_->cfg.c64_spec || halo_->cfg.exact_mode || !has_dspark_ ||
            n_slots < 2 || n_slots > max_slots_ || max_stride < 2) return 0;
        if (halo_->c64_cool > 0) {
            --halo_->c64_cool;
            return 0;
        }
        if (static_cast<int>(dspark_qkv_.size()) != dspark_cfg_.n_layers ||
            dspark_qkv_[0].dev_ptr == nullptr || dspark_gu_[0].dev_ptr == nullptr) return 0;
        for (bool ok_l : layer_all_gpu_) if (!ok_l) return 0;

        const int K = std::min(halo_->cfg.c64_draft_k, std::min(max_stride - 1, 2));
        const int L = K + 1;  // 3 tokens per slot -> B = n_slots * 3 (<= 192 for C64!)
        for (int i = 0; i < n_slots; ++i) {
            const int s = slots[i];
            if (s < 0 || s >= max_slots_ || !slots_[s].allocated) return 0;
            if (max_emit[i] < 2 || anchor_pos[i] < 1 || slots_[s].dspark_len < anchor_pos[i] ||
                anchor_pos[i] + L + 2 >= slots_[s].max_ctx) return 0;
        }

        const int B_tot = n_slots * L;
        const int D = dspark_cfg_.hidden;
        const int H = dspark_cfg_.n_head;
        const int KV = dspark_cfg_.n_kv;
        const int hd = dspark_cfg_.head_dim;
        const int q_dim = H * hd;
        const int kv_dim = KV * hd;
        const int inter = dspark_cfg_.inter;
        const int V = c_.vocab_unpadded;

        if (!ensure_batch_scratch(std::max(B_tot, 64), err)) return 0;
        // Ensure DSpark KV pointer tables are fresh for all active slots
        bool ptrs_changed = false;
        for (int i = 0; i < n_slots; ++i) {
            auto& sl = slots_[slots[i]];
            const int old_cap = sl.dspark_cap;
            if (!ensure_dspark_slot_cap(sl, anchor_pos[i] + L + 4, err)) return 0;
            if (sl.dspark_cap != old_cap) ptrs_changed = true;
        }
        if (!d_ds_k_ptrs_[0].dev_ptr || ptrs_changed) {
            std::vector<uint16_t*> pt(max_slots_, nullptr);
            for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
                for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_k[il].dev_ptr);
                if (!d_ds_k_ptrs_[il].dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_k_ptrs_[il], max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds k ptrs", err)) return 0;
                (void)hipMemcpyAsync(d_ds_k_ptrs_[il].dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
                for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_v[il].dev_ptr);
                if (!d_ds_v_ptrs_[il].dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_v_ptrs_[il], max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds v ptrs", err)) return 0;
                (void)hipMemcpyAsync(d_ds_v_ptrs_[il].dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
            }
            for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_frnn.dev_ptr);
            if (!d_ds_frnn_ptrs_.dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_frnn_ptrs_, max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds frnn ptrs", err)) return 0;
            (void)hipMemcpyAsync(d_ds_frnn_ptrs_.dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
            ++dspark_ptr_gen_;
        }

        // ---- STAGE 1: Batched 3-Layer DSpark Draft across ALL n_slots in ONE pass (~2.5ms + ~8ms unembed!) ----
        std::vector<int32_t> h_pos_all(B_tot);
        std::vector<int32_t> h_want_draft(n_slots * K);
        for (int i = 0; i < n_slots; ++i) {
            for (int j = 0; j < L; ++j) h_pos_all[i * L + j] = anchor_pos[i] + j;
            for (int j = 0; j < K; ++j) h_want_draft[i * K + j] = i * L + 1 + j;
        }
        (void)hipMemcpyAsync(sc_tok_ids_.dev_ptr, anchor_toks, n_slots * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_slot_ids_.dev_ptr, slots, n_slots * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_grp_slot_.dev_ptr, anchor_pos, n_slots * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_pos_.dev_ptr, h_pos_all.data(), B_tot * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_want_idx_.dev_ptr, h_want_draft.data(), n_slots * K * 4, hipMemcpyHostToDevice, stream_);

        float* cur = reinterpret_cast<float*>(sc_cur_.dev_ptr);
        float* h   = reinterpret_cast<float*>(sc_in0_.dev_ptr);
        float* q   = reinterpret_cast<float*>(sc_q_.dev_ptr);
        float* kd  = reinterpret_cast<float*>(sc_k_raw_.dev_ptr);
        float* vd  = reinterpret_cast<float*>(sc_v_raw_.dev_ptr);
        float* ao  = reinterpret_cast<float*>(sc_attn_out_.dev_ptr);
        float* qkv_cat = reinterpret_cast<float*>(sc_qkvrg_out_.dev_ptr);
        float* gu_cat  = reinterpret_cast<float*>(sc_msgs_.dev_ptr);      // >= B_tot * 4 * D >= B_tot * 2 * inter!
        float* mg      = reinterpret_cast<float*>(sc_mx3_.dev_ptr);       // >= B_tot * 3 * D >= B_tot * inter!

        const auto& emb_pk = packed_trunk_.at("model.llm.embed.weight");
        k_embed_lookup<<<n_slots, 256, 0, stream_>>>(
            emb_pk.buf.dev_ptr, emb_pk.info.fmt, static_cast<int>(emb_pk.info.rows()),
            f32_ptr("model.llm.embed_norm.weight"),
            reinterpret_cast<const int32_t*>(sc_tok_ids_.dev_ptr), nullptr, nullptr,
            h, n_slots, D, c_.rms_eps);
        k_dspark_interleave_masks_halo<<<(B_tot * D + 255) / 256, 256, 0, stream_>>>(
            h, reinterpret_cast<const float*>(dspark_f32_.at("mask_embed").dev_ptr),
            cur, n_slots, L, D);

        for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
            const std::string p = "layers." + std::to_string(il);
            k_rms_norm_rows<<<B_tot, 256, 0, stream_>>>(cur, ds_f32(p + ".input_layernorm.weight"), h, B_tot, D, dspark_cfg_.rms_eps);
            launch_bf16_opt(reinterpret_cast<const uint16_t*>(dspark_qkv_[il].dev_ptr), h, nullptr, qkv_cat, B_tot, q_dim + 2 * kv_dim, D);
            k_dspark_split_qkv_norm_rope_multi_halo<<<dim3(H + 2 * KV, B_tot), 128, 0, stream_>>>(
                qkv_cat, ds_f32(p + ".self_attn.q_norm.weight"), ds_f32(p + ".self_attn.k_norm.weight"),
                reinterpret_cast<const int32_t*>(sc_pos_.dev_ptr), q, kd, vd, B_tot, H, KV, hd,
                dspark_cfg_.rms_eps, dspark_cfg_.rope_theta);
            const int swa_w = dspark_cfg_.is_swa[il] ? dspark_cfg_.swa_win : 0;
            k_dspark_block_attn_multi_halo<<<dim3((H + 3) / 4, B_tot), 128, 0, stream_>>>(
                q, reinterpret_cast<uint16_t* const*>(d_ds_k_ptrs_[il].dev_ptr),
                reinterpret_cast<uint16_t* const*>(d_ds_v_ptrs_[il].dev_ptr),
                kd, vd, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                reinterpret_cast<const int32_t*>(sc_grp_slot_.dev_ptr), ao, n_slots, L, H, KV, swa_w);
            launch_bf16_opt(ds_bf16(p + ".self_attn.o_proj.weight"), ao, nullptr, h, B_tot, D, q_dim);
            k_vec_add<<<(B_tot * D + 255) / 256, 256, 0, stream_>>>(cur, h, cur, B_tot * D);

            k_rms_norm_rows<<<B_tot, 256, 0, stream_>>>(cur, ds_f32(p + ".post_attention_layernorm.weight"), h, B_tot, D, dspark_cfg_.rms_eps);
            launch_bf16_opt(reinterpret_cast<const uint16_t*>(dspark_gu_[il].dev_ptr), h, nullptr, gu_cat, B_tot, 2 * inter, D);
            k_swiglu_split_f32<<<(B_tot * inter + 255) / 256, 256, 0, stream_>>>(gu_cat, mg, B_tot, inter);
            launch_bf16_opt(ds_bf16(p + ".mlp.down_proj.weight"), mg, nullptr, h, B_tot, D, inter);
            k_vec_add<<<(B_tot * D + 255) / 256, 256, 0, stream_>>>(cur, h, cur, B_tot * D);
        }
        k_rms_norm_rows<<<B_tot, 256, 0, stream_>>>(cur, ds_f32("norm.weight"), cur, B_tot, D, dspark_cfg_.rms_eps);

        const int n_draft_rows = n_slots * K;
        const size_t dl_bytes = static_cast<size_t>(n_draft_rows) * V * sizeof(float);
        if (sc_logits_.bytes < dl_bytes) {
            invalidate_graph();
            free_gpu_buffer(sc_logits_);
            if (!hip_ok(alloc_gpu_buffer(sc_logits_, dl_bytes, mem_info_.is_uma), "bspec draft logits", err)) return 0;
        }
        const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
        k_halo_unembed_wmma_softcap<<<dim3((V + 63) / 64, (n_draft_rows + 63) / 64), 256, 0, stream_>>>(
            unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
            cur, reinterpret_cast<const int32_t*>(sc_want_idx_.dev_ptr),
            reinterpret_cast<float*>(sc_logits_.dev_ptr), n_draft_rows, V, D, 0.0f);
        k_logits_argmax_rows_halo<<<n_draft_rows, 256, 0, stream_>>>(
            reinterpret_cast<const float*>(sc_logits_.dev_ptr),
            reinterpret_cast<int32_t*>(sc_grp_tok_.dev_ptr), n_draft_rows, V);

        std::vector<int32_t> h_draft_ids(n_draft_rows);
        if (!hip_ok(hipMemcpyAsync(h_draft_ids.data(), sc_grp_tok_.dev_ptr, n_draft_rows * 4, hipMemcpyDeviceToHost, stream_), "bspec ids D2H", err) ||
            !hip_ok(hipStreamSynchronize(stream_), "bspec draft sync", err)) return 0;

        // Optional WS7 PLD override per slot when prompt/generation suffix has an exact n-gram match!
        if (halo_->cfg.pld) {
            for (int i = 0; i < n_slots; ++i) {
                const int s = slots[i];
                if (s < static_cast<int>(halo_->pld.size())) {
                    int32_t pld_c[4]{};
                    if (halo_->pld[s].match_suffix(anchor_pos[i], anchor_toks[i], K, pld_c) == K) {
                        for (int j = 0; j < K; ++j) h_draft_ids[i * K + j] = pld_c[j];
                    }
                }
            }
        }

        // ---- STAGE 2: Snapshot all n_slots + ONE 48-Visit Batched Verify (B = n_slots * L) ----
        // Uses on-GPU k_logits_argmax_rows_halo (768 B D2H instead of 77.2 MB D2H + CPU argmax!)
        for (int i = 0; i < n_slots; ++i) snapshot_slot(slots[i]);

        StepBatch vbatch;
        vbatch.capture_taps = true;
        for (int i = 0; i < n_slots; ++i) {
            const int s = slots[i];
            const int p0 = anchor_pos[i];
            vbatch.push(s, p0, anchor_toks[i], true);
            for (int j = 0; j < K; ++j) {
                vbatch.push(s, p0 + 1 + j, h_draft_ids[i * K + j], true);
            }
        }
        std::vector<int32_t> h_vargmax(B_tot, 0);
        if (!forward_batch_chunk(vbatch, nullptr, nullptr, err, nullptr, h_vargmax.data())) return -1;

        // ---- STAGE 3: Exact Greedy Walk per Slot + Rollback Rejected Suffixes! ----
        int tot_emit = 0;
        for (int i = 0; i < n_slots; ++i) {
            const int s = slots[i];
            const int cap = std::min(max_emit[i], std::min(L, max_stride));
            int n_em = 0;
            for (int j = 0; j < cap; ++j) {
                const int32_t best = h_vargmax[i * L + j];
                out_emitted[i * max_stride + n_em] = best;
                ++n_em;
                if (j < K && best != h_draft_ids[i * K + j]) break;
            }
            out_n_emit[i] = n_em;
            out_drafted[i] = K;
            tot_emit += n_em;
            if (n_em < L) {
                rollback_slot(s, anchor_pos[i] + n_em);
            } else {
                slots_[s].has_snap = false;
                slots_[s].sconv_rec_n = 0;
            }
            if (halo_->cfg.pld && s < static_cast<int>(halo_->pld.size())) {
                halo_->pld[s].record(&anchor_toks[i], 1, anchor_pos[i]);
                if (n_em > 1) halo_->pld[s].record(&out_emitted[i * max_stride], n_em - 1, anchor_pos[i] + 1);
            }
        }
        const float mean_emit = static_cast<float>(tot_emit) / static_cast<float>(n_slots);
        halo_->c64_ema_emit = 0.75f * halo_->c64_ema_emit + 0.25f * mean_emit;
        if (halo_->c64_ema_emit < 1.45f) halo_->c64_cool = 32;
        return tot_emit;
    }

    // Opt-in R9700 On-GPU Lossless Multi-Branch Stochastic Speculative Step (temperature > 0, zero full-vocab D2H!)
    int dspark_spec_step_sampled_r9700(
        int slot, int32_t anchor_tok, int anchor_pos, int max_emit,
        float temperature, int top_k, float top_p, float min_p,
        uint64_t rng_seed, uint64_t rng_offset,
        int32_t* out_emitted, int* out_drafted, std::string& err) {
        if (!r9700_ || !r9700_->cfg.spec_opt || !has_dspark_ || max_emit <= 0 || !out_emitted) return 0;
        if (temperature <= 0.0f || top_k > 128) return 0;
        if (slot < 0 || slot >= max_slots_ || !slots_[slot].allocated) return 0;
        auto& sl = slots_[slot];
        if (anchor_pos < 1 || sl.dspark_len < anchor_pos || anchor_pos + kTreeMaxM >= sl.max_ctx) return 0;
        if (c_.head_dim > 128 || c_.d_rel > 16 || (c_.rel_extent & 3) != 0) return 0;
        if (static_cast<int>(dspark_qkv_.size()) != dspark_cfg_.n_layers ||
            dspark_qkv_[0].dev_ptr == nullptr || dspark_gu_[0].dev_ptr == nullptr) return 0;
        for (bool ok_l : layer_all_gpu_) if (!ok_l) return 0;
        if (sl.tree_cool_rem > 0) {
            --sl.tree_cool_rem;
            sl.dspark_skip_rem = std::max(sl.dspark_skip_rem, 1);
            return 0;
        }

        const int D = dspark_cfg_.hidden;
        const int H = dspark_cfg_.n_head;
        const int KV = dspark_cfg_.n_kv;
        const int hd = dspark_cfg_.head_dim;
        const int kv_dim = KV * hd;
        const int q_dim = H * hd;
        const int inter = dspark_cfg_.inter;
        const int B_ds = dspark_cfg_.block_size;

        if (!ensure_dspark_scratch(B_ds, D, q_dim, kv_dim, inter, err)) return 0;
        if (!ensure_batch_scratch(kTreeMaxM, err)) return 0;
        if (!ensure_tree_scratch(err)) return 0;
        if (!sl.sconv_snap_k.dev_ptr) {
            const int trunk_kvd = c_.n_kv * c_.head_dim;
            const size_t kv_one = 3u * trunk_kvd * sizeof(uint16_t);
            const size_t h_one  = 3u * c_.hidden * sizeof(uint16_t);
            const size_t kv_rec = 8u * trunk_kvd * sizeof(uint16_t);
            const size_t h_rec  = 8u * c_.hidden * sizeof(uint16_t);
            if (!hip_ok(alloc_gpu_buffer(sl.sconv_snap_k, static_cast<size_t>(c_.n_visits) * kv_one, false), "st snap k", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_v, static_cast<size_t>(c_.n_visits) * kv_one, false), "st snap v", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_attn, static_cast<size_t>(c_.n_visits) * h_one, false), "st snap a", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_mlp, static_cast<size_t>(c_.n_visits) * h_one, false), "st snap m", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_k, static_cast<size_t>(c_.n_visits) * kv_rec, false), "st rec k", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_v, static_cast<size_t>(c_.n_visits) * kv_rec, false), "st rec v", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_attn, static_cast<size_t>(c_.n_visits) * h_rec, false), "st rec a", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_mlp, static_cast<size_t>(c_.n_visits) * h_rec, false), "st rec m", err)) {
                return 0;
            }
        }
        const int old_ds_cap = sl.dspark_cap;
        if (!ensure_dspark_slot_cap(sl, anchor_pos + kTreeMaxM, err)) return 0;
        if (!d_ds_k_ptrs_[0].dev_ptr || sl.dspark_cap != old_ds_cap) {
            std::vector<uint16_t*> pt(max_slots_, nullptr);
            for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
                for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_k[il].dev_ptr);
                if (!d_ds_k_ptrs_[il].dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_k_ptrs_[il], max_slots_ * sizeof(uint16_t*), false), "st ds k", err)) return 0;
                (void)hipMemcpyAsync(d_ds_k_ptrs_[il].dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
                for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_v[il].dev_ptr);
                if (!d_ds_v_ptrs_[il].dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_v_ptrs_[il], max_slots_ * sizeof(uint16_t*), false), "st ds v", err)) return 0;
                (void)hipMemcpyAsync(d_ds_v_ptrs_[il].dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
            }
            for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_frnn.dev_ptr);
            if (!d_ds_frnn_ptrs_.dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_frnn_ptrs_, max_slots_ * sizeof(uint16_t*), false), "st ds f", err)) return 0;
            (void)hipMemcpyAsync(d_ds_frnn_ptrs_.dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
            ++dspark_ptr_gen_;
        }

        // Reuse the same beam draft graph as greedy! (If not captured yet, run a quick greedy beam draft launch)
        int32_t* d_hdr = reinterpret_cast<int32_t*>(d_dspark_toks_.dev_ptr);
        const int32_t h_in[2] = {anchor_pos, anchor_tok};
        if (!hip_ok(hipMemcpyAsync(d_hdr, h_in, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream_), "st beam hdr", err)) return 0;
        if (graph_beam_draft_exec_ == nullptr || beam_graph_slot_ != slot || beam_graph_gen_ != dspark_ptr_gen_) {
            // Fall back once if beam graph not yet initialized; build it cleanly now!
            const int rank = dspark_cfg_.markov_rank;
            if (graph_beam_draft_exec_) { (void)hipGraphExecDestroy(graph_beam_draft_exec_); graph_beam_draft_exec_ = nullptr; }
            if (!hip_ok(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal), "st beam cap begin", err)) return 0;
            const auto& emb_pk = packed_trunk_.at("model.llm.embed.weight");
            k_embed_lookup<<<1, 256, 0, stream_>>>(
                emb_pk.buf.dev_ptr, emb_pk.info.fmt, static_cast<int>(emb_pk.info.rows()),
                f32_ptr("model.llm.embed_norm.weight"), d_hdr + 1, nullptr, nullptr,
                reinterpret_cast<float*>(ds_cur_.dev_ptr), 1, D, c_.rms_eps);
            k_fill_dspark_masks<<<((B_ds - 1) * D + 255) / 256, 256, 0, stream_>>>(
                reinterpret_cast<const float*>(dspark_f32_.at("mask_embed").dev_ptr),
                reinterpret_cast<float*>(ds_cur_.dev_ptr) + D, B_ds - 1, D);
            float* cur = reinterpret_cast<float*>(ds_cur_.dev_ptr);
            float* res = reinterpret_cast<float*>(ds_res_.dev_ptr);
            float* h   = reinterpret_cast<float*>(ds_h_.dev_ptr);
            float* q   = reinterpret_cast<float*>(ds_q_.dev_ptr);
            float* kd  = reinterpret_cast<float*>(ds_k_.dev_ptr);
            float* vd  = reinterpret_cast<float*>(ds_v_.dev_ptr);
            float* ao  = reinterpret_cast<float*>(ds_ao_.dev_ptr);
            float* mg  = reinterpret_cast<float*>(ds_mg_.dev_ptr);
            float* qkv_cat = reinterpret_cast<float*>(ds_qkv_.dev_ptr);
            float* gu_cat  = reinterpret_cast<float*>(ds_gu_.dev_ptr);
            for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
                const std::string p = "layers." + std::to_string(il);
                k_rms_norm_rows<<<B_ds, 256, 0, stream_>>>(cur, ds_f32(p + ".input_layernorm.weight"), h, B_ds, D, dspark_cfg_.rms_eps);
                launch_bf16_opt(reinterpret_cast<const uint16_t*>(dspark_qkv_[il].dev_ptr), h, nullptr, qkv_cat, B_ds, q_dim + 2 * kv_dim, D);
                k_dspark_split_qkv_norm_rope<<<dim3(H + 2 * KV, B_ds), 128, 0, stream_>>>(
                    qkv_cat, ds_f32(p + ".self_attn.q_norm.weight"), ds_f32(p + ".self_attn.k_norm.weight"),
                    d_hdr, q, kd, vd, B_ds, H, KV, hd, dspark_cfg_.rms_eps, dspark_cfg_.rope_theta);
                const int swa_w = dspark_cfg_.is_swa[il] ? dspark_cfg_.swa_win : 0;
                k_dspark_block_attn_dyn<<<dim3((H + 3) / 4, B_ds), 128, 0, stream_>>>(
                    q, reinterpret_cast<const uint16_t*>(sl.dspark_k[il].dev_ptr),
                    reinterpret_cast<const uint16_t*>(sl.dspark_v[il].dev_ptr),
                    kd, vd, d_hdr, ao, B_ds, H, KV, swa_w);
                launch_bf16_opt(ds_bf16(p + ".self_attn.o_proj.weight"), ao, nullptr, h, B_ds, D, q_dim);
                k_vec_add<<<(B_ds * D + 255) / 256, 256, 0, stream_>>>(cur, h, cur, B_ds * D);
                k_rms_norm_rows<<<B_ds, 256, 0, stream_>>>(cur, ds_f32(p + ".post_attention_layernorm.weight"), h, B_ds, D, dspark_cfg_.rms_eps);
                launch_bf16_opt(reinterpret_cast<const uint16_t*>(dspark_gu_[il].dev_ptr), h, nullptr, gu_cat, B_ds, 2 * inter, D);
                k_swiglu_split_f32<<<(B_ds * inter + 255) / 256, 256, 0, stream_>>>(gu_cat, mg, B_ds, inter);
                launch_bf16_opt(ds_bf16(p + ".mlp.down_proj.weight"), mg, nullptr, h, B_ds, D, inter);
                k_vec_add<<<(B_ds * D + 255) / 256, 256, 0, stream_>>>(cur, h, cur, B_ds * D);
            }
            k_rms_norm_rows<<<B_ds, 256, 0, stream_>>>(cur, ds_f32("norm.weight"), cur, B_ds, D, dspark_cfg_.rms_eps);
            k_dspark_load_frnn_zero<<<(std::max(D, rank) + 255) / 256, 256, 0, stream_>>>(
                reinterpret_cast<const uint16_t*>(sl.dspark_frnn.dev_ptr), d_hdr,
                res, reinterpret_cast<float*>(d_beam_st_a_.dev_ptr), D, rank);
            const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
            const int V = c_.vocab_unpadded;
            constexpr int kScreenBlks = 256;
            constexpr int kNumCand = kScreenBlks * 2;
            if (r9700_->d_screen_q4.dev_ptr != nullptr && r9700_->screen_q4_vocab > 0 && D == 2304) {
                r9700::k_r9700_dspark_screen_int4<<<kScreenBlks, 256, 0, stream_>>>(
                    r9700_->d_screen_q4.dev_ptr, reinterpret_cast<const half_t*>(r9700_->d_screen_sc64.dev_ptr),
                    cur + D, reinterpret_cast<float*>(d_dspark_cand_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_dspark_cand_i_.dev_ptr), kBeamMaxSteps, D, r9700_->screen_q4_vocab);
            } else {
                k5_dspark_base_top2_screen<<<kScreenBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    cur + D, reinterpret_cast<float*>(d_dspark_cand_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_dspark_cand_i_.dev_ptr), kBeamMaxSteps, D, V);
            }
            BeamTreeNode* d_pool = reinterpret_cast<BeamTreeNode*>(d_beam_pool_.dev_ptr);
            int32_t* d_cnt  = reinterpret_cast<int32_t*>(d_beam_cnt_.dev_ptr);
            int32_t* d_btok = reinterpret_cast<int32_t*>(d_beam_tok_.dev_ptr);
            int32_t* d_bnod = reinterpret_cast<int32_t*>(d_beam_node_.dev_ptr);
            float*   d_blp  = reinterpret_cast<float*>(d_beam_lp_.dev_ptr);
            float*   d_sta  = reinterpret_cast<float*>(d_beam_st_a_.dev_ptr);
            float*   d_stb  = reinterpret_cast<float*>(d_beam_st_b_.dev_ptr);
            float*   d_lat  = reinterpret_cast<float*>(d_beam_lat_.dev_ptr);
            float*   d_cor  = reinterpret_cast<float*>(d_beam_corr_.dev_ptr);
            float*   d_sco  = reinterpret_cast<float*>(d_beam_scores_.dev_ptr);
            k5_beam_init<<<1, 32, 0, stream_>>>(d_hdr, d_pool, d_cnt, d_btok, d_bnod, d_blp);
            for (int step = 1; step <= kBeamMaxSteps; ++step) {
                const int w_in = (step == 1) ? 1 : kBeamW;
                k5_beam_markov_proj_bf16<<<dim3((rank + 7) / 8, w_in), 256, 0, stream_>>>(
                    d_btok, d_sta, d_stb, d_lat, cur + static_cast<size_t>(step) * D, res,
                    ds_f32("markov_head.markov_w1.weight"), ds_bf16("markov_head.rnn_proj.weight"),
                    ds_f32("markov_head.rnn_proj.bias"), D, rank);
                k5_beam_markov_corr_bf16<<<dim3((D + 7) / 8, w_in), 256, 0, stream_>>>(
                    d_lat, ds_bf16("markov_head.hidden_out.weight"), ds_f32("markov_head.hidden_out.bias"), d_cor, D, rank);
                k5_beam_cand_scores<<<(kNumCand + 7) / 8, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    reinterpret_cast<const float*>(d_dspark_cand_v_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                    reinterpret_cast<const int32_t*>(d_dspark_cand_i_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                    d_cor, d_sco, w_in, kNumCand, D, V);
                k5_beam_select_step<<<1, 256, 0, stream_>>>(
                    d_sco, reinterpret_cast<const int32_t*>(d_dspark_cand_i_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                    d_stb, d_sta, d_btok, d_bnod, d_blp, d_pool, d_cnt, w_in, kNumCand, step, rank, c_.logit_softcap);
            }
            hipGraph_t g = nullptr;
            if (!hip_ok(hipStreamEndCapture(stream_, &g), "st beam cap end", err)) return 0;
            hipError_t ie = hipGraphInstantiate(&graph_beam_draft_exec_, g, nullptr, nullptr, 0);
            (void)hipGraphDestroy(g);
            if (!hip_ok(ie, "st beam inst", err)) return 0;
            beam_graph_slot_ = slot;
            beam_graph_gen_ = dspark_ptr_gen_;
        }
        if (!hip_ok(hipGraphLaunch(graph_beam_draft_exec_, stream_), "st beam launch", err)) return 0;

        BeamTreeNode h_pool[kTreePoolMax];
        int32_t h_cnt = 0;
        if (!hip_ok(hipMemcpyAsync(h_pool, d_beam_pool_.dev_ptr, sizeof(h_pool), hipMemcpyDeviceToHost, stream_), "st pool D2H", err) ||
            !hip_ok(hipMemcpyAsync(&h_cnt, d_beam_cnt_.dev_ptr, sizeof(int32_t), hipMemcpyDeviceToHost, stream_), "st cnt D2H", err) ||
            !hip_ok(hipStreamSynchronize(stream_), "st beam sync", err)) return 0;
        h_cnt = std::max(1, std::min(h_cnt, kTreePoolMax));

        int32_t t_tok[kTreeMaxM], t_par[kTreeMaxM], t_dep[kTreeMaxM];
        float t_prob[kTreeMaxM];
        t_tok[0] = anchor_tok; t_par[0] = -1; t_dep[0] = 0; t_prob[0] = 1.0f;
        const bool use_r9700_tree = !r9700_->cfg.exact;
        const int max_depth_allowed = std::min(use_r9700_tree ? 11 : kBeamMaxSteps, max_emit - 1);
        int pool_to_tree[kTreePoolMax];
        for (int i = 0; i < kTreePoolMax; ++i) pool_to_tree[i] = -1;
        pool_to_tree[0] = 0;
        int n_sel = 1;
        const int kMaxTreeSel = 12;
        if (use_r9700_tree && slot < static_cast<int>(r9700_->pld.size())) {
            int32_t pld_cont[16];
            const int n_pld = r9700_->pld[slot].find_continuation(anchor_pos, anchor_tok, std::min(6, max_depth_allowed), pld_cont);
            if (n_pld >= 3) {
                int par_idx = 0; float pp = 0.72f;
                for (int k = 0; k < n_pld && n_sel < kMaxTreeSel; ++k) {
                    t_tok[n_sel] = pld_cont[k]; t_par[n_sel] = par_idx; t_dep[n_sel] = k + 1; t_prob[n_sel] = pp;
                    par_idx = n_sel; pp *= 0.85f; ++n_sel;
                }
            }
        }
        while (n_sel < kMaxTreeSel) {
            int best_p = -1; float best_lp = -1e29f;
            for (int i = 1; i < h_cnt; ++i) {
                if (pool_to_tree[i] >= 0 || h_pool[i].depth > max_depth_allowed) continue;
                const int par_i = h_pool[i].parent;
                if (par_i < 0 || par_i >= h_cnt || pool_to_tree[par_i] < 0) continue;
                if (h_pool[i].cum_lp > best_lp) { best_lp = h_pool[i].cum_lp; best_p = i; }
            }
            if (best_p < 0) break;
            const int par_t = pool_to_tree[h_pool[best_p].parent];
            int dup = -1;
            for (int j = 1; j < n_sel; ++j) if (t_par[j] == par_t && t_tok[j] == h_pool[best_p].tok) { dup = j; break; }
            if (dup >= 0) { pool_to_tree[best_p] = dup; continue; }
            pool_to_tree[best_p] = n_sel;
            t_tok[n_sel] = h_pool[best_p].tok; t_par[n_sel] = par_t; t_dep[n_sel] = h_pool[best_p].depth;
            t_prob[n_sel] = std::exp(std::max(-40.0f, std::min(0.0f, h_pool[best_p].cum_lp)));
            ++n_sel;
        }
        static const int kCandMs[] = {2, 3, 4, 5, 6, 8, 10, 12};
        int M = 1; double best_score = use_r9700_tree ? 1.00 : 0.88; double best_cost = 1.0;
        for (int cm : kCandMs) {
            if (cm > n_sel) continue;
            double ea = 1.0; for (int i = 1; i < cm; ++i) ea += static_cast<double>(t_prob[i]);
            const double cost = use_r9700_tree
                ? (0.78 + 5.60 * (1.0 - std::pow(15.0 / 16.0, static_cast<double>(cm))))
                : (1.0 + 4.2 * (1.0 - std::pow(15.0 / 16.0, static_cast<double>(cm))));
            if (ea / cost > best_score) { best_score = ea / cost; M = cm; best_cost = cost; }
        }
        if (M < 2) {
            sl.tree_ema_gain = 0.80f * sl.tree_ema_gain + 0.20f * 0.65f;
            if (sl.tree_ema_gain < (use_r9700_tree ? 0.94f : 0.82f)) sl.tree_cool_rem = use_r9700_tree ? 16 : 10;
            sl.dspark_skip_rem = std::max(sl.dspark_skip_rem, 1);
            return 0;
        }

        TreeMetaDev h_tmeta{};
        h_tmeta.base_pos = anchor_pos; h_tmeta.slot = slot;
        int max_dep = 0;
        int32_t h_sids[kTreeMaxM], h_pos[kTreeMaxM], h_img[kTreeMaxM];
        for (int m = 0; m < M; ++m) {
            const int a1 = t_par[m], a2 = (a1 >= 0) ? t_par[a1] : (a1 - 1), a3 = (a2 >= 0) ? t_par[a2] : (a2 - 1);
            h_tmeta.anc1[m] = a1; h_tmeta.anc2[m] = a2; h_tmeta.anc3[m] = a3;
            uint32_t msk = (1u << m); int p = a1;
            while (p >= 0) { msk |= (1u << p); p = t_par[p]; }
            h_tmeta.mask[m] = msk; h_sids[m] = slot; h_pos[m] = anchor_pos + t_dep[m]; h_img[m] = -1;
            max_dep = std::max(max_dep, t_dep[m]);
        }
        for (int d = 0; d <= max_dep; ++d) {
            const int p = anchor_pos + d;
            for (auto& pool : swa_pools_) if (!pool.ensure_page(slot, (p % swa_ring_) >> 6, stream_, err)) return 0;
            for (auto& pool : glob_pools_) if (!pool.ensure_page(slot, p >> 6, stream_, err)) return 0;
        }
        for (auto& p : swa_pools_) if (!p.sync_pt(stream_, err)) return 0;
        for (auto& p : glob_pools_) if (!p.sync_pt(stream_, err)) return 0;
        uint64_t kv_gen_sum = (dspark_ptr_gen_ ^ (r9700_ ? (r9700_attn_tier(sl.seq_len) << 58) : 0ULL)) ^ r9700_scratch_gen_mix();
        for (const auto& p : swa_pools_) kv_gen_sum += p.pool_gen;
        for (const auto& p : glob_pools_) kv_gen_sum += p.pool_gen;
        if (kv_gen_sum != tree_kv_desc_gen_) {
            std::vector<KvVisitDesc> h_descs(c_.n_visits);
            for (int v = 0; v < c_.n_visits; ++v) {
                const int ip = (v < c_.core_start) ? v
                    : ((v < c_.core_start + c_.num_passes * (c_.core_end - c_.core_start))
                        ? (c_.core_start + (v - c_.core_start) % (c_.core_end - c_.core_start))
                        : (c_.core_end + (v - c_.core_start - c_.num_passes * (c_.core_end - c_.core_start))));
                const bool is_swa = c_.is_swa[ip] != 0;
                const VisitKvPool& kvp = is_swa ? swa_pools_[c_.visit_kv_slot[v]] : glob_pools_[c_.visit_kv_slot[v]];
                h_descs[v] = {kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, reinterpret_cast<float*>(kvp.k_scales.dev_ptr),
                              reinterpret_cast<float*>(kvp.v_scales.dev_ptr), reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr),
                              kvp.max_pages_per_slot, is_swa ? swa_ring_ : 0};
            }
            if (!hip_ok(hipMemcpyAsync(d_tree_kv_descs_.dev_ptr, h_descs.data(), h_descs.size() * sizeof(KvVisitDesc), hipMemcpyHostToDevice, stream_), "st kv descs", err)) return 0;
            tree_kv_desc_gen_ = kv_gen_sum;
        }

        (void)hipMemcpyAsync(d_tree_meta_.dev_ptr, &h_tmeta, sizeof(TreeMetaDev), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_slot_ids_.dev_ptr, h_sids, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_pos_.dev_ptr, h_pos, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_tok_ids_.dev_ptr, t_tok, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_img_idx_.dev_ptr, h_img, M * 4, hipMemcpyHostToDevice, stream_);
        if (!forward_tree_verify(M, slot, kv_gen_sum, err, /*sampled_mode=*/true)) return 0;

        (void)hipMemcpyAsync(r9700_->d_st_tok.dev_ptr, t_tok, M * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(r9700_->d_st_par.dev_ptr, t_par, M * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(r9700_->d_st_qprob.dev_ptr, t_prob, M * sizeof(float), hipMemcpyHostToDevice, stream_);
        const uint64_t off_use = rng_offset ? rng_offset : (r9700_->rng_ctr[slot] += 64ULL);
        r9700::k_r9700_tree_verify_stochastic_walk<<<1, 32, 0, stream_>>>(
            reinterpret_cast<const float*>(r9700_->d_cand_val.dev_ptr),
            reinterpret_cast<const int32_t*>(r9700_->d_cand_idx.dev_ptr),
            r9700_->d_cand_fin.dev_ptr,
            reinterpret_cast<const int32_t*>(r9700_->d_st_tok.dev_ptr),
            reinterpret_cast<const int32_t*>(r9700_->d_st_par.dev_ptr),
            reinterpret_cast<const float*>(r9700_->d_st_qprob.dev_ptr),
            temperature, top_k, top_p, min_p, rng_seed, off_use, M, c_.vocab_unpadded, max_emit,
            reinterpret_cast<r9700::WinPath16*>(r9700_->d_winpath.dev_ptr));

        r9700::WinPath16 wp16{};
        if (!hip_ok(hipMemcpyAsync(&wp16, r9700_->d_winpath.dev_ptr, sizeof(r9700::WinPath16), hipMemcpyDeviceToHost, stream_), "st wp D2H", err) ||
            !hip_ok(hipStreamSynchronize(stream_), "st wp sync", err)) return 0;
        if (wp16.n_acc <= 0) {
            if (wp16.n_acc < 0) { err = "non-finite target logits in sampled tree verify"; return -1; }
            return 0;
        }
        const int n_acc = wp16.n_acc;
        for (int k = 0; k < n_acc; ++k) out_emitted[k] = wp16.emitted[k];

        const int trunk_kvd = c_.n_kv * c_.head_dim;
        const bool is_fp8 = (default_kv_dtype_ == KvDtype::FP8_E4M3);
        auto& r16 = r9700_->slot_rec16[slot];
        if (r16.cap < 16) {
            const size_t kv_r16 = 16u * static_cast<size_t>(trunk_kvd) * sizeof(uint16_t);
            const size_t h_r16  = 16u * static_cast<size_t>(c_.hidden) * sizeof(uint16_t);
            (void)alloc_gpu_buffer(r16.k, static_cast<size_t>(c_.n_visits) * kv_r16, false);
            (void)alloc_gpu_buffer(r16.v, static_cast<size_t>(c_.n_visits) * kv_r16, false);
            (void)alloc_gpu_buffer(r16.attn, static_cast<size_t>(c_.n_visits) * h_r16, false);
            (void)alloc_gpu_buffer(r16.mlp, static_cast<size_t>(c_.n_visits) * h_r16, false);
            r16.cap = 16;
        }
        r9700::k_r9700_sconv_commit_tree16_pair<<<dim3((trunk_kvd + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
            reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr), reinterpret_cast<uint16_t*>(sl.sconv_snap_k.dev_ptr),
            reinterpret_cast<uint16_t*>(r16.k.dev_ptr), reinterpret_cast<const uint16_t*>(d_tree_rec_k_.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr), reinterpret_cast<uint16_t*>(sl.sconv_snap_v.dev_ptr),
            reinterpret_cast<uint16_t*>(r16.v.dev_ptr), reinterpret_cast<const uint16_t*>(d_tree_rec_v_.dev_ptr),
            wp16, slot, max_slots_, c_.n_visits, 16, trunk_kvd);
        r9700::k_r9700_sconv_commit_tree16_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
            reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr), reinterpret_cast<uint16_t*>(sl.sconv_snap_attn.dev_ptr),
            reinterpret_cast<uint16_t*>(r16.attn.dev_ptr), reinterpret_cast<const uint16_t*>(d_tree_rec_attn_.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr), reinterpret_cast<uint16_t*>(sl.sconv_snap_mlp.dev_ptr),
            reinterpret_cast<uint16_t*>(r16.mlp.dev_ptr), reinterpret_cast<const uint16_t*>(d_tree_rec_mlp_.dev_ptr),
            wp16, slot, max_slots_, c_.n_visits, 16, c_.hidden);
        if (is_fp8) {
            r9700::k_r9700_kv_commit_tree16_all<true><<<dim3(n_acc, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr), reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                wp16, slot, anchor_pos, c_.n_visits, trunk_kvd);
        } else {
            r9700::k_r9700_kv_commit_tree16_all<false><<<dim3(n_acc, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr), reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                wp16, slot, anchor_pos, c_.n_visits, trunk_kvd);
        }
        r9700::k_r9700_gather_tree16_taps4<<<dim3((c_.hidden + 255) / 256, n_acc), 256, 0, stream_>>>(
            reinterpret_cast<const float*>(sc_taps_[0].dev_ptr), reinterpret_cast<const float*>(sc_taps_[1].dev_ptr),
            reinterpret_cast<const float*>(sc_taps_[2].dev_ptr), reinterpret_cast<const float*>(sc_taps_[3].dev_ptr),
            reinterpret_cast<float*>(r9700_->d_tree16_taps_win[0].dev_ptr), reinterpret_cast<float*>(r9700_->d_tree16_taps_win[1].dev_ptr),
            reinterpret_cast<float*>(r9700_->d_tree16_taps_win[2].dev_ptr), reinterpret_cast<float*>(r9700_->d_tree16_taps_win[3].dev_ptr),
            wp16, c_.hidden);
        k_fill_win_slot_pos<<<1, 32, 0, stream_>>>(
            reinterpret_cast<int32_t*>(sc_slot_ids_.dev_ptr), reinterpret_cast<int32_t*>(sc_pos_.dev_ptr), slot, anchor_pos, n_acc);
        launch_dspark_ctx_kernels_from(
            n_acc,
            reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[0].dev_ptr),
            reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[1].dev_ptr),
            reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[2].dev_ptr),
            reinterpret_cast<const float*>(r9700_->d_tree16_taps_win[3].dev_ptr));

        sl.seq_len = anchor_pos + n_acc;
        sl.dspark_len = anchor_pos + n_acc;
        sl.has_snap = true;
        sl.snap_seq_len = anchor_pos;
        sl.sconv_rec_n = std::max(n_acc, 9);  // trigger slot_rec16 on rollback!
        if (slot < static_cast<int>(r9700_->pld.size())) {
            r9700_->pld[slot].record(anchor_pos, anchor_tok);
            for (int k = 0; k < n_acc; ++k) r9700_->pld[slot].record(anchor_pos + 1 + k, out_emitted[k]);
        }
        const float realized = static_cast<float>(n_acc) / static_cast<float>(best_cost);
        sl.tree_ema_gain = 0.80f * sl.tree_ema_gain + 0.20f * realized;
        if (sl.tree_ema_gain < 0.78f) sl.tree_cool_rem = 10;
        if (out_drafted) *out_drafted = M - 1;
        return n_acc;
    }

    // Opt-in R9700 Multi-Slot Batched Speculative Step (C2..C64: DFlash 2 batch draft / PLD lookahead + 1-pass batched verify & rollback!)
    // The 0.2.23 batched multi-slot drafter step, copied unchanged from base 8db8753d5: PLD drafts, one batched verify through forward_batch_cand, ShortConv snapshot and rollback.
    // The default set (no fast kernel set) runs this one, as 0.2.23 did; the fast kernel set runs dspark_spec_step_batched_r9700 below. It needs the candidate rows (CAND).
    int dspark_spec_step_batched_r9700_023(
        const int* slots, const int32_t* anchor_toks, const int* anchor_pos, const int* max_emit,
        int n_slots, int32_t* out_emitted, int* out_n_emit, int* out_drafted,
        int max_stride, std::string& err) {
        if (!r9700_ || !r9700_->cfg.spec_opt || n_slots < 2 || max_stride < 2) return 0;
        if (r9700_->bspec_cool_rem > 0) {
            --r9700_->bspec_cool_rem;
            return 0;
        }
        // Require uniform K=1..2 lookahead across active slots when PLD hits >= 50% of slots!
        const int K = std::min(r9700_->cfg.bspec_k, std::min(max_stride - 1, 2));
        if (K < 1) return 0;
        for (int p = 0; p < n_slots; ++p) {
            const int s = slots[p];
            if (s < 0 || s >= max_slots_ || !slots_[s].allocated) return 0;
            if (max_emit[p] < 1 + K || anchor_pos[p] + 1 + K >= slots_[s].max_ctx) return 0;
        }
        std::vector<int32_t> drafts(static_cast<size_t>(n_slots) * K, 0);
        int hits = 0;
        for (int p = 0; p < n_slots; ++p) {
            const int s = slots[p];
            int32_t tmp[4]{};
            const int got = (s < static_cast<int>(r9700_->pld.size()))
                ? r9700_->pld[s].find_continuation(anchor_pos[p], anchor_toks[p], K, tmp) : 0;
            if (got >= 1) ++hits;
            for (int k = 0; k < K; ++k) drafts[static_cast<size_t>(p) * K + k] = (k < got) ? tmp[k] : anchor_toks[p];
        }
        if (hits * 2 < n_slots) return 0;  // fall back cleanly to M=1 graphed C64 decode when no PLD matches!

        const int L = 1 + K;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const int D = c_.hidden;
        if (!r9700_->ensure_bspec_cap(n_slots, c_.n_visits, kv_dim, D)) return 0;

        // 1. Snapshot all P slots' ShortConv state in 2 launches!
        std::vector<int32_t> h_slots(slots, slots + n_slots);
        (void)hipMemcpyAsync(r9700_->d_bspec_slots.dev_ptr, h_slots.data(), n_slots * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
        r9700::k_r9700_bspec_sconv_snapshot_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits, n_slots), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(d_sconv_k_all_.dev_ptr), reinterpret_cast<const uint16_t*>(d_sconv_v_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(r9700_->d_bspec_snap_k.dev_ptr), reinterpret_cast<uint16_t*>(r9700_->d_bspec_snap_v.dev_ptr),
            reinterpret_cast<const int32_t*>(r9700_->d_bspec_slots.dev_ptr), n_slots, max_slots_, c_.n_visits, kv_dim);
        r9700::k_r9700_bspec_sconv_snapshot_pair<<<dim3((D + 255) / 256, c_.n_visits, n_slots), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(d_sconv_attn_all_.dev_ptr), reinterpret_cast<const uint16_t*>(d_sconv_mlp_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(r9700_->d_bspec_snap_attn.dev_ptr), reinterpret_cast<uint16_t*>(r9700_->d_bspec_snap_mlp.dev_ptr),
            reinterpret_cast<const int32_t*>(r9700_->d_bspec_slots.dev_ptr), n_slots, max_slots_, c_.n_visits, D);

        // 2. Pack P * L contiguous slot-major StepBatch and run ONE batched verify via forward_batch_cand!
        StepBatch batch;
        batch.capture_taps = has_dspark_;
        for (int p = 0; p < n_slots; ++p) {
            batch.push(slots[p], anchor_pos[p], anchor_toks[p], true);
            for (int k = 0; k < K; ++k) {
                batch.push(slots[p], anchor_pos[p] + 1 + k, drafts[static_cast<size_t>(p) * K + k], true);
            }
        }
        if (batch_token_cap(batch) < n_slots * L) return 0;
        r9700_->bspec_rec_active = true;
        r9700_->bspec_rec_P = n_slots;
        r9700_->bspec_rec_L = L;
        CandRows cands;
        const bool ok = forward_batch_cand(batch, cands, err);
        r9700_->bspec_rec_active = false;
        if (!ok || cands.rows != n_slots * L) return -1;

        // 3. Exact greedy verification per slot & 2-launch multi-slot ShortConv rollback!
        std::vector<int32_t> h_keeps(n_slots, 1);
        int total_emitted = 0;
        for (int p = 0; p < n_slots; ++p) {
            int acc = 0;
            for (int k = 0; k < L; ++k) {
                const int row = p * L + k;
                const int32_t pred = cands.idx[static_cast<size_t>(row) * kInkCandidates];
                out_emitted[static_cast<size_t>(p) * max_stride + acc] = pred;
                ++acc;
                if (k < K && pred != drafts[static_cast<size_t>(p) * K + k]) break;
            }
            out_n_emit[p] = acc;
            if (out_drafted) out_drafted[p] = K;
            h_keeps[p] = acc;
            total_emitted += acc;
            const int s = slots[p];
            slots_[s].seq_len = anchor_pos[p] + acc;
            slots_[s].dspark_len = std::min(slots_[s].dspark_len, anchor_pos[p] + acc);
            if (s < static_cast<int>(r9700_->pld.size())) {
                r9700_->pld[s].record(anchor_pos[p], anchor_toks[p]);
                for (int k = 0; k < acc; ++k) {
                    r9700_->pld[s].record(anchor_pos[p] + 1 + k, out_emitted[static_cast<size_t>(p) * max_stride + k]);
                }
            }
        }
        (void)hipMemcpyAsync(r9700_->d_bspec_keeps.dev_ptr, h_keeps.data(), n_slots * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
        r9700::k_r9700_bspec_sconv_rollback_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits, n_slots), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(r9700_->d_bspec_snap_k.dev_ptr), reinterpret_cast<const uint16_t*>(r9700_->d_bspec_rec_k.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
            reinterpret_cast<const uint16_t*>(r9700_->d_bspec_snap_v.dev_ptr), reinterpret_cast<const uint16_t*>(r9700_->d_bspec_rec_v.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
            reinterpret_cast<const int32_t*>(r9700_->d_bspec_slots.dev_ptr), reinterpret_cast<const int32_t*>(r9700_->d_bspec_keeps.dev_ptr),
            n_slots, max_slots_, c_.n_visits, kv_dim);
        r9700::k_r9700_bspec_sconv_rollback_pair<<<dim3((D + 255) / 256, c_.n_visits, n_slots), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(r9700_->d_bspec_snap_attn.dev_ptr), reinterpret_cast<const uint16_t*>(r9700_->d_bspec_rec_attn.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
            reinterpret_cast<const uint16_t*>(r9700_->d_bspec_snap_mlp.dev_ptr), reinterpret_cast<const uint16_t*>(r9700_->d_bspec_rec_mlp.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
            reinterpret_cast<const int32_t*>(r9700_->d_bspec_slots.dev_ptr), reinterpret_cast<const int32_t*>(r9700_->d_bspec_keeps.dev_ptr),
            n_slots, max_slots_, c_.n_visits, D);
        const float avg_acc = static_cast<float>(total_emitted) / static_cast<float>(n_slots);
        r9700_->bspec_ema_acc = 0.70f * r9700_->bspec_ema_acc + 0.30f * avg_acc;
        if (r9700_->bspec_ema_acc < 1.45f) {
            r9700_->bspec_cool_rem = 16;
            r9700_->bspec_ema_acc = 1.65f;
        }
        return total_emitted;
    }

    int dspark_spec_step_batched_r9700(
        const int* slots, const int32_t* anchor_toks, const int* anchor_pos, const int* max_emit,
        int n_slots, int32_t* out_emitted, int* out_n_emit, int* out_drafted,
        int max_stride, std::string& err) {
        if (r9700_->cfg.exact || !r9700_->cfg.spec_opt || n_slots < 2 || max_stride < 2) return 0;
        if (!r9700_v2()) {   // the default set: the 0.2.23 step
            if (!r9700_->cfg.cand_rows) return 0;
            return dspark_spec_step_batched_r9700_023(slots, anchor_toks, anchor_pos, max_emit, n_slots, out_emitted, out_n_emit, out_drafted, max_stride, err);
        }
        if (r9700_->bspec_cool_rem > 0) {
            --r9700_->bspec_cool_rem;
            return 0;
        }
        int min_emit = max_stride;
        for (int p = 0; p < n_slots; ++p) {
            const int s = slots[p];
            if (s < 0 || s >= max_slots_ || !slots_[s].allocated) return 0;
            min_emit = std::min(min_emit, max_emit[p]);
        }
        int K = std::min(r9700_->cfg.bspec_k, std::min(std::min(max_stride - 1, min_emit - 1), 2));
        if (K < 1) return 0;
        for (int p = 0; p < n_slots; ++p) {
            const int s = slots[p];
            if (anchor_pos[p] + 1 + K >= slots_[s].max_ctx) return 0;
        }
        std::vector<int32_t> drafts(static_cast<size_t>(n_slots) * K, 0);
        static const int bspec_df2_max = [] {
            const char* e = std::getenv("STRATA_INK_R9700_BSPEC_DF2_MAX");
            return (e && *e) ? std::max(0, std::atoi(e)) : 64;
        }();
        static const float bspec_c0_min = [] {
            const char* e = std::getenv("STRATA_INK_R9700_BSPEC_C0_MIN");
            return (e && *e) ? static_cast<float>(std::atof(e)) : 0.36f;
        }();
        static const float bspec_k2_thr = [] {
            const char* e = std::getenv("STRATA_INK_R9700_BSPEC_K2_THR");
            return (e && *e) ? static_cast<float>(std::atof(e)) : 0.44f;
        }();
        bool have_drafts = false;
        if (has_df2_ && df2_ && r9700_->cfg.df2_fast && n_slots <= bspec_df2_max) {
            std::vector<float> confs(static_cast<size_t>(n_slots) * K, 0.0f);
            std::string derr;
            if (df2_->draft_batch(n_slots, slots, anchor_toks, anchor_pos, K, drafts.data(), confs.data(), derr)) {
                float mean_c0 = 0.0f, mean_c01 = 0.0f;
                for (int p = 0; p < n_slots; ++p) {
                    const float c0 = confs[static_cast<size_t>(p) * K];
                    mean_c0 += c0;
                    if (K >= 2) mean_c01 += c0 * confs[static_cast<size_t>(p) * K + 1];
                }
                mean_c0 /= static_cast<float>(n_slots);
                mean_c01 /= static_cast<float>(n_slots);
                if (mean_c0 >= bspec_c0_min) {
                    if (K >= 2 && mean_c01 < bspec_k2_thr) {
                        for (int p = 1; p < n_slots; ++p) drafts[p] = drafts[static_cast<size_t>(p) * K];
                        K = 1;
                    }
                    have_drafts = true;
                }
            }
        }
        if (!have_drafts) {
            int hits = 0;
            for (int p = 0; p < n_slots; ++p) {
                const int s = slots[p];
                int32_t tmp[4]{};
                const int got = (s < static_cast<int>(r9700_->pld.size()))
                    ? r9700_->pld[s].find_continuation(anchor_pos[p], anchor_toks[p], K, tmp) : 0;
                if (got >= 1) ++hits;
                for (int k = 0; k < K; ++k) drafts[static_cast<size_t>(p) * K + k] = (k < got) ? tmp[k] : anchor_toks[p];
            }
            if (hits * 2 < n_slots) return 0;  // fall back cleanly to M=1 graphed C64 decode when no PLD matches!
        }

        const int L = 1 + K;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const int D = c_.hidden;
        if (!r9700_->ensure_bspec_cap(n_slots, c_.n_visits, kv_dim, D)) return 0;

        // 1. Snapshot all P slots' ShortConv state in 2 launches!
        std::vector<int32_t> h_slots(slots, slots + n_slots);
        (void)hipMemcpyAsync(r9700_->d_bspec_slots.dev_ptr, h_slots.data(), n_slots * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
        r9700::k_r9700_bspec_sconv_snapshot_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits, n_slots), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(d_sconv_k_all_.dev_ptr), reinterpret_cast<const uint16_t*>(d_sconv_v_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(r9700_->d_bspec_snap_k.dev_ptr), reinterpret_cast<uint16_t*>(r9700_->d_bspec_snap_v.dev_ptr),
            reinterpret_cast<const int32_t*>(r9700_->d_bspec_slots.dev_ptr), n_slots, max_slots_, c_.n_visits, kv_dim);
        r9700::k_r9700_bspec_sconv_snapshot_pair<<<dim3((D + 255) / 256, c_.n_visits, n_slots), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(d_sconv_attn_all_.dev_ptr), reinterpret_cast<const uint16_t*>(d_sconv_mlp_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(r9700_->d_bspec_snap_attn.dev_ptr), reinterpret_cast<uint16_t*>(r9700_->d_bspec_snap_mlp.dev_ptr),
            reinterpret_cast<const int32_t*>(r9700_->d_bspec_slots.dev_ptr), n_slots, max_slots_, c_.n_visits, D);

        // 2. Pack P * L contiguous slot-major StepBatch and run ONE batched verify via mode=1 greedy argmax!
        StepBatch batch;
        batch.capture_taps = has_dspark_ || has_df2_;
        for (int p = 0; p < n_slots; ++p) {
            batch.push(slots[p], anchor_pos[p], anchor_toks[p], true);
            for (int k = 0; k < K; ++k) {
                batch.push(slots[p], anchor_pos[p] + 1 + k, drafts[static_cast<size_t>(p) * K + k], true);
            }
        }
        if (batch_token_cap(batch) < n_slots * L) return 0;
        r9700_->bspec_rec_active = true;
        r9700_->bspec_rec_P = n_slots;
        r9700_->bspec_rec_L = L;
        std::vector<int32_t> h_vargmax(static_cast<size_t>(n_slots) * L, 0);
        const bool ok = forward_batch_chunk(batch, nullptr, nullptr, err, nullptr, h_vargmax.data());
        r9700_->bspec_rec_active = false;
        if (!ok) return -1;

        // 3. Exact greedy verification per slot & 2-launch multi-slot ShortConv + DFlash 2 rollback!
        std::vector<int32_t> h_keeps(n_slots, 1);
        int total_emitted = 0;
        for (int p = 0; p < n_slots; ++p) {
            int acc = 0;
            for (int k = 0; k < L; ++k) {
                const int row = p * L + k;
                const int32_t pred = h_vargmax[row];
                out_emitted[static_cast<size_t>(p) * max_stride + acc] = pred;
                ++acc;
                if (k < K && pred != drafts[static_cast<size_t>(p) * K + k]) break;
            }
            out_n_emit[p] = acc;
            if (out_drafted) out_drafted[p] = K;
            h_keeps[p] = acc;
            total_emitted += acc;
            const int s = slots[p];
            slots_[s].seq_len = anchor_pos[p] + acc;
            slots_[s].dspark_len = std::min(slots_[s].dspark_len, anchor_pos[p] + acc);
            if (has_df2_ && df2_ && acc < L) df2_->rollback(s, anchor_pos[p] + acc);
            if (s < static_cast<int>(r9700_->pld.size())) {
                r9700_->pld[s].record(anchor_pos[p], anchor_toks[p]);
                for (int k = 0; k < acc; ++k) {
                    r9700_->pld[s].record(anchor_pos[p] + 1 + k, out_emitted[static_cast<size_t>(p) * max_stride + k]);
                }
            }
        }
        (void)hipMemcpyAsync(r9700_->d_bspec_keeps.dev_ptr, h_keeps.data(), n_slots * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
        r9700::k_r9700_bspec_sconv_rollback_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits, n_slots), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(r9700_->d_bspec_snap_k.dev_ptr), reinterpret_cast<const uint16_t*>(r9700_->d_bspec_rec_k.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
            reinterpret_cast<const uint16_t*>(r9700_->d_bspec_snap_v.dev_ptr), reinterpret_cast<const uint16_t*>(r9700_->d_bspec_rec_v.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
            reinterpret_cast<const int32_t*>(r9700_->d_bspec_slots.dev_ptr), reinterpret_cast<const int32_t*>(r9700_->d_bspec_keeps.dev_ptr),
            n_slots, max_slots_, c_.n_visits, kv_dim);
        r9700::k_r9700_bspec_sconv_rollback_pair<<<dim3((D + 255) / 256, c_.n_visits, n_slots), 256, 0, stream_>>>(
            reinterpret_cast<const uint16_t*>(r9700_->d_bspec_snap_attn.dev_ptr), reinterpret_cast<const uint16_t*>(r9700_->d_bspec_rec_attn.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
            reinterpret_cast<const uint16_t*>(r9700_->d_bspec_snap_mlp.dev_ptr), reinterpret_cast<const uint16_t*>(r9700_->d_bspec_rec_mlp.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
            reinterpret_cast<const int32_t*>(r9700_->d_bspec_slots.dev_ptr), reinterpret_cast<const int32_t*>(r9700_->d_bspec_keeps.dev_ptr),
            n_slots, max_slots_, c_.n_visits, D);
        const float avg_acc = static_cast<float>(total_emitted) / static_cast<float>(n_slots);
        r9700_->bspec_ema_acc = 0.70f * r9700_->bspec_ema_acc + 0.30f * avg_acc;
        if (r9700_->bspec_ema_acc < 1.45f) {
            r9700_->bspec_cool_rem = 16;
            r9700_->bspec_ema_acc = 1.65f;
        }
        return total_emitted;
    }

    bool encode_image(const ImageRec& img, std::vector<float>& out_embeds, std::string& err) override {
        if (opts_.vision_path.empty()) return false;
        if (!vision_.loaded) {
            if (!load_vision_gpu(opts_.vision_path, err)) return false;
        }
        const VitCfg& vc = vision_.info.c;
        const int merge = vc.merge;
        const int patch = vc.patch;
        const int cell = patch * merge;
        const int n_tok = img.num_lm_tokens();
        const int ph = img.grid_h * merge;
        const int pw = img.grid_w * merge;
        const int n_patches = ph * pw;
        const int S = n_patches + 1;
        const int D = vc.hidden;
        const int H = vc.heads;
        const int hd = vc.head_dim;
        const int patch_in = 3 * patch * patch;

        // 1. Patchify + 2D pos coords on host (< 1 ms)
        std::vector<float> patch_buf(static_cast<size_t>(n_patches) * patch_in);
        std::vector<int> pos_h(S, 0), pos_w(S, 0);
        int pi = 0;
        for (int gr = 0; gr < img.grid_h; ++gr) {
            for (int gc = 0; gc < img.grid_w; ++gc) {
                const size_t tok = static_cast<size_t>(gr) * img.grid_w + gc;
                const float* cell_px = img.pixel_values.data() + tok * cell * cell * 3;
                for (int mr = 0; mr < merge; ++mr) {
                    for (int mc = 0; mc < merge; ++mc) {
                        float* dst = patch_buf.data() + static_cast<size_t>(pi) * patch_in;
                        int idx = 0;
                        for (int py = 0; py < patch; ++py) {
                            const int ly = mr * patch + py;
                            for (int px = 0; px < patch; ++px) {
                                const int lx = mc * patch + px;
                                const float* rgb = cell_px + (static_cast<size_t>(ly) * cell + lx) * 3;
                                dst[idx++] = rgb[0]; dst[idx++] = rgb[1]; dst[idx++] = rgb[2];
                            }
                        }
                        pos_h[pi + 1] = gr * merge + mr + 1;
                        pos_w[pi + 1] = gc * merge + mc + 1;
                        ++pi;
                    }
                }
            }
        }

        // Precompute bilinearly interpolated pos_embed [S, D] + axial 2D RoPE cos/sin [S, hd] on host
        std::vector<float> h_pos_add(static_cast<size_t>(S) * D, 0.0f);
        for (int d = 0; d < D; ++d) h_pos_add[d] = vision_.h_cls[d] + vision_.h_cls_pos[d];
        const int G = vc.posemb_grid;
        for (int p = 0; p < n_patches; ++p) {
            const float y = (static_cast<float>(pos_h[p + 1] - 1) + 0.5f) * (static_cast<float>(G) / ph) - 0.5f;
            const float x = (static_cast<float>(pos_w[p + 1] - 1) + 0.5f) * (static_cast<float>(G) / pw) - 0.5f;
            const int y0 = std::max(0, std::min(G - 1, static_cast<int>(std::floor(y))));
            const int y1 = std::min(G - 1, y0 + 1);
            const int x0 = std::max(0, std::min(G - 1, static_cast<int>(std::floor(x))));
            const int x1 = std::min(G - 1, x0 + 1);
            const float wy = std::max(0.0f, std::min(1.0f, y - y0));
            const float wx = std::max(0.0f, std::min(1.0f, x - x0));
            const float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
            const float w10 = wy * (1.0f - wx), w11 = wy * wx;
            const float* p00 = vision_.h_pos_emb.data() + (static_cast<size_t>(y0) * G + x0) * D;
            const float* p01 = vision_.h_pos_emb.data() + (static_cast<size_t>(y0) * G + x1) * D;
            const float* p10 = vision_.h_pos_emb.data() + (static_cast<size_t>(y1) * G + x0) * D;
            const float* p11 = vision_.h_pos_emb.data() + (static_cast<size_t>(y1) * G + x1) * D;
            float* dst = h_pos_add.data() + static_cast<size_t>(p + 1) * D;
            for (int d = 0; d < D; ++d) dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
        }

        const int sp_dim = hd / 2;
        const int n_freq = sp_dim / 2;
        std::vector<float> inv_freq(n_freq);
        for (int i = 0; i < n_freq; ++i) inv_freq[i] = 1.0f / std::pow(vc.rope_theta, static_cast<float>(2 * i) / sp_dim);
        std::vector<float> h_rc(static_cast<size_t>(S) * hd), h_rs(static_cast<size_t>(S) * hd);
        for (int t = 0; t < S; ++t) {
            for (int i = 0; i < n_freq; ++i) {
                const float aw = static_cast<float>(pos_w[t]) * inv_freq[i];
                const float ah = static_cast<float>(pos_h[t]) * inv_freq[i];
                h_rc[t * hd + 2 * i] = h_rc[t * hd + 2 * i + 1] = std::cos(aw);
                h_rs[t * hd + 2 * i] = h_rs[t * hd + 2 * i + 1] = std::sin(aw);
                h_rc[t * hd + sp_dim + 2 * i] = h_rc[t * hd + sp_dim + 2 * i + 1] = std::cos(ah);
                h_rs[t * hd + sp_dim + 2 * i] = h_rs[t * hd + sp_dim + 2 * i + 1] = std::sin(ah);
            }
        }

        // 2. Allocate temporary GPU buffers for this image & execute 23 ViT layers on GPU!
        GpuBuffer d_patch, d_cur, d_pos, d_norm, d_q, d_k, d_v, d_ao, d_proj, d_mlp, d_rc, d_rs, d_mid, d_out;
        auto cleanup_img = [&]() {
            free_gpu_buffer(d_patch); free_gpu_buffer(d_cur); free_gpu_buffer(d_pos);
            free_gpu_buffer(d_norm); free_gpu_buffer(d_q); free_gpu_buffer(d_k); free_gpu_buffer(d_v);
            free_gpu_buffer(d_ao); free_gpu_buffer(d_proj); free_gpu_buffer(d_mlp);
            free_gpu_buffer(d_rc); free_gpu_buffer(d_rs); free_gpu_buffer(d_mid); free_gpu_buffer(d_out);
        };
        if (!upload_raw(d_patch, patch_buf.data(), patch_buf.size() * 4, err) ||
            !upload_raw(d_pos, h_pos_add.data(), h_pos_add.size() * 4, err) ||
            !upload_raw(d_rc, h_rc.data(), h_rc.size() * 4, err) ||
            !upload_raw(d_rs, h_rs.data(), h_rs.size() * 4, err) ||
            !hip_ok(alloc_gpu_buffer(d_cur, static_cast<size_t>(S) * D * 4, mem_info_.is_uma), "vit cur", err) ||
            !hip_ok(alloc_gpu_buffer(d_norm, static_cast<size_t>(S) * D * 4, mem_info_.is_uma), "vit norm", err) ||
            !hip_ok(alloc_gpu_buffer(d_q, static_cast<size_t>(S) * D * 4, mem_info_.is_uma), "vit q", err) ||
            !hip_ok(alloc_gpu_buffer(d_k, static_cast<size_t>(S) * D * 4, mem_info_.is_uma), "vit k", err) ||
            !hip_ok(alloc_gpu_buffer(d_v, static_cast<size_t>(S) * D * 4, mem_info_.is_uma), "vit v", err) ||
            !hip_ok(alloc_gpu_buffer(d_ao, static_cast<size_t>(S) * D * 4, mem_info_.is_uma), "vit ao", err) ||
            !hip_ok(alloc_gpu_buffer(d_proj, static_cast<size_t>(S) * D * 4, mem_info_.is_uma), "vit proj", err) ||
            !hip_ok(alloc_gpu_buffer(d_mlp, static_cast<size_t>(S) * vc.inter * 4, mem_info_.is_uma), "vit mlp", err) ||
            !hip_ok(alloc_gpu_buffer(d_mid, static_cast<size_t>(n_tok) * vc.proj_hidden * 4, mem_info_.is_uma), "vit mid", err) ||
            !hip_ok(alloc_gpu_buffer(d_out, static_cast<size_t>(n_tok) * vc.out_hidden * 4, mem_info_.is_uma), "vit out", err)) {
            cleanup_img();
            return false;
        }

        float* cur = reinterpret_cast<float*>(d_cur.dev_ptr);
        const int merged_dim = merge * merge * D;
        const size_t vit_xbf_need = static_cast<size_t>(std::max(S, n_tok)) * std::max({D, vc.inter, merged_dim, vc.proj_hidden}) * sizeof(uint16_t);
        if (blaslt_.ready() && sc_x_bf16_.bytes < vit_xbf_need) {
            free_gpu_buffer(sc_x_bf16_);
            (void)alloc_gpu_buffer(sc_x_bf16_, vit_xbf_need, mem_info_.is_uma);
        }
        (void)hipMemsetAsync(cur, 0, static_cast<size_t>(D) * 4, stream_);
        launch_bf16_opt(vit_bf16("model.visual.backbone.embeddings.patch_embedding.weight"),
                        reinterpret_cast<const float*>(d_patch.dev_ptr), nullptr, cur + D,
                        n_patches, D, patch_in);
        k_vec_add<<<(S * D + 255) / 256, 256, 0, stream_>>>(cur, reinterpret_cast<const float*>(d_pos.dev_ptr), cur, S * D);
        k_vit_layernorm_f32<<<S, 256, 0, stream_>>>(cur, vit_f32("model.visual.backbone.ln_pre.weight"),
                                                    vit_f32("model.visual.backbone.ln_pre.bias"), cur, S, D, vc.ln_eps);

        for (int il = 0; il < vc.layers; ++il) {
            const std::string p = "model.visual.backbone.layers." + std::to_string(il);
            k_vit_layernorm_f32<<<S, 256, 0, stream_>>>(cur, vit_f32(p + ".ln_1.weight"), vit_f32(p + ".ln_1.bias"),
                                                        reinterpret_cast<float*>(d_norm.dev_ptr), S, D, vc.ln_eps);
            launch_bf16_opt(vit_bf16(p + ".self_attn.q_proj.weight"), reinterpret_cast<const float*>(d_norm.dev_ptr),
                            vit_f32(p + ".self_attn.q_proj.bias"), reinterpret_cast<float*>(d_q.dev_ptr), S, D, D);
            launch_bf16_opt(vit_bf16(p + ".self_attn.k_proj.weight"), reinterpret_cast<const float*>(d_norm.dev_ptr),
                            vit_f32(p + ".self_attn.k_proj.bias"), reinterpret_cast<float*>(d_k.dev_ptr), S, D, D);
            launch_bf16_opt(vit_bf16(p + ".self_attn.v_proj.weight"), reinterpret_cast<const float*>(d_norm.dev_ptr),
                            vit_f32(p + ".self_attn.v_proj.bias"), reinterpret_cast<float*>(d_v.dev_ptr), S, D, D);
            k_vit_rope_2d<<<dim3(H, S), hd / 2, 0, stream_>>>(
                reinterpret_cast<float*>(d_q.dev_ptr), reinterpret_cast<float*>(d_k.dev_ptr),
                reinterpret_cast<const float*>(d_rc.dev_ptr), reinterpret_cast<const float*>(d_rs.dev_ptr), S, H, hd);
            if (hd == kVitTileHd) {
                k_vit_full_attn_tiled<<<dim3(H, (S + kVitTileQ - 1) / kVitTileQ), 256, 0, stream_>>>(
                    reinterpret_cast<const float*>(d_q.dev_ptr), reinterpret_cast<const float*>(d_k.dev_ptr),
                    reinterpret_cast<const float*>(d_v.dev_ptr), reinterpret_cast<float*>(d_ao.dev_ptr), S, H);
            } else {
                k_vit_full_attn<<<dim3(H, S), 64, 0, stream_>>>(
                    reinterpret_cast<const float*>(d_q.dev_ptr), reinterpret_cast<const float*>(d_k.dev_ptr),
                    reinterpret_cast<const float*>(d_v.dev_ptr), reinterpret_cast<float*>(d_ao.dev_ptr), S, H, hd);
            }
            launch_bf16_opt(vit_bf16(p + ".self_attn.out_proj.weight"), reinterpret_cast<const float*>(d_ao.dev_ptr),
                            vit_f32(p + ".self_attn.out_proj.bias"), reinterpret_cast<float*>(d_proj.dev_ptr), S, D, D);
            k_vit_layerscale_res<<<(S * D + 255) / 256, 256, 0, stream_>>>(cur, reinterpret_cast<const float*>(d_proj.dev_ptr),
                                                                           vit_f32(p + ".ls_1.gamma"), S, D);

            k_vit_layernorm_f32<<<S, 256, 0, stream_>>>(cur, vit_f32(p + ".ln_2.weight"), vit_f32(p + ".ln_2.bias"),
                                                        reinterpret_cast<float*>(d_norm.dev_ptr), S, D, vc.ln_eps);
            launch_bf16_opt(vit_bf16(p + ".mlp.c_fc.weight"), reinterpret_cast<const float*>(d_norm.dev_ptr),
                            vit_f32(p + ".mlp.c_fc.bias"), reinterpret_cast<float*>(d_mlp.dev_ptr), S, vc.inter, D);
            k_vit_gelu_exact<<<(S * vc.inter + 255) / 256, 256, 0, stream_>>>(reinterpret_cast<float*>(d_mlp.dev_ptr), S * vc.inter);
            launch_bf16_opt(vit_bf16(p + ".mlp.c_proj.weight"), reinterpret_cast<const float*>(d_mlp.dev_ptr),
                            vit_f32(p + ".mlp.c_proj.bias"), reinterpret_cast<float*>(d_proj.dev_ptr), S, D, vc.inter);
            k_vit_layerscale_res<<<(S * D + 255) / 256, 256, 0, stream_>>>(cur, reinterpret_cast<const float*>(d_proj.dev_ptr),
                                                                           vit_f32(p + ".ls_2.gamma"), S, D);
            if (guard_.visit_flush_stride > 0 && ((il + 1) % guard_.visit_flush_stride == 0)) {
                (void)hipStreamSynchronize(stream_);
            }
        }

        // 2x2 merge projector (drop CLS at index 0)
        launch_bf16_opt(vit_bf16("model.visual.proj_in.weight"), cur + D, nullptr,
                        reinterpret_cast<float*>(d_mid.dev_ptr), n_tok, vc.proj_hidden, merged_dim);
        k_vit_gelu_exact<<<(n_tok * vc.proj_hidden + 255) / 256, 256, 0, stream_>>>(reinterpret_cast<float*>(d_mid.dev_ptr), n_tok * vc.proj_hidden);
        launch_bf16_opt(vit_bf16("model.visual.proj_out.weight"), reinterpret_cast<const float*>(d_mid.dev_ptr), nullptr,
                        reinterpret_cast<float*>(d_out.dev_ptr), n_tok, vc.out_hidden, vc.proj_hidden);

        out_embeds.resize(static_cast<size_t>(n_tok) * vc.out_hidden);
        const bool ok = hip_ok(hipMemcpyAsync(out_embeds.data(), d_out.dev_ptr, out_embeds.size() * 4, hipMemcpyDeviceToHost, stream_), "vit D2H", err)
                     && hip_ok(hipStreamSynchronize(stream_), "vit sync", err);
        cleanup_img();
        return ok;
    }

    bool selfcheck(std::string& err) override {
        // Verify SF4 GPU GEMV & WMMA parity against exact CPU dequant on active GPU!
        const int M = 8, N = 64, K = 2304;
        std::vector<uint8_t> h_p(static_cast<size_t>(N) * (K / 2));
        std::vector<uint8_t> h_s(static_cast<size_t>(N) * (K / 16));
        std::vector<half_t> h_x(static_cast<size_t>(M) * K);
        for (size_t i = 0; i < h_p.size(); ++i) h_p[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFu);
        for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = static_cast<uint8_t>(0x38u + (i % 16));
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = static_cast<half_t>(std::sin(static_cast<float>(i) * 0.013f));

        GpuBuffer dp, ds, dx, dy;
        auto rel = [&]() { free_gpu_buffer(dp); free_gpu_buffer(ds); free_gpu_buffer(dx); free_gpu_buffer(dy); };
        if (!upload_raw(dp, h_p.data(), h_p.size(), err) ||
            !upload_raw(ds, h_s.data(), h_s.size(), err) ||
            !upload_raw(dx, h_x.data(), h_x.size() * sizeof(half_t), err) ||
            !hip_ok(alloc_gpu_buffer(dy, static_cast<size_t>(M) * N * 4, mem_info_.is_uma), "sc dy", err)) {
            rel();
            return false;
        }
        launch_sf4_linear(dp.dev_ptr, ds.dev_ptr, 0.25f, reinterpret_cast<const half_t*>(dx.dev_ptr),
                          reinterpret_cast<float*>(dy.dev_ptr), M, N, K, mem_info_.gen, stream_, false);
        std::vector<float> got(static_cast<size_t>(M) * N);
        if (!hip_ok(hipMemcpyAsync(got.data(), dy.dev_ptr, got.size() * 4, hipMemcpyDeviceToHost, stream_), "sc D2H", err) ||
            !hip_ok(hipStreamSynchronize(stream_), "sc sync", err)) {
            rel();
            return false;
        }
        rel();

        std::vector<float> w_dec(K);
        double num = 0.0, den = 0.0;
        for (int n = 0; n < N; ++n) {
            dequant_sf4_row(h_p.data() + static_cast<size_t>(n) * (K / 2), h_s.data() + static_cast<size_t>(n) * (K / 16), 0.25f, w_dec.data(), K);
            for (int m = 0; m < M; ++m) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += static_cast<double>(w_dec[k]) * static_cast<double>(static_cast<float>(h_x[static_cast<size_t>(m) * K + k]));
                const double d = acc - static_cast<double>(got[static_cast<size_t>(m) * N + n]);
                num += d * d;
                den += acc * acc;
            }
        }
        const double rel_l2 = std::sqrt(num / (den + 1e-30));
        if (rel_l2 > 1e-2) {
            err = "hip SF4 selfcheck failed: rel_l2=" + std::to_string(rel_l2);
            return false;
        }
        if (model_ && model_->kind == ModelSourceKind::Strata) {
            std::vector<uint8_t> s5;
            if (!model_->rd.read_section(5, s5, err)) return false;
            if (s5.empty()) { err = "Section 5 sq.selfcheck is empty"; return false; }
        }
        if (halo_ && halo_->cfg.pf_iu4) {
            // Verify gfx1151 2x-rate __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32 nibble order & exact integer math!
            int8_t ha[16][16], hb[16][16];
            uint2 pa[16], pb[16];
            auto pk8 = [](const int8_t* x) -> uint32_t {
                uint32_t v = 0;
                for (int i = 0; i < 8; ++i) v |= (static_cast<uint32_t>(x[i] & 15) << (i * 4));
                return v;
            };
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    ha[r][c] = static_cast<int8_t>(((r * 5 + c * 3) % 15) - 7);
                    hb[r][c] = static_cast<int8_t>(((r * 7 + c * 11 + 2) % 15) - 7);
                }
                pa[r] = make_uint2(pk8(ha[r]), pk8(ha[r] + 8));
                pb[r] = make_uint2(pk8(hb[r]), pk8(hb[r] + 8));
            }
            GpuBuffer da, db, dc;
            auto rel_iu4 = [&]() { free_gpu_buffer(da); free_gpu_buffer(db); free_gpu_buffer(dc); };
            if (!upload_raw(da, pa, sizeof(pa), err) || !upload_raw(db, pb, sizeof(pb), err) ||
                !hip_ok(alloc_gpu_buffer(dc, 256 * sizeof(int32_t), mem_info_.is_uma), "iu4 selfcheck dc", err)) {
                rel_iu4();
                return false;
            }
            k_test_iu4_wmma_halo<<<1, 32, 0, stream_>>>(
                reinterpret_cast<const uint2*>(da.dev_ptr),
                reinterpret_cast<const uint2*>(db.dev_ptr),
                reinterpret_cast<int32_t*>(dc.dev_ptr));
            int32_t hc[256]{};
            if (!hip_ok(hipMemcpyAsync(hc, dc.dev_ptr, sizeof(hc), hipMemcpyDeviceToHost, stream_), "iu4 sc D2H", err) ||
                !hip_ok(hipStreamSynchronize(stream_), "iu4 sc sync", err)) {
                rel_iu4();
                return false;
            }
            rel_iu4();
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    int32_t ref = 0;
                    for (int k = 0; k < 16; ++k) ref += static_cast<int32_t>(ha[r][k]) * static_cast<int32_t>(hb[c][k]);
                    if (hc[r * 16 + c] != ref) {
                        err = "hip gfx1151 IU4 WMMA selfcheck mismatch at (" + std::to_string(r) + "," + std::to_string(c) +
                              "): got=" + std::to_string(hc[r * 16 + c]) + " ref=" + std::to_string(ref);
                        return false;
                    }
                }
            }
            std::fprintf(stderr, "[ink-halo] gfx1151 IU4 WMMA 16x16x16 hardware parity check: PASS (0/256 errors)\n");
        }
        return true;
    }

private:
    static bool is_large_2d_matmul(const std::string& name, const TInfo& ti) {
        if (ti.shape.size() != 2) return false;
        if (name.find("attn_res") != std::string::npos ||
            name.find("cross_pass") != std::string::npos ||
            name.find("sconv") != std::string::npos ||
            name.find("rel_logits_proj") != std::string::npos ||
            name.find("mlp.gate") != std::string::npos ||
            name.find("attn_sink_proj") != std::string::npos) {
            return false;
        }
        return ti.numel() >= 32768;
    }

    void HIP_ZERO(GpuBuffer& b) {
        if (b.dev_ptr && b.bytes > 0) (void)hipMemset(b.dev_ptr, 0, b.bytes);
    }

    bool upload_raw(GpuBuffer& dst, const void* src, size_t bytes, std::string& err) {
        if (!hip_ok(alloc_gpu_buffer(dst, bytes, mem_info_.is_uma), "alloc_gpu_buffer", err)) return false;
        if (bytes > 0 && !hip_ok(hipMemcpy(dst.dev_ptr, src, bytes, hipMemcpyHostToDevice), "hipMemcpy H2D", err)) return false;
        return true;
    }

    const float* f32_ptr(const std::string& k) const {
        return reinterpret_cast<const float*>(trunk_f32_.at(k).dev_ptr);
    }
    const uint16_t* bf16_ptr(const std::string& k) const {
        return reinterpret_cast<const uint16_t*>(trunk_bf16_.at(k).dev_ptr);
    }
    const float* ds_f32(const std::string& k) const {
        return reinterpret_cast<const float*>(dspark_f32_.at(k).dev_ptr);
    }
    const uint16_t* ds_bf16(const std::string& k) const {
        return reinterpret_cast<const uint16_t*>(dspark_bf16_.at(k).dev_ptr);
    }
    const float* vit_f32(const std::string& k) const {
        auto it = vision_.w_f32.find(k);
        return it == vision_.w_f32.end() ? nullptr : reinterpret_cast<const float*>(it->second.dev_ptr);
    }
    const uint16_t* vit_bf16(const std::string& k) const {
        return reinterpret_cast<const uint16_t*>(vision_.w_bf16.at(k).dev_ptr);
    }

    void convert_x_to_bf16(const float* X, uint16_t* dst, int total) {
        if ((total & 3) == 0) {
            const int n4 = total >> 2;
            k_f32_to_bf16_vec4<<<(n4 + 255) / 256, 256, 0, stream_>>>(X, dst, n4);
        } else {
            k_f32_to_bf16_vec<<<(total + 255) / 256, 256, 0, stream_>>>(X, dst, total);
        }
    }

    void launch_bf16_opt(const uint16_t* W, const float* X, const float* bias, float* Y, int M, int N, int K) {
        if (exact_rows_ && M >= 2 && M <= 16) {
            launch_bf16_rows_exact(W, X, bias, Y, M, N, K, mem_info_.gen, stream_);
            return;
        }
        if (r9700_ && r9700_->cfg.fp8_trunk && r9700_fp8_now_ && !exact_rows_ && (M > 16 || r9700_->cfg.fp8_decode) && M >= 1 && N >= 64 && K >= 64 && (K & 15) == 0) {
            auto it = r9700_->fp8_map.find(W);
            if (it != r9700_->fp8_map.end() && !(!r9700_taps_fp8_now_ && r9700_tap_ws_.count(W)) && it->second.K == K && N <= it->second.N &&
                (M <= 4 || r9700_->ensure_x_fp8(M, K))) {
                if (M >= 128 && (N & 3) == 0 && r9700_->fp8_blaslt.ready()) {
                    r9700::k_r9700_quant_f32_to_fp8_row<<<M, 256, 0, stream_>>>(
                        X, r9700_->sc_x_fp8.dev_ptr, reinterpret_cast<float*>(r9700_->sc_x_fp8_sc.dev_ptr), M, K);
                    if (r9700_->fp8_blaslt.gemm_fp8_f32(it->second.w_ptr, r9700_->sc_x_fp8.dev_ptr, Y, M, N, K, stream_)) {
                        r9700::k_r9700_apply_rc_scale<<<dim3(((N >> 2) + 255) / 256, M), 256, 0, stream_>>>(
                            Y, reinterpret_cast<const float*>(r9700_->sc_x_fp8_sc.dev_ptr), it->second.sc_ptr, bias, M, N);
                        return;
                    }
                }
                r9700::launch_r9700_fp8_linear(
                    it->second.w_ptr, it->second.sc_ptr,
                    X, r9700_->sc_x_fp8.dev_ptr, reinterpret_cast<float*>(r9700_->sc_x_fp8_sc.dev_ptr),
                    bias, Y, M, N, K, stream_);
                return;
            }
        }
        if (blaslt_.ready() && M >= blaslt_min_m_ && N >= 64 && K >= 64) {
            const size_t need = static_cast<size_t>(M) * K * sizeof(uint16_t);
            if (sc_x_bf16_.bytes >= need) {
                uint16_t* x_bf = reinterpret_cast<uint16_t*>(sc_x_bf16_.dev_ptr);
                convert_x_to_bf16(X, x_bf, M * K);
                if (blaslt_.gemm_bf16_f32(W, x_bf, Y, M, N, K, stream_, 1.0f)) {
                    if (bias) {
                        k_add_bias_rows<<<(M * N + 255) / 256, 256, 0, stream_>>>(Y, bias, M, N);
                    }
                    return;
                }
            }
        }
        // Wave-5 MALL-Swizzled BM=128, BN=128, BK=32 BF16 WMMA on RDNA3/3.5/4 (pre-converts X once -> 32x less W DRAM!)
        if (M >= 64 && N >= 128 && K >= 64 && (K & 31) == 0 &&
            mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
            const size_t need = static_cast<size_t>(M) * K * sizeof(uint16_t);
            if (sc_x_bf16_.bytes >= need) {
                uint16_t* x_bf = reinterpret_cast<uint16_t*>(sc_x_bf16_.dev_ptr);
                convert_x_to_bf16(X, x_bf, M * K);
                const int tiles = ((M + 127) / 128) * ((N + 127) / 128);
                k_bf16_wmma_bf16_128x128_swiz<<<tiles, 256, 0, stream_>>>(W, x_bf, bias, Y, M, N, K);
                return;
            }
        }
        launch_bf16_linear(W, X, bias, Y, M, N, K, mem_info_.gen, stream_);
    }

    bool read_expert_for_hip(size_t dir_idx, std::vector<uint8_t>& out_body,
                             uint32_t& out_dn_off, uint8_t& out_gu_code, uint8_t& out_dn_code,
                             std::string& err) const {
        if (dir_idx < expert_native_gguf_.size() && expert_native_gguf_[dir_idx]) {
            if (!model_->read_expert_body(dir_idx, out_body, err)) return false;
            out_dn_off  = adj_dir_[dir_idx].dn_offset;
            out_gu_code = adj_dir_[dir_idx].gu_code_id;
            out_dn_code = adj_dir_[dir_idx].dn_code_id;
            return true;
        }
        return transcode::read_or_transcode_expert(*model_, dir_idx, out_body, out_dn_off, out_gu_code, out_dn_code, err);
    }

    // L3-Resident Expert Unpack-Once + hipBLASLt FP16 GEMM helper (used by both full-GPU prefill & double-buffered hybrid prefill!)
    void run_single_expert_blaslt(
        const uint8_t* body_dev, uint8_t gu_code, uint8_t dn_code, uint32_t dn_offset,
        float sf4_w13_outer, float sf4_w2_outer,
        const half_t* x_in_f16, float* gu_buf, half_t* act_buf, float* y_out_f32,
        int m_e, int max_gu_rows, int D, int inter) {
        half_t* w13_f16 = reinterpret_cast<half_t*>(d_exp_w13_f16_.dev_ptr);
        half_t* w2_f16  = reinterpret_cast<half_t*>(d_exp_w2_f16_.dev_ptr);
        const int n13 = 2 * inter;
        const int chunk_cap = std::max(1, max_gu_rows);

        // 1. Unpack w13 [2*inter, D] ONCE -> L3/MALL-resident 11.8 MB FP16 buffer -> chunked hipBLASLt FP16 GEMM + SITU!
        float alpha13 = 1.0f;
        if (gu_code == CODE_SF4) {
            const uint8_t* p = body_dev + 16;
            const uint8_t* s = p + static_cast<size_t>(n13) * (D >> 1);
            k_unpack_sf4_f16<<<(n13 * (D >> 4) + 255) / 256, 256, 0, stream_>>>(p, s, w13_f16, n13, D);
            alpha13 = sf4_w13_outer * 16.0f;
        } else if (gu_code == CODE_MX8) {
            const uint8_t* w = body_dev;
            const uint8_t* s = w + static_cast<size_t>(n13) * D;
            k_unpack_mx8_f16<<<(n13 * (D >> 5) + 255) / 256, 256, 0, stream_>>>(w, s, w13_f16, n13, D);
        } else if (gu_code == CODE_GGUF_RAW) {
            k_unpack_gguf_f16<<<(n13 * (D >> 3) + 255) / 256, 256, 0, stream_>>>(body_dev, 0, 1, w13_f16, n13, D, inter);
        } else {
            const uint8_t* gu_ptr = body_dev + static_cast<size_t>(inter) * 2;
            launch_unpack_sk_f16_dispatch(gu_ptr, gu_code, w13_f16, n13, D, stream_);
        }
        const half_t* sq_dn = (dn_code != CODE_SF4 && dn_code != CODE_MX8 && dn_code != CODE_GGUF_RAW)
            ? reinterpret_cast<const half_t*>(body_dev) : nullptr;
        // Slice m_e by chunk_cap so gu_buf [max_gu_rows, 2*inter] NEVER overflows when m_e > B (#6580)!
        for (int off = 0; off < m_e; off += chunk_cap) {
            const int cur_m = std::min(chunk_cap, m_e - off);
            const half_t* x_sub = x_in_f16 + static_cast<size_t>(off) * D;
            half_t* act_sub = act_buf + static_cast<size_t>(off) * inter;
            if (!blaslt_.gemm_f16_f32(w13_f16, x_sub, gu_buf, cur_m, n13, D, stream_, alpha13)) {
                if (gu_code == CODE_SF4) {
                    const uint8_t* p = body_dev + 16;
                    launch_sf4_linear(p, p + static_cast<size_t>(n13) * (D >> 1), sf4_w13_outer, x_sub, gu_buf, cur_m, n13, D, mem_info_.gen, stream_, false);
                } else if (gu_code == CODE_MX8) {
                    launch_mx8_linear(body_dev, body_dev + static_cast<size_t>(n13) * D, x_sub, gu_buf, cur_m, n13, D, mem_info_.gen, stream_);
                } else if (gu_code == CODE_GGUF_RAW) {
                    launch_gguf_linear(body_dev, 0, 1, x_sub, gu_buf, cur_m, n13, D, inter, stream_);
                } else {
                    launch_sk_linear(body_dev + static_cast<size_t>(inter) * 2, gu_code, x_sub, gu_buf, cur_m, n13, D, mem_info_.gen, stream_);
                }
            }
            // 2. Fused SITU + optional S_K sq_xd_dn divide directly on FP32 gu_buf -> FP16 act_sub!
            k_situ_interleaved_sq<<<(cur_m * inter + 255) / 256, 256, 0, stream_>>>(
                gu_buf, sq_dn, act_sub, cur_m, inter, c_.situ_beta, c_.situ_lb);
        }

        // 3. Unpack w2 [D, inter] ONCE -> L3/MALL-resident 5.9 MB FP16 buffer -> hipBLASLt FP16 GEMM!
        float alpha2 = 1.0f;
        if (dn_code == CODE_SF4) {
            const uint8_t* p = body_dev + dn_offset;
            const uint8_t* s = p + static_cast<size_t>(D) * (inter >> 1);
            k_unpack_sf4_f16<<<(D * (inter >> 4) + 255) / 256, 256, 0, stream_>>>(p, s, w2_f16, D, inter);
            alpha2 = sf4_w2_outer * 16.0f;
        } else if (dn_code == CODE_MX8) {
            const uint8_t* w = body_dev + dn_offset;
            const uint8_t* s = w + static_cast<size_t>(D) * inter;
            k_unpack_mx8_f16<<<(D * (inter >> 5) + 255) / 256, 256, 0, stream_>>>(w, s, w2_f16, D, inter);
        } else if (dn_code == CODE_GGUF_RAW) {
            k_unpack_gguf_f16<<<(D * (inter >> 3) + 255) / 256, 256, 0, stream_>>>(body_dev, dn_offset, 0, w2_f16, D, inter, inter);
        } else {
            launch_unpack_sk_paired2_f16_dispatch(body_dev + dn_offset, dn_code, w2_f16, D, inter, stream_);
        }
        if (!blaslt_.gemm_f16_f32(w2_f16, act_buf, y_out_f32, m_e, D, inter, stream_, alpha2)) {
            if (dn_code == CODE_SF4) {
                const uint8_t* p = body_dev + dn_offset;
                launch_sf4_linear(p, p + static_cast<size_t>(D) * (inter >> 1), sf4_w2_outer, act_buf, y_out_f32, m_e, D, inter, mem_info_.gen, stream_, false);
            } else if (dn_code == CODE_MX8) {
                launch_mx8_linear(body_dev + dn_offset, body_dev + dn_offset + static_cast<size_t>(D) * inter, act_buf, y_out_f32, m_e, D, inter, mem_info_.gen, stream_);
            } else if (dn_code == CODE_GGUF_RAW) {
                launch_gguf_linear(body_dev, dn_offset, 0, act_buf, y_out_f32, m_e, D, inter, inter, stream_);
            } else {
                launch_sk_paired2_linear(body_dev + dn_offset, dn_code, reinterpret_cast<const half_t*>(body_dev), act_buf, y_out_f32, m_e, D, inter, stream_);
            }
        }
    }

    void launch_trunk_linear(const std::string& key, const float* X, float* Y, int M, int N, int K) {
        auto it_bf = trunk_bf16_.find(key);
        if (it_bf != trunk_bf16_.end()) {
            launch_bf16_opt(reinterpret_cast<const uint16_t*>(it_bf->second.dev_ptr), X, nullptr, Y, M, N, K);
        } else {
            launch_f32_linear(reinterpret_cast<const float*>(trunk_f32_.at(key).dev_ptr), X, nullptr, Y, M, N, K, stream_, mem_info_.gen);
        }
    }

    void clear_slot_sconv(int slot) {
        const int kv_dim = c_.n_kv * c_.head_dim;
        k_sconv_clear_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
            reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
            slot, max_slots_, c_.n_visits, kv_dim);
        k_sconv_clear_pair<<<dim3((c_.hidden + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
            reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
            slot, max_slots_, c_.n_visits, c_.hidden);
    }

    size_t vram_used_bytes() const noexcept {
        size_t tot = expert_gpu_arena_.bytes + d_exp_stage_.bytes + d_exp_w13_f16_.bytes + d_exp_w2_f16_.bytes;
        tot += hybrid_.allocated_bytes();
        for (const auto& b : trunk_qkvrg_) tot += b.bytes;
        for (const auto& kv : trunk_bf16_) tot += kv.second.bytes;
        for (const auto& kv : trunk_f32_) tot += kv.second.bytes;
        for (const auto& kv : packed_trunk_) tot += (model_ && model_->m.embed_host_tail && kv.second.buf.host_mapped) ? 0u : kv.second.buf.bytes;
        for (const auto& kv : static_sconv_) tot += kv.second.bytes;
        for (const auto& b : d_msg_queries_) tot += b.bytes;
        for (const auto& kv : dspark_bf16_) tot += kv.second.bytes;
        for (const auto& kv : dspark_f32_) tot += kv.second.bytes;
        for (const auto& p : swa_pools_) tot += p.allocated_bytes();
        for (const auto& p : glob_pools_) tot += p.allocated_bytes();
        tot += d_sconv_k_all_.bytes + d_sconv_v_all_.bytes + d_sconv_attn_all_.bytes + d_sconv_mlp_all_.bytes;
        if (r9700_) tot += r9700_->allocated_bytes();
        return tot;
    }

    bool ensure_peer_scratch(int B, std::string& err) {
        if (!ep2_active_ || B <= peer_scratch_B_) return true;
        const int D = c_.hidden;
        const int inter = c_.inter;
        const size_t tot_pairs = static_cast<size_t>(B) * c_.top_k;
        auto re0 = [&](GpuBuffer& b, size_t bytes) -> bool {
            free_gpu_buffer(b);
            return hip_ok(alloc_gpu_buffer(b, bytes, mem_info_.is_uma), "ep2 g0 scratch", err);
        };
        if (!re0(sc_peer_moe_out_, static_cast<size_t>(B) * D * sizeof(float))) return false;

        if (!ep2_p2p_) {
            if (h_ep_x_f16_) { (void)hipHostFree(h_ep_x_f16_); h_ep_x_f16_ = nullptr; }
            if (h_ep_ids_)   { (void)hipHostFree(h_ep_ids_);   h_ep_ids_ = nullptr; }
            if (h_ep_ws_)    { (void)hipHostFree(h_ep_ws_);    h_ep_ws_ = nullptr; }
            if (h_ep_y1_)    { (void)hipHostFree(h_ep_y1_);    h_ep_y1_ = nullptr; }
            if (!hip_ok(hipHostMalloc(reinterpret_cast<void**>(&h_ep_x_f16_), static_cast<size_t>(B) * D * sizeof(half_t), hipHostMallocDefault), "ep2 host x", err) ||
                !hip_ok(hipHostMalloc(reinterpret_cast<void**>(&h_ep_ids_),   tot_pairs * sizeof(int32_t), hipHostMallocDefault), "ep2 host ids", err) ||
                !hip_ok(hipHostMalloc(reinterpret_cast<void**>(&h_ep_ws_),    tot_pairs * sizeof(float), hipHostMallocDefault), "ep2 host ws", err) ||
                !hip_ok(hipHostMalloc(reinterpret_cast<void**>(&h_ep_y1_),    static_cast<size_t>(B) * D * sizeof(float), hipHostMallocDefault), "ep2 host y1", err)) {
                return false;
            }
        }

        if (!hip_ok(hipSetDevice(gpu1_id_), "hipSetDevice peer scratch", err)) return false;
        auto re1 = [&](GpuBuffer& b, size_t bytes) -> bool {
            free_gpu_buffer(b);
            return hip_ok(alloc_gpu_buffer(b, bytes, peer_mem_info_.is_uma), "ep2 g1 scratch", err);
        };
        const bool ok =
            re1(peer_sc_mlp_f16_,    static_cast<size_t>(B) * D * sizeof(half_t)) &&
            re1(peer_sc_topk_ids_,   tot_pairs * sizeof(int32_t)) &&
            re1(peer_sc_topk_w_,     tot_pairs * sizeof(float)) &&
            re1(peer_sc_moe_act_,    tot_pairs * inter * sizeof(half_t)) &&
            re1(peer_sc_moe_out_,    static_cast<size_t>(B) * D * sizeof(float)) &&
            re1(peer_sc_exp_off_,    129u * sizeof(int32_t)) &&
            re1(peer_sc_exp_cur_,    129u * sizeof(int32_t)) &&
            re1(peer_sc_bucket_tok_, tot_pairs * sizeof(int32_t)) &&
            re1(peer_sc_slotk_bidx_, tot_pairs * sizeof(int32_t)) &&
            re1(peer_sc_bucket_y_,   tot_pairs * D * sizeof(float));
        (void)hipSetDevice(gpu0_id_);
        if (!ok) return false;
        peer_scratch_B_ = B;
        return true;
    }

    // Launch GPU 1 peer experts asynchronously on peer_stream_ (overlaps with GPU 0 experts on stream_!).
    bool launch_peer_moe_async(int ip, int B, const half_t* mlpf16_g0, const int32_t* tk_i_g0, const float* tk_w_g0, std::string& err) {
        if (!ensure_peer_scratch(B, err)) return false;
        const int D = c_.hidden;
        const int tot_pairs = B * c_.top_k;
        const size_t x_bytes = static_cast<size_t>(B) * D * sizeof(half_t);
        const size_t idx_bytes = static_cast<size_t>(tot_pairs) * sizeof(int32_t);
        const size_t w_bytes = static_cast<size_t>(tot_pairs) * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(B) * D * sizeof(float);

        if (ep2_p2p_) {
            if (!hip_ok(hipEventRecord(ev_g0_to_g1_, stream_), "ep2 rec g0", err)) return false;
            if (!hip_ok(hipSetDevice(gpu1_id_), "ep2 set g1", err)) return false;
            if (!hip_ok(hipStreamWaitEvent(peer_stream_, ev_g0_to_g1_, 0), "ep2 wait g0", err)) {
                (void)hipSetDevice(gpu0_id_); return false;
            }
            if (!hip_ok(hipMemcpyPeerAsync(peer_sc_mlp_f16_.dev_ptr, gpu1_id_, mlpf16_g0, gpu0_id_, x_bytes, peer_stream_), "ep2 p2p x", err) ||
                !hip_ok(hipMemcpyPeerAsync(peer_sc_topk_ids_.dev_ptr, gpu1_id_, tk_i_g0, gpu0_id_, idx_bytes, peer_stream_), "ep2 p2p ids", err) ||
                !hip_ok(hipMemcpyPeerAsync(peer_sc_topk_w_.dev_ptr, gpu1_id_, tk_w_g0, gpu0_id_, w_bytes, peer_stream_), "ep2 p2p ws", err)) {
                (void)hipSetDevice(gpu0_id_); return false;
            }
        } else {
            if (!hip_ok(hipMemcpyAsync(h_ep_x_f16_, mlpf16_g0, x_bytes, hipMemcpyDeviceToHost, stream_), "ep2 d2h x", err) ||
                !hip_ok(hipMemcpyAsync(h_ep_ids_, tk_i_g0, idx_bytes, hipMemcpyDeviceToHost, stream_), "ep2 d2h ids", err) ||
                !hip_ok(hipMemcpyAsync(h_ep_ws_, tk_w_g0, w_bytes, hipMemcpyDeviceToHost, stream_), "ep2 d2h ws", err) ||
                !hip_ok(hipStreamSynchronize(stream_), "ep2 sync g0->h", err)) {
                return false;
            }
            if (!hip_ok(hipSetDevice(gpu1_id_), "ep2 set g1 bounce", err)) return false;
            if (!hip_ok(hipMemcpyAsync(peer_sc_mlp_f16_.dev_ptr, h_ep_x_f16_, x_bytes, hipMemcpyHostToDevice, peer_stream_), "ep2 h2d x", err) ||
                !hip_ok(hipMemcpyAsync(peer_sc_topk_ids_.dev_ptr, h_ep_ids_, idx_bytes, hipMemcpyHostToDevice, peer_stream_), "ep2 h2d ids", err) ||
                !hip_ok(hipMemcpyAsync(peer_sc_topk_w_.dev_ptr, h_ep_ws_, w_bytes, hipMemcpyHostToDevice, peer_stream_), "ep2 h2d ws", err)) {
                (void)hipSetDevice(gpu0_id_); return false;
            }
        }

        const GpuExpertDesc* p_exps = reinterpret_cast<const GpuExpertDesc*>(peer_d_layer_exps_[ip].dev_ptr);
        const half_t*  p_x   = reinterpret_cast<const half_t*>(peer_sc_mlp_f16_.dev_ptr);
        const int32_t* p_tki = reinterpret_cast<const int32_t*>(peer_sc_topk_ids_.dev_ptr);
        const float*   p_tkw = reinterpret_cast<const float*>(peer_sc_topk_w_.dev_ptr);
        half_t*        p_act = reinterpret_cast<half_t*>(peer_sc_moe_act_.dev_ptr);
        float*         p_by  = reinterpret_cast<float*>(peer_sc_bucket_y_.dev_ptr);
        float*         p_out = reinterpret_cast<float*>(peer_sc_moe_out_.dev_ptr);

        if (B <= 4) {
            k_moe_direct_w13_situ<<<dim3((c_.inter + 3) / 4, tot_pairs), 256, 0, peer_stream_>>>(
                p_exps, p_tki, p_x, p_act, B, c_.top_k, D, c_.inter, c_.situ_beta, c_.situ_lb);
            k_moe_direct_w2_par<<<dim3((D + 7) / 8, tot_pairs), 256, 0, peer_stream_>>>(
                p_exps, p_tki, p_act, p_by, B, c_.top_k, D, c_.inter);
            k_moe_direct_reduce<<<dim3((D + 255) / 256, B), 256, 0, peer_stream_>>>(
                p_by, p_tkw, p_out, B, c_.top_k, D);
        } else {
            int32_t* p_off = reinterpret_cast<int32_t*>(peer_sc_exp_off_.dev_ptr);
            int32_t* p_cur = reinterpret_cast<int32_t*>(peer_sc_exp_cur_.dev_ptr);
            int32_t* p_btk = reinterpret_cast<int32_t*>(peer_sc_bucket_tok_.dev_ptr);
            int32_t* p_s2b = reinterpret_cast<int32_t*>(peer_sc_slotk_bidx_.dev_ptr);
            if (B >= 16) {
                (void)hipMemsetAsync(p_off, 0, 129 * sizeof(int32_t), peer_stream_);
                const int cblks = std::min(64, (tot_pairs + 255) / 256);
                k_moe_count_buckets<<<cblks, 256, 0, peer_stream_>>>(p_tki, p_off, tot_pairs);
                k_moe_prefix_buckets<<<1, 128, 0, peer_stream_>>>(p_off, p_off, p_cur);
                k_moe_scatter_buckets<<<(tot_pairs + 255) / 256, 256, 0, peer_stream_>>>(p_tki, p_cur, p_btk, p_s2b, tot_pairs, c_.top_k);
            } else {
                k_moe_build_buckets<<<1, 128, 0, peer_stream_>>>(p_tki, p_off, p_btk, p_s2b, B, c_.top_k);
            }
            if (peer_mem_info_.gen != AmdGen::Rdna2 && peer_mem_info_.gen != AmdGen::Unknown) {
                const int mt = (B >= 1024) ? 8 : ((B >= 256) ? 4 : ((B >= 64) ? 2 : 1));
                const dim3 g13((2 * c_.inter + 127) / 128, c_.n_experts, mt);
                const dim3 g2((D + 127) / 128, c_.n_experts, mt);
                if (B >= 64) {
                    k_moe_grouped_w13_situ_wmma_128<<<g13, 256, 0, peer_stream_>>>(
                        p_exps, p_off, p_btk, p_x, p_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                    k_moe_grouped_w2_wmma_128<<<g2, 256, 0, peer_stream_>>>(
                        p_exps, p_off, p_act, p_by, D, c_.inter);
                } else {
                    k_moe_grouped_w13_situ_wmma<<<g13, 256, 0, peer_stream_>>>(
                        p_exps, p_off, p_btk, p_x, p_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                    k_moe_grouped_w2_wmma<<<g2, 256, 0, peer_stream_>>>(
                        p_exps, p_off, p_act, p_by, D, c_.inter);
                }
            } else {
                k_moe_grouped_w13_situ<<<dim3((c_.inter + 3) / 4, c_.n_experts), 256, 0, peer_stream_>>>(
                    p_exps, p_off, p_btk, p_x, p_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                k_moe_grouped_w2<<<dim3((D + 7) / 8, c_.n_experts), 256, 0, peer_stream_>>>(
                    p_exps, p_off, p_act, p_by, D, c_.inter);
            }
            k_moe_reduce_buckets_masked<<<dim3((D + 255) / 256, B), 256, 0, peer_stream_>>>(
                p_exps, p_tki, p_by, p_s2b, p_tkw, p_out, B, c_.top_k, D);
        }

        if (ep2_p2p_) {
            if (!hip_ok(hipMemcpyPeerAsync(sc_peer_moe_out_.dev_ptr, gpu0_id_, p_out, gpu1_id_, y_bytes, peer_stream_), "ep2 p2p y", err)) {
                (void)hipSetDevice(gpu0_id_); return false;
            }
        } else {
            if (!hip_ok(hipMemcpyAsync(h_ep_y1_, p_out, y_bytes, hipMemcpyDeviceToHost, peer_stream_), "ep2 d2h y", err)) {
                (void)hipSetDevice(gpu0_id_); return false;
            }
        }
        if (!hip_ok(hipEventRecord(ev_g1_done_, peer_stream_), "ep2 rec g1", err)) {
            (void)hipSetDevice(gpu0_id_); return false;
        }
        return hip_ok(hipSetDevice(gpu0_id_), "ep2 restore g0", err);
    }

    bool finish_peer_moe_add(int B, float* moeout_g0, std::string& err) {
        const int D = c_.hidden;
        if (ep2_p2p_) {
            if (!hip_ok(hipStreamWaitEvent(stream_, ev_g1_done_, 0), "ep2 wait g1", err)) return false;
        } else {
            if (!hip_ok(hipEventSynchronize(ev_g1_done_), "ep2 sync g1", err)) return false;
            if (!hip_ok(hipMemcpyAsync(sc_peer_moe_out_.dev_ptr, h_ep_y1_, static_cast<size_t>(B) * D * sizeof(float),
                                       hipMemcpyHostToDevice, stream_), "ep2 h2d y", err)) {
                return false;
            }
        }
        k_vec_add<<<(B * D + 255) / 256, 256, 0, stream_>>>(
            moeout_g0, reinterpret_cast<const float*>(sc_peer_moe_out_.dev_ptr), moeout_g0, B * D);
        return true;
    }

    // A scratch allocation that fails leaves part of the buffers freed: scratch_B_ goes back to 0 (the next call allocates again, at whatever size it asks) and the
    // step reports scratch_oom_, so forward_batch / forward_batch_cand can cut the batch in smaller pieces and go on instead of ending the run (R9700 FAST at --parallel >= 16
    // reads long prompts in big chunks).
    bool ensure_batch_scratch(int B, std::string& err) {
        const bool ok = ensure_batch_scratch_impl(B, err);
        if (!ok) {
            scratch_oom_ = true;
            scratch_B_ = 0;
            invalidate_graph();
        }
        return ok;
    }
    bool scratch_oom_ = false;   // the last forward_batch_chunk failed on a scratch allocation (nothing of its step ran)

    bool ensure_batch_scratch_impl(int B, std::string& err) {
        if (B <= scratch_B_) return true;
        if (r9700_v2()) {
            B = std::max(B, std::min(max_ctx_, 512));
        }
        const int D = c_.hidden;
        const int q_dim = c_.n_head * c_.head_dim;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const int r_dim = c_.n_head * c_.d_rel;
        const int qkvrg_dim = 2 * q_dim + r_dim + 2 * kv_dim;
        const int inter = c_.inter;
        const int n_exp = c_.n_experts;
        // #6580: Per-expert token count m_e can reach B * top_k (not just B). Cap single-expert scratch to
        // moe_gu_cap <= 512 (9 MiB max for sc_moe_gu_) and chunk any m_e > moe_gu_cap safely in callers!
        const int moe_gu_cap = std::max(B, std::min(B * c_.top_k, 512));
        const size_t x_bf16_k = static_cast<size_t>(std::max({2 * D, q_dim, 4096}));
        auto re = [&](GpuBuffer& b, size_t bytes) -> bool {
            free_gpu_buffer(b);
            return hip_ok(alloc_gpu_buffer(b, bytes, mem_info_.is_uma), "scratch alloc", err);
        };
        const bool r97_slim = (r9700_v2());
        const int b_qkvrg = (r97_slim && r9700_->q8_trunk_ready) ? std::min(B, 64) : B;
        const int b_ctrl  = (r97_slim && c_.gate_rank == 64 && (D & 63) == 0) ? std::min(B, 64) : B;
        const int b_rbias = ((r97_slim && (r9700_->cfg.gqa4_attn || (r9700_->cfg.fused_rel_attn && max_slots_ == 1))) ||
                             (halo_ && halo_->cfg.swa_fused && max_slots_ == 1)) ? std::min(B, 64) : B;
        const int b_bx16  = (r97_slim && !ep2_active_ && vram_experts_loaded_ == adj_dir_.size()) ? std::min(B, 64) : B;
        if (!re(sc_slot_ids_, B * 4) || !re(sc_pos_, B * 4) || !re(sc_tok_ids_, B * 4) || !re(sc_img_idx_, B * 4) ||
            !re(sc_want_idx_, B * 4) || !re(sc_grp_slot_, B * 4) || !re(sc_grp_off_, (B + 1) * 4) || !re(sc_grp_tok_, B * 4) ||
            !re(sc_x_bf16_, static_cast<size_t>(std::max(r97_slim ? b_qkvrg : B, 1025)) * x_bf16_k * sizeof(uint16_t)) ||
            !re(sc_qkvrg_out_, static_cast<size_t>(b_qkvrg) * qkvrg_dim * 4) ||
            !re(sc_cur_, static_cast<size_t>(B) * D * 4) || !re(sc_res_, static_cast<size_t>(B) * D * 4) ||
            !re(sc_in0_, static_cast<size_t>(B) * D * 4) || !re(sc_in1_, static_cast<size_t>(B) * D * 4) ||
            !re(sc_in2_, static_cast<size_t>(B) * D * 4) || !re(sc_mx3_, static_cast<size_t>(B) * 3 * D * 4) ||
            !re(sc_msgs_, static_cast<size_t>(B) * 4 * D * 4) || !re(sc_ctrl_tmp_, static_cast<size_t>(B) * D * 4) ||
            !re(sc_ctrl_in_, static_cast<size_t>(b_ctrl) * 2 * D * 4) || !re(sc_ctrl_gain_, static_cast<size_t>(b_ctrl) * D * 4) ||
            !re(sc_ctrl_forget_, static_cast<size_t>(b_ctrl) * D * 4) ||
            !re(sc_q_, static_cast<size_t>(B) * q_dim * 4) || !re(sc_k_raw_, static_cast<size_t>(B) * kv_dim * 4) ||
            !re(sc_v_raw_, static_cast<size_t>(B) * kv_dim * 4) || !re(sc_k_conv_, static_cast<size_t>(B) * kv_dim * 4) ||
            !re(sc_v_conv_, static_cast<size_t>(B) * kv_dim * 4) || !re(sc_r_raw_, static_cast<size_t>(B) * r_dim * 4) ||
            !re(sc_rel_bias_, static_cast<size_t>(b_rbias) * c_.n_head * c_.rel_extent * 4) ||
            !re(sc_sinks_, static_cast<size_t>(B) * c_.n_head * 4) || !re(sc_gate_a_, static_cast<size_t>(B) * q_dim * 4) ||
            !re(sc_k_dyn_, static_cast<size_t>(B) * c_.n_kv * 4 * 4) || !re(sc_v_dyn_, static_cast<size_t>(B) * c_.n_kv * 4 * 4) ||
            !re(sc_attn_out_, static_cast<size_t>(B) * q_dim * 4) ||
            !re(sc_splitkv_part_, static_cast<size_t>(std::max(B, 4)) * c_.n_head * 4 * 130 * 4) ||
            !re(sc_o_proj_, static_cast<size_t>(B) * D * 4) ||
            !re(sc_a_sconv_, static_cast<size_t>(B) * D * 4) || !re(sc_mlp_in_, static_cast<size_t>(B) * D * 4) ||
            !re(sc_mlp_f16_, static_cast<size_t>(moe_gu_cap) * D * sizeof(half_t)) ||
            !re(sc_r_logits_, static_cast<size_t>(B) * n_exp * 4) ||
            !re(sc_topk_ids_, static_cast<size_t>(B) * c_.top_k * 4) || !re(sc_topk_w_, static_cast<size_t>(B) * c_.top_k * 4) ||
            !re(sc_moe_act_, static_cast<size_t>(B) * c_.top_k * inter * sizeof(half_t)) ||
            !re(sc_moe_gu_, static_cast<size_t>(moe_gu_cap) * 2 * inter * 4) ||
            !re(sc_moe_ye_, static_cast<size_t>(moe_gu_cap) * D * 4) ||
            !re(sc_exp_off_, 129 * 4) ||
            !re(sc_exp_cur_, 128 * 4) ||
            !re(sc_x_q8_, static_cast<size_t>(B) * D) ||
            !re(sc_x_d_, static_cast<size_t>(B) * (D >> 4) * 4) ||
            !re(sc_act_q8_, static_cast<size_t>(B) * c_.top_k * inter) ||
            !re(sc_act_d_, static_cast<size_t>(B) * c_.top_k * (inter >> 4) * 4) ||
            !re(sc_bucket_tok_, static_cast<size_t>(B) * c_.top_k * 4) ||
            !re(sc_slotk_bidx_, static_cast<size_t>(B) * c_.top_k * 4) ||
            !re(sc_bucket_x_f16_, static_cast<size_t>(b_bx16) * c_.top_k * D * sizeof(half_t)) ||
            !re(sc_bucket_y_, static_cast<size_t>(B) * c_.top_k * D * 4) ||
            !re(sc_moe_out_, static_cast<size_t>(B) * D * 4) || !re(sc_m_sconv_, static_cast<size_t>(B) * D * 4) ||
            !re(sc_exp_tok_idx_, static_cast<size_t>(moe_gu_cap) * 4) || !re(sc_exp_tok_w_, static_cast<size_t>(moe_gu_cap) * 4) ||
            !re(sc_h_norm_, static_cast<size_t>(B) * D * 4) ||
            !re(sc_blk_ptrs_, 16 * sizeof(float*)) ||
            !re(sc_prelude_, static_cast<size_t>(B) * D * 4) || !re(sc_bank_out_, static_cast<size_t>(B) * D * 4)) {
            return false;
        }
        // Depth block pool (max 8 AttnRes blocks across 24 physical layers + 4 bank slots)
        sc_blocks_.resize(8);
        for (int i = 0; i < 8; ++i) if (!re(sc_blocks_[i], static_cast<size_t>(B) * D * 4)) return false;
        sc_bank_.resize(4);
        for (int i = 0; i < 4; ++i) if (!re(sc_bank_[i], static_cast<size_t>(B) * D * 4)) return false;
        for (int k = 0; k < 4; ++k) if (!re(sc_taps_[k], static_cast<size_t>(B) * D * 4)) return false;
        if (halo_ && halo_->cfg.pf_iu4 && B > halo_->iu4_scratch_B) {
            if (!re(halo_->d_iu4_x_q4, static_cast<size_t>(B) * (D >> 4) * sizeof(uint2)) ||
                !re(halo_->d_iu4_x_d16, static_cast<size_t>(B) * (D >> 4) * sizeof(float)) ||
                !re(halo_->d_iu4_a_q4, static_cast<size_t>(B) * c_.top_k * (inter >> 4) * sizeof(uint2)) ||
                !re(halo_->d_iu4_a_d16, static_cast<size_t>(B) * c_.top_k * (inter >> 4) * sizeof(float))) {
                return false;
            }
            halo_->iu4_scratch_B = B;
        }
        scratch_B_ = B;
        sc_moe_gu_cap_ = moe_gu_cap;
        return true;
    }

    bool ensure_dspark_scratch(int B, int D, int q_dim, int kv_dim, int inter, std::string& err) {
        if (ds_cur_.dev_ptr) return true;
        auto al = [&](GpuBuffer& b, size_t bytes) -> bool {
            return hip_ok(alloc_gpu_buffer(b, bytes, mem_info_.is_uma), "dspark scratch", err);
        };
        return al(ds_cur_, B * D * 4) && al(ds_res_, B * D * 4) && al(ds_h_, B * D * 4) &&
               al(ds_q_, B * q_dim * 4) && al(ds_k_, B * kv_dim * 4) && al(ds_v_, B * kv_dim * 4) &&
               al(ds_ao_, B * q_dim * 4) && al(ds_mg_, B * inter * 4) && al(ds_mu_, B * inter * 4) &&
               al(ds_qkv_, static_cast<size_t>(B) * (q_dim + 2 * kv_dim) * 4) &&
               al(ds_gu_, static_cast<size_t>(B) * 2 * inter * 4);
    }

    bool ensure_dspark_slot_cap(GpuSlotMeta& sl, int need_len, std::string& err) {
        if (need_len <= sl.dspark_cap) return true;
        const int max_cap = std::max(need_len, max_ctx_ + 16);
        const int new_cap = std::min(max_cap, std::max(need_len, std::max(256, sl.dspark_cap * 2)));
        const int kv_dim = dspark_cfg_.n_kv * dspark_cfg_.head_dim;
        const int D = dspark_cfg_.hidden;
        auto alloc_ds_buf = [&](GpuBuffer& dst, size_t bytes, const char* tag) -> bool {
            if (alloc_gpu_buffer(dst, bytes, mem_info_.is_uma) == hipSuccess) return true;
            if (!mem_info_.is_uma) {
                (void)hipGetLastError();
                if (alloc_gpu_buffer(dst, bytes, true, true) == hipSuccess) return true;
            }
            return hip_ok(hipErrorOutOfMemory, tag, err);
        };
        for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
            GpuBuffer nk, nv;
            if (!alloc_ds_buf(nk, static_cast<size_t>(new_cap) * kv_dim * 2, "ds k grow") ||
                !alloc_ds_buf(nv, static_cast<size_t>(new_cap) * kv_dim * 2, "ds v grow")) {
                free_gpu_buffer(nk); free_gpu_buffer(nv);
                return false;
            }
            if (sl.dspark_cap > 0) {
                const size_t old_b = static_cast<size_t>(sl.dspark_cap) * kv_dim * 2;
                (void)hipMemcpyAsync(nk.dev_ptr, sl.dspark_k[il].dev_ptr, old_b, hipMemcpyDefault, stream_);
                (void)hipMemcpyAsync(nv.dev_ptr, sl.dspark_v[il].dev_ptr, old_b, hipMemcpyDefault, stream_);
            }
            (void)hipStreamSynchronize(stream_);
            free_gpu_buffer(sl.dspark_k[il]); free_gpu_buffer(sl.dspark_v[il]);
            sl.dspark_k[il] = nk; sl.dspark_v[il] = nv;
        }
        GpuBuffer nf;
        if (!alloc_ds_buf(nf, static_cast<size_t>(new_cap) * D * 2, "ds frnn grow")) return false;
        if (sl.dspark_cap > 0) {
            (void)hipMemcpyAsync(nf.dev_ptr, sl.dspark_frnn.dev_ptr, static_cast<size_t>(sl.dspark_cap) * D * 2, hipMemcpyDefault, stream_);
            (void)hipStreamSynchronize(stream_);
        }
        free_gpu_buffer(sl.dspark_frnn);
        sl.dspark_frnn = nf;
        sl.dspark_cap = new_cap;
        return true;
    }

    bool load_vision_gpu(const std::string& path, std::string& err) {
        vision_.release();
        if (!vision_probe(path, vision_.info, err)) return false;
        strata::artifact::StrataFileReader rd;
        if (!rd.open(path, err)) return false;
        std::vector<uint8_t> s1;
        if (!rd.read_section(1, s1, err)) return false;

        for (const auto& kv : vision_.info.T) {
            const auto& vt = kv.second;
            size_t n = 1;
            for (int64_t d : vt.shape) n *= static_cast<size_t>(d);
            std::vector<float> f32(n);
            const uint8_t* src = s1.data() + vt.off;
            if (vt.fmt == F_BF16) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
                for (size_t i = 0; i < n; ++i) f32[i] = ink2::bf16_to_f32(p[i]);
            } else if (vt.fmt == F_F16) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
                for (size_t i = 0; i < n; ++i) f32[i] = ink2::fp16_to_f32(p[i]);
            } else {
                std::memcpy(f32.data(), src, n * 4);
            }

            if (kv.first == "model.visual.backbone.embeddings.class_embedding") vision_.h_cls = f32;
            else if (kv.first == "model.visual.backbone.embeddings.cls_position_embedding") vision_.h_cls_pos = f32;
            else if (kv.first == "model.visual.backbone.embeddings.position_embedding") vision_.h_pos_emb = f32;
            else if (kv.first == "model.visual.backbone.embeddings.patch_embedding.weight" ||
                     (vt.shape.size() >= 2 && vt.shape[0] >= 64 && (n / static_cast<size_t>(vt.shape[0])) >= 64)) {
                auto bf = f32_vec_to_bf16(f32);
                GpuBuffer b;
                if (!upload_raw(b, bf.data(), bf.size() * 2, err)) return false;
                vision_.w_bf16[kv.first] = b;
            } else {
                GpuBuffer b;
                if (!upload_raw(b, f32.data(), f32.size() * 4, err)) return false;
                vision_.w_f32[kv.first] = b;
            }
        }
        vision_.loaded = true;
        return true;
    }

    bool forward_batch_chunk(const StepBatch& batch, float* logits_out, TapCapture* taps_out, std::string& err,
                             CandRows* cand_out = nullptr, int32_t* argmax_out_host = nullptr) {
        const int B = batch.n_tokens;
        r9700_fp8_now_ = !r9700_ || r9700_fp8_rows_ok(batch);
        r9700_taps_fp8_now_ = r9700_ && r9700_taps_fp8_rows_ok(batch);
        const int D = c_.hidden;
        const int q_dim = c_.n_head * c_.head_dim;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const bool is_fp8 = (default_kv_dtype_ == KvDtype::FP8_E4M3);

        for (int b = 0; b < B; ++b) {
            const int s = batch.slot_ids[b];
            if (s < 0 || s >= max_slots_ || !slots_[s].allocated) {
                err = "hip: unallocated slot " + std::to_string(s);
                return false;
            }
            if (halo_ && halo_->cfg.pld && s < static_cast<int>(halo_->pld.size())) {
                halo_->pld[s].record(&batch.token_ids[b], 1, batch.pos[b]);
            }
        }
        if (!ensure_batch_scratch(B, err)) return false;

        // Detect whether all B tokens belong to distinct slots (fast parallel ShortConv) or grouped sequential per slot
        bool all_distinct_slots = true;
        std::vector<int> slot_seen(max_slots_, 0);
        for (int b = 0; b < B; ++b) {
            if (++slot_seen[batch.slot_ids[b]] > 1) all_distinct_slots = false;
        }
        int n_groups = 0;
        std::vector<int32_t> h_grp_slot, h_grp_off, h_grp_tok;
        if (!all_distinct_slots) {
            std::vector<std::vector<int32_t>> by_slot(max_slots_);
            for (int b = 0; b < B; ++b) by_slot[batch.slot_ids[b]].push_back(b);
            h_grp_off.push_back(0);
            for (int s = 0; s < max_slots_; ++s) {
                if (by_slot[s].empty()) continue;
                h_grp_slot.push_back(s);
                for (int32_t idx : by_slot[s]) h_grp_tok.push_back(idx);
                h_grp_off.push_back(static_cast<int32_t>(h_grp_tok.size()));
            }
            n_groups = static_cast<int>(h_grp_slot.size());
            (void)hipMemcpyAsync(sc_grp_slot_.dev_ptr, h_grp_slot.data(), h_grp_slot.size() * 4, hipMemcpyHostToDevice, stream_);
            (void)hipMemcpyAsync(sc_grp_off_.dev_ptr, h_grp_off.data(), h_grp_off.size() * 4, hipMemcpyHostToDevice, stream_);
            (void)hipMemcpyAsync(sc_grp_tok_.dev_ptr, h_grp_tok.data(), h_grp_tok.size() * 4, hipMemcpyHostToDevice, stream_);
        }

        // Pre-ensure KV pages exist for all tokens in batch across all 40 SWA & 8 Global pools
        // Keep >= 768 MiB free headroom on R9700 so amdgpu TTM never crosses the 31.8 GiB eviction cliff!
        const size_t kv_headroom = r9700_ ? (768ULL << 20) : 0u;
        for (int b = 0; b < B; ++b) {
            const int s = batch.slot_ids[b];
            const int p = batch.pos[b];
            const int swa_lp = (p % swa_ring_) >> 6;
            const int glb_lp = p >> 6;
            for (int i = 0; i < c_.n_swa_visits; ++i) {
                if (!swa_pools_[i].ensure_page(s, swa_lp, stream_, err, kv_headroom)) return false;
            }
            for (int i = 0; i < c_.n_global_visits; ++i) {
                if (!glob_pools_[i].ensure_page(s, glb_lp, stream_, err, kv_headroom)) return false;
            }
        }
        for (auto& p : swa_pools_) if (!p.sync_pt(stream_, err)) return false;
        for (auto& p : glob_pools_) if (!p.sync_pt(stream_, err)) return false;

        // Upload tiny batch descriptors
        (void)hipMemcpyAsync(sc_slot_ids_.dev_ptr, batch.slot_ids.data(), B * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_pos_.dev_ptr, batch.pos.data(), B * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_tok_ids_.dev_ptr, batch.token_ids.data(), B * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_img_idx_.dev_ptr, batch.img_embed_idx.data(), B * 4, hipMemcpyHostToDevice, stream_);

        // Record PLD token history ONLY when opt-in R9700 spec is enabled (ZERO work when OFF!)
        if (r9700_ && r9700_->cfg.spec_opt && !r9700_->bspec_rec_active) {
            for (int b = 0; b < B; ++b) {
                const int s = batch.slot_ids[b];
                if (s >= 0 && s < static_cast<int>(r9700_->pld.size())) {
                    r9700_->pld[s].record(batch.pos[b], batch.token_ids[b]);
                }
            }
        }

        // Upload image embeddings if present in this batch
        int max_img_row = -1;
        for (int b = 0; b < B; ++b) max_img_row = std::max(max_img_row, batch.img_embed_idx[b]);
        GpuBuffer d_img_emb;
        if (max_img_row >= 0 && batch.img_embeds != nullptr) {
            if (!upload_raw(d_img_emb, batch.img_embeds, static_cast<size_t>(max_img_row + 1) * D * 4, err)) return false;
        }

        // Detect single-slot speculative verify batch (recording <= 8 ShortConv inputs for exact partial rollback!)
        int rec_slot = -1;
        if (B >= 2 && B <= 8) {
            const int s0 = batch.slot_ids[0];
            bool same_slot = slots_[s0].has_snap && batch.pos[0] == slots_[s0].snap_seq_len;
            for (int b = 1; b < B && same_slot; ++b) {
                if (batch.slot_ids[b] != s0 || batch.pos[b] != batch.pos[0] + b) same_slot = false;
            }
            if (same_slot) {
                rec_slot = s0;
                slots_[s0].sconv_rec_n = B;
            }
        }
        // WS8: Detect uniform multi-slot speculative verify batch (n_groups >= 2, each group contiguous L in [2..4])
        bool multi_rec = false;
        int multi_rec_L = 0;
        if (halo_ && halo_->cfg.c64_opt && !halo_->cfg.exact_mode && rec_slot < 0 && !all_distinct_slots &&
            n_groups >= 2 && n_groups <= max_slots_ && (B % n_groups) == 0) {
            const int L = B / n_groups;
            if (L >= 2 && L <= 4) {
                bool ok_m = true;
                for (int g = 0; g < n_groups && ok_m; ++g) {
                    const int s = batch.slot_ids[g * L];
                    if (s < 0 || s >= max_slots_ || !slots_[s].has_snap || !slots_[s].sconv_rec_k.dev_ptr ||
                        batch.pos[g * L] != slots_[s].snap_seq_len) {
                        ok_m = false;
                        break;
                    }
                    for (int j = 1; j < L; ++j) {
                        if (batch.slot_ids[g * L + j] != s || batch.pos[g * L + j] != slots_[s].snap_seq_len + j) {
                            ok_m = false;
                            break;
                        }
                    }
                }
                if (ok_m) {
                    multi_rec = true;
                    multi_rec_L = L;
                    std::vector<uint16_t*> rpt(4u * n_groups, nullptr);
                    for (int g = 0; g < n_groups; ++g) {
                        auto& sl = slots_[batch.slot_ids[g * L]];
                        sl.sconv_rec_n = L;
                        rpt[0 * n_groups + g] = reinterpret_cast<uint16_t*>(sl.sconv_rec_k.dev_ptr);
                        rpt[1 * n_groups + g] = reinterpret_cast<uint16_t*>(sl.sconv_rec_v.dev_ptr);
                        rpt[2 * n_groups + g] = reinterpret_cast<uint16_t*>(sl.sconv_rec_attn.dev_ptr);
                        rpt[3 * n_groups + g] = reinterpret_cast<uint16_t*>(sl.sconv_rec_mlp.dev_ptr);
                    }
                    (void)hipMemcpyAsync(halo_->d_bspec_rec_ptrs.dev_ptr, rpt.data(),
                                         rpt.size() * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
                }
            }
        }
        // 0.2.23 default: the verify batches of the drafter (rec_slot >= 0) run with exact rows; only the fast kernel set drops that
        const ExactRowsScope exact_scope(exact_rows_, exact_verify_enabled_ && rec_slot >= 0 && !r9700_v2());

        bool is_contiguous_single_slot = (!all_distinct_slots && n_groups == 1 && B >= 16);
        for (int b = 1; b < B && is_contiguous_single_slot; ++b) {
            if (batch.slot_ids[b] != batch.slot_ids[0] || batch.pos[b] != batch.pos[0] + b) {
                is_contiguous_single_slot = false;
            }
        }

        // Prebuild Multi-Slot Grouped WMMA FlashAttention tiles for multi-slot prefill (C64 B=11,551) & C64 bspec (B=192)!
        bool use_r9700_ms_wmma = false;
        bool r9700_ms_swa_safe = false;
        int  r9700_ms_n_tiles = 0;
        if (r9700_v2() && r9700_->cfg.gqa4_attn && !all_distinct_slots &&
            !is_contiguous_single_slot && rec_slot < 0 && B >= 64 &&
            c_.head_dim == 128 && (c_.n_head == 24 || c_.n_head == 32) && c_.n_kv == 8 && c_.d_rel <= 16) {
            std::vector<r9700::MultiSlotAttnTile> ms_tiles;
            ms_tiles.reserve((B + 63) / 64 + max_slots_);
            std::vector<uint8_t> seen_run(max_slots_, 0);
            bool runs_ok = true;
            int max_run = 0;
            int max_end = 0;
            int r0 = 0;
            while (r0 < B) {
                const int s = batch.slot_ids[r0];
                if (s < 0 || s >= max_slots_ || seen_run[s]) { runs_ok = false; break; }
                seen_run[s] = 1;
                const int bp0 = batch.pos[r0];
                int r1 = r0 + 1;
                while (r1 < B && batch.slot_ids[r1] == s) {
                    if (batch.pos[r1] != bp0 + (r1 - r0)) { runs_ok = false; break; }
                    ++r1;
                }
                if (!runs_ok) break;
                const int n_r = r1 - r0;
                max_run = std::max(max_run, n_r);
                max_end = std::max(max_end, bp0 + n_r);
                const int nbq = (n_r + 63) / 64;
                for (int qb = 0; qb < nbq; ++qb) {
                    ms_tiles.push_back({r0, n_r, bp0, static_cast<int16_t>(s), static_cast<int16_t>(qb)});
                }
                r0 = r1;
            }
            if (runs_ok && max_run >= 16 && !ms_tiles.empty() && r9700_->ensure_ms_attn_tiles(static_cast<int>(ms_tiles.size()))) {
                (void)hipMemcpyAsync(r9700_->d_ms_attn_tiles.dev_ptr, ms_tiles.data(),
                                     ms_tiles.size() * sizeof(r9700::MultiSlotAttnTile), hipMemcpyHostToDevice, stream_);
                use_r9700_ms_wmma = true;
                r9700_ms_n_tiles = static_cast<int>(ms_tiles.size());
                r9700_ms_swa_safe = (max_run <= swa_ring_ - c_.swa_win + 1) || (max_end <= swa_ring_);
            }
        }

        // R9700 async_ckpt: capture exact ShortConv state at prompt_len - 1 during single-pass prefill!
        int async_ckpt_slot = -1;
        if (r9700_ && r9700_->cfg.async_ckpt && is_contiguous_single_slot && B >= 2 &&
            batch.want_logits[B - 1] && batch.slot_ids[0] < static_cast<int>(r9700_->pend_ckpt.size())) {
            const int s0 = batch.slot_ids[0];
            auto& pc = r9700_->pend_ckpt[s0];
            const size_t kv_one = 3u * static_cast<size_t>(kv_dim) * sizeof(uint16_t);
            const size_t h_one  = 3u * static_cast<size_t>(D) * sizeof(uint16_t);
            if (!pc.sc_k.dev_ptr) {
                if (alloc_gpu_buffer(pc.sc_k, static_cast<size_t>(c_.n_visits) * kv_one, false) != hipSuccess ||
                    alloc_gpu_buffer(pc.sc_v, static_cast<size_t>(c_.n_visits) * kv_one, false) != hipSuccess ||
                    alloc_gpu_buffer(pc.sc_attn, static_cast<size_t>(c_.n_visits) * h_one, false) != hipSuccess ||
                    alloc_gpu_buffer(pc.sc_mlp, static_cast<size_t>(c_.n_visits) * h_one, false) != hipSuccess) {
                    (void)hipGetLastError();
                    pc.release();
                }
            }
            if (pc.sc_k.dev_ptr) async_ckpt_slot = s0;
        }

        auto run_sconv = [&](const float* in_ptr, const std::string& sw_key, const float* dyn_ptr,
                             GpuBuffer& hist_pool_all, float* out_ptr, int C, int n_heads,
                             GpuBuffer* rec_pool = nullptr, int rec_visit = 0, int multi_kind = -1) {
            if (rec_slot >= 0 && rec_pool && rec_pool->dev_ptr) {
                const size_t one_visit = 8u * static_cast<size_t>(C) * sizeof(uint16_t);
                k_f32_to_bf16_vec<<<(B * C + 255) / 256, 256, 0, stream_>>>(
                    in_ptr, reinterpret_cast<uint16_t*>(rec_pool->dev_ptr + rec_visit * one_visit), B * C);
            } else if (multi_rec && multi_kind >= 0) {
                uint16_t* const* rp = reinterpret_cast<uint16_t* const*>(halo_->d_bspec_rec_ptrs.dev_ptr) + multi_kind * n_groups;
                k_sconv_rec_multi_halo<<<dim3((C + 255) / 256, B), 256, 0, stream_>>>(
                    in_ptr, rp, rec_visit, n_groups, multi_rec_L, C);
            }
            if (r9700_ && r9700_->bspec_rec_active) {
                GpuBuffer* brec = nullptr;
                if (&hist_pool_all == &d_sconv_k_all_) brec = &r9700_->d_bspec_rec_k;
                else if (&hist_pool_all == &d_sconv_v_all_) brec = &r9700_->d_bspec_rec_v;
                else if (&hist_pool_all == &d_sconv_attn_all_) brec = &r9700_->d_bspec_rec_attn;
                else if (&hist_pool_all == &d_sconv_mlp_all_) brec = &r9700_->d_bspec_rec_mlp;
                if (brec && brec->dev_ptr) {
                    r9700::k_r9700_bspec_sconv_record<<<dim3((C + 255) / 256, B), 256, 0, stream_>>>(
                        in_ptr, reinterpret_cast<uint16_t*>(brec->dev_ptr),
                        rec_visit, r9700_->bspec_rec_P, c_.n_visits, r9700_->bspec_rec_L, C);
                }
            }
            const float* sw = reinterpret_cast<const float*>(static_sconv_.at(sw_key).dev_ptr);
            const size_t visit_stride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(C) * sizeof(uint16_t);
            uint16_t* hp = reinterpret_cast<uint16_t*>(hist_pool_all.dev_ptr + rec_visit * visit_stride);
            if (all_distinct_slots) {
                k2_shortconv4_batched<<<dim3((C + 255) / 256, B), 256, 0, stream_>>>(
                    in_ptr, sw, dyn_ptr, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), hp, out_ptr, B, C, n_heads);
            } else if (is_contiguous_single_slot) {
                uint16_t* h_slot = hp + static_cast<size_t>(batch.slot_ids[0]) * 3 * C;
                k2_shortconv4_prefill_par<<<dim3((C + 255) / 256, (B + 15) / 16), 256, 0, stream_>>>(
                    in_ptr, sw, dyn_ptr, h_slot, out_ptr, B, C, n_heads);
                if (async_ckpt_slot >= 0) {
                    auto& pc = r9700_->pend_ckpt[async_ckpt_slot];
                    GpuBuffer* psc = nullptr;
                    if (&hist_pool_all == &d_sconv_k_all_) psc = &pc.sc_k;
                    else if (&hist_pool_all == &d_sconv_v_all_) psc = &pc.sc_v;
                    else if (&hist_pool_all == &d_sconv_attn_all_) psc = &pc.sc_attn;
                    else if (&hist_pool_all == &d_sconv_mlp_all_) psc = &pc.sc_mlp;
                    if (psc && psc->dev_ptr) {
                        uint16_t* dst = reinterpret_cast<uint16_t*>(psc->dev_ptr) + static_cast<size_t>(rec_visit) * 3u * C;
                        r9700::k_r9700_sconv_save_prelast<<<(C + 255) / 256, 256, 0, stream_>>>(in_ptr, h_slot, dst, B - 1, C);
                    }
                }
                k2_shortconv4_update_hist<<<(C + 255) / 256, 256, 0, stream_>>>(in_ptr, h_slot, B, C);
            } else {
                k2_shortconv4_grouped_seq<<<dim3((C + 255) / 256, n_groups), 256, 0, stream_>>>(
                    in_ptr, sw, dyn_ptr, reinterpret_cast<const int32_t*>(sc_grp_slot_.dev_ptr),
                    reinterpret_cast<const int32_t*>(sc_grp_off_.dev_ptr), reinterpret_cast<const int32_t*>(sc_grp_tok_.dev_ptr),
                    hp, out_ptr, n_groups, C, n_heads);
            }
        };

        const bool use_bf16_blk = (halo_ && !halo_->cfg.exact_mode && !exact_rows_ && B >= 64 && (D & 3) == 0);
        auto run_attnres = [&](const std::vector<const float*>& ptrs, const float* cur_p, const float* q_p,
                               int nq, float* out_p) {
            BlockPtrs12 bp{};
            const int nb = static_cast<int>(ptrs.size());
            for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = ptrs[i];
            if (use_bf16_blk) {
                if (nq == 3) {
                    k1_attn_res_mix_multi<3, true><<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, D);
                } else if (nq == 4) {
                    k1_attn_res_mix_multi<4, true><<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, D);
                } else {
                    k1_attn_res_mix<true><<<dim3(nq, B), 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, nq, D);
                }
            } else {
                if (nq == 3) {
                    k1_attn_res_mix_multi<3, false><<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, D);
                } else if (nq == 4) {
                    if (r9700_v2() && !exact_rows_ && B <= 256 && D == 2304) {
                        r9700::k_r9700_attnres_mix4<<<dim3(4, B), 576, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, D);
                    } else {
                        k1_attn_res_mix_multi<4, false><<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, D);
                    }
                } else {
                    k1_attn_res_mix<false><<<dim3(nq, B), 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, nq, D);
                }
            }
        };

        auto run_attnres_norm = [&](const std::vector<const float*>& ptrs, const float* cur_p, const float* q_p,
                                    const float* nw_p, float* out_p) {
            BlockPtrs12 bp{};
            const int nb = static_cast<int>(ptrs.size());
            for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = ptrs[i];
            if ((D & 3) == 0 && D <= 4096) {
                if (use_bf16_blk) {
                    k1_attn_res_mix_norm_fused<true><<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, nw_p, out_p, B, D, c_.rms_eps);
                } else {
                    k1_attn_res_mix_norm_fused<false><<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, nw_p, out_p, B, D, c_.rms_eps);
                }
            } else {
                k1_attn_res_mix<false><<<dim3(1, B), 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, 1, D);
                k_rms_norm_rows<<<B, 256, 0, stream_>>>(out_p, nw_p, out_p, B, D, c_.rms_eps);
            }
        };

        // Pre-prepare DSpark context buffers/ptrs BEFORE HIP Graph capture so update_dspark_ctx_gpu runs 100% INSIDE the graph!
        const bool do_df2_ctx = has_df2_ && batch.capture_taps;
        if (do_df2_ctx && !df2_prepare(batch, err)) return false;
        const bool do_dspark_ctx = has_dspark_ && batch.capture_taps && h_dspark_fuse_.size() >= 16;
        if (do_dspark_ctx) {
            if (!prepare_dspark_ctx_ptrs(batch, err)) return false;
        }

        // Check eligibility for HIP Graph Capture (all distinct slots, all GPU-resident layers, no images/host-taps, want all logits)
        bool all_gpu_layers = true;
        for (bool ok_l : layer_all_gpu_) if (!ok_l) { all_gpu_layers = false; break; }
        bool all_want_logits = (logits_out != nullptr || cand_out != nullptr);
        for (int b = 0; b < B && all_want_logits; ++b) if (!batch.want_logits[b]) all_want_logits = false;
        const bool need_taps = (taps_out != nullptr) || ((has_dspark_ || has_df2_) && batch.capture_taps);

        int max_batch_pos = 0;
        for (int b = 0; b < B; ++b) max_batch_pos = std::max(max_batch_pos, batch.pos[b]);
        uint64_t kv_gen_sum = (dspark_ptr_gen_ ^ (r9700_v2() ? (r9700_attn_tier(max_batch_pos) << 58) : 0ULL)) ^ r9700_scratch_gen_mix();
        for (const auto& p : swa_pools_) kv_gen_sum += p.pool_gen;
        for (const auto& p : glob_pools_) kv_gen_sum += p.pool_gen;

        // Pre-prepare R9700 FAST scratch BEFORE HIP Graph capture so zero hipMalloc happens inside stream capture!
        if (r9700_v2()) {
            const int n_want_est = (cand_out != nullptr || argmax_out_host != nullptr) ? batch.count_logits() : 0;
            if (!r9700_prepare_fast_scratch(B, n_want_est, r9700_->cfg.gqa4_attn, cand_out != nullptr, err)) {
                return false;
            }
        }

        const int prof_mode = (std::getenv("STRATA_HIP_PROF") ? std::atoi(std::getenv("STRATA_HIP_PROF")) : 0);
        bool use_graph = (prof_mode < 2) && all_gpu_layers && all_want_logits && max_img_row < 0 && taps_out == nullptr &&
                         !(r9700_ && r9700_->bspec_rec_active) &&
                         ((all_distinct_slots && rec_slot < 0 && B <= 64) ||
                          (!all_distinct_slots && rec_slot >= 0 && n_groups == 1 && B >= 2 && B <= 8));
        // Skip 38 ms HIP Graph capture+instantiate on short / transient (kv_gen_sum, B) steps (e.g. 64-tok post-doc decode!):
        if (use_graph && r9700_v2() && all_distinct_slots) {
            static const int g_warm_env = r9700::detail::parse_env_int("STRATA_INK_R9700_GRAPH_WARM", -1);
            const int warm_need = (g_warm_env >= 0) ? g_warm_env : 1;
            if (r9700_->graph_seen_gen != kv_gen_sum || r9700_->graph_seen_B != B) {
                r9700_->graph_seen_gen = kv_gen_sum;
                r9700_->graph_seen_B = B;
                r9700_->graph_seen_cnt = 1;
            } else {
                ++r9700_->graph_seen_cnt;
            }
            if (r9700_->graph_seen_cnt <= warm_need &&
                !(graph_exec_ != nullptr && graph_B_ == B && graph_need_taps_ == need_taps &&
                  graph_kv_gen_ == kv_gen_sum && graph_scratch_B_ == scratch_B_)) {
                use_graph = false;
            }
        }
        const bool is_verify_graph = use_graph && !all_distinct_slots;
        const bool want_cand_graph = (cand_out != nullptr && r9700_ != nullptr);
        // The Q4 screen head only serves rows that are greedy (or drafted); a batch with a sampling row takes the exact unembed + top-128 (batch.sampled_rows, set by the serve loop).
        const bool r9700_q4_cand_graph = (want_cand_graph && r9700_v2() && r9700_->screen_q4_full_vocab > 0 && !batch.sampled_rows);

        auto finish_cand_extract = [&](int n_want, bool already_extracted = false) -> bool {
            if (!cand_out || !r9700_) return true;
            const int V = c_.vocab_unpadded;
            const int K = std::min(kInkCandidates, V);
            cand_out->rows = n_want;
            cand_out->k = K;
            if (n_want <= 0) return true;
            if (!already_extracted) {
                if (!r9700_->ensure_cand_cap(n_want)) {
                    err = "[ink-hip] r9700 cand_rows scratch alloc failed";
                    return false;
                }
                r9700::k_r9700_logits_topk128<<<n_want, 256, 0, stream_>>>(
                    reinterpret_cast<const float*>(sc_logits_.dev_ptr),
                    reinterpret_cast<float*>(r9700_->d_cand_val.dev_ptr),
                    reinterpret_cast<int32_t*>(r9700_->d_cand_idx.dev_ptr),
                    r9700_->d_cand_fin.dev_ptr, n_want, V);
            }
            const size_t vb = static_cast<size_t>(n_want) * kInkCandidates * sizeof(float);
            const size_t ib = static_cast<size_t>(n_want) * kInkCandidates * sizeof(int32_t);
            if (!hip_ok(hipMemcpyAsync(r9700_->h_cand_val, r9700_->d_cand_val.dev_ptr, vb, hipMemcpyDeviceToHost, stream_), "cand val D2H", err) ||
                !hip_ok(hipMemcpyAsync(r9700_->h_cand_idx, r9700_->d_cand_idx.dev_ptr, ib, hipMemcpyDeviceToHost, stream_), "cand idx D2H", err) ||
                !hip_ok(hipMemcpyAsync(r9700_->h_cand_fin, r9700_->d_cand_fin.dev_ptr, n_want, hipMemcpyDeviceToHost, stream_), "cand fin D2H", err) ||
                !hip_ok(hipStreamSynchronize(stream_), "cand sync", err)) {
                return false;
            }
            cand_out->val.assign(r9700_->h_cand_val, r9700_->h_cand_val + static_cast<size_t>(n_want) * kInkCandidates);
            cand_out->idx.assign(r9700_->h_cand_idx, r9700_->h_cand_idx + static_cast<size_t>(n_want) * kInkCandidates);
            cand_out->finite.assign(r9700_->h_cand_fin, r9700_->h_cand_fin + n_want);
            return true;
        };

        if (use_graph) {
            const int V = c_.vocab_unpadded;
            const size_t lbytes = static_cast<size_t>(B) * V * sizeof(float);
            if (want_cand_graph && !r9700_->ensure_cand_cap(B)) {
                err = "[ink-hip] r9700 cand_rows graph alloc failed";
                return false;
            }
            if (!r9700_q4_cand_graph && sc_logits_.bytes < lbytes) {
                invalidate_graph();
                free_gpu_buffer(sc_logits_);
                hipError_t le = alloc_gpu_buffer(sc_logits_, lbytes, mem_info_.is_uma);
                if (le != hipSuccess && r9700_) {
                    (void)hipGetLastError();
                    le = alloc_gpu_buffer(sc_logits_, lbytes, true);
                }
                if (!hip_ok(le, "logits buf", err)) return false;
            }
            std::vector<int32_t> want_seq(B);
            for (int b = 0; b < B; ++b) want_seq[b] = b;
            (void)hipMemcpyAsync(sc_want_idx_.dev_ptr, want_seq.data(), B * 4, hipMemcpyHostToDevice, stream_);

            hipGraphExec_t& g_exec = is_verify_graph ? graph_verify_exec_[B] : graph_exec_;
            const bool r9700_cand_ok = (!r9700_ || (r9700_->cand_in_graph == want_cand_graph && (!want_cand_graph || r9700_->cand_graph_q4 == r9700_q4_cand_graph)));
            const bool g_hit = r9700_cand_ok && (is_verify_graph
                ? (g_exec != nullptr && vgraph_slot_[B] == rec_slot &&
                   vgraph_need_taps_[B] == need_taps && vgraph_kv_gen_[B] == kv_gen_sum && vgraph_scratch_B_[B] == scratch_B_)
                : (g_exec != nullptr && graph_B_ == B && graph_need_taps_ == need_taps &&
                   graph_kv_gen_ == kv_gen_sum && graph_scratch_B_ == scratch_B_));

            if (g_hit) {
                if (!hip_ok(hipGraphLaunch(g_exec, stream_), "hipGraphLaunch", err)) return false;
                for (int b = 0; b < B; ++b) {
                    auto& sl = slots_[batch.slot_ids[b]];
                    sl.seq_len = std::max(sl.seq_len, batch.pos[b] + 1);
                    if (do_dspark_ctx) sl.dspark_len = std::max(sl.dspark_len, batch.pos[b] + 1);
                }
                if (cand_out != nullptr) return finish_cand_extract(B, /*already_extracted=*/true);
                if (!hip_ok(hipMemcpyAsync(logits_out, sc_logits_.dev_ptr, lbytes, hipMemcpyDeviceToHost, stream_),
                            "logits D2H", err)) return false;
                return hip_ok(hipStreamSynchronize(stream_), "graph sync", err);
            }
            if (is_verify_graph) {
                if (graph_verify_exec_[B]) { (void)hipGraphExecDestroy(graph_verify_exec_[B]); graph_verify_exec_[B] = nullptr; }
            } else {
                if (graph_exec_) { (void)hipGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
            }
            if (!hip_ok(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal), "hipStreamBeginCapture", err)) {
                return false;
            }
        }

        // 1. Embeddings
        float* cur = reinterpret_cast<float*>(sc_cur_.dev_ptr);
        const auto& emb_pk = packed_trunk_.at("model.llm.embed.weight");
        k_embed_lookup<<<B, 256, 0, stream_>>>(
            emb_pk.buf.dev_ptr, emb_pk.info.fmt, static_cast<int>(emb_pk.info.rows()),
            f32_ptr("model.llm.embed_norm.weight"),
            reinterpret_cast<const int32_t*>(sc_tok_ids_.dev_ptr),
            reinterpret_cast<const int32_t*>(sc_img_idx_.dev_ptr),
            reinterpret_cast<const float*>(d_img_emb.dev_ptr),
            cur, B, D, c_.rms_eps);

        auto maybe_tap = [&](int visit_id, const float* vec) {
            static const bool notap = std::getenv("STRATA_INK_DFLASH2_NOTAP") != nullptr;   // ablation only
            if (!need_taps || notap) return;
            for (int k = 0; k < 4 && k < static_cast<int>(dspark_cfg_.target_visits.size()); ++k) {
                if (dspark_cfg_.target_visits[k] == visit_id) {
                    if (r9700_v2() && !exact_rows_) {
                        r9700::launch_r9700_copy_f32(sc_taps_[k].dev_ptr, vec, static_cast<size_t>(B) * D, stream_);
                    } else {
                        (void)hipMemcpyAsync(sc_taps_[k].dev_ptr, vec, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    }
                }
            }
        };

        // Depth block tracking (pointers into sc_blocks_[] / sc_bank_[])
        int n_blocks = 0;
        int n_prelude_blocks = 0;
        int n_bank = 0;
        std::vector<const float*> blk_ptrs;
        std::vector<const float*> bank_ptrs;

        float* in0   = reinterpret_cast<float*>(sc_in0_.dev_ptr);
        float* in1   = reinterpret_cast<float*>(sc_in1_.dev_ptr);
        float* in2   = reinterpret_cast<float*>(sc_in2_.dev_ptr);
        float* mx3   = reinterpret_cast<float*>(sc_mx3_.dev_ptr);
        float* msgs  = reinterpret_cast<float*>(sc_msgs_.dev_ptr);
        float* q     = reinterpret_cast<float*>(sc_q_.dev_ptr);
        float* k_raw = reinterpret_cast<float*>(sc_k_raw_.dev_ptr);
        float* v_raw = reinterpret_cast<float*>(sc_v_raw_.dev_ptr);
        float* k_cv  = reinterpret_cast<float*>(sc_k_conv_.dev_ptr);
        float* v_cv  = reinterpret_cast<float*>(sc_v_conv_.dev_ptr);
        float* r_raw = reinterpret_cast<float*>(sc_r_raw_.dev_ptr);
        float* rbias = reinterpret_cast<float*>(sc_rel_bias_.dev_ptr);
        float* sinks = reinterpret_cast<float*>(sc_sinks_.dev_ptr);
        float* gatea = reinterpret_cast<float*>(sc_gate_a_.dev_ptr);
        float* k_dyn = reinterpret_cast<float*>(sc_k_dyn_.dev_ptr);
        float* v_dyn = reinterpret_cast<float*>(sc_v_dyn_.dev_ptr);
        float* aout  = reinterpret_cast<float*>(sc_attn_out_.dev_ptr);
        float* oproj = reinterpret_cast<float*>(sc_o_proj_.dev_ptr);
        float* asc   = reinterpret_cast<float*>(sc_a_sconv_.dev_ptr);
        float* mlpin = reinterpret_cast<float*>(sc_mlp_in_.dev_ptr);
        half_t* mlpf16 = reinterpret_cast<half_t*>(sc_mlp_f16_.dev_ptr);
        float* rlog  = reinterpret_cast<float*>(sc_r_logits_.dev_ptr);
        int32_t* tk_i = reinterpret_cast<int32_t*>(sc_topk_ids_.dev_ptr);
        float*   tk_w = reinterpret_cast<float*>(sc_topk_w_.dev_ptr);
        float* moeout = reinterpret_cast<float*>(sc_moe_out_.dev_ptr);
        float* msc   = reinterpret_cast<float*>(sc_m_sconv_.dev_ptr);

        const bool prof_on = (!use_graph && ((prof_mode == 1 && B >= 64) || prof_mode >= 2));
        hipEvent_t pev[11]{};
        double p_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (prof_on) {
            for (int i = 0; i < 11; ++i) (void)hipEventCreate(&pev[i]);
        }
        auto pmark = [&](int idx) {
            if (prof_on) (void)hipEventRecord(pev[idx], stream_);
        };
        auto pflush = [&]() {
            if (!prof_on) return;
            (void)hipEventSynchronize(pev[8]);
            for (int i = 0; i < 8; ++i) {
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, pev[i], pev[i + 1]);
                p_acc[i] += ms;
            }
        };

        const bool use_pass_msgs_all12 =
            (r9700_v2() && !exact_rows_ && r9700_->q8_ctrl_ready &&
             r9700_->d_core_msg_q.dev_ptr != nullptr && B <= r9700_->pass_msg_cap &&
             D == 2304 && (c_.core_end - c_.core_start) == 12);
        const int8_t* pass_mq8_ip = nullptr;
        const float*  pass_msc_ip = nullptr;

        int visit = 0;
        auto run_visit = [&](int ip, bool has_msgs) -> bool {
            pmark(0);
            maybe_tap(visit, cur);
            const std::string p = "model.llm.layers." + std::to_string(ip);
            const bool is_swa = c_.is_swa[ip] != 0;
            const int kv_slot = c_.visit_kv_slot[visit];

            // k1: AttnRes + optional loop controllers + input RMSNorm (zero unnecessary D2D copies + fused AttnRes+Norm!)
            float* q_in = in0;
            float* k_in = in1;
            float* v_in = in2;
            bool attn_norm_done = false;
            bool r9700_qkv_already_quant = false;
            const bool r9700_qkv_nq =
                (r9700_v2() && !exact_rows_ && B <= 256 && D == 2304 &&
                 r9700_->q8_trunk_ready && ip < static_cast<int>(r9700_->q8_qkvrg.size()) && r9700_->q8_qkvrg[ip].ready);
            const bool batch3_ctrl = (has_msgs && B <= 12 && (D & 3) == 0);
            const bool r9700_wmma3_ctrl = (has_msgs && r9700_v2() && !exact_rows_ &&
                                           B >= 13 && c_.gate_rank == 64 && (D & 63) == 0);
            bool r9700_ctrl_rms_done = false;
            bool r9700_ctrl_q8_packed = false;
            const bool r9700_use_ctrl_q8 = (r9700_v2() && !exact_rows_ && r9700_->q8_ctrl_ready &&
                                            B <= 256 && D == 2304 && ip >= c_.core_start && ip < c_.core_end);
            if (r9700_qkv_nq && !has_msgs) {
                int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                const int pin_col = r9700_->q8_qkvrg[ip].pin_col;
                if (ip > 0) {
                    const float* q_res = f32_ptr("model.llm.attn_res.attn_queries." + std::to_string(ip - 1));
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    if (is_swa) {
                        r9700::k_r9700_attnres_norm_quant_q8pin<1, 0><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res, FPtr3{{f32_ptr(p + ".attn_norm.weight"), nullptr, nullptr}},
                            MutFPtr3{{in0, nullptr, nullptr}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                        k_in = in0;
                        v_in = in0;
                    } else {
                        r9700::k_r9700_attnres_norm_quant_q8pin<3, 0><<<dim3(3, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res,
                            FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}},
                            MutFPtr3{{in0, in1, in2}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                    }
                } else {
                    if (is_swa) {
                        r9700::k_r9700_rms_norm_quant_q8pin<1, 0><<<dim3(1, B), 256, 0, stream_>>>(
                            FPtr3{{cur, nullptr, nullptr}}, FPtr3{{f32_ptr(p + ".attn_norm.weight"), nullptr, nullptr}},
                            MutFPtr3{{in0, nullptr, nullptr}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                        k_in = in0;
                        v_in = in0;
                    } else {
                        r9700::k_r9700_rms_norm_quant_q8pin<3, 0><<<dim3(3, B), 256, 0, stream_>>>(
                            FPtr3{{cur, cur, cur}},
                            FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}},
                            MutFPtr3{{in0, in1, in2}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                    }
                }
                attn_norm_done = true;
                r9700_qkv_already_quant = true;
            } else if (ip > 0) {
                const float* q_res = f32_ptr("model.llm.attn_res.attn_queries." + std::to_string(ip - 1));
                if (has_msgs && r9700_use_ctrl_q8 && r9700_qkv_nq) {
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    int8_t* cq8 = reinterpret_cast<int8_t*>(r9700_->d_ctrl_cin_q8.dev_ptr);
                    float*  csc = reinterpret_cast<float*>(r9700_->d_ctrl_cin_sc.dev_ptr);
                    if (use_pass_msgs_all12 && pass_mq8_ip != nullptr) {
                        if (is_swa) {
                            r9700::k_r9700_attnres_c_q8<1><<<dim3(1, B), 576, 0, stream_>>>(
                                bp, nb, cur, q_res, MutFPtr3{{in0, nullptr, nullptr}}, cq8, csc, B, D);
                        } else {
                            r9700::k_r9700_attnres_c_q8<3><<<dim3(3, B), 576, 0, stream_>>>(
                                bp, nb, cur, q_res, MutFPtr3{{in0, in1, in2}}, cq8, csc, B, D);
                        }
                    } else if (is_swa) {
                        r9700::k_r9700_attnres_and_ctrl_q8<3, true><<<dim3(3, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, nullptr, nullptr}}, msgs, 0, cq8, csc, B, D);
                    } else {
                        r9700::k_r9700_attnres_and_ctrl_q8<3, false><<<dim3(3, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, in1, in2}}, msgs, 0, cq8, csc, B, D);
                    }
                    r9700_ctrl_q8_packed = true;
                } else if (has_msgs && batch3_ctrl && r9700_v2() && !exact_rows_ && D == 2304) {
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    float* ic3 = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
                    float* im3 = ic3 + 3 * B;
                    if (is_swa) {
                        r9700::k_r9700_attnres_and_ctrl_rms<3, true><<<dim3(3, B), 256, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, nullptr, nullptr}}, msgs, 0, ic3, im3, B, D);
                    } else {
                        r9700::k_r9700_attnres_and_ctrl_rms<3, false><<<dim3(3, B), 256, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, in1, in2}}, msgs, 0, ic3, im3, B, D);
                    }
                    r9700_ctrl_rms_done = true;
                } else if (is_swa) {
                    if (!has_msgs) {
                        run_attnres_norm(blk_ptrs, cur, q_res, f32_ptr(p + ".attn_norm.weight"), in0);
                        k_in = in0;
                        v_in = in0;
                        attn_norm_done = true;
                    } else {
                        run_attnres(blk_ptrs, cur, q_res, 1, in0);
                        if (!batch3_ctrl && !r9700_wmma3_ctrl) {
                            (void)hipMemcpyAsync(in1, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                            (void)hipMemcpyAsync(in2, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                        }
                    }
                } else {
                    run_attnres(blk_ptrs, cur, q_res, 3, mx3);
                    k_split_attnres3<<<(B * D + 255) / 256, 256, 0, stream_>>>(mx3, in0, in1, in2, B, D);
                }
            } else {
                q_in = in0;
                if (!is_swa || has_msgs) {
                    (void)hipMemcpyAsync(in0, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    (void)hipMemcpyAsync(in1, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    (void)hipMemcpyAsync(in2, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                }
            }

            float* ctrl_inv_c = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
            float* ctrl_inv_m = ctrl_inv_c + B;
            float* ctrl_gate  = ctrl_inv_m + B;

            auto run_loop_ctrl = [&](float* target_in, int msg_ch, const std::string& cp, bool skip_rms = false) {
                if (!skip_rms) {
                    k1_loop_ctrl_rms<<<B, 256, 0, stream_>>>(target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, B, D);
                }
                const bool is_bf = trunk_bf16_.count(cp + ".down_weight") > 0;
                if (B >= 32) {
                    float* cin = reinterpret_cast<float*>(sc_ctrl_in_.dev_ptr);
                    float* cg  = reinterpret_cast<float*>(sc_ctrl_gain_.dev_ptr);
                    float* cf  = reinterpret_cast<float*>(sc_ctrl_forget_.dev_ptr);
                    if (is_bf && c_.gate_rank == 64 && mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
                        if (blaslt_.ready() && sc_x_bf16_.bytes >= static_cast<size_t>(B) * 2 * D * sizeof(uint16_t)) {
                            uint16_t* cin_bf = reinterpret_cast<uint16_t*>(sc_x_bf16_.dev_ptr);
                            k1_loop_ctrl_pack_in_bf16<<<dim3(((D >> 2) + 255) / 256, B), 256, 0, stream_>>>(
                                target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, cin_bf, B, D);
                            if (!blaslt_.gemm_bf16_f32(bf16_ptr(cp + ".down_weight"), cin_bf, ctrl_gate, B, 64, 2 * D, stream_, 1.0f)) {
                                k1_loop_ctrl_down_wmma_fused<<<dim3(1, (B + 63) / 64), 128, 0, stream_>>>(
                                    target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m,
                                    bf16_ptr(cp + ".down_weight"), ctrl_gate, B, D);
                            }
                        } else {
                            // Fused WMMA down (ZERO 37.7 MB cin DRAM!) + fused WMMA up (ZERO 37.7 MB cg/cf DRAM!)
                            k1_loop_ctrl_down_wmma_fused<<<dim3(1, (B + 63) / 64), 128, 0, stream_>>>(
                                target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m,
                                bf16_ptr(cp + ".down_weight"), ctrl_gate, B, D);
                        }
                        k1_loop_ctrl_up_wmma_fused<<<dim3((D + 63) / 64, (B + 63) / 64), 128, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_gate,
                            bf16_ptr(cp + ".gain_weight"), bf16_ptr(cp + ".forget_weight"), B, D);
                    } else if (is_bf) {
                        k1_loop_ctrl_pack_in<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, cin, B, D);
                        launch_bf16_opt(bf16_ptr(cp + ".down_weight"),   cin,       nullptr, ctrl_gate, B, c_.gate_rank, 2 * D);
                        launch_bf16_opt(bf16_ptr(cp + ".gain_weight"),   ctrl_gate, nullptr, cg,        B, D, c_.gate_rank);
                        launch_bf16_opt(bf16_ptr(cp + ".forget_weight"), ctrl_gate, nullptr, cf,        B, D, c_.gate_rank);
                        k1_loop_ctrl_apply_out<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, cg, cf, target_in, B, D);
                    } else {
                        k1_loop_ctrl_pack_in<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, cin, B, D);
                        launch_f32_linear(f32_ptr(cp + ".down_weight"),   cin,       nullptr, ctrl_gate, B, c_.gate_rank, 2 * D, stream_, mem_info_.gen);
                        launch_f32_linear(f32_ptr(cp + ".gain_weight"),   ctrl_gate, nullptr, cg,        B, D, c_.gate_rank,    stream_, mem_info_.gen);
                        launch_f32_linear(f32_ptr(cp + ".forget_weight"), ctrl_gate, nullptr, cf,        B, D, c_.gate_rank,    stream_, mem_info_.gen);
                        k1_loop_ctrl_apply_out<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, cg, cf, target_in, B, D);
                    }
                } else if (is_bf) {
                    if ((B <= 4 || exact_rows_) && (D & 3) == 0) {
                        k1_loop_ctrl_down_hiocc<true><<<dim3(c_.gate_rank, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, bf16_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_down<true><<<dim3((c_.gate_rank + 7) / 8, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, bf16_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    }
                    if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64 && (c_.gate_rank & 7) == 0) {
                        FPtr3 sp1{{target_in, nullptr, nullptr}};
                        MutFPtr3 dp1{{target_in, nullptr, nullptr}};
                        Ptr3 wg1{{bf16_ptr(cp + ".gain_weight"), nullptr, nullptr}};
                        Ptr3 wf1{{bf16_ptr(cp + ".forget_weight"), nullptr, nullptr}};
                        r9700::k_r9700_loop_ctrl_up_fast<true, 1><<<dim3((D + 63) / 64, B, 1), 256, 0, stream_>>>(
                            sp1, msgs, msg_ch, ctrl_gate, wg1, wf1, dp1, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_up<true><<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_gate, bf16_ptr(cp + ".gain_weight"), bf16_ptr(cp + ".forget_weight"), target_in, B, D, c_.gate_rank);
                    }
                } else {
                    if ((B <= 4 || exact_rows_) && (D & 3) == 0) {
                        k1_loop_ctrl_down_hiocc<false><<<dim3(c_.gate_rank, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, f32_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_down<false><<<dim3((c_.gate_rank + 7) / 8, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, f32_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    }
                    if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64) {
                        FPtr3 sp1{{target_in, nullptr, nullptr}};
                        MutFPtr3 dp1{{target_in, nullptr, nullptr}};
                        Ptr3 wg1{{f32_ptr(cp + ".gain_weight"), nullptr, nullptr}};
                        Ptr3 wf1{{f32_ptr(cp + ".forget_weight"), nullptr, nullptr}};
                        r9700::k_r9700_loop_ctrl_up_fast<false, 1><<<dim3((D + 63) / 64, B, 1), 256, 0, stream_>>>(
                            sp1, msgs, msg_ch, ctrl_gate, wg1, wf1, dp1, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_up<false><<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_gate, f32_ptr(cp + ".gain_weight"), f32_ptr(cp + ".forget_weight"), target_in, B, D, c_.gate_rank);
                    }
                }
            };

            if (has_msgs) {
                const char* cnames[3] = {"attn", "k", "v"};
                const std::string c0 = p + ".controllers." + cnames[0];
                const std::string c1 = p + ".controllers." + cnames[1];
                const std::string c2 = p + ".controllers." + cnames[2];
                const bool all_bf = (trunk_bf16_.count(c0 + ".down_weight") > 0 &&
                                     trunk_bf16_.count(c1 + ".down_weight") > 0 &&
                                     trunk_bf16_.count(c2 + ".down_weight") > 0);
                const bool all_f32 = (trunk_bf16_.count(c0 + ".down_weight") == 0 &&
                                      trunk_bf16_.count(c1 + ".down_weight") == 0 &&
                                      trunk_bf16_.count(c2 + ".down_weight") == 0);
                if (halo_ && !halo_->cfg.exact_mode && !exact_rows_ && B <= 16 && D <= 2304 && c_.gate_rank <= 64 && (D & 3) == 0 && (all_bf || all_f32)) {
                    // Wave-7 Fusion 4: Collapse 3x loop_ctrl (rms + down + up) + rms_norm3 -> 1 single launch!
                    if (is_swa) q_in = mx3;
                    FPtr3 src_p = is_swa ? FPtr3{{in0, in0, in0}} : FPtr3{{in0, in1, in2}};
                    MutFPtr3 dst_p{{q_in, in1, in2}};
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    if (all_bf) {
                        Ptr3 wd{{bf16_ptr(c0 + ".down_weight"), bf16_ptr(c1 + ".down_weight"), bf16_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{bf16_ptr(c0 + ".gain_weight"), bf16_ptr(c1 + ".gain_weight"), bf16_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{bf16_ptr(c0 + ".forget_weight"), bf16_ptr(c1 + ".forget_weight"), bf16_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_fused_norm_halo<true><<<dim3(3, B), 256, 0, stream_>>>(
                            src_p, msgs, 0, wd, wg, wf, nw_p, dst_p, B, D, c_.gate_rank, c_.rms_eps);
                    } else {
                        Ptr3 wd{{f32_ptr(c0 + ".down_weight"), f32_ptr(c1 + ".down_weight"), f32_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{f32_ptr(c0 + ".gain_weight"), f32_ptr(c1 + ".gain_weight"), f32_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{f32_ptr(c0 + ".forget_weight"), f32_ptr(c1 + ".forget_weight"), f32_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_fused_norm_halo<false><<<dim3(3, B), 256, 0, stream_>>>(
                            src_p, msgs, 0, wd, wg, wf, nw_p, dst_p, B, D, c_.gate_rank, c_.rms_eps);
                    }
                    attn_norm_done = true;
                } else if (r9700_ctrl_q8_packed) {
                    if (is_swa) q_in = mx3;
                    FPtr3 src_p = is_swa ? FPtr3{{in0, in0, in0}} : FPtr3{{in0, in1, in2}};
                    MutFPtr3 dst_p{{q_in, in1, in2}};
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    float* gt3 = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
                    const int b4 = 4 * ip;
                    Ptr3 wdq{{r9700_->q8_ctrl_down[b4 + 0].d_q8.dev_ptr, r9700_->q8_ctrl_down[b4 + 1].d_q8.dev_ptr, r9700_->q8_ctrl_down[b4 + 2].d_q8.dev_ptr}};
                    Ptr3 wds{{r9700_->q8_ctrl_down[b4 + 0].d_sc.dev_ptr, r9700_->q8_ctrl_down[b4 + 1].d_sc.dev_ptr, r9700_->q8_ctrl_down[b4 + 2].d_sc.dev_ptr}};
                    Ptr3 wgq{{r9700_->q8_ctrl_gf[b4 + 0].d_q8.dev_ptr, r9700_->q8_ctrl_gf[b4 + 1].d_q8.dev_ptr, r9700_->q8_ctrl_gf[b4 + 2].d_q8.dev_ptr}};
                    Ptr3 wgs{{r9700_->q8_ctrl_gf[b4 + 0].d_sc.dev_ptr, r9700_->q8_ctrl_gf[b4 + 1].d_sc.dev_ptr, r9700_->q8_ctrl_gf[b4 + 2].d_sc.dev_ptr}};
                    const int8_t* cq8_in = reinterpret_cast<const int8_t*>(r9700_->d_ctrl_cin_q8.dev_ptr);
                    const float*  csc_in = reinterpret_cast<const float*>(r9700_->d_ctrl_cin_sc.dev_ptr);
                    if (use_pass_msgs_all12 && pass_mq8_ip != nullptr) {
                        if (is_swa) {
                            if (B == 1) {
                                r9700::k_r9700_loop_ctrl_down_q8_splitcm<3, true, 1><<<dim3(64, 1, 3), 128, 0, stream_>>>(
                                    cq8_in, csc_in, pass_mq8_ip, pass_msc_ip, 0, wdq, wds, gt3, B);
                            } else {
                                r9700::k_r9700_loop_ctrl_down_q8_splitcm<3, true, 4><<<dim3(64, (B + 3) / 4, 3), 128, 0, stream_>>>(
                                    cq8_in, csc_in, pass_mq8_ip, pass_msc_ip, 0, wdq, wds, gt3, B);
                            }
                        } else if (B == 1) {
                            r9700::k_r9700_loop_ctrl_down_q8_splitcm<3, false, 1><<<dim3(64, 1, 3), 128, 0, stream_>>>(
                                cq8_in, csc_in, pass_mq8_ip, pass_msc_ip, 0, wdq, wds, gt3, B);
                        } else {
                            r9700::k_r9700_loop_ctrl_down_q8_splitcm<3, false, 4><<<dim3(64, (B + 3) / 4, 3), 128, 0, stream_>>>(
                                cq8_in, csc_in, pass_mq8_ip, pass_msc_ip, 0, wdq, wds, gt3, B);
                        }
                    } else {
                        r9700::k_r9700_loop_ctrl_down_q8<3><<<dim3(32, B, 3), 64, 0, stream_>>>(
                            cq8_in, csc_in, wdq, wds, gt3, B);
                    }
                    if (B <= 16) {
                        r9700::k_r9700_loop_ctrl_up_q8_noatomic<3><<<dim3(36, B, 3), 256, 0, stream_>>>(
                            src_p, msgs, 0, gt3, wgq, wgs, dst_p, B, D);
                        r9700::k_r9700_rms_norm_quant_q8pin<3, 0><<<dim3(3, B), 256, 0, stream_>>>(
                            FPtr3{{q_in, in1, in2}}, nw_p, dst_p,
                            reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr),
                            reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr),
                            reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr),
                            nullptr, B, D, r9700_->q8_qkvrg[ip].pin_col, c_.rms_eps);
                    } else {
                        r9700::k_r9700_loop_ctrl_up_norm_quant_q8<3, 0><<<dim3(3, B), 576, 0, stream_>>>(
                            src_p, msgs, 0, gt3, wgq, wgs, dst_p, nw_p,
                            reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr),
                            reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr),
                            reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr),
                            nullptr, B, D, r9700_->q8_qkvrg[ip].pin_col, c_.rms_eps);
                    }
                    attn_norm_done = true;
                    r9700_qkv_already_quant = true;
                } else if (batch3_ctrl && (all_bf || all_f32)) {
                    // On SWA visits all three controllers read in0. k1_loop_ctrl_up3 runs the channels as
                    // unordered blocks of one launch, so channel 0 must not update in0 in place while the
                    // k / v blocks still read it: it writes to mx3 (unused on SWA visits) and q_in follows.
                    if (is_swa) q_in = mx3;
                    FPtr3 src_p = is_swa ? FPtr3{{in0, in0, in0}} : FPtr3{{in0, in1, in2}};
                    MutFPtr3 dst_p{{q_in, in1, in2}};
                    float* ic3 = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
                    float* im3 = ic3 + 3 * B;
                    float* gt3 = im3 + 3 * B;
                    if (!r9700_ctrl_rms_done) {
                        k1_loop_ctrl_rms3<<<dim3(3, B), 256, 0, stream_>>>(src_p, msgs, ic3, im3, B, D);
                    }
                    if (all_bf) {
                        Ptr3 wd{{bf16_ptr(c0 + ".down_weight"), bf16_ptr(c1 + ".down_weight"), bf16_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{bf16_ptr(c0 + ".gain_weight"), bf16_ptr(c1 + ".gain_weight"), bf16_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{bf16_ptr(c0 + ".forget_weight"), bf16_ptr(c1 + ".forget_weight"), bf16_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_down_hiocc3<true><<<dim3(c_.gate_rank, B, 3), 256, 0, stream_>>>(
                            src_p, msgs, ic3, im3, wd, gt3, B, D, c_.gate_rank);
                        if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64 && (c_.gate_rank & 7) == 0) {
                            r9700::k_r9700_loop_ctrl_up_fast<true, 3><<<dim3((D + 63) / 64, B, 3), 256, 0, stream_>>>(
                                src_p, msgs, 0, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        } else {
                            k1_loop_ctrl_up3<true><<<dim3((D + 63) / 64, B, 3), 64, 0, stream_>>>(
                                src_p, msgs, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        }
                    } else {
                        Ptr3 wd{{f32_ptr(c0 + ".down_weight"), f32_ptr(c1 + ".down_weight"), f32_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{f32_ptr(c0 + ".gain_weight"), f32_ptr(c1 + ".gain_weight"), f32_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{f32_ptr(c0 + ".forget_weight"), f32_ptr(c1 + ".forget_weight"), f32_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_down_hiocc3<false><<<dim3(c_.gate_rank, B, 3), 256, 0, stream_>>>(
                            src_p, msgs, ic3, im3, wd, gt3, B, D, c_.gate_rank);
                        if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64) {
                            r9700::k_r9700_loop_ctrl_up_fast<false, 3><<<dim3((D + 63) / 64, B, 3), 256, 0, stream_>>>(
                                src_p, msgs, 0, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        } else {
                            k1_loop_ctrl_up3<false><<<dim3((D + 63) / 64, B, 3), 64, 0, stream_>>>(
                                src_p, msgs, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        }
                    }
                } else if (r9700_wmma3_ctrl && all_bf) {
                    if (is_swa) q_in = mx3;
                    FPtr3 src_p = is_swa ? FPtr3{{in0, in0, in0}} : FPtr3{{in0, in1, in2}};
                    MutFPtr3 dst_p{{q_in, in1, in2}};
                    float* ic3 = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
                    float* im3 = ic3 + 3 * B;
                    float* gt3 = im3 + 3 * B;
                    Ptr3 wd{{bf16_ptr(c0 + ".down_weight"), bf16_ptr(c1 + ".down_weight"), bf16_ptr(c2 + ".down_weight")}};
                    Ptr3 wg{{bf16_ptr(c0 + ".gain_weight"), bf16_ptr(c1 + ".gain_weight"), bf16_ptr(c2 + ".gain_weight")}};
                    Ptr3 wf{{bf16_ptr(c0 + ".forget_weight"), bf16_ptr(c1 + ".forget_weight"), bf16_ptr(c2 + ".forget_weight")}};
                    k1_loop_ctrl_rms3<<<dim3(3, B), 256, 0, stream_>>>(src_p, msgs, ic3, im3, B, D);
                    r9700::k_r9700_loop_ctrl_down3_wmma<<<dim3(1, (B + 63) / 64, 3), 128, 0, stream_>>>(src_p, msgs, ic3, im3, wd, gt3, B, D);
                    r9700::k_r9700_loop_ctrl_up3_wmma<<<dim3((D + 63) / 64, (B + 63) / 64, 3), 128, 0, stream_>>>(src_p, msgs, gt3, wg, wf, dst_p, B, D);
                } else {
                    if ((batch3_ctrl || r9700_wmma3_ctrl) && is_swa) {
                        (void)hipMemcpyAsync(in1, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                        (void)hipMemcpyAsync(in2, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    }
                    float* ins[3] = {in0, in1, in2};
                    for (int j = 0; j < 3; ++j) {
                        run_loop_ctrl(ins[j], j, p + ".controllers." + cnames[j]);
                    }
                }
            }

            if (!attn_norm_done) {
                if (has_msgs && r9700_qkv_nq) {
                    int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                    float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                    float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    r9700::k_r9700_rms_norm_quant_q8pin<3, 0><<<dim3(3, B), 256, 0, stream_>>>(
                        FPtr3{{q_in, in1, in2}}, nw_p, MutFPtr3{{q_in, in1, in2}},
                        xq, xs, xp, nullptr, B, D, r9700_->q8_qkvrg[ip].pin_col, c_.rms_eps);
                    r9700_qkv_already_quant = true;
                } else if (has_msgs && (D & 3) == 0) {
                    MutFPtr3 io_p{{q_in, in1, in2}};
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    k_rms_norm_rows3<<<dim3(3, B), 256, 0, stream_>>>(io_p, nw_p, B, D, c_.rms_eps);
                } else if (is_swa) {
                    const float* an = f32_ptr(p + ".attn_norm.weight");
                    const float* norm_src0 = (ip == 0 && !has_msgs) ? cur : in0;
                    k_rms_norm_rows<<<B, 256, 0, stream_>>>(norm_src0, an, in0, B, D, c_.rms_eps);
                    if (has_msgs) {
                        k_rms_norm_rows<<<B, 256, 0, stream_>>>(in1, an, in1, B, D, c_.rms_eps);
                        k_rms_norm_rows<<<B, 256, 0, stream_>>>(in2, an, in2, B, D, c_.rms_eps);
                    } else {
                        k_in = in0;
                        v_in = in0;
                    }
                } else {
                    if ((D & 3) == 0) {
                        MutFPtr3 io_p{{in0, in1, in2}};
                        FPtr3 nw_p{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                        k_rms_norm_rows3<<<dim3(3, B), 256, 0, stream_>>>(io_p, nw_p, B, D, c_.rms_eps);
                    } else {
                        k_rms_norm_rows<<<B, 256, 0, stream_>>>(in0, f32_ptr(p + ".q_input_norm.weight"), in0, B, D, c_.rms_eps);
                        k_rms_norm_rows<<<B, 256, 0, stream_>>>(in1, f32_ptr(p + ".k_input_norm.weight"), in1, B, D, c_.rms_eps);
                        k_rms_norm_rows<<<B, 256, 0, stream_>>>(in2, f32_ptr(p + ".v_input_norm.weight"), in2, B, D, c_.rms_eps);
                    }
                }
            }

            // Batched Q/K/V/R/Sink/Gate projections (fused direct-scatter GEMV + sink at B=1, concatenated GEMM+split for B>1!)
            pmark(1);
            const int r_dim = c_.n_head * c_.d_rel;
            bool sink_done = false;
            bool kvdyn_done = false;
            const bool sink_is_f32 = (trunk_bf16_.count(p + ".attn.attn_sink_proj.weight") == 0);
            const bool use_r9700_q8_qkv = (r9700_ && r9700_->q8_trunk_ready &&
                                           ip < static_cast<int>(r9700_->q8_qkvrg.size()) && r9700_->q8_qkvrg[ip].ready);
            const bool use_halo_sf4_qkv = (!use_r9700_q8_qkv && halo_ && halo_->sf4_trunk_ready && !exact_rows_ && B <= 16 &&
                                           ip < static_cast<int>(halo_->sf4_qkvrg.size()) && halo_->sf4_qkvrg[ip].ready);
            const bool use_halo_q8_qkv = (!use_r9700_q8_qkv && !use_halo_sf4_qkv && halo_ && halo_->cfg.trunk_q8 && !exact_rows_ && B <= 16 &&
                                          ip < static_cast<int>(halo_->q8_qkvrg.size()) && halo_->q8_qkvrg[ip].ready);
            if (use_r9700_q8_qkv) {
                launch_r9700_q8_qkvrg(ip, p, B, has_msgs || !is_swa, is_swa,
                                      q_in, k_in, v_in, q, r_raw, gatea, k_raw, v_raw,
                                      sinks, k_dyn, v_dyn, sink_done, kvdyn_done, r9700_qkv_already_quant);
            } else if (use_halo_sf4_qkv) {
                const bool three_in = (has_msgs || !is_swa);
                const float* w_sink = sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr;
                launch_halo_sf4_qkvrg_split(
                    halo_->sf4_qkvrg[ip], q_in, k_in, v_in, three_in, w_sink,
                    q, r_raw, gatea, k_raw, v_raw, sinks,
                    B, q_dim, r_dim, kv_dim, c_.n_head, D);
                if (sink_is_f32) sink_done = true;
            } else if (use_halo_q8_qkv) {
                const auto& qm = halo_->q8_qkvrg[ip];
                const bool three_in = (has_msgs || !is_swa);
                const float* w_sink = sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr;
                launch_halo_q8_qkvrg_split(
                    reinterpret_cast<const int8_t*>(qm.d_q8.dev_ptr),
                    reinterpret_cast<const half_t*>(qm.d_sc.dev_ptr),
                    q_in, k_in, v_in, three_in, w_sink,
                    q, r_raw, gatea, k_raw, v_raw, sinks,
                    B, q_dim, r_dim, kv_dim, c_.n_head, D);
                if (sink_is_f32) sink_done = true;
            } else if (trunk_qkvrg_[ip].dev_ptr != nullptr) {
                const uint16_t* w_cat = reinterpret_cast<const uint16_t*>(trunk_qkvrg_[ip].dev_ptr);
                float* cat_out = reinterpret_cast<float*>(sc_qkvrg_out_.dev_ptr);
                if (!has_msgs && is_swa) {
                    const int tot_n = 2 * q_dim + r_dim + 2 * kv_dim;
                    if (B == 1 && D <= 4096 && (D & 7) == 0) {
                        const int ns = sink_is_f32 ? c_.n_head : 0;
                        bool ran_fp8_qkv = false;
                        if (r9700_ && r9700_->cfg.fp8_trunk && r9700_->cfg.fp8_decode && !exact_rows_ && D <= 2304 && (D & 15) == 0) {
                            auto it_fp8 = r9700_->fp8_map.find(w_cat);
                            if (it_fp8 != r9700_->fp8_map.end()) {
                                r9700::k_r9700_fp8_gemv1_qkvrg<<<(tot_n + ns + 7) / 8, 256, 0, stream_>>>(
                                    it_fp8->second.w_ptr, it_fp8->second.sc_ptr, q_in, q, r_raw, gatea, k_raw, v_raw,
                                    sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr,
                                    sink_is_f32 ? sinks : nullptr,
                                    q_dim, r_dim, kv_dim, tot_n, ns, D);
                                ran_fp8_qkv = true;
                            }
                        }
                        if (!ran_fp8_qkv) {
                            k_bf16_gemv1_qkvrg<<<(tot_n + ns + 7) / 8, 256, 0, stream_>>>(
                                w_cat, q_in, q, r_raw, gatea, k_raw, v_raw,
                                sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr,
                                sink_is_f32 ? sinks : nullptr,
                                q_dim, r_dim, kv_dim, tot_n, ns, D);
                        }
                        sink_done = sink_is_f32;
                    } else {
                        launch_bf16_opt(w_cat, q_in, nullptr, cat_out, B, tot_n, D);
                        k_split_qkvrg<<<dim3(((tot_n >> 2) + 255) / 256, B), 256, 0, stream_>>>(
                            cat_out, q, r_raw, gatea, k_raw, v_raw, B, q_dim, r_dim, kv_dim, tot_n);
                    }
                } else {
                    const int qrg_n = 2 * q_dim + r_dim;
                    if (B == 1 && D <= 4096 && (D & 7) == 0) {
                        const int ns = sink_is_f32 ? c_.n_head : 0;
                        bool ran_fp8_qrg = false;
                        if (r9700_ && r9700_->cfg.fp8_trunk && r9700_->cfg.fp8_decode && !exact_rows_ && D <= 2304 && (D & 15) == 0) {
                            auto it_fp8 = r9700_->fp8_map.find(w_cat);
                            if (it_fp8 != r9700_->fp8_map.end()) {
                                r9700::k_r9700_fp8_gemv1_qkvrg<<<(qrg_n + ns + 7) / 8, 256, 0, stream_>>>(
                                    it_fp8->second.w_ptr, it_fp8->second.sc_ptr, q_in, q, r_raw, gatea, nullptr, nullptr,
                                    sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr,
                                    sink_is_f32 ? sinks : nullptr,
                                    q_dim, r_dim, kv_dim, qrg_n, ns, D);
                                ran_fp8_qrg = true;
                            }
                        }
                        if (!ran_fp8_qrg) {
                            k_bf16_gemv1_qkvrg<<<(qrg_n + ns + 7) / 8, 256, 0, stream_>>>(
                                w_cat, q_in, q, r_raw, gatea, nullptr, nullptr,
                                sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr,
                                sink_is_f32 ? sinks : nullptr,
                                q_dim, r_dim, kv_dim, qrg_n, ns, D);
                        }
                        sink_done = sink_is_f32;
                    } else {
                        launch_bf16_opt(w_cat, q_in, nullptr, cat_out, B, qrg_n, D);
                        k_split_qkvrg<<<dim3(((qrg_n >> 2) + 255) / 256, B), 256, 0, stream_>>>(
                            cat_out, q, r_raw, gatea, nullptr, nullptr, B, q_dim, r_dim, kv_dim, qrg_n);
                    }
                    launch_bf16_opt(w_cat + static_cast<size_t>(qrg_n) * D, k_in, nullptr, k_raw, B, kv_dim, D);
                    launch_bf16_opt(w_cat + static_cast<size_t>(qrg_n + kv_dim) * D, v_in, nullptr, v_raw, B, kv_dim, D);
                }
            } else {
                launch_trunk_linear(p + ".attn.wq_du.weight", q_in, q,     B, q_dim, D);
                launch_trunk_linear(p + ".attn.wk_dv.weight", k_in, k_raw, B, kv_dim, D);
                launch_trunk_linear(p + ".attn.wv_dv.weight", v_in, v_raw, B, kv_dim, D);
                launch_trunk_linear(p + ".attn.wr_du.weight", q_in, r_raw, B, r_dim, D);
                launch_trunk_linear(p + ".attn.gate_attn.weight", q_in, gatea, B, q_dim, D);
            }
            if (!sink_done) {
                if (exact_rows_ && B >= 2 && sink_is_f32 && trunk_qkvrg_[ip].dev_ptr != nullptr && D <= 4096 && (D & 7) == 0) {
                    // the one-token step projects the sinks inside k_bf16_gemv1_qkvrg: same arithmetic per row
                    launch_f32_sink_rows_exact(f32_ptr(p + ".attn.attn_sink_proj.weight"), q_in, sinks, B, c_.n_head, D, stream_);
                } else {
                    launch_trunk_linear(p + ".attn.attn_sink_proj.weight", q_in, sinks, B, c_.n_head, D);
                }
            }
            if (!is_swa && !kvdyn_done) {
                launch_trunk_linear(p + ".attn.k_sconv.weight_proj", k_in, k_dyn, B, c_.n_kv * 4, D);
                launch_trunk_linear(p + ".attn.v_sconv.weight_proj", v_in, v_dyn, B, c_.n_kv * 4, D);
            }

            // k2 + k3 prep: ShortConv K & V + super-fused Q/R/K/V Norm+Clip + FP16 Paged KV Store + RelPos Bias Proj!
            pmark(2);
            GpuSlotMeta* rsl = (rec_slot >= 0) ? &slots_[rec_slot] : nullptr;
            const int32_t* pos_dev = reinterpret_cast<const int32_t*>(sc_pos_.dev_ptr);
            const std::string q_sc_k = p + ".attn.q_l2_clip.scale";
            const std::string r_sc_k = p + ".attn.rel_l2_clip.scale";
            const int q_sc_stride = (trunk_f32_.at(q_sc_k).bytes >= static_cast<size_t>(c_.n_head) * c_.head_dim * 4) ? c_.head_dim : 0;
            const int r_sc_stride = (trunk_f32_.at(r_sc_k).bytes >= static_cast<size_t>(c_.n_head) * c_.d_rel * 4) ? c_.d_rel : 0;
            VisitKvPool& kvp = is_swa ? swa_pools_[kv_slot] : glob_pools_[kv_slot];
            const int swa_w = is_swa ? c_.swa_win : 0;
            const int swa_r = is_swa ? swa_ring_ : 0;
            if (r9700_ && is_contiguous_single_slot && B >= 64 && c_.head_dim == 128 && c_.d_rel <= 16 &&
                (!r9700_->cfg.exact || B > 512) &&
                (r9700_->cfg.fixed_swa_ring || r9700_->cfg.fused_rel_attn || r9700_->cfg.gqa4_attn)) {
                const size_t need_rclip = static_cast<size_t>(B) * c_.n_head * 16u * sizeof(half_t);
                if (B > r9700_->attn_chunk_cap || r9700_->d_r_clip_f16.bytes < need_rclip || !r9700_->d_k_chunk_f16.dev_ptr) {
                    invalidate_graph();
                }
            }
            const bool use_r9700_chunk_attn =
                (r9700_ && is_contiguous_single_slot && B >= 64 && c_.head_dim == 128 && c_.d_rel <= 16 &&
                 (!r9700_->cfg.exact || B > 512) &&
                 (r9700_->cfg.fixed_swa_ring || r9700_->cfg.fused_rel_attn || r9700_->cfg.gqa4_attn) &&
                 r9700_->ensure_attn_chunk(B, c_.n_head, kv_dim));
            const bool use_r9700_gqa4_dec =
                (!use_r9700_chunk_attn && r9700_v2() && r9700_->cfg.gqa4_attn && !exact_rows_ &&
                 c_.head_dim == 128 && (c_.n_head == 24 || c_.n_head == 32) && c_.n_kv == 8 && c_.d_rel <= 16 &&
                 ip < static_cast<int>(r9700_->rel_proj_t_f16.size()) && r9700_->rel_proj_t_f16[ip].dev_ptr != nullptr &&
                 r9700_->d_r_clip_f16.dev_ptr != nullptr &&
                 (B > 256 || r9700_->d_gqa_part.dev_ptr != nullptr));
            // The multi-slot WMMA kernel (several slots' prompt rows in one step, 64 <= B) writes the float attention output only: the Q8 quantized copy that the fused
            // QUANT_AOUT variants make for the O-projection does not exist after it, so the projection would read the previous layer's stale quantized rows (garbage
            // answers at B 64..256 with two or more prompts in a step, e.g. --parallel 2 with two ~100-token prompts, and the first steps of a --parallel 64 burst).
            const bool r9700_ms_attn_now = (use_r9700_ms_wmma && (!is_swa || r9700_ms_swa_safe));
            const bool r9700_quant_aout =
                (use_r9700_gqa4_dec && B <= 256 && !r9700_ms_attn_now && r9700_->q8_trunk_ready &&
                 ip < static_cast<int>(r9700_->q8_wo.size()) && r9700_->q8_wo[ip].ready);
            bool r9700_pf_quant_aout = false;
            const bool fuse_r9700_kv_sconv = (use_r9700_gqa4_dec && all_distinct_slots && rec_slot < 0);

            if (!fuse_r9700_kv_sconv) {
                if (all_distinct_slots && rec_slot < 0) {
                    const size_t kv_vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(kv_dim) * sizeof(uint16_t);
                    k2_shortconv4_kv_pair<<<dim3((kv_dim + 255) / 256, 2 * B), 256, 0, stream_>>>(
                        k_raw, reinterpret_cast<const float*>(static_sconv_.at(p + ".k_sconv").dev_ptr),
                        is_swa ? nullptr : k_dyn, reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr + visit * kv_vstride), k_cv,
                        v_raw, reinterpret_cast<const float*>(static_sconv_.at(p + ".v_sconv").dev_ptr),
                        is_swa ? nullptr : v_dyn, reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr + visit * kv_vstride), v_cv,
                        reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), B, kv_dim, c_.n_kv);
                } else {
                    run_sconv(k_raw, p + ".k_sconv", is_swa ? nullptr : k_dyn, d_sconv_k_all_, k_cv, kv_dim, c_.n_kv, rsl ? &rsl->sconv_rec_k : nullptr, visit, 0);
                    run_sconv(v_raw, p + ".v_sconv", is_swa ? nullptr : v_dyn, d_sconv_v_all_, v_cv, kv_dim, c_.n_kv, rsl ? &rsl->sconv_rec_v : nullptr, visit, 1);
                }
            }

            const bool use_halo_fused_attn = (halo_ && halo_->cfg.swa_fused && is_contiguous_single_slot && B >= 64 &&
                                              c_.head_dim == 128 && c_.d_rel <= 16 &&
                                              ip < static_cast<int>(halo_->rel_proj_f16.size()) &&
                                              halo_->rel_proj_f16[ip].dev_ptr != nullptr &&
                                              mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown);
            if (!use_r9700_chunk_attn && !use_r9700_gqa4_dec && !use_halo_fused_attn) {
                const size_t rb_need = static_cast<size_t>(B) * c_.n_head * c_.rel_extent * sizeof(float);
                if (sc_rel_bias_.bytes < rb_need) {
                    if (r9700_ || halo_) invalidate_graph();
                    free_gpu_buffer(sc_rel_bias_);
                    if (!hip_ok(alloc_gpu_buffer(sc_rel_bias_, rb_need, mem_info_.is_uma), "rel_bias grow", err)) return false;
                    rbias = reinterpret_cast<float*>(sc_rel_bias_.dev_ptr);
                }
            }
            if (use_r9700_chunk_attn) {
                half_t* r_clip = reinterpret_cast<half_t*>(r9700_->d_r_clip_f16.dev_ptr);
                half_t* k_chk  = reinterpret_cast<half_t*>(r9700_->d_k_chunk_f16.dev_ptr);
                half_t* v_chk  = reinterpret_cast<half_t*>(r9700_->d_v_chunk_f16.dev_ptr);
                r9700::k_r9700_qrkv_norm_chunk<<<dim3(2 * c_.n_head + 2 * c_.n_kv, B), 128, 0, stream_>>>(
                    q, f32_ptr(q_sc_k), q_sc_stride,
                    r_raw, f32_ptr(r_sc_k), r_sc_stride, r_clip,
                    k_cv, v_cv, k_chk, v_chk,
                    batch.pos[0], !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                    B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel);
                const bool use_fused_rel = (r9700_->cfg.fused_rel_attn &&
                                            ip < static_cast<int>(r9700_->rel_proj_t_f16.size()) &&
                                            r9700_->rel_proj_t_f16[ip].dev_ptr != nullptr);
                if (!use_fused_rel) {
                    const size_t rb_need = static_cast<size_t>(B) * c_.n_head * c_.rel_extent * sizeof(float);
                    if (sc_rel_bias_.bytes < rb_need) {
                        invalidate_graph();
                        free_gpu_buffer(sc_rel_bias_);
                        if (!hip_ok(alloc_gpu_buffer(sc_rel_bias_, rb_need, mem_info_.is_uma), "rel_bias grow", err)) return false;
                        rbias = reinterpret_cast<float*>(sc_rel_bias_.dev_ptr);
                    }
                    k2_head_l2_clip<<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                        r_raw, f32_ptr(r_sc_k), r_sc_stride, is_swa ? nullptr : pos_dev, c_.rel_l2_clip, B, c_.n_head, c_.d_rel);
                    k_relpos_bias_proj<<<dim3(c_.n_head, B), 256, 0, stream_>>>(
                        r_raw, f32_ptr(p + ".attn.rel_logits_proj.proj"), pos_dev, rbias, B, c_.n_head, c_.d_rel, c_.rel_extent);
                }
                pmark(3);
                const dim3 fgrid(c_.n_head, (B + 63) / 64);
                const half_t* rpt = use_fused_rel ? reinterpret_cast<const half_t*>(r9700_->rel_proj_t_f16[ip].dev_ptr) : nullptr;
                const bool use_gqa4_pf = (use_fused_rel && r9700_v2() && r9700_->cfg.gqa4_attn &&
                                          (c_.n_head == 24 || c_.n_head == 32) && c_.n_kv == 8);
                if (use_gqa4_pf) {
                    const dim3 g4grid(c_.n_kv, (B + 63) / 64);
                    r9700_pf_quant_aout = (r9700_v2() && !exact_rows_ && r9700_->q8_trunk_ready &&
                                           ip < static_cast<int>(r9700_->q8_wo.size()) && r9700_->q8_wo[ip].ready);
                    static const bool keep_pf_aout_dbg = (std::getenv("STRATA_HIP_DBG_HASH") != nullptr);
                    float* pf_aout_dst = (!r9700_pf_quant_aout || (visit == 0 && keep_pf_aout_dbg)) ? aout : nullptr;
                    int8_t* xq_pf = r9700_pf_quant_aout ? reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr) : nullptr;
                    float*  xs_pf = r9700_pf_quant_aout ? reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr) : nullptr;
                    float*  xp_pf = r9700_pf_quant_aout ? reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr) : nullptr;
                    if (c_.n_head == 24) {
                        if (is_fp8) {
                            if (r9700_pf_quant_aout) {
                                r9700::k_r9700_flash_gqa4_prefill_fused<true, 3, true><<<g4grid, 384, 0, stream_>>>(
                                    q, gatea, r_clip, rpt, sinks, batch.slot_ids[0], batch.pos[0],
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    k_chk, v_chk, pf_aout_dst, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent, xq_pf, xs_pf, xp_pf);
                            } else {
                                r9700::k_r9700_flash_gqa4_prefill_fused<true, 3, false><<<g4grid, 384, 0, stream_>>>(
                                    q, gatea, r_clip, rpt, sinks, batch.slot_ids[0], batch.pos[0],
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    k_chk, v_chk, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                            }
                        } else if (r9700_pf_quant_aout) {
                            r9700::k_r9700_flash_gqa4_prefill_fused<false, 3, true><<<g4grid, 384, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, batch.slot_ids[0], batch.pos[0],
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                k_chk, v_chk, pf_aout_dst, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent, xq_pf, xs_pf, xp_pf);
                        } else {
                            r9700::k_r9700_flash_gqa4_prefill_fused<false, 3, false><<<g4grid, 384, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, batch.slot_ids[0], batch.pos[0],
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                k_chk, v_chk, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        }
                    } else if (is_fp8) {
                        if (r9700_pf_quant_aout) {
                            r9700::k_r9700_flash_gqa4_prefill_fused<true, 4, true><<<g4grid, 512, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, batch.slot_ids[0], batch.pos[0],
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                k_chk, v_chk, pf_aout_dst, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent, xq_pf, xs_pf, xp_pf);
                        } else {
                            r9700::k_r9700_flash_gqa4_prefill_fused<true, 4, false><<<g4grid, 512, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, batch.slot_ids[0], batch.pos[0],
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                k_chk, v_chk, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        }
                    } else if (r9700_pf_quant_aout) {
                        r9700::k_r9700_flash_gqa4_prefill_fused<false, 4, true><<<g4grid, 512, 0, stream_>>>(
                            q, gatea, r_clip, rpt, sinks, batch.slot_ids[0], batch.pos[0],
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            k_chk, v_chk, pf_aout_dst, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent, xq_pf, xs_pf, xp_pf);
                    } else {
                        r9700::k_r9700_flash_gqa4_prefill_fused<false, 4, false><<<g4grid, 512, 0, stream_>>>(
                            q, gatea, r_clip, rpt, sinks, batch.slot_ids[0], batch.pos[0],
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            k_chk, v_chk, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                    }
                } else if (is_fp8) {
                    if (use_fused_rel) {
                        r9700::k_r9700_flash_swa_gqa_prefill_fused<true, true><<<fgrid, 128, 0, stream_>>>(
                            q, gatea, nullptr, r_clip, rpt, sinks, batch.slot_ids[0], batch.pos[0],
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                            k_chk, v_chk, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                    } else {
                        r9700::k_r9700_flash_swa_gqa_prefill_fused<true, false><<<fgrid, 128, 0, stream_>>>(
                            q, gatea, rbias, nullptr, nullptr, sinks, batch.slot_ids[0], batch.pos[0],
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                            k_chk, v_chk, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                    }
                } else {
                    if (use_fused_rel) {
                        r9700::k_r9700_flash_swa_gqa_prefill_fused<false, true><<<fgrid, 128, 0, stream_>>>(
                            q, gatea, nullptr, r_clip, rpt, sinks, batch.slot_ids[0], batch.pos[0],
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            k_chk, v_chk, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                    } else {
                        r9700::k_r9700_flash_swa_gqa_prefill_fused<false, false><<<fgrid, 128, 0, stream_>>>(
                            q, gatea, rbias, nullptr, nullptr, sinks, batch.slot_ids[0], batch.pos[0],
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            k_chk, v_chk, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                    }
                }
                const int start_m = is_swa ? std::max(0, B - swa_r) : 0;
                const int n_commit = B - start_m;
                if (n_commit > 0) {
                    if (is_fp8) {
                        r9700::k_r9700_kv_commit_chunk_tail<true><<<n_commit, 256, 0, stream_>>>(
                            k_chk, v_chk, batch.slot_ids[0], batch.pos[0], start_m, B,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<float*>(kvp.k_scales.dev_ptr), reinterpret_cast<float*>(kvp.v_scales.dev_ptr),
                            kv_dim, swa_r);
                    } else {
                        r9700::k_r9700_kv_commit_chunk_tail<false><<<n_commit, 256, 0, stream_>>>(
                            k_chk, v_chk, batch.slot_ids[0], batch.pos[0], start_m, B,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            kv_dim, swa_r);
                    }
                }
            } else if (use_halo_fused_attn) {
                const bool use_swa_chunk_f16 = (is_swa && !is_fp8);
                if (is_swa) {
                    // Norm+clip Q, R, K_cv, V_cv (when !is_fp8, pack K/V directly as FP16 into dead k_raw/v_raw!)
                    if (use_swa_chunk_f16) {
                        k2_qrkv_norm_clip_halo<false, false, true><<<dim3(2 * c_.n_head + 2 * c_.n_kv, B), 128, 0, stream_>>>(
                            q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride,
                            k_cv, v_cv, nullptr, pos_dev, nullptr, 0, k_raw, v_raw, nullptr, nullptr,
                            false, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                            B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, swa_r);
                    } else {
                        k2_qrkv_norm_clip_halo<false, false, false><<<dim3(2 * c_.n_head + 2 * c_.n_kv, B), 128, 0, stream_>>>(
                            q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride,
                            k_cv, v_cv, nullptr, pos_dev, nullptr, 0, nullptr, nullptr, nullptr, nullptr,
                            false, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                            B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, swa_r);
                    }
                } else {
                    if (!is_fp8) {
                        k2_qrkv_norm_clip_halo<true, false><<<dim3(2 * c_.n_head + 2 * c_.n_kv, B), 128, 0, stream_>>>(
                            q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride,
                            k_cv, v_cv, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            true, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                            B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, 0);
                    } else {
                        k2_qrkv_norm_clip_halo<false, false><<<dim3(2 * c_.n_head + 2 * c_.n_kv, B), 128, 0, stream_>>>(
                            q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride,
                            k_cv, v_cv, nullptr, pos_dev, nullptr, 0, nullptr, nullptr, nullptr, nullptr,
                            true, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                            B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, 0);
                        k3_kv_paged_store<true><<<B, 256, 0, stream_>>>(
                            k_cv, v_cv, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<float*>(kvp.k_scales.dev_ptr), reinterpret_cast<float*>(kvp.v_scales.dev_ptr),
                            B, c_.n_kv, c_.head_dim, 0);
                    }
                }
                pmark(3);
                const dim3 fgrid(c_.n_head, (B + 127) / 128);
                const half_t* rel_proj_p = reinterpret_cast<const half_t*>(halo_->rel_proj_f16[ip].dev_ptr);
                if (is_swa) {
                    if (is_fp8) {
                        k3_flash_swa_gqa_prefill_wmma_halo<true, true><<<fgrid, 256, 0, stream_>>>(
                            q, r_raw, rel_proj_p, gatea, sinks, k_cv, v_cv, batch.slot_ids[0], batch.pos[0],
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                            aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.d_rel, c_.rel_extent);
                    } else {
                        k3_flash_swa_gqa_prefill_wmma_halo<false, true, true><<<fgrid, 256, 0, stream_>>>(
                            q, r_raw, rel_proj_p, gatea, sinks, k_raw, v_raw, batch.slot_ids[0], batch.pos[0],
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.d_rel, c_.rel_extent);
                    }
                    // Commit ONLY tail min(B, swa_ring_) tokens to the fixed 1088-entry SWA ring!
                    const int n_tail = std::min(B, swa_r);
                    const int tail_start = B - n_tail;
                    if (is_fp8) {
                        k3_kv_paged_store_tail_halo<true, false><<<n_tail, 256, 0, stream_>>>(
                            k_cv, v_cv, batch.slot_ids[0], batch.pos[0], tail_start, n_tail,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<float*>(kvp.k_scales.dev_ptr), reinterpret_cast<float*>(kvp.v_scales.dev_ptr),
                            c_.n_kv, c_.head_dim, swa_r);
                    } else {
                        k3_kv_paged_store_tail_halo<false, true><<<n_tail, 256, 0, stream_>>>(
                            k_raw, v_raw, batch.slot_ids[0], batch.pos[0], tail_start, n_tail,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            c_.n_kv, c_.head_dim, swa_r);
                    }
                } else {
                    if (is_fp8) {
                        k3_flash_swa_gqa_prefill_wmma_halo<true, false><<<fgrid, 256, 0, stream_>>>(
                            q, r_raw, rel_proj_p, gatea, sinks, nullptr, nullptr, batch.slot_ids[0], batch.pos[0],
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                            aout, B, c_.n_head, c_.n_kv, 0, 0, c_.d_rel, c_.rel_extent);
                    } else {
                        k3_flash_swa_gqa_prefill_wmma_halo<false, false><<<fgrid, 256, 0, stream_>>>(
                            q, r_raw, rel_proj_p, gatea, sinks, nullptr, nullptr, batch.slot_ids[0], batch.pos[0],
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            aout, B, c_.n_head, c_.n_kv, 0, 0, c_.d_rel, c_.rel_extent);
                    }
                }
            } else if (use_r9700_gqa4_dec) {
                half_t* r_clip = reinterpret_cast<half_t*>(r9700_->d_r_clip_f16.dev_ptr);
                const half_t* rpt = reinterpret_cast<const half_t*>(r9700_->rel_proj_t_f16[ip].dev_ptr);
                const size_t kv_vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(kv_dim) * sizeof(uint16_t);
                const int32_t* sids_d = reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr);
                const dim3 ngrid(2 * c_.n_head + 2 * c_.n_kv, B);
                const int n_splits = r9700_pick_gqa_splits(B, max_batch_pos, is_swa, c_.swa_win);
                static const bool keep_aout_dbg = (std::getenv("STRATA_HIP_DBG_HASH") != nullptr);
                static const bool use_1split_super = r9700::detail::parse_env_truthy("STRATA_INK_R9700_FUSED_1SPLIT", false);
                const bool is_bspec_path = (r9700_->bspec_rec_active && r9700_->bspec_rec_L >= 2 && r9700_->bspec_rec_L <= 4 &&
                                            B == r9700_->bspec_rec_P * r9700_->bspec_rec_L && B <= 256);
                const bool run_super_1split = (use_1split_super && B == 1 && max_batch_pos < 384 && !is_fp8 && fuse_r9700_kv_sconv && n_splits == 1 &&
                                               !(use_r9700_ms_wmma && (!is_swa || r9700_ms_swa_safe)) &&
                                               !is_bspec_path && !(visit == 0 && keep_aout_dbg));
                float* aout_dst = (!r9700_quant_aout || (visit == 0 && keep_aout_dbg)) ? aout : nullptr;
                int8_t* xq_ao = r9700_quant_aout ? reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr) : nullptr;
                float*  xs_ao = r9700_quant_aout ? reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr) : nullptr;
                float*  xp_ao = r9700_quant_aout ? reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr) : nullptr;
                if (run_super_1split) {
                    pmark(3);
                    if (c_.n_head == 24) {
                        if (r9700_quant_aout) {
                            r9700::k_r9700_fused_sconv_kv_gqa_1split<3, true><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                                q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, gatea, rpt, sinks,
                                k_raw, v_raw,
                                reinterpret_cast<const float*>(static_sconv_.at(p + ".k_sconv").dev_ptr),
                                reinterpret_cast<const float*>(static_sconv_.at(p + ".v_sconv").dev_ptr),
                                is_swa ? nullptr : k_dyn, is_swa ? nullptr : v_dyn,
                                reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr + visit * kv_vstride),
                                reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr + visit * kv_vstride),
                                sids_d, pos_dev, reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                reinterpret_cast<half_t*>(kvp.k_pool.dev_ptr), reinterpret_cast<half_t*>(kvp.v_pool.dev_ptr),
                                aout_dst, xq_ao, xs_ao, xp_ao, !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                                B, c_.n_head, c_.n_kv, c_.d_rel, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_fused_sconv_kv_gqa_1split<3, false><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                                q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, gatea, rpt, sinks,
                                k_raw, v_raw,
                                reinterpret_cast<const float*>(static_sconv_.at(p + ".k_sconv").dev_ptr),
                                reinterpret_cast<const float*>(static_sconv_.at(p + ".v_sconv").dev_ptr),
                                is_swa ? nullptr : k_dyn, is_swa ? nullptr : v_dyn,
                                reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr + visit * kv_vstride),
                                reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr + visit * kv_vstride),
                                sids_d, pos_dev, reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                reinterpret_cast<half_t*>(kvp.k_pool.dev_ptr), reinterpret_cast<half_t*>(kvp.v_pool.dev_ptr),
                                aout, nullptr, nullptr, nullptr, !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                                B, c_.n_head, c_.n_kv, c_.d_rel, swa_w, swa_r, c_.rel_extent);
                        }
                    } else if (r9700_quant_aout) {
                        r9700::k_r9700_fused_sconv_kv_gqa_1split<4, true><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                            q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, gatea, rpt, sinks,
                            k_raw, v_raw,
                            reinterpret_cast<const float*>(static_sconv_.at(p + ".k_sconv").dev_ptr),
                            reinterpret_cast<const float*>(static_sconv_.at(p + ".v_sconv").dev_ptr),
                            is_swa ? nullptr : k_dyn, is_swa ? nullptr : v_dyn,
                            reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr + visit * kv_vstride),
                            reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr + visit * kv_vstride),
                            sids_d, pos_dev, reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            reinterpret_cast<half_t*>(kvp.k_pool.dev_ptr), reinterpret_cast<half_t*>(kvp.v_pool.dev_ptr),
                            aout_dst, xq_ao, xs_ao, xp_ao, !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                            B, c_.n_head, c_.n_kv, c_.d_rel, swa_w, swa_r, c_.rel_extent);
                    } else {
                        r9700::k_r9700_fused_sconv_kv_gqa_1split<4, false><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                            q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, gatea, rpt, sinks,
                            k_raw, v_raw,
                            reinterpret_cast<const float*>(static_sconv_.at(p + ".k_sconv").dev_ptr),
                            reinterpret_cast<const float*>(static_sconv_.at(p + ".v_sconv").dev_ptr),
                            is_swa ? nullptr : k_dyn, is_swa ? nullptr : v_dyn,
                            reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr + visit * kv_vstride),
                            reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr + visit * kv_vstride),
                            sids_d, pos_dev, reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            reinterpret_cast<half_t*>(kvp.k_pool.dev_ptr), reinterpret_cast<half_t*>(kvp.v_pool.dev_ptr),
                            aout, nullptr, nullptr, nullptr, !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                            B, c_.n_head, c_.n_kv, c_.d_rel, swa_w, swa_r, c_.rel_extent);
                    }
                } else {
                if (fuse_r9700_kv_sconv) {
                    if (!is_fp8) {
                        r9700::k_r9700_sconv_qrkv_kvstore_fused<true, true><<<ngrid, 128, 0, stream_>>>(
                            q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, r_clip,
                            k_raw, v_raw,
                            reinterpret_cast<const float*>(static_sconv_.at(p + ".k_sconv").dev_ptr),
                            reinterpret_cast<const float*>(static_sconv_.at(p + ".v_sconv").dev_ptr),
                            is_swa ? nullptr : k_dyn, is_swa ? nullptr : v_dyn,
                            reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr + visit * kv_vstride),
                            reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr + visit * kv_vstride),
                            nullptr, nullptr, sids_d, pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            reinterpret_cast<half_t*>(kvp.k_pool.dev_ptr), reinterpret_cast<half_t*>(kvp.v_pool.dev_ptr),
                            !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                            B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, swa_r);
                    } else {
                        r9700::k_r9700_sconv_qrkv_kvstore_fused<true, false><<<ngrid, 128, 0, stream_>>>(
                            q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, r_clip,
                            k_raw, v_raw,
                            reinterpret_cast<const float*>(static_sconv_.at(p + ".k_sconv").dev_ptr),
                            reinterpret_cast<const float*>(static_sconv_.at(p + ".v_sconv").dev_ptr),
                            is_swa ? nullptr : k_dyn, is_swa ? nullptr : v_dyn,
                            reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr + visit * kv_vstride),
                            reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr + visit * kv_vstride),
                            k_cv, v_cv, sids_d, pos_dev, nullptr, 0, nullptr, nullptr,
                            !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                            B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, swa_r);
                        k3_kv_paged_store<true><<<B, 256, 0, stream_>>>(
                            k_cv, v_cv, sids_d, pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<float*>(kvp.k_scales.dev_ptr), reinterpret_cast<float*>(kvp.v_scales.dev_ptr),
                            B, c_.n_kv, c_.head_dim, swa_r);
                    }
                } else {
                    if (!is_fp8) {
                        r9700::k_r9700_sconv_qrkv_kvstore_fused<false, true><<<ngrid, 128, 0, stream_>>>(
                            q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, r_clip,
                            k_cv, v_cv, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, sids_d, pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            reinterpret_cast<half_t*>(kvp.k_pool.dev_ptr), reinterpret_cast<half_t*>(kvp.v_pool.dev_ptr),
                            !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                            B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, swa_r);
                    } else {
                        r9700::k_r9700_sconv_qrkv_kvstore_fused<false, false><<<ngrid, 128, 0, stream_>>>(
                            q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, r_clip,
                            k_cv, v_cv, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            k_cv, v_cv, sids_d, pos_dev, nullptr, 0, nullptr, nullptr,
                            !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                            B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, swa_r);
                        k3_kv_paged_store<true><<<B, 256, 0, stream_>>>(
                            k_cv, v_cv, sids_d, pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<float*>(kvp.k_scales.dev_ptr), reinterpret_cast<float*>(kvp.v_scales.dev_ptr),
                            B, c_.n_kv, c_.head_dim, swa_r);
                    }
                }
                pmark(3);
                if (use_r9700_ms_wmma && (!is_swa || r9700_ms_swa_safe)) {
                    const auto* tiles_d = reinterpret_cast<const r9700::MultiSlotAttnTile*>(r9700_->d_ms_attn_tiles.dev_ptr);
                    const dim3 msgrid(c_.n_kv, r9700_ms_n_tiles);
                    if (c_.n_head == 24) {
                        if (is_fp8) {
                            r9700::k_r9700_flash_gqa4_multislot_wmma<true, 3><<<msgrid, 384, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, tiles_d,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                aout, r9700_ms_n_tiles, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_flash_gqa4_multislot_wmma<false, 3><<<msgrid, 384, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, tiles_d,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                aout, r9700_ms_n_tiles, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        }
                    } else {
                        if (is_fp8) {
                            r9700::k_r9700_flash_gqa4_multislot_wmma<true, 4><<<msgrid, 512, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, tiles_d,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                aout, r9700_ms_n_tiles, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_flash_gqa4_multislot_wmma<false, 4><<<msgrid, 512, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, tiles_d,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                aout, r9700_ms_n_tiles, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        }
                    }
                } else if (is_bspec_path) {
                    const int P_bs = r9700_->bspec_rec_P;
                    const int L_bs = r9700_->bspec_rec_L;
                    const int bs_eff = is_swa ? std::min(max_batch_pos + 1, c_.swa_win) : (max_batch_pos + 1);
                    const int bs_1sp_cap = (P_bs >= 32) ? 1024 : 512;
                    const int bs_splits = (bs_eff <= bs_1sp_cap) ? 1 : (is_swa ? 2 : ((max_batch_pos >= 2048) ? 8 : 4));
                    auto launch_bspec_1sp = [&](auto fp8_tag, auto gqa_tag, auto maxl_tag, auto qa_tag) {
                        constexpr bool FK = decltype(fp8_tag)::value;
                        constexpr int GQ = decltype(gqa_tag)::value;
                        constexpr int ML = decltype(maxl_tag)::value;
                        constexpr bool QA = decltype(qa_tag)::value;
                        r9700::k_r9700_flash_gqa4_bspec_lds_1split<FK, GQ, ML, QA><<<dim3(c_.n_kv, P_bs), 32 * ML * GQ, 0, stream_>>>(
                            q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            FK ? reinterpret_cast<const float*>(kvp.k_scales.dev_ptr) : nullptr,
                            FK ? reinterpret_cast<const float*>(kvp.v_scales.dev_ptr) : nullptr,
                            QA ? aout_dst : aout, QA ? xq_ao : nullptr, QA ? xs_ao : nullptr, QA ? xp_ao : nullptr,
                            P_bs, L_bs, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                    };
                    auto launch_bspec_part = [&](auto fp8_tag, auto gqa_tag, auto maxl_tag) {
                        constexpr bool FK = decltype(fp8_tag)::value;
                        constexpr int GQ = decltype(gqa_tag)::value;
                        constexpr int ML = decltype(maxl_tag)::value;
                        float* gqa_part = reinterpret_cast<float*>(r9700_->d_gqa_part.dev_ptr);
                        r9700::k_r9700_flash_gqa4_bspec_lds_part<FK, GQ, ML><<<dim3(c_.n_kv, P_bs, bs_splits), 32 * ML * GQ, 0, stream_>>>(
                            q, r_clip, rpt, sinks, sids_d, pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            FK ? reinterpret_cast<const float*>(kvp.k_scales.dev_ptr) : nullptr,
                            FK ? reinterpret_cast<const float*>(kvp.v_scales.dev_ptr) : nullptr,
                            gqa_part, P_bs, L_bs, c_.n_head, c_.n_kv, bs_splits, swa_w, swa_r, c_.rel_extent);
                        if (r9700_quant_aout) {
                            r9700::k_r9700_flash_gqa4_splitkv_reduce<GQ, true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                gqa_part, gatea, aout_dst, B, c_.n_head, c_.n_kv, bs_splits, xq_ao, xs_ao, xp_ao);
                        } else {
                            r9700::k_r9700_flash_gqa4_splitkv_reduce<GQ, false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                gqa_part, gatea, aout, B, c_.n_head, c_.n_kv, bs_splits);
                        }
                    };
                    auto disp_bspec = [&](auto fp8_tag, auto gqa_tag, auto maxl_tag) {
                        if (bs_splits == 1) {
                            if (r9700_quant_aout) launch_bspec_1sp(fp8_tag, gqa_tag, maxl_tag, std::true_type{});
                            else                  launch_bspec_1sp(fp8_tag, gqa_tag, maxl_tag, std::false_type{});
                        } else {
                            launch_bspec_part(fp8_tag, gqa_tag, maxl_tag);
                        }
                    };
                    if (c_.n_head == 24) {
                        if (L_bs <= 3) {
                            if (is_fp8) disp_bspec(std::true_type{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
                            else        disp_bspec(std::false_type{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
                        } else {
                            if (is_fp8) disp_bspec(std::true_type{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{});
                            else        disp_bspec(std::false_type{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{});
                        }
                    } else {
                        if (L_bs <= 3) {
                            if (is_fp8) disp_bspec(std::true_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{});
                            else        disp_bspec(std::false_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{});
                        } else {
                            if (is_fp8) disp_bspec(std::true_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
                            else        disp_bspec(std::false_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
                        }
                    }
                } else if (n_splits == 1 && B <= 2) {
                    if (c_.n_head == 24) {
                        if (is_fp8) {
                            if (r9700_quant_aout) {
                                r9700::k_r9700_flash_gqa4_1split_fast<true, 3, true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                    q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    aout_dst, xq_ao, xs_ao, xp_ao, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                            } else {
                                r9700::k_r9700_flash_gqa4_1split_fast<true, 3, false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                    q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    aout, nullptr, nullptr, nullptr, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                            }
                        } else if (r9700_quant_aout) {
                            r9700::k_r9700_flash_gqa4_1split_fast<false, 3, true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                aout_dst, xq_ao, xs_ao, xp_ao, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_flash_gqa4_1split_fast<false, 3, false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                aout, nullptr, nullptr, nullptr, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        }
                    } else {
                        if (is_fp8) {
                            if (r9700_quant_aout) {
                                r9700::k_r9700_flash_gqa4_1split_fast<true, 4, true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                    q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    aout_dst, xq_ao, xs_ao, xp_ao, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                            } else {
                                r9700::k_r9700_flash_gqa4_1split_fast<true, 4, false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                    q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    aout, nullptr, nullptr, nullptr, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                            }
                        } else if (r9700_quant_aout) {
                            r9700::k_r9700_flash_gqa4_1split_fast<false, 4, true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                aout_dst, xq_ao, xs_ao, xp_ao, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_flash_gqa4_1split_fast<false, 4, false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                aout, nullptr, nullptr, nullptr, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        }
                    }
                } else if (n_splits == 1) {
                    if (c_.n_head == 24) {
                        if (is_fp8) {
                            if (r9700_quant_aout) {
                                r9700::k_r9700_flash_gqa4_1split<true, 3, true><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                                    q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    aout_dst, xq_ao, xs_ao, xp_ao, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                            } else {
                                r9700::k_r9700_flash_gqa4_1split<true, 3, false><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                                    q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    aout, nullptr, nullptr, nullptr, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                            }
                        } else if (r9700_quant_aout) {
                            r9700::k_r9700_flash_gqa4_1split<false, 3, true><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                aout_dst, xq_ao, xs_ao, xp_ao, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_flash_gqa4_1split<false, 3, false><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                aout, nullptr, nullptr, nullptr, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        }
                    } else {
                        if (is_fp8) {
                            if (r9700_quant_aout) {
                                r9700::k_r9700_flash_gqa4_1split<true, 4, true><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                                    q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    aout_dst, xq_ao, xs_ao, xp_ao, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                            } else {
                                r9700::k_r9700_flash_gqa4_1split<true, 4, false><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                                    q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    aout, nullptr, nullptr, nullptr, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                            }
                        } else if (r9700_quant_aout) {
                            r9700::k_r9700_flash_gqa4_1split<false, 4, true><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                aout_dst, xq_ao, xs_ao, xp_ao, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_flash_gqa4_1split<false, 4, false><<<dim3(c_.n_kv, B), 256, 0, stream_>>>(
                                q, gatea, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                aout, nullptr, nullptr, nullptr, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                        }
                    }
                } else {
                    float* gqa_part = reinterpret_cast<float*>(r9700_->d_gqa_part.dev_ptr);
                    if (c_.n_head == 24) {
                        if (B == 1 && !is_swa && max_batch_pos >= 16384) {
                            if (is_fp8) {
                                r9700::k_r9700_flash_gqa4_wmma16_part<true, false, 3, 1><<<dim3(c_.n_kv, 1, n_splits), 128, 0, stream_>>>(
                                    q, r_clip, rpt, sinks, nullptr, sids_d, pos_dev,
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                    nullptr, nullptr, gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                            } else {
                                r9700::k_r9700_flash_gqa4_wmma16_part<false, false, 3, 1><<<dim3(c_.n_kv, 1, n_splits), 128, 0, stream_>>>(
                                    q, r_clip, rpt, sinks, nullptr, sids_d, pos_dev,
                                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                    nullptr, nullptr, gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                            }
                        } else if (is_fp8) {
                            r9700::k_r9700_flash_gqa4_splitkv_part<true, 3><<<dim3(c_.n_kv, B, n_splits), 256, 0, stream_>>>(
                                q, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_flash_gqa4_splitkv_part<false, 3><<<dim3(c_.n_kv, B, n_splits), 256, 0, stream_>>>(
                                q, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                        }
                        if (r9700_quant_aout) {
                            r9700::k_r9700_flash_gqa4_splitkv_reduce<3, true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                gqa_part, gatea, aout_dst, B, c_.n_head, c_.n_kv, n_splits, xq_ao, xs_ao, xp_ao);
                        } else {
                            r9700::k_r9700_flash_gqa4_splitkv_reduce<3, false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                gqa_part, gatea, aout, B, c_.n_head, c_.n_kv, n_splits);
                        }
                    } else {
                        if (is_fp8) {
                            r9700::k_r9700_flash_gqa4_splitkv_part<true, 4><<<dim3(c_.n_kv, B, n_splits), 256, 0, stream_>>>(
                                q, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_flash_gqa4_splitkv_part<false, 4><<<dim3(c_.n_kv, B, n_splits), 256, 0, stream_>>>(
                                q, r_clip, rpt, sinks, sids_d, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                        }
                        if (r9700_quant_aout) {
                            r9700::k_r9700_flash_gqa4_splitkv_reduce<4, true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                gqa_part, gatea, aout_dst, B, c_.n_head, c_.n_kv, n_splits, xq_ao, xs_ao, xp_ao);
                        } else {
                            r9700::k_r9700_flash_gqa4_splitkv_reduce<4, false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                                gqa_part, gatea, aout, B, c_.n_head, c_.n_kv, n_splits);
                        }
                    }
                }
                }
            } else {
            if (!is_fp8 && c_.head_dim <= 128 && c_.d_rel <= 16 && (c_.rel_extent & 3) == 0) {
                k2_qrkv_kvstore_relpos_fused<<<dim3(2 * c_.n_head + 2 * c_.n_kv, B), 128, 0, stream_>>>(
                    q, f32_ptr(q_sc_k), q_sc_stride,
                    r_raw, f32_ptr(r_sc_k), r_sc_stride,
                    f32_ptr(p + ".attn.rel_logits_proj.proj"), rbias,
                    k_cv, v_cv,
                    reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                    reinterpret_cast<half_t*>(kvp.k_pool.dev_ptr),
                    reinterpret_cast<half_t*>(kvp.v_pool.dev_ptr),
                    !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                    B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, swa_r, c_.rel_extent);
            } else {
                if (c_.head_dim <= 128 && c_.d_rel <= 32) {
                    k2_qrkv_norm_clip_fused<<<dim3(2 * c_.n_head + 2 * c_.n_kv, B), 128, 0, stream_>>>(
                        q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, k_cv, v_cv,
                        is_swa ? nullptr : pos_dev, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                        B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel);
                } else {
                    k2_head_l2_clip<<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                        q, f32_ptr(q_sc_k), q_sc_stride, is_swa ? nullptr : pos_dev, c_.qk_l2_clip, B, c_.n_head, c_.head_dim);
                    k2_head_l2_clip<<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                        r_raw, f32_ptr(r_sc_k), r_sc_stride, is_swa ? nullptr : pos_dev, c_.rel_l2_clip, B, c_.n_head, c_.d_rel);
                    k2_head_l2_clip<<<dim3(c_.n_kv, B), 128, 0, stream_>>>(
                        k_cv, nullptr, 0, nullptr, c_.qk_l2_clip, B, c_.n_kv, c_.head_dim);
                    k_rms_norm_rows<<<B * c_.n_kv, 256, 0, stream_>>>(v_cv, nullptr, v_cv, B * c_.n_kv, c_.head_dim, c_.rms_eps);
                }
                if (is_fp8) {
                    k3_kv_paged_store<true><<<B, 256, 0, stream_>>>(
                        k_cv, v_cv, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                        reinterpret_cast<float*>(kvp.k_scales.dev_ptr), reinterpret_cast<float*>(kvp.v_scales.dev_ptr),
                        B, c_.n_kv, c_.head_dim, swa_r);
                } else {
                    k3_kv_paged_store<false><<<B, 256, 0, stream_>>>(
                        k_cv, v_cv, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                        B, c_.n_kv, c_.head_dim, swa_r);
                }
                k_relpos_bias_proj<<<dim3(c_.n_head, B), 256, 0, stream_>>>(
                    r_raw, f32_ptr(p + ".attn.rel_logits_proj.proj"), pos_dev, rbias, B, c_.n_head, c_.d_rel, c_.rel_extent);
            }

            pmark(3);
            if (is_contiguous_single_slot && B >= 64 && mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
                // Wave32 WMMA FlashAttention-2 Prefill (BQ=64, BK=64, 27 KB LDS = 2 WG/CU, uint2 V + hoisted rel_bias skip!)
                const dim3 fgrid(c_.n_head, (B + 63) / 64);
                if (is_fp8) {
                    k3_flash_swa_gqa_prefill_wmma<true><<<fgrid, 128, 0, stream_>>>(
                        q, gatea, rbias, sinks, batch.slot_ids[0], batch.pos[0],
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                        reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                        aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                } else {
                    k3_flash_swa_gqa_prefill_wmma<false><<<fgrid, 128, 0, stream_>>>(
                        q, gatea, rbias, sinks, batch.slot_ids[0], batch.pos[0],
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                        aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                }
            } else if (B <= 4 || exact_rows_) {   // #6671: the one-token kernel for every verify row
                // 2-Stage FlashDecoding Split-KV (96 blocks x 8 waves = 768 waves at B=1 -> saturates ALL CUs!)
                float* sp_part = reinterpret_cast<float*>(sc_splitkv_part_.dev_ptr);
                if (is_fp8) {
                    k3_flash_splitkv_part<true, 4><<<dim3(c_.n_head, B, 4), 256, 0, stream_>>>(
                        q, rbias, sinks, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                        reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                        sp_part, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                } else {
                    k3_flash_splitkv_part<false, 4><<<dim3(c_.n_head, B, 4), 256, 0, stream_>>>(
                        q, rbias, sinks, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                        sp_part, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                }
                k3_flash_splitkv_reduce<4><<<dim3(c_.n_head, B), 32, 0, stream_>>>(
                    sp_part, gatea, aout, B, c_.n_head);
            } else if (B <= 8 || (halo_ && halo_->cfg.c64_opt && !halo_->cfg.exact_mode && all_distinct_slots && B <= 64)) {
                if (is_fp8) {
                    k3_flash_swa_gqa_splitkv<true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                        q, gatea, rbias, sinks, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                        reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                        aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                } else {
                    k3_flash_swa_gqa_splitkv<false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                        q, gatea, rbias, sinks, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                        aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                }
            } else if (is_fp8) {
                k3_flash_swa_gqa<true><<<dim3((c_.n_head + 3) / 4, B), 128, 0, stream_>>>(
                    q, gatea, rbias, sinks, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                    aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
            } else {
                k3_flash_swa_gqa<false><<<dim3((c_.n_head + 3) / 4, B), 128, 0, stream_>>>(
                    q, gatea, rbias, sinks, reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr), pos_dev,
                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                    aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
            }
            }  // end else (!use_r9700_chunk_attn)

            // O-proj + post-attention ShortConv + AttnRes block boundary rule (1-launch super-fused at B=1 distinct-slot!)
            if (visit == 0) { dbg_hash(196, aout, B, q_dim); dbg_hash(193, q, B, q_dim); dbg_hash(194, k_cv, B, kv_dim); dbg_hash(195, v_cv, B, kv_dim); dbg_hash(197, k_raw, B, kv_dim); dbg_hash(198, sinks, B, c_.n_head); dbg_hash(199, gatea, B, q_dim); dbg_hash(200, rbias, B, c_.n_head * c_.rel_extent); dbg_hash(201, r_raw, B, c_.n_head * c_.d_rel); }
            pmark(4);
            const std::string wo_key = p + ".attn.wo_ud.weight";
            const bool use_r9700_q8_wo = (r9700_ && r9700_->q8_trunk_ready &&
                                          ip < static_cast<int>(r9700_->q8_wo.size()) && r9700_->q8_wo[ip].ready);
            const bool use_halo_sf4_wo = (!use_r9700_q8_wo && halo_ && halo_->sf4_trunk_ready && !exact_rows_ && B <= 16 &&
                                          ip < static_cast<int>(halo_->sf4_wo.size()) && halo_->sf4_wo[ip].ready);
            const bool use_halo_q8_wo = (!use_r9700_q8_wo && !use_halo_sf4_wo && halo_ && halo_->cfg.trunk_q8 && !exact_rows_ && B <= 16 &&
                                         ip < static_cast<int>(halo_->q8_wo.size()) && halo_->q8_wo[ip].ready);
            const bool use_halo_q8_wo_pf = (!use_r9700_q8_wo && !use_halo_sf4_wo && !use_halo_q8_wo && halo_ && halo_->cfg.trunk_q8 && !exact_rows_ && B >= 64 &&
                                            (q_dim & 63) == 0 && ip < static_cast<int>(halo_->q8_wo.size()) && halo_->q8_wo[ip].ready);
            const bool r9700_any_quant_aout = (r9700_quant_aout || r9700_pf_quant_aout);
            if (use_r9700_q8_wo && B < 256 && all_distinct_slots && rec_slot < 0) {
                const size_t vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(D) * sizeof(uint16_t);
                float* bsave = nullptr;
                if (ip % c_.block_size == 0) {
                    bsave = reinterpret_cast<float*>(sc_blocks_[n_blocks].dev_ptr);
                    blk_ptrs.push_back(bsave);
                    ++n_blocks;
                }
                launch_r9700_q8_wo(ip, B, aout, nullptr, /*fuse_post=*/true,
                                   reinterpret_cast<const float*>(static_sconv_.at(p + ".attn_sconv").dev_ptr),
                                   reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                                   reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr + visit * vstride),
                                   cur, bsave, r9700_any_quant_aout);
            } else if (!use_r9700_q8_wo && !use_halo_sf4_wo && !use_halo_q8_wo && !use_halo_q8_wo_pf && B == 1 && all_distinct_slots && rec_slot < 0 && q_dim <= 4096 && (q_dim & 7) == 0 && trunk_bf16_.count(wo_key) > 0) {
                const size_t vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(D) * sizeof(uint16_t);
                float* bsave = nullptr;
                if (ip % c_.block_size == 0) {
                    bsave = reinterpret_cast<float*>(sc_blocks_[n_blocks].dev_ptr);
                    blk_ptrs.push_back(bsave);
                    ++n_blocks;
                }
                k_bf16_gemv1_wo_sconv<<<(D + 7) / 8, 256, 0, stream_>>>(
                    bf16_ptr(wo_key), aout,
                    reinterpret_cast<const float*>(static_sconv_.at(p + ".attn_sconv").dev_ptr),
                    reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                    reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr + visit * vstride),
                    cur, bsave, D, q_dim);
            } else {
                if (use_r9700_q8_wo) {
                    launch_r9700_q8_wo(ip, B, aout, oproj, /*fuse_post=*/false, nullptr, nullptr, nullptr, nullptr, nullptr, r9700_any_quant_aout);
                } else if (use_halo_sf4_wo) {
                    launch_halo_sf4_wo(halo_->sf4_wo[ip], aout, oproj, B, D, q_dim);
                } else if (use_halo_q8_wo) {
                    const auto& qm = halo_->q8_wo[ip];
                    launch_halo_q8_gemv(reinterpret_cast<const int8_t*>(qm.d_q8.dev_ptr),
                                        reinterpret_cast<const half_t*>(qm.d_sc.dev_ptr),
                                        aout, oproj, B, D, q_dim);
                } else if (use_halo_q8_wo_pf) {
                    const auto& qm = halo_->q8_wo[ip];
                    launch_halo_q8_gemm_prefill(reinterpret_cast<const int8_t*>(qm.d_q8.dev_ptr),
                                                reinterpret_cast<const half_t*>(qm.d_sc.dev_ptr),
                                                aout, oproj, B, D, q_dim);
                } else {
                    launch_trunk_linear(wo_key, aout, oproj, B, D, q_dim);
                }
                if (ip % c_.block_size == 0) {
                    run_sconv(oproj, p + ".attn_sconv", nullptr, d_sconv_attn_all_, asc, D, 0, rsl ? &rsl->sconv_rec_attn : nullptr, visit, 2);
                    if (r9700_v2() && !exact_rows_) {
                        r9700::launch_r9700_copy_f32(sc_blocks_[n_blocks].dev_ptr, cur, static_cast<size_t>(B) * D, stream_);
                        blk_ptrs.push_back(reinterpret_cast<const float*>(sc_blocks_[n_blocks].dev_ptr));
                        ++n_blocks;
                        r9700::launch_r9700_copy_f32(cur, asc, static_cast<size_t>(B) * D, stream_);
                    } else {
                        if (use_bf16_blk) {
                            const int n4 = (B * D) >> 2;
                            k_f32_to_bf16_vec4<<<(n4 + 255) / 256, 256, 0, stream_>>>(
                                cur, reinterpret_cast<uint16_t*>(sc_blocks_[n_blocks].dev_ptr), n4);
                        } else {
                            (void)hipMemcpyAsync(sc_blocks_[n_blocks].dev_ptr, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                        }
                        blk_ptrs.push_back(reinterpret_cast<const float*>(sc_blocks_[n_blocks].dev_ptr));
                        ++n_blocks;
                        (void)hipMemcpyAsync(cur, asc, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    }
                } else if (all_distinct_slots && rec_slot < 0) {
                    const size_t vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(D) * sizeof(uint16_t);
                    k2_sconv_add_inplace<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                        oproj, reinterpret_cast<const float*>(static_sconv_.at(p + ".attn_sconv").dev_ptr),
                        reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                        reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr + visit * vstride),
                        cur, B, D);
                } else {
                    run_sconv(oproj, p + ".attn_sconv", nullptr, d_sconv_attn_all_, asc, D, 0, rsl ? &rsl->sconv_rec_attn : nullptr, visit, 2);
                    k_vec_add<<<(B * D + 255) / 256, 256, 0, stream_>>>(cur, asc, cur, B * D);
                }
            }

            // MoE sublayer: fused single-read 576-thread AttnRes+mlp_norm + Q8 LoopCtrl + Q8 Router (0 ACQ_REL flushes!)
            const bool use_r9700_fast_rq =
                (r9700_v2() && r9700_->cfg.kcoal_moe && !exact_rows_ && !ep2_active_ &&
                 layer_all_gpu_[ip] && B <= 256 && D == 2304 && c_.n_experts == 128 && c_.top_k == 8 &&
                 c_.inter <= 1536 && (c_.inter & 31) == 0 &&
                 (r9700_->q8_router_ready || trunk_bf16_.count(p + ".mlp.gate.weight") > 0) &&
                 (layer_gu_class_[ip] == 1 || layer_gu_class_[ip] == 2) &&
                 layer_dn_class_[ip] == layer_gu_class_[ip]);
            const bool r9700_direct_b = use_r9700_fast_rq ? (B == 1) : (B <= 4);
            bool fused_router_f16 = false;
            bool r9700_mlpin_q8_done = false;
            if (use_r9700_fast_rq) {
                int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                const float* mnw = f32_ptr(p + ".mlp_norm.weight");
                if (!has_msgs) {
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    const float* mq = f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip));
                    if (layer_gu_class_[ip] == 1) {
                        r9700::k_r9700_attnres_norm_quant_q8pin<1, 0><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, mq, FPtr3{{mnw, nullptr, nullptr}}, MutFPtr3{{mlpin, nullptr, nullptr}},
                            xq, xs, xp, nullptr, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                    } else {
                        r9700::k_r9700_attnres_norm_quant_q8pin<1, 2><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, mq, FPtr3{{mnw, nullptr, nullptr}}, MutFPtr3{{mlpin, nullptr, nullptr}},
                            xq, xs, xp, mlpf16, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                        fused_router_f16 = true;
                    }
                } else if (r9700_use_ctrl_q8) {
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    int8_t* cq8 = reinterpret_cast<int8_t*>(r9700_->d_ctrl_cin_q8.dev_ptr);
                    float*  csc = reinterpret_cast<float*>(r9700_->d_ctrl_cin_sc.dev_ptr);
                    const int b4 = 4 * ip + 3;
                    Ptr3 wdq{{r9700_->q8_ctrl_down[b4].d_q8.dev_ptr, nullptr, nullptr}};
                    Ptr3 wds{{r9700_->q8_ctrl_down[b4].d_sc.dev_ptr, nullptr, nullptr}};
                    Ptr3 wgq{{r9700_->q8_ctrl_gf[b4].d_q8.dev_ptr, nullptr, nullptr}};
                    Ptr3 wgs{{r9700_->q8_ctrl_gf[b4].d_sc.dev_ptr, nullptr, nullptr}};
                    if (use_pass_msgs_all12 && pass_mq8_ip != nullptr) {
                        r9700::k_r9700_attnres_c_q8<1><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                            MutFPtr3{{mlpin, nullptr, nullptr}}, cq8, csc, B, D);
                        if (B == 1) {
                            r9700::k_r9700_loop_ctrl_down_q8_splitcm<1, true, 1><<<dim3(64, 1, 1), 128, 0, stream_>>>(
                                cq8, csc, pass_mq8_ip, pass_msc_ip, 3, wdq, wds, ctrl_gate, B);
                        } else {
                            r9700::k_r9700_loop_ctrl_down_q8_splitcm<1, true, 4><<<dim3(64, (B + 3) / 4, 1), 128, 0, stream_>>>(
                                cq8, csc, pass_mq8_ip, pass_msc_ip, 3, wdq, wds, ctrl_gate, B);
                        }
                    } else {
                        r9700::k_r9700_attnres_and_ctrl_q8<1, true><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                            MutFPtr3{{mlpin, nullptr, nullptr}}, msgs, 3, cq8, csc, B, D);
                        r9700::k_r9700_loop_ctrl_down_q8<1><<<dim3(32, B, 1), 64, 0, stream_>>>(
                            cq8, csc, wdq, wds, ctrl_gate, B);
                    }
                    if (B <= 16) {
                        r9700::k_r9700_loop_ctrl_up_q8_noatomic<1><<<dim3(36, B, 1), 256, 0, stream_>>>(
                            FPtr3{{mlpin, nullptr, nullptr}}, msgs, 3, ctrl_gate, wgq, wgs,
                            MutFPtr3{{mlpin, nullptr, nullptr}}, B, D);
                        if (layer_gu_class_[ip] == 1) {
                            r9700::k_r9700_rms_norm_quant_q8pin<1, 0><<<dim3(1, B), 256, 0, stream_>>>(
                                FPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}},
                                MutFPtr3{{mlpin, nullptr, nullptr}},
                                xq, xs, xp, nullptr, B, D, 2027, c_.rms_eps);
                            r9700_mlpin_q8_done = true;
                        } else {
                            r9700::k_r9700_rms_norm_quant_q8pin<1, 2><<<dim3(1, B), 256, 0, stream_>>>(
                                FPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}},
                                MutFPtr3{{mlpin, nullptr, nullptr}},
                                xq, xs, xp, mlpf16, B, D, 2027, c_.rms_eps);
                            r9700_mlpin_q8_done = true;
                            fused_router_f16 = true;
                        }
                    } else if (layer_gu_class_[ip] == 1) {
                        r9700::k_r9700_loop_ctrl_up_norm_quant_q8<1, 0><<<dim3(1, B), 576, 0, stream_>>>(
                            FPtr3{{mlpin, nullptr, nullptr}}, msgs, 3, ctrl_gate, wgq, wgs,
                            MutFPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}},
                            xq, xs, xp, nullptr, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                    } else {
                        r9700::k_r9700_loop_ctrl_up_norm_quant_q8<1, 2><<<dim3(1, B), 576, 0, stream_>>>(
                            FPtr3{{mlpin, nullptr, nullptr}}, msgs, 3, ctrl_gate, wgq, wgs,
                            MutFPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}},
                            xq, xs, xp, mlpf16, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                        fused_router_f16 = true;
                    }
                } else {
                    const std::string mcp = p + ".controllers.mlp";
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    r9700::k_r9700_attnres_and_ctrl_rms<1, true><<<dim3(1, B), 256, 0, stream_>>>(
                        bp, nb, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                        MutFPtr3{{mlpin, nullptr, nullptr}}, msgs, 3, ctrl_inv_c, ctrl_inv_m, B, D);
                    run_loop_ctrl(mlpin, 3, mcp, /*skip_rms=*/true);
                    if (layer_gu_class_[ip] == 1) {
                        r9700::k_r9700_rms_norm_quant_q8pin<1, 0><<<dim3(1, B), 256, 0, stream_>>>(
                            FPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}}, MutFPtr3{{mlpin, nullptr, nullptr}},
                            xq, xs, xp, nullptr, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                    } else {
                        r9700::k_r9700_rms_norm_quant_q8pin<1, 2><<<dim3(1, B), 256, 0, stream_>>>(
                            FPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}}, MutFPtr3{{mlpin, nullptr, nullptr}},
                            xq, xs, xp, mlpf16, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                        fused_router_f16 = true;
                    }
                }
            } else if (!has_msgs) {
                run_attnres_norm(blk_ptrs, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                                 f32_ptr(p + ".mlp_norm.weight"), mlpin);
            } else {
                run_attnres(blk_ptrs, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)), 1, mlpin);
                run_loop_ctrl(mlpin, 3, p + ".controllers.mlp");
                k_rms_norm_rows<<<B, 256, 0, stream_>>>(mlpin, f32_ptr(p + ".mlp_norm.weight"), mlpin, B, D, c_.rms_eps);
            }

            // k4: Top-8/128 Sigmoid Router (Q8_g32 + exact Col-2027 GEMV reading X_q8 -> ZERO ACQ_REL cache flushes!)
            dbg_hash(visit * 4 + 0, cur, B, D);
            dbg_hash(visit * 4 + 1, mlpin, B, D);
            pmark(5);
            const HipTailArgs tail_a = hip_tail_args(visit, layer_all_gpu_[ip] && (r9700_direct_b || exact_rows_) && !ep2_active_);
            bool r9700_defer_topk_dir = false;
            bool r9700_defer_topk_hyb = false;
            if (use_r9700_fast_rq) {
                const float* gb = f32_ptr(p + ".mlp.gate.bias");
                if (r9700_->q8_router_ready && r9700_mlpin_q8_done) {
                    const auto& qr = r9700_->q8_router[ip];
                    const int8_t* rwq = reinterpret_cast<const int8_t*>(qr.d_q8.dev_ptr);
                    const half_t* rws = reinterpret_cast<const half_t*>(qr.d_sc.dev_ptr);
                    const float*  rwp = reinterpret_cast<const float*>(qr.d_pin.dev_ptr);
                    const int8_t* xq  = reinterpret_cast<const int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                    const float*  xs  = reinterpret_cast<const float*>(r9700_->d_x_sc_pin.dev_ptr);
                    const float*  xp  = reinterpret_cast<const float*>(r9700_->d_x_pin_v.dev_ptr);
                    if (B == 1) {
                        r9700::k_r9700_router_q8pin<1><<<dim3(128, 1), 64, 0, stream_>>>(rwq, rws, rwp, xq, xs, xp, rlog, B, D);
                    } else if (B == 2) {
                        r9700::k_r9700_router_q8pin<2><<<dim3(128, 1), 64, 0, stream_>>>(rwq, rws, rwp, xq, xs, xp, rlog, B, D);
                    } else if (B <= 8) {
                        r9700::k_r9700_router_q8pin<4><<<dim3(128, (B + 3) / 4), 64, 0, stream_>>>(rwq, rws, rwp, xq, xs, xp, rlog, B, D);
                    } else {
                        r9700::k_r9700_router_q8pin<8><<<dim3(128, (B + 7) / 8), 64, 0, stream_>>>(rwq, rws, rwp, xq, xs, xp, rlog, B, D);
                    }
                } else {
                    const uint16_t* gw = bf16_ptr(p + ".mlp.gate.weight");
                    if (B == 1) {
                        r9700::k_r9700_router_bf16_64cu<1><<<dim3(64, 1), 256, 0, stream_>>>(gw, mlpin, rlog, B, D);
                    } else if (B <= 8) {
                        r9700::k_r9700_router_bf16_64cu<4><<<dim3(64, (B + 3) / 4), 256, 0, stream_>>>(gw, mlpin, rlog, B, D);
                    } else {
                        launch_bf16_opt(gw, mlpin, nullptr, rlog, B, c_.n_experts, D);
                    }
                }
                dbg_hash(visit * 4 + 3, rlog, B, c_.n_experts);
                r9700_defer_topk_dir = false;
                r9700_defer_topk_hyb = (!tail_a.on && B >= 2 && B <= 15 && !ep2_active_ && layer_all_gpu_[ip] &&
                                        c_.top_k == 8 && c_.n_experts == 128 && r9700_->d_moe_small_eids.dev_ptr != nullptr);
                if (!r9700_defer_topk_dir && !r9700_defer_topk_hyb) {
                    r9700::k_r9700_router_topk8_w32<<<B, 32, 0, stream_>>>(rlog, gb, tk_i, tk_w, B, c_.top_k, c_.route_scale, tail_a);
                }
            } else {
                if ((B >= 8 || (r9700_v2())) && !exact_rows_ && trunk_bf16_.count(p + ".mlp.gate.weight") > 0 &&
                    mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
                    launch_bf16_opt(bf16_ptr(p + ".mlp.gate.weight"), mlpin, nullptr, rlog, B, c_.n_experts, D);
                } else {
                    launch_f32_linear(f32_ptr(p + ".mlp.gate.weight"), mlpin, nullptr, rlog, B, c_.n_experts, D, stream_, mem_info_.gen);
                }
                dbg_hash(visit * 4 + 3, rlog, B, c_.n_experts);
                fused_router_f16 = (layer_all_gpu_[ip] && (r9700_direct_b || exact_rows_) && (D & 3) == 0);
                if (fused_router_f16) {
                    k4_moe_router_topk_f16<<<B, 128, 0, stream_>>>(
                        rlog, f32_ptr(p + ".mlp.gate.bias"), mlpin, mlpf16, tk_i, tk_w, B, D, c_.top_k, c_.route_scale, tail_a);
                } else {
                    k4_moe_router_topk<<<B, 128, 0, stream_>>>(rlog, f32_ptr(p + ".mlp.gate.bias"), tk_i, tk_w, B, c_.top_k, c_.route_scale, tail_a);
                }
            }

            // MoE Expert Execution:
            // Fast Path A1 (B <= 4, all GPU-resident): 2-launch ZERO-SYNC parallel-expert direct MoE (2,304 blocks!)
            // Fast Path A2 (B >= blaslt_moe_min_b_, all GPU-resident, hipBLASLt ready): L3/MALL-resident unpack-once + hipBLASLt FP16 GEMM!
            // Fast Path A3 (B >= 5, all GPU-resident): 4-launch ZERO-SYNC Wave32 WMMA Grouped-MoE
            // Fast Path B1 (Hybrid partial-VRAM, B <= 16): Strata Predictive CPU/RAM Hybrid (GPU VRAM+ElasticCache || Spin-Wait CPU Pool + 3x-Loop Async DMA Prefetch!)
            // Fast Path B2 (Hybrid partial-VRAM, B > 16): Chunked Double-Buffered GPU Matrix-Core Expert Streaming!
            bool fused_moe_post = false;
            if (ep2_active_) {
                // Dual-GPU Expert Parallelism: launch GPU 1 peer experts FIRST, then compute GPU 0 (+ optional hybrid RAM) in parallel!
                if (!fused_router_f16) {
                    k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                }
                if (!launch_peer_moe_async(ip, B, mlpf16, tk_i, tk_w, err)) return false;

                if (layer_all_ep2_[ip]) {
                    const GpuExpertDesc* d_exps = reinterpret_cast<const GpuExpertDesc*>(d_layer_exps_[ip].dev_ptr);
                    if (B <= 4) {
                        k_moe_direct_w13_situ<<<dim3((c_.inter + 3) / 4, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, mlpf16, reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                            B, c_.top_k, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        float* y_part = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);
                        k_moe_direct_w2_par<<<dim3((D + 7) / 8, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                            y_part, B, c_.top_k, D, c_.inter);
                        k_moe_direct_reduce<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                            y_part, tk_w, moeout, B, c_.top_k, D);
                    } else {
                        int32_t* d_off = reinterpret_cast<int32_t*>(sc_exp_off_.dev_ptr);
                        int32_t* d_cur = reinterpret_cast<int32_t*>(sc_exp_cur_.dev_ptr);
                        int32_t* d_btk = reinterpret_cast<int32_t*>(sc_bucket_tok_.dev_ptr);
                        int32_t* d_s2b = reinterpret_cast<int32_t*>(sc_slotk_bidx_.dev_ptr);
                        half_t*  d_act = reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr);
                        float*   d_by  = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);
                        const int tot_pairs = B * c_.top_k;
                        if (B >= 16) {
                            (void)hipMemsetAsync(d_off, 0, 129 * sizeof(int32_t), stream_);
                            const int cblks = std::min(64, (tot_pairs + 255) / 256);
                            k_moe_count_buckets<<<cblks, 256, 0, stream_>>>(tk_i, d_off, tot_pairs);
                            k_moe_prefix_buckets<<<1, 128, 0, stream_>>>(d_off, d_off, d_cur);
                            k_moe_scatter_buckets<<<(tot_pairs + 255) / 256, 256, 0, stream_>>>(tk_i, d_cur, d_btk, d_s2b, tot_pairs, c_.top_k);
                        } else {
                            k_moe_build_buckets<<<1, 128, 0, stream_>>>(tk_i, d_off, d_btk, d_s2b, B, c_.top_k);
                        }
                        if (mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
                            const int mt = (B >= 1024) ? 8 : ((B >= 256) ? 4 : ((B >= 64) ? 2 : 1));
                            const dim3 g13((2 * c_.inter + 127) / 128, c_.n_experts, mt);
                            const dim3 g2((D + 127) / 128, c_.n_experts, mt);
                            if (B >= 64) {
                                k_moe_grouped_w13_situ_wmma_128<<<g13, 256, 0, stream_>>>(
                                    d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                                k_moe_grouped_w2_wmma_128<<<g2, 256, 0, stream_>>>(
                                    d_exps, d_off, d_act, d_by, D, c_.inter);
                            } else {
                                k_moe_grouped_w13_situ_wmma<<<g13, 256, 0, stream_>>>(
                                    d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                                k_moe_grouped_w2_wmma<<<g2, 256, 0, stream_>>>(
                                    d_exps, d_off, d_act, d_by, D, c_.inter);
                            }
                        } else {
                            launch_moe_w13_rdna2(d_exps, d_off, d_btk, mlpf16, d_act, B, D, c_.inter, c_.n_experts, c_.situ_beta, c_.situ_lb, stream_);
                            launch_moe_w2_rdna2(d_exps, d_off, d_act, d_by, B, D, c_.inter, c_.n_experts, stream_);
                        }
                        k_moe_reduce_buckets_masked<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                            d_exps, tk_i, d_by, d_s2b, tk_w, moeout, B, c_.top_k, D);
                    }
                    if (!finish_peer_moe_add(B, moeout, err)) return false;
                }
            }
            if (ep2_active_ && layer_all_ep2_[ip]) {
                // Already completed on GPU 0 || GPU 1 above!
            } else if (layer_all_gpu_[ip] && (r9700_direct_b || exact_rows_)) {
                const GpuExpertDesc* d_exps = reinterpret_cast<const GpuExpertDesc*>(d_layer_exps_[ip].dev_ptr);
                const bool use_r9700_q8_dir = (r9700_v2() && r9700_->cfg.kcoal_moe && !exact_rows_ &&
                                               D == 2304 && c_.inter <= 1536 && (c_.inter & 31) == 0 &&
                                               (layer_gu_class_[ip] == 1 || layer_gu_class_[ip] == 2) &&
                                               layer_dn_class_[ip] == layer_gu_class_[ip]);
                if (!fused_router_f16 && !(use_r9700_q8_dir && layer_gu_class_[ip] == 1)) {
                    k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                }
                const bool use_nt = (!use_r9700_q8_dir && r9700_ && r9700_->cfg.nt_mall && B == 1 &&
                                     (layer_gu_class_[ip] == 1 || layer_gu_class_[ip] == 2) &&
                                     (layer_dn_class_[ip] == 1 || layer_dn_class_[ip] == 2));
                float* y_part = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);
                bool r9700_w2_fused_done = false;
                if (use_r9700_q8_dir) {
                    int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                    float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                    float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                    if (layer_gu_class_[ip] == 1 && !r9700_mlpin_q8_done) {
                        r9700::k_r9700_quant_act_q8_pin<<<dim3(((D >> 5) + 7) / 8, B, 1), 256, 0, stream_>>>(
                            mlpin, nullptr, nullptr, xq, xs, xp, B, D, 2027);
                    }
                    pmark(6);
                    const float* f_rlog = r9700_defer_topk_dir ? rlog : nullptr;
                    const float* f_gb   = r9700_defer_topk_dir ? f32_ptr(p + ".mlp.gate.bias") : nullptr;
                    if (r9700_->cfg.mall_pin) {
                        r9700::k_r9700_moe_direct_w13_q8<true><<<dim3((c_.inter + 15) / 16, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, xq, xs, xp, mlpf16,
                            reinterpret_cast<int8_t*>(sc_act_q8_.dev_ptr),
                            reinterpret_cast<float*>(sc_act_d_.dev_ptr),
                            reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                            B, c_.top_k, D, c_.inter, 2027, c_.situ_beta, c_.situ_lb,
                            f_rlog, f_gb, tk_i, tk_w, c_.route_scale);
                    } else {
                        r9700::k_r9700_moe_direct_w13_q8<false><<<dim3((c_.inter + 15) / 16, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, xq, xs, xp, mlpf16,
                            reinterpret_cast<int8_t*>(sc_act_q8_.dev_ptr),
                            reinterpret_cast<float*>(sc_act_d_.dev_ptr),
                            reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                            B, c_.top_k, D, c_.inter, 2027, c_.situ_beta, c_.situ_lb,
                            f_rlog, f_gb, tk_i, tk_w, c_.route_scale);
                    }
                    pmark(7);
                    static const bool keep_ypart_dbg = (std::getenv("STRATA_HIP_DBG_HASH") != nullptr);
                    static const bool w2_128_on = r9700::detail::parse_env_truthy("STRATA_INK_R9700_W2_128CTA", false);
                    static const bool w2_256_on = r9700::detail::parse_env_truthy("STRATA_INK_R9700_W2_256CTA", true);
                    if (c_.top_k == 8 && !(visit == 0 && keep_ypart_dbg)) {
                        const bool use_w2_1exp = (r9700_->cfg.w2_1exp && B <= 2 && D == 2304 && c_.inter == 1152);
                        const bool use_256cta_w2 = (!use_w2_1exp && w2_256_on && !r9700_->cfg.mall_pin && B <= 2 && D == 2304 && c_.inter == 1152);
                        const bool use_128cta_w2 = (!use_w2_1exp && !use_256cta_w2 && w2_128_on && B <= 2 && D == 2304 && c_.inter == 1152);
                        if (use_w2_1exp) {
                            if (r9700_->cfg.mall_pin) {
                                r9700::k_r9700_moe_direct_w2_1exp<true><<<dim3((D + 47) / 48, B * 8), 64, 0, stream_>>>(
                                    d_exps, tk_i, tk_w,
                                    reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                    reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                    reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                    y_part, B, D, c_.inter);
                            } else {
                                r9700::k_r9700_moe_direct_w2_1exp<false><<<dim3((D + 47) / 48, B * 8), 64, 0, stream_>>>(
                                    d_exps, tk_i, tk_w,
                                    reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                    reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                    reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                    y_part, B, D, c_.inter);
                            }
                            if (all_distinct_slots && rec_slot < 0) {
                                const size_t vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(D) * sizeof(uint16_t);
                                r9700::k_r9700_moe_reduce8_sconv_add<true><<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                                    y_part, nullptr, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                                    reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                                    reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * vstride),
                                    cur, B, D);
                                fused_moe_post = true;
                            } else {
                                r9700::k_r9700_moe_reduce8_sconv_add<false><<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                                    y_part, moeout, nullptr, nullptr, nullptr, nullptr, B, D);
                            }
                            r9700_w2_fused_done = true;
                        } else if (all_distinct_slots && rec_slot < 0) {
                            const size_t vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(D) * sizeof(uint16_t);
                            if (use_256cta_w2) {
                                r9700::k_r9700_moe_direct_w2_fused_256cta<true><<<dim3(256, B), 256, 0, stream_>>>(
                                    d_exps, tk_i, tk_w,
                                    reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                    reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                    reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                    nullptr, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                                    reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                                    reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * vstride),
                                    cur, B, D, c_.inter);
                            } else if (use_128cta_w2) {
                                if (r9700_->cfg.mall_pin) {
                                    r9700::k_r9700_moe_direct_w2_fused_128cta<true, true><<<dim3(128, B), 256, 0, stream_>>>(
                                        d_exps, tk_i, tk_w,
                                        reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                        reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                        reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                        nullptr, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                                        reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                                        reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * vstride),
                                        cur, B, D, c_.inter);
                                } else {
                                    r9700::k_r9700_moe_direct_w2_fused_128cta<true, false><<<dim3(128, B), 256, 0, stream_>>>(
                                        d_exps, tk_i, tk_w,
                                        reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                        reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                        reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                        nullptr, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                                        reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                                        reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * vstride),
                                        cur, B, D, c_.inter);
                                }
                            } else if (r9700_->cfg.mall_pin) {
                                r9700::k_r9700_moe_direct_w2_fused<true, true><<<dim3((D + 7) / 8, B), 256, 0, stream_>>>(
                                    d_exps, tk_i, tk_w,
                                    reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                    reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                    reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                    nullptr, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                                    reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                                    reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * vstride),
                                    cur, B, D, c_.inter);
                            } else {
                                r9700::k_r9700_moe_direct_w2_fused<true, false><<<dim3((D + 7) / 8, B), 256, 0, stream_>>>(
                                    d_exps, tk_i, tk_w,
                                    reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                    reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                    reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                    nullptr, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                                    reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                                    reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * vstride),
                                    cur, B, D, c_.inter);
                            }
                            fused_moe_post = true;
                        } else if (use_128cta_w2) {
                            if (r9700_->cfg.mall_pin) {
                                r9700::k_r9700_moe_direct_w2_fused_128cta<false, true><<<dim3(128, B), 256, 0, stream_>>>(
                                    d_exps, tk_i, tk_w,
                                    reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                    reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                    reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                    moeout, nullptr, nullptr, nullptr, nullptr, B, D, c_.inter);
                            } else {
                                r9700::k_r9700_moe_direct_w2_fused_128cta<false, false><<<dim3(128, B), 256, 0, stream_>>>(
                                    d_exps, tk_i, tk_w,
                                    reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                    reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                    reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                    moeout, nullptr, nullptr, nullptr, nullptr, B, D, c_.inter);
                            }
                        } else if (r9700_->cfg.mall_pin) {
                            r9700::k_r9700_moe_direct_w2_fused<false, true><<<dim3((D + 7) / 8, B), 256, 0, stream_>>>(
                                d_exps, tk_i, tk_w,
                                reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                moeout, nullptr, nullptr, nullptr, nullptr, B, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_direct_w2_fused<false, false><<<dim3((D + 7) / 8, B), 256, 0, stream_>>>(
                                d_exps, tk_i, tk_w,
                                reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                moeout, nullptr, nullptr, nullptr, nullptr, B, D, c_.inter);
                        }
                        r9700_w2_fused_done = true;
                    } else {
                        r9700::k_r9700_moe_direct_w2_q8<<<dim3((D + 95) / 96, B * c_.top_k), 384, 0, stream_>>>(
                            d_exps, tk_i,
                            reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                            reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                            reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                            y_part, B, c_.top_k, D, c_.inter);
                    }
                } else {
                    pmark(6);
                    if (use_nt) {
                        r9700::k_r9700_moe_direct_w13_situ_nt<<<dim3((c_.inter + 3) / 4, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, mlpf16, reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                            B, c_.top_k, D, c_.inter, c_.situ_beta, c_.situ_lb);
                    } else {
                        k_moe_direct_w13_situ<<<dim3((c_.inter + 3) / 4, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, mlpf16, reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                            B, c_.top_k, D, c_.inter, c_.situ_beta, c_.situ_lb);
                    }
                    pmark(7);
                    if (use_nt) {
                        r9700::k_r9700_moe_direct_w2_par_nt<<<dim3((D + 7) / 8, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                            y_part, B, c_.top_k, D, c_.inter);
                    } else {
                        k_moe_direct_w2_par<<<dim3((D + 7) / 8, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                            y_part, B, c_.top_k, D, c_.inter);
                    }
                }
                if (!r9700_w2_fused_done) {
                    if (visit == 0) dbg_hash(202, y_part, B, c_.top_k * D);
                    if (all_distinct_slots && rec_slot < 0) {
                        const size_t vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(D) * sizeof(uint16_t);
                        if (r9700_v2() && !exact_rows_) {
                            r9700::k_r9700_moe_reduce_sconv_add<<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                                y_part, tk_w, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                                reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                                reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * vstride),
                                cur, B, c_.top_k, D);
                        } else {
                            k_moe_reduce_sconv_add<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                                y_part, tk_w, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                                reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr),
                                reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * vstride),
                                cur, B, c_.top_k, D);
                        }
                        fused_moe_post = true;
                    } else {
                        k_moe_direct_reduce<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                            y_part, tk_w, moeout, B, c_.top_k, D);
                    }
                }
            } else if (layer_all_gpu_[ip] && B >= blaslt_moe_min_b_ && blaslt_.ready() &&
                       d_exp_w13_f16_.dev_ptr != nullptr && d_exp_w2_f16_.dev_ptr != nullptr && !use_graph) {
                int32_t* d_off = reinterpret_cast<int32_t*>(sc_exp_off_.dev_ptr);
                int32_t* d_btk = reinterpret_cast<int32_t*>(sc_bucket_tok_.dev_ptr);
                int32_t* d_s2b = reinterpret_cast<int32_t*>(sc_slotk_bidx_.dev_ptr);
                half_t*  d_bx  = reinterpret_cast<half_t*>(sc_bucket_x_f16_.dev_ptr);
                float*   d_gu  = reinterpret_cast<float*>(sc_moe_gu_.dev_ptr);
                half_t*  d_act = reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr);
                float*   d_by  = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);

                k_moe_build_buckets<<<1, 128, 0, stream_>>>(tk_i, d_off, d_btk, d_s2b, B, c_.top_k);
                k_gather_rows_f16<<<(B * c_.top_k * D + 255) / 256, 256, 0, stream_>>>(
                    mlpin, d_btk, d_bx, B * c_.top_k, D);

                int32_t h_off[129];
                if (!hip_ok(hipMemcpyAsync(h_off, d_off, 129 * sizeof(int32_t), hipMemcpyDeviceToHost, stream_), "moe off D2H", err) ||
                    !hip_ok(hipStreamSynchronize(stream_), "moe off sync", err)) {
                    return false;
                }
                const auto& dir = adj_dir_;
                for (int eid = 0; eid < c_.n_experts; ++eid) {
                    const int beg = h_off[eid];
                    const int m_e = h_off[eid + 1] - beg;
                    if (m_e <= 0) continue;
                    if (beg < 0 || beg + m_e > B * c_.top_k || sc_moe_gu_cap_ <= 0) {
                        err = "[ink-hip] Fast Path A2 MoE bucket out of bounds (beg=" + std::to_string(beg) +
                              ", m_e=" + std::to_string(m_e) + ", pairs=" + std::to_string(B * c_.top_k) + ")";
                        return false;
                    }
                    const int dir_idx = model_->dir_index_of[ip * c_.n_experts + eid];
                    if (dir_idx < 0) continue;
                    const auto& ent = dir[dir_idx];
                    const uint8_t* body_dev = (halo_ && halo_->cfg.slab_arena && static_cast<size_t>(dir_idx) < halo_->slab_arena.h_dev_ptrs.size() &&
                                               halo_->slab_arena.h_dev_ptrs[dir_idx] != nullptr)
                                                  ? halo_->slab_arena.h_dev_ptrs[dir_idx]
                                                  : (expert_gpu_arena_.dev_ptr + expert_gpu_offset_[dir_idx]);
                    run_single_expert_blaslt(
                        body_dev, ent.gu_code_id, ent.dn_code_id, ent.dn_offset,
                        expert_sf4_outer_[dir_idx].first, expert_sf4_outer_[dir_idx].second,
                        d_bx + static_cast<size_t>(beg) * D,
                        d_gu, d_act, d_by + static_cast<size_t>(beg) * D,
                        m_e, sc_moe_gu_cap_, D, c_.inter);
                }

                k_moe_reduce_buckets<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                    d_by, d_s2b, tk_w, moeout, B, c_.top_k, D);
            } else if (layer_all_gpu_[ip]) {
                const GpuExpertDesc* d_exps = reinterpret_cast<const GpuExpertDesc*>(d_layer_exps_[ip].dev_ptr);
                int32_t* d_off = reinterpret_cast<int32_t*>(sc_exp_off_.dev_ptr);
                int32_t* d_cur = reinterpret_cast<int32_t*>(sc_exp_cur_.dev_ptr);
                int32_t* d_btk = reinterpret_cast<int32_t*>(sc_bucket_tok_.dev_ptr);
                int32_t* d_s2b = reinterpret_cast<int32_t*>(sc_slotk_bidx_.dev_ptr);
                half_t*  d_act = reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr);
                float*   d_by  = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);
                const int tot_pairs = B * c_.top_k;
                if (B >= 16) {
                    (void)hipMemsetAsync(d_off, 0, 129 * sizeof(int32_t), stream_);
                    const int cblks = std::min(64, (tot_pairs + 255) / 256);
                    k_moe_count_buckets<<<cblks, 256, 0, stream_>>>(tk_i, d_off, tot_pairs);
                    k_moe_prefix_buckets<<<1, 128, 0, stream_>>>(d_off, d_off, d_cur);
                    k_moe_scatter_buckets<<<(tot_pairs + 255) / 256, 256, 0, stream_>>>(tk_i, d_cur, d_btk, d_s2b, tot_pairs, c_.top_k);
                } else if (!r9700_defer_topk_hyb) {
                    k_moe_build_buckets<<<1, 128, 0, stream_>>>(tk_i, d_off, d_btk, d_s2b, B, c_.top_k);
                }
                const bool use_r9700_kcoal_moe = (r9700_v2() && r9700_->cfg.kcoal_moe && !exact_rows_ &&
                                                  B <= 256 && D == 2304 && c_.inter <= 1536 && (c_.inter & 31) == 0 &&
                                                  r9700_->d_moe_small_eids.dev_ptr != nullptr &&
                                                  (layer_gu_class_[ip] == 1 || layer_gu_class_[ip] == 2) &&
                                                  layer_dn_class_[ip] == layer_gu_class_[ip]);
                if (use_r9700_kcoal_moe) {
                    int32_t* small_eids = reinterpret_cast<int32_t*>(r9700_->d_moe_small_eids.dev_ptr);
                    r9700::MoeTile16* tiles = reinterpret_cast<r9700::MoeTile16*>(r9700_->d_moe_tiles.dev_ptr);
                    int32_t* meta = reinterpret_cast<int32_t*>(r9700_->d_moe_meta.dev_ptr);
                    int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                    float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                    float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                    int8_t* aq = reinterpret_cast<int8_t*>(sc_act_q8_.dev_ptr);
                    float*  ad = reinterpret_cast<float*>(sc_act_d_.dev_ptr);
                    const bool is_sf4 = (layer_gu_class_[ip] == 1);
                    if (is_sf4) {
                        if (!r9700_mlpin_q8_done) {
                            r9700::k_r9700_quant_act_q8_pin<<<dim3(((D >> 5) + 7) / 8, B, 1), 256, 0, stream_>>>(
                                mlpin, nullptr, nullptr, xq, xs, xp, B, D, 2027);
                        }
                    } else if (!fused_router_f16) {
                        k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                    }
                    const int max_small = std::min(c_.n_experts, B * c_.top_k);
                    const dim3 g_k13((c_.inter + 15) / 16, max_small);
                    const dim3 g_k2((D + 63) / 64, max_small);
                    uint8_t* xf = reinterpret_cast<uint8_t*>(sc_x_q8_.dev_ptr);
                    float*   xd = reinterpret_cast<float*>(sc_x_d_.dev_ptr);
                    if (B <= 4) {
                        if (r9700_defer_topk_hyb) {
                            r9700::k_r9700_router_topk8_buckets_hybrid<4><<<1, 256, 0, stream_>>>(
                                rlog, f32_ptr(p + ".mlp.gate.bias"), tk_i, tk_w, d_off, d_btk, d_s2b, small_eids, tiles, meta, B, c_.route_scale, 4096);
                        } else {
                            r9700::k_r9700_moe_build_hybrid_queues<4><<<1, 128, 0, stream_>>>(d_off, small_eids, tiles, meta, 4096);
                        }
                        pmark(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_active_w13_kcoal<1, 4><<<g_k13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, small_eids, meta, xq, xs, xp, nullptr, aq, ad, nullptr, D, c_.inter, 2027, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_active_w13_kcoal<2, 4><<<g_k13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, small_eids, meta, nullptr, nullptr, nullptr, mlpf16, nullptr, nullptr, d_act, D, c_.inter, -1, c_.situ_beta, c_.situ_lb);
                        }
                        pmark(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_active_w2_kcoal<1, 4><<<g_k2, 256, 0, stream_>>>(
                                d_exps, d_off, small_eids, meta, aq, ad, nullptr, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_active_w2_kcoal<2, 4><<<g_k2, 256, 0, stream_>>>(
                                d_exps, d_off, small_eids, meta, nullptr, nullptr, d_act, d_by, D, c_.inter);
                        }
                    } else {
                        if (r9700_defer_topk_hyb) {
                            r9700::k_r9700_router_topk8_buckets_hybrid<8><<<1, 256, 0, stream_>>>(
                                rlog, f32_ptr(p + ".mlp.gate.bias"), tk_i, tk_w, d_off, d_btk, d_s2b, small_eids, tiles, meta, B, c_.route_scale, 4096);
                        } else {
                            r9700::k_r9700_moe_build_hybrid_queues<8><<<1, 128, 0, stream_>>>(d_off, small_eids, tiles, meta, 4096);
                        }
                        if (B > 8) {
                            r9700::k_r9700_quant_f32_to_fp8_32<<<(B * (D >> 5) + 31) / 32, 256, 0, stream_>>>(mlpin, xf, xd, B * (D >> 5));
                        }
                        pmark(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_active_w13_kcoal<1, 8><<<g_k13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, small_eids, meta, xq, xs, xp, nullptr, aq, ad, nullptr, D, c_.inter, 2027, c_.situ_beta, c_.situ_lb);
                            if (B > 8) {
                                r9700::k_r9700_moe_w13_situ_fp8_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                    d_exps, d_off, d_btk, tiles, meta, xf, xd, reinterpret_cast<uint8_t*>(aq), ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            }
                        } else {
                            r9700::k_r9700_moe_active_w13_kcoal<2, 8><<<g_k13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, small_eids, meta, nullptr, nullptr, nullptr, mlpf16, nullptr, nullptr, d_act, D, c_.inter, -1, c_.situ_beta, c_.situ_lb);
                            if (B > 8) {
                                r9700::k_r9700_moe_w13_situ_fp8_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                    d_exps, d_off, d_btk, tiles, meta, xf, xd, reinterpret_cast<uint8_t*>(aq), ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            }
                        }
                        pmark(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_active_w2_kcoal<1, 8><<<g_k2, 256, 0, stream_>>>(
                                d_exps, d_off, small_eids, meta, aq, ad, nullptr, d_by, D, c_.inter);
                            if (B > 8) {
                                r9700::k_r9700_moe_w2_fp8_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                    d_exps, d_off, tiles, meta, reinterpret_cast<const uint8_t*>(aq), ad, d_by, D, c_.inter);
                            }
                        } else {
                            r9700::k_r9700_moe_active_w2_kcoal<2, 8><<<g_k2, 256, 0, stream_>>>(
                                d_exps, d_off, small_eids, meta, nullptr, nullptr, d_act, d_by, D, c_.inter);
                            if (B > 8) {
                                r9700::k_r9700_moe_w2_fp8_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                    d_exps, d_off, tiles, meta, reinterpret_cast<const uint8_t*>(aq), ad, d_by, D, c_.inter);
                            }
                        }
                    }
                } else if (r9700_ && !r9700_v2() && r9700_->cfg.fp8_moe && r9700_fp8_now_ && (B > 16 || r9700_->cfg.fp8_decode) && !r9700_fp8_keeps_layer(ip) && !exact_rows_ &&
                    (layer_gu_class_[ip] == 1 || layer_gu_class_[ip] == 2) &&
                    layer_dn_class_[ip] == layer_gu_class_[ip]) {
                    // The 0.2.23 default (no fast kernel set): the FP8 MoE with the activation scaled once per row, byte for byte as 0.2.23 ran it
                    uint8_t* xf = reinterpret_cast<uint8_t*>(sc_x_q8_.dev_ptr);
                    float*   xd = reinterpret_cast<float*>(sc_x_d_.dev_ptr);
                    uint8_t* af = reinterpret_cast<uint8_t*>(sc_act_q8_.dev_ptr);
                    float*   ad = reinterpret_cast<float*>(sc_act_d_.dev_ptr);
                    const bool is_sf4 = (layer_gu_class_[ip] == 1);
                    r9700::k_r9700_quant_f32_to_fp8_row<<<B, 256, 0, stream_>>>(mlpin, xf, xd, B, D);
                    r9700::MoeTile16* tiles = reinterpret_cast<r9700::MoeTile16*>(r9700_->d_moe_tiles.dev_ptr);
                    int32_t* meta = reinterpret_cast<int32_t*>(r9700_->d_moe_meta.dev_ptr);
                    if (B >= 1024) {
                        r9700::k_r9700_moe_build_tiles<128><<<1, 128, 0, stream_>>>(d_off, tiles, meta, 4096);
                        pmark(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w13_situ_fp8_persist_row<1, 128><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_w13_situ_fp8_persist_row<2, 128><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pmark(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w2_fp8_persist<1, 128><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_w2_fp8_persist<2, 128><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        }
                    } else if (B >= 128) {
                        r9700::k_r9700_moe_build_tiles<64><<<1, 128, 0, stream_>>>(d_off, tiles, meta, 4096);
                        pmark(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w13_situ_fp8_persist_row<1, 64><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_w13_situ_fp8_persist_row<2, 64><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pmark(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w2_fp8_persist<1, 64><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_w2_fp8_persist<2, 64><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        }
                    } else if (B <= 16 && !r9700_->cfg.tree_fp8_moe) {
                        k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                        r9700::k_r9700_moe_build_tiles<16><<<1, 128, 0, stream_>>>(d_off, tiles, meta, 4096);
                        pmark(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w13_situ_f16_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_w13_situ_f16_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pmark(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w2_f16_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, d_act, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_w2_f16_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, d_act, d_by, D, c_.inter);
                        }
                    } else {
                        r9700::k_r9700_moe_build_tiles<16><<<1, 128, 0, stream_>>>(d_off, tiles, meta, 4096);
                        pmark(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w13_situ_fp8_bm16_persist_row<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_w13_situ_fp8_bm16_persist_row<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pmark(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w2_fp8_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_w2_fp8_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        }
                    }
                } else if (r9700_v2() && r9700_->cfg.fp8_moe && r9700_fp8_now_ && (B > 16 || r9700_->cfg.fp8_decode) && !r9700_fp8_keeps_layer(ip) && !exact_rows_ &&
                    (layer_gu_class_[ip] == 1 || layer_gu_class_[ip] == 2) &&
                    layer_dn_class_[ip] == layer_gu_class_[ip]) {
                    // R9700 Native Zero-Spill Persistent FP8 WMMA MoE (per-32 X_d32 scale -> zero outlier crush!)
                    uint8_t* xf = reinterpret_cast<uint8_t*>(sc_x_q8_.dev_ptr);
                    float*   xd = reinterpret_cast<float*>(sc_x_d_.dev_ptr);
                    uint8_t* af = reinterpret_cast<uint8_t*>(sc_act_q8_.dev_ptr);
                    float*   ad = reinterpret_cast<float*>(sc_act_d_.dev_ptr);
                    const bool is_sf4 = (layer_gu_class_[ip] == 1);
                    r9700::k_r9700_quant_f32_to_fp8_32<<<(B * (D >> 5) + 31) / 32, 256, 0, stream_>>>(mlpin, xf, xd, B * (D >> 5));
                    r9700::MoeTile16* tiles = reinterpret_cast<r9700::MoeTile16*>(r9700_->d_moe_tiles.dev_ptr);
                    int32_t* meta = reinterpret_cast<int32_t*>(r9700_->d_moe_meta.dev_ptr);
                    if (B >= 2048) {
                        r9700::k_r9700_moe_build_tiles<128><<<1, 128, 0, stream_>>>(d_off, tiles, meta, 4096);
                        pmark(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w13_situ_fp8_persist<1, 128><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_w13_situ_fp8_persist<2, 128><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pmark(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w2_fp8_persist<1, 128><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_w2_fp8_persist<2, 128><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        }
                    } else if (B >= 512) {
                        r9700::k_r9700_moe_build_tiles<64><<<1, 128, 0, stream_>>>(d_off, tiles, meta, 4096);
                        pmark(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w13_situ_fp8_persist<1, 64><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_w13_situ_fp8_persist<2, 64><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pmark(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w2_fp8_persist<1, 64><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_w2_fp8_persist<2, 64><<<128, 256, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        }
                    } else if (B <= 16 && !r9700_->cfg.tree_fp8_moe) {
                        k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                        r9700::k_r9700_moe_build_tiles<16><<<1, 128, 0, stream_>>>(d_off, tiles, meta, 4096);
                        pmark(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w13_situ_f16_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_w13_situ_f16_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pmark(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w2_f16_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, d_act, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_w2_f16_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, d_act, d_by, D, c_.inter);
                        }
                    } else {
                        r9700::k_r9700_moe_build_tiles<16><<<1, 128, 0, stream_>>>(d_off, tiles, meta, 4096);
                        pmark(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w13_situ_fp8_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_w13_situ_fp8_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pmark(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w2_fp8_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_w2_fp8_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        }
                    }
                } else if (mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
                    const bool use_halo_i8_64 = (halo_ && halo_->cfg.pf_i8_64 && !halo_->cfg.exact_mode && B >= 256 &&
                                                 layer_gu_class_[ip] == 1 && layer_dn_class_[ip] == 1 &&
                                                 (D & 63) == 0 && (c_.inter & 63) == 0);
                    const bool use_halo_iu4 = (halo_ && halo_->cfg.pf_iu4 && !halo_->cfg.exact_mode && B >= 256 &&
                                               layer_gu_class_[ip] == 1 && layer_dn_class_[ip] == 1 &&
                                               (D & 63) == 0 && (c_.inter & 63) == 0 && halo_->iu4_scratch_B >= B);
                    const bool use_halo_sk_iu4 = (halo_ && halo_->cfg.pf_iu4 && !halo_->cfg.exact_mode && B >= 256 &&
                                                  layer_gu_sk23_[ip] && layer_dn_sk23_[ip] &&
                                                  (D & 63) == 0 && (c_.inter & 63) == 0 && halo_->iu4_scratch_B >= B);
                    if (use_halo_iu4) {
                        const int m_tiles_128 = (B >= 1024) ? 8 : 4;
                        const dim3 g13((2 * c_.inter + 127) / 128, c_.n_experts, m_tiles_128);
                        const dim3 g2((D + 127) / 128, c_.n_experts, m_tiles_128);
                        uint2* xq4 = reinterpret_cast<uint2*>(halo_->d_iu4_x_q4.dev_ptr);
                        float* xd16 = reinterpret_cast<float*>(halo_->d_iu4_x_d16.dev_ptr);
                        uint2* aq4 = reinterpret_cast<uint2*>(halo_->d_iu4_a_q4.dev_ptr);
                        float* ad16 = reinterpret_cast<float*>(halo_->d_iu4_a_d16.dev_ptr);
                        pmark(6);
                        k_halo_quant_act_iu4_row<float><<<B, 256, 0, stream_>>>(
                            mlpin, nullptr, xq4, xd16, B, D);
                        k_halo_moe_w13_situ_wmma_iu4_128<<<g13, 256, 0, stream_>>>(
                            d_exps, d_off, d_btk, xq4, xd16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        pmark(7);
                        k_halo_quant_act_iu4_row<half_t><<<tot_pairs, 256, 0, stream_>>>(
                            d_act, nullptr, aq4, ad16, tot_pairs, c_.inter);
                        k_halo_moe_w2_wmma_iu4_128<<<g2, 256, 0, stream_>>>(
                            d_exps, d_off, aq4, ad16, d_by, D, c_.inter);
                    } else if (use_halo_sk_iu4) {
                        const int m_tiles_128 = (B >= 1024) ? 8 : 4;
                        const dim3 g13((2 * c_.inter + 127) / 128, c_.n_experts, m_tiles_128);
                        const dim3 g2((D + 127) / 128, c_.n_experts, m_tiles_128);
                        uint2* xq4 = reinterpret_cast<uint2*>(halo_->d_iu4_x_q4.dev_ptr);
                        float* xd64 = reinterpret_cast<float*>(halo_->d_iu4_x_d16.dev_ptr);
                        uint2* aq4 = reinterpret_cast<uint2*>(halo_->d_iu4_a_q4.dev_ptr);
                        float* ad64 = reinterpret_cast<float*>(halo_->d_iu4_a_d16.dev_ptr);
                        pmark(6);
                        const int nb64_x = B * (D >> 6);
                        k_halo_quant_act_iu4_64<float><<<(nb64_x + 15) / 16, 256, 0, stream_>>>(mlpin, xq4, xd64, nb64_x);
                        k_halo_moe_w13_situ_wmma_sk_iu4_128<<<g13, 256, 0, stream_>>>(
                            d_exps, d_off, d_btk, xq4, xd64, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        pmark(7);
                        const int nb64_a = tot_pairs * (c_.inter >> 6);
                        k_halo_quant_act_iu4_64<half_t><<<(nb64_a + 15) / 16, 256, 0, stream_>>>(d_act, aq4, ad64, nb64_a);
                        k_halo_moe_w2_wmma_sk_iu4_128<<<g2, 256, 0, stream_>>>(
                            d_exps, d_off, aq4, ad64, d_by, D, c_.inter);
                    } else if (use_halo_i8_64) {
                        const int m_tiles_128 = (B >= 1024) ? 8 : 4;
                        const dim3 g13((2 * c_.inter + 127) / 128, c_.n_experts, m_tiles_128);
                        const dim3 g2((D + 127) / 128, c_.n_experts, m_tiles_128);
                        int8_t* xq = reinterpret_cast<int8_t*>(sc_x_q8_.dev_ptr);
                        float*  xd = reinterpret_cast<float*>(sc_x_d_.dev_ptr);
                        int8_t* aq = reinterpret_cast<int8_t*>(sc_act_q8_.dev_ptr);
                        float*  ad = reinterpret_cast<float*>(sc_act_d_.dev_ptr);
                        pmark(6);
                        const int nb64_x = B * (D >> 6);
                        k_quant_f32_to_q8_64<<<(nb64_x + 15) / 16, 256, 0, stream_>>>(mlpin, xq, xd, nb64_x);
                        k_halo_moe_w13_situ_wmma_i8_64<<<g13, 256, 0, stream_>>>(
                            d_exps, d_off, d_btk, xq, xd, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        pmark(7);
                        const int nb64_a = tot_pairs * (c_.inter >> 6);
                        k_quant_f16_to_q8_64<<<(nb64_a + 15) / 16, 256, 0, stream_>>>(d_act, aq, ad, nb64_a);
                        k_halo_moe_w2_wmma_i8_64<<<g2, 256, 0, stream_>>>(
                            d_exps, d_off, aq, ad, d_by, D, c_.inter);
                    } else if (B >= 64) {
                        // Wave-5 BM=128, BN=128 Grouped-MoE with m_tiles=8 hot-expert fan-out!
                        // Cold/avg experts (m_e <= 128) exit z>=1 on instruction #1 -> 1.0x W reads;
                        // Hot Zipfian experts (m_e=500..1000) fan out across 8 parallel CTAs sharing W in L2/MALL (ZERO tail stragglers!)
                        const int m_tiles_128 = (B >= 1024) ? 8 : ((B >= 256) ? 4 : 2);
                        const dim3 g13((2 * c_.inter + 127) / 128, c_.n_experts, m_tiles_128);
                        const dim3 g2((D + 127) / 128, c_.n_experts, m_tiles_128);
                        int8_t* xq = reinterpret_cast<int8_t*>(sc_x_q8_.dev_ptr);
                        float*  xd = reinterpret_cast<float*>(sc_x_d_.dev_ptr);
                        int8_t* aq = reinterpret_cast<int8_t*>(sc_act_q8_.dev_ptr);
                        float*  ad = reinterpret_cast<float*>(sc_act_d_.dev_ptr);

                        const bool use_i8_sk = use_i8_moe_wmma_ ||
                            (halo_ && !halo_->cfg.exact_mode && mem_info_.gen == AmdGen::Rdna35 && !std::getenv("STRATA_HIP_MOE_I8"));
                        const bool halo_gguf_i8 = (halo_ && !halo_->cfg.exact_mode && !exact_rows_ &&
                                                   mem_info_.gen == AmdGen::Rdna35 && (D & 63) == 0 && (c_.inter & 63) == 0);
                        const uint32_t gu_gt = layer_gu_gguf_type_[ip];
                        const uint32_t dn_gt = layer_dn_gguf_type_[ip];
                        auto dispatch_gguf_w13 = [&](uint32_t gt) {
                            auto run = [&](auto gt_tag) {
                                constexpr uint32_t kGt = decltype(gt_tag)::value;
                                if constexpr (kGt == 17u || kGt == 22u) {
                                    const int nb16 = B * (D >> 4);
                                    k_quant_f32_to_q8_16<<<(nb16 + 63) / 64, 256, 0, stream_>>>(mlpin, xq, xd, nb16);
                                } else {
                                    const int nb32 = B * (D >> 5);
                                    k_quant_f32_to_q8_32<<<(nb32 + 31) / 32, 256, 0, stream_>>>(mlpin, xq, xd, nb32);
                                }
                                k_halo_moe_w13_situ_wmma_gguf_i8_128<kGt><<<g13, 256, 0, stream_>>>(
                                    d_exps, d_off, d_btk, xq, xd, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            };
                            switch (gt) {
                                case 16u: run(std::integral_constant<uint32_t, 16u>{}); break;
                                case 17u: run(std::integral_constant<uint32_t, 17u>{}); break;
                                case 18u: run(std::integral_constant<uint32_t, 18u>{}); break;
                                case 19u: run(std::integral_constant<uint32_t, 19u>{}); break;
                                case 20u: run(std::integral_constant<uint32_t, 20u>{}); break;
                                case 21u: run(std::integral_constant<uint32_t, 21u>{}); break;
                                case 22u: run(std::integral_constant<uint32_t, 22u>{}); break;
                                case 42u: run(std::integral_constant<uint32_t, 42u>{}); break;
                                default: break;
                            }
                        };
                        auto dispatch_gguf_w2 = [&](uint32_t gt) {
                            auto run = [&](auto gt_tag) {
                                constexpr uint32_t kGt = decltype(gt_tag)::value;
                                if constexpr (kGt == 17u || kGt == 22u) {
                                    const int nb16 = tot_pairs * (c_.inter >> 4);
                                    k_quant_f16_to_q8_16<<<(nb16 + 63) / 64, 256, 0, stream_>>>(d_act, aq, ad, nb16);
                                } else {
                                    const int nb32 = tot_pairs * (c_.inter >> 5);
                                    k_quant_f16_to_q8_32<<<(nb32 + 31) / 32, 256, 0, stream_>>>(d_act, aq, ad, nb32);
                                }
                                k_halo_moe_w2_wmma_gguf_i8_128<kGt><<<g2, 256, 0, stream_>>>(
                                    d_exps, d_off, aq, ad, d_by, D, c_.inter);
                            };
                            switch (gt) {
                                case 16u: run(std::integral_constant<uint32_t, 16u>{}); break;
                                case 17u: run(std::integral_constant<uint32_t, 17u>{}); break;
                                case 18u: run(std::integral_constant<uint32_t, 18u>{}); break;
                                case 19u: run(std::integral_constant<uint32_t, 19u>{}); break;
                                case 20u: run(std::integral_constant<uint32_t, 20u>{}); break;
                                case 21u: run(std::integral_constant<uint32_t, 21u>{}); break;
                                case 22u: run(std::integral_constant<uint32_t, 22u>{}); break;
                                case 42u: run(std::integral_constant<uint32_t, 42u>{}); break;
                                default: break;
                            }
                        };
                        pmark(6);
                        if (halo_gguf_i8 && gguf_type_is_rco_i8(gu_gt)) {
                            dispatch_gguf_w13(gu_gt);
                        } else if (use_i8_sk && layer_gu_class_[ip] == 0) {
                            const int nb64 = B * (D >> 6);
                            k_quant_f32_to_q8_64<<<(nb64 + 15) / 16, 256, 0, stream_>>>(mlpin, xq, xd, nb64);
                            k_moe_grouped_w13_situ_wmma_sk_i8_128<<<g13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, xq, xd, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else if (use_i8_moe_wmma_ && layer_gu_class_[ip] == 1) {
                            const int nb16 = B * (D >> 4);
                            k_quant_f32_to_q8_16<<<(nb16 + 63) / 64, 256, 0, stream_>>>(mlpin, xq, xd, nb16);
                            if (topup_moe_on(B)) {   // same arithmetic, 8 waves across the columns
                                const dim3 g13t((2 * c_.inter + 127) / 128, c_.n_experts, moe_topup_ztiles(B));
                                k_moe_grouped_w13_situ_wmma_sf4_i8_n8<<<g13t, 256, 0, stream_>>>(
                                    d_exps, d_off, d_btk, xq, xd, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            } else {
                            k_moe_grouped_w13_situ_wmma_sf4_i8_128<<<g13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, xq, xd, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            }
                        } else {
                            k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                            if (layer_gu_class_[ip] == 0) {
                                k_moe_grouped_w13_situ_wmma_128_spec<0><<<g13, 256, 0, stream_>>>(
                                    d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            } else if (layer_gu_class_[ip] == 1) {
                                k_moe_grouped_w13_situ_wmma_128_spec<1><<<g13, 256, 0, stream_>>>(
                                    d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            } else if (layer_gu_class_[ip] == 2) {
                                k_moe_grouped_w13_situ_wmma_128_spec<2><<<g13, 256, 0, stream_>>>(
                                    d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            } else {
                                k_moe_grouped_w13_situ_wmma_128<<<g13, 256, 0, stream_>>>(
                                    d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            }
                        }
                        pmark(7);
                        if (halo_gguf_i8 && gguf_type_is_rco_i8(dn_gt)) {
                            dispatch_gguf_w2(dn_gt);
                        } else if (use_i8_sk && layer_dn_class_[ip] == 0) {
                            const int nb64 = tot_pairs * (c_.inter >> 6);
                            k_quant_f16_to_q8_64<<<(nb64 + 15) / 16, 256, 0, stream_>>>(d_act, aq, ad, nb64);
                            k_moe_grouped_w2_wmma_sk_i8_128<<<g2, 256, 0, stream_>>>(
                                d_exps, d_off, aq, ad, d_by, D, c_.inter);
                        } else if (use_i8_moe_wmma_ && layer_dn_class_[ip] == 1) {
                            const int nb16 = tot_pairs * (c_.inter >> 4);
                            k_quant_f16_to_q8_16<<<(nb16 + 63) / 64, 256, 0, stream_>>>(d_act, aq, ad, nb16);
                            if (topup_moe_on(B)) {
                                const dim3 g2t((D + 127) / 128, c_.n_experts, moe_topup_ztiles(B));
                                k_moe_grouped_w2_wmma_sf4_i8_n8<<<g2t, 256, 0, stream_>>>(
                                    d_exps, d_off, aq, ad, d_by, D, c_.inter);
                            } else {
                            k_moe_grouped_w2_wmma_sf4_i8_128<<<g2, 256, 0, stream_>>>(
                                d_exps, d_off, aq, ad, d_by, D, c_.inter);
                            }
                        } else {
                            if (layer_dn_class_[ip] == 0) {
                                k_moe_grouped_w2_wmma_128_spec<0><<<g2, 256, 0, stream_>>>(
                                    d_exps, d_off, d_act, d_by, D, c_.inter);
                            } else if (layer_dn_class_[ip] == 1) {
                                k_moe_grouped_w2_wmma_128_spec<1><<<g2, 256, 0, stream_>>>(
                                    d_exps, d_off, d_act, d_by, D, c_.inter);
                            } else if (layer_dn_class_[ip] == 2) {
                                k_moe_grouped_w2_wmma_128_spec<2><<<g2, 256, 0, stream_>>>(
                                    d_exps, d_off, d_act, d_by, D, c_.inter);
                            } else {
                                k_moe_grouped_w2_wmma_128<<<g2, 256, 0, stream_>>>(
                                    d_exps, d_off, d_act, d_by, D, c_.inter);
                            }
                        }
                    } else {
                        k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                        const dim3 g13((2 * c_.inter + 127) / 128, c_.n_experts, 1);
                        const dim3 g2((D + 127) / 128, c_.n_experts, 1);
                        const bool use_halo_small_w13 = (halo_ && !halo_->cfg.exact_mode && !exact_rows_ &&
                                                         B <= 8 && D <= 2304 && (D & 7) == 0 && layer_gu_class_[ip] == 0);
                        const bool use_halo_small_w2 = (halo_ && !halo_->cfg.exact_mode && !exact_rows_ &&
                                                        B <= 8 && c_.inter <= 1152 && (c_.inter & 7) == 0 && layer_dn_class_[ip] == 0);
                        // Use exact FP16 WMMA for B < 64 (0.09 ms faster at B=8 AND bit-consistent with B=1 decode!)
                        const bool small_i8 = false;
                        pmark(6);
                        if (use_halo_small_w13) {
                            k_halo_moe_grouped_w13_situ_small<<<dim3((c_.inter + 3) / 4, c_.n_experts), 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else if (small_i8 && layer_gu_class_[ip] == 0) {
                            k_moe_grouped_w13_situ_wmma_sk_i8<<<g13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else if (small_i8 && layer_gu_class_[ip] == 1) {
                            k_moe_grouped_w13_situ_wmma_sf4_i8<<<g13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            k_moe_grouped_w13_situ_wmma<<<g13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pmark(7);
                        if (use_halo_small_w2) {
                            k_halo_moe_grouped_w2_small<<<dim3((D + 7) / 8, c_.n_experts), 256, 0, stream_>>>(
                                d_exps, d_off, d_act, d_by, D, c_.inter);
                        } else if (small_i8 && layer_dn_class_[ip] == 0) {
                            k_moe_grouped_w2_wmma_sk_i8<<<g2, 256, 0, stream_>>>(
                                d_exps, d_off, d_act, d_by, D, c_.inter);
                        } else if (small_i8 && layer_dn_class_[ip] == 1) {
                            k_moe_grouped_w2_wmma_sf4_i8<<<g2, 256, 0, stream_>>>(
                                d_exps, d_off, d_act, d_by, D, c_.inter);
                        } else {
                            k_moe_grouped_w2_wmma<<<g2, 256, 0, stream_>>>(
                                d_exps, d_off, d_act, d_by, D, c_.inter);
                        }
                    }
                } else {
                    k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                    launch_moe_w13_rdna2(d_exps, d_off, d_btk, mlpf16, d_act, B, D, c_.inter, c_.n_experts, c_.situ_beta, c_.situ_lb, stream_);
                    launch_moe_w2_rdna2(d_exps, d_off, d_act, d_by, B, D, c_.inter, c_.n_experts, stream_);
                }

                k_moe_reduce_buckets<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                    d_by, d_s2b, tk_w, moeout, B, c_.top_k, D);
            } else if (hybrid_.active() && B <= 16) {
                // Fast Path B1: Strata Predictive CPU/RAM Hybrid Decode!
                // Coherent Host Doorbell + Spin-Wait AVX-512/AVX2 CPU Worker Pool overlapped with GPU VRAM + Elastic Cache + 3x-Loop Predictive Async DMA Prefetch!
                const double hp_t0 = hyb_prof_.on ? HybProf::now() : 0.0;
                if (!hybrid_.ensure_doorbell_cap(B, D, c_.top_k)) {
                    err = "hybrid doorbell resize failed";
                    return false;
                }
                if (!hip_ok(hipMemcpyAsync(hybrid_.h_ids(), tk_i, static_cast<size_t>(B) * c_.top_k * 4, hipMemcpyDeviceToHost, stream_), "hyb ids D2H", err) ||
                    !hip_ok(hipMemcpyAsync(hybrid_.h_ws(),  tk_w, static_cast<size_t>(B) * c_.top_k * 4, hipMemcpyDeviceToHost, stream_), "hyb ws D2H", err) ||
                    !hip_ok(hipMemcpyAsync(hybrid_.h_x(),   mlpin, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToHost, stream_), "hyb x D2H", err) ||
                    !hip_ok(hipStreamSynchronize(stream_), "hyb route sync", err)) {
                    return false;
                }
                const double hp_t1 = hyb_prof_.on ? HybProf::now() : 0.0;
                const auto& dir = adj_dir_;
                const bool is_core_repeat_candidate = (ip >= c_.core_start && ip < c_.core_end && visit < (c_.core_start + 2 * (c_.core_end - c_.core_start)));

                std::vector<GpuExpertDesc> step_exps = h_layer_exps_[ip];
                bool any_gpu_exp = false;
                bool any_cache_patch = false;
                std::vector<HybridCpuExpertPool::CpuJob> cpu_jobs;
                std::vector<HybridCpuExpertPool::CpuJob> mx8_stream_jobs;
                std::vector<std::vector<uint8_t>> disk_fallback_bufs;

                int eid_to_job[128];
                int eid_to_mx8[128];
                std::memset(eid_to_job, -1, sizeof(eid_to_job));
                std::memset(eid_to_mx8, -1, sizeof(eid_to_mx8));
                const int32_t* h_ids = hybrid_.h_ids();
                const float*   h_ws  = hybrid_.h_ws();

                for (int b = 0; b < B; ++b) {
                    for (int k = 0; k < c_.top_k; ++k) {
                        const int eid = h_ids[b * c_.top_k + k];
                        const float rw = h_ws[b * c_.top_k + k];
                        const int dir_idx = model_->dir_index_of[ip * c_.n_experts + eid];
                        if (dir_idx < 0) continue;
                        if (ep2_active_ && peer_expert_gpu_offset_[dir_idx] != static_cast<size_t>(-1)) continue;  // handled by GPU 1!
                        if (step_exps[eid].body != nullptr) {
                            any_gpu_exp = true;
                            continue;
                        }
                        // Probe elastic VRAM cache ring first (zero stall!)
                        const uint8_t* cached_dev = hybrid_.probe_ready(dir_idx);
                        if (cached_dev != nullptr) {
                            step_exps[eid].body = cached_dev;
                            step_exps[eid].dn_offset = dir[dir_idx].dn_offset;
                            step_exps[eid].gu_code = dir[dir_idx].gu_code_id;
                            step_exps[eid].dn_code = dir[dir_idx].dn_code_id;
                            any_gpu_exp = true;
                            any_cache_patch = true;
                            continue;
                        }
                        // MX8 RAM experts stream to GPU via double-buffered PCIe DMA (15x faster than scalar CPU MX8!)
                        if (dir[dir_idx].gu_code_id == CODE_MX8 || dir[dir_idx].dn_code_id == CODE_MX8) {
                            int mi = eid_to_mx8[eid];
                            if (mi < 0) {
                                const uint8_t* host_body = nullptr;
                                if (!expert_ram_bodies_[dir_idx].empty()) {
                                    host_body = expert_ram_bodies_[dir_idx].data();
                                    hybrid_.prefetch_async(dir_idx, host_body, dir[dir_idx].body_bytes, false);
                                } else if (cold_store_.is_open()) {
                                    int cslot = -1;
                                    const uint8_t* cp = cold_store_.demand_wait(dir_idx, ip, cold_gen_, cslot);
                                    if (!cp) { err = "hip cold_store mx8 read failed"; return false; }
                                    disk_fallback_bufs.emplace_back(cp, cp + dir[dir_idx].body_bytes);
                                    cold_store_.unpin_slot(cslot);
                                    host_body = disk_fallback_bufs.back().data();
                                } else {
                                    disk_fallback_bufs.emplace_back();
                                    uint32_t tmp_dn = 0; uint8_t tmp_gu = 0, tmp_dnc = 0;
                                    if (!read_expert_for_hip(dir_idx, disk_fallback_bufs.back(), tmp_dn, tmp_gu, tmp_dnc, err)) return false;
                                    host_body = disk_fallback_bufs.back().data();
                                }
                                mi = static_cast<int>(mx8_stream_jobs.size());
                                eid_to_mx8[eid] = mi;
                                HybridCpuExpertPool::CpuJob job;
                                job.dir_idx = dir_idx;
                                job.body = host_body;
                                job.gu_code = dir[dir_idx].gu_code_id;
                                job.dn_code = dir[dir_idx].dn_code_id;
                                job.dn_offset = dir[dir_idx].dn_offset;
                                mx8_stream_jobs.push_back(std::move(job));
                            }
                            mx8_stream_jobs[mi].tok_idx.push_back(b);
                            mx8_stream_jobs[mi].tok_w.push_back(rw);
                            continue;
                        }
                        // S_K / SF4 RAM expert -> dispatch to CPU AVX-512/AVX2 pool + trigger predictive async DMA prefetch!
                        int ji = eid_to_job[eid];
                        if (ji < 0) {
                            const uint8_t* host_body = nullptr;
                            if (!expert_ram_bodies_[dir_idx].empty()) {
                                host_body = expert_ram_bodies_[dir_idx].data();
                                hybrid_.prefetch_async(dir_idx, host_body, dir[dir_idx].body_bytes, is_core_repeat_candidate);
                            } else if (cold_store_.is_open()) {
                                int cslot = -1;
                                const uint8_t* cp = cold_store_.demand_wait(dir_idx, ip, cold_gen_, cslot);
                                if (!cp) { err = "hip cold_store cpu read failed"; return false; }
                                disk_fallback_bufs.emplace_back(cp, cp + dir[dir_idx].body_bytes);
                                cold_store_.unpin_slot(cslot);
                                host_body = disk_fallback_bufs.back().data();
                            } else {
                                disk_fallback_bufs.emplace_back();
                                uint32_t tmp_dn = 0; uint8_t tmp_gu = 0, tmp_dnc = 0;
                                if (!read_expert_for_hip(dir_idx, disk_fallback_bufs.back(), tmp_dn, tmp_gu, tmp_dnc, err)) return false;
                                host_body = disk_fallback_bufs.back().data();
                            }
                            ji = static_cast<int>(cpu_jobs.size());
                            eid_to_job[eid] = ji;
                            HybridCpuExpertPool::CpuJob job;
                            job.dir_idx = dir_idx;
                            job.body = host_body;
                            job.gu_code = dir[dir_idx].gu_code_id;
                            job.dn_code = dir[dir_idx].dn_code_id;
                            job.dn_offset = dir[dir_idx].dn_offset;
                            cpu_jobs.push_back(std::move(job));
                        }
                        cpu_jobs[ji].tok_idx.push_back(b);
                        cpu_jobs[ji].tok_w.push_back(rw);
                    }
                }

                // OVERLAPPED EXECUTION: CPU computes S_K/SF4 RAM experts in DDR5 WHILE GPU computes VRAM + ElasticCache + double-buffered MX8!
                if (!cpu_jobs.empty()) {
                    hybrid_.pool().launch_async(&cpu_jobs, hybrid_.h_x(), hybrid_.h_y(), B, D, c_.inter);
                }
                for (int p_i = 0; p_i < 2 && p_i < static_cast<int>(mx8_stream_jobs.size()); ++p_i) {
                    (void)hybrid_.stage_prefill_async(p_i, mx8_stream_jobs[p_i].body, dir[mx8_stream_jobs[p_i].dir_idx].body_bytes, false);
                }
                if (any_gpu_exp) {
                    const GpuExpertDesc* d_exps = reinterpret_cast<const GpuExpertDesc*>(d_layer_exps_[ip].dev_ptr);
                    if (any_cache_patch) {
                        (void)hipMemcpyAsync(hybrid_.d_step_exps(), step_exps.data(),
                                             step_exps.size() * sizeof(GpuExpertDesc), hipMemcpyHostToDevice, stream_);
                        d_exps = hybrid_.d_step_exps();
                    }
                    k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                    k_moe_direct_w13_situ<<<dim3((c_.inter + 3) / 4, B * c_.top_k), 256, 0, stream_>>>(
                        d_exps, tk_i, mlpf16, reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                        B, c_.top_k, D, c_.inter, c_.situ_beta, c_.situ_lb);
                    k_moe_direct_w2_reduce<<<dim3((D + 7) / 8, B), 256, 0, stream_>>>(
                        d_exps, tk_i, tk_w, reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                        moeout, B, c_.top_k, D, c_.inter);
                } else {
                    (void)hipMemsetAsync(moeout, 0, static_cast<size_t>(B) * D * 4, stream_);
                }
                for (int mi = 0; mi < static_cast<int>(mx8_stream_jobs.size()); ++mi) {
                    const auto& mj = mx8_stream_jobs[mi];
                    const int m = static_cast<int>(mj.tok_idx.size());
                    const uint8_t* body_dev = hybrid_.wait_prefill_stage(mi, stream_);
                    const int chunk_cap = std::max(1, sc_moe_gu_cap_);
                    float* gu_buf = reinterpret_cast<float*>(sc_moe_gu_.dev_ptr);
                    half_t* act_buf = reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr);
                    float* ye_buf = reinterpret_cast<float*>(sc_moe_ye_.dev_ptr);
                    for (int off = 0; off < m; off += chunk_cap) {
                        const int cur_m = std::min(chunk_cap, m - off);
                        (void)hipMemcpyAsync(sc_exp_tok_idx_.dev_ptr, mj.tok_idx.data() + off, cur_m * 4, hipMemcpyHostToDevice, stream_);
                        (void)hipMemcpyAsync(sc_exp_tok_w_.dev_ptr,   mj.tok_w.data() + off,   cur_m * 4, hipMemcpyHostToDevice, stream_);
                        k_gather_rows_f16<<<(cur_m * D + 255) / 256, 256, 0, stream_>>>(
                            mlpin, reinterpret_cast<const int32_t*>(sc_exp_tok_idx_.dev_ptr), mlpf16, cur_m, D);
                        launch_mx8_linear(body_dev, body_dev + static_cast<size_t>(2 * c_.inter) * D, mlpf16, gu_buf, cur_m, 2 * c_.inter, D, mem_info_.gen, stream_);
                        k_situ_interleaved<<<(cur_m * c_.inter + 255) / 256, 256, 0, stream_>>>(gu_buf, act_buf, cur_m, c_.inter, c_.situ_beta, c_.situ_lb);
                        launch_mx8_linear(body_dev + mj.dn_offset, body_dev + mj.dn_offset + static_cast<size_t>(D) * c_.inter, act_buf, ye_buf, cur_m, D, c_.inter, mem_info_.gen, stream_);
                        k_scatter_add_expert<<<(D + 255) / 256, 256, 0, stream_>>>(
                            ye_buf, reinterpret_cast<const int32_t*>(sc_exp_tok_idx_.dev_ptr),
                            reinterpret_cast<const float*>(sc_exp_tok_w_.dev_ptr), moeout, cur_m, D);
                    }
                    hybrid_.mark_prefill_compute_done(mi, stream_);
                    if (mi + 2 < static_cast<int>(mx8_stream_jobs.size())) {
                        (void)hybrid_.stage_prefill_async(mi + 2, mx8_stream_jobs[mi + 2].body, dir[mx8_stream_jobs[mi + 2].dir_idx].body_bytes, true);
                    }
                }
                const double hp_t2 = hyb_prof_.on ? HybProf::now() : 0.0;
                if (!cpu_jobs.empty()) {
                    hybrid_.pool().wait_and_reduce();
                    // Upload ONLY the tiny 9 KB/tok output vector (NOT 4.5 MB expert weights!) and accumulate!
                    (void)hipMemcpyAsync(hybrid_.d_cpu_y(), hybrid_.h_y(), static_cast<size_t>(B) * D * 4, hipMemcpyHostToDevice, stream_);
                    k_vec_add<<<(B * D + 255) / 256, 256, 0, stream_>>>(moeout, hybrid_.d_cpu_y(), moeout, B * D);
                }
                const double hp_t3 = hyb_prof_.on ? HybProf::now() : 0.0;
                if (!disk_fallback_bufs.empty()) {
                    (void)hipStreamSynchronize(hybrid_.dma_stream());
                    (void)hipStreamSynchronize(stream_);
                }
                if (hyb_prof_.on) {
                    const double hp_t4 = HybProf::now();
                    hyb_prof_.route_sync += hp_t1 - hp_t0;
                    hyb_prof_.launch_to_wait += hp_t2 - hp_t1;
                    hyb_prof_.cpu_wait += hp_t3 - hp_t2;
                    hyb_prof_.rest += hp_t4 - hp_t3;
                    hyb_prof_.cpu_jobs += static_cast<long>(cpu_jobs.size());
                    ++hyb_prof_.visits;
                    hyb_prof_.report();
                }
            } else {
                // Fast Path B2: Chunked Double-Buffered GPU Matrix-Core Expert Streaming for Hybrid Prefill!
                // Overlaps PCIe H2D of RAM expert i+1 on dma_stream_ with GPU hipBLASLt/WMMA compute of expert i!
                int32_t* d_off = reinterpret_cast<int32_t*>(sc_exp_off_.dev_ptr);
                int32_t* d_btk = reinterpret_cast<int32_t*>(sc_bucket_tok_.dev_ptr);
                int32_t* d_s2b = reinterpret_cast<int32_t*>(sc_slotk_bidx_.dev_ptr);
                half_t*  d_bx  = reinterpret_cast<half_t*>(sc_bucket_x_f16_.dev_ptr);
                float*   d_gu  = reinterpret_cast<float*>(sc_moe_gu_.dev_ptr);
                half_t*  d_act = reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr);
                float*   d_by  = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);

                k_moe_build_buckets<<<1, 128, 0, stream_>>>(tk_i, d_off, d_btk, d_s2b, B, c_.top_k);
                k_gather_rows_f16<<<(B * c_.top_k * D + 255) / 256, 256, 0, stream_>>>(
                    mlpin, d_btk, d_bx, B * c_.top_k, D);

                int32_t h_off[129];
                if (!hip_ok(hipMemcpyAsync(h_off, d_off, 129 * sizeof(int32_t), hipMemcpyDeviceToHost, stream_), "moe off D2H", err) ||
                    !hip_ok(hipStreamSynchronize(stream_), "moe off sync", err)) {
                    return false;
                }

                const auto& dir = adj_dir_;
                struct ActiveExp {
                    int eid, dir_idx, beg, m_e;
                    const uint8_t* dev_ptr;
                    const uint8_t* host_ptr;
                };
                std::vector<ActiveExp> gpu_exps, ram_exps;
                std::vector<std::vector<uint8_t>> disk_bufs;

                for (int eid = 0; eid < c_.n_experts; ++eid) {
                    const int beg = h_off[eid];
                    const int m_e = h_off[eid + 1] - beg;
                    if (m_e <= 0) continue;
                    const int dir_idx = model_->dir_index_of[ip * c_.n_experts + eid];
                    if (dir_idx < 0) continue;
                    if (ep2_active_ && peer_expert_gpu_offset_[dir_idx] != static_cast<size_t>(-1)) continue;  // handled by GPU 1!
                    const uint8_t* dev_p = nullptr;
                    if (expert_gpu_offset_[dir_idx] != static_cast<size_t>(-1)) {
                        dev_p = expert_gpu_arena_.dev_ptr + expert_gpu_offset_[dir_idx];
                    } else if (hybrid_.active()) {
                        dev_p = hybrid_.probe_ready(dir_idx);
                    }
                    if (dev_p != nullptr) {
                        gpu_exps.push_back({eid, dir_idx, beg, m_e, dev_p, nullptr});
                    } else {
                        const uint8_t* hp = nullptr;
                        if (!expert_ram_bodies_[dir_idx].empty()) {
                            hp = expert_ram_bodies_[dir_idx].data();
                        } else if (cold_store_.is_open()) {
                            int cslot = -1;
                            const uint8_t* cp = cold_store_.demand_wait(dir_idx, ip, cold_gen_, cslot);
                            if (!cp) { err = "hip cold_store prefill read failed"; return false; }
                            disk_bufs.emplace_back(cp, cp + dir[dir_idx].body_bytes);
                            cold_store_.unpin_slot(cslot);
                            hp = disk_bufs.back().data();
                        } else {
                            disk_bufs.emplace_back();
                            uint32_t tmp_dn = 0; uint8_t tmp_gu = 0, tmp_dnc = 0;
                            if (!read_expert_for_hip(dir_idx, disk_bufs.back(), tmp_dn, tmp_gu, tmp_dnc, err)) return false;
                            hp = disk_bufs.back().data();
                        }
                        ram_exps.push_back({eid, dir_idx, beg, m_e, nullptr, hp});
                    }
                }

                auto exec_one = [&](const ActiveExp& ae, const uint8_t* body_dev) -> bool {
                    if (ae.beg < 0 || ae.m_e < 0 || ae.beg + ae.m_e > B * c_.top_k || sc_moe_gu_cap_ <= 0) {
                        err = "[ink-hip] Fast Path B2 MoE bucket out of bounds (beg=" + std::to_string(ae.beg) +
                              ", m_e=" + std::to_string(ae.m_e) + ", pairs=" + std::to_string(B * c_.top_k) + ")";
                        return false;
                    }
                    const auto& ent = dir[ae.dir_idx];
                    float sf4_w13 = expert_sf4_outer_[ae.dir_idx].first;
                    float sf4_w2  = expert_sf4_outer_[ae.dir_idx].second;
                    if (ae.host_ptr && expert_ram_bodies_[ae.dir_idx].empty() &&
                        (ent.gu_code_id == CODE_SF4 || ent.dn_code_id == CODE_SF4)) {
                        float hdr[4];
                        std::memcpy(hdr, ae.host_ptr, 16);
                        sf4_w13 = hdr[0] / hdr[1];
                        sf4_w2  = hdr[2] / hdr[3];
                    }
                    const half_t* x_slice = d_bx + static_cast<size_t>(ae.beg) * D;
                    float* y_slice = d_by + static_cast<size_t>(ae.beg) * D;
                    if (blaslt_.ready() && ae.m_e >= 8 && d_exp_w13_f16_.dev_ptr && d_exp_w2_f16_.dev_ptr) {
                        run_single_expert_blaslt(body_dev, ent.gu_code_id, ent.dn_code_id, ent.dn_offset,
                                                 sf4_w13, sf4_w2, x_slice, d_gu, d_act, y_slice, ae.m_e, sc_moe_gu_cap_, D, c_.inter);
                    } else {
                        // #6580: Chunk m_e by sc_moe_gu_cap_ so d_gu [sc_moe_gu_cap_, 2*inter] NEVER overflows when m_e > B!
                        for (int off = 0; off < ae.m_e; off += sc_moe_gu_cap_) {
                            const int cur_m = std::min(sc_moe_gu_cap_, ae.m_e - off);
                            const half_t* x_sub = x_slice + static_cast<size_t>(off) * D;
                            float* y_sub = y_slice + static_cast<size_t>(off) * D;
                            if (ent.gu_code_id == CODE_SF4) {
                                const uint8_t* p = body_dev + 16;
                                launch_sf4_linear(p, p + static_cast<size_t>(2 * c_.inter) * (D >> 1), sf4_w13, x_sub, d_gu, cur_m, 2 * c_.inter, D, mem_info_.gen, stream_, false);
                            } else if (ent.gu_code_id == CODE_MX8) {
                                launch_mx8_linear(body_dev, body_dev + static_cast<size_t>(2 * c_.inter) * D, x_sub, d_gu, cur_m, 2 * c_.inter, D, mem_info_.gen, stream_);
                            } else if (ent.gu_code_id == CODE_GGUF_RAW) {
                                launch_gguf_linear(body_dev, 0, 1, x_sub, d_gu, cur_m, 2 * c_.inter, D, c_.inter, stream_);
                            } else {
                                launch_sk_linear(body_dev + static_cast<size_t>(c_.inter) * 2, ent.gu_code_id, x_sub, d_gu, cur_m, 2 * c_.inter, D, mem_info_.gen, stream_);
                            }
                            k_situ_interleaved<<<(cur_m * c_.inter + 255) / 256, 256, 0, stream_>>>(
                                d_gu, d_act, cur_m, c_.inter, c_.situ_beta, c_.situ_lb);
                            if (ent.dn_code_id == CODE_SF4) {
                                const uint8_t* p = body_dev + ent.dn_offset;
                                launch_sf4_linear(p, p + static_cast<size_t>(D) * (c_.inter >> 1), sf4_w2, d_act, y_sub, cur_m, D, c_.inter, mem_info_.gen, stream_, false);
                            } else if (ent.dn_code_id == CODE_MX8) {
                                launch_mx8_linear(body_dev + ent.dn_offset, body_dev + ent.dn_offset + static_cast<size_t>(D) * c_.inter, d_act, y_sub, cur_m, D, c_.inter, mem_info_.gen, stream_);
                            } else if (ent.dn_code_id == CODE_GGUF_RAW) {
                                launch_gguf_linear(body_dev, ent.dn_offset, 0, d_act, y_sub, cur_m, D, c_.inter, c_.inter, stream_);
                            } else {
                                launch_sk_paired2_linear(body_dev + ent.dn_offset, ent.dn_code_id,
                                                         reinterpret_cast<const half_t*>(body_dev), d_act, y_sub, cur_m, D, c_.inter, stream_);
                            }
                        }
                    }
                    return true;
                };

                // Kick off initial 2 RAM expert DMAs BEFORE running GPU-resident experts -> full PCIe overlap!
                if (hybrid_.active()) {
                    for (int p_i = 0; p_i < 2 && p_i < static_cast<int>(ram_exps.size()); ++p_i) {
                        (void)hybrid_.stage_prefill_async(p_i, ram_exps[p_i].host_ptr, dir[ram_exps[p_i].dir_idx].body_bytes, false);
                    }
                }
                if (ep2_active_) {
                    (void)hipMemsetAsync(d_by, 0, static_cast<size_t>(B) * c_.top_k * D * sizeof(float), stream_);
                }
                for (const auto& ge : gpu_exps) {
                    if (!exec_one(ge, ge.dev_ptr)) return false;
                }

                for (int ri = 0; ri < static_cast<int>(ram_exps.size()); ++ri) {
                    const auto& re = ram_exps[ri];
                    const uint8_t* body_dev = nullptr;
                    if (hybrid_.active()) {
                        body_dev = hybrid_.wait_prefill_stage(ri, stream_);
                        if (!exec_one(re, body_dev)) return false;
                        hybrid_.mark_prefill_compute_done(ri, stream_);
                        if (ri + 2 < static_cast<int>(ram_exps.size())) {
                            const auto& nxt = ram_exps[ri + 2];
                            (void)hybrid_.stage_prefill_async(ri + 2, nxt.host_ptr, dir[nxt.dir_idx].body_bytes, true);
                        }
                    } else {
                        if (!hip_ok(hipMemcpyAsync(d_exp_stage_.dev_ptr, re.host_ptr, dir[re.dir_idx].body_bytes, hipMemcpyHostToDevice, stream_),
                                    "exp stage H2D", err)) return false;
                        if (!exec_one(re, d_exp_stage_.dev_ptr)) return false;
                    }
                }

                if (!disk_bufs.empty()) {
                    if (hybrid_.active()) (void)hipStreamSynchronize(hybrid_.dma_stream());
                    (void)hipStreamSynchronize(stream_);
                }

                k_moe_reduce_buckets<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                    d_by, d_s2b, tk_w, moeout, B, c_.top_k, D);
            }
            if (ep2_active_ && !layer_all_ep2_[ip]) {
                if (!finish_peer_moe_add(B, moeout, err)) return false;
            }

            // Post-MLP ShortConv + residual add (already fused into k_moe_reduce_sconv_add for B<=4 decode!)
            if (!fused_moe_post) {
                run_sconv(moeout, p + ".mlp_sconv", nullptr, d_sconv_mlp_all_, msc, D, 0, rsl ? &rsl->sconv_rec_mlp : nullptr, visit, 3);
                k_vec_add<<<(B * D + 255) / 256, 256, 0, stream_>>>(cur, msc, cur, B * D);
            }
            dbg_hash(visit * 4 + 2, cur, B, D);
            pmark(8);
            pflush();
            ++visit;

            // Periodic TDR/MES flush on heavy prefill batches (skipped during HIP Graph capture!)
            if (!use_graph && B >= 32 && guard_.visit_flush_stride > 0 && (visit % guard_.visit_flush_stride == 0)) {
                if (halo_) {
                    halo_->tdr_slicer.kick_nonblocking(stream_);
                } else if (!hip_ok(hipStreamSynchronize(stream_), "tdr visit flush", err)) {
                    return false;
                }
            }
            return true;
        };

        // 2. Execute all 48 virtual visits: Prelude (0..5) + Core (6..17 x 3 passes) + Coda (18..23)
        for (int ip = 0; ip < c_.core_start; ++ip) {
            if (!run_visit(ip, false)) return false;
        }
        if (r9700_v2() && !exact_rows_) {
            r9700::launch_r9700_copy_f32(sc_prelude_.dev_ptr, cur, static_cast<size_t>(B) * D, stream_);
        } else {
            (void)hipMemcpyAsync(sc_prelude_.dev_ptr, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
        }
        n_prelude_blocks = n_blocks;

        for (int p_idx = 0; p_idx < c_.num_passes; ++p_idx) {
            if (p_idx > 0) {
                if (use_pass_msgs_all12) {
                    BlockPtrs12 bp_bank{};
                    int nb_bank = 0;
                    for (int k = n_prelude_blocks + 1; k < n_blocks && nb_bank < 12; ++k) {
                        bp_bank.p[nb_bank++] = reinterpret_cast<const float*>(sc_blocks_[k].dev_ptr);
                    }
                    r9700::k_r9700_pass_msgs_all12<<<dim3(48, B), 576, 0, stream_>>>(
                        bp_bank, nb_bank, cur,
                        reinterpret_cast<const float*>(r9700_->d_core_msg_q.dev_ptr),
                        reinterpret_cast<float*>(r9700_->d_pass_msgs.dev_ptr),
                        reinterpret_cast<int8_t*>(r9700_->d_pass_mq8.dev_ptr),
                        reinterpret_cast<float*>(r9700_->d_pass_msc.dev_ptr),
                        B, D);
                    r9700::launch_r9700_copy_f32(cur, sc_prelude_.dev_ptr, static_cast<size_t>(B) * D, stream_);
                } else {
                    bank_ptrs.clear();
                    n_bank = 0;
                    const size_t blk_copy_bytes = static_cast<size_t>(B) * D * (use_bf16_blk ? 2u : 4u);
                    for (int k = n_prelude_blocks + 1; k < n_blocks; ++k) {
                        if (r9700_v2() && !exact_rows_) {
                            r9700::launch_r9700_copy_f32(sc_bank_[n_bank].dev_ptr, sc_blocks_[k].dev_ptr, static_cast<size_t>(B) * D, stream_);
                        } else {
                            (void)hipMemcpyAsync(sc_bank_[n_bank].dev_ptr, sc_blocks_[k].dev_ptr, blk_copy_bytes, hipMemcpyDeviceToDevice, stream_);
                        }
                        bank_ptrs.push_back(reinterpret_cast<const float*>(sc_bank_[n_bank].dev_ptr));
                        ++n_bank;
                    }
                    if (r9700_v2() && !exact_rows_) {
                        r9700::launch_r9700_copy_f32(sc_bank_out_.dev_ptr, cur, static_cast<size_t>(B) * D, stream_);
                        r9700::launch_r9700_copy_f32(cur, sc_prelude_.dev_ptr, static_cast<size_t>(B) * D, stream_);
                    } else {
                        (void)hipMemcpyAsync(sc_bank_out_.dev_ptr, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                        (void)hipMemcpyAsync(cur, sc_prelude_.dev_ptr, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    }
                }
                n_blocks = n_prelude_blocks;
                blk_ptrs.resize(n_prelude_blocks);
            }
            for (int ip = c_.core_start; ip < c_.core_end; ++ip) {
                if (p_idx > 0) {
                    if (use_pass_msgs_all12) {
                        const size_t ip_rel = static_cast<size_t>(ip - c_.core_start);
                        const size_t slot_base = ip_rel * static_cast<size_t>(B) * 4u;
                        msgs = reinterpret_cast<float*>(r9700_->d_pass_msgs.dev_ptr) + slot_base * 2304u;
                        pass_mq8_ip = reinterpret_cast<const int8_t*>(r9700_->d_pass_mq8.dev_ptr) + slot_base * 2304u;
                        pass_msc_ip = reinterpret_cast<const float*>(r9700_->d_pass_msc.dev_ptr) + slot_base * 72u;
                    } else {
                        run_attnres(bank_ptrs, reinterpret_cast<const float*>(sc_bank_out_.dev_ptr),
                                    reinterpret_cast<const float*>(d_msg_queries_[ip].dev_ptr), 4, msgs);
                    }
                }
                if (!run_visit(ip, p_idx > 0)) return false;
            }
        }
        msgs = reinterpret_cast<float*>(sc_msgs_.dev_ptr);
        pass_mq8_ip = nullptr;
        pass_msc_ip = nullptr;
        for (int ip = c_.core_end; ip < c_.n_phys; ++ip) {
            if (!run_visit(ip, false)) return false;
        }

        // 3. Final output depth mix + output_norm (fused + optional Q8_pin quant for Q4 screen head!)
        float* h_norm = reinterpret_cast<float*>(sc_h_norm_.dev_ptr);
        const bool fuse_out_q8 = (r9700_v2() && !exact_rows_ && B <= 256 && D == 2304 &&
                                  r9700_->screen_q4_full_vocab > 0 && logits_out == nullptr && r9700_->q8_act_cap >= B);
        if (fuse_out_q8) {
            BlockPtrs12 bp{};
            const int nb = static_cast<int>(blk_ptrs.size());
            for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
            r9700::k_r9700_attnres_norm_quant_q8pin<1, 0><<<dim3(1, B), 576, 0, stream_>>>(
                bp, nb, cur, f32_ptr("model.llm.attn_res.output_query"),
                FPtr3{{f32_ptr("model.llm.norm.weight"), nullptr, nullptr}},
                MutFPtr3{{h_norm, nullptr, nullptr}},
                reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr),
                reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr),
                reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr),
                nullptr, B, D, -1, c_.rms_eps);
        } else {
            run_attnres_norm(blk_ptrs, cur, f32_ptr("model.llm.attn_res.output_query"),
                             f32_ptr("model.llm.norm.weight"), h_norm);
        }
        maybe_tap(c_.n_visits, h_norm);
        dbg_hash(192, h_norm, B, D);

        if (use_graph) {
            if (do_dspark_ctx) {
                launch_dspark_ctx_kernels(B);
            }
            if (do_df2_ctx) df2_ingest(B);
            const int V = c_.vocab_unpadded;
            const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
            if (r9700_q4_cand_graph) {
                launch_r9700_q4_head(h_norm, nullptr, B, /*mode=*/0,
                                     reinterpret_cast<float*>(r9700_->d_cand_val.dev_ptr),
                                     reinterpret_cast<int32_t*>(r9700_->d_cand_idx.dev_ptr),
                                     r9700_->d_cand_fin.dev_ptr, nullptr, nullptr, nullptr, fuse_out_q8);
            } else if (want_cand_graph) {
                k_unembed_softcap<<<dim3((V + 7) / 8, (B + 15) / 16), 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, reinterpret_cast<const int32_t*>(sc_want_idx_.dev_ptr),
                    reinterpret_cast<float*>(sc_logits_.dev_ptr), B, V, D, c_.logit_softcap);
                r9700::k_r9700_logits_topk128<<<B, 256, 0, stream_>>>(
                    reinterpret_cast<const float*>(sc_logits_.dev_ptr),
                    reinterpret_cast<float*>(r9700_->d_cand_val.dev_ptr),
                    reinterpret_cast<int32_t*>(r9700_->d_cand_idx.dev_ptr),
                    r9700_->d_cand_fin.dev_ptr, B, V);
            } else if (halo_ && halo_->cfg.c64_opt && !halo_->cfg.exact_mode && !exact_rows_ &&
                B >= 16 && (D & 31) == 0 && mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
                k_halo_unembed_wmma_softcap<<<dim3((V + 63) / 64, (B + 63) / 64), 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, reinterpret_cast<const int32_t*>(sc_want_idx_.dev_ptr),
                    reinterpret_cast<float*>(sc_logits_.dev_ptr), B, V, D, c_.logit_softcap);
            } else if (halo_ && !halo_->cfg.exact_mode && !exact_rows_ && B == 1 &&
                       (unemb_pk.info.fmt == CODE_S6_K || unemb_pk.info.fmt == 100) &&
                       D <= 2304 && (D & 255) == 0) {
                int8_t* hq = reinterpret_cast<int8_t*>(sc_x_q8_.dev_ptr);
                float*  hd = reinterpret_cast<float*>(sc_x_d_.dev_ptr);
                const int nb64 = D >> 6;
                k_quant_f32_to_q8_64<<<(nb64 + 15) / 16, 256, 0, stream_>>>(h_norm, hq, hd, nb64);
                if (unemb_pk.info.fmt == CODE_S6_K) {
                    k_halo_unembed_s6k_i8_softcap<<<(V + 7) / 8, 256, 0, stream_>>>(
                        unemb_pk.buf.dev_ptr, hq, hd, reinterpret_cast<float*>(sc_logits_.dev_ptr), V, D, c_.logit_softcap);
                } else {
                    k_halo_unembed_q8row_i8_softcap<<<(V + 7) / 8, 256, 0, stream_>>>(
                        unemb_pk.buf.dev_ptr, static_cast<int>(unemb_pk.info.rows()),
                        hq, hd, reinterpret_cast<float*>(sc_logits_.dev_ptr), V, D, c_.logit_softcap);
                }
            } else {
                k_unembed_softcap<<<dim3((V + 7) / 8, (B + 15) / 16), 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, reinterpret_cast<const int32_t*>(sc_want_idx_.dev_ptr),
                    reinterpret_cast<float*>(sc_logits_.dev_ptr), B, V, D, c_.logit_softcap);
            }

            hipGraph_t g = nullptr;
            if (!hip_ok(hipStreamEndCapture(stream_, &g), "hipStreamEndCapture", err)) return false;
            hipGraphExec_t& g_exec = is_verify_graph ? graph_verify_exec_[B] : graph_exec_;
            hipError_t ie = hipGraphInstantiate(&g_exec, g, nullptr, nullptr, 0);
            (void)hipGraphDestroy(g);
            if (!hip_ok(ie, "hipGraphInstantiate", err)) return false;
            if (r9700_) { r9700_->cand_in_graph = want_cand_graph; r9700_->cand_graph_q4 = r9700_q4_cand_graph; }
            if (is_verify_graph) {
                vgraph_slot_[B] = rec_slot;
                vgraph_need_taps_[B] = need_taps;
                vgraph_kv_gen_[B] = kv_gen_sum;
                vgraph_scratch_B_[B] = scratch_B_;
            } else {
                graph_B_ = B;
                graph_need_taps_ = need_taps;
                graph_kv_gen_ = kv_gen_sum;
                graph_scratch_B_ = scratch_B_;
            }

            if (!hip_ok(hipGraphLaunch(g_exec, stream_), "hipGraphLaunch(first)", err)) return false;
            for (int b = 0; b < B; ++b) {
                auto& sl = slots_[batch.slot_ids[b]];
                sl.seq_len = std::max(sl.seq_len, batch.pos[b] + 1);
                if (do_dspark_ctx) sl.dspark_len = std::max(sl.dspark_len, batch.pos[b] + 1);
            }
            if (cand_out != nullptr) return finish_cand_extract(B, /*already_extracted=*/true);
            const size_t lbytes = static_cast<size_t>(B) * V * sizeof(float);
            if (!hip_ok(hipMemcpyAsync(logits_out, sc_logits_.dev_ptr, lbytes, hipMemcpyDeviceToHost, stream_),
                        "logits D2H", err)) return false;
            return hip_ok(hipStreamSynchronize(stream_), "graph sync", err);
        }

        // Update slot seq_len + on-GPU DSpark context KV/f_rnn
        if (async_ckpt_slot >= 0) {
            (void)hipEventRecord(r9700_->ev_ckpt_ready, stream_);
            r9700_->pend_ckpt[async_ckpt_slot].seq_len = batch.pos[B - 1];
            r9700_->pend_ckpt[async_ckpt_slot].valid = true;
        }
        for (int b = 0; b < B; ++b) {
            auto& sl = slots_[batch.slot_ids[b]];
            sl.seq_len = std::max(sl.seq_len, batch.pos[b] + 1);
        }
        if (do_df2_ctx) df2_ingest(B);
        if (do_dspark_ctx) {
            launch_dspark_ctx_kernels(B);
            for (int b = 0; b < B; ++b) {
                auto& sl = slots_[batch.slot_ids[b]];
                sl.dspark_len = std::max(sl.dspark_len, batch.pos[b] + 1);
            }
        }
        if (taps_out) {
            for (int k = 0; k < 4; ++k) {
                taps_out->taps[k].resize(static_cast<size_t>(B) * D);
                (void)hipMemcpyAsync(taps_out->taps[k].data(), sc_taps_[k].dev_ptr, static_cast<size_t>(B) * D * 4,
                               hipMemcpyDeviceToHost, stream_);
            }
        }

        // 4. Unembed + softcap(30.0) ONLY for tokens with want_logits[b] == 1
        if (logits_out != nullptr || cand_out != nullptr || argmax_out_host != nullptr) {
            std::vector<int32_t> want_idx;
            for (int b = 0; b < B; ++b) if (batch.want_logits[b]) want_idx.push_back(b);
            const int n_want = static_cast<int>(want_idx.size());
            if (n_want > 0) {
                const int V = c_.vocab_unpadded;
                const bool use_r9700_q4_head = (r9700_v2() && !exact_rows_ &&
                                                r9700_->screen_q4_full_vocab > 0 && logits_out == nullptr && !batch.sampled_rows);
                const size_t lbytes = static_cast<size_t>(n_want) * V * sizeof(float);
                if (!use_r9700_q4_head && sc_logits_.bytes < lbytes) {
                    if (r9700_ || halo_) invalidate_graph();
                    free_gpu_buffer(sc_logits_);
                    hipError_t le = alloc_gpu_buffer(sc_logits_, lbytes, mem_info_.is_uma);
                    if (le != hipSuccess && r9700_) {
                        (void)hipGetLastError();
                        le = alloc_gpu_buffer(sc_logits_, lbytes, true);
                    }
                    if (!hip_ok(le, "logits buf", err)) return false;
                }
                if (use_r9700_q4_head) {
                    if (prof_on) (void)hipEventRecord(pev[9], stream_);
                    const float* h_src = (n_want == 1) ? (h_norm + static_cast<size_t>(want_idx[0]) * D) : h_norm;
                    const int32_t* w_dev = (n_want == 1 || n_want == B) ? nullptr : reinterpret_cast<const int32_t*>(sc_want_idx_.dev_ptr);
                    const int b_src = (n_want == 1) ? 1 : B;
                    if (w_dev != nullptr) {
                        (void)hipMemcpyAsync(sc_want_idx_.dev_ptr, want_idx.data(), n_want * 4, hipMemcpyHostToDevice, stream_);
                    }
                    const bool head_already_q8 = (fuse_out_q8 && w_dev == nullptr && h_src == h_norm && b_src == B);
                    if (cand_out != nullptr) {
                        if (!r9700_->ensure_cand_cap(n_want)) { err = "[ink-hip] r9700 cand_cap alloc failed"; return false; }
                        launch_r9700_q4_head(h_src, w_dev, n_want, b_src, /*mode=*/0,
                                             reinterpret_cast<float*>(r9700_->d_cand_val.dev_ptr),
                                             reinterpret_cast<int32_t*>(r9700_->d_cand_idx.dev_ptr),
                                             r9700_->d_cand_fin.dev_ptr, nullptr, nullptr, nullptr, head_already_q8);
                        if (prof_on) (void)hipEventRecord(pev[10], stream_);
                        const bool cok = finish_cand_extract(n_want, /*already_extracted=*/true);
                        if (prof_on) {
                            double sum = 0.0;
                            for (int i = 0; i < 8; ++i) sum += p_acc[i];
                            float unemb_ms = 0.0f;
                            (void)hipEventElapsedTime(&unemb_ms, pev[9], pev[10]);
                            std::fprintf(stderr,
                                "[HIP-PROF] B=%d sum=%.2fms unemb=%.2fms tot=%.2fms (%.1f tok/s) | res_ctrl=%.2f qkvrg=%.2f sconv_kv=%.2f attn=%.2f wo_post=%.2f moe_prep=%.2f moe_w13=%.2f moe_w2_post=%.2f\n",
                                B, sum, unemb_ms, sum + unemb_ms, (sum + unemb_ms > 0.0 ? B * 1000.0 / (sum + unemb_ms) : 0.0),
                                p_acc[0], p_acc[1], p_acc[2], p_acc[3], p_acc[4], p_acc[5], p_acc[6], p_acc[7]);
                            for (int i = 0; i < 11; ++i) (void)hipEventDestroy(pev[i]);
                        }
                        free_gpu_buffer(d_img_emb);
                        return cok;
                    } else if (argmax_out_host != nullptr) {
                        launch_r9700_q4_head(h_src, w_dev, n_want, b_src, /*mode=*/1,
                                             nullptr, nullptr, nullptr,
                                             reinterpret_cast<int32_t*>(sc_want_idx_.dev_ptr), nullptr, nullptr, head_already_q8);
                        if (prof_on) (void)hipEventRecord(pev[10], stream_);
                        if (!hip_ok(hipMemcpyAsync(argmax_out_host, sc_want_idx_.dev_ptr,
                                                   static_cast<size_t>(n_want) * sizeof(int32_t),
                                                   hipMemcpyDeviceToHost, stream_),
                                    "argmax D2H", err)) return false;
                    }
                } else {
                    (void)hipMemcpyAsync(sc_want_idx_.dev_ptr, want_idx.data(), n_want * 4, hipMemcpyHostToDevice, stream_);
                    const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
                    if (prof_on) (void)hipEventRecord(pev[9], stream_);
                    if (halo_ && halo_->cfg.c64_opt && !halo_->cfg.exact_mode && !exact_rows_ &&
                        n_want >= 16 && (D & 31) == 0 && mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
                        k_halo_unembed_wmma_softcap<<<dim3((V + 63) / 64, (n_want + 63) / 64), 256, 0, stream_>>>(
                            unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                            h_norm, reinterpret_cast<const int32_t*>(sc_want_idx_.dev_ptr),
                            reinterpret_cast<float*>(sc_logits_.dev_ptr), n_want, V, D,
                            argmax_out_host ? 0.0f : c_.logit_softcap);
                    } else if (halo_ && !halo_->cfg.exact_mode && !exact_rows_ && n_want == 1 &&
                               (unemb_pk.info.fmt == CODE_S6_K || unemb_pk.info.fmt == 100) &&
                               D <= 2304 && (D & 255) == 0) {
                        int8_t* hq = reinterpret_cast<int8_t*>(sc_x_q8_.dev_ptr);
                        float*  hd = reinterpret_cast<float*>(sc_x_d_.dev_ptr);
                        const int nb64 = D >> 6;
                        k_quant_f32_to_q8_64<<<(nb64 + 15) / 16, 256, 0, stream_>>>(
                            h_norm + static_cast<size_t>(want_idx[0]) * D, hq, hd, nb64);
                        if (unemb_pk.info.fmt == CODE_S6_K) {
                            k_halo_unembed_s6k_i8_softcap<<<(V + 7) / 8, 256, 0, stream_>>>(
                                unemb_pk.buf.dev_ptr, hq, hd, reinterpret_cast<float*>(sc_logits_.dev_ptr), V, D,
                                argmax_out_host ? 0.0f : c_.logit_softcap);
                        } else {
                            k_halo_unembed_q8row_i8_softcap<<<(V + 7) / 8, 256, 0, stream_>>>(
                                unemb_pk.buf.dev_ptr, static_cast<int>(unemb_pk.info.rows()),
                                hq, hd, reinterpret_cast<float*>(sc_logits_.dev_ptr), V, D,
                                argmax_out_host ? 0.0f : c_.logit_softcap);
                        }
                    } else {
                        k_unembed_softcap<<<dim3((V + 7) / 8, (n_want + 15) / 16), 256, 0, stream_>>>(
                            unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                            h_norm, reinterpret_cast<const int32_t*>(sc_want_idx_.dev_ptr),
                            reinterpret_cast<float*>(sc_logits_.dev_ptr), n_want, V, D, c_.logit_softcap);
                    }
                    if (prof_on) (void)hipEventRecord(pev[10], stream_);
                    if (cand_out != nullptr) {
                        const bool cok = finish_cand_extract(n_want);
                        free_gpu_buffer(d_img_emb);
                        return cok;
                    }
                    if (argmax_out_host != nullptr) {
                        k_logits_argmax_rows_halo<<<n_want, 256, 0, stream_>>>(
                            reinterpret_cast<const float*>(sc_logits_.dev_ptr),
                            reinterpret_cast<int32_t*>(sc_want_idx_.dev_ptr), n_want, V);
                        if (!hip_ok(hipMemcpyAsync(argmax_out_host, sc_want_idx_.dev_ptr,
                                                   static_cast<size_t>(n_want) * sizeof(int32_t),
                                                   hipMemcpyDeviceToHost, stream_),
                                    "argmax D2H", err)) return false;
                    } else {
                        if (!hip_ok(hipMemcpyAsync(logits_out, sc_logits_.dev_ptr, lbytes, hipMemcpyDeviceToHost, stream_),
                                    "logits D2H", err)) return false;
                    }
                }
            } else if (cand_out != nullptr) {
                cand_out->rows = 0;
            }
        }

        const bool ok = hip_ok(hipStreamSynchronize(stream_), "forward_batch sync", err);
        if (prof_on) {
            double sum = 0.0;
            for (int i = 0; i < 8; ++i) sum += p_acc[i];
            float unemb_ms = 0.0f;
            if (logits_out != nullptr) (void)hipEventElapsedTime(&unemb_ms, pev[9], pev[10]);
            std::fprintf(stderr,
                "[HIP-PROF] B=%d sum=%.2fms unemb=%.2fms tot=%.2fms (%.1f tok/s) | res_ctrl=%.2f qkvrg=%.2f sconv_kv=%.2f attn=%.2f wo_post=%.2f moe_prep=%.2f moe_w13=%.2f moe_w2_post=%.2f\n",
                B, sum, unemb_ms, sum + unemb_ms, (sum + unemb_ms > 0.0 ? B * 1000.0 / (sum + unemb_ms) : 0.0),
                p_acc[0], p_acc[1], p_acc[2], p_acc[3], p_acc[4], p_acc[5], p_acc[6], p_acc[7]);
            for (int i = 0; i < 11; ++i) (void)hipEventDestroy(pev[i]);
        }
        free_gpu_buffer(d_img_emb);
        return ok;
    }

    bool prepare_dspark_ctx_ptrs(const StepBatch& batch, std::string& err) {
        const int B = batch.n_tokens;
        bool ptrs_changed = false;
        for (int b = 0; b < B; ++b) {
            auto& sl = slots_[batch.slot_ids[b]];
            const int old_cap = sl.dspark_cap;
            if (!ensure_dspark_slot_cap(sl, batch.pos[b] + 1, err)) return false;
            if (sl.dspark_cap != old_cap) ptrs_changed = true;
        }
        if (!d_ds_k_ptrs_[0].dev_ptr || ptrs_changed) {
            std::vector<uint16_t*> pt(max_slots_, nullptr);
            for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
                for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_k[il].dev_ptr);
                if (!d_ds_k_ptrs_[il].dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_k_ptrs_[il], max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds k ptrs", err)) return false;
                (void)hipMemcpyAsync(d_ds_k_ptrs_[il].dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
                for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_v[il].dev_ptr);
                if (!d_ds_v_ptrs_[il].dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_v_ptrs_[il], max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds v ptrs", err)) return false;
                (void)hipMemcpyAsync(d_ds_v_ptrs_[il].dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
            }
            for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_frnn.dev_ptr);
            if (!d_ds_frnn_ptrs_.dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_frnn_ptrs_, max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds frnn ptrs", err)) return false;
            (void)hipMemcpyAsync(d_ds_frnn_ptrs_.dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
            ++dspark_ptr_gen_;
        }
        return true;
    }

    void launch_dspark_ctx_kernels(int B) {
        launch_dspark_ctx_kernels_from(
            B,
            reinterpret_cast<const float*>(sc_taps_[0].dev_ptr),
            reinterpret_cast<const float*>(sc_taps_[1].dev_ptr),
            reinterpret_cast<const float*>(sc_taps_[2].dev_ptr),
            reinterpret_cast<const float*>(sc_taps_[3].dev_ptr));
    }

    void launch_dspark_ctx_kernels_from(int B, const float* t0, const float* t1, const float* t2, const float* t3) {
        const int D = dspark_cfg_.hidden;
        const int KV = dspark_cfg_.n_kv;
        const int hd = dspark_cfg_.head_dim;
        const int kv_dim = KV * hd;

        auto softmax4 = [&](int row, float w[4]) {
            float mx = -1e30f, sm = 0.0f;
            for (int i = 0; i < 4; ++i) mx = std::max(mx, h_dspark_fuse_[row * 4 + i]);
            for (int i = 0; i < 4; ++i) { w[i] = std::exp(h_dspark_fuse_[row * 4 + i] - mx); sm += w[i]; }
            for (int i = 0; i < 4; ++i) w[i] /= sm;
        };

        float* ctx = reinterpret_cast<float*>(sc_in0_.dev_ptr);
        float* kc  = reinterpret_cast<float*>(sc_k_conv_.dev_ptr);
        float* vc  = reinterpret_cast<float*>(sc_v_conv_.dev_ptr);
        const int32_t* sids_d = reinterpret_cast<const int32_t*>(sc_slot_ids_.dev_ptr);
        const int32_t* pos_d  = reinterpret_cast<const int32_t*>(sc_pos_.dev_ptr);

        for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
            const std::string p = "layers." + std::to_string(il);
            float w[4];
            softmax4(il, w);
            k_dspark_fuse_mix<<<B, 256, 0, stream_>>>(t0, t1, t2, t3, w[0], w[1], w[2], w[3],
                                                      ds_f32(p + ".dflare_norm.weight"), ctx, B, D, dspark_cfg_.rms_eps);
            launch_bf16_opt(ds_bf16(p + ".self_attn.k_proj_ctx.weight"), ctx, nullptr, kc, B, kv_dim, D);
            launch_bf16_opt(ds_bf16(p + ".self_attn.v_proj_ctx.weight"), ctx, nullptr, vc, B, kv_dim, D);
            k_rms_norm_rows<<<B * KV, 256, 0, stream_>>>(kc, ds_f32(p + ".self_attn.k_norm_ctx.weight"), kc, B * KV, hd, dspark_cfg_.rms_eps);
            k_half_rope<<<dim3(KV, B), hd / 2, 0, stream_>>>(kc, pos_d, 0, B, KV, hd, dspark_cfg_.rope_theta);
            k_dspark_ctx_scatter<<<dim3((kv_dim + 255) / 256, B), 256, 0, stream_>>>(
                kc, reinterpret_cast<uint16_t* const*>(d_ds_k_ptrs_[il].dev_ptr), sids_d, pos_d, B, kv_dim);
            k_dspark_ctx_scatter<<<dim3((kv_dim + 255) / 256, B), 256, 0, stream_>>>(
                vc, reinterpret_cast<uint16_t* const*>(d_ds_v_ptrs_[il].dev_ptr), sids_d, pos_d, B, kv_dim);
        }
        float w_rnn[4];
        softmax4(dspark_cfg_.n_layers, w_rnn);
        k_dspark_fuse_mix<<<B, 256, 0, stream_>>>(t0, t1, t2, t3, w_rnn[0], w_rnn[1], w_rnn[2], w_rnn[3],
                                                  ds_f32("markov_head.dflare_norm.weight"), ctx, B, D, dspark_cfg_.rms_eps);
        k_dspark_ctx_scatter<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
            ctx, reinterpret_cast<uint16_t* const*>(d_ds_frnn_ptrs_.dev_ptr), sids_d, pos_d, B, D);
    }

    bool ensure_tree_scratch(std::string& err) {
        if (d_tree_meta_.dev_ptr) return true;
        const int D = c_.hidden;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const int rank = std::max(1, dspark_cfg_.markov_rank);
        const size_t nv = static_cast<size_t>(c_.n_visits);
        auto al = [&](GpuBuffer& b, size_t bytes) -> bool {
            return hip_ok(alloc_gpu_buffer(b, bytes, mem_info_.is_uma), "tree scratch", err);
        };
        if (!al(d_beam_pool_, kTreePoolMax * sizeof(BeamTreeNode)) ||
            !al(d_beam_cnt_, sizeof(int32_t)) ||
            !al(d_beam_tok_, kBeamW * sizeof(int32_t)) ||
            !al(d_beam_node_, kBeamW * sizeof(int32_t)) ||
            !al(d_beam_lp_, kBeamW * sizeof(float)) ||
            !al(d_beam_st_a_, static_cast<size_t>(kBeamW) * rank * sizeof(float)) ||
            !al(d_beam_st_b_, static_cast<size_t>(kBeamW) * rank * sizeof(float)) ||
            !al(d_beam_lat_, static_cast<size_t>(kBeamW) * rank * sizeof(float)) ||
            !al(d_beam_corr_, static_cast<size_t>(kBeamW) * D * sizeof(float)) ||
            !al(d_beam_scores_, static_cast<size_t>(kBeamW) * 512 * sizeof(float)) ||
            !al(d_tree_meta_, sizeof(TreeMetaDev)) ||
            !al(d_tree_k_, nv * kTreeMaxM * kv_dim * sizeof(half_t)) ||
            !al(d_tree_v_, nv * kTreeMaxM * kv_dim * sizeof(half_t)) ||
            !al(d_tree_rec_k_, nv * kTreeMaxM * kv_dim * sizeof(uint16_t)) ||
            !al(d_tree_rec_v_, nv * kTreeMaxM * kv_dim * sizeof(uint16_t)) ||
            !al(d_tree_rec_attn_, nv * kTreeMaxM * D * sizeof(uint16_t)) ||
            !al(d_tree_rec_mlp_, nv * kTreeMaxM * D * sizeof(uint16_t)) ||
            !al(d_tree_h_f16_, static_cast<size_t>(kTreeMaxM) * D * sizeof(half_t)) ||
            !al(d_tree_arg_v_, static_cast<size_t>(kTreeMaxM) * 256 * sizeof(float)) ||
            !al(d_tree_arg_i_, static_cast<size_t>(kTreeMaxM) * 256 * sizeof(int32_t)) ||
            !al(d_tree_arg_out_, static_cast<size_t>(kTreeMaxM) * sizeof(int32_t)) ||
            !al(d_tree_kv_descs_, nv * sizeof(KvVisitDesc))) {
            return false;
        }
        for (int k = 0; k < 4; ++k) {
            if (!al(d_tree_taps_win_[k], 8u * static_cast<size_t>(D) * sizeof(float))) return false;
        }
        return true;
    }

    // Exact 48-Visit Tree Verify + On-GPU Greedy Argmax (or Top-128 Sampled) (100% HIP-Graphable!)
    bool forward_tree_verify(int B, int slot, uint64_t kv_gen_sum, std::string& err, bool sampled_mode = false) {
        const int max_b = (r9700_ && r9700_->cfg.spec_opt) ? kTreeMaxM : 12;
        if (B < 1 || B > max_b) return false;
        const bool want_exact = exact_verify_enabled_ && !(r9700_ && !r9700_->cfg.exact);
        const ExactRowsScope exact_scope(exact_rows_, want_exact);
        if (r9700_v2()) {
            if (!r9700_prepare_fast_scratch(B, B, r9700_->cfg.gqa4_attn, sampled_mode, err)) return false;
        }
        const int tprof_lvl = (std::getenv("STRATA_HIP_TREE_PROF") ? std::atoi(std::getenv("STRATA_HIP_TREE_PROF")) : 0);
        const bool tprof_detail = (tprof_lvl >= 2);
        const bool use_r9700_tgraph = (r9700_ && (B > 12 || sampled_mode));
        if (sampled_mode) {
            if (!r9700_ || !r9700_->ensure_cand_cap(B)) return false;
            {   // a sampling request takes the exact full-vocabulary rows in every mode (the Q4 screen only serves greedy rows and drafting)
                const size_t lbytes = static_cast<size_t>(B) * c_.vocab_unpadded * sizeof(float);
                if (sc_logits_.bytes < lbytes) {
                    invalidate_graph();
                    free_gpu_buffer(sc_logits_);
                    if (!hip_ok(alloc_gpu_buffer(sc_logits_, lbytes, mem_info_.is_uma), "tree sampled logits", err)) return false;
                }
            }
            std::vector<int32_t> want_seq(B);
            for (int b = 0; b < B; ++b) want_seq[b] = b;
            (void)hipMemcpyAsync(sc_want_idx_.dev_ptr, want_seq.data(), B * 4, hipMemcpyHostToDevice, stream_);
        }
        hipGraphExec_t& g_exec = use_r9700_tgraph
            ? (sampled_mode ? r9700_->graph_tree16_sampled[B] : r9700_->graph_tree16_greedy[B])
            : graph_tree_verify_exec_[B];
        int& tg_slot = use_r9700_tgraph
            ? (sampled_mode ? r9700_->t16_s_slot[B] : r9700_->t16_g_slot[B])
            : tgraph_slot_[B];
        uint64_t& tg_gen = use_r9700_tgraph
            ? (sampled_mode ? r9700_->t16_s_gen[B] : r9700_->t16_g_gen[B])
            : tgraph_kv_gen_[B];
        int& tg_scB = use_r9700_tgraph
            ? (sampled_mode ? r9700_->t16_s_scB[B] : r9700_->t16_g_scB[B])
            : tgraph_scratch_B_[B];
        bool do_tgraph_capture = !tprof_detail;
        if (!tprof_detail) {
            if (g_exec != nullptr && tg_slot == slot && tg_gen == kv_gen_sum && tg_scB == scratch_B_) {
                return hip_ok(hipGraphLaunch(g_exec, stream_), "tree graph launch", err);
            }
            if (r9700_v2() && B <= 16) {
                static const int tg_warm_env = r9700::detail::parse_env_int("STRATA_INK_R9700_TGRAPH_WARM", -1);
                const int warm_need = (tg_warm_env >= 0) ? tg_warm_env : 1;
                const int sm = sampled_mode ? 1 : 0;
                if (r9700_->tgraph_seen_gen[sm][B] != kv_gen_sum || r9700_->tgraph_seen_slot[sm][B] != slot) {
                    r9700_->tgraph_seen_gen[sm][B] = kv_gen_sum;
                    r9700_->tgraph_seen_slot[sm][B] = slot;
                    r9700_->tgraph_seen_cnt[sm][B] = 1;
                } else {
                    ++r9700_->tgraph_seen_cnt[sm][B];
                }
                if (r9700_->tgraph_seen_cnt[sm][B] <= warm_need) {
                    do_tgraph_capture = false;
                }
            }
            if (do_tgraph_capture) {
                if (g_exec != nullptr) { (void)hipGraphExecDestroy(g_exec); g_exec = nullptr; }
                if (!hip_ok(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal), "tree capture begin", err)) return false;
            }
        }
        hipEvent_t pev[11]{};
        double p_acc[8] = {};
        if (tprof_detail) for (int i = 0; i < 11; ++i) (void)hipEventCreate(&pev[i]);
        auto pm = [&](int idx) { if (tprof_detail) (void)hipEventRecord(pev[idx], stream_); };
        auto pf = [&]() {
            if (!tprof_detail) return;
            (void)hipEventSynchronize(pev[8]);
            for (int i = 0; i < 8; ++i) { float ms = 0; (void)hipEventElapsedTime(&ms, pev[i], pev[i+1]); p_acc[i] += ms; }
        };

        const int D = c_.hidden;
        const int q_dim = c_.n_head * c_.head_dim;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const bool is_fp8 = (default_kv_dtype_ == KvDtype::FP8_E4M3);
        const TreeMetaDev* d_tm = reinterpret_cast<const TreeMetaDev*>(d_tree_meta_.dev_ptr);

        float* cur = reinterpret_cast<float*>(sc_cur_.dev_ptr);
        const auto& emb_pk = packed_trunk_.at("model.llm.embed.weight");
        k_embed_lookup<<<B, 256, 0, stream_>>>(
            emb_pk.buf.dev_ptr, emb_pk.info.fmt, static_cast<int>(emb_pk.info.rows()),
            f32_ptr("model.llm.embed_norm.weight"),
            reinterpret_cast<const int32_t*>(sc_tok_ids_.dev_ptr),
            reinterpret_cast<const int32_t*>(sc_img_idx_.dev_ptr),
            nullptr, cur, B, D, c_.rms_eps);

        auto maybe_tap = [&](int visit_id, const float* vec) {
            for (int k = 0; k < 4 && k < static_cast<int>(dspark_cfg_.target_visits.size()); ++k) {
                if (dspark_cfg_.target_visits[k] == visit_id) {
                    if (r9700_v2() && !exact_rows_) {
                        r9700::launch_r9700_copy_f32(sc_taps_[k].dev_ptr, vec, static_cast<size_t>(B) * D, stream_);
                    } else {
                        (void)hipMemcpyAsync(sc_taps_[k].dev_ptr, vec, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    }
                }
            }
        };

        auto run_attnres = [&](const std::vector<const float*>& ptrs, const float* cur_p, const float* q_p,
                               int nq, float* out_p) {
            BlockPtrs12 bp{};
            const int nb = static_cast<int>(ptrs.size());
            for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = ptrs[i];
            if (nq == 3) k1_attn_res_mix_multi<3><<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, D);
            else if (nq == 4) k1_attn_res_mix_multi<4><<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, D);
            else k1_attn_res_mix<<<dim3(nq, B), 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, nq, D);
        };
        auto run_attnres_norm = [&](const std::vector<const float*>& ptrs, const float* cur_p, const float* q_p,
                                    const float* nw_p, float* out_p) {
            BlockPtrs12 bp{};
            const int nb = static_cast<int>(ptrs.size());
            for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = ptrs[i];
            if ((D & 3) == 0 && D <= 4096) {
                k1_attn_res_mix_norm_fused<<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, nw_p, out_p, B, D, c_.rms_eps);
            } else {
                k1_attn_res_mix<<<dim3(1, B), 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, 1, D);
                k_rms_norm_rows<<<B, 256, 0, stream_>>>(out_p, nw_p, out_p, B, D, c_.rms_eps);
            }
        };

        int n_blocks = 0, n_prelude_blocks = 0, n_bank = 0;
        std::vector<const float*> blk_ptrs, bank_ptrs;

        float* in0   = reinterpret_cast<float*>(sc_in0_.dev_ptr);
        float* in1   = reinterpret_cast<float*>(sc_in1_.dev_ptr);
        float* in2   = reinterpret_cast<float*>(sc_in2_.dev_ptr);
        float* mx3   = reinterpret_cast<float*>(sc_mx3_.dev_ptr);
        float* msgs  = reinterpret_cast<float*>(sc_msgs_.dev_ptr);
        float* q     = reinterpret_cast<float*>(sc_q_.dev_ptr);
        float* k_raw = reinterpret_cast<float*>(sc_k_raw_.dev_ptr);
        float* v_raw = reinterpret_cast<float*>(sc_v_raw_.dev_ptr);
        float* k_cv  = reinterpret_cast<float*>(sc_k_conv_.dev_ptr);
        float* v_cv  = reinterpret_cast<float*>(sc_v_conv_.dev_ptr);
        float* r_raw = reinterpret_cast<float*>(sc_r_raw_.dev_ptr);
        float* rbias = reinterpret_cast<float*>(sc_rel_bias_.dev_ptr);
        float* sinks = reinterpret_cast<float*>(sc_sinks_.dev_ptr);
        float* gatea = reinterpret_cast<float*>(sc_gate_a_.dev_ptr);
        float* k_dyn = reinterpret_cast<float*>(sc_k_dyn_.dev_ptr);
        float* v_dyn = reinterpret_cast<float*>(sc_v_dyn_.dev_ptr);
        float* aout  = reinterpret_cast<float*>(sc_attn_out_.dev_ptr);
        float* oproj = reinterpret_cast<float*>(sc_o_proj_.dev_ptr);
        float* asc   = reinterpret_cast<float*>(sc_a_sconv_.dev_ptr);
        float* mlpin = reinterpret_cast<float*>(sc_mlp_in_.dev_ptr);
        half_t* mlpf16 = reinterpret_cast<half_t*>(sc_mlp_f16_.dev_ptr);
        float* rlog  = reinterpret_cast<float*>(sc_r_logits_.dev_ptr);
        int32_t* tk_i = reinterpret_cast<int32_t*>(sc_topk_ids_.dev_ptr);
        float*   tk_w = reinterpret_cast<float*>(sc_topk_w_.dev_ptr);
        float* moeout = reinterpret_cast<float*>(sc_moe_out_.dev_ptr);
        float* msc   = reinterpret_cast<float*>(sc_m_sconv_.dev_ptr);

        const bool use_pass_msgs_all12 =
            (r9700_v2() && !exact_rows_ && r9700_->q8_ctrl_ready &&
             r9700_->d_core_msg_q.dev_ptr != nullptr && B <= r9700_->pass_msg_cap &&
             D == 2304 && (c_.core_end - c_.core_start) == 12);
        const int8_t* pass_mq8_ip = nullptr;
        const float*  pass_msc_ip = nullptr;

        int visit = 0;
        auto run_tree_visit = [&](int ip, bool has_msgs) {
            pm(0);
            maybe_tap(visit, cur);
            const std::string p = "model.llm.layers." + std::to_string(ip);
            const bool is_swa = c_.is_swa[ip] != 0;
            const int kv_slot = c_.visit_kv_slot[visit];

            float* q_in = in0;
            float* k_in = in1;
            float* v_in = in2;
            bool attn_norm_done = false;
            bool r9700_qkv_already_quant = false;
            const bool r9700_qkv_nq =
                (r9700_v2() && !exact_rows_ && B <= 16 && D == 2304 &&
                 r9700_->q8_trunk_ready && ip < static_cast<int>(r9700_->q8_qkvrg.size()) && r9700_->q8_qkvrg[ip].ready);
            const bool batch3_ctrl = (has_msgs && B <= (r9700_v2() ? 16 : 12) && (D & 3) == 0);   // 0.2.23: 12
            bool r9700_ctrl_rms_done = false;
            bool r9700_ctrl_q8_packed = false;
            const bool r9700_use_ctrl_q8 = (r9700_v2() && !exact_rows_ && r9700_->q8_ctrl_ready &&
                                            B <= 16 && D == 2304 && ip >= c_.core_start && ip < c_.core_end);
            if (r9700_qkv_nq && !has_msgs) {
                int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                const int pin_col = r9700_->q8_qkvrg[ip].pin_col;
                if (ip > 0) {
                    const float* q_res = f32_ptr("model.llm.attn_res.attn_queries." + std::to_string(ip - 1));
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    if (is_swa) {
                        r9700::k_r9700_attnres_norm_quant_q8pin<1, 0><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res, FPtr3{{f32_ptr(p + ".attn_norm.weight"), nullptr, nullptr}},
                            MutFPtr3{{in0, nullptr, nullptr}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                        k_in = in0; v_in = in0;
                    } else {
                        r9700::k_r9700_attnres_norm_quant_q8pin<3, 0><<<dim3(3, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res,
                            FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}},
                            MutFPtr3{{in0, in1, in2}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                    }
                } else {
                    if (is_swa) {
                        r9700::k_r9700_rms_norm_quant_q8pin<1, 0><<<dim3(1, B), 256, 0, stream_>>>(
                            FPtr3{{cur, nullptr, nullptr}}, FPtr3{{f32_ptr(p + ".attn_norm.weight"), nullptr, nullptr}},
                            MutFPtr3{{in0, nullptr, nullptr}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                        k_in = in0; v_in = in0;
                    } else {
                        r9700::k_r9700_rms_norm_quant_q8pin<3, 0><<<dim3(3, B), 256, 0, stream_>>>(
                            FPtr3{{cur, cur, cur}},
                            FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}},
                            MutFPtr3{{in0, in1, in2}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                    }
                }
                attn_norm_done = true;
                r9700_qkv_already_quant = true;
            } else if (ip > 0) {
                const float* q_res = f32_ptr("model.llm.attn_res.attn_queries." + std::to_string(ip - 1));
                if (has_msgs && r9700_use_ctrl_q8 && r9700_qkv_nq) {
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    int8_t* cq8 = reinterpret_cast<int8_t*>(r9700_->d_ctrl_cin_q8.dev_ptr);
                    float*  csc = reinterpret_cast<float*>(r9700_->d_ctrl_cin_sc.dev_ptr);
                    if (use_pass_msgs_all12 && pass_mq8_ip != nullptr) {
                        if (is_swa) {
                            r9700::k_r9700_attnres_c_q8<1><<<dim3(1, B), 576, 0, stream_>>>(
                                bp, nb, cur, q_res, MutFPtr3{{in0, nullptr, nullptr}}, cq8, csc, B, D);
                        } else {
                            r9700::k_r9700_attnres_c_q8<3><<<dim3(3, B), 576, 0, stream_>>>(
                                bp, nb, cur, q_res, MutFPtr3{{in0, in1, in2}}, cq8, csc, B, D);
                        }
                    } else if (is_swa) {
                        r9700::k_r9700_attnres_and_ctrl_q8<3, true><<<dim3(3, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, nullptr, nullptr}}, msgs, 0, cq8, csc, B, D);
                    } else {
                        r9700::k_r9700_attnres_and_ctrl_q8<3, false><<<dim3(3, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, in1, in2}}, msgs, 0, cq8, csc, B, D);
                    }
                    r9700_ctrl_q8_packed = true;
                } else if (has_msgs && batch3_ctrl && r9700_v2() && !exact_rows_ && D == 2304) {
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    float* ic3 = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
                    float* im3 = ic3 + 3 * B;
                    if (is_swa) {
                        r9700::k_r9700_attnres_and_ctrl_rms<3, true><<<dim3(3, B), 256, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, nullptr, nullptr}}, msgs, 0, ic3, im3, B, D);
                    } else {
                        r9700::k_r9700_attnres_and_ctrl_rms<3, false><<<dim3(3, B), 256, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, in1, in2}}, msgs, 0, ic3, im3, B, D);
                    }
                    r9700_ctrl_rms_done = true;
                } else if (is_swa) {
                    if (!has_msgs) {
                        run_attnres_norm(blk_ptrs, cur, q_res, f32_ptr(p + ".attn_norm.weight"), in0);
                        k_in = in0; v_in = in0; attn_norm_done = true;
                    } else {
                        run_attnres(blk_ptrs, cur, q_res, 1, in0);
                        if (!batch3_ctrl) {
                            (void)hipMemcpyAsync(in1, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                            (void)hipMemcpyAsync(in2, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                        }
                    }
                } else {
                    run_attnres(blk_ptrs, cur, q_res, 3, mx3);
                    k_split_attnres3<<<(B * D + 255) / 256, 256, 0, stream_>>>(mx3, in0, in1, in2, B, D);
                }
            } else {
                q_in = in0;
                if (!is_swa || has_msgs) {
                    (void)hipMemcpyAsync(in0, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    (void)hipMemcpyAsync(in1, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    (void)hipMemcpyAsync(in2, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                }
            }

            float* ctrl_inv_c = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
            float* ctrl_inv_m = ctrl_inv_c + B;
            float* ctrl_gate  = ctrl_inv_m + B;
            auto run_loop_ctrl_one = [&](float* target_in, int msg_ch, const std::string& cp, bool skip_rms = false) {
                if (!skip_rms) {
                    k1_loop_ctrl_rms<<<B, 256, 0, stream_>>>(target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, B, D);
                }
                const bool is_bf = trunk_bf16_.count(cp + ".down_weight") > 0;
                if (is_bf) {
                    if ((B <= 4 || exact_rows_) && (D & 3) == 0) {
                        k1_loop_ctrl_down_hiocc<true><<<dim3(c_.gate_rank, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, bf16_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_down<true><<<dim3((c_.gate_rank + 7) / 8, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, bf16_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    }
                    if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64 && (c_.gate_rank & 7) == 0) {
                        FPtr3 sp1{{target_in, nullptr, nullptr}};
                        MutFPtr3 dp1{{target_in, nullptr, nullptr}};
                        Ptr3 wg1{{bf16_ptr(cp + ".gain_weight"), nullptr, nullptr}};
                        Ptr3 wf1{{bf16_ptr(cp + ".forget_weight"), nullptr, nullptr}};
                        r9700::k_r9700_loop_ctrl_up_fast<true, 1><<<dim3((D + 63) / 64, B, 1), 256, 0, stream_>>>(
                            sp1, msgs, msg_ch, ctrl_gate, wg1, wf1, dp1, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_up<true><<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_gate, bf16_ptr(cp + ".gain_weight"), bf16_ptr(cp + ".forget_weight"), target_in, B, D, c_.gate_rank);
                    }
                } else {
                    if ((B <= 4 || exact_rows_) && (D & 3) == 0) {
                        k1_loop_ctrl_down_hiocc<false><<<dim3(c_.gate_rank, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, f32_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_down<false><<<dim3((c_.gate_rank + 7) / 8, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, f32_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    }
                    if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64) {
                        FPtr3 sp1{{target_in, nullptr, nullptr}};
                        MutFPtr3 dp1{{target_in, nullptr, nullptr}};
                        Ptr3 wg1{{f32_ptr(cp + ".gain_weight"), nullptr, nullptr}};
                        Ptr3 wf1{{f32_ptr(cp + ".forget_weight"), nullptr, nullptr}};
                        r9700::k_r9700_loop_ctrl_up_fast<false, 1><<<dim3((D + 63) / 64, B, 1), 256, 0, stream_>>>(
                            sp1, msgs, msg_ch, ctrl_gate, wg1, wf1, dp1, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_up<false><<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_gate, f32_ptr(cp + ".gain_weight"), f32_ptr(cp + ".forget_weight"), target_in, B, D, c_.gate_rank);
                    }
                }
            };

            if (has_msgs) {
                const char* cnames[3] = {"attn", "k", "v"};
                const std::string c0 = p + ".controllers." + cnames[0];
                const std::string c1 = p + ".controllers." + cnames[1];
                const std::string c2 = p + ".controllers." + cnames[2];
                const bool all_bf = (trunk_bf16_.count(c0 + ".down_weight") > 0 &&
                                     trunk_bf16_.count(c1 + ".down_weight") > 0 &&
                                     trunk_bf16_.count(c2 + ".down_weight") > 0);
                const bool all_f32 = (trunk_bf16_.count(c0 + ".down_weight") == 0 &&
                                      trunk_bf16_.count(c1 + ".down_weight") == 0 &&
                                      trunk_bf16_.count(c2 + ".down_weight") == 0);
                if (halo_ && !halo_->cfg.exact_mode && !exact_rows_ && B <= 16 && D <= 2304 && c_.gate_rank <= 64 && (D & 3) == 0 && (all_bf || all_f32)) {
                    // Wave-7 Fusion 4: Collapse 3x loop_ctrl (rms + down + up) + rms_norm3 -> 1 single launch!
                    if (is_swa) q_in = mx3;
                    FPtr3 src_p = is_swa ? FPtr3{{in0, in0, in0}} : FPtr3{{in0, in1, in2}};
                    MutFPtr3 dst_p{{q_in, in1, in2}};
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    if (all_bf) {
                        Ptr3 wd{{bf16_ptr(c0 + ".down_weight"), bf16_ptr(c1 + ".down_weight"), bf16_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{bf16_ptr(c0 + ".gain_weight"), bf16_ptr(c1 + ".gain_weight"), bf16_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{bf16_ptr(c0 + ".forget_weight"), bf16_ptr(c1 + ".forget_weight"), bf16_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_fused_norm_halo<true><<<dim3(3, B), 256, 0, stream_>>>(
                            src_p, msgs, 0, wd, wg, wf, nw_p, dst_p, B, D, c_.gate_rank, c_.rms_eps);
                    } else {
                        Ptr3 wd{{f32_ptr(c0 + ".down_weight"), f32_ptr(c1 + ".down_weight"), f32_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{f32_ptr(c0 + ".gain_weight"), f32_ptr(c1 + ".gain_weight"), f32_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{f32_ptr(c0 + ".forget_weight"), f32_ptr(c1 + ".forget_weight"), f32_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_fused_norm_halo<false><<<dim3(3, B), 256, 0, stream_>>>(
                            src_p, msgs, 0, wd, wg, wf, nw_p, dst_p, B, D, c_.gate_rank, c_.rms_eps);
                    }
                    attn_norm_done = true;
                } else if (r9700_ctrl_q8_packed) {
                    if (is_swa) q_in = mx3;
                    FPtr3 src_p = is_swa ? FPtr3{{in0, in0, in0}} : FPtr3{{in0, in1, in2}};
                    MutFPtr3 dst_p{{q_in, in1, in2}};
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    float* gt3 = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
                    const int b4 = 4 * ip;
                    Ptr3 wdq{{r9700_->q8_ctrl_down[b4 + 0].d_q8.dev_ptr, r9700_->q8_ctrl_down[b4 + 1].d_q8.dev_ptr, r9700_->q8_ctrl_down[b4 + 2].d_q8.dev_ptr}};
                    Ptr3 wds{{r9700_->q8_ctrl_down[b4 + 0].d_sc.dev_ptr, r9700_->q8_ctrl_down[b4 + 1].d_sc.dev_ptr, r9700_->q8_ctrl_down[b4 + 2].d_sc.dev_ptr}};
                    Ptr3 wgq{{r9700_->q8_ctrl_gf[b4 + 0].d_q8.dev_ptr, r9700_->q8_ctrl_gf[b4 + 1].d_q8.dev_ptr, r9700_->q8_ctrl_gf[b4 + 2].d_q8.dev_ptr}};
                    Ptr3 wgs{{r9700_->q8_ctrl_gf[b4 + 0].d_sc.dev_ptr, r9700_->q8_ctrl_gf[b4 + 1].d_sc.dev_ptr, r9700_->q8_ctrl_gf[b4 + 2].d_sc.dev_ptr}};
                    const int8_t* cq8_in = reinterpret_cast<const int8_t*>(r9700_->d_ctrl_cin_q8.dev_ptr);
                    const float*  csc_in = reinterpret_cast<const float*>(r9700_->d_ctrl_cin_sc.dev_ptr);
                    if (use_pass_msgs_all12 && pass_mq8_ip != nullptr) {
                        if (is_swa) {
                            if (B == 1) {
                                r9700::k_r9700_loop_ctrl_down_q8_splitcm<3, true, 1><<<dim3(64, 1, 3), 128, 0, stream_>>>(
                                    cq8_in, csc_in, pass_mq8_ip, pass_msc_ip, 0, wdq, wds, gt3, B);
                            } else {
                                r9700::k_r9700_loop_ctrl_down_q8_splitcm<3, true, 4><<<dim3(64, (B + 3) / 4, 3), 128, 0, stream_>>>(
                                    cq8_in, csc_in, pass_mq8_ip, pass_msc_ip, 0, wdq, wds, gt3, B);
                            }
                        } else if (B == 1) {
                            r9700::k_r9700_loop_ctrl_down_q8_splitcm<3, false, 1><<<dim3(64, 1, 3), 128, 0, stream_>>>(
                                cq8_in, csc_in, pass_mq8_ip, pass_msc_ip, 0, wdq, wds, gt3, B);
                        } else {
                            r9700::k_r9700_loop_ctrl_down_q8_splitcm<3, false, 4><<<dim3(64, (B + 3) / 4, 3), 128, 0, stream_>>>(
                                cq8_in, csc_in, pass_mq8_ip, pass_msc_ip, 0, wdq, wds, gt3, B);
                        }
                    } else {
                        r9700::k_r9700_loop_ctrl_down_q8<3><<<dim3(32, B, 3), 64, 0, stream_>>>(
                            cq8_in, csc_in, wdq, wds, gt3, B);
                    }
                    if (B <= 16) {
                        r9700::k_r9700_loop_ctrl_up_q8_noatomic<3><<<dim3(36, B, 3), 256, 0, stream_>>>(
                            src_p, msgs, 0, gt3, wgq, wgs, dst_p, B, D);
                        r9700::k_r9700_rms_norm_quant_q8pin<3, 0><<<dim3(3, B), 256, 0, stream_>>>(
                            FPtr3{{q_in, in1, in2}}, nw_p, dst_p,
                            reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr),
                            reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr),
                            reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr),
                            nullptr, B, D, r9700_->q8_qkvrg[ip].pin_col, c_.rms_eps);
                    } else {
                        r9700::k_r9700_loop_ctrl_up_norm_quant_q8<3, 0><<<dim3(3, B), 576, 0, stream_>>>(
                            src_p, msgs, 0, gt3, wgq, wgs, dst_p, nw_p,
                            reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr),
                            reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr),
                            reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr),
                            nullptr, B, D, r9700_->q8_qkvrg[ip].pin_col, c_.rms_eps);
                    }
                    attn_norm_done = true;
                    r9700_qkv_already_quant = true;
                } else if (batch3_ctrl && (all_bf || all_f32)) {
                    // On SWA visits all three controllers read in0. k1_loop_ctrl_up3 runs the channels as
                    // unordered blocks of one launch, so channel 0 must not update in0 in place while the
                    // k / v blocks still read it: it writes to mx3 (unused on SWA visits) and q_in follows.
                    if (is_swa) q_in = mx3;
                    FPtr3 src_p = is_swa ? FPtr3{{in0, in0, in0}} : FPtr3{{in0, in1, in2}};
                    MutFPtr3 dst_p{{q_in, in1, in2}};
                    float* ic3 = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
                    float* im3 = ic3 + 3 * B;
                    float* gt3 = im3 + 3 * B;
                    if (!r9700_ctrl_rms_done) {
                        k1_loop_ctrl_rms3<<<dim3(3, B), 256, 0, stream_>>>(src_p, msgs, ic3, im3, B, D);
                    }
                    if (all_bf) {
                        Ptr3 wd{{bf16_ptr(c0 + ".down_weight"), bf16_ptr(c1 + ".down_weight"), bf16_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{bf16_ptr(c0 + ".gain_weight"), bf16_ptr(c1 + ".gain_weight"), bf16_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{bf16_ptr(c0 + ".forget_weight"), bf16_ptr(c1 + ".forget_weight"), bf16_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_down_hiocc3<true><<<dim3(c_.gate_rank, B, 3), 256, 0, stream_>>>(
                            src_p, msgs, ic3, im3, wd, gt3, B, D, c_.gate_rank);
                        if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64 && (c_.gate_rank & 7) == 0) {
                            r9700::k_r9700_loop_ctrl_up_fast<true, 3><<<dim3((D + 63) / 64, B, 3), 256, 0, stream_>>>(
                                src_p, msgs, 0, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        } else {
                            k1_loop_ctrl_up3<true><<<dim3((D + 63) / 64, B, 3), 64, 0, stream_>>>(
                                src_p, msgs, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        }
                    } else {
                        Ptr3 wd{{f32_ptr(c0 + ".down_weight"), f32_ptr(c1 + ".down_weight"), f32_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{f32_ptr(c0 + ".gain_weight"), f32_ptr(c1 + ".gain_weight"), f32_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{f32_ptr(c0 + ".forget_weight"), f32_ptr(c1 + ".forget_weight"), f32_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_down_hiocc3<false><<<dim3(c_.gate_rank, B, 3), 256, 0, stream_>>>(
                            src_p, msgs, ic3, im3, wd, gt3, B, D, c_.gate_rank);
                        if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64) {
                            r9700::k_r9700_loop_ctrl_up_fast<false, 3><<<dim3((D + 63) / 64, B, 3), 256, 0, stream_>>>(
                                src_p, msgs, 0, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        } else {
                            k1_loop_ctrl_up3<false><<<dim3((D + 63) / 64, B, 3), 64, 0, stream_>>>(
                                src_p, msgs, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        }
                    }
                } else {
                    if (batch3_ctrl && is_swa) {
                        (void)hipMemcpyAsync(in1, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                        (void)hipMemcpyAsync(in2, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    }
                    float* ins[3] = {in0, in1, in2};
                    for (int j = 0; j < 3; ++j) run_loop_ctrl_one(ins[j], j, p + ".controllers." + cnames[j]);
                }
            }

            if (!attn_norm_done) {
                if (has_msgs && r9700_qkv_nq) {
                    int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                    float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                    float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    r9700::k_r9700_rms_norm_quant_q8pin<3, 0><<<dim3(3, B), 256, 0, stream_>>>(
                        FPtr3{{q_in, in1, in2}}, nw_p, MutFPtr3{{q_in, in1, in2}},
                        xq, xs, xp, nullptr, B, D, r9700_->q8_qkvrg[ip].pin_col, c_.rms_eps);
                    r9700_qkv_already_quant = true;
                } else if (has_msgs && (D & 3) == 0) {
                    MutFPtr3 io_p{{q_in, in1, in2}};
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    k_rms_norm_rows3<<<dim3(3, B), 256, 0, stream_>>>(io_p, nw_p, B, D, c_.rms_eps);
                } else if (is_swa) {
                    const float* an = f32_ptr(p + ".attn_norm.weight");
                    k_rms_norm_rows<<<B, 256, 0, stream_>>>((ip == 0 && !has_msgs) ? cur : in0, an, in0, B, D, c_.rms_eps);
                    if (!has_msgs) { k_in = in0; v_in = in0; }
                } else {
                    MutFPtr3 io_p{{in0, in1, in2}};
                    FPtr3 nw_p{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    k_rms_norm_rows3<<<dim3(3, B), 256, 0, stream_>>>(io_p, nw_p, B, D, c_.rms_eps);
                }
            }

            // Q/K/V/R/Sink/Gate projections (fused 1-launch GEMV+sink at B=1, concatenated GEMM+split for B>=2!)
            pm(1);
            const int r_dim = c_.n_head * c_.d_rel;
            bool sink_done = false;
            bool kvdyn_done = false;
            const bool sink_is_f32 = (trunk_bf16_.count(p + ".attn.attn_sink_proj.weight") == 0);
            const bool use_r9700_q8_qkv = (r9700_ && r9700_->q8_trunk_ready &&
                                           ip < static_cast<int>(r9700_->q8_qkvrg.size()) && r9700_->q8_qkvrg[ip].ready);
            const bool use_halo_sf4_qkv = (!use_r9700_q8_qkv && halo_ && halo_->sf4_trunk_ready && !exact_rows_ && B <= 16 &&
                                           ip < static_cast<int>(halo_->sf4_qkvrg.size()) && halo_->sf4_qkvrg[ip].ready);
            const bool use_halo_q8_qkv = (!use_r9700_q8_qkv && !use_halo_sf4_qkv && halo_ && halo_->cfg.trunk_q8 && !exact_rows_ && B <= 16 &&
                                          ip < static_cast<int>(halo_->q8_qkvrg.size()) && halo_->q8_qkvrg[ip].ready);
            if (use_r9700_q8_qkv) {
                launch_r9700_q8_qkvrg(ip, p, B, has_msgs || !is_swa, is_swa,
                                      q_in, k_in, v_in, q, r_raw, gatea, k_raw, v_raw,
                                      sinks, k_dyn, v_dyn, sink_done, kvdyn_done, r9700_qkv_already_quant);
            } else if (use_halo_sf4_qkv) {
                const bool three_in = (has_msgs || !is_swa);
                const float* w_sink = sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr;
                launch_halo_sf4_qkvrg_split(
                    halo_->sf4_qkvrg[ip], q_in, k_in, v_in, three_in, w_sink,
                    q, r_raw, gatea, k_raw, v_raw, sinks,
                    B, q_dim, r_dim, kv_dim, c_.n_head, D);
                if (sink_is_f32) sink_done = true;
            } else if (use_halo_q8_qkv) {
                const auto& qm = halo_->q8_qkvrg[ip];
                const bool three_in = (has_msgs || !is_swa);
                const float* w_sink = sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr;
                launch_halo_q8_qkvrg_split(
                    reinterpret_cast<const int8_t*>(qm.d_q8.dev_ptr),
                    reinterpret_cast<const half_t*>(qm.d_sc.dev_ptr),
                    q_in, k_in, v_in, three_in, w_sink,
                    q, r_raw, gatea, k_raw, v_raw, sinks,
                    B, q_dim, r_dim, kv_dim, c_.n_head, D);
                if (sink_is_f32) sink_done = true;
            } else if (trunk_qkvrg_[ip].dev_ptr != nullptr) {
                const uint16_t* w_cat = reinterpret_cast<const uint16_t*>(trunk_qkvrg_[ip].dev_ptr);
                float* cat_out = reinterpret_cast<float*>(sc_qkvrg_out_.dev_ptr);
                if (!has_msgs && is_swa) {
                    const int tot_n = 2 * q_dim + r_dim + 2 * kv_dim;
                    if (B == 1 && D <= 4096 && (D & 7) == 0) {
                        const int ns = sink_is_f32 ? c_.n_head : 0;
                        bool ran_fp8_qkv = false;
                        if (r9700_ && r9700_->cfg.fp8_trunk && r9700_->cfg.fp8_decode && !exact_rows_ && D <= 2304 && (D & 15) == 0) {
                            auto it_fp8 = r9700_->fp8_map.find(w_cat);
                            if (it_fp8 != r9700_->fp8_map.end()) {
                                r9700::k_r9700_fp8_gemv1_qkvrg<<<(tot_n + ns + 7) / 8, 256, 0, stream_>>>(
                                    it_fp8->second.w_ptr, it_fp8->second.sc_ptr, q_in, q, r_raw, gatea, k_raw, v_raw,
                                    sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr,
                                    sink_is_f32 ? sinks : nullptr,
                                    q_dim, r_dim, kv_dim, tot_n, ns, D);
                                ran_fp8_qkv = true;
                            }
                        }
                        if (!ran_fp8_qkv) {
                            k_bf16_gemv1_qkvrg<<<(tot_n + ns + 7) / 8, 256, 0, stream_>>>(
                                w_cat, q_in, q, r_raw, gatea, k_raw, v_raw,
                                sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr,
                                sink_is_f32 ? sinks : nullptr,
                                q_dim, r_dim, kv_dim, tot_n, ns, D);
                        }
                        sink_done = sink_is_f32;
                    } else {
                        launch_bf16_opt(w_cat, q_in, nullptr, cat_out, B, tot_n, D);
                        k_split_qkvrg<<<dim3(((tot_n >> 2) + 255) / 256, B), 256, 0, stream_>>>(
                            cat_out, q, r_raw, gatea, k_raw, v_raw, B, q_dim, r_dim, kv_dim, tot_n);
                    }
                } else {
                    const int qrg_n = 2 * q_dim + r_dim;
                    if (B == 1 && D <= 4096 && (D & 7) == 0) {
                        const int ns = sink_is_f32 ? c_.n_head : 0;
                        bool ran_fp8_qrg = false;
                        if (r9700_ && r9700_->cfg.fp8_trunk && r9700_->cfg.fp8_decode && !exact_rows_ && D <= 2304 && (D & 15) == 0) {
                            auto it_fp8 = r9700_->fp8_map.find(w_cat);
                            if (it_fp8 != r9700_->fp8_map.end()) {
                                r9700::k_r9700_fp8_gemv1_qkvrg<<<(qrg_n + ns + 7) / 8, 256, 0, stream_>>>(
                                    it_fp8->second.w_ptr, it_fp8->second.sc_ptr, q_in, q, r_raw, gatea, nullptr, nullptr,
                                    sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr,
                                    sink_is_f32 ? sinks : nullptr,
                                    q_dim, r_dim, kv_dim, qrg_n, ns, D);
                                ran_fp8_qrg = true;
                            }
                        }
                        if (!ran_fp8_qrg) {
                            k_bf16_gemv1_qkvrg<<<(qrg_n + ns + 7) / 8, 256, 0, stream_>>>(
                                w_cat, q_in, q, r_raw, gatea, nullptr, nullptr,
                                sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr,
                                sink_is_f32 ? sinks : nullptr,
                                q_dim, r_dim, kv_dim, qrg_n, ns, D);
                        }
                        sink_done = sink_is_f32;
                    } else {
                        launch_bf16_opt(w_cat, q_in, nullptr, cat_out, B, qrg_n, D);
                        k_split_qkvrg<<<dim3(((qrg_n >> 2) + 255) / 256, B), 256, 0, stream_>>>(
                            cat_out, q, r_raw, gatea, nullptr, nullptr, B, q_dim, r_dim, kv_dim, qrg_n);
                    }
                    launch_bf16_opt(w_cat + static_cast<size_t>(qrg_n) * D, k_in, nullptr, k_raw, B, kv_dim, D);
                    launch_bf16_opt(w_cat + static_cast<size_t>(qrg_n + kv_dim) * D, v_in, nullptr, v_raw, B, kv_dim, D);
                }
            } else {
                launch_trunk_linear(p + ".attn.wq_du.weight", q_in, q, B, q_dim, D);
                launch_trunk_linear(p + ".attn.wk_dv.weight", k_in, k_raw, B, kv_dim, D);
                launch_trunk_linear(p + ".attn.wv_dv.weight", v_in, v_raw, B, kv_dim, D);
                launch_trunk_linear(p + ".attn.wr_du.weight", q_in, r_raw, B, r_dim, D);
                launch_trunk_linear(p + ".attn.gate_attn.weight", q_in, gatea, B, q_dim, D);
            }
            if (!sink_done) {
                if (exact_rows_ && B >= 2 && sink_is_f32 && trunk_qkvrg_[ip].dev_ptr != nullptr && D <= 4096 && (D & 7) == 0) {
                    // the one-token step projects the sinks inside k_bf16_gemv1_qkvrg: same arithmetic per row
                    launch_f32_sink_rows_exact(f32_ptr(p + ".attn.attn_sink_proj.weight"), q_in, sinks, B, c_.n_head, D, stream_);
                } else {
                    launch_trunk_linear(p + ".attn.attn_sink_proj.weight", q_in, sinks, B, c_.n_head, D);
                }
            }
            if (!is_swa && !kvdyn_done) {
                launch_trunk_linear(p + ".attn.k_sconv.weight_proj", k_in, k_dyn, B, c_.n_kv * 4, D);
                launch_trunk_linear(p + ".attn.v_sconv.weight_proj", v_in, v_dyn, B, c_.n_kv * 4, D);
            }

            // Tree ShortConv K & V + Super-fused Q/R/K/V Norm+Clip + Direct Tree Scratch KV Store
            pm(2);
            const size_t kv_vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(kv_dim) * sizeof(uint16_t);
            const size_t kv_trec_st = static_cast<size_t>(kTreeMaxM) * static_cast<size_t>(kv_dim);
            const int32_t* pos_dev = reinterpret_cast<const int32_t*>(sc_pos_.dev_ptr);
            const std::string q_sc_k = p + ".attn.q_l2_clip.scale";
            const std::string r_sc_k = p + ".attn.rel_l2_clip.scale";
            const int q_sc_stride = (trunk_f32_.at(q_sc_k).bytes >= static_cast<size_t>(c_.n_head) * c_.head_dim * 4) ? c_.head_dim : 0;
            const int r_sc_stride = (trunk_f32_.at(r_sc_k).bytes >= static_cast<size_t>(c_.n_head) * c_.d_rel * 4) ? c_.d_rel : 0;
            half_t* tk_v = reinterpret_cast<half_t*>(d_tree_k_.dev_ptr) + visit * kv_trec_st;
            half_t* tv_v = reinterpret_cast<half_t*>(d_tree_v_.dev_ptr) + visit * kv_trec_st;
            VisitKvPool& kvp = is_swa ? swa_pools_[kv_slot] : glob_pools_[kv_slot];
            const int swa_w = is_swa ? c_.swa_win : 0;
            const int swa_r = is_swa ? swa_ring_ : 0;
            const bool use_r9700_gqa4_tree =
                (r9700_v2() && r9700_->cfg.gqa4_attn && !exact_rows_ &&
                 c_.head_dim == 128 && (c_.n_head == 24 || c_.n_head == 32) && c_.n_kv == 8 && c_.d_rel <= 16 &&
                 ip < static_cast<int>(r9700_->rel_proj_t_f16.size()) && r9700_->rel_proj_t_f16[ip].dev_ptr != nullptr &&
                 r9700_->d_gqa_part.dev_ptr != nullptr);
            const bool r9700_tree_quant_aout =
                (use_r9700_gqa4_tree && r9700_->q8_trunk_ready &&
                 ip < static_cast<int>(r9700_->q8_wo.size()) && r9700_->q8_wo[ip].ready);
            static const bool keep_tree_aout_dbg = (std::getenv("STRATA_HIP_DBG_HASH") != nullptr);
            const bool fuse_tree_sconv_kv = (use_r9700_gqa4_tree && !(visit == 0 && keep_tree_aout_dbg));
            if (!fuse_tree_sconv_kv) {
                k2_shortconv4_tree<<<dim3((kv_dim + 255) / 256, B), 256, 0, stream_>>>(
                    k_raw, reinterpret_cast<const float*>(static_sconv_.at(p + ".k_sconv").dev_ptr),
                    is_swa ? nullptr : k_dyn, d_tm,
                    reinterpret_cast<const uint16_t*>(d_sconv_k_all_.dev_ptr + visit * kv_vstride),
                    reinterpret_cast<uint16_t*>(d_tree_rec_k_.dev_ptr) + visit * kv_trec_st,
                    k_cv, B, kv_dim, c_.n_kv);
                k2_shortconv4_tree<<<dim3((kv_dim + 255) / 256, B), 256, 0, stream_>>>(
                    v_raw, reinterpret_cast<const float*>(static_sconv_.at(p + ".v_sconv").dev_ptr),
                    is_swa ? nullptr : v_dyn, d_tm,
                    reinterpret_cast<const uint16_t*>(d_sconv_v_all_.dev_ptr + visit * kv_vstride),
                    reinterpret_cast<uint16_t*>(d_tree_rec_v_.dev_ptr) + visit * kv_trec_st,
                    v_cv, B, kv_dim, c_.n_kv);
            }
            if (use_r9700_gqa4_tree) {
                half_t* r_clip = reinterpret_cast<half_t*>(r9700_->d_r_clip_f16.dev_ptr);
                const half_t* rpt = reinterpret_cast<const half_t*>(r9700_->rel_proj_t_f16[ip].dev_ptr);
                float* gqa_part = reinterpret_cast<float*>(r9700_->d_gqa_part.dev_ptr);
                if (fuse_tree_sconv_kv) {
                    r9700::k_r9700_sconv_qrkv_treestore_rclip<<<dim3(c_.n_head + 2 * c_.n_kv, (B + 1) / 2), 128, 0, stream_>>>(
                        q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, r_clip,
                        k_raw, v_raw,
                        reinterpret_cast<const float*>(static_sconv_.at(p + ".k_sconv").dev_ptr),
                        reinterpret_cast<const float*>(static_sconv_.at(p + ".v_sconv").dev_ptr),
                        is_swa ? nullptr : k_dyn, is_swa ? nullptr : v_dyn, d_tm,
                        reinterpret_cast<const uint16_t*>(d_sconv_k_all_.dev_ptr + visit * kv_vstride),
                        reinterpret_cast<const uint16_t*>(d_sconv_v_all_.dev_ptr + visit * kv_vstride),
                        reinterpret_cast<uint16_t*>(d_tree_rec_k_.dev_ptr) + visit * kv_trec_st,
                        reinterpret_cast<uint16_t*>(d_tree_rec_v_.dev_ptr) + visit * kv_trec_st,
                        pos_dev, tk_v, tv_v,
                        !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                        B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel);
                } else {
                    r9700::k_r9700_qrkv_treestore_rclip<<<dim3(2 * c_.n_head + 2 * c_.n_kv, B), 128, 0, stream_>>>(
                        q, f32_ptr(q_sc_k), q_sc_stride, r_raw, f32_ptr(r_sc_k), r_sc_stride, r_clip,
                        k_cv, v_cv, pos_dev, tk_v, tv_v,
                        !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                        B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel);
                }
                pm(3);
                const int tree_pos = (slot >= 0 && slot < max_slots_) ? slots_[slot].seq_len : 4096;
                const bool use_shared_tree = (!is_swa && B >= 2 && tree_pos >= 2048);
                const int base_splits = std::max(2, std::min(32, r9700_pick_gqa_splits(B, tree_pos, is_swa, c_.swa_win)));
                const int n_splits = use_shared_tree ? std::max(8, base_splits) : base_splits;
                float* aout_dst = (!r9700_tree_quant_aout || (visit == 0 && keep_tree_aout_dbg)) ? aout : nullptr;
                int8_t* xq_ao = r9700_tree_quant_aout ? reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr) : nullptr;
                float*  xs_ao = r9700_tree_quant_aout ? reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr) : nullptr;
                float*  xp_ao = r9700_tree_quant_aout ? reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr) : nullptr;
                if (c_.n_head == 24) {
                    if (use_shared_tree) {
                        const dim3 lg(c_.n_kv, (B + 4) / 5, n_splits);
                        if (is_fp8) {
                            r9700::k_r9700_flash_gqa4_wmma16_part<true, true, 3, 5><<<lg, 128, 0, stream_>>>(
                                q, r_clip, rpt, sinks, d_tm, nullptr, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                tk_v, tv_v, gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_flash_gqa4_wmma16_part<false, true, 3, 5><<<lg, 128, 0, stream_>>>(
                                q, r_clip, rpt, sinks, d_tm, nullptr, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                tk_v, tv_v, gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                        }
                    } else if (is_fp8) {
                        r9700::k_r9700_flash_gqa4_tree_part<true, 3><<<dim3(c_.n_kv, B, n_splits), 256, 0, stream_>>>(
                            q, r_clip, rpt, sinks, d_tm, pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                            tk_v, tv_v, gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                    } else {
                        r9700::k_r9700_flash_gqa4_tree_part<false, 3><<<dim3(c_.n_kv, B, n_splits), 256, 0, stream_>>>(
                            q, r_clip, rpt, sinks, d_tm, pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            tk_v, tv_v, gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                    }
                    if (r9700_tree_quant_aout) {
                        r9700::k_r9700_flash_gqa4_splitkv_reduce<3, true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                            gqa_part, gatea, aout_dst, B, c_.n_head, c_.n_kv, n_splits, xq_ao, xs_ao, xp_ao);
                    } else {
                        r9700::k_r9700_flash_gqa4_splitkv_reduce<3, false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                            gqa_part, gatea, aout, B, c_.n_head, c_.n_kv, n_splits);
                    }
                } else {
                    if (use_shared_tree) {
                        const dim3 lg(c_.n_kv, (B + 3) / 4, n_splits);
                        if (is_fp8) {
                            r9700::k_r9700_flash_gqa4_wmma16_part<true, true, 4, 4><<<lg, 128, 0, stream_>>>(
                                q, r_clip, rpt, sinks, d_tm, nullptr, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                                reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                                tk_v, tv_v, gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                        } else {
                            r9700::k_r9700_flash_gqa4_wmma16_part<false, true, 4, 4><<<lg, 128, 0, stream_>>>(
                                q, r_clip, rpt, sinks, d_tm, nullptr, pos_dev,
                                reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                                kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                                tk_v, tv_v, gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                        }
                    } else if (is_fp8) {
                        r9700::k_r9700_flash_gqa4_tree_part<true, 4><<<dim3(c_.n_kv, B, n_splits), 256, 0, stream_>>>(
                            q, r_clip, rpt, sinks, d_tm, pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                            reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                            tk_v, tv_v, gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                    } else {
                        r9700::k_r9700_flash_gqa4_tree_part<false, 4><<<dim3(c_.n_kv, B, n_splits), 256, 0, stream_>>>(
                            q, r_clip, rpt, sinks, d_tm, pos_dev,
                            reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                            kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                            tk_v, tv_v, gqa_part, B, c_.n_head, c_.n_kv, n_splits, swa_w, swa_r, c_.rel_extent);
                    }
                    if (r9700_tree_quant_aout) {
                        r9700::k_r9700_flash_gqa4_splitkv_reduce<4, true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                            gqa_part, gatea, aout_dst, B, c_.n_head, c_.n_kv, n_splits, xq_ao, xs_ao, xp_ao);
                    } else {
                        r9700::k_r9700_flash_gqa4_splitkv_reduce<4, false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                            gqa_part, gatea, aout, B, c_.n_head, c_.n_kv, n_splits);
                    }
                }
            } else {
                k2_qrkv_treestore_relpos_fused<<<dim3(2 * c_.n_head + 2 * c_.n_kv, B), 128, 0, stream_>>>(
                    q, f32_ptr(q_sc_k), q_sc_stride,
                    r_raw, f32_ptr(r_sc_k), r_sc_stride,
                    f32_ptr(p + ".attn.rel_logits_proj.proj"), rbias,
                    k_cv, v_cv, pos_dev, tk_v, tv_v,
                    !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                    B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, c_.rel_extent);

                pm(3);
                if (exact_rows_ && !is_fp8) {
                    float* sp_part = reinterpret_cast<float*>(sc_splitkv_part_.dev_ptr);
                    k3_flash_tree_splitkv_part<<<dim3(c_.n_head, B, 4), 256, 0, stream_>>>(
                        q, rbias, sinks, d_tm, pos_dev,
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, tk_v, tv_v,
                        sp_part, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                    k3_flash_splitkv_reduce<4><<<dim3(c_.n_head, B), 32, 0, stream_>>>(sp_part, gatea, aout, B, c_.n_head);
                } else if (is_fp8) {
                    k3_flash_swa_gqa_tree<true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                        q, gatea, rbias, sinks, d_tm, pos_dev,
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                        reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                        tk_v, tv_v, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                } else {
                    k3_flash_swa_gqa_tree<false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                        q, gatea, rbias, sinks, d_tm, pos_dev,
                        reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                        kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                        tk_v, tv_v, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                }
            }

            // O-proj + Tree post-attn ShortConv + AttnRes block boundary
            if (visit == 0) { dbg_hash(196, aout, B, q_dim); dbg_hash(193, q, B, q_dim); dbg_hash(194, k_cv, B, kv_dim); dbg_hash(195, v_cv, B, kv_dim); dbg_hash(197, k_raw, B, kv_dim); dbg_hash(198, sinks, B, c_.n_head); dbg_hash(199, gatea, B, q_dim); dbg_hash(200, rbias, B, c_.n_head * c_.rel_extent); dbg_hash(201, r_raw, B, c_.n_head * c_.d_rel); }
            pm(4);
            if (r9700_ && r9700_->q8_trunk_ready && ip < static_cast<int>(r9700_->q8_wo.size()) && r9700_->q8_wo[ip].ready) {
                launch_r9700_q8_wo(ip, B, aout, oproj, /*fuse_post=*/false, nullptr, nullptr, nullptr, nullptr, nullptr, r9700_tree_quant_aout);
            } else {
                launch_trunk_linear(p + ".attn.wo_ud.weight", aout, oproj, B, D, q_dim);
            }
            const size_t h_vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(D) * sizeof(uint16_t);
            const size_t h_trec_st = static_cast<size_t>(kTreeMaxM) * static_cast<size_t>(D);
            if (r9700_v2() && !exact_rows_) {
                float* bsave_p = nullptr;
                if (ip % c_.block_size == 0) {
                    bsave_p = reinterpret_cast<float*>(sc_blocks_[n_blocks].dev_ptr);
                    blk_ptrs.push_back(bsave_p);
                    ++n_blocks;
                }
                r9700::k_r9700_shortconv4_tree_post<<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                    oproj, reinterpret_cast<const float*>(static_sconv_.at(p + ".attn_sconv").dev_ptr),
                    d_tm,
                    reinterpret_cast<const uint16_t*>(d_sconv_attn_all_.dev_ptr + visit * h_vstride),
                    reinterpret_cast<uint16_t*>(d_tree_rec_attn_.dev_ptr) + visit * h_trec_st,
                    cur, bsave_p, B, D);
            } else {
                k2_shortconv4_tree<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                    oproj, reinterpret_cast<const float*>(static_sconv_.at(p + ".attn_sconv").dev_ptr),
                    nullptr, d_tm,
                    reinterpret_cast<const uint16_t*>(d_sconv_attn_all_.dev_ptr + visit * h_vstride),
                    reinterpret_cast<uint16_t*>(d_tree_rec_attn_.dev_ptr) + visit * h_trec_st,
                    asc, B, D, 0);
                if (ip % c_.block_size == 0) {
                    (void)hipMemcpyAsync(sc_blocks_[n_blocks].dev_ptr, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    blk_ptrs.push_back(reinterpret_cast<const float*>(sc_blocks_[n_blocks].dev_ptr));
                    ++n_blocks;
                    (void)hipMemcpyAsync(cur, asc, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                } else {
                    k_vec_add<<<(B * D + 255) / 256, 256, 0, stream_>>>(cur, asc, cur, B * D);
                }
            }

            // MoE sublayer (fused AttnRes + mlp_norm + Q8_pin/FP16 quant on R9700 FAST!)
            const bool r9700_tree_compact_f16 = (r9700_v2() && !exact_rows_ && B >= 3 &&
                                                 r9700_->d_moe_tiles.dev_ptr != nullptr &&
                                                 (layer_gu_class_[ip] == 1 || layer_gu_class_[ip] == 2) &&
                                                 layer_dn_class_[ip] == layer_gu_class_[ip]);
            const bool use_direct_moe = !r9700_tree_compact_f16 && (B <= 6 || exact_rows_);
            const HipTailArgs tail_a = hip_tail_args(visit, use_direct_moe);
            const bool use_r9700_fast_rq =
                (r9700_v2() && r9700_->cfg.kcoal_moe && !exact_rows_ &&
                 B <= 16 && D == 2304 && c_.n_experts == 128 && c_.top_k == 8 &&
                 c_.inter <= 1536 && (c_.inter & 31) == 0 &&
                 (r9700_->q8_router_ready || trunk_bf16_.count(p + ".mlp.gate.weight") > 0) &&
                 (layer_gu_class_[ip] == 1 || layer_gu_class_[ip] == 2) &&
                 layer_dn_class_[ip] == layer_gu_class_[ip]);
            bool fused_router_f16 = false;
            bool r9700_mlpin_q8_done = false;
            if (use_r9700_fast_rq) {
                int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                const float* mnw = f32_ptr(p + ".mlp_norm.weight");
                if (!has_msgs) {
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    const float* mq = f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip));
                    if (layer_gu_class_[ip] == 1) {
                        r9700::k_r9700_attnres_norm_quant_q8pin<1, 0><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, mq, FPtr3{{mnw, nullptr, nullptr}}, MutFPtr3{{mlpin, nullptr, nullptr}},
                            xq, xs, xp, nullptr, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                    } else {
                        r9700::k_r9700_attnres_norm_quant_q8pin<1, 2><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, mq, FPtr3{{mnw, nullptr, nullptr}}, MutFPtr3{{mlpin, nullptr, nullptr}},
                            xq, xs, xp, mlpf16, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                        fused_router_f16 = true;
                    }
                } else if (r9700_use_ctrl_q8) {
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    int8_t* cq8 = reinterpret_cast<int8_t*>(r9700_->d_ctrl_cin_q8.dev_ptr);
                    float*  csc = reinterpret_cast<float*>(r9700_->d_ctrl_cin_sc.dev_ptr);
                    const int b4 = 4 * ip + 3;
                    Ptr3 wdq{{r9700_->q8_ctrl_down[b4].d_q8.dev_ptr, nullptr, nullptr}};
                    Ptr3 wds{{r9700_->q8_ctrl_down[b4].d_sc.dev_ptr, nullptr, nullptr}};
                    Ptr3 wgq{{r9700_->q8_ctrl_gf[b4].d_q8.dev_ptr, nullptr, nullptr}};
                    Ptr3 wgs{{r9700_->q8_ctrl_gf[b4].d_sc.dev_ptr, nullptr, nullptr}};
                    if (use_pass_msgs_all12 && pass_mq8_ip != nullptr) {
                        r9700::k_r9700_attnres_c_q8<1><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                            MutFPtr3{{mlpin, nullptr, nullptr}}, cq8, csc, B, D);
                        if (B == 1) {
                            r9700::k_r9700_loop_ctrl_down_q8_splitcm<1, true, 1><<<dim3(64, 1, 1), 128, 0, stream_>>>(
                                cq8, csc, pass_mq8_ip, pass_msc_ip, 3, wdq, wds, ctrl_gate, B);
                        } else {
                            r9700::k_r9700_loop_ctrl_down_q8_splitcm<1, true, 4><<<dim3(64, (B + 3) / 4, 1), 128, 0, stream_>>>(
                                cq8, csc, pass_mq8_ip, pass_msc_ip, 3, wdq, wds, ctrl_gate, B);
                        }
                    } else {
                        r9700::k_r9700_attnres_and_ctrl_q8<1, true><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                            MutFPtr3{{mlpin, nullptr, nullptr}}, msgs, 3, cq8, csc, B, D);
                        r9700::k_r9700_loop_ctrl_down_q8<1><<<dim3(32, B, 1), 64, 0, stream_>>>(
                            cq8, csc, wdq, wds, ctrl_gate, B);
                    }
                    if (B <= 16) {
                        r9700::k_r9700_loop_ctrl_up_q8_noatomic<1><<<dim3(36, B, 1), 256, 0, stream_>>>(
                            FPtr3{{mlpin, nullptr, nullptr}}, msgs, 3, ctrl_gate, wgq, wgs,
                            MutFPtr3{{mlpin, nullptr, nullptr}}, B, D);
                        if (layer_gu_class_[ip] == 1) {
                            r9700::k_r9700_rms_norm_quant_q8pin<1, 0><<<dim3(1, B), 256, 0, stream_>>>(
                                FPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}},
                                MutFPtr3{{mlpin, nullptr, nullptr}},
                                xq, xs, xp, nullptr, B, D, 2027, c_.rms_eps);
                            r9700_mlpin_q8_done = true;
                        } else {
                            r9700::k_r9700_rms_norm_quant_q8pin<1, 2><<<dim3(1, B), 256, 0, stream_>>>(
                                FPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}},
                                MutFPtr3{{mlpin, nullptr, nullptr}},
                                xq, xs, xp, mlpf16, B, D, 2027, c_.rms_eps);
                            r9700_mlpin_q8_done = true;
                            fused_router_f16 = true;
                        }
                    } else if (layer_gu_class_[ip] == 1) {
                        r9700::k_r9700_loop_ctrl_up_norm_quant_q8<1, 0><<<dim3(1, B), 576, 0, stream_>>>(
                            FPtr3{{mlpin, nullptr, nullptr}}, msgs, 3, ctrl_gate, wgq, wgs,
                            MutFPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}},
                            xq, xs, xp, nullptr, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                    } else {
                        r9700::k_r9700_loop_ctrl_up_norm_quant_q8<1, 2><<<dim3(1, B), 576, 0, stream_>>>(
                            FPtr3{{mlpin, nullptr, nullptr}}, msgs, 3, ctrl_gate, wgq, wgs,
                            MutFPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}},
                            xq, xs, xp, mlpf16, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                        fused_router_f16 = true;
                    }
                } else {
                    const std::string mcp = p + ".controllers.mlp";
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    r9700::k_r9700_attnres_and_ctrl_rms<1, true><<<dim3(1, B), 256, 0, stream_>>>(
                        bp, nb, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                        MutFPtr3{{mlpin, nullptr, nullptr}}, msgs, 3, ctrl_inv_c, ctrl_inv_m, B, D);
                    run_loop_ctrl_one(mlpin, 3, mcp, /*skip_rms=*/true);
                    if (layer_gu_class_[ip] == 1) {
                        r9700::k_r9700_rms_norm_quant_q8pin<1, 0><<<dim3(1, B), 256, 0, stream_>>>(
                            FPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}}, MutFPtr3{{mlpin, nullptr, nullptr}},
                            xq, xs, xp, nullptr, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                    } else {
                        r9700::k_r9700_rms_norm_quant_q8pin<1, 2><<<dim3(1, B), 256, 0, stream_>>>(
                            FPtr3{{mlpin, nullptr, nullptr}}, FPtr3{{mnw, nullptr, nullptr}}, MutFPtr3{{mlpin, nullptr, nullptr}},
                            xq, xs, xp, mlpf16, B, D, 2027, c_.rms_eps);
                        r9700_mlpin_q8_done = true;
                        fused_router_f16 = true;
                    }
                }
            } else if (!has_msgs) {
                run_attnres_norm(blk_ptrs, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                                 f32_ptr(p + ".mlp_norm.weight"), mlpin);
            } else {
                run_attnres(blk_ptrs, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)), 1, mlpin);
                run_loop_ctrl_one(mlpin, 3, p + ".controllers.mlp");
                k_rms_norm_rows<<<B, 256, 0, stream_>>>(mlpin, f32_ptr(p + ".mlp_norm.weight"), mlpin, B, D, c_.rms_eps);
            }

            dbg_hash(visit * 4 + 0, cur, B, D);
            dbg_hash(visit * 4 + 1, mlpin, B, D);
            pm(5);
            bool r9700_tree_defer_topk_dir = false;
            bool r9700_tree_defer_topk_hyb = false;
            if (use_r9700_fast_rq) {
                const float* gb = f32_ptr(p + ".mlp.gate.bias");
                if (r9700_->q8_router_ready && r9700_mlpin_q8_done) {
                    const auto& qr = r9700_->q8_router[ip];
                    const int8_t* rwq = reinterpret_cast<const int8_t*>(qr.d_q8.dev_ptr);
                    const half_t* rws = reinterpret_cast<const half_t*>(qr.d_sc.dev_ptr);
                    const float*  rwp = reinterpret_cast<const float*>(qr.d_pin.dev_ptr);
                    const int8_t* xq  = reinterpret_cast<const int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                    const float*  xs  = reinterpret_cast<const float*>(r9700_->d_x_sc_pin.dev_ptr);
                    const float*  xp  = reinterpret_cast<const float*>(r9700_->d_x_pin_v.dev_ptr);
                    if (B == 1) {
                        r9700::k_r9700_router_q8pin<1><<<dim3(128, 1), 64, 0, stream_>>>(rwq, rws, rwp, xq, xs, xp, rlog, B, D);
                    } else if (B == 2) {
                        r9700::k_r9700_router_q8pin<2><<<dim3(128, 1), 64, 0, stream_>>>(rwq, rws, rwp, xq, xs, xp, rlog, B, D);
                    } else if (B <= 8) {
                        r9700::k_r9700_router_q8pin<4><<<dim3(128, (B + 3) / 4), 64, 0, stream_>>>(rwq, rws, rwp, xq, xs, xp, rlog, B, D);
                    } else {
                        r9700::k_r9700_router_q8pin<8><<<dim3(128, (B + 7) / 8), 64, 0, stream_>>>(rwq, rws, rwp, xq, xs, xp, rlog, B, D);
                    }
                } else {
                    const uint16_t* gw = bf16_ptr(p + ".mlp.gate.weight");
                    if (B == 1) {
                        r9700::k_r9700_router_bf16_64cu<1><<<dim3(64, 1), 256, 0, stream_>>>(gw, mlpin, rlog, B, D);
                    } else if (B == 2) {
                        r9700::k_r9700_router_bf16_64cu<2><<<dim3(64, 1), 256, 0, stream_>>>(gw, mlpin, rlog, B, D);
                    } else if (B <= 8) {
                        r9700::k_r9700_router_bf16_64cu<4><<<dim3(64, (B + 3) / 4), 256, 0, stream_>>>(gw, mlpin, rlog, B, D);
                    } else {
                        launch_bf16_opt(gw, mlpin, nullptr, rlog, B, c_.n_experts, D);
                    }
                }
                dbg_hash(visit * 4 + 3, rlog, B, c_.n_experts);
                r9700_tree_defer_topk_dir = false;
                r9700_tree_defer_topk_hyb = (!use_direct_moe && r9700_tree_compact_f16 && r9700_->cfg.kcoal_moe && !tail_a.on && B <= 16 &&
                                             c_.top_k == 8 && c_.n_experts == 128 && r9700_->d_moe_small_eids.dev_ptr != nullptr);
                if (!r9700_tree_defer_topk_dir && !r9700_tree_defer_topk_hyb) {
                    r9700::k_r9700_router_topk8_w32<<<B, 32, 0, stream_>>>(rlog, gb, tk_i, tk_w, B, c_.top_k, c_.route_scale, tail_a);
                }
            } else {
                if ((B >= 8 || (r9700_v2())) && !exact_rows_ && trunk_bf16_.count(p + ".mlp.gate.weight") > 0 &&
                    mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
                    launch_bf16_opt(bf16_ptr(p + ".mlp.gate.weight"), mlpin, nullptr, rlog, B, c_.n_experts, D);
                } else {
                    launch_f32_linear(f32_ptr(p + ".mlp.gate.weight"), mlpin, nullptr, rlog, B, c_.n_experts, D, stream_, mem_info_.gen);
                }
                dbg_hash(visit * 4 + 3, rlog, B, c_.n_experts);
                fused_router_f16 = ((D & 3) == 0);
                if (fused_router_f16) {
                    k4_moe_router_topk_f16<<<B, 128, 0, stream_>>>(
                        rlog, f32_ptr(p + ".mlp.gate.bias"), mlpin, mlpf16, tk_i, tk_w, B, D, c_.top_k, c_.route_scale, tail_a);
                } else {
                    k4_moe_router_topk<<<B, 128, 0, stream_>>>(rlog, f32_ptr(p + ".mlp.gate.bias"), tk_i, tk_w, B, c_.top_k, c_.route_scale, tail_a);
                }
            }

            const GpuExpertDesc* d_exps = reinterpret_cast<const GpuExpertDesc*>(d_layer_exps_[ip].dev_ptr);
            if (use_direct_moe) {
                const bool use_r9700_q8_dir = (r9700_v2() && r9700_->cfg.kcoal_moe && !exact_rows_ &&
                                               D == 2304 && c_.inter <= 1536 && (c_.inter & 31) == 0 &&
                                               (layer_gu_class_[ip] == 1 || layer_gu_class_[ip] == 2) &&
                                               layer_dn_class_[ip] == layer_gu_class_[ip]);
                if (!fused_router_f16 && !(use_r9700_q8_dir && layer_gu_class_[ip] == 1)) {
                    k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                }
                const bool use_nt = (!use_r9700_q8_dir && r9700_ && r9700_->cfg.nt_mall && B == 1 &&
                                     (layer_gu_class_[ip] == 1 || layer_gu_class_[ip] == 2) &&
                                     (layer_dn_class_[ip] == 1 || layer_dn_class_[ip] == 2));
                float* y_part = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);
                bool r9700_tree_w2_fused = false;
                if (use_r9700_q8_dir) {
                    int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                    float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                    float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                    if (layer_gu_class_[ip] == 1 && !r9700_mlpin_q8_done) {
                        r9700::k_r9700_quant_act_q8_pin<<<dim3(((D >> 5) + 7) / 8, B, 1), 256, 0, stream_>>>(
                            mlpin, nullptr, nullptr, xq, xs, xp, B, D, 2027);
                    }
                    const bool nt_tm = (r9700_->cfg.mall_pin && B <= 4);
                    const float* f_trlog = r9700_tree_defer_topk_dir ? rlog : nullptr;
                    const float* f_tgb   = r9700_tree_defer_topk_dir ? f32_ptr(p + ".mlp.gate.bias") : nullptr;
                    pm(6);
                    if (nt_tm) {
                        r9700::k_r9700_moe_direct_w13_q8<true><<<dim3((c_.inter + 15) / 16, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, xq, xs, xp, mlpf16,
                            reinterpret_cast<int8_t*>(sc_act_q8_.dev_ptr),
                            reinterpret_cast<float*>(sc_act_d_.dev_ptr),
                            reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                            B, c_.top_k, D, c_.inter, 2027, c_.situ_beta, c_.situ_lb,
                            f_trlog, f_tgb, tk_i, tk_w, c_.route_scale);
                    } else {
                        r9700::k_r9700_moe_direct_w13_q8<false><<<dim3((c_.inter + 15) / 16, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, xq, xs, xp, mlpf16,
                            reinterpret_cast<int8_t*>(sc_act_q8_.dev_ptr),
                            reinterpret_cast<float*>(sc_act_d_.dev_ptr),
                            reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                            B, c_.top_k, D, c_.inter, 2027, c_.situ_beta, c_.situ_lb,
                            f_trlog, f_tgb, tk_i, tk_w, c_.route_scale);
                    }
                    pm(7);
                    static const bool keep_tree_ypart_dbg = (std::getenv("STRATA_HIP_DBG_HASH") != nullptr);
                    static const bool tree_w2_256_on = r9700::detail::parse_env_truthy("STRATA_INK_R9700_W2_256CTA", true);
                    if (c_.top_k == 8 && !(visit == 0 && keep_tree_ypart_dbg)) {
                        if (r9700_->cfg.w2_1exp && B <= 2 && D == 2304 && c_.inter == 1152) {
                            if (nt_tm) {
                                r9700::k_r9700_moe_direct_w2_1exp<true><<<dim3((D + 47) / 48, B * 8), 64, 0, stream_>>>(
                                    d_exps, tk_i, tk_w,
                                    reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                    reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                    reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                    y_part, B, D, c_.inter);
                            } else {
                                r9700::k_r9700_moe_direct_w2_1exp<false><<<dim3((D + 47) / 48, B * 8), 64, 0, stream_>>>(
                                    d_exps, tk_i, tk_w,
                                    reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                    reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                    reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                    y_part, B, D, c_.inter);
                            }
                            r9700::k_r9700_moe_reduce8_sconv_add<false><<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                                y_part, moeout, nullptr, nullptr, nullptr, nullptr, B, D);
                        } else if (!nt_tm && tree_w2_256_on && B <= 2 && D == 2304 && c_.inter == 1152) {
                            r9700::k_r9700_moe_direct_w2_fused_256cta<false><<<dim3(256, B), 256, 0, stream_>>>(
                                d_exps, tk_i, tk_w,
                                reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                moeout, nullptr, nullptr, nullptr, nullptr, B, D, c_.inter);
                        } else if (nt_tm) {
                            r9700::k_r9700_moe_direct_w2_fused<false, true><<<dim3((D + 7) / 8, B), 256, 0, stream_>>>(
                                d_exps, tk_i, tk_w,
                                reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                moeout, nullptr, nullptr, nullptr, nullptr, B, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_direct_w2_fused<false, false><<<dim3((D + 7) / 8, B), 256, 0, stream_>>>(
                                d_exps, tk_i, tk_w,
                                reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                                reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                                reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                                moeout, nullptr, nullptr, nullptr, nullptr, B, D, c_.inter);
                        }
                        r9700_tree_w2_fused = true;
                    } else {
                        r9700::k_r9700_moe_direct_w2_q8<<<dim3((D + 95) / 96, B * c_.top_k), 384, 0, stream_>>>(
                            d_exps, tk_i,
                            reinterpret_cast<const int8_t*>(sc_act_q8_.dev_ptr),
                            reinterpret_cast<const float*>(sc_act_d_.dev_ptr),
                            reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                            y_part, B, c_.top_k, D, c_.inter);
                    }
                } else {
                    pm(6);
                    if (use_nt) {
                        r9700::k_r9700_moe_direct_w13_situ_nt<<<dim3((c_.inter + 3) / 4, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, mlpf16, reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                            B, c_.top_k, D, c_.inter, c_.situ_beta, c_.situ_lb);
                    } else {
                        k_moe_direct_w13_situ<<<dim3((c_.inter + 3) / 4, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, mlpf16, reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                            B, c_.top_k, D, c_.inter, c_.situ_beta, c_.situ_lb);
                    }
                    pm(7);
                    if (use_nt) {
                        r9700::k_r9700_moe_direct_w2_par_nt<<<dim3((D + 7) / 8, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                            y_part, B, c_.top_k, D, c_.inter);
                    } else {
                        k_moe_direct_w2_par<<<dim3((D + 7) / 8, B * c_.top_k), 256, 0, stream_>>>(
                            d_exps, tk_i, reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                            y_part, B, c_.top_k, D, c_.inter);
                    }
                }
                if (!r9700_tree_w2_fused) {
                    if (visit == 0) dbg_hash(202, y_part, B, c_.top_k * D);
                    k_moe_direct_reduce<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                        y_part, tk_w, moeout, B, c_.top_k, D);
                }
            } else {
                int32_t* d_off = reinterpret_cast<int32_t*>(sc_exp_off_.dev_ptr);
                int32_t* d_btk = reinterpret_cast<int32_t*>(sc_bucket_tok_.dev_ptr);
                int32_t* d_s2b = reinterpret_cast<int32_t*>(sc_slotk_bidx_.dev_ptr);
                half_t*  d_act = reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr);
                float*   d_by  = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);
                if (!r9700_tree_defer_topk_hyb) {
                    k_moe_build_buckets<<<1, 128, 0, stream_>>>(tk_i, d_off, d_btk, d_s2b, B, c_.top_k);
                }
                const bool use_tree_kcoal = (r9700_tree_compact_f16 && r9700_->cfg.kcoal_moe &&
                                             D == 2304 && c_.inter <= 1536 && (c_.inter & 31) == 0 &&
                                             r9700_->d_moe_small_eids.dev_ptr != nullptr);
                if (!fused_router_f16 && !(use_tree_kcoal && layer_gu_class_[ip] == 1)) {
                    k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                }
                if (use_tree_kcoal) {
                    int32_t* small_eids = reinterpret_cast<int32_t*>(r9700_->d_moe_small_eids.dev_ptr);
                    r9700::MoeTile16* tiles = reinterpret_cast<r9700::MoeTile16*>(r9700_->d_moe_tiles.dev_ptr);
                    int32_t* meta = reinterpret_cast<int32_t*>(r9700_->d_moe_meta.dev_ptr);
                    int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                    float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                    float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                    int8_t* aq = reinterpret_cast<int8_t*>(sc_act_q8_.dev_ptr);
                    float*  ad = reinterpret_cast<float*>(sc_act_d_.dev_ptr);
                    const bool is_sf4 = (layer_gu_class_[ip] == 1);
                    if (is_sf4 && !r9700_mlpin_q8_done) {
                        r9700::k_r9700_quant_act_q8_pin<<<dim3(((D >> 5) + 7) / 8, B, 1), 256, 0, stream_>>>(
                            mlpin, nullptr, nullptr, xq, xs, xp, B, D, 2027);
                    }
                    const int max_small = std::min(c_.n_experts, B * c_.top_k);
                    const dim3 g_k13((c_.inter + 15) / 16, max_small);
                    const dim3 g_k2((D + 63) / 64, max_small);
                    if (B <= 2) {
                        if (r9700_tree_defer_topk_hyb) {
                            r9700::k_r9700_router_topk8_buckets_hybrid<2><<<1, 256, 0, stream_>>>(
                                rlog, f32_ptr(p + ".mlp.gate.bias"), tk_i, tk_w, d_off, d_btk, d_s2b, small_eids, tiles, meta, B, c_.route_scale, 4096);
                        } else {
                            r9700::k_r9700_moe_build_hybrid_queues<2><<<1, 128, 0, stream_>>>(d_off, small_eids, tiles, meta, 4096);
                        }
                        pm(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_active_w13_kcoal<1, 2><<<g_k13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, small_eids, meta, xq, xs, xp, nullptr, aq, ad, nullptr, D, c_.inter, 2027, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_active_w13_kcoal<2, 2><<<g_k13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, small_eids, meta, nullptr, nullptr, nullptr, mlpf16, nullptr, nullptr, d_act, D, c_.inter, -1, c_.situ_beta, c_.situ_lb);
                        }
                        pm(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_active_w2_kcoal<1, 2><<<g_k2, 256, 0, stream_>>>(
                                d_exps, d_off, small_eids, meta, aq, ad, nullptr, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_active_w2_kcoal<2, 2><<<g_k2, 256, 0, stream_>>>(
                                d_exps, d_off, small_eids, meta, nullptr, nullptr, d_act, d_by, D, c_.inter);
                        }
                    } else if (B <= 4) {
                        if (r9700_tree_defer_topk_hyb) {
                            r9700::k_r9700_router_topk8_buckets_hybrid<4><<<1, 256, 0, stream_>>>(
                                rlog, f32_ptr(p + ".mlp.gate.bias"), tk_i, tk_w, d_off, d_btk, d_s2b, small_eids, tiles, meta, B, c_.route_scale, 4096);
                        } else {
                            r9700::k_r9700_moe_build_hybrid_queues<4><<<1, 128, 0, stream_>>>(d_off, small_eids, tiles, meta, 4096);
                        }
                        pm(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_active_w13_kcoal<1, 4><<<g_k13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, small_eids, meta, xq, xs, xp, nullptr, aq, ad, nullptr, D, c_.inter, 2027, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_active_w13_kcoal<2, 4><<<g_k13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, small_eids, meta, nullptr, nullptr, nullptr, mlpf16, nullptr, nullptr, d_act, D, c_.inter, -1, c_.situ_beta, c_.situ_lb);
                        }
                        pm(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_active_w2_kcoal<1, 4><<<g_k2, 256, 0, stream_>>>(
                                d_exps, d_off, small_eids, meta, aq, ad, nullptr, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_active_w2_kcoal<2, 4><<<g_k2, 256, 0, stream_>>>(
                                d_exps, d_off, small_eids, meta, nullptr, nullptr, d_act, d_by, D, c_.inter);
                        }
                    } else {
                        if (r9700_tree_defer_topk_hyb) {
                            r9700::k_r9700_router_topk8_buckets_hybrid<8><<<1, 256, 0, stream_>>>(
                                rlog, f32_ptr(p + ".mlp.gate.bias"), tk_i, tk_w, d_off, d_btk, d_s2b, small_eids, tiles, meta, B, c_.route_scale, 4096);
                        } else {
                            r9700::k_r9700_moe_build_hybrid_queues<8><<<1, 128, 0, stream_>>>(d_off, small_eids, tiles, meta, 4096);
                        }
                        uint8_t* xf = reinterpret_cast<uint8_t*>(sc_x_q8_.dev_ptr);
                        float*   xd = reinterpret_cast<float*>(sc_x_d_.dev_ptr);
                        if (B > 8) {
                            r9700::k_r9700_quant_f32_to_fp8_32<<<(B * (D >> 5) + 31) / 32, 256, 0, stream_>>>(mlpin, xf, xd, B * (D >> 5));
                        }
                        pm(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_active_w13_kcoal<1, 8><<<g_k13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, small_eids, meta, xq, xs, xp, nullptr, aq, ad, nullptr, D, c_.inter, 2027, c_.situ_beta, c_.situ_lb);
                            if (B > 8) {
                                r9700::k_r9700_moe_w13_situ_fp8_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                    d_exps, d_off, d_btk, tiles, meta, xf, xd, reinterpret_cast<uint8_t*>(aq), ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            }
                        } else {
                            r9700::k_r9700_moe_active_w13_kcoal<2, 8><<<g_k13, 256, 0, stream_>>>(
                                d_exps, d_off, d_btk, small_eids, meta, nullptr, nullptr, nullptr, mlpf16, nullptr, nullptr, d_act, D, c_.inter, -1, c_.situ_beta, c_.situ_lb);
                            if (B > 8) {
                                r9700::k_r9700_moe_w13_situ_fp8_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                    d_exps, d_off, d_btk, tiles, meta, xf, xd, reinterpret_cast<uint8_t*>(aq), ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                            }
                        }
                        pm(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_active_w2_kcoal<1, 8><<<g_k2, 256, 0, stream_>>>(
                                d_exps, d_off, small_eids, meta, aq, ad, nullptr, d_by, D, c_.inter);
                            if (B > 8) {
                                r9700::k_r9700_moe_w2_fp8_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                    d_exps, d_off, tiles, meta, reinterpret_cast<const uint8_t*>(aq), ad, d_by, D, c_.inter);
                            }
                        } else {
                            r9700::k_r9700_moe_active_w2_kcoal<2, 8><<<g_k2, 256, 0, stream_>>>(
                                d_exps, d_off, small_eids, meta, nullptr, nullptr, d_act, d_by, D, c_.inter);
                            if (B > 8) {
                                r9700::k_r9700_moe_w2_fp8_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                    d_exps, d_off, tiles, meta, reinterpret_cast<const uint8_t*>(aq), ad, d_by, D, c_.inter);
                            }
                        }
                    }
                } else if (r9700_tree_compact_f16) {
                    r9700::MoeTile16* tiles = reinterpret_cast<r9700::MoeTile16*>(r9700_->d_moe_tiles.dev_ptr);
                    int32_t* meta = reinterpret_cast<int32_t*>(r9700_->d_moe_meta.dev_ptr);
                    r9700::k_r9700_moe_build_tiles<16><<<1, 128, 0, stream_>>>(d_off, tiles, meta, 4096);
                    const bool is_sf4 = (layer_gu_class_[ip] == 1);
                    if (r9700_->cfg.tree_fp8_moe) {
                        uint8_t* xf = reinterpret_cast<uint8_t*>(sc_x_q8_.dev_ptr);
                        float*   xd = reinterpret_cast<float*>(sc_x_d_.dev_ptr);
                        uint8_t* af = reinterpret_cast<uint8_t*>(sc_act_q8_.dev_ptr);
                        float*   ad = reinterpret_cast<float*>(sc_act_d_.dev_ptr);
                        r9700::k_r9700_quant_f32_to_fp8_32<<<(B * (D >> 5) + 31) / 32, 256, 0, stream_>>>(mlpin, xf, xd, B * (D >> 5));
                        pm(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w13_situ_fp8_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_w13_situ_fp8_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, xf, xd, af, ad, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pm(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w2_fp8_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_w2_fp8_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, af, ad, d_by, D, c_.inter);
                        }
                    } else {
                        pm(6);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w13_situ_f16_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        } else {
                            r9700::k_r9700_moe_w13_situ_f16_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, d_btk, tiles, meta, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                        }
                        pm(7);
                        if (is_sf4) {
                            r9700::k_r9700_moe_w2_f16_bm16_persist<1><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, d_act, d_by, D, c_.inter);
                        } else {
                            r9700::k_r9700_moe_w2_f16_bm16_persist<2><<<192, 128, 0, stream_>>>(
                                d_exps, d_off, tiles, meta, d_act, d_by, D, c_.inter);
                        }
                    }
                } else if (mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
                    const dim3 g13((2 * c_.inter + 127) / 128, c_.n_experts, 1);
                    const dim3 g2((D + 127) / 128, c_.n_experts, 1);
                    pm(6);
                    k_moe_grouped_w13_situ_wmma<<<g13, 256, 0, stream_>>>(
                        d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                    pm(7);
                    k_moe_grouped_w2_wmma<<<g2, 256, 0, stream_>>>(
                        d_exps, d_off, d_act, d_by, D, c_.inter);
                } else {
                    pm(6);
                    launch_moe_w13_rdna2(d_exps, d_off, d_btk, mlpf16, d_act, B, D, c_.inter, c_.n_experts, c_.situ_beta, c_.situ_lb, stream_);
                    pm(7);
                    launch_moe_w2_rdna2(d_exps, d_off, d_act, d_by, B, D, c_.inter, c_.n_experts, stream_);
                }

                k_moe_reduce_buckets<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                    d_by, d_s2b, tk_w, moeout, B, c_.top_k, D);
            }

            // Tree post-MLP ShortConv + residual add
            if (r9700_v2() && !exact_rows_) {
                r9700::k_r9700_shortconv4_tree_post<<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                    moeout, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                    d_tm,
                    reinterpret_cast<const uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * h_vstride),
                    reinterpret_cast<uint16_t*>(d_tree_rec_mlp_.dev_ptr) + visit * h_trec_st,
                    cur, nullptr, B, D);
            } else {
                k2_shortconv4_tree<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                    moeout, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                    nullptr, d_tm,
                    reinterpret_cast<const uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * h_vstride),
                    reinterpret_cast<uint16_t*>(d_tree_rec_mlp_.dev_ptr) + visit * h_trec_st,
                    msc, B, D, 0);
                k_vec_add<<<(B * D + 255) / 256, 256, 0, stream_>>>(cur, msc, cur, B * D);
            }
            dbg_hash(visit * 4 + 2, cur, B, D);
            pm(8);
            pf();
            ++visit;
        };

        for (int ip = 0; ip < c_.core_start; ++ip) run_tree_visit(ip, false);
        if (r9700_v2() && !exact_rows_) {
            r9700::launch_r9700_copy_f32(sc_prelude_.dev_ptr, cur, static_cast<size_t>(B) * D, stream_);
        } else {
            (void)hipMemcpyAsync(sc_prelude_.dev_ptr, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
        }
        n_prelude_blocks = n_blocks;
        for (int p_idx = 0; p_idx < c_.num_passes; ++p_idx) {
            if (p_idx > 0) {
                if (use_pass_msgs_all12) {
                    BlockPtrs12 bp_bank{};
                    int nb_bank = 0;
                    for (int k = n_prelude_blocks + 1; k < n_blocks && nb_bank < 12; ++k) {
                        bp_bank.p[nb_bank++] = reinterpret_cast<const float*>(sc_blocks_[k].dev_ptr);
                    }
                    r9700::k_r9700_pass_msgs_all12<<<dim3(48, B), 576, 0, stream_>>>(
                        bp_bank, nb_bank, cur,
                        reinterpret_cast<const float*>(r9700_->d_core_msg_q.dev_ptr),
                        reinterpret_cast<float*>(r9700_->d_pass_msgs.dev_ptr),
                        reinterpret_cast<int8_t*>(r9700_->d_pass_mq8.dev_ptr),
                        reinterpret_cast<float*>(r9700_->d_pass_msc.dev_ptr),
                        B, D);
                    r9700::launch_r9700_copy_f32(cur, sc_prelude_.dev_ptr, static_cast<size_t>(B) * D, stream_);
                } else {
                    bank_ptrs.clear();
                    n_bank = 0;
                    for (int k = n_prelude_blocks + 1; k < n_blocks; ++k) {
                        if (r9700_v2() && !exact_rows_) {
                            r9700::launch_r9700_copy_f32(sc_bank_[n_bank].dev_ptr, sc_blocks_[k].dev_ptr, static_cast<size_t>(B) * D, stream_);
                        } else {
                            (void)hipMemcpyAsync(sc_bank_[n_bank].dev_ptr, sc_blocks_[k].dev_ptr, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                        }
                        bank_ptrs.push_back(reinterpret_cast<const float*>(sc_bank_[n_bank].dev_ptr));
                        ++n_bank;
                    }
                    if (r9700_v2() && !exact_rows_) {
                        r9700::launch_r9700_copy_f32(sc_bank_out_.dev_ptr, cur, static_cast<size_t>(B) * D, stream_);
                        r9700::launch_r9700_copy_f32(cur, sc_prelude_.dev_ptr, static_cast<size_t>(B) * D, stream_);
                    } else {
                        (void)hipMemcpyAsync(sc_bank_out_.dev_ptr, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                        (void)hipMemcpyAsync(cur, sc_prelude_.dev_ptr, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    }
                }
                n_blocks = n_prelude_blocks;
                blk_ptrs.resize(n_prelude_blocks);
            }
            for (int ip = c_.core_start; ip < c_.core_end; ++ip) {
                if (p_idx > 0) {
                    if (use_pass_msgs_all12) {
                        const size_t ip_rel = static_cast<size_t>(ip - c_.core_start);
                        const size_t slot_base = ip_rel * static_cast<size_t>(B) * 4u;
                        msgs = reinterpret_cast<float*>(r9700_->d_pass_msgs.dev_ptr) + slot_base * 2304u;
                        pass_mq8_ip = reinterpret_cast<const int8_t*>(r9700_->d_pass_mq8.dev_ptr) + slot_base * 2304u;
                        pass_msc_ip = reinterpret_cast<const float*>(r9700_->d_pass_msc.dev_ptr) + slot_base * 72u;
                    } else if (r9700_v2() && !exact_rows_ && B <= 16 && D == 2304) {
                        BlockPtrs12 bp{};
                        const int nb = static_cast<int>(bank_ptrs.size());
                        for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = bank_ptrs[i];
                        r9700::k_r9700_attnres_mix4<<<dim3(4, B), 576, 0, stream_>>>(
                            bp, nb, reinterpret_cast<const float*>(sc_bank_out_.dev_ptr),
                            reinterpret_cast<const float*>(d_msg_queries_[ip].dev_ptr), msgs, B, D);
                    } else {
                        run_attnres(bank_ptrs, reinterpret_cast<const float*>(sc_bank_out_.dev_ptr),
                                    reinterpret_cast<const float*>(d_msg_queries_[ip].dev_ptr), 4, msgs);
                    }
                }
                run_tree_visit(ip, p_idx > 0);
            }
        }
        msgs = reinterpret_cast<float*>(sc_msgs_.dev_ptr);
        pass_mq8_ip = nullptr;
        pass_msc_ip = nullptr;
        for (int ip = c_.core_end; ip < c_.n_phys; ++ip) run_tree_visit(ip, false);

        // Final output norm + tap + Zero-Logits-D2H Batched Unembed Argmax!
        float* h_norm = reinterpret_cast<float*>(sc_h_norm_.dev_ptr);
        const bool fuse_tree_out_q8 = (r9700_v2() && !exact_rows_ && B <= 16 && D == 2304 &&
                                       r9700_->screen_q4_full_vocab > 0 && r9700_->q8_act_cap >= B);
        if (fuse_tree_out_q8) {
            BlockPtrs12 bp{};
            const int nb = static_cast<int>(blk_ptrs.size());
            for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
            r9700::k_r9700_attnres_norm_quant_q8pin<1, 0><<<dim3(1, B), 576, 0, stream_>>>(
                bp, nb, cur, f32_ptr("model.llm.attn_res.output_query"),
                FPtr3{{f32_ptr("model.llm.norm.weight"), nullptr, nullptr}},
                MutFPtr3{{h_norm, nullptr, nullptr}},
                reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr),
                reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr),
                reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr),
                nullptr, B, D, -1, c_.rms_eps);
        } else {
            run_attnres_norm(blk_ptrs, cur, f32_ptr("model.llm.attn_res.output_query"),
                             f32_ptr("model.llm.norm.weight"), h_norm);
        }
        maybe_tap(c_.n_visits, h_norm);
        dbg_hash(192, h_norm, B, D);

        const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
        const int V = c_.vocab_unpadded;
        constexpr int kArgBlks = 256;
        half_t* h_f16 = reinterpret_cast<half_t*>(d_tree_h_f16_.dev_ptr);
        pm(9);
        const bool tree_head_already_q8 = fuse_tree_out_q8;
        if (sampled_mode && r9700_) {
            {
                k_unembed_softcap<<<dim3((V + 7) / 8, (B + 15) / 16), 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, reinterpret_cast<const int32_t*>(sc_want_idx_.dev_ptr),
                    reinterpret_cast<float*>(sc_logits_.dev_ptr), B, V, D, c_.logit_softcap);
                r9700::k_r9700_logits_topk128<<<B, 256, 0, stream_>>>(
                    reinterpret_cast<const float*>(sc_logits_.dev_ptr),
                    reinterpret_cast<float*>(r9700_->d_cand_val.dev_ptr),
                    reinterpret_cast<int32_t*>(r9700_->d_cand_idx.dev_ptr),
                    r9700_->d_cand_fin.dev_ptr, B, V);
            }
        } else if (r9700_v2() && !exact_rows_ && r9700_->screen_q4_full_vocab > 0) {
            launch_r9700_q4_head(h_norm, nullptr, B, /*mode=*/1,
                                 nullptr, nullptr, nullptr,
                                 reinterpret_cast<int32_t*>(d_tree_arg_out_.dev_ptr), nullptr, nullptr, tree_head_already_q8);
        } else {
            k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(h_norm, h_f16, B * D);
            if (B <= 4) {
                k_unembed_argmax_batch_stage1<4><<<kArgBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, h_f16,
                    reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr),
                    B, V, D);
            } else if (B <= 6) {
                k_unembed_argmax_batch_stage1<6><<<kArgBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, h_f16,
                    reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr),
                    B, V, D);
            } else if (B <= 8) {
                k_unembed_argmax_batch_stage1<8><<<kArgBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, h_f16,
                    reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr),
                    B, V, D);
            } else if (B <= 12) {
                k_unembed_argmax_batch_stage1<12><<<kArgBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, h_f16,
                    reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr),
                    B, V, D);
            } else {
                k_unembed_argmax_batch_stage1<16><<<kArgBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, h_f16,
                    reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr),
                    B, V, D);
            }
            k_unembed_argmax_batch_stage2<<<B, 256, 0, stream_>>>(
                reinterpret_cast<const float*>(d_tree_arg_v_.dev_ptr),
                reinterpret_cast<const int32_t*>(d_tree_arg_i_.dev_ptr),
                reinterpret_cast<int32_t*>(d_tree_arg_out_.dev_ptr),
                B, kArgBlks);
        }
        pm(10);

        if (tprof_detail) {
            (void)hipEventSynchronize(pev[10]);
            double sum = 0.0;
            for (int i = 0; i < 8; ++i) sum += p_acc[i];
            float unemb_ms = 0.0f;
            (void)hipEventElapsedTime(&unemb_ms, pev[9], pev[10]);
            std::fprintf(stderr,
                "[TREE-DETAIL] B=%d sum=%.2fms unemb=%.2fms tot=%.2fms | res_ctrl=%.2f qkvrg=%.2f sconv_kv=%.2f attn=%.2f wo_post=%.2f moe_prep=%.2f moe_w13=%.2f moe_w2_post=%.2f\n",
                B, sum, unemb_ms, sum + unemb_ms,
                p_acc[0], p_acc[1], p_acc[2], p_acc[3], p_acc[4], p_acc[5], p_acc[6], p_acc[7]);
            for (int i = 0; i < 11; ++i) (void)hipEventDestroy(pev[i]);
            return true;
        }

        if (!do_tgraph_capture) {
            return true;
        }
        hipGraph_t g = nullptr;
        if (!hip_ok(hipStreamEndCapture(stream_, &g), "tree capture end", err)) return false;
        hipError_t ie = hipGraphInstantiate(&g_exec, g, nullptr, nullptr, 0);
        (void)hipGraphDestroy(g);
        if (!hip_ok(ie, "tree graph instantiate", err)) return false;
        tg_slot = slot;
        tg_gen = kv_gen_sum;
        tg_scB = scratch_B_;
        return hip_ok(hipGraphLaunch(g_exec, stream_), "tree graph launch(first)", err);
    }

    // =================================================================================================
    // AMD Strix Halo (gfx1151) Opt-In Helpers: Q8 Trunk GEMV, WS4 Pass-0 Prune, WS5 1-Graph Greedy &
    // Sampled Tree Speculative Decode, and WS7 PLD Suffix Grafting (ONLY called when halo_ != nullptr!)
    // =================================================================================================
    void launch_halo_q8_gemv(const int8_t* W_q8, const half_t* W_sc,
                             const float* X, float* Y, int M, int N, int K) {
        int8_t* xq = reinterpret_cast<int8_t*>(halo_->d_q8_xq.dev_ptr);
        float*  xd = reinterpret_cast<float*>(halo_->d_q8_xd.dev_ptr);
        const int ng_tot = M * (K >> 5);
        k_halo_q8_quant_x_g32<<<(ng_tot + 255) / 256, 256, 0, stream_>>>(X, xq, xd, M, K);
        const int grid = (N + 7) / 8;
        if (M == 1) {
            k_q8_g32_gemv_halo<1><<<grid, 256, 0, stream_>>>(W_q8, W_sc, xq, xd, Y, M, N, K);
        } else if (M <= 4) {
            k_q8_g32_gemv_halo<4><<<grid, 256, 0, stream_>>>(W_q8, W_sc, xq, xd, Y, M, N, K);
        } else if (M <= 8) {
            k_q8_g32_gemv_halo<8><<<grid, 256, 0, stream_>>>(W_q8, W_sc, xq, xd, Y, M, N, K);
        } else {
            k_q8_g32_gemv_halo<16><<<grid, 256, 0, stream_>>>(W_q8, W_sc, xq, xd, Y, M, N, K);
        }
    }

    void launch_halo_q8_gemm_prefill(
        const int8_t* W_q8, const half_t* W_sc,
        const float* X, float* Y, int M, int N, int K) {
        int8_t* xq = reinterpret_cast<int8_t*>(sc_act_q8_.dev_ptr);
        float*  xd = reinterpret_cast<float*>(sc_act_d_.dev_ptr);
        const int ng_tot = M * (K >> 5);
        k_halo_q8_quant_x_g32<<<(ng_tot + 255) / 256, 256, 0, stream_>>>(X, xq, xd, M, K);
        const dim3 grid((N + 127) / 128, (M + 127) / 128);
        k_q8_g32_gemm_wmma_halo<<<grid, 256, 0, stream_>>>(W_q8, W_sc, xq, xd, Y, M, N, K);
    }

    void launch_halo_q8_qkvrg_split(
        const int8_t* W_q8, const half_t* W_sc,
        const float* q_in, const float* k_in, const float* v_in, bool three_in,
        const float* W_sink, float* q_out, float* r_out, float* g_out,
        float* k_out, float* v_out, float* sinks_out,
        int M, int q_dim, int r_dim, int kv_dim, int n_sink, int K) {
        int8_t* xq = reinterpret_cast<int8_t*>(halo_->d_q8_xq.dev_ptr);
        float*  xd = reinterpret_cast<float*>(halo_->d_q8_xd.dev_ptr);
        const int ng_tot = M * (K >> 5);
        if (three_in) {
            k_halo_q8_quant_x3_g32<<<dim3((ng_tot + 255) / 256, 3), 256, 0, stream_>>>(
                q_in, k_in, v_in, xq, xd, M, K);
        } else {
            k_halo_q8_quant_x_g32<<<(ng_tot + 255) / 256, 256, 0, stream_>>>(q_in, xq, xd, M, K);
        }
        const int tot_n = 2 * q_dim + r_dim + 2 * kv_dim;
        const int ns = (W_sink && sinks_out) ? n_sink : 0;
        const int grid = (tot_n + ns + 7) / 8;
        auto dispatch = [&](auto tag_three) {
            constexpr bool TI = decltype(tag_three)::value;
            if (M == 1) {
                k_q8_g32_qkvrg_split_halo<1, TI><<<grid, 256, 0, stream_>>>(
                    W_q8, W_sc, xq, xd, q_in, W_sink, q_out, r_out, g_out, k_out, v_out, sinks_out,
                    M, q_dim, r_dim, kv_dim, ns, K);
            } else if (M <= 4) {
                k_q8_g32_qkvrg_split_halo<4, TI><<<grid, 256, 0, stream_>>>(
                    W_q8, W_sc, xq, xd, q_in, W_sink, q_out, r_out, g_out, k_out, v_out, sinks_out,
                    M, q_dim, r_dim, kv_dim, ns, K);
            } else if (M <= 8) {
                k_q8_g32_qkvrg_split_halo<8, TI><<<grid, 256, 0, stream_>>>(
                    W_q8, W_sc, xq, xd, q_in, W_sink, q_out, r_out, g_out, k_out, v_out, sinks_out,
                    M, q_dim, r_dim, kv_dim, ns, K);
            } else {
                k_q8_g32_qkvrg_split_halo<16, TI><<<grid, 256, 0, stream_>>>(
                    W_q8, W_sc, xq, xd, q_in, W_sink, q_out, r_out, g_out, k_out, v_out, sinks_out,
                    M, q_dim, r_dim, kv_dim, ns, K);
            }
        };
        if (three_in) dispatch(std::true_type{});
        else          dispatch(std::false_type{});
    }

    void launch_halo_sf4_wo(const Sf4Outlier16Matrix& sm, const float* X, float* Y, int M, int N, int K) {
        half_t* xf16 = reinterpret_cast<half_t*>(halo_->d_sf4_x_f16.dev_ptr);
        float*  xo16 = reinterpret_cast<float*>(halo_->d_sf4_x_o16.dev_ptr);
        const int tot4 = M * (K >> 2);
        k_halo_split_out16_f16<<<dim3((tot4 + 255) / 256, 1), 256, 0, stream_>>>(
            X, nullptr, nullptr, reinterpret_cast<const int32_t*>(halo_->d_wo_cols16.dev_ptr),
            xf16, xo16, M, K, 1);
        const int grid = (N + 7) / 8;
        const uint8_t* wp = sm.d_p.dev_ptr;
        const uint8_t* ws = sm.d_s.dev_ptr;
        const float*   ro = reinterpret_cast<const float*>(sm.d_row_outer.dev_ptr);
        const uint16_t* wo = reinterpret_cast<const uint16_t*>(sm.d_out16.dev_ptr);
        if (M == 1)      k_halo_sf4_out16_gemv<1><<<grid, 256, 0, stream_>>>(wp, ws, ro, wo, xf16, xo16, Y, M, N, K);
        else if (M <= 4) k_halo_sf4_out16_gemv<4><<<grid, 256, 0, stream_>>>(wp, ws, ro, wo, xf16, xo16, Y, M, N, K);
        else if (M <= 8) k_halo_sf4_out16_gemv<8><<<grid, 256, 0, stream_>>>(wp, ws, ro, wo, xf16, xo16, Y, M, N, K);
        else             k_halo_sf4_out16_gemv<16><<<grid, 256, 0, stream_>>>(wp, ws, ro, wo, xf16, xo16, Y, M, N, K);
    }

    void launch_halo_sf4_qkvrg_split(
        const Sf4Outlier16Matrix& sm,
        const float* q_in, const float* k_in, const float* v_in, bool three_in,
        const float* W_sink, float* q_out, float* r_out, float* g_out,
        float* k_out, float* v_out, float* sinks_out,
        int M, int q_dim, int r_dim, int kv_dim, int n_sink, int K) {
        half_t* xf16 = reinterpret_cast<half_t*>(halo_->d_sf4_x_f16.dev_ptr);
        float*  xo16 = reinterpret_cast<float*>(halo_->d_sf4_x_o16.dev_ptr);
        const int tot4 = M * (K >> 2);
        k_halo_split_out16_f16<<<dim3((tot4 + 255) / 256, three_in ? 3 : 1), 256, 0, stream_>>>(
            q_in, three_in ? k_in : nullptr, three_in ? v_in : nullptr,
            reinterpret_cast<const int32_t*>(halo_->d_qkv_cols16.dev_ptr),
            xf16, xo16, M, K, three_in ? 3 : 1);
        const int tot_n = 2 * q_dim + r_dim + 2 * kv_dim;
        const int ns = (W_sink && sinks_out) ? n_sink : 0;
        const int grid = (tot_n + ns + 7) / 8;
        const uint8_t* wp = sm.d_p.dev_ptr;
        const uint8_t* ws = sm.d_s.dev_ptr;
        const float*   ro = reinterpret_cast<const float*>(sm.d_row_outer.dev_ptr);
        const uint16_t* wo = reinterpret_cast<const uint16_t*>(sm.d_out16.dev_ptr);
        auto dispatch = [&](auto tag_three) {
            constexpr bool TI = decltype(tag_three)::value;
            if (M == 1)      k_halo_sf4_out16_qkvrg_split<1, TI><<<grid, 256, 0, stream_>>>(wp, ws, ro, wo, xf16, xo16, q_in, W_sink, q_out, r_out, g_out, k_out, v_out, sinks_out, M, q_dim, r_dim, kv_dim, ns, K);
            else if (M <= 4) k_halo_sf4_out16_qkvrg_split<4, TI><<<grid, 256, 0, stream_>>>(wp, ws, ro, wo, xf16, xo16, q_in, W_sink, q_out, r_out, g_out, k_out, v_out, sinks_out, M, q_dim, r_dim, kv_dim, ns, K);
            else if (M <= 8) k_halo_sf4_out16_qkvrg_split<8, TI><<<grid, 256, 0, stream_>>>(wp, ws, ro, wo, xf16, xo16, q_in, W_sink, q_out, r_out, g_out, k_out, v_out, sinks_out, M, q_dim, r_dim, kv_dim, ns, K);
            else             k_halo_sf4_out16_qkvrg_split<16, TI><<<grid, 256, 0, stream_>>>(wp, ws, ro, wo, xf16, xo16, q_in, W_sink, q_out, r_out, g_out, k_out, v_out, sinks_out, M, q_dim, r_dim, kv_dim, ns, K);
        };
        if (three_in) dispatch(std::true_type{});
        else          dispatch(std::false_type{});
    }

    int dspark_spec_step_halo(
        int slot,
        int32_t anchor_tok,
        int anchor_pos,
        int max_emit,
        bool sampled,
        float temperature,
        int top_k,
        float top_p,
        float min_p,
        uint64_t rng_seed,
        uint64_t rng_offset,
        int32_t* out_emitted,
        int* out_drafted,
        std::string& err) {
        if (!halo_ || !has_dspark_ || max_emit <= 0 || out_emitted == nullptr) return 0;
        if (slot < 0 || slot >= max_slots_ || !slots_[slot].allocated) return 0;
        auto& sl = slots_[slot];
        if (anchor_pos < 1 || sl.dspark_len < anchor_pos || anchor_pos + kTreeMaxM >= sl.max_ctx) return 0;
        if (c_.head_dim > 128 || c_.d_rel > 16 || (c_.rel_extent & 3) != 0) return 0;
        if (static_cast<int>(dspark_qkv_.size()) != dspark_cfg_.n_layers ||
            dspark_qkv_[0].dev_ptr == nullptr || dspark_gu_[0].dev_ptr == nullptr) return 0;
        for (bool ok_l : layer_all_gpu_) if (!ok_l) return 0;

        const int D = dspark_cfg_.hidden;
        const int H = dspark_cfg_.n_head;
        const int KV = dspark_cfg_.n_kv;
        const int hd = dspark_cfg_.head_dim;
        const int kv_dim = KV * hd;
        const int q_dim = H * hd;
        const int inter = dspark_cfg_.inter;
        const int rank = dspark_cfg_.markov_rank;
        const int B_ds = dspark_cfg_.block_size;

        if (!ensure_dspark_scratch(B_ds, D, q_dim, kv_dim, inter, err)) return 0;
        if (!ensure_batch_scratch(kTreeMaxM, err)) return 0;
        if (!ensure_tree_scratch(err)) return 0;

        if (!sl.sconv_snap_k.dev_ptr) {
            const int trunk_kvd = c_.n_kv * c_.head_dim;
            const size_t kv_one = 3u * trunk_kvd * sizeof(uint16_t);
            const size_t h_one  = 3u * c_.hidden * sizeof(uint16_t);
            const size_t kv_rec = 8u * trunk_kvd * sizeof(uint16_t);
            const size_t h_rec  = 8u * c_.hidden * sizeof(uint16_t);
            if (!hip_ok(alloc_gpu_buffer(sl.sconv_snap_k, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma), "halo snap k", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_v, static_cast<size_t>(c_.n_visits) * kv_one, mem_info_.is_uma), "halo snap v", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_attn, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma), "halo snap a", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_snap_mlp, static_cast<size_t>(c_.n_visits) * h_one, mem_info_.is_uma), "halo snap m", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_k, static_cast<size_t>(c_.n_visits) * kv_rec, mem_info_.is_uma), "halo rec k", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_v, static_cast<size_t>(c_.n_visits) * kv_rec, mem_info_.is_uma), "halo rec v", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_attn, static_cast<size_t>(c_.n_visits) * h_rec, mem_info_.is_uma), "halo rec a", err) ||
                !hip_ok(alloc_gpu_buffer(sl.sconv_rec_mlp, static_cast<size_t>(c_.n_visits) * h_rec, mem_info_.is_uma), "halo rec m", err)) {
                return 0;
            }
        }

        const int old_ds_cap = sl.dspark_cap;
        if (!ensure_dspark_slot_cap(sl, anchor_pos + 8, err)) return 0;
        if (!d_ds_k_ptrs_[0].dev_ptr || sl.dspark_cap != old_ds_cap) {
            std::vector<uint16_t*> pt(max_slots_, nullptr);
            for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
                for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_k[il].dev_ptr);
                if (!d_ds_k_ptrs_[il].dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_k_ptrs_[il], max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds k ptrs", err)) return 0;
                (void)hipMemcpyAsync(d_ds_k_ptrs_[il].dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
                for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_v[il].dev_ptr);
                if (!d_ds_v_ptrs_[il].dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_v_ptrs_[il], max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds v ptrs", err)) return 0;
                (void)hipMemcpyAsync(d_ds_v_ptrs_[il].dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
            }
            for (int s = 0; s < max_slots_; ++s) pt[s] = reinterpret_cast<uint16_t*>(slots_[s].dspark_frnn.dev_ptr);
            if (!d_ds_frnn_ptrs_.dev_ptr && !hip_ok(alloc_gpu_buffer(d_ds_frnn_ptrs_, max_slots_ * sizeof(uint16_t*), mem_info_.is_uma), "ds frnn ptrs", err)) return 0;
            (void)hipMemcpyAsync(d_ds_frnn_ptrs_.dev_ptr, pt.data(), max_slots_ * sizeof(uint16_t*), hipMemcpyHostToDevice, stream_);
            ++dspark_ptr_gen_;
        }

        if (sl.tree_cool_rem > 0) {
            --sl.tree_cool_rem;
            sl.dspark_skip_rem = std::max(sl.dspark_skip_rem, 1);
            return 0;
        }

        const bool tprof = (std::getenv("STRATA_HIP_TREE_PROF") && std::atoi(std::getenv("STRATA_HIP_TREE_PROF")) > 0);
        hipEvent_t tev[4]{};
        if (tprof) {
            for (int i = 0; i < 4; ++i) (void)hipEventCreate(&tev[i]);
            (void)hipEventRecord(tev[0], stream_);
        }

        // ---- STAGE 1: On-GPU W=4 Beam Draft (with 115MB INT4 UnembedScreenU4 when enabled -> 0.0000 KLD!) ----
        int32_t* d_hdr = reinterpret_cast<int32_t*>(d_dspark_toks_.dev_ptr);
        const int32_t h_in[2] = {anchor_pos, anchor_tok};
        if (!hip_ok(hipMemcpyAsync(d_hdr, h_in, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream_), "halo beam hdr", err)) return 0;

        const bool use_u4_screen = (halo_->cfg.screen_u4 && halo_->screen_u4.ready && D == 2304);
        hipGraphExec_t& beam_g = use_u4_screen ? halo_->graph_beam_u4_exec : graph_beam_draft_exec_;
        int& beam_s = use_u4_screen ? halo_->beam_u4_slot : beam_graph_slot_;
        uint64_t& beam_gen = use_u4_screen ? halo_->beam_u4_gen : beam_graph_gen_;

        if (beam_g != nullptr && beam_s == slot && beam_gen == dspark_ptr_gen_) {
            if (!hip_ok(hipGraphLaunch(beam_g, stream_), "halo beam graph launch", err)) return 0;
        } else {
            if (beam_g != nullptr) { (void)hipGraphExecDestroy(beam_g); beam_g = nullptr; }
            if (!hip_ok(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal), "halo beam cap begin", err)) return 0;

            const auto& emb_pk = packed_trunk_.at("model.llm.embed.weight");
            k_embed_lookup<<<1, 256, 0, stream_>>>(
                emb_pk.buf.dev_ptr, emb_pk.info.fmt, static_cast<int>(emb_pk.info.rows()),
                f32_ptr("model.llm.embed_norm.weight"),
                d_hdr + 1, nullptr, nullptr,
                reinterpret_cast<float*>(ds_cur_.dev_ptr), 1, D, c_.rms_eps);
            k_fill_dspark_masks<<<((B_ds - 1) * D + 255) / 256, 256, 0, stream_>>>(
                reinterpret_cast<const float*>(dspark_f32_.at("mask_embed").dev_ptr),
                reinterpret_cast<float*>(ds_cur_.dev_ptr) + D, B_ds - 1, D);

            float* cur = reinterpret_cast<float*>(ds_cur_.dev_ptr);
            float* res = reinterpret_cast<float*>(ds_res_.dev_ptr);
            float* h   = reinterpret_cast<float*>(ds_h_.dev_ptr);
            float* q   = reinterpret_cast<float*>(ds_q_.dev_ptr);
            float* kd  = reinterpret_cast<float*>(ds_k_.dev_ptr);
            float* vd  = reinterpret_cast<float*>(ds_v_.dev_ptr);
            float* ao  = reinterpret_cast<float*>(ds_ao_.dev_ptr);
            float* mg  = reinterpret_cast<float*>(ds_mg_.dev_ptr);
            float* qkv_cat = reinterpret_cast<float*>(ds_qkv_.dev_ptr);
            float* gu_cat  = reinterpret_cast<float*>(ds_gu_.dev_ptr);

            for (int il = 0; il < dspark_cfg_.n_layers; ++il) {
                const std::string p = "layers." + std::to_string(il);
                k_rms_norm_rows<<<B_ds, 256, 0, stream_>>>(cur, ds_f32(p + ".input_layernorm.weight"), h, B_ds, D, dspark_cfg_.rms_eps);
                launch_bf16_opt(reinterpret_cast<const uint16_t*>(dspark_qkv_[il].dev_ptr), h, nullptr, qkv_cat, B_ds, q_dim + 2 * kv_dim, D);
                k_dspark_split_qkv_norm_rope<<<dim3(H + 2 * KV, B_ds), 128, 0, stream_>>>(
                    qkv_cat, ds_f32(p + ".self_attn.q_norm.weight"), ds_f32(p + ".self_attn.k_norm.weight"),
                    d_hdr, q, kd, vd, B_ds, H, KV, hd, dspark_cfg_.rms_eps, dspark_cfg_.rope_theta);
                const int swa_w = dspark_cfg_.is_swa[il] ? dspark_cfg_.swa_win : 0;
                k_dspark_block_attn_dyn<<<dim3((H + 3) / 4, B_ds), 128, 0, stream_>>>(
                    q, reinterpret_cast<const uint16_t*>(sl.dspark_k[il].dev_ptr),
                    reinterpret_cast<const uint16_t*>(sl.dspark_v[il].dev_ptr),
                    kd, vd, d_hdr, ao, B_ds, H, KV, swa_w);
                launch_bf16_opt(ds_bf16(p + ".self_attn.o_proj.weight"), ao, nullptr, h, B_ds, D, q_dim);
                k_vec_add<<<(B_ds * D + 255) / 256, 256, 0, stream_>>>(cur, h, cur, B_ds * D);

                k_rms_norm_rows<<<B_ds, 256, 0, stream_>>>(cur, ds_f32(p + ".post_attention_layernorm.weight"), h, B_ds, D, dspark_cfg_.rms_eps);
                launch_bf16_opt(reinterpret_cast<const uint16_t*>(dspark_gu_[il].dev_ptr), h, nullptr, gu_cat, B_ds, 2 * inter, D);
                k_swiglu_split_f32<<<(B_ds * inter + 255) / 256, 256, 0, stream_>>>(gu_cat, mg, B_ds, inter);
                launch_bf16_opt(ds_bf16(p + ".mlp.down_proj.weight"), mg, nullptr, h, B_ds, D, inter);
                k_vec_add<<<(B_ds * D + 255) / 256, 256, 0, stream_>>>(cur, h, cur, B_ds * D);
            }

            k_rms_norm_rows<<<B_ds, 256, 0, stream_>>>(cur, ds_f32("norm.weight"), cur, B_ds, D, dspark_cfg_.rms_eps);
            k_dspark_load_frnn_zero<<<(std::max(D, rank) + 255) / 256, 256, 0, stream_>>>(
                reinterpret_cast<const uint16_t*>(sl.dspark_frnn.dev_ptr), d_hdr,
                res, reinterpret_cast<float*>(d_beam_st_a_.dev_ptr), D, rank);

            const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
            const int V = c_.vocab_unpadded;
            constexpr int kScreenBlks = 256;
            constexpr int kNumCand = kScreenBlks * 2;

            if (use_u4_screen) {
                k5_dspark_base_top2_screen_u4<<<kScreenBlks, 256, 0, stream_>>>(
                    reinterpret_cast<const uint32_t*>(halo_->screen_u4.d_q4.dev_ptr),
                    reinterpret_cast<const half_t*>(halo_->screen_u4.d_sc.dev_ptr),
                    cur + D,
                    reinterpret_cast<float*>(d_dspark_cand_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_dspark_cand_i_.dev_ptr),
                    kBeamMaxSteps, D, V);
            } else {
                k5_dspark_base_top2_screen<<<kScreenBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    cur + D,
                    reinterpret_cast<float*>(d_dspark_cand_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_dspark_cand_i_.dev_ptr),
                    kBeamMaxSteps, D, V);
            }

            BeamTreeNode* d_pool = reinterpret_cast<BeamTreeNode*>(d_beam_pool_.dev_ptr);
            int32_t* d_cnt  = reinterpret_cast<int32_t*>(d_beam_cnt_.dev_ptr);
            int32_t* d_btok = reinterpret_cast<int32_t*>(d_beam_tok_.dev_ptr);
            int32_t* d_bnod = reinterpret_cast<int32_t*>(d_beam_node_.dev_ptr);
            float*   d_blp  = reinterpret_cast<float*>(d_beam_lp_.dev_ptr);
            float*   d_sta  = reinterpret_cast<float*>(d_beam_st_a_.dev_ptr);
            float*   d_stb  = reinterpret_cast<float*>(d_beam_st_b_.dev_ptr);
            float*   d_lat  = reinterpret_cast<float*>(d_beam_lat_.dev_ptr);
            float*   d_cor  = reinterpret_cast<float*>(d_beam_corr_.dev_ptr);
            float*   d_sco  = reinterpret_cast<float*>(d_beam_scores_.dev_ptr);

            k5_beam_init<<<1, 32, 0, stream_>>>(d_hdr, d_pool, d_cnt, d_btok, d_bnod, d_blp);
            for (int step = 1; step <= kBeamMaxSteps; ++step) {
                const int w_in = (step == 1) ? 1 : kBeamW;
                k5_beam_markov_proj_bf16<<<dim3((rank + 7) / 8, w_in), 256, 0, stream_>>>(
                    d_btok, d_sta, d_stb, d_lat,
                    cur + static_cast<size_t>(step) * D, res,
                    ds_f32("markov_head.markov_w1.weight"),
                    ds_bf16("markov_head.rnn_proj.weight"),
                    ds_f32("markov_head.rnn_proj.bias"),
                    D, rank);
                k5_beam_markov_corr_bf16<<<dim3((D + 7) / 8, w_in), 256, 0, stream_>>>(
                    d_lat,
                    ds_bf16("markov_head.hidden_out.weight"),
                    ds_f32("markov_head.hidden_out.bias"),
                    d_cor, D, rank);
                if (use_u4_screen) {
                    k5_beam_cand_scores_exact_base_halo<<<(kNumCand + 7) / 8, 256, 0, stream_>>>(
                        unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                        reinterpret_cast<const int32_t*>(d_dspark_cand_i_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                        cur + static_cast<size_t>(step) * D,
                        d_cor, d_sco, w_in, kNumCand, D, V);
                } else {
                    k5_beam_cand_scores<<<(kNumCand + 7) / 8, 256, 0, stream_>>>(
                        unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                        reinterpret_cast<const float*>(d_dspark_cand_v_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                        reinterpret_cast<const int32_t*>(d_dspark_cand_i_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                        d_cor, d_sco, w_in, kNumCand, D, V);
                }
                k5_beam_select_step<<<1, 256, 0, stream_>>>(
                    d_sco,
                    reinterpret_cast<const int32_t*>(d_dspark_cand_i_.dev_ptr) + static_cast<size_t>(step - 1) * kNumCand,
                    d_stb, d_sta, d_btok, d_bnod, d_blp, d_pool, d_cnt,
                    w_in, kNumCand, step, rank, c_.logit_softcap);
            }

            hipGraph_t g = nullptr;
            if (!hip_ok(hipStreamEndCapture(stream_, &g), "halo beam cap end", err)) return 0;
            hipError_t ie = hipGraphInstantiate(&beam_g, g, nullptr, nullptr, 0);
            (void)hipGraphDestroy(g);
            if (!hip_ok(ie, "halo beam instantiate", err)) return 0;
            beam_s = slot;
            beam_gen = dspark_ptr_gen_;
            if (!hip_ok(hipGraphLaunch(beam_g, stream_), "halo beam launch(first)", err)) return 0;
        }

        if (tprof) (void)hipEventRecord(tev[1], stream_);
        BeamTreeNode h_pool[kTreePoolMax];
        int32_t h_cnt = 0;
        if (!hip_ok(hipMemcpyAsync(h_pool, d_beam_pool_.dev_ptr, sizeof(h_pool), hipMemcpyDeviceToHost, stream_), "halo pool D2H", err) ||
            !hip_ok(hipMemcpyAsync(&h_cnt, d_beam_cnt_.dev_ptr, sizeof(int32_t), hipMemcpyDeviceToHost, stream_), "halo cnt D2H", err) ||
            !hip_ok(hipStreamSynchronize(stream_), "halo draft sync", err)) {
            return 0;
        }
        h_cnt = std::max(1, std::min(h_cnt, kTreePoolMax));

        // ---- STAGE 2: Build M <= 16 Tree + WS7 PLD Suffix Graft + Strix Halo Bayes Cost Sizing ----
        int32_t t_tok[kTreeMaxM]{}, t_par[kTreeMaxM]{}, t_dep[kTreeMaxM]{};
        float   t_prob[kTreeMaxM]{}, t_cond_q[kTreeMaxM]{};
        t_tok[0] = anchor_tok; t_par[0] = -1; t_dep[0] = 0; t_prob[0] = 1.0f; t_cond_q[0] = 1.0f;

        const int max_depth_allowed = std::min(kBeamMaxSteps, max_emit - 1);
        int pool_to_tree[kTreePoolMax];
        for (int i = 0; i < kTreePoolMax; ++i) pool_to_tree[i] = -1;
        pool_to_tree[0] = 0;
        int n_sel = 1;

        while (n_sel < kTreeMaxM) {
            int best_p = -1;
            float best_lp = -1e29f;
            for (int i = 1; i < h_cnt; ++i) {
                if (pool_to_tree[i] >= 0) continue;
                if (h_pool[i].depth > max_depth_allowed) continue;
                const int par_i = h_pool[i].parent;
                if (par_i < 0 || par_i >= h_cnt || pool_to_tree[par_i] < 0) continue;
                if (h_pool[i].cum_lp > best_lp) {
                    best_lp = h_pool[i].cum_lp;
                    best_p = i;
                }
            }
            if (best_p < 0) break;
            const int par_i = h_pool[best_p].parent;
            const float par_lp = (par_i == 0) ? 0.0f : h_pool[par_i].cum_lp;
            pool_to_tree[best_p] = n_sel;
            t_tok[n_sel] = h_pool[best_p].tok;
            t_par[n_sel] = pool_to_tree[par_i];
            t_dep[n_sel] = h_pool[best_p].depth;
            t_prob[n_sel] = std::exp(std::max(-40.0f, std::min(0.0f, h_pool[best_p].cum_lp)));
            t_cond_q[n_sel] = std::exp(std::max(-20.0f, std::min(0.0f, h_pool[best_p].cum_lp - par_lp)));
            ++n_sel;
        }

        // WS7: Prompt Lookup Drafting (n-gram suffix continuation graft, 0.0000 KLD!)
        bool pld_hit = false;
        if (halo_->cfg.pld && slot < static_cast<int>(halo_->pld.size()) && max_depth_allowed >= 1) {
            int32_t pld_cont[8]{};
            const int n_pld = halo_->pld[slot].match_suffix(anchor_pos, anchor_tok, std::min(6, max_depth_allowed), pld_cont);
            if (n_pld > 0) {
                pld_hit = true;
                int cur_n = 0;
                for (int k = 0; k < n_pld && t_dep[cur_n] < max_depth_allowed; ++k) {
                    int found = -1;
                    for (int j = cur_n + 1; j < n_sel; ++j) {
                        if (t_par[j] == cur_n && t_tok[j] == pld_cont[k]) { found = j; break; }
                    }
                    if (found >= 0) {
                        // Boost expected acceptance prior when DSpark AND PLD agree!
                        t_prob[found] = std::max(t_prob[found], t_prob[cur_n] * 0.80f);
                        cur_n = found;
                    } else if (n_sel < kTreeMaxM) {
                        t_tok[n_sel] = pld_cont[k];
                        t_par[n_sel] = cur_n;
                        t_dep[n_sel] = t_dep[cur_n] + 1;
                        t_cond_q[n_sel] = 0.65f;
                        t_prob[n_sel] = t_prob[cur_n] * 0.65f;
                        cur_n = n_sel++;
                    } else {
                        break;
                    }
                }
            }
        }

        // Strix Halo Wave-8 Adaptive Per-Slot EWMA Tree Budget (#681 MoE Expert-Union Law):
        // Keep Prose tight at M<=4 (29 unique experts/visit vs 51.7 at M=8), widen to M<=8 on Code
        // (ewma_acc >= 3.0), and M<=10..12 when PLD hits or ewma_acc >= 4.5 (ToolCall/JSON)!
        const float slot_ewma = (slot < static_cast<int>(halo_->slot_ewma_acc.size())) ? halo_->slot_ewma_acc[slot] : 2.0f;
        const int max_m_cap = halo_->cfg.exact_mode
            ? 12
            : ((pld_hit || slot_ewma >= 3.8f) ? 10 : ((slot_ewma >= 2.3f) ? 8 : 4));
        static const int kCandMsExact[] = {3, 4, 5, 6, 8, 10, 12};
        static const int kCandMsFast[]  = {2, 3, 4, 5, 6, 8, 10};
        const int* cand_ms = halo_->cfg.exact_mode ? kCandMsExact : kCandMsFast;
        const int n_cand_ms = 7;
        int M = 1;
        double best_score = sampled ? 0.88 : (halo_->cfg.exact_mode ? 0.88 : 0.96);
        double chosen_cost_ratio = 1.0;
        const double draft_ratio = halo_->cfg.exact_mode ? 0.0 : 0.16;
        const double slope = 3.8;
        for (int ci = 0; ci < n_cand_ms; ++ci) {
            const int cm = cand_ms[ci];
            if (cm > n_sel || cm > max_m_cap) continue;
            double exp_acc = 1.0;
            for (int i = 1; i < cm; ++i) exp_acc += static_cast<double>(t_prob[i]);
            const double cost = draft_ratio + 1.0 + slope * (1.0 - std::pow(15.0 / 16.0, static_cast<double>(cm)));
            const double score = exp_acc / cost;
            if (score > best_score) {
                best_score = score;
                M = cm;
                chosen_cost_ratio = cost;
            }
        }
        if (M < 2) {
            sl.tree_ema_gain = 0.80f * sl.tree_ema_gain + 0.20f * 0.65f;
            if (sl.tree_ema_gain < 0.82f) sl.tree_cool_rem = 12;
            sl.dspark_skip_rem = std::max(sl.dspark_skip_rem, 1);
            if (tprof) for (int i = 0; i < 4; ++i) (void)hipEventDestroy(tev[i]);
            return 0;
        }

        TreeMetaDev h_tmeta{};
        h_tmeta.base_pos = anchor_pos;
        h_tmeta.slot = slot;
        int max_dep = 0;
        int32_t h_sids[kTreeMaxM], h_pos[kTreeMaxM], h_img[kTreeMaxM];
        for (int m = 0; m < M; ++m) {
            const int a1 = t_par[m];
            const int a2 = (a1 >= 0) ? t_par[a1] : (a1 - 1);
            const int a3 = (a2 >= 0) ? t_par[a2] : (a2 - 1);
            h_tmeta.anc1[m] = a1;
            h_tmeta.anc2[m] = a2;
            h_tmeta.anc3[m] = a3;
            uint32_t msk = (1u << m);
            int p = a1;
            while (p >= 0) { msk |= (1u << p); p = t_par[p]; }
            h_tmeta.mask[m] = msk;
            h_sids[m] = slot;
            h_pos[m] = anchor_pos + t_dep[m];
            h_img[m] = -1;
            max_dep = std::max(max_dep, t_dep[m]);
        }

        for (int d = 0; d <= max_dep; ++d) {
            const int p = anchor_pos + d;
            const int swa_lp = (p % swa_ring_) >> 6;
            const int glb_lp = p >> 6;
            for (int i = 0; i < c_.n_swa_visits; ++i) {
                if (!swa_pools_[i].ensure_page(slot, swa_lp, stream_, err)) return 0;
            }
            for (int i = 0; i < c_.n_global_visits; ++i) {
                if (!glob_pools_[i].ensure_page(slot, glb_lp, stream_, err)) return 0;
            }
        }
        for (auto& p : swa_pools_) if (!p.sync_pt(stream_, err)) return 0;
        for (auto& p : glob_pools_) if (!p.sync_pt(stream_, err)) return 0;

        uint64_t kv_gen_sum = (dspark_ptr_gen_ ^ (r9700_ ? (r9700_attn_tier(sl.seq_len) << 58) : 0ULL)) ^ r9700_scratch_gen_mix();
        for (const auto& p : swa_pools_) kv_gen_sum += p.pool_gen;
        for (const auto& p : glob_pools_) kv_gen_sum += p.pool_gen;
        if (kv_gen_sum != tree_kv_desc_gen_) {
            std::vector<KvVisitDesc> h_descs(c_.n_visits);
            for (int v = 0; v < c_.n_visits; ++v) {
                const int ip = (v < c_.core_start) ? v
                    : ((v < c_.core_start + c_.num_passes * (c_.core_end - c_.core_start))
                        ? (c_.core_start + (v - c_.core_start) % (c_.core_end - c_.core_start))
                        : (c_.core_end + (v - c_.core_start - c_.num_passes * (c_.core_end - c_.core_start))));
                const bool is_swa = c_.is_swa[ip] != 0;
                const VisitKvPool& kvp = is_swa ? swa_pools_[c_.visit_kv_slot[v]] : glob_pools_[c_.visit_kv_slot[v]];
                h_descs[v] = {
                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                    reinterpret_cast<float*>(kvp.k_scales.dev_ptr),
                    reinterpret_cast<float*>(kvp.v_scales.dev_ptr),
                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr),
                    kvp.max_pages_per_slot,
                    is_swa ? swa_ring_ : 0
                };
            }
            if (!hip_ok(hipMemcpyAsync(d_tree_kv_descs_.dev_ptr, h_descs.data(),
                                       h_descs.size() * sizeof(KvVisitDesc), hipMemcpyHostToDevice, stream_),
                        "halo kv descs H2D", err)) return 0;
            tree_kv_desc_gen_ = kv_gen_sum;
        }

        // Upload compact step inputs (100% HIP-Graph-invariant!)
        HaloStepParams h_sp{};
        h_sp.max_emit = std::min(max_emit, 12);
        h_sp.top_k = top_k;
        h_sp.temperature = temperature;
        h_sp.top_p = top_p;
        h_sp.min_p = min_p;
        h_sp.rng_seed = rng_seed;
        h_sp.rng_offset = rng_offset;
        (void)hipMemcpyAsync(d_tree_meta_.dev_ptr, &h_tmeta, sizeof(TreeMetaDev), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_slot_ids_.dev_ptr, h_sids, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_pos_.dev_ptr, h_pos, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_tok_ids_.dev_ptr, t_tok, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(sc_img_idx_.dev_ptr, h_img, M * 4, hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(halo_->d_draft_q.dev_ptr, t_cond_q, M * sizeof(float), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(halo_->d_cum_prior.dev_ptr, t_prob, M * sizeof(float), hipMemcpyHostToDevice, stream_);
        (void)hipMemcpyAsync(halo_->d_step_params.dev_ptr, &h_sp, sizeof(HaloStepParams), hipMemcpyHostToDevice, stream_);

        // ---- STAGE 3+4: ONE Captured HIP Graph (Verify + Visit-17 Prune + Walk + ShortConv/KV/Tap Commit!) ----
        if (!forward_tree_verify_commit_halo(M, slot, kv_gen_sum, sampled, err)) return 0;
        if (tprof) (void)hipEventRecord(tev[2], stream_);

        WinPath16 h_wp{};
        if (!hip_ok(hipMemcpyAsync(&h_wp, halo_->d_win_path.dev_ptr, sizeof(WinPath16), hipMemcpyDeviceToHost, stream_), "halo wp D2H", err) ||
            !hip_ok(hipStreamSynchronize(stream_), "halo verify sync", err)) {
            return 0;
        }

        const int n_acc = std::max(1, std::min(h_wp.n_acc, std::min(max_emit, 12)));
        for (int i = 0; i < n_acc; ++i) out_emitted[i] = h_wp.emitted[i];

        if (halo_->cfg.pld && slot < static_cast<int>(halo_->pld.size())) {
            halo_->pld[slot].record(&anchor_tok, 1, anchor_pos);
            if (n_acc > 1) halo_->pld[slot].record(out_emitted, n_acc - 1, anchor_pos + 1);
        }

        // Async DSpark context commit for the n_acc winning tokens (no sync needed — stays queued on stream_!)
        k_fill_win_slot_pos<<<1, 32, 0, stream_>>>(
            reinterpret_cast<int32_t*>(sc_slot_ids_.dev_ptr),
            reinterpret_cast<int32_t*>(sc_pos_.dev_ptr),
            slot, anchor_pos, n_acc);
        hipGraphExec_t& cg_exec = halo_->graph_ctx16_exec[n_acc];
        if (cg_exec != nullptr && halo_->ctx16_gen[n_acc] == dspark_ptr_gen_ && halo_->ctx16_scratch_B[n_acc] == scratch_B_) {
            (void)hipGraphLaunch(cg_exec, stream_);
        } else {
            if (cg_exec) { (void)hipGraphExecDestroy(cg_exec); cg_exec = nullptr; }
            if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                launch_dspark_ctx_kernels_from(
                    n_acc,
                    reinterpret_cast<const float*>(d_tree_taps_win_[0].dev_ptr),
                    reinterpret_cast<const float*>(d_tree_taps_win_[1].dev_ptr),
                    reinterpret_cast<const float*>(d_tree_taps_win_[2].dev_ptr),
                    reinterpret_cast<const float*>(d_tree_taps_win_[3].dev_ptr));
                hipGraph_t cg = nullptr;
                if (hipStreamEndCapture(stream_, &cg) == hipSuccess) {
                    if (hipGraphInstantiate(&cg_exec, cg, nullptr, nullptr, 0) == hipSuccess) {
                        halo_->ctx16_gen[n_acc] = dspark_ptr_gen_;
                        halo_->ctx16_scratch_B[n_acc] = scratch_B_;
                        (void)hipGraphLaunch(cg_exec, stream_);
                    }
                    (void)hipGraphDestroy(cg);
                }
            } else {
                launch_dspark_ctx_kernels_from(
                    n_acc,
                    reinterpret_cast<const float*>(d_tree_taps_win_[0].dev_ptr),
                    reinterpret_cast<const float*>(d_tree_taps_win_[1].dev_ptr),
                    reinterpret_cast<const float*>(d_tree_taps_win_[2].dev_ptr),
                    reinterpret_cast<const float*>(d_tree_taps_win_[3].dev_ptr));
            }
        }
        if (tprof) {
            (void)hipEventRecord(tev[3], stream_);
            (void)hipEventSynchronize(tev[3]);
            float md = 0, mv = 0, mc = 0;
            (void)hipEventElapsedTime(&md, tev[0], tev[1]);
            (void)hipEventElapsedTime(&mv, tev[1], tev[2]);
            (void)hipEventElapsedTime(&mc, tev[2], tev[3]);
            std::fprintf(stderr, "[HALO-TREE-PROF] pos=%d M=%d(%s) acc=%d tot=%.2fms | draft=%.2f verify+commit=%.2f ctx=%.2f\n",
                         anchor_pos, M, sampled ? "samp" : "grdy", n_acc, md + mv + mc, md, mv, mc);
            for (int i = 0; i < 4; ++i) (void)hipEventDestroy(tev[i]);
        }

        sl.seq_len = anchor_pos + n_acc;
        sl.dspark_len = anchor_pos + n_acc;
        sl.has_snap = true;
        sl.snap_seq_len = anchor_pos;
        sl.sconv_rec_n = n_acc;
        sl.dspark_last_draft = 0;

        if (M >= 2) {
            const float realized = static_cast<float>(n_acc) / static_cast<float>(chosen_cost_ratio);
            sl.tree_ema_gain = 0.80f * sl.tree_ema_gain + 0.20f * realized;
            if (sl.tree_ema_gain < 0.82f) sl.tree_cool_rem = 12;
            if (slot < static_cast<int>(halo_->slot_ewma_acc.size())) {
                halo_->slot_ewma_acc[slot] = 0.75f * halo_->slot_ewma_acc[slot] + 0.25f * static_cast<float>(n_acc);
            }
        }
        if (out_drafted) *out_drafted = M - 1;
        return n_acc;
    }

    // 1-Graph WDDM Verify + Visit-17 Pass-0 Prune + Greedy/Stochastic Walk + Prune-Aware Commit!
    bool forward_tree_verify_commit_halo(int M_in, int slot, uint64_t kv_gen_sum, bool sampled, std::string& err) {
        if (!halo_ || M_in < 1 || M_in > 16) return false;
        const bool use_exact_rows = (halo_->cfg.exact_mode || (!halo_->cfg.trunk_q8 && !halo_->sf4_trunk_ready && exact_verify_enabled_));
        const ExactRowsScope exact_scope(exact_rows_, use_exact_rows);

        const int D = c_.hidden;
        const bool is_fp8 = (default_kv_dtype_ == KvDtype::FP8_E4M3);
        const bool do_prune = (halo_->cfg.pass0_prune && M_in > halo_->cfg.pass0_survive && D <= 2304);
        const int M_surv = do_prune ? halo_->cfg.pass0_survive : M_in;

        hipGraphExec_t& g_exec = sampled ? halo_->graph_sample_exec[M_in] : halo_->graph_greedy_exec[M_in];
        int& g_slot = sampled ? halo_->sample_slot[M_in] : halo_->greedy_slot[M_in];
        int& g_surv = sampled ? halo_->sample_surv[M_in] : halo_->greedy_surv[M_in];
        uint64_t& g_kgen = sampled ? halo_->sample_kv_gen[M_in] : halo_->greedy_kv_gen[M_in];
        int& g_scb = sampled ? halo_->sample_scratch_B[M_in] : halo_->greedy_scratch_B[M_in];

        if (g_exec != nullptr && g_slot == slot && g_surv == M_surv && g_kgen == kv_gen_sum && g_scb == scratch_B_) {
            return hip_ok(hipGraphLaunch(g_exec, stream_), "halo tree graph launch", err);
        }
        if (g_exec != nullptr) { (void)hipGraphExecDestroy(g_exec); g_exec = nullptr; }
        if (!hip_ok(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal), "halo tree cap begin", err)) return false;

        const int q_dim = c_.n_head * c_.head_dim;
        const int kv_dim = c_.n_kv * c_.head_dim;
        const TreeMetaDev* d_tm = reinterpret_cast<const TreeMetaDev*>(d_tree_meta_.dev_ptr);

        int B = M_in;  // dynamically shrinks from M_in -> M_surv right after Visit 17!
        float* cur = reinterpret_cast<float*>(sc_cur_.dev_ptr);
        const auto& emb_pk = packed_trunk_.at("model.llm.embed.weight");
        k_embed_lookup<<<B, 256, 0, stream_>>>(
            emb_pk.buf.dev_ptr, emb_pk.info.fmt, static_cast<int>(emb_pk.info.rows()),
            f32_ptr("model.llm.embed_norm.weight"),
            reinterpret_cast<const int32_t*>(sc_tok_ids_.dev_ptr),
            reinterpret_cast<const int32_t*>(sc_img_idx_.dev_ptr),
            nullptr, cur, B, D, c_.rms_eps);

        const auto& unemb_pk = packed_trunk_.at("model.llm.unembed.weight");
        const int V = c_.vocab_unpadded;
        int prune_visit = 999;
        float* h_norm = reinterpret_cast<float*>(sc_h_norm_.dev_ptr);

        auto maybe_tap = [&](int visit_id, const float* vec) {
            for (int k = 0; k < 4 && k < static_cast<int>(dspark_cfg_.target_visits.size()); ++k) {
                if (dspark_cfg_.target_visits[k] == visit_id) {
                    if (r9700_v2() && !exact_rows_) {
                        r9700::launch_r9700_copy_f32(sc_taps_[k].dev_ptr, vec, static_cast<size_t>(B) * D, stream_);
                    } else {
                        (void)hipMemcpyAsync(sc_taps_[k].dev_ptr, vec, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    }
                }
            }
        };
        auto run_attnres = [&](const std::vector<const float*>& ptrs, const float* cur_p, const float* q_p, int nq, float* out_p) {
            BlockPtrs12 bp{};
            const int nb = static_cast<int>(ptrs.size());
            for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = ptrs[i];
            if (nq == 3) k1_attn_res_mix_multi<3><<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, D);
            else if (nq == 4) k1_attn_res_mix_multi<4><<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, D);
            else k1_attn_res_mix<<<dim3(nq, B), 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, nq, D);
        };
        auto run_attnres_norm = [&](const std::vector<const float*>& ptrs, const float* cur_p, const float* q_p, const float* nw_p, float* out_p) {
            BlockPtrs12 bp{};
            const int nb = static_cast<int>(ptrs.size());
            for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = ptrs[i];
            if ((D & 3) == 0 && D <= 4096) {
                k1_attn_res_mix_norm_fused<<<B, 256, 0, stream_>>>(bp, nb, cur_p, q_p, nw_p, out_p, B, D, c_.rms_eps);
            } else {
                k1_attn_res_mix<<<dim3(1, B), 256, 0, stream_>>>(bp, nb, cur_p, q_p, out_p, B, 1, D);
                k_rms_norm_rows<<<B, 256, 0, stream_>>>(out_p, nw_p, out_p, B, D, c_.rms_eps);
            }
        };

        int n_blocks = 0, n_prelude_blocks = 0, n_bank = 0;
        std::vector<const float*> blk_ptrs, bank_ptrs;

        float* in0   = reinterpret_cast<float*>(sc_in0_.dev_ptr);
        float* in1   = reinterpret_cast<float*>(sc_in1_.dev_ptr);
        float* in2   = reinterpret_cast<float*>(sc_in2_.dev_ptr);
        float* mx3   = reinterpret_cast<float*>(sc_mx3_.dev_ptr);
        float* msgs  = reinterpret_cast<float*>(sc_msgs_.dev_ptr);
        float* q     = reinterpret_cast<float*>(sc_q_.dev_ptr);
        float* k_raw = reinterpret_cast<float*>(sc_k_raw_.dev_ptr);
        float* v_raw = reinterpret_cast<float*>(sc_v_raw_.dev_ptr);
        float* k_cv  = reinterpret_cast<float*>(sc_k_conv_.dev_ptr);
        float* v_cv  = reinterpret_cast<float*>(sc_v_conv_.dev_ptr);
        float* r_raw = reinterpret_cast<float*>(sc_r_raw_.dev_ptr);
        float* rbias = reinterpret_cast<float*>(sc_rel_bias_.dev_ptr);
        float* sinks = reinterpret_cast<float*>(sc_sinks_.dev_ptr);
        float* gatea = reinterpret_cast<float*>(sc_gate_a_.dev_ptr);
        float* k_dyn = reinterpret_cast<float*>(sc_k_dyn_.dev_ptr);
        float* v_dyn = reinterpret_cast<float*>(sc_v_dyn_.dev_ptr);
        float* aout  = reinterpret_cast<float*>(sc_attn_out_.dev_ptr);
        float* oproj = reinterpret_cast<float*>(sc_o_proj_.dev_ptr);
        float* mlpin = reinterpret_cast<float*>(sc_mlp_in_.dev_ptr);
        half_t* mlpf16 = reinterpret_cast<half_t*>(sc_mlp_f16_.dev_ptr);
        float* rlog  = reinterpret_cast<float*>(sc_r_logits_.dev_ptr);
        int32_t* tk_i = reinterpret_cast<int32_t*>(sc_topk_ids_.dev_ptr);
        float*   tk_w = reinterpret_cast<float*>(sc_topk_w_.dev_ptr);
        float* moeout = reinterpret_cast<float*>(sc_moe_out_.dev_ptr);

        int visit = 0;
        auto run_halo_visit = [&](int ip, bool has_msgs, int pass_idx) {
            maybe_tap(visit, cur);
            const std::string p = "model.llm.layers." + std::to_string(ip);
            const bool is_swa = c_.is_swa[ip] != 0;
            const int kv_slot = c_.visit_kv_slot[visit];

            float* q_in = in0;
            float* k_in = in1;
            float* v_in = in2;
            bool attn_norm_done = false;
            bool r9700_qkv_already_quant = false;
            const bool r9700_qkv_nq =
                (r9700_v2() && !exact_rows_ && B <= 16 && D == 2304 &&
                 r9700_->q8_trunk_ready && ip < static_cast<int>(r9700_->q8_qkvrg.size()) && r9700_->q8_qkvrg[ip].ready);
            const bool batch3_ctrl = (has_msgs && B <= 16 && (D & 3) == 0);
            bool r9700_ctrl_rms_done = false;
            bool r9700_ctrl_q8_packed = false;
            const bool r9700_use_ctrl_q8 = (r9700_v2() && !exact_rows_ && r9700_->q8_ctrl_ready &&
                                            B <= 16 && D == 2304 && ip >= c_.core_start && ip < c_.core_end);
            if (r9700_qkv_nq && !has_msgs) {
                int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                const int pin_col = r9700_->q8_qkvrg[ip].pin_col;
                if (ip > 0) {
                    const float* q_res = f32_ptr("model.llm.attn_res.attn_queries." + std::to_string(ip - 1));
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    if (is_swa) {
                        r9700::k_r9700_attnres_norm_quant_q8pin<1, 0><<<dim3(1, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res, FPtr3{{f32_ptr(p + ".attn_norm.weight"), nullptr, nullptr}},
                            MutFPtr3{{in0, nullptr, nullptr}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                        k_in = in0; v_in = in0;
                    } else {
                        r9700::k_r9700_attnres_norm_quant_q8pin<3, 0><<<dim3(3, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res,
                            FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}},
                            MutFPtr3{{in0, in1, in2}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                    }
                } else {
                    if (is_swa) {
                        r9700::k_r9700_rms_norm_quant_q8pin<1, 0><<<dim3(1, B), 256, 0, stream_>>>(
                            FPtr3{{cur, nullptr, nullptr}}, FPtr3{{f32_ptr(p + ".attn_norm.weight"), nullptr, nullptr}},
                            MutFPtr3{{in0, nullptr, nullptr}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                        k_in = in0; v_in = in0;
                    } else {
                        r9700::k_r9700_rms_norm_quant_q8pin<3, 0><<<dim3(3, B), 256, 0, stream_>>>(
                            FPtr3{{cur, cur, cur}},
                            FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}},
                            MutFPtr3{{in0, in1, in2}}, xq, xs, xp, nullptr, B, D, pin_col, c_.rms_eps);
                    }
                }
                attn_norm_done = true;
                r9700_qkv_already_quant = true;
            } else if (ip > 0) {
                const float* q_res = f32_ptr("model.llm.attn_res.attn_queries." + std::to_string(ip - 1));
                if (has_msgs && r9700_use_ctrl_q8 && r9700_qkv_nq) {
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    int8_t* cq8 = reinterpret_cast<int8_t*>(r9700_->d_ctrl_cin_q8.dev_ptr);
                    float*  csc = reinterpret_cast<float*>(r9700_->d_ctrl_cin_sc.dev_ptr);
                    if (is_swa) {
                        r9700::k_r9700_attnres_and_ctrl_q8<3, true><<<dim3(3, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, nullptr, nullptr}}, msgs, 0, cq8, csc, B, D);
                    } else {
                        r9700::k_r9700_attnres_and_ctrl_q8<3, false><<<dim3(3, B), 576, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, in1, in2}}, msgs, 0, cq8, csc, B, D);
                    }
                    r9700_ctrl_q8_packed = true;
                } else if (has_msgs && batch3_ctrl && r9700_v2() && !exact_rows_ && D == 2304) {
                    BlockPtrs12 bp{};
                    const int nb = static_cast<int>(blk_ptrs.size());
                    for (int i = 0; i < nb && i < 12; ++i) bp.p[i] = blk_ptrs[i];
                    float* ic3 = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
                    float* im3 = ic3 + 3 * B;
                    if (is_swa) {
                        r9700::k_r9700_attnres_and_ctrl_rms<3, true><<<dim3(3, B), 256, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, nullptr, nullptr}}, msgs, 0, ic3, im3, B, D);
                    } else {
                        r9700::k_r9700_attnres_and_ctrl_rms<3, false><<<dim3(3, B), 256, 0, stream_>>>(
                            bp, nb, cur, q_res, MutFPtr3{{in0, in1, in2}}, msgs, 0, ic3, im3, B, D);
                    }
                    r9700_ctrl_rms_done = true;
                } else if (is_swa) {
                    if (!has_msgs) {
                        run_attnres_norm(blk_ptrs, cur, q_res, f32_ptr(p + ".attn_norm.weight"), in0);
                        k_in = in0; v_in = in0; attn_norm_done = true;
                    } else {
                        run_attnres(blk_ptrs, cur, q_res, 1, in0);
                        if (!batch3_ctrl) {
                            (void)hipMemcpyAsync(in1, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                            (void)hipMemcpyAsync(in2, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                        }
                    }
                } else {
                    run_attnres(blk_ptrs, cur, q_res, 3, mx3);
                    k_split_attnres3<<<(B * D + 255) / 256, 256, 0, stream_>>>(mx3, in0, in1, in2, B, D);
                }
            } else {
                q_in = in0;
                if (!is_swa || has_msgs) {
                    (void)hipMemcpyAsync(in0, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    (void)hipMemcpyAsync(in1, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    (void)hipMemcpyAsync(in2, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                }
            }

            float* ctrl_inv_c = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
            float* ctrl_inv_m = ctrl_inv_c + B;
            float* ctrl_gate  = ctrl_inv_m + B;
            auto run_loop_ctrl_one = [&](float* target_in, int msg_ch, const std::string& cp, bool skip_rms = false) {
                if (!skip_rms) {
                    k1_loop_ctrl_rms<<<B, 256, 0, stream_>>>(target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, B, D);
                }
                const bool is_bf = trunk_bf16_.count(cp + ".down_weight") > 0;
                if (is_bf) {
                    if ((B <= 4 || exact_rows_) && (D & 3) == 0) {
                        k1_loop_ctrl_down_hiocc<true><<<dim3(c_.gate_rank, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, bf16_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_down<true><<<dim3((c_.gate_rank + 7) / 8, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, bf16_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    }
                    if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64 && (c_.gate_rank & 7) == 0) {
                        FPtr3 sp1{{target_in, nullptr, nullptr}};
                        MutFPtr3 dp1{{target_in, nullptr, nullptr}};
                        Ptr3 wg1{{bf16_ptr(cp + ".gain_weight"), nullptr, nullptr}};
                        Ptr3 wf1{{bf16_ptr(cp + ".forget_weight"), nullptr, nullptr}};
                        r9700::k_r9700_loop_ctrl_up_fast<true, 1><<<dim3((D + 63) / 64, B, 1), 256, 0, stream_>>>(
                            sp1, msgs, msg_ch, ctrl_gate, wg1, wf1, dp1, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_up<true><<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_gate, bf16_ptr(cp + ".gain_weight"), bf16_ptr(cp + ".forget_weight"), target_in, B, D, c_.gate_rank);
                    }
                } else {
                    if ((B <= 4 || exact_rows_) && (D & 3) == 0) {
                        k1_loop_ctrl_down_hiocc<false><<<dim3(c_.gate_rank, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, f32_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_down<false><<<dim3((c_.gate_rank + 7) / 8, B), 256, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_inv_c, ctrl_inv_m, f32_ptr(cp + ".down_weight"), ctrl_gate, B, D, c_.gate_rank);
                    }
                    if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64) {
                        FPtr3 sp1{{target_in, nullptr, nullptr}};
                        MutFPtr3 dp1{{target_in, nullptr, nullptr}};
                        Ptr3 wg1{{f32_ptr(cp + ".gain_weight"), nullptr, nullptr}};
                        Ptr3 wf1{{f32_ptr(cp + ".forget_weight"), nullptr, nullptr}};
                        r9700::k_r9700_loop_ctrl_up_fast<false, 1><<<dim3((D + 63) / 64, B, 1), 256, 0, stream_>>>(
                            sp1, msgs, msg_ch, ctrl_gate, wg1, wf1, dp1, B, D, c_.gate_rank);
                    } else {
                        k1_loop_ctrl_up<false><<<dim3((D + 63) / 64, B), 64, 0, stream_>>>(
                            target_in, msgs, 4, msg_ch, ctrl_gate, f32_ptr(cp + ".gain_weight"), f32_ptr(cp + ".forget_weight"), target_in, B, D, c_.gate_rank);
                    }
                }
            };

            if (has_msgs) {
                const char* cnames[3] = {"attn", "k", "v"};
                const std::string c0 = p + ".controllers." + cnames[0];
                const std::string c1 = p + ".controllers." + cnames[1];
                const std::string c2 = p + ".controllers." + cnames[2];
                const bool all_bf = (trunk_bf16_.count(c0 + ".down_weight") > 0 &&
                                     trunk_bf16_.count(c1 + ".down_weight") > 0 &&
                                     trunk_bf16_.count(c2 + ".down_weight") > 0);
                const bool all_f32 = (trunk_bf16_.count(c0 + ".down_weight") == 0 &&
                                      trunk_bf16_.count(c1 + ".down_weight") == 0 &&
                                      trunk_bf16_.count(c2 + ".down_weight") == 0);
                if (!exact_rows_ && D <= 2304 && c_.gate_rank <= 64 && (D & 3) == 0 && (all_bf || all_f32)) {
                    // Wave-7 Fusion 4: Collapse 3x loop_ctrl (rms + down + up) + rms_norm3 -> 1 single launch!
                    if (is_swa) q_in = mx3;
                    FPtr3 src_p = is_swa ? FPtr3{{in0, in0, in0}} : FPtr3{{in0, in1, in2}};
                    MutFPtr3 dst_p{{q_in, in1, in2}};
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    if (all_bf) {
                        Ptr3 wd{{bf16_ptr(c0 + ".down_weight"), bf16_ptr(c1 + ".down_weight"), bf16_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{bf16_ptr(c0 + ".gain_weight"), bf16_ptr(c1 + ".gain_weight"), bf16_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{bf16_ptr(c0 + ".forget_weight"), bf16_ptr(c1 + ".forget_weight"), bf16_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_fused_norm_halo<true><<<dim3(3, B), 256, 0, stream_>>>(
                            src_p, msgs, 0, wd, wg, wf, nw_p, dst_p, B, D, c_.gate_rank, c_.rms_eps);
                    } else {
                        Ptr3 wd{{f32_ptr(c0 + ".down_weight"), f32_ptr(c1 + ".down_weight"), f32_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{f32_ptr(c0 + ".gain_weight"), f32_ptr(c1 + ".gain_weight"), f32_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{f32_ptr(c0 + ".forget_weight"), f32_ptr(c1 + ".forget_weight"), f32_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_fused_norm_halo<false><<<dim3(3, B), 256, 0, stream_>>>(
                            src_p, msgs, 0, wd, wg, wf, nw_p, dst_p, B, D, c_.gate_rank, c_.rms_eps);
                    }
                    attn_norm_done = true;
                } else if (batch3_ctrl && (all_bf || all_f32)) {
                    if (is_swa) q_in = mx3;
                    FPtr3 src_p = is_swa ? FPtr3{{in0, in0, in0}} : FPtr3{{in0, in1, in2}};
                    MutFPtr3 dst_p{{q_in, in1, in2}};
                    float* ic3 = reinterpret_cast<float*>(sc_ctrl_tmp_.dev_ptr);
                    float* im3 = ic3 + 3 * B;
                    float* gt3 = im3 + 3 * B;
                    if (!r9700_ctrl_rms_done) {
                        k1_loop_ctrl_rms3<<<dim3(3, B), 256, 0, stream_>>>(src_p, msgs, ic3, im3, B, D);
                    }
                    if (all_bf) {
                        Ptr3 wd{{bf16_ptr(c0 + ".down_weight"), bf16_ptr(c1 + ".down_weight"), bf16_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{bf16_ptr(c0 + ".gain_weight"), bf16_ptr(c1 + ".gain_weight"), bf16_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{bf16_ptr(c0 + ".forget_weight"), bf16_ptr(c1 + ".forget_weight"), bf16_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_down_hiocc3<true><<<dim3(c_.gate_rank, B, 3), 256, 0, stream_>>>(
                            src_p, msgs, ic3, im3, wd, gt3, B, D, c_.gate_rank);
                        if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64 && (c_.gate_rank & 7) == 0) {
                            if (r9700_qkv_nq && D == 2304 && r9700_->d_sync_cnt.dev_ptr && r9700_->d_ctrl_ss.dev_ptr) {
                                FPtr3 nw_p = is_swa
                                    ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                                    : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                                r9700::k_r9700_loop_ctrl_up_norm_quant<true, 3, 0><<<dim3(36, B, 3), 256, 0, stream_>>>(
                                    src_p, msgs, 0, gt3, wg, wf, dst_p, nw_p,
                                    reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr),
                                    reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr),
                                    reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr),
                                    nullptr, reinterpret_cast<float*>(r9700_->d_ctrl_ss.dev_ptr),
                                    reinterpret_cast<uint32_t*>(r9700_->d_sync_cnt.dev_ptr),
                                    B, D, c_.gate_rank, r9700_->q8_qkvrg[ip].pin_col, c_.rms_eps);
                                attn_norm_done = true;
                                r9700_qkv_already_quant = true;
                            } else {
                                r9700::k_r9700_loop_ctrl_up_fast<true, 3><<<dim3((D + 63) / 64, B, 3), 256, 0, stream_>>>(
                                    src_p, msgs, 0, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                            }
                        } else {
                            k1_loop_ctrl_up3<true><<<dim3((D + 63) / 64, B, 3), 64, 0, stream_>>>(
                                src_p, msgs, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        }
                    } else {
                        Ptr3 wd{{f32_ptr(c0 + ".down_weight"), f32_ptr(c1 + ".down_weight"), f32_ptr(c2 + ".down_weight")}};
                        Ptr3 wg{{f32_ptr(c0 + ".gain_weight"), f32_ptr(c1 + ".gain_weight"), f32_ptr(c2 + ".gain_weight")}};
                        Ptr3 wf{{f32_ptr(c0 + ".forget_weight"), f32_ptr(c1 + ".forget_weight"), f32_ptr(c2 + ".forget_weight")}};
                        k1_loop_ctrl_down_hiocc3<false><<<dim3(c_.gate_rank, B, 3), 256, 0, stream_>>>(
                            src_p, msgs, ic3, im3, wd, gt3, B, D, c_.gate_rank);
                        if (r9700_v2() && !exact_rows_ && c_.gate_rank <= 64) {
                            r9700::k_r9700_loop_ctrl_up_fast<false, 3><<<dim3((D + 63) / 64, B, 3), 256, 0, stream_>>>(
                                src_p, msgs, 0, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        } else {
                            k1_loop_ctrl_up3<false><<<dim3((D + 63) / 64, B, 3), 64, 0, stream_>>>(
                                src_p, msgs, gt3, wg, wf, dst_p, B, D, c_.gate_rank);
                        }
                    }
                } else {
                    if (batch3_ctrl && is_swa) {
                        (void)hipMemcpyAsync(in1, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                        (void)hipMemcpyAsync(in2, in0, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    }
                    float* ins[3] = {in0, in1, in2};
                    for (int j = 0; j < 3; ++j) run_loop_ctrl_one(ins[j], j, p + ".controllers." + cnames[j]);
                }
            }

            if (!attn_norm_done) {
                if (has_msgs && r9700_qkv_nq) {
                    int8_t* xq = reinterpret_cast<int8_t*>(r9700_->d_x_q8_pin.dev_ptr);
                    float*  xs = reinterpret_cast<float*>(r9700_->d_x_sc_pin.dev_ptr);
                    float*  xp = reinterpret_cast<float*>(r9700_->d_x_pin_v.dev_ptr);
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    r9700::k_r9700_rms_norm_quant_q8pin<3, 0><<<dim3(3, B), 256, 0, stream_>>>(
                        FPtr3{{q_in, in1, in2}}, nw_p, MutFPtr3{{q_in, in1, in2}},
                        xq, xs, xp, nullptr, B, D, r9700_->q8_qkvrg[ip].pin_col, c_.rms_eps);
                    r9700_qkv_already_quant = true;
                } else if (has_msgs && (D & 3) == 0) {
                    MutFPtr3 io_p{{q_in, in1, in2}};
                    FPtr3 nw_p = is_swa
                        ? FPtr3{{f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight"), f32_ptr(p + ".attn_norm.weight")}}
                        : FPtr3{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    k_rms_norm_rows3<<<dim3(3, B), 256, 0, stream_>>>(io_p, nw_p, B, D, c_.rms_eps);
                } else if (is_swa) {
                    const float* an = f32_ptr(p + ".attn_norm.weight");
                    k_rms_norm_rows<<<B, 256, 0, stream_>>>((ip == 0 && !has_msgs) ? cur : in0, an, in0, B, D, c_.rms_eps);
                    if (!has_msgs) { k_in = in0; v_in = in0; }
                } else {
                    MutFPtr3 io_p{{in0, in1, in2}};
                    FPtr3 nw_p{{f32_ptr(p + ".q_input_norm.weight"), f32_ptr(p + ".k_input_norm.weight"), f32_ptr(p + ".v_input_norm.weight")}};
                    k_rms_norm_rows3<<<dim3(3, B), 256, 0, stream_>>>(io_p, nw_p, B, D, c_.rms_eps);
                }
            }
            (void)r9700_qkv_already_quant;

            const int r_dim = c_.n_head * c_.d_rel;
            bool sink_done = false;
            const bool sink_is_f32 = (trunk_bf16_.count(p + ".attn.attn_sink_proj.weight") == 0);
            const bool use_sf4_qkv = (halo_->sf4_trunk_ready && !exact_rows_ &&
                                      ip < static_cast<int>(halo_->sf4_qkvrg.size()) && halo_->sf4_qkvrg[ip].ready);
            const bool use_q8_qkv = (!use_sf4_qkv && halo_->cfg.trunk_q8 && !exact_rows_ &&
                                     ip < static_cast<int>(halo_->q8_qkvrg.size()) && halo_->q8_qkvrg[ip].ready);
            if (use_sf4_qkv) {
                const bool three_in = (has_msgs || !is_swa);
                const float* w_sink = sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr;
                launch_halo_sf4_qkvrg_split(
                    halo_->sf4_qkvrg[ip], q_in, k_in, v_in, three_in, w_sink,
                    q, r_raw, gatea, k_raw, v_raw, sinks,
                    B, q_dim, r_dim, kv_dim, c_.n_head, D);
                if (sink_is_f32) sink_done = true;
            } else if (use_q8_qkv) {
                // Wave-7 Fusion 1: Single-launch Q8_G32 QKVRG + direct split + fused FP32 attn_sink_proj!
                const auto& qm = halo_->q8_qkvrg[ip];
                const bool three_in = (has_msgs || !is_swa);
                const float* w_sink = sink_is_f32 ? f32_ptr(p + ".attn.attn_sink_proj.weight") : nullptr;
                launch_halo_q8_qkvrg_split(
                    reinterpret_cast<const int8_t*>(qm.d_q8.dev_ptr),
                    reinterpret_cast<const half_t*>(qm.d_sc.dev_ptr),
                    q_in, k_in, v_in, three_in, w_sink,
                    q, r_raw, gatea, k_raw, v_raw, sinks,
                    B, q_dim, r_dim, kv_dim, c_.n_head, D);
                if (sink_is_f32) sink_done = true;
            } else if (trunk_qkvrg_[ip].dev_ptr != nullptr) {
                const uint16_t* w_cat = reinterpret_cast<const uint16_t*>(trunk_qkvrg_[ip].dev_ptr);
                float* cat_out = reinterpret_cast<float*>(sc_qkvrg_out_.dev_ptr);
                if (!has_msgs && is_swa) {
                    const int tot_n = 2 * q_dim + r_dim + 2 * kv_dim;
                    launch_bf16_opt(w_cat, q_in, nullptr, cat_out, B, tot_n, D);
                    k_split_qkvrg<<<dim3(((tot_n >> 2) + 255) / 256, B), 256, 0, stream_>>>(
                        cat_out, q, r_raw, gatea, k_raw, v_raw, B, q_dim, r_dim, kv_dim, tot_n);
                } else {
                    const int qrg_n = 2 * q_dim + r_dim;
                    launch_bf16_opt(w_cat, q_in, nullptr, cat_out, B, qrg_n, D);
                    k_split_qkvrg<<<dim3(((qrg_n >> 2) + 255) / 256, B), 256, 0, stream_>>>(
                        cat_out, q, r_raw, gatea, nullptr, nullptr, B, q_dim, r_dim, kv_dim, qrg_n);
                    launch_bf16_opt(w_cat + static_cast<size_t>(qrg_n) * D, k_in, nullptr, k_raw, B, kv_dim, D);
                    launch_bf16_opt(w_cat + static_cast<size_t>(qrg_n + kv_dim) * D, v_in, nullptr, v_raw, B, kv_dim, D);
                }
            } else {
                launch_trunk_linear(p + ".attn.wq_du.weight", q_in, q, B, q_dim, D);
                launch_trunk_linear(p + ".attn.wk_dv.weight", k_in, k_raw, B, kv_dim, D);
                launch_trunk_linear(p + ".attn.wv_dv.weight", v_in, v_raw, B, kv_dim, D);
                launch_trunk_linear(p + ".attn.wr_du.weight", q_in, r_raw, B, r_dim, D);
                launch_trunk_linear(p + ".attn.gate_attn.weight", q_in, gatea, B, q_dim, D);
            }
            if (!sink_done) {
                if (exact_rows_ && B >= 2 && sink_is_f32 && trunk_qkvrg_[ip].dev_ptr != nullptr && D <= 4096 && (D & 7) == 0) {
                    launch_f32_sink_rows_exact(f32_ptr(p + ".attn.attn_sink_proj.weight"), q_in, sinks, B, c_.n_head, D, stream_);
                } else {
                    launch_trunk_linear(p + ".attn.attn_sink_proj.weight", q_in, sinks, B, c_.n_head, D);
                }
            }
            if (!is_swa) {
                launch_trunk_linear(p + ".attn.k_sconv.weight_proj", k_in, k_dyn, B, c_.n_kv * 4, D);
                launch_trunk_linear(p + ".attn.v_sconv.weight_proj", v_in, v_dyn, B, c_.n_kv * 4, D);
            }

            const size_t kv_vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(kv_dim) * sizeof(uint16_t);
            const size_t kv_trec_st = static_cast<size_t>(kTreeMaxM) * static_cast<size_t>(kv_dim);
            // Wave-7 Fusion 2: Bit-exact K+V ShortConv4 pair in 1 launch (-48 launches/step in Exact & Fast!)
            k2_shortconv4_kv_pair_tree_halo<<<dim3((kv_dim + 255) / 256, B, 2), 256, 0, stream_>>>(
                k_raw, v_raw,
                reinterpret_cast<const float*>(static_sconv_.at(p + ".k_sconv").dev_ptr),
                reinterpret_cast<const float*>(static_sconv_.at(p + ".v_sconv").dev_ptr),
                is_swa ? nullptr : k_dyn, is_swa ? nullptr : v_dyn, d_tm,
                reinterpret_cast<const uint16_t*>(d_sconv_k_all_.dev_ptr + visit * kv_vstride),
                reinterpret_cast<const uint16_t*>(d_sconv_v_all_.dev_ptr + visit * kv_vstride),
                reinterpret_cast<uint16_t*>(d_tree_rec_k_.dev_ptr) + visit * kv_trec_st,
                reinterpret_cast<uint16_t*>(d_tree_rec_v_.dev_ptr) + visit * kv_trec_st,
                k_cv, v_cv, B, kv_dim, c_.n_kv);

            const int32_t* pos_dev = reinterpret_cast<const int32_t*>(sc_pos_.dev_ptr);
            const std::string q_sc_k = p + ".attn.q_l2_clip.scale";
            const std::string r_sc_k = p + ".attn.rel_l2_clip.scale";
            const int q_sc_stride = (trunk_f32_.at(q_sc_k).bytes >= static_cast<size_t>(c_.n_head) * c_.head_dim * 4) ? c_.head_dim : 0;
            const int r_sc_stride = (trunk_f32_.at(r_sc_k).bytes >= static_cast<size_t>(c_.n_head) * c_.d_rel * 4) ? c_.d_rel : 0;
            half_t* tk_v = reinterpret_cast<half_t*>(d_tree_k_.dev_ptr) + visit * kv_trec_st;
            half_t* tv_v = reinterpret_cast<half_t*>(d_tree_v_.dev_ptr) + visit * kv_trec_st;
            k2_qrkv_treestore_relpos_fused<<<dim3(2 * c_.n_head + 2 * c_.n_kv, B), 128, 0, stream_>>>(
                q, f32_ptr(q_sc_k), q_sc_stride,
                r_raw, f32_ptr(r_sc_k), r_sc_stride,
                f32_ptr(p + ".attn.rel_logits_proj.proj"), rbias,
                k_cv, v_cv, pos_dev, tk_v, tv_v,
                !is_swa, c_.qk_l2_clip, c_.rel_l2_clip, c_.rms_eps,
                B, c_.n_head, c_.n_kv, c_.head_dim, c_.d_rel, c_.rel_extent);

            VisitKvPool& kvp = is_swa ? swa_pools_[kv_slot] : glob_pools_[kv_slot];
            const int swa_w = is_swa ? c_.swa_win : 0;
            const int swa_r = is_swa ? swa_ring_ : 0;
            if (exact_rows_ && !is_fp8) {
                float* sp_part = reinterpret_cast<float*>(sc_splitkv_part_.dev_ptr);
                k3_flash_tree_splitkv_part<<<dim3(c_.n_head, B, 4), 256, 0, stream_>>>(
                    q, rbias, sinks, d_tm, pos_dev,
                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, tk_v, tv_v,
                    sp_part, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
                k3_flash_splitkv_reduce<4><<<dim3(c_.n_head, B), 32, 0, stream_>>>(sp_part, gatea, aout, B, c_.n_head);
            } else if (is_fp8) {
                k3_flash_swa_gqa_tree<true><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                    q, gatea, rbias, sinks, d_tm, pos_dev,
                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr,
                    reinterpret_cast<const float*>(kvp.k_scales.dev_ptr), reinterpret_cast<const float*>(kvp.v_scales.dev_ptr),
                    tk_v, tv_v, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
            } else {
                k3_flash_swa_gqa_tree<false><<<dim3(c_.n_head, B), 128, 0, stream_>>>(
                    q, gatea, rbias, sinks, d_tm, pos_dev,
                    reinterpret_cast<const int32_t*>(kvp.d_pt.dev_ptr), kvp.max_pages_per_slot,
                    kvp.k_pool.dev_ptr, kvp.v_pool.dev_ptr, nullptr, nullptr,
                    tk_v, tv_v, aout, B, c_.n_head, c_.n_kv, swa_w, swa_r, c_.rel_extent);
            }

            if (halo_->sf4_trunk_ready && !exact_rows_ &&
                ip < static_cast<int>(halo_->sf4_wo.size()) && halo_->sf4_wo[ip].ready) {
                launch_halo_sf4_wo(halo_->sf4_wo[ip], aout, oproj, B, D, q_dim);
            } else if (halo_->cfg.trunk_q8 && !exact_rows_ &&
                ip < static_cast<int>(halo_->q8_wo.size()) && halo_->q8_wo[ip].ready) {
                const auto& qm = halo_->q8_wo[ip];
                launch_halo_q8_gemv(reinterpret_cast<const int8_t*>(qm.d_q8.dev_ptr),
                                    reinterpret_cast<const half_t*>(qm.d_sc.dev_ptr),
                                    aout, oproj, B, D, q_dim);
            } else {
                launch_trunk_linear(p + ".attn.wo_ud.weight", aout, oproj, B, D, q_dim);
            }
            const size_t h_vstride = static_cast<size_t>(max_slots_) * 3u * static_cast<size_t>(D) * sizeof(uint16_t);
            const size_t h_trec_st = static_cast<size_t>(kTreeMaxM) * static_cast<size_t>(D);
            // Wave-7 Fusion 3A: Bit-exact attn_sconv + block_save/overwrite OR cur_add in 1 launch!
            float* save_blk = nullptr;
            if (ip % c_.block_size == 0) {
                save_blk = reinterpret_cast<float*>(sc_blocks_[n_blocks].dev_ptr);
                blk_ptrs.push_back(save_blk);
                ++n_blocks;
            }
            k2_shortconv4_tree_post_halo<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                oproj, reinterpret_cast<const float*>(static_sconv_.at(p + ".attn_sconv").dev_ptr),
                d_tm, reinterpret_cast<const uint16_t*>(d_sconv_attn_all_.dev_ptr + visit * h_vstride),
                reinterpret_cast<uint16_t*>(d_tree_rec_attn_.dev_ptr) + visit * h_trec_st,
                cur, save_blk, B, D);

            if (!has_msgs) {
                run_attnres_norm(blk_ptrs, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)),
                                 f32_ptr(p + ".mlp_norm.weight"), mlpin);
            } else {
                run_attnres(blk_ptrs, cur, f32_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip)), 1, mlpin);
                const std::string cm = p + ".controllers.mlp";
                const bool m_bf = trunk_bf16_.count(cm + ".down_weight") > 0;
                if (!exact_rows_ && D <= 2304 && c_.gate_rank <= 64 && (D & 3) == 0) {
                    // Wave-7 Fusion 4B: Collapse MLP loop_ctrl (rms+down+up) + mlp_norm -> 1 launch!
                    FPtr3 src_m{{mlpin, mlpin, mlpin}};
                    MutFPtr3 dst_m{{mlpin, mlpin, mlpin}};
                    FPtr3 nw_m{{f32_ptr(p + ".mlp_norm.weight"), nullptr, nullptr}};
                    if (m_bf) {
                        Ptr3 wd{{bf16_ptr(cm + ".down_weight"), nullptr, nullptr}};
                        Ptr3 wg{{bf16_ptr(cm + ".gain_weight"), nullptr, nullptr}};
                        Ptr3 wf{{bf16_ptr(cm + ".forget_weight"), nullptr, nullptr}};
                        k1_loop_ctrl_fused_norm_halo<true><<<dim3(1, B), 256, 0, stream_>>>(
                            src_m, msgs, 3, wd, wg, wf, nw_m, dst_m, B, D, c_.gate_rank, c_.rms_eps);
                    } else {
                        Ptr3 wd{{f32_ptr(cm + ".down_weight"), nullptr, nullptr}};
                        Ptr3 wg{{f32_ptr(cm + ".gain_weight"), nullptr, nullptr}};
                        Ptr3 wf{{f32_ptr(cm + ".forget_weight"), nullptr, nullptr}};
                        k1_loop_ctrl_fused_norm_halo<false><<<dim3(1, B), 256, 0, stream_>>>(
                            src_m, msgs, 3, wd, wg, wf, nw_m, dst_m, B, D, c_.gate_rank, c_.rms_eps);
                    }
                } else {
                    run_loop_ctrl_one(mlpin, 3, cm);
                    k_rms_norm_rows<<<B, 256, 0, stream_>>>(mlpin, f32_ptr(p + ".mlp_norm.weight"), mlpin, B, D, c_.rms_eps);
                }
            }

            const bool use_direct_moe = (B <= 6 || exact_rows_);
            const bool fused_router_f16 = ((D & 3) == 0);
            if (!exact_rows_ && fused_router_f16 && D <= 2304 && c_.n_experts == 128) {
                // Wave-7 Fusion 5: Single-launch Router Gate GEMV + F16 cast + Top-K (-48 launches/step!)
                const bool g_bf = trunk_bf16_.count(p + ".mlp.gate.weight") > 0;
                if (g_bf) {
                    k_halo_router_topk_f16_fused<true><<<B, 256, 0, stream_>>>(
                        bf16_ptr(p + ".mlp.gate.weight"), f32_ptr(p + ".mlp.gate.bias"),
                        mlpin, mlpf16, tk_i, tk_w, B, D, c_.top_k, c_.route_scale);
                } else {
                    k_halo_router_topk_f16_fused<false><<<B, 256, 0, stream_>>>(
                        f32_ptr(p + ".mlp.gate.weight"), f32_ptr(p + ".mlp.gate.bias"),
                        mlpin, mlpf16, tk_i, tk_w, B, D, c_.top_k, c_.route_scale);
                }
            } else {
                if (B >= 8 && !exact_rows_ && trunk_bf16_.count(p + ".mlp.gate.weight") > 0 &&
                    mem_info_.gen != AmdGen::Rdna2 && mem_info_.gen != AmdGen::Unknown) {
                    launch_bf16_opt(bf16_ptr(p + ".mlp.gate.weight"), mlpin, nullptr, rlog, B, c_.n_experts, D);
                } else {
                    launch_f32_linear(f32_ptr(p + ".mlp.gate.weight"), mlpin, nullptr, rlog, B, c_.n_experts, D, stream_, mem_info_.gen);
                }
                if (fused_router_f16) {
                    k4_moe_router_topk_f16<<<B, 128, 0, stream_>>>(
                        rlog, f32_ptr(p + ".mlp.gate.bias"), mlpin, mlpf16, tk_i, tk_w, B, D, c_.top_k, c_.route_scale);
                } else {
                    k4_moe_router_topk<<<B, 128, 0, stream_>>>(rlog, f32_ptr(p + ".mlp.gate.bias"), tk_i, tk_w, B, c_.top_k, c_.route_scale);
                }
            }
            // Opt-in Turbo only: Pass 1 & 2 tail expert skip (<= 6% mass), STRICTLY OFF in Exact & default Fast!
            if (halo_->cfg.turbo_tail_skip && !halo_->cfg.exact_mode && pass_idx >= 1) {
                k_halo_turbo_tail_skip<<<B, 32, 0, stream_>>>(tk_i, tk_w, B, c_.top_k, 0.06f);
            }

            const GpuExpertDesc* d_exps = reinterpret_cast<const GpuExpertDesc*>(d_layer_exps_[ip].dev_ptr);
            if (B >= 2 && B <= 16 && halo_->d_active_eids.dev_ptr != nullptr) {
                // Wave-6 Compact Active-Expert Deduplicated Grouped-MoE GEMV:
                // Streams each unique active expert strictly ONCE across all m_e tree nodes (0 duplicate
                // expert reads, 0 empty WGs, 100% BIT-IDENTICAL to k_moe_direct in Exact AND Fast modes!)
                int32_t* d_off = reinterpret_cast<int32_t*>(sc_exp_off_.dev_ptr);
                int32_t* d_btk = reinterpret_cast<int32_t*>(sc_bucket_tok_.dev_ptr);
                int32_t* d_s2b = reinterpret_cast<int32_t*>(sc_slotk_bidx_.dev_ptr);
                int32_t* d_act_eids = reinterpret_cast<int32_t*>(halo_->d_active_eids.dev_ptr);
                half_t*  d_act = reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr);
                float*   d_by  = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);
                k_moe_build_buckets_compact_halo<<<1, 128, 0, stream_>>>(
                    tk_i, d_off, d_btk, d_s2b, d_act_eids, B, c_.top_k);
                if (!fused_router_f16) k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                const int max_u = std::min(c_.n_experts, B * c_.top_k);
                k_halo_moe_grouped_gemv_w13_situ<<<dim3((c_.inter + 3) / 4, max_u), 256, 0, stream_>>>(
                    d_exps, d_off, d_btk, d_act_eids, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                k_halo_moe_grouped_gemv_w2<<<dim3((D + 7) / 8, max_u), 256, 0, stream_>>>(
                    d_exps, d_off, d_act_eids, d_act, d_by, D, c_.inter);
                k_moe_reduce_buckets<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                    d_by, d_s2b, tk_w, moeout, B, c_.top_k, D);
            } else if (use_direct_moe) {
                if (!fused_router_f16) k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                k_moe_direct_w13_situ<<<dim3((c_.inter + 3) / 4, B * c_.top_k), 256, 0, stream_>>>(
                    d_exps, tk_i, mlpf16, reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr),
                    B, c_.top_k, D, c_.inter, c_.situ_beta, c_.situ_lb);
                float* y_part = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);
                k_moe_direct_w2_par<<<dim3((D + 7) / 8, B * c_.top_k), 256, 0, stream_>>>(
                    d_exps, tk_i, reinterpret_cast<const half_t*>(sc_moe_act_.dev_ptr),
                    y_part, B, c_.top_k, D, c_.inter);
                k_moe_direct_reduce<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                    y_part, tk_w, moeout, B, c_.top_k, D);
            } else {
                int32_t* d_off = reinterpret_cast<int32_t*>(sc_exp_off_.dev_ptr);
                int32_t* d_btk = reinterpret_cast<int32_t*>(sc_bucket_tok_.dev_ptr);
                int32_t* d_s2b = reinterpret_cast<int32_t*>(sc_slotk_bidx_.dev_ptr);
                half_t*  d_act = reinterpret_cast<half_t*>(sc_moe_act_.dev_ptr);
                float*   d_by  = reinterpret_cast<float*>(sc_bucket_y_.dev_ptr);
                k_moe_build_buckets<<<1, 128, 0, stream_>>>(tk_i, d_off, d_btk, d_s2b, B, c_.top_k);
                if (!fused_router_f16) k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(mlpin, mlpf16, B * D);
                const dim3 g13((2 * c_.inter + 127) / 128, c_.n_experts, 1);
                const dim3 g2((D + 127) / 128, c_.n_experts, 1);
                k_moe_grouped_w13_situ_wmma<<<g13, 256, 0, stream_>>>(
                    d_exps, d_off, d_btk, mlpf16, d_act, D, c_.inter, c_.situ_beta, c_.situ_lb);
                k_moe_grouped_w2_wmma<<<g2, 256, 0, stream_>>>(
                    d_exps, d_off, d_act, d_by, D, c_.inter);
                k_moe_reduce_buckets<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                    d_by, d_s2b, tk_w, moeout, B, c_.top_k, D);
            }

            // Wave-7 Fusion 3B: Bit-exact mlp_sconv + residual add into cur in 1 launch (-48 launches/step!)
            k2_shortconv4_tree_post_halo<<<dim3((D + 255) / 256, B), 256, 0, stream_>>>(
                moeout, reinterpret_cast<const float*>(static_sconv_.at(p + ".mlp_sconv").dev_ptr),
                d_tm, reinterpret_cast<const uint16_t*>(d_sconv_mlp_all_.dev_ptr + visit * h_vstride),
                reinterpret_cast<uint16_t*>(d_tree_rec_mlp_.dev_ptr) + visit * h_trec_st,
                cur, nullptr, B, D);
            ++visit;
        };

        // Execute Prelude (0..5) + Core Pass 0 (6..17) at B = M_in
        for (int ip = 0; ip < c_.core_start; ++ip) run_halo_visit(ip, false, 0);
        (void)hipMemcpyAsync(sc_prelude_.dev_ptr, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
        n_prelude_blocks = n_blocks;

        for (int p_idx = 0; p_idx < c_.num_passes; ++p_idx) {
            if (p_idx == 1 && do_prune) {
                // WS4: Visit-17 Lossless Causal Subtree Compaction (M_in -> M_survive, 0.000000 KLD!)
                BlockPtrs8Mut bmut{};
                for (int k = 0; k < n_blocks && k < 8; ++k) bmut.p[k] = reinterpret_cast<float*>(sc_blocks_[k].dev_ptr);
                float* tap0_p = (!dspark_cfg_.target_visits.empty() && dspark_cfg_.target_visits[0] < visit)
                    ? reinterpret_cast<float*>(sc_taps_[0].dev_ptr) : nullptr;
                k_tree_pass0_prune_halo<<<1, 256, 0, stream_>>>(
                    cur, reinterpret_cast<float*>(sc_prelude_.dev_ptr), bmut, n_blocks, tap0_p,
                    reinterpret_cast<int32_t*>(sc_pos_.dev_ptr),
                    reinterpret_cast<int32_t*>(sc_tok_ids_.dev_ptr),
                    reinterpret_cast<TreeMetaDev*>(d_tree_meta_.dev_ptr),
                    reinterpret_cast<float*>(halo_->d_draft_q.dev_ptr),
                    reinterpret_cast<const float*>(halo_->d_cum_prior.dev_ptr),
                    reinterpret_cast<int32_t*>(halo_->d_orig_node_map.dev_ptr),
                    f32_ptr("model.llm.norm.weight"),
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    D, M_in, M_surv, c_.rms_eps);
                prune_visit = visit;  // 18
                B = M_surv;
            }
            if (p_idx > 0) {
                bank_ptrs.clear();
                n_bank = 0;
                for (int k = n_prelude_blocks + 1; k < n_blocks; ++k) {
                    (void)hipMemcpyAsync(sc_bank_[n_bank].dev_ptr, sc_blocks_[k].dev_ptr, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                    bank_ptrs.push_back(reinterpret_cast<const float*>(sc_bank_[n_bank].dev_ptr));
                    ++n_bank;
                }
                (void)hipMemcpyAsync(sc_bank_out_.dev_ptr, cur, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                (void)hipMemcpyAsync(cur, sc_prelude_.dev_ptr, static_cast<size_t>(B) * D * 4, hipMemcpyDeviceToDevice, stream_);
                n_blocks = n_prelude_blocks;
                blk_ptrs.resize(n_prelude_blocks);
            }
            for (int ip = c_.core_start; ip < c_.core_end; ++ip) {
                if (p_idx > 0) {
                    run_attnres(bank_ptrs, reinterpret_cast<const float*>(sc_bank_out_.dev_ptr),
                                reinterpret_cast<const float*>(d_msg_queries_[ip].dev_ptr), 4, msgs);
                }
                run_halo_visit(ip, p_idx > 0, p_idx);
            }
        }
        for (int ip = c_.core_end; ip < c_.n_phys; ++ip) run_halo_visit(ip, false, c_.num_passes);

        // Final output norm + tap3 + Unembed + On-GPU Greedy/Stochastic Walk -> WinPath16!
        run_attnres_norm(blk_ptrs, cur, f32_ptr("model.llm.attn_res.output_query"),
                         f32_ptr("model.llm.norm.weight"), h_norm);
        maybe_tap(c_.n_visits, h_norm);

        constexpr int kArgBlks = 256;
        half_t* h_f16 = reinterpret_cast<half_t*>(d_tree_h_f16_.dev_ptr);
        k_f32_to_f16<<<(B * D + 255) / 256, 256, 0, stream_>>>(h_norm, h_f16, B * D);

        if (!sampled) {
            if (B <= 4) {
                k_unembed_argmax_batch_stage1<4><<<kArgBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, h_f16, reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr), B, V, D);
            } else if (B <= 6) {
                k_unembed_argmax_batch_stage1<6><<<kArgBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, h_f16, reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr), B, V, D);
            } else if (B <= 8) {
                k_unembed_argmax_batch_stage1<8><<<kArgBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, h_f16, reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr), B, V, D);
            } else if (B <= 12) {
                k_unembed_argmax_batch_stage1<12><<<kArgBlks, 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, h_f16, reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr), B, V, D);
            } else {
                k6_tree_unembed_top1_per_blk_halo<<<dim3(kArgBlks, B), 256, 0, stream_>>>(
                    unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                    h_norm, h_f16, reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                    reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr), B, V, D, 0.0f);
            }
            k_unembed_argmax_batch_stage2<<<B, 256, 0, stream_>>>(
                reinterpret_cast<const float*>(d_tree_arg_v_.dev_ptr),
                reinterpret_cast<const int32_t*>(d_tree_arg_i_.dev_ptr),
                reinterpret_cast<int32_t*>(d_tree_arg_out_.dev_ptr), B, kArgBlks);
            k_tree_walk_greedy_halo<<<1, 32, 0, stream_>>>(
                d_tm, reinterpret_cast<const int32_t*>(sc_tok_ids_.dev_ptr),
                reinterpret_cast<const int32_t*>(d_tree_arg_out_.dev_ptr),
                reinterpret_cast<const HaloStepParams*>(halo_->d_step_params.dev_ptr),
                B, reinterpret_cast<WinPath16*>(halo_->d_win_path.dev_ptr));
        } else {
            k6_tree_unembed_top1_per_blk_halo<<<dim3(kArgBlks, B), 256, 0, stream_>>>(
                unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                h_norm, h_f16, reinterpret_cast<float*>(d_tree_arg_v_.dev_ptr),
                reinterpret_cast<int32_t*>(d_tree_arg_i_.dev_ptr), B, V, D, c_.logit_softcap);
            k6_tree_verify_stochastic_walk_halo<<<1, 256, 0, stream_>>>(
                d_tm, reinterpret_cast<const int32_t*>(sc_tok_ids_.dev_ptr),
                reinterpret_cast<const float*>(halo_->d_draft_q.dev_ptr),
                reinterpret_cast<const float*>(d_tree_arg_v_.dev_ptr),
                reinterpret_cast<const int32_t*>(d_tree_arg_i_.dev_ptr),
                h_norm, unemb_pk.buf.dev_ptr, unemb_pk.info.fmt, static_cast<int>(unemb_pk.info.rows()),
                D, c_.logit_softcap,
                reinterpret_cast<const HaloStepParams*>(halo_->d_step_params.dev_ptr),
                B, reinterpret_cast<WinPath16*>(halo_->d_win_path.dev_ptr));
        }

        // Prune-aware ShortConv + Paged KV + Taps Commit INSIDE THE SAME 1-GRAPH (ZERO mid-step host sync!)
        auto& sl = slots_[slot];
        const WinPath16* d_wp = reinterpret_cast<const WinPath16*>(halo_->d_win_path.dev_ptr);
        const int32_t* d_omap = do_prune ? reinterpret_cast<const int32_t*>(halo_->d_orig_node_map.dev_ptr) : nullptr;
        k_sconv_commit_tree16_pruned_pair<<<dim3((kv_dim + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
            reinterpret_cast<uint16_t*>(d_sconv_k_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_snap_k.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_rec_k.dev_ptr),
            reinterpret_cast<const uint16_t*>(d_tree_rec_k_.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_v_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_snap_v.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_rec_v.dev_ptr),
            reinterpret_cast<const uint16_t*>(d_tree_rec_v_.dev_ptr),
            d_wp, d_omap, prune_visit, 8, slot, max_slots_, c_.n_visits, kv_dim);
        k_sconv_commit_tree16_pruned_pair<<<dim3((D + 255) / 256, c_.n_visits), 256, 0, stream_>>>(
            reinterpret_cast<uint16_t*>(d_sconv_attn_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_snap_attn.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_rec_attn.dev_ptr),
            reinterpret_cast<const uint16_t*>(d_tree_rec_attn_.dev_ptr),
            reinterpret_cast<uint16_t*>(d_sconv_mlp_all_.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_snap_mlp.dev_ptr),
            reinterpret_cast<uint16_t*>(sl.sconv_rec_mlp.dev_ptr),
            reinterpret_cast<const uint16_t*>(d_tree_rec_mlp_.dev_ptr),
            d_wp, d_omap, prune_visit, 8, slot, max_slots_, c_.n_visits, D);
        if (is_fp8) {
            k3_kv_commit_tree16_pruned_all<true><<<dim3(8, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr),
                reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                d_wp, d_tm, d_omap, prune_visit, slot, c_.n_visits, kv_dim);
        } else {
            k3_kv_commit_tree16_pruned_all<false><<<dim3(8, c_.n_visits), 256, 0, stream_>>>(
                reinterpret_cast<const KvVisitDesc*>(d_tree_kv_descs_.dev_ptr),
                reinterpret_cast<const half_t*>(d_tree_k_.dev_ptr),
                reinterpret_cast<const half_t*>(d_tree_v_.dev_ptr),
                d_wp, d_tm, d_omap, prune_visit, slot, c_.n_visits, kv_dim);
        }
        k_gather_tree16_taps4<<<dim3((D + 255) / 256, 8), 256, 0, stream_>>>(
            reinterpret_cast<const float*>(sc_taps_[0].dev_ptr),
            reinterpret_cast<const float*>(sc_taps_[1].dev_ptr),
            reinterpret_cast<const float*>(sc_taps_[2].dev_ptr),
            reinterpret_cast<const float*>(sc_taps_[3].dev_ptr),
            reinterpret_cast<float*>(d_tree_taps_win_[0].dev_ptr),
            reinterpret_cast<float*>(d_tree_taps_win_[1].dev_ptr),
            reinterpret_cast<float*>(d_tree_taps_win_[2].dev_ptr),
            reinterpret_cast<float*>(d_tree_taps_win_[3].dev_ptr),
            d_wp, D);

        hipGraph_t g = nullptr;
        if (!hip_ok(hipStreamEndCapture(stream_, &g), "halo tree cap end", err)) return false;
        hipError_t ie = hipGraphInstantiate(&g_exec, g, nullptr, nullptr, 0);
        (void)hipGraphDestroy(g);
        if (!hip_ok(ie, "halo tree instantiate", err)) return false;
        g_slot = slot;
        g_surv = M_surv;
        g_kgen = kv_gen_sum;
        g_scb = scratch_B_;
        return hip_ok(hipGraphLaunch(g_exec, stream_), "halo tree graph launch(first)", err);
    }

    void invalidate_graph() {
        if (df2_) df2_->drop_graph();   // the drafter's graph holds scratch pointers of the GEMM hook
        if (graph_exec_) {
            (void)hipGraphExecDestroy(graph_exec_);
            graph_exec_ = nullptr;
        }
        for (int b = 0; b <= 8; ++b) {
            if (graph_verify_exec_[b]) {
                (void)hipGraphExecDestroy(graph_verify_exec_[b]);
                graph_verify_exec_[b] = nullptr;
            }
            vgraph_slot_[b] = -1;
            vgraph_need_taps_[b] = false;
            vgraph_kv_gen_[b] = 0;
            vgraph_scratch_B_[b] = 0;
        }
        for (int k = 0; k < 8; ++k) {
            if (graph_dspark_exec_[k]) {
                (void)hipGraphExecDestroy(graph_dspark_exec_[k]);
                graph_dspark_exec_[k] = nullptr;
            }
            ds_graph_slot_[k] = -1;
            ds_graph_gen_[k] = 0;
        }
        if (graph_beam_draft_exec_) {
            (void)hipGraphExecDestroy(graph_beam_draft_exec_);
            graph_beam_draft_exec_ = nullptr;
        }
        beam_graph_slot_ = -1;
        beam_graph_gen_ = 0;
        for (int b = 0; b <= 12; ++b) {
            if (graph_tree_verify_exec_[b]) {
                (void)hipGraphExecDestroy(graph_tree_verify_exec_[b]);
                graph_tree_verify_exec_[b] = nullptr;
            }
            tgraph_slot_[b] = -1;
            tgraph_kv_gen_[b] = 0;
            tgraph_scratch_B_[b] = 0;
        }
        for (int k = 0; k <= 8; ++k) {
            if (graph_tree_ctx_exec_[k]) {
                (void)hipGraphExecDestroy(graph_tree_ctx_exec_[k]);
                graph_tree_ctx_exec_[k] = nullptr;
            }
            tctx_graph_gen_[k] = 0;
            tctx_graph_B_[k] = 0;
        }
        tree_kv_desc_gen_ = 0;
        graph_B_ = 0;
        graph_kv_gen_ = 0;
        graph_scratch_B_ = 0;
        if (r9700_) r9700_->invalidate_graphs();
        if (halo_) halo_->invalidate_graphs();
    }

    // Strix Halo SF4 trunk / Coda transcode: true for the layers whose output the drafter taps (5, 11, 17, 23). They keep their shipped format.
    // STRATA_INK_STRIXHALO_SF4_TAPS=1 puts them in 4-bit too (the owner's first version; measurement only).
    static bool halo_sf4_keeps_layer(int il) {
        static const bool taps_4bit = [] { const char* e = std::getenv("STRATA_INK_STRIXHALO_SF4_TAPS"); return e && e[0] == '1'; }();
        return !taps_4bit && (il == 5 || il == 11 || il == 17 || il == 23);
    }

    // R9700 FP8 trunk / FP8 MoE and the drafter-tapped layers (5, 11, 17, 23: the layers whose output DFlash 2 / DSpark reads). They keep their shipped format, except in a step of a
    // multi-slot batch with more than 16 rows (the C17..C64 decode rows): a lone request (rows from one slot) keeps exact taps, also on a --parallel 64 server.
    // STRATA_INK_R9700_FP8_TAPS=1 puts the tapped layers in FP8 everywhere (the owner's first version; measurement only).
    // p620 11-27: C64 serve 285 -> 360 tok/s e2e, 360 -> 462 steady; KLD at width 64 0.0110 prose / 0.0099 code against 0.0098 / 0.0092 for the default, floor 0.0055 / 0.0047.
    static bool r9700_tap_layer(int il) { return il == 5 || il == 11 || il == 17 || il == 23; }
    static bool r9700_taps_fp8_env() {
        static const bool v = [] { const char* e = std::getenv("STRATA_INK_R9700_FP8_TAPS"); return e && e[0] == '1'; }();
        return v;
    }
    // may the step's tapped layers run in FP8? (rows > 16 from at least two slots, or Q8+per32-FP8 v2 path, or explicit switch)
    bool r9700_taps_fp8_rows_ok(const StepBatch& batch) const {
        static const int env_override = [] {
            const char* e = std::getenv("STRATA_INK_R9700_FP8_TAPS");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        if (env_override == 1) return true;
        if (env_override == 0) return false;
        if (r9700_v2() && r9700_->q8_trunk_ready && r9700_->cfg.kcoal_moe) return true;
        if (max_slots_ <= 16 || batch.n_tokens <= 16) return false;
        for (int b = 1; b < batch.n_tokens; ++b) if (batch.slot_ids[b] != batch.slot_ids[0]) return true;
        return false;
    }
    bool r9700_fp8_keeps_layer(int il) const { return r9700_tap_layer(il) && !r9700_taps_fp8_now_; }
    std::unordered_set<const void*> r9700_tap_ws_;   // bf16 weight pointers of the tapped layers that were also converted to FP8 (only with more than 16 slots)
    bool r9700_taps_fp8_now_ = false;

    void cleanup() {
        invalidate_graph();
        if (r9700_) {
            r9700_->release();
            r9700_.reset();
        }
        halo_.reset();
        if (df2_) { df2_->free_all(); df2_.reset(); }
        has_df2_ = false;
        hybrid_.release();
        blaslt_.release();
        if (peer_stream_ || ev_g1_done_ || peer_expert_gpu_arena_.dev_ptr || !peer_d_layer_exps_.empty() || peer_scratch_B_ > 0) {
            if (gpu1_id_ >= 0) (void)hipSetDevice(gpu1_id_);
            if (peer_stream_) {
                (void)hipStreamSynchronize(peer_stream_);
                (void)hipStreamDestroy(peer_stream_);
                peer_stream_ = nullptr;
            }
            if (ev_g1_done_) { (void)hipEventDestroy(ev_g1_done_); ev_g1_done_ = nullptr; }
            for (auto& b : peer_d_layer_exps_) free_gpu_buffer(b);
            peer_d_layer_exps_.clear();
            free_gpu_buffer(peer_expert_gpu_arena_);
            free_gpu_buffer(peer_sc_mlp_f16_); free_gpu_buffer(peer_sc_topk_ids_); free_gpu_buffer(peer_sc_topk_w_);
            free_gpu_buffer(peer_sc_moe_act_); free_gpu_buffer(peer_sc_moe_out_);
            free_gpu_buffer(peer_sc_exp_off_); free_gpu_buffer(peer_sc_exp_cur_);
            free_gpu_buffer(peer_sc_bucket_tok_); free_gpu_buffer(peer_sc_slotk_bidx_); free_gpu_buffer(peer_sc_bucket_y_);
            peer_scratch_B_ = 0;
            if (gpu0_id_ >= 0) (void)hipSetDevice(gpu0_id_);
        }
        if (ev_g0_to_g1_) { (void)hipEventDestroy(ev_g0_to_g1_); ev_g0_to_g1_ = nullptr; }
        free_gpu_buffer(sc_peer_moe_out_);
        if (h_ep_x_f16_) { (void)hipHostFree(h_ep_x_f16_); h_ep_x_f16_ = nullptr; }
        if (h_ep_ids_)   { (void)hipHostFree(h_ep_ids_);   h_ep_ids_ = nullptr; }
        if (h_ep_ws_)    { (void)hipHostFree(h_ep_ws_);    h_ep_ws_ = nullptr; }
        if (h_ep_y1_)    { (void)hipHostFree(h_ep_y1_);    h_ep_y1_ = nullptr; }
        peer_expert_gpu_offset_.clear();
        layer_all_ep2_.clear();
        ep2_active_ = false;
        ep2_p2p_ = false;
        if (stream_) {
            (void)hipStreamSynchronize(stream_);
            (void)hipStreamDestroy(stream_);
            stream_ = nullptr;
        }
        for (auto& sl : slots_) sl.release();
        slots_.clear();
        for (auto& ck : ckpts_) ck.release();
        ckpts_.clear();
        for (auto& p : swa_pools_) p.release();
        for (auto& p : glob_pools_) p.release();
        swa_pools_.clear(); glob_pools_.clear();
        free_gpu_buffer(d_sconv_k_all_); free_gpu_buffer(d_sconv_v_all_);
        free_gpu_buffer(d_sconv_attn_all_); free_gpu_buffer(d_sconv_mlp_all_);
        for (auto& b : trunk_qkvrg_) free_gpu_buffer(b);
        trunk_qkvrg_.clear();
        for (auto& kv : trunk_bf16_) free_gpu_buffer(kv.second);
        for (auto& kv : trunk_f32_) free_gpu_buffer(kv.second);
        for (auto& kv : packed_trunk_) free_gpu_buffer(kv.second.buf);
        for (auto& kv : static_sconv_) free_gpu_buffer(kv.second);
        for (auto& b : d_msg_queries_) free_gpu_buffer(b);
        for (auto& b : dspark_qkv_) free_gpu_buffer(b);
        for (auto& b : dspark_gu_) free_gpu_buffer(b);
        dspark_qkv_.clear(); dspark_gu_.clear();
        for (auto& kv : dspark_bf16_) free_gpu_buffer(kv.second);
        for (auto& kv : dspark_f32_) free_gpu_buffer(kv.second);
        for (auto& b : d_layer_exps_) free_gpu_buffer(b);
        trunk_bf16_.clear(); trunk_f32_.clear(); packed_trunk_.clear();
        static_sconv_.clear(); d_msg_queries_.clear(); dspark_bf16_.clear(); dspark_f32_.clear();
        d_layer_exps_.clear(); h_layer_exps_.clear();
        adj_dir_.clear();
        free_gpu_buffer(expert_gpu_arena_); free_gpu_buffer(d_exp_stage_);
        free_gpu_buffer(d_exp_w13_f16_); free_gpu_buffer(d_exp_w2_f16_);
        free_gpu_buffer(d_dspark_state_); free_gpu_buffer(d_dspark_state2_); free_gpu_buffer(d_dspark_latent_);
        free_gpu_buffer(d_dspark_corr_); free_gpu_buffer(d_dspark_toks_);
        free_gpu_buffer(d_dspark_blk_v_); free_gpu_buffer(d_dspark_blk_i_);
        free_gpu_buffer(d_dspark_cand_v_); free_gpu_buffer(d_dspark_cand_i_);
        free_gpu_buffer(ds_cur_); free_gpu_buffer(ds_res_); free_gpu_buffer(ds_h_);
        free_gpu_buffer(ds_q_); free_gpu_buffer(ds_k_); free_gpu_buffer(ds_v_);
        free_gpu_buffer(ds_ao_); free_gpu_buffer(ds_mg_); free_gpu_buffer(ds_mu_);
        free_gpu_buffer(ds_qkv_); free_gpu_buffer(ds_gu_);
        free_gpu_buffer(d_beam_pool_); free_gpu_buffer(d_beam_cnt_);
        free_gpu_buffer(d_beam_tok_); free_gpu_buffer(d_beam_node_); free_gpu_buffer(d_beam_lp_);
        free_gpu_buffer(d_beam_st_a_); free_gpu_buffer(d_beam_st_b_); free_gpu_buffer(d_beam_lat_);
        free_gpu_buffer(d_beam_corr_); free_gpu_buffer(d_beam_scores_);
        free_gpu_buffer(d_tree_meta_); free_gpu_buffer(d_tree_k_); free_gpu_buffer(d_tree_v_);
        free_gpu_buffer(d_tree_rec_k_); free_gpu_buffer(d_tree_rec_v_);
        free_gpu_buffer(d_tree_rec_attn_); free_gpu_buffer(d_tree_rec_mlp_);
        free_gpu_buffer(d_tree_h_f16_); free_gpu_buffer(d_tree_arg_v_);
        free_gpu_buffer(d_tree_arg_i_); free_gpu_buffer(d_tree_arg_out_);
        free_gpu_buffer(d_tree_kv_descs_);
        for (int k = 0; k < 4; ++k) free_gpu_buffer(d_tree_taps_win_[k]);
        for (int i = 0; i < 3; ++i) { free_gpu_buffer(d_ds_k_ptrs_[i]); free_gpu_buffer(d_ds_v_ptrs_[i]); }
        free_gpu_buffer(d_ds_frnn_ptrs_);
        free_gpu_buffer(sc_slot_ids_); free_gpu_buffer(sc_pos_); free_gpu_buffer(sc_tok_ids_); free_gpu_buffer(sc_img_idx_);
        free_gpu_buffer(sc_want_idx_); free_gpu_buffer(sc_grp_slot_); free_gpu_buffer(sc_grp_off_); free_gpu_buffer(sc_grp_tok_);
        free_gpu_buffer(sc_x_bf16_); free_gpu_buffer(sc_qkvrg_out_);
        free_gpu_buffer(sc_cur_); free_gpu_buffer(sc_res_); free_gpu_buffer(sc_in0_); free_gpu_buffer(sc_in1_);
        free_gpu_buffer(sc_in2_); free_gpu_buffer(sc_mx3_); free_gpu_buffer(sc_msgs_); free_gpu_buffer(sc_ctrl_tmp_);
        free_gpu_buffer(sc_ctrl_in_); free_gpu_buffer(sc_ctrl_gain_); free_gpu_buffer(sc_ctrl_forget_);
        free_gpu_buffer(sc_q_); free_gpu_buffer(sc_k_raw_); free_gpu_buffer(sc_v_raw_); free_gpu_buffer(sc_k_conv_);
        free_gpu_buffer(sc_v_conv_); free_gpu_buffer(sc_r_raw_); free_gpu_buffer(sc_rel_bias_);
        free_gpu_buffer(sc_sinks_); free_gpu_buffer(sc_gate_a_); free_gpu_buffer(sc_k_dyn_); free_gpu_buffer(sc_v_dyn_);
        free_gpu_buffer(sc_attn_out_); free_gpu_buffer(sc_splitkv_part_); free_gpu_buffer(sc_o_proj_); free_gpu_buffer(sc_a_sconv_);
        free_gpu_buffer(sc_mlp_in_); free_gpu_buffer(sc_mlp_f16_); free_gpu_buffer(sc_r_logits_);
        free_gpu_buffer(sc_topk_ids_); free_gpu_buffer(sc_topk_w_); free_gpu_buffer(sc_moe_act_);
        free_gpu_buffer(sc_moe_gu_); free_gpu_buffer(sc_moe_ye_); free_gpu_buffer(sc_moe_out_); free_gpu_buffer(sc_m_sconv_);
        free_gpu_buffer(sc_exp_off_); free_gpu_buffer(sc_exp_cur_);
        free_gpu_buffer(sc_x_q8_); free_gpu_buffer(sc_x_d_); free_gpu_buffer(sc_act_q8_); free_gpu_buffer(sc_act_d_);
        free_gpu_buffer(sc_bucket_tok_); free_gpu_buffer(sc_slotk_bidx_);
        free_gpu_buffer(sc_bucket_x_f16_); free_gpu_buffer(sc_bucket_y_);
        free_gpu_buffer(sc_exp_tok_idx_); free_gpu_buffer(sc_exp_tok_w_); free_gpu_buffer(sc_h_norm_);
        free_gpu_buffer(sc_blk_ptrs_); free_gpu_buffer(sc_prelude_); free_gpu_buffer(sc_bank_out_); free_gpu_buffer(sc_logits_);
        for (auto& b : sc_blocks_) free_gpu_buffer(b);
        for (auto& b : sc_bank_) free_gpu_buffer(b);
        for (int k = 0; k < 4; ++k) free_gpu_buffer(sc_taps_[k]);
        sc_blocks_.clear(); sc_bank_.clear();
        scratch_B_ = 0;
        sc_moe_gu_cap_ = 0;
        expert_native_gguf_.clear();
        vision_.release();
    }

    const InkModelFile* model_ = nullptr;
    BackendOpts opts_;
    InkCfg c_;
    DsparkCfg dspark_cfg_;
    DeviceMemoryInfo mem_info_;
    DeviceMemoryInfo peer_mem_info_;
    DispatchGuard guard_;
    hipStream_t stream_ = nullptr;
    int gpu0_id_ = 0;
    int gpu1_id_ = -1;
    bool ep2_active_ = false;
    bool ep2_p2p_ = false;
    double ep_split_ = 0.5;
    hipStream_t peer_stream_ = nullptr;
    hipEvent_t ev_g0_to_g1_ = nullptr;
    hipEvent_t ev_g1_done_ = nullptr;
    GpuBuffer peer_expert_gpu_arena_;
    std::vector<size_t> peer_expert_gpu_offset_;
    std::vector<GpuBuffer> peer_d_layer_exps_;
    std::vector<bool> layer_all_ep2_;
    int peer_scratch_B_ = 0;
    GpuBuffer sc_peer_moe_out_;
    GpuBuffer peer_sc_mlp_f16_, peer_sc_topk_ids_, peer_sc_topk_w_;
    GpuBuffer peer_sc_moe_act_, peer_sc_moe_out_;
    GpuBuffer peer_sc_exp_off_, peer_sc_exp_cur_, peer_sc_bucket_tok_, peer_sc_slotk_bidx_, peer_sc_bucket_y_;
    half_t* h_ep_x_f16_ = nullptr;
    int32_t* h_ep_ids_ = nullptr;
    float* h_ep_ws_ = nullptr;
    float* h_ep_y1_ = nullptr;
    HipBlasLtRunner blaslt_;
    HipHybridController hybrid_;
    HybProf hyb_prof_;
    int blaslt_min_m_ = 16;
    // #6671: while a drafter's verify window runs (the tree verify, the chain verify of a recorded single slot), every linear
    // layer uses the kernels whose row m is the value the one-token step gives (launch_bf16_rows_exact).  STRATA_INK_EXACT_ROWS=0 turns it off.
    bool exact_rows_ = false;
    bool exact_verify_enabled_ = true;
    // #6671 diagnostics (STRATA_INK_HASH=1): per row hashes of cur before the MoE (slot 4v), mlpin (4v+1), the router logits (4v+3),
    // cur at the end of the visit (4v+2) and the final norm (192), printed as [HASH] lines by dbg_hash_print.
    bool dbg_hash_on_ = false;
    GpuBuffer d_dbg_hash_;
    static constexpr int kDbgSlots = 208;
    void dbg_hash(int slot, const float* ptr, int B, int dim) {
        if (!dbg_hash_on_ || B > kTreeMaxM || !d_dbg_hash_.dev_ptr) return;
        k_dbg_hash_rows<<<B, 256, 0, stream_>>>(ptr, dim, reinterpret_cast<unsigned long long*>(d_dbg_hash_.dev_ptr), slot, kDbgSlots);
    }
    void dbg_hash_print(const char* tag, int B, const int32_t* pos, int anchor, const int32_t* dep, const int32_t* tok, const int32_t* par) {
        if (!dbg_hash_on_ || B > kTreeMaxM || !d_dbg_hash_.dev_ptr) return;
        (void)hipStreamSynchronize(stream_);
        std::vector<unsigned long long> h(static_cast<size_t>(B) * kDbgSlots);
        (void)hipMemcpy(h.data(), d_dbg_hash_.dev_ptr, h.size() * 8, hipMemcpyDeviceToHost);
        for (int b = 0; b < B; ++b) {
            std::fprintf(stderr, "[HASH] %s B=%d row=%d pos=%d dep=%d anchor=%d tok=%d par=%d", tag, B, b, pos ? pos[b] : -1, dep ? dep[b] : 0, anchor,
                         tok ? tok[b] : -1, par ? par[b] : b - 1);
            for (int k = 0; k <= 202; ++k) std::fprintf(stderr, " %llx", h[static_cast<size_t>(b) * kDbgSlots + k]);
            std::fputc('\n', stderr);
        }
    }
    struct ExactRowsScope {
        bool& f; bool old;
        ExactRowsScope(bool& flag, bool on) : f(flag), old(flag) { f = on; }
        ~ExactRowsScope() { f = old; }
    };
    int blaslt_moe_min_b_ = 999999;
    // STRATA_INK_TOPUP_MOE / STRATA_INK_TOPUP_MAXB: 8-wave int8 grouped MoE for prefill chunks 64 <= B <= topup_maxb_
    bool topup_moe_ = false;
    int topup_maxb_ = 256;
    bool topup_moe_on(int B) const { return topup_moe_ && B >= 64 && B <= topup_maxb_; }
    bool use_i8_moe_wmma_ = true;
    KvDtype default_kv_dtype_ = KvDtype::FP16;
    bool has_dspark_ = false;
    bool has_df2_ = false;                                   // DFlash 2 is the drafter (ink_hip_df2.hip.h)
    std::unique_ptr<strata::ink::InkHipDFlash2> df2_;
    double df2_ratio_ = 4.2;                                 // MoE share of a verify step in the window-size model (--draft-cost / STRATA_INK_DFLASH2_RATIO); 8 when part of the experts is on the host
    bool df2_ratio_set_ = false;
    std::vector<int> df2_skip_, df2_plain_run_;              // per slot: steps left without a draft after plain decisions
    bool df2_noskip_ = std::getenv("STRATA_INK_DFLASH2_NOSKIP") != nullptr;
    bool df2_trace_ = std::getenv("STRATA_INK_DFLASH2_TRACE") != nullptr;   // one line per draft: position, window, confidences, ids
    double df2_plain_ = 1.0;                               // > 0: a plain step is allowed when the window does not pay (--draft-plain, STRATA_INK_DFLASH2_PLAIN=0 turns it off)
    int max_slots_ = 1;
    int max_ctx_ = 32768;
    int swa_ring_ = 1024;   // SWA KV ring positions per slot (init: window + batch span margin, see there)
    int swa_span_cap_ = 0;  // max tokens per forward_batch_chunk so the ring margin holds (0 = no extra cap)

    std::vector<GpuBuffer> trunk_qkvrg_;
    std::unordered_map<std::string, GpuBuffer> trunk_bf16_;
    std::unordered_map<std::string, GpuBuffer> trunk_f32_;
    std::unordered_map<std::string, GpuPackedTensor> packed_trunk_;
    std::unordered_map<std::string, GpuBuffer> static_sconv_;
    std::unordered_map<std::string, std::vector<float>> host_tmp_;
    std::vector<GpuBuffer> d_msg_queries_;

    std::vector<GpuBuffer> dspark_qkv_;
    std::vector<GpuBuffer> dspark_gu_;
    std::unordered_map<std::string, GpuBuffer> dspark_bf16_;
    std::unordered_map<std::string, GpuBuffer> dspark_f32_;
    std::vector<float> h_dspark_fuse_;
    GpuBuffer d_dspark_state_, d_dspark_state2_, d_dspark_latent_, d_dspark_corr_, d_dspark_toks_;
    GpuBuffer d_dspark_blk_v_, d_dspark_blk_i_, d_dspark_cand_v_, d_dspark_cand_i_;
    GpuBuffer ds_cur_, ds_res_, ds_h_, ds_q_, ds_k_, ds_v_, ds_ao_, ds_mg_, ds_mu_, ds_qkv_, ds_gu_;
    GpuBuffer d_ds_k_ptrs_[3], d_ds_v_ptrs_[3], d_ds_frnn_ptrs_;
    uint64_t dspark_ptr_gen_ = 0;

    GpuBuffer expert_gpu_arena_;
    GpuBuffer d_exp_stage_;
    GpuBuffer d_exp_w13_f16_, d_exp_w2_f16_;
    std::vector<size_t> expert_gpu_offset_;
    std::vector<strata::artifact::StrataExpertEntry> adj_dir_;
    std::vector<uint8_t> expert_native_gguf_;
    std::vector<std::vector<uint8_t>> expert_ram_bodies_;
    InkColdStore cold_store_;
    uint64_t cold_gen_ = 1;
    std::vector<std::pair<float, float>> expert_sf4_outer_;
    std::vector<GpuBuffer> d_layer_exps_;
    std::vector<std::vector<GpuExpertDesc>> h_layer_exps_;
    std::vector<bool> layer_all_gpu_;
    std::vector<uint8_t> layer_gu_class_;
    std::vector<uint8_t> layer_dn_class_;
    std::vector<uint8_t> layer_gu_sk23_;
    std::vector<uint8_t> layer_dn_sk23_;
    std::vector<uint32_t> layer_gu_gguf_type_;
    std::vector<uint32_t> layer_dn_gguf_type_;
    size_t vram_experts_loaded_ = 0;
    size_t ram_experts_loaded_ = 0;

    std::vector<VisitKvPool> swa_pools_;
    std::vector<VisitKvPool> glob_pools_;
    GpuBuffer d_sconv_k_all_, d_sconv_v_all_, d_sconv_attn_all_, d_sconv_mlp_all_;
    std::vector<GpuSlotMeta> slots_;
    GpuVisionState vision_;

    // Prompt checkpoint per slot (see save_prompt_checkpoint)
    struct PromptCkpt {
        bool valid = false;
        int seq_len = 0;
        int dspark_len = 0;
        std::vector<int32_t> phys;  // [n_swa_visits * pages_per_slot] SWA page map when saved, -1 = unmapped
        uint8_t* h_k = nullptr;     // pinned host copies of the slot's SWA ring pages [n_swa_visits * pages_per_slot][page]
        uint8_t* h_v = nullptr;
        uint8_t* h_ks = nullptr;    // FP8 KV: per-token scales of the same pages
        uint8_t* h_vs = nullptr;
        GpuBuffer d_k, d_v, d_ks, d_vs;  // optional VRAM checkpoint on single-slot R9700 (0.45 ms D2D vs 38 ms PCIe!)
        bool on_dev = false;
        size_t kv_bytes = 0;
        size_t sc_bytes = 0;
        GpuBuffer sc_k, sc_v, sc_attn, sc_mlp;  // ShortConv state [n_visits, 3, C]

        static void host_free(uint8_t*& p) noexcept { if (p) { (void)hipHostFree(p); p = nullptr; } }
        bool alloc_dev(size_t kvb, size_t scb) noexcept {
            if (on_dev && kvb == kv_bytes && scb == sc_bytes && d_k.dev_ptr && d_v.dev_ptr) return true;
            size_t vfree = 0, vtot = 0;
            if (hipMemGetInfo(&vfree, &vtot) != hipSuccess || vfree < kvb * 2u + scb * 2u + (1536ULL << 20)) return false;
            host_free(h_k); host_free(h_v); host_free(h_ks); host_free(h_vs);
            free_gpu_buffer(d_k); free_gpu_buffer(d_v); free_gpu_buffer(d_ks); free_gpu_buffer(d_vs);
            on_dev = false;
            kv_bytes = sc_bytes = 0;
            if (alloc_gpu_buffer(d_k, kvb, false) != hipSuccess ||
                alloc_gpu_buffer(d_v, kvb, false) != hipSuccess ||
                (scb && alloc_gpu_buffer(d_ks, scb, false) != hipSuccess) ||
                (scb && alloc_gpu_buffer(d_vs, scb, false) != hipSuccess)) {
                (void)hipGetLastError();
                free_gpu_buffer(d_k); free_gpu_buffer(d_v); free_gpu_buffer(d_ks); free_gpu_buffer(d_vs);
                return false;
            }
            on_dev = true;
            kv_bytes = kvb;
            sc_bytes = scb;
            return true;
        }
        bool alloc_host(size_t kvb, size_t scb) noexcept {
            if (!on_dev && kvb == kv_bytes && scb == sc_bytes && h_k) return true;
            free_gpu_buffer(d_k); free_gpu_buffer(d_v); free_gpu_buffer(d_ks); free_gpu_buffer(d_vs);
            on_dev = false;
            host_free(h_k); host_free(h_v); host_free(h_ks); host_free(h_vs);
            kv_bytes = sc_bytes = 0;
            if (hipHostMalloc(reinterpret_cast<void**>(&h_k), kvb, hipHostMallocDefault) != hipSuccess ||
                hipHostMalloc(reinterpret_cast<void**>(&h_v), kvb, hipHostMallocDefault) != hipSuccess ||
                (scb && hipHostMalloc(reinterpret_cast<void**>(&h_ks), scb, hipHostMallocDefault) != hipSuccess) ||
                (scb && hipHostMalloc(reinterpret_cast<void**>(&h_vs), scb, hipHostMallocDefault) != hipSuccess)) {
                (void)hipGetLastError();
                host_free(h_k); host_free(h_v); host_free(h_ks); host_free(h_vs);
                return false;
            }
            kv_bytes = kvb;
            sc_bytes = scb;
            return true;
        }
        void release() noexcept {
            host_free(h_k); host_free(h_v); host_free(h_ks); host_free(h_vs);
            free_gpu_buffer(d_k); free_gpu_buffer(d_v); free_gpu_buffer(d_ks); free_gpu_buffer(d_vs);
            on_dev = false;
            kv_bytes = sc_bytes = 0;
            free_gpu_buffer(sc_k); free_gpu_buffer(sc_v); free_gpu_buffer(sc_attn); free_gpu_buffer(sc_mlp);
            phys.clear();
            valid = false;
        }
    };
    std::vector<PromptCkpt> ckpts_;

    int scratch_B_ = 0;
    int sc_moe_gu_cap_ = 0;
    GpuBuffer sc_slot_ids_, sc_pos_, sc_tok_ids_, sc_img_idx_, sc_want_idx_;
    GpuBuffer sc_grp_slot_, sc_grp_off_, sc_grp_tok_;
    GpuBuffer sc_x_bf16_, sc_qkvrg_out_;
    GpuBuffer sc_cur_, sc_res_, sc_in0_, sc_in1_, sc_in2_, sc_mx3_, sc_msgs_, sc_ctrl_tmp_, sc_ctrl_in_, sc_ctrl_gain_, sc_ctrl_forget_;
    GpuBuffer sc_q_, sc_k_raw_, sc_v_raw_, sc_k_conv_, sc_v_conv_, sc_r_raw_, sc_rel_bias_;
    GpuBuffer sc_sinks_, sc_gate_a_, sc_k_dyn_, sc_v_dyn_, sc_attn_out_, sc_splitkv_part_, sc_o_proj_, sc_a_sconv_;
    GpuBuffer sc_mlp_in_, sc_mlp_f16_, sc_r_logits_, sc_topk_ids_, sc_topk_w_;
    GpuBuffer sc_moe_act_, sc_moe_gu_, sc_moe_ye_, sc_moe_out_, sc_m_sconv_;
    GpuBuffer sc_exp_off_, sc_exp_cur_, sc_x_q8_, sc_x_d_, sc_act_q8_, sc_act_d_;
    GpuBuffer sc_bucket_tok_, sc_slotk_bidx_, sc_bucket_x_f16_, sc_bucket_y_;
    GpuBuffer sc_exp_tok_idx_, sc_exp_tok_w_, sc_h_norm_, sc_blk_ptrs_, sc_prelude_, sc_bank_out_, sc_logits_;
    std::vector<GpuBuffer> sc_blocks_;
    std::vector<GpuBuffer> sc_bank_;
    GpuBuffer sc_taps_[4];

    hipGraphExec_t graph_exec_ = nullptr;
    int graph_B_ = 0;
    bool graph_need_taps_ = false;
    uint64_t graph_kv_gen_ = 0;
    int graph_scratch_B_ = 0;
    hipGraphExec_t graph_verify_exec_[9]{};
    int vgraph_slot_[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
    bool vgraph_need_taps_[9]{};
    uint64_t vgraph_kv_gen_[9]{};
    int vgraph_scratch_B_[9]{};
    hipGraphExec_t graph_dspark_exec_[8]{};
    int ds_graph_slot_[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    uint64_t ds_graph_gen_[8]{};

    GpuBuffer d_beam_pool_, d_beam_cnt_, d_beam_tok_, d_beam_node_, d_beam_lp_;
    GpuBuffer d_beam_st_a_, d_beam_st_b_, d_beam_lat_, d_beam_corr_, d_beam_scores_;
    GpuBuffer d_tree_meta_, d_tree_k_, d_tree_v_;
    GpuBuffer d_tree_rec_k_, d_tree_rec_v_, d_tree_rec_attn_, d_tree_rec_mlp_;
    GpuBuffer d_tree_h_f16_, d_tree_arg_v_, d_tree_arg_i_, d_tree_arg_out_, d_tree_kv_descs_;
    GpuBuffer d_tree_taps_win_[4];
    uint64_t tree_kv_desc_gen_ = 0;
    hipGraphExec_t graph_beam_draft_exec_ = nullptr;
    int beam_graph_slot_ = -1;
    uint64_t beam_graph_gen_ = 0;
    hipGraphExec_t graph_tree_verify_exec_[13]{};
    int tgraph_slot_[13] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
    uint64_t tgraph_kv_gen_[13]{};
    int tgraph_scratch_B_[13]{};
    hipGraphExec_t graph_tree_ctx_exec_[9]{};
    uint64_t tctx_graph_gen_[9]{};
    int tctx_graph_B_[9]{};
    std::unique_ptr<r9700::R9700State> r9700_;
    std::string r9700_cand_note_;   // the start-up note on the candidate rows, printed with the chunk line
    int r9700_chunk_pending_ = 0;   // default-set big prefill chunk waiting for the VRAM guard after the load (0: decided)
    std::unique_ptr<StrixHaloState> halo_;
};

}  // namespace

std::unique_ptr<InkBackend> make_hip_backend() {
    return std::make_unique<HipBackend>();
}

}  // namespace ink2
