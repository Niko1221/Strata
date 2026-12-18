// =============================================================================
// engine/src/nemochonk/nemochonk_ep_multigpu.cu
//
// Tier 3 Multi-GPU Disjoint Expert Parallelism (`EP-1` / `EP-2` / `EP-4`)
// in `768`-Dim Latent Space for `NemoChonk-Nano-95B-A7B`:
//   - `EpDisjointPlanner`: Capacity-bounded min-load greedy + 1-opt/2-opt
//     swap balancer minimizing both STRP heat skew and byte skew across
//     disjoint GPU ranks (`world_size in {1, 2, 4}`).
//   - `LatentEpTransport`: 768-dim BF16/FP32 scatter + compact routing bitmap
//     skip + concurrent multi-rank dispatch + strict deterministic rank-order
//     reduce (`rank 0 + rank 1 + ... + rank (W - 1)`) across `SimInProcess`,
//     `HostPinnedRing`, and `NvlinkOrPcieP2P`.
//   - `EpShortcutMoEExecutor`: Disjoint ShortcutMoE execution across all 28
//     MoE sublayers, M = 1..64, all 6 codecs (`MXFP4`, `S2_E8P`, `S3_K`,
//     `S4_K`, `S6_K`, `S8_K`), sharded `SharedExpert` (`shared_hidden_dim / W`),
//     and exact byte-traffic telemetry.
//
// Clean C++20 implementation compiling identically under `g++ -x c++ -std=c++20`,
// `nvcc`, and `hipcc`.
// =============================================================================

#include "strata/nemochonk/nemochonk_ep_multigpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#if !defined(NEMOCHONK_SIM_GPU) && (defined(__CUDACC__) || defined(__HIPCC__))
#define STRATA_NC_EP_GPU 1
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#else
#define STRATA_NC_EP_GPU 0
#endif

namespace strata::nemochonk {

namespace {

// -----------------------------------------------------------------------------
// Page-Locked Ring Allocation Helpers (`HostPinnedRing`)
// -----------------------------------------------------------------------------
void* alloc_ep_pinned_buffer(
    size_t bytes,
    size_t& out_alloc_sz,
    bool&   out_locked,
    bool&   out_cuda_alloc
) noexcept {
    out_alloc_sz   = 0u;
    out_locked     = false;
    out_cuda_alloc = false;
    if (bytes == 0u) {
        return nullptr;
    }

#if STRATA_NC_EP_GPU
    void* pinned_ptr = nullptr;
#if defined(__HIPCC__)
    if (hipHostMalloc(&pinned_ptr, bytes, hipHostMallocDefault) == hipSuccess && pinned_ptr != nullptr) {
        out_alloc_sz   = bytes;
        out_locked     = true;
        out_cuda_alloc = true;
        return pinned_ptr;
    }
#else
    if (cudaHostAlloc(&pinned_ptr, bytes, cudaHostAllocPortable) == cudaSuccess && pinned_ptr != nullptr) {
        out_alloc_sz   = bytes;
        out_locked     = true;
        out_cuda_alloc = true;
        return pinned_ptr;
    }
#endif
#endif

    const size_t aligned = static_cast<size_t>(align_up_u64(bytes, 4096ull));
#if defined(_WIN32)
    void* ptr = ::VirtualAlloc(nullptr, aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (ptr == nullptr) {
        return nullptr;
    }
    out_alloc_sz = aligned;
    out_locked   = (::VirtualLock(ptr, aligned) != FALSE);
    return ptr;
#else
    void* ptr = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return nullptr;
    }
    out_alloc_sz = aligned;
    out_locked   = (::mlock(ptr, aligned) == 0);
    return ptr;
#endif
}

void free_ep_pinned_buffer(
    void*  ptr,
    size_t alloc_sz,
    bool   locked,
    bool   cuda_alloc
) noexcept {
    if (ptr == nullptr || alloc_sz == 0u) {
        return;
    }
#if STRATA_NC_EP_GPU
    if (cuda_alloc) {
#if defined(__HIPCC__)
        (void)hipHostFree(ptr);
#else
        (void)cudaFreeHost(ptr);
#endif
        return;
    }
#else
    (void)cuda_alloc;
#endif

#if defined(_WIN32)
    if (locked) {
        (void)::VirtualUnlock(ptr, alloc_sz);
    }
    (void)::VirtualFree(ptr, 0u, MEM_RELEASE);
#else
    if (locked) {
        (void)::munlock(ptr, alloc_sz);
    }
    (void)::munmap(ptr, alloc_sz);
#endif
}

// -----------------------------------------------------------------------------
// Planner Topology Inference & Skew Calculation Helpers
// -----------------------------------------------------------------------------
struct PlannerExpertItem {
    uint32_t moe_slot    = 0u;
    uint32_t expert_id   = 0u;
    uint64_t body_bytes  = 0ull;
    double   heat        = 0.0;
    bool     present     = false;
};

double compute_max_rel_skew_pct(const std::vector<double>& vals) noexcept {
    if (vals.size() <= 1u) {
        return 0.0;
    }
    double sum = 0.0;
    for (double v : vals) {
        sum += v;
    }
    const double mean = sum / static_cast<double>(vals.size());
    if (mean <= 1e-18) {
        return 0.0;
    }
    double max_dev = 0.0;
    for (double v : vals) {
        max_dev = std::max(max_dev, std::fabs(v - mean));
    }
    return 100.0 * (max_dev / mean);
}

double compute_max_rel_skew_pct_u64(const std::vector<uint64_t>& vals) noexcept {
    std::vector<double> dvals(vals.size(), 0.0);
    for (size_t i = 0; i < vals.size(); ++i) {
        dvals[i] = static_cast<double>(vals[i]);
    }
    return compute_max_rel_skew_pct(dvals);
}

bool infer_moe_dimensions(
    const std::vector<StrataExpertEntryV11>& experts,
    const std::vector<StrpProfileRecord>&    strp,
    const std::vector<MegatronBlockDesc>&    blocks,
    uint32_t                                 n_moe_layers_hint,
    uint32_t                                 n_experts_hint,
    uint32_t&                                out_n_moe_layers,
    uint32_t&                                out_n_experts,
    std::vector<uint32_t>&                   out_entry_moe_slots,
    std::string&                             err
) {
    if (experts.empty()) {
        err = "experts cannot be empty";
        return false;
    }

    uint32_t max_eid = 0u;
    for (const auto& e : experts) {
        max_eid = std::max(max_eid, static_cast<uint32_t>(e.expert_id));
    }
    for (const auto& s : strp) {
        max_eid = std::max(max_eid, static_cast<uint32_t>(s.expert_id));
    }

    uint32_t n_exp = (n_experts_hint > 0u) ? n_experts_hint : (max_eid + 1u);
    if (n_exp == 0u || max_eid >= n_exp) {
        err = "expert_id exceeds n_experts";
        return false;
    }

    uint32_t max_strp_layer = 0u;
    for (const auto& s : strp) {
        max_strp_layer = std::max(max_strp_layer, static_cast<uint32_t>(s.moe_slot) + 1u);
    }

    uint32_t n_layers = n_moe_layers_hint;
    if (n_layers == 0u) {
        if ((experts.size() % n_exp) == 0u) {
            n_layers = static_cast<uint32_t>(experts.size() / n_exp);
        } else {
            n_layers = std::max(max_strp_layer, 1u);
        }
    }
    if (max_strp_layer > n_layers && n_moe_layers_hint == 0u) {
        n_layers = max_strp_layer;
    }
    if (n_layers == 0u) {
        err = "n_moe_layers must be > 0";
        return false;
    }

    // Build Megatron physical lid -> ffn_slot table
    uint16_t max_lid = 0u;
    for (const auto& b : blocks) {
        max_lid = std::max(max_lid, b.lid);
    }
    std::vector<int32_t> lid_to_moe(static_cast<size_t>(max_lid) + 1u, -1);
    for (const auto& b : blocks) {
        if (b.ffn == FfnKind::ShortcutMoE && b.ffn_slot >= 0) {
            lid_to_moe[b.lid] = b.ffn_slot;
        }
    }

    const size_t total = static_cast<size_t>(n_layers) * n_exp;
    out_entry_moe_slots.assign(experts.size(), 0u);

    // Strategy A: aux0 is already moe_slot in [0 .. n_layers - 1] with unique (moe_slot, expert_id)
    auto try_aux0_as_moe_slot = [&]() -> bool {
        std::vector<uint8_t> seen(total, 0u);
        for (size_t i = 0; i < experts.size(); ++i) {
            const uint32_t ms = experts[i].aux0;
            const uint32_t eid = experts[i].expert_id;
            if (ms >= n_layers || eid >= n_exp) {
                return false;
            }
            const size_t g = static_cast<size_t>(ms) * n_exp + eid;
            if (seen[g] != 0u) {
                return false;
            }
            seen[g] = 1u;
            out_entry_moe_slots[i] = ms;
        }
        return true;
    };

    // Strategy B: aux0 is Megatron physical layer ID `lid` mapped via `blocks`
    auto try_aux0_as_lid = [&]() -> bool {
        std::vector<uint8_t> seen(total, 0u);
        for (size_t i = 0; i < experts.size(); ++i) {
            const uint32_t lid = experts[i].aux0;
            const uint32_t eid = experts[i].expert_id;
            if (lid >= lid_to_moe.size() || lid_to_moe[lid] < 0) {
                return false;
            }
            const uint32_t ms = static_cast<uint32_t>(lid_to_moe[lid]);
            if (ms >= n_layers || eid >= n_exp) {
                return false;
            }
            const size_t g = static_cast<size_t>(ms) * n_exp + eid;
            if (seen[g] != 0u) {
                return false;
            }
            seen[g] = 1u;
            out_entry_moe_slots[i] = ms;
        }
        return true;
    };

    // Strategy C: implicit row-major [moe_slot * n_experts + expert_id]
    auto try_implicit_flat = [&]() -> bool {
        if (experts.size() != total) {
            return false;
        }
        std::vector<uint8_t> seen(total, 0u);
        for (size_t i = 0; i < experts.size(); ++i) {
            const uint32_t ms = static_cast<uint32_t>(i / n_exp);
            const uint32_t eid = experts[i].expert_id;
            if (ms >= n_layers || eid >= n_exp) {
                return false;
            }
            const size_t g = static_cast<size_t>(ms) * n_exp + eid;
            if (seen[g] != 0u) {
                return false;
            }
            seen[g] = 1u;
            out_entry_moe_slots[i] = ms;
        }
        return true;
    };

    if (!try_aux0_as_moe_slot() && !try_aux0_as_lid() && !try_implicit_flat()) {
        err = "Unable to uniquely map experts to (moe_slot, expert_id) topology";
        return false;
    }

    out_n_moe_layers = n_layers;
    out_n_experts    = n_exp;
    return true;
}

// -----------------------------------------------------------------------------
// Fast Batched Quantized Matmul (Bit-Exact with `quantized_dot_row`)
// -----------------------------------------------------------------------------
void dequant_superblock_256(
    uint8_t        code_id,
    const uint8_t* bp,
    float          dst[256],
    const uint8_t* e8p_table
) noexcept {
    const float D = fp16_to_fp32(read_u16_unaligned(bp));
    float eff[4]{};
    for (uint32_t g = 0u; g < 4u; ++g) {
        eff[g] = D * (static_cast<float>(bp[2u + g]) / 255.0f);
    }
    const uint8_t* pl = bp + 6u;

    switch (code_id) {
        case CODEC_S8_K: {
            const int8_t* q = reinterpret_cast<const int8_t*>(pl);
            for (uint32_t t = 0u; t < 256u; ++t) {
                dst[t] = eff[t >> 6] * static_cast<float>(q[t]);
            }
            break;
        }
        case CODEC_S6_K: {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t q = ((pl[t >> 1] >> (4u * (t & 1u))) & 0x0Fu) |
                                   (((pl[128u + (t >> 2)] >> (2u * (t & 3u))) & 0x03u) << 4);
                dst[t] = eff[t >> 6] * (static_cast<float>(q) - 31.5f);
            }
            break;
        }
        case CODEC_S5_K: {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t q = ((pl[t >> 1] >> (4u * (t & 1u))) & 0x0Fu) |
                                   (((pl[128u + (t >> 3)] >> (t & 7u)) & 0x01u) << 4);
                dst[t] = eff[t >> 6] * (static_cast<float>(q) - 15.5f);
            }
            break;
        }
        case CODEC_S4_K: {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t q = (pl[t >> 1] >> (4u * (t & 1u))) & 0x0Fu;
                dst[t] = eff[t >> 6] * (static_cast<float>(q) - 7.5f);
            }
            break;
        }
        case CODEC_S3_K: {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t q = ((pl[t >> 2] >> (2u * (t & 3u))) & 0x03u) |
                                   (((pl[64u + (t >> 3)] >> (t & 7u)) & 0x01u) << 2);
                dst[t] = eff[t >> 6] * (static_cast<float>(q) - 3.5f);
            }
            break;
        }
        case CODEC_S2_K: {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t q = (pl[t >> 2] >> (2u * (t & 3u))) & 0x03u;
                dst[t] = eff[t >> 6] * (static_cast<float>(q) - 1.5f);
            }
            break;
        }
        case CODEC_S2_E8P: {
            const uint8_t* e8p = e8p_table ? e8p_table : builtin_fallback_e8p_table().data();
            for (uint32_t b = 0u; b < 32u; ++b) {
                const uint8_t idx8 = pl[2u * b + 0u];
                const uint8_t sgn8 = pl[2u * b + 1u];
                const float sc = eff[b >> 3];
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint8_t mag = e8p[static_cast<size_t>(idx8) * 8u + k];
                    dst[8u * b + k] = (mag == 0u) ? 0.0f
                        : sc * ((sgn8 & (1u << k)) ? -static_cast<float>(mag) : static_cast<float>(mag));
                }
            }
            break;
        }
        default: {
            std::fill_n(dst, 256u, 0.0f);
            break;
        }
    }
}

// Evaluates `Y[m, r] = dot(W[r, :], X[m, :])` for `m in [0 .. B - 1]`,
// dequantizing each weight row of `W` only ONCE across all `B` rows.
void quantized_matmul_batch_exact(
    const QuantizedMatrix& W,
    const float* const*    x_ptrs, // [B] pointers to [K] float rows
    float* const*          y_ptrs, // [B] pointers to [N] float rows (strided by row)
    uint32_t               B,
    const uint8_t*         e8p_table,
    const CodecOps*        codec_ops
) noexcept {
    if (B == 0u || W.empty()) {
        return;
    }
    const uint32_t N = W.rows;
    const uint32_t K = W.cols;
    const uint8_t* base = W.data();
    const uint8_t* e8p = e8p_table ? e8p_table : builtin_fallback_e8p_table().data();

    if (codec_ops != nullptr && codec_ops->dot_row_fn != nullptr && W.code_id != CODEC_MXFP4) {
        const uint32_t stride = (W.code_id == CODEC_F32) ? K * 4u
                              : (W.code_id == CODEC_BF16) ? K * 2u
                              : (K / kSuperblockWeights) * codec_bytes_per_256(W.code_id);
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* row_bytes = base + static_cast<size_t>(r) * stride;
            for (uint32_t b = 0u; b < B; ++b) {
                y_ptrs[b][r] = codec_ops->dot_row_fn(codec_ops->ctx, W.code_id, row_bytes, x_ptrs[b], K, e8p);
            }
        }
        return;
    }

    if (W.code_id == CODEC_F32) {
        for (uint32_t r = 0u; r < N; ++r) {
            const float* w = reinterpret_cast<const float*>(base) + static_cast<size_t>(r) * K;
            for (uint32_t b = 0u; b < B; ++b) {
                const float* xb = x_ptrs[b];
                float acc = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    acc += w[k] * xb[k];
                }
                y_ptrs[b][r] = acc;
            }
        }
        return;
    }

    if (W.code_id == CODEC_BF16) {
        std::array<float, 64> acc_stack{};
        std::vector<float> acc_heap;
        float* acc = acc_stack.data();
        if (B > 64u) {
            acc_heap.assign(B, 0.0f);
            acc = acc_heap.data();
        }
        for (uint32_t r = 0u; r < N; ++r) {
            const uint16_t* w = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(r) * K;
            std::fill_n(acc, B, 0.0f);
            for (uint32_t k = 0u; k < K; ++k) {
                const float wv = bf16_to_fp32(w[k]);
                for (uint32_t b = 0u; b < B; ++b) {
                    acc[b] += wv * x_ptrs[b][k];
                }
            }
            for (uint32_t b = 0u; b < B; ++b) {
                y_ptrs[b][r] = acc[b];
            }
        }
        return;
    }

    if (W.code_id == CODEC_MXFP4) {
        const uint32_t k_half = K / 2u;
        const uint32_t k_blk  = K / 32u;
        std::array<float, 64> acc_stack{};
        std::vector<float> acc_heap;
        float* acc = acc_stack.data();
        if (B > 64u) {
            acc_heap.assign(B, 0.0f);
            acc = acc_heap.data();
        }
        float w32[32]{};
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* w_row = base + static_cast<size_t>(r) * k_half;
            const uint8_t* s_row = base + static_cast<size_t>(N) * k_half + static_cast<size_t>(r) * k_blk;
            std::fill_n(acc, B, 0.0f);
            for (uint32_t blk = 0u; blk < k_blk; ++blk) {
                const float sc = ue8m0_to_scale(s_row[blk]);
                const uint8_t* wb = w_row + blk * 16u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t bv = wb[j];
                    w32[2u * j + 0u] = kMxfp4E2m1Lut[bv & 0x0Fu];
                    w32[2u * j + 1u] = kMxfp4E2m1Lut[(bv >> 4) & 0x0Fu];
                }
                const uint32_t k_off = blk * 32u;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float* xb = x_ptrs[b] + k_off;
                    float blk_sum = 0.0f;
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        blk_sum += w32[j] * xb[j];
                    }
                    acc[b] += sc * blk_sum;
                }
            }
            for (uint32_t b = 0u; b < B; ++b) {
                y_ptrs[b][r] = acc[b];
            }
        }
        return;
    }

    // Superblock codecs (256 weights per superblock)
    const uint32_t bs   = codec_bytes_per_256(W.code_id);
    const uint32_t n_sb = K / kSuperblockWeights;
    std::array<float, 64> acc_stack{};
    std::vector<float> acc_heap;
    float* acc = acc_stack.data();
    if (B > 64u) {
        acc_heap.assign(B, 0.0f);
        acc = acc_heap.data();
    }
    alignas(64) float w_buf[256]{};
    for (uint32_t r = 0u; r < N; ++r) {
        const uint8_t* row_ptr = base + static_cast<size_t>(r) * n_sb * bs;
        std::fill_n(acc, B, 0.0f);
        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            dequant_superblock_256(W.code_id, row_ptr + static_cast<size_t>(sb) * bs, w_buf, e8p);
            const uint32_t k_off = sb * 256u;
            for (uint32_t b = 0u; b < B; ++b) {
                const float* xs = x_ptrs[b] + k_off;
                for (uint32_t k = 0u; k < 256u; ++k) {
                    acc[b] += w_buf[k] * xs[k];
                }
            }
        }
        for (uint32_t b = 0u; b < B; ++b) {
            y_ptrs[b][r] = acc[b];
        }
    }
}

void quantized_matmul_batch_skip_zero_tiles(
    const QuantizedMatrix& W,
    const float* const*    x_ptrs,       // [B]
    float* const*          y_ptrs,       // [B]
    const uint8_t*         tile_nonzero, // [B, n_tiles]
    uint32_t               B,
    uint32_t               tile_sz,
    uint32_t               n_tiles,
    const uint8_t*         e8p_table,
    const CodecOps*        codec_ops
) noexcept {
    if (B == 0u || W.empty()) {
        return;
    }
    const uint32_t N = W.rows;
    const uint32_t K = W.cols;
    const uint8_t* base = W.data();
    const uint8_t* e8p = e8p_table ? e8p_table : builtin_fallback_e8p_table().data();

    if (codec_ops != nullptr && codec_ops->dot_row_fn != nullptr && W.code_id != CODEC_MXFP4) {
        quantized_matmul_batch_exact(W, x_ptrs, y_ptrs, B, e8p, codec_ops);
        return;
    }

    if (W.code_id == CODEC_F32 || W.code_id == CODEC_BF16) {
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t b = 0u; b < B; ++b) {
                const uint8_t* tnz = tile_nonzero + static_cast<size_t>(b) * n_tiles;
                const float* xb = x_ptrs[b];
                float acc = 0.0f;
                if (W.code_id == CODEC_F32) {
                    const float* w = reinterpret_cast<const float*>(base) + static_cast<size_t>(r) * K;
                    for (uint32_t t = 0u; t < n_tiles; ++t) {
                        if (!tnz[t]) continue;
                        const uint32_t k0 = t * tile_sz;
                        const uint32_t k1 = std::min(K, k0 + tile_sz);
                        for (uint32_t k = k0; k < k1; ++k) acc += w[k] * xb[k];
                    }
                } else {
                    const uint16_t* w = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(r) * K;
                    for (uint32_t t = 0u; t < n_tiles; ++t) {
                        if (!tnz[t]) continue;
                        const uint32_t k0 = t * tile_sz;
                        const uint32_t k1 = std::min(K, k0 + tile_sz);
                        for (uint32_t k = k0; k < k1; ++k) acc += bf16_to_fp32(w[k]) * xb[k];
                    }
                }
                y_ptrs[b][r] = acc;
            }
        }
        return;
    }

    if (W.code_id == CODEC_MXFP4 && (tile_sz % 32u == 0u)) {
        const uint32_t k_half = K / 2u;
        const uint32_t k_blk  = K / 32u;
        std::array<float, 64> acc_stack{};
        std::vector<float> acc_heap;
        float* acc = acc_stack.data();
        if (B > 64u) {
            acc_heap.assign(B, 0.0f);
            acc = acc_heap.data();
        }
        float w32[32]{};
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* w_row = base + static_cast<size_t>(r) * k_half;
            const uint8_t* s_row = base + static_cast<size_t>(N) * k_half + static_cast<size_t>(r) * k_blk;
            std::fill_n(acc, B, 0.0f);
            for (uint32_t t = 0u; t < n_tiles; ++t) {
                bool any_b = false;
                for (uint32_t b = 0u; b < B; ++b) {
                    if (tile_nonzero[static_cast<size_t>(b) * n_tiles + t]) {
                        any_b = true;
                        break;
                    }
                }
                if (!any_b) continue;
                const uint32_t b0 = (t * tile_sz) / 32u;
                const uint32_t b1 = std::min(k_blk, ((t + 1u) * tile_sz) / 32u);
                for (uint32_t blk = b0; blk < b1; ++blk) {
                    const float sc = ue8m0_to_scale(s_row[blk]);
                    const uint8_t* wb = w_row + blk * 16u;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint8_t bv = wb[j];
                        w32[2u * j + 0u] = kMxfp4E2m1Lut[bv & 0x0Fu];
                        w32[2u * j + 1u] = kMxfp4E2m1Lut[(bv >> 4) & 0x0Fu];
                    }
                    const uint32_t k_off = blk * 32u;
                    for (uint32_t b = 0u; b < B; ++b) {
                        if (!tile_nonzero[static_cast<size_t>(b) * n_tiles + t]) continue;
                        const float* xb = x_ptrs[b] + k_off;
                        float blk_sum = 0.0f;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            blk_sum += w32[j] * xb[j];
                        }
                        acc[b] += sc * blk_sum;
                    }
                }
            }
            for (uint32_t b = 0u; b < B; ++b) {
                y_ptrs[b][r] = acc[b];
            }
        }
        return;
    }

    if (K >= kSuperblockWeights && (K % kSuperblockWeights) == 0u &&
        (tile_sz == 128u || tile_sz == 64u || tile_sz == 256u)) {
        const uint32_t bs = codec_bytes_per_256(W.code_id);
        const uint32_t n_sb = K / kSuperblockWeights;
        const uint32_t tiles_per_sb = kSuperblockWeights / tile_sz;
        std::array<float, 64> acc_stack{};
        std::vector<float> acc_heap;
        float* acc = acc_stack.data();
        if (B > 64u) {
            acc_heap.assign(B, 0.0f);
            acc = acc_heap.data();
        }
        alignas(64) float w_buf[256]{};
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* row_ptr = base + static_cast<size_t>(r) * n_sb * bs;
            std::fill_n(acc, B, 0.0f);
            for (uint32_t sb = 0u; sb < n_sb; ++sb) {
                const uint32_t t0 = sb * tiles_per_sb;
                bool any_nz = false;
                for (uint32_t b = 0u; b < B && !any_nz; ++b) {
                    const uint8_t* tnz = tile_nonzero + static_cast<size_t>(b) * n_tiles;
                    for (uint32_t tt = 0u; tt < tiles_per_sb; ++tt) {
                        if (t0 + tt < n_tiles && tnz[t0 + tt]) {
                            any_nz = true;
                            break;
                        }
                    }
                }
                if (!any_nz) continue;

                dequant_superblock_256(W.code_id, row_ptr + static_cast<size_t>(sb) * bs, w_buf, e8p);
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint8_t* tnz = tile_nonzero + static_cast<size_t>(b) * n_tiles;
                    const float* xs = x_ptrs[b] + sb * 256u;
                    for (uint32_t tt = 0u; tt < tiles_per_sb; ++tt) {
                        if (t0 + tt >= n_tiles || !tnz[t0 + tt]) continue;
                        const uint32_t k0 = tt * tile_sz;
                        const uint32_t k1 = k0 + tile_sz;
                        for (uint32_t k = k0; k < k1; ++k) {
                            acc[b] += w_buf[k] * xs[k];
                        }
                    }
                }
            }
            for (uint32_t b = 0u; b < B; ++b) {
                y_ptrs[b][r] = acc[b];
            }
        }
        return;
    }

    quantized_matmul_batch_exact(W, x_ptrs, y_ptrs, B, e8p, codec_ops);
}

// -----------------------------------------------------------------------------
// Wire Compression / Decompression Helpers (FP32 / BF16)
// -----------------------------------------------------------------------------
size_t precision_elem_bytes(TransportPrecision p) noexcept {
    return (p == TransportPrecision::Bf16) ? sizeof(uint16_t) : sizeof(float);
}

void compress_f32_to_wire(
    const float*       src,
    size_t             n_elems,
    TransportPrecision p,
    uint8_t*           dst
) noexcept {
    if (n_elems == 0u || src == nullptr || dst == nullptr) {
        return;
    }
    if (p == TransportPrecision::Fp32) {
        std::memcpy(dst, src, n_elems * sizeof(float));
        return;
    }
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst);
    for (size_t i = 0u; i < n_elems; ++i) {
        dst16[i] = fp32_to_bf16(src[i]);
    }
}

void decompress_wire_to_f32(
    const uint8_t*     src,
    size_t             n_elems,
    TransportPrecision p,
    float*             dst
) noexcept {
    if (n_elems == 0u || src == nullptr || dst == nullptr) {
        return;
    }
    if (p == TransportPrecision::Fp32) {
        std::memcpy(dst, src, n_elems * sizeof(float));
        return;
    }
    const uint16_t* src16 = reinterpret_cast<const uint16_t*>(src);
    for (size_t i = 0u; i < n_elems; ++i) {
        dst[i] = bf16_to_fp32(src16[i]);
    }
}

void accum_wire_to_f32(
    const uint8_t*     src,
    size_t             n_elems,
    TransportPrecision p,
    float*             dst_accum
) noexcept {
    if (n_elems == 0u || src == nullptr || dst_accum == nullptr) {
        return;
    }
    if (p == TransportPrecision::Fp32) {
        const float* f = reinterpret_cast<const float*>(src);
        for (size_t i = 0u; i < n_elems; ++i) {
            dst_accum[i] += f[i];
        }
        return;
    }
    const uint16_t* src16 = reinterpret_cast<const uint16_t*>(src);
    for (size_t i = 0u; i < n_elems; ++i) {
        dst_accum[i] += bf16_to_fp32(src16[i]);
    }
}

} // namespace

// -----------------------------------------------------------------------------
// 1. `EpDisjointPlanner` & `EpClusterPlan`
// -----------------------------------------------------------------------------
std::string EpClusterPlan::to_summary() const {
    std::ostringstream oss;
    oss << "EP-" << world_size
        << " (" << n_moe_layers << "x" << n_experts << "=" << total_assigned_experts() << " experts)"
        << " resident=" << vram_resident_expert_count() << "/" << total_assigned_experts()
        << " zero_pcie_miss=" << (zero_pcie_miss_all_vram ? "true" : "false")
        << " max_strp_skew=" << max_strp_heat_skew_pct << "%"
        << " max_byte_skew=" << max_byte_skew_pct << "%";
    return oss.str();
}

EpClusterPlan EpDisjointPlanner::plan_ep_cluster(
    const ModelConfig&                       cfg,
    uint32_t                                 world_size,
    uint64_t                                 per_gpu_vram_bytes,
    uint64_t                                 trunk_bytes,
    uint64_t                                 kv_per_gpu_bytes,
    const std::vector<StrataExpertEntryV11>& experts,
    const std::vector<StrpProfileRecord>&    strp
) {
    return plan_ep_cluster(
        world_size,
        per_gpu_vram_bytes,
        trunk_bytes,
        kv_per_gpu_bytes,
        experts,
        strp,
        cfg.n_moe_layers,
        cfg.n_experts
    );
}

EpClusterPlan EpDisjointPlanner::plan_ep_cluster(
    uint32_t                                 world_size,
    uint64_t                                 per_gpu_vram_bytes,
    uint64_t                                 trunk_bytes,
    uint64_t                                 kv_per_gpu_bytes,
    const std::vector<StrataExpertEntryV11>& experts,
    const std::vector<StrpProfileRecord>&    strp,
    uint32_t                                 n_moe_layers_hint,
    uint32_t                                 n_experts_hint
) {
    EpClusterPlan plan{};
    plan.world_size          = world_size;
    plan.per_gpu_vram_bytes  = per_gpu_vram_bytes;
    plan.trunk_bytes_per_gpu = trunk_bytes;
    plan.kv_bytes_per_gpu    = kv_per_gpu_bytes;

    if (world_size != 1u && world_size != 2u && world_size != 4u) {
        plan.error = "EpDisjointPlanner requires world_size in {1, 2, 4}";
        return plan;
    }

    const auto blocks = make_production_44_blocks();
    uint32_t n_layers = 0u;
    uint32_t n_exp    = 0u;
    std::vector<uint32_t> entry_slots;
    if (!infer_moe_dimensions(
            experts, strp, blocks, n_moe_layers_hint, n_experts_hint,
            n_layers, n_exp, entry_slots, plan.error)) {
        return plan;
    }

    plan.n_moe_layers = n_layers;
    plan.n_experts    = n_exp;

    const uint64_t fixed_gpu_bytes = trunk_bytes + kv_per_gpu_bytes;
    const uint64_t cap_per_gpu = (per_gpu_vram_bytes > fixed_gpu_bytes)
        ? (per_gpu_vram_bytes - fixed_gpu_bytes) : 0ull;
    plan.available_expert_vram_per_gpu = cap_per_gpu;

    // Build canonical [n_layers][n_exp] table
    std::vector<PlannerExpertItem> grid(static_cast<size_t>(n_layers) * n_exp);
    for (uint32_t m = 0u; m < n_layers; ++m) {
        for (uint32_t e = 0u; e < n_exp; ++e) {
            auto& item = grid[static_cast<size_t>(m) * n_exp + e];
            item.moe_slot  = m;
            item.expert_id = e;
        }
    }

    for (size_t i = 0; i < experts.size(); ++i) {
        const uint32_t m   = entry_slots[i];
        const uint32_t eid = experts[i].expert_id;
        auto& item = grid[static_cast<size_t>(m) * n_exp + eid];
        item.body_bytes = experts[i].body_bytes;
        item.present    = true;
        const float emp = experts[i].empirical_p_hit();
        if (std::isfinite(emp) && emp > 0.0f) {
            item.heat = static_cast<double>(emp);
        }
    }

    // Apply explicit STRP records (taking precedence when present)
    std::vector<uint8_t> has_strp_layer(n_layers, 0u);
    for (const auto& rec : strp) {
        if (rec.moe_slot >= n_layers || rec.expert_id >= n_exp) {
            continue;
        }
        auto& item = grid[static_cast<size_t>(rec.moe_slot) * n_exp + rec.expert_id];
        if (std::isfinite(rec.p_hit) && rec.p_hit >= 0.0f) {
            item.heat = static_cast<double>(rec.p_hit);
            if (rec.p_hit > 0.0f) {
                has_strp_layer[rec.moe_slot] = 1u;
            }
        }
        if (item.body_bytes == 0ull && rec.slab_bytes > 0u) {
            item.body_bytes = rec.slab_bytes;
        }
    }

    // Fallback to body_bytes / uniform prior on any layer lacking positive STRP heat
    uint64_t total_exp_bytes = 0ull;
    for (uint32_t m = 0u; m < n_layers; ++m) {
        double max_h = 0.0;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const auto& it = grid[static_cast<size_t>(m) * n_exp + e];
            total_exp_bytes += it.body_bytes;
            max_h = std::max(max_h, it.heat);
        }
        if (max_h <= 0.0) {
            for (uint32_t e = 0u; e < n_exp; ++e) {
                auto& it = grid[static_cast<size_t>(m) * n_exp + e];
                it.heat = (it.body_bytes > 0ull) ? static_cast<double>(it.body_bytes) : 1.0;
            }
        }
    }
    plan.total_expert_bytes = total_exp_bytes;

    plan.owner_rank.assign(n_layers, std::vector<uint8_t>(n_exp, 0u));
    plan.resident_in_vram.assign(n_layers, std::vector<uint8_t>(n_exp, 0u));
    plan.rank_expert_counts.assign(world_size, 0u);
    plan.rank_vram_resident_counts.assign(world_size, 0u);
    plan.rank_host_spill_counts.assign(world_size, 0u);
    plan.rank_expert_bytes.assign(world_size, 0ull);
    plan.rank_vram_expert_bytes.assign(world_size, 0ull);
    plan.rank_total_vram_used_bytes.assign(world_size, fixed_gpu_bytes);
    plan.rank_heat_sums.assign(world_size, 0.0);

    std::vector<std::vector<double>>   layer_rank_heat(n_layers, std::vector<double>(world_size, 0.0));
    std::vector<std::vector<uint64_t>> layer_rank_bytes(n_layers, std::vector<uint64_t>(world_size, 0ull));

    if (world_size > 1u) {
        std::vector<uint64_t> global_bytes(world_size, 0ull);
        const double mean_global_bytes = std::max(1.0, static_cast<double>(total_exp_bytes) / world_size);

        for (uint32_t m = 0u; m < n_layers; ++m) {
            std::vector<uint32_t> order(n_exp);
            std::iota(order.begin(), order.end(), 0u);
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                const auto& ia = grid[static_cast<size_t>(m) * n_exp + a];
                const auto& ib = grid[static_cast<size_t>(m) * n_exp + b];
                if (ia.heat != ib.heat) return ia.heat > ib.heat;
                if (ia.body_bytes != ib.body_bytes) return ia.body_bytes > ib.body_bytes;
                return a < b;
            });

            double   layer_heat_sum  = 0.0;
            uint64_t layer_bytes_sum = 0ull;
            for (uint32_t e = 0u; e < n_exp; ++e) {
                const auto& it = grid[static_cast<size_t>(m) * n_exp + e];
                layer_heat_sum  += it.heat;
                layer_bytes_sum += it.body_bytes;
            }
            const double mean_lh = std::max(1e-12, layer_heat_sum / world_size);
            const double mean_lb = std::max(1.0, static_cast<double>(layer_bytes_sum) / world_size);

            auto& lh = layer_rank_heat[m];
            auto& lb = layer_rank_bytes[m];

            // Phase 1: Capacity-bounded min-load greedy placement
            for (uint32_t e : order) {
                const auto& it = grid[static_cast<size_t>(m) * n_exp + e];

                bool any_fits = false;
                for (uint32_t r = 0u; r < world_size; ++r) {
                    if (global_bytes[r] + it.body_bytes <= cap_per_gpu) {
                        any_fits = true;
                        break;
                    }
                }

                uint32_t best_r     = 0u;
                double   best_score = std::numeric_limits<double>::infinity();
                for (uint32_t r = 0u; r < world_size; ++r) {
                    if (any_fits && (global_bytes[r] + it.body_bytes > cap_per_gpu)) {
                        continue;
                    }
                    const double h_ratio  = (lh[r] + it.heat) / mean_lh;
                    const double b_ratio  = static_cast<double>(lb[r] + it.body_bytes) / mean_lb;
                    const double gb_ratio = static_cast<double>(global_bytes[r] + it.body_bytes) / mean_global_bytes;
                    const double score    = 0.70 * h_ratio + 0.25 * b_ratio + 0.05 * gb_ratio;
                    if (score < best_score - 1e-15 ||
                        (std::fabs(score - best_score) <= 1e-15 &&
                         (lh[r] < lh[best_r] || (lh[r] == lh[best_r] && global_bytes[r] < global_bytes[best_r])))) {
                        best_score = score;
                        best_r     = r;
                    }
                }

                plan.owner_rank[m][e] = static_cast<uint8_t>(best_r);
                lh[best_r]           += it.heat;
                lb[best_r]           += it.body_bytes;
                global_bytes[best_r] += it.body_bytes;
            }

            // Phase 2: Per-layer capacity-bounded 1-opt move + 2-opt swap refinement
            uint64_t sum_gb = 0ull;
            for (uint32_t r = 0u; r < world_size; ++r) {
                sum_gb += global_bytes[r];
            }
            const double mean_gb_so_far = std::max(1.0, static_cast<double>(sum_gb) / world_size);

            auto eval_layer_cost = [&](const std::vector<double>& c_lh,
                                       const std::vector<uint64_t>& c_lb,
                                       const std::vector<uint64_t>& c_gb) noexcept -> double {
                double overflow = 0.0;
                double h_var    = 0.0;
                double b_var    = 0.0;
                double gb_var   = 0.0;
                double h_max    = 0.0;
                const double cap_d = std::max(1.0, static_cast<double>(cap_per_gpu));
                for (uint32_t r = 0u; r < world_size; ++r) {
                    if (cap_per_gpu > 0ull && c_gb[r] > cap_per_gpu) {
                        overflow += static_cast<double>(c_gb[r] - cap_per_gpu) / cap_d;
                    }
                    const double dh = (c_lh[r] - mean_lh) / mean_lh;
                    const double db = (static_cast<double>(c_lb[r]) - mean_lb) / mean_lb;
                    const double dg = (static_cast<double>(c_gb[r]) - mean_gb_so_far) / mean_gb_so_far;
                    h_max   = std::max(h_max, std::fabs(dh));
                    h_var  += dh * dh;
                    b_var  += db * db;
                    gb_var += dg * dg;
                }
                return 1e6 * overflow + 2.0 * h_max + h_var + 0.35 * b_var + 0.50 * gb_var;
            };

            double cur_cost = eval_layer_cost(lh, lb, global_bytes);
            for (int pass = 0; pass < 16; ++pass) {
                bool improved = false;

                // 1-opt single-expert moves
                for (uint32_t e = 0u; e < n_exp; ++e) {
                    const uint32_t ra = plan.owner_rank[m][e];
                    const auto& it = grid[static_cast<size_t>(m) * n_exp + e];
                    for (uint32_t rb = 0u; rb < world_size; ++rb) {
                        if (rb == ra) continue;
                        if (global_bytes[ra] <= cap_per_gpu && cap_per_gpu > 0ull &&
                            global_bytes[rb] + it.body_bytes > cap_per_gpu) {
                            continue;
                        }
                        lh[ra] -= it.heat;       lh[rb] += it.heat;
                        lb[ra] -= it.body_bytes; lb[rb] += it.body_bytes;
                        global_bytes[ra] -= it.body_bytes;
                        global_bytes[rb] += it.body_bytes;

                        const double cand_cost = eval_layer_cost(lh, lb, global_bytes);
                        if (cand_cost + 1e-12 < cur_cost) {
                            plan.owner_rank[m][e] = static_cast<uint8_t>(rb);
                            cur_cost = cand_cost;
                            improved = true;
                            break;
                        }
                        lh[ra] += it.heat;       lh[rb] -= it.heat;
                        lb[ra] += it.body_bytes; lb[rb] -= it.body_bytes;
                        global_bytes[ra] += it.body_bytes;
                        global_bytes[rb] -= it.body_bytes;
                    }
                }

                // 2-opt pairwise swaps across distinct ranks
                for (uint32_t e1 = 0u; e1 < n_exp; ++e1) {
                    uint32_t ra = plan.owner_rank[m][e1];
                    const auto& it1 = grid[static_cast<size_t>(m) * n_exp + e1];
                    for (uint32_t e2 = e1 + 1u; e2 < n_exp; ++e2) {
                        const uint32_t rb = plan.owner_rank[m][e2];
                        if (ra == rb) continue;
                        const auto& it2 = grid[static_cast<size_t>(m) * n_exp + e2];

                        const uint64_t new_ga = global_bytes[ra] - it1.body_bytes + it2.body_bytes;
                        const uint64_t new_gb = global_bytes[rb] - it2.body_bytes + it1.body_bytes;
                        if (cap_per_gpu > 0ull &&
                            global_bytes[ra] <= cap_per_gpu && global_bytes[rb] <= cap_per_gpu &&
                            (new_ga > cap_per_gpu || new_gb > cap_per_gpu)) {
                            continue;
                        }

                        lh[ra] = lh[ra] - it1.heat + it2.heat;
                        lh[rb] = lh[rb] - it2.heat + it1.heat;
                        lb[ra] = lb[ra] - it1.body_bytes + it2.body_bytes;
                        lb[rb] = lb[rb] - it2.body_bytes + it1.body_bytes;
                        global_bytes[ra] = new_ga;
                        global_bytes[rb] = new_gb;

                        const double cand_cost = eval_layer_cost(lh, lb, global_bytes);
                        if (cand_cost + 1e-12 < cur_cost) {
                            plan.owner_rank[m][e1] = static_cast<uint8_t>(rb);
                            plan.owner_rank[m][e2] = static_cast<uint8_t>(ra);
                            ra       = rb; // Keep `ra` synchronized with e1's updated rank!
                            cur_cost = cand_cost;
                            improved = true;
                        } else {
                            lh[ra] = lh[ra] + it1.heat - it2.heat;
                            lh[rb] = lh[rb] + it2.heat - it1.heat;
                            lb[ra] = lb[ra] + it1.body_bytes - it2.body_bytes;
                            lb[rb] = lb[rb] + it2.body_bytes - it1.body_bytes;
                            global_bytes[ra] = global_bytes[ra] - it2.body_bytes + it1.body_bytes;
                            global_bytes[rb] = global_bytes[rb] - it1.body_bytes + it2.body_bytes;
                        }
                    }
                }

                if (!improved) {
                    break;
                }
            }
        }

        // Phase 3: Global cross-layer byte & heat balance polish
        // Drives `max(global_bytes) <= cap_per_gpu` (when aggregate fits) and tightens
        // global byte skew below 0.25% while maintaining < 1.8% layer/global STRP skew.
        {
            for (int iter = 0; iter < 4096; ++iter) {
                uint32_t r_max = 0u;
                uint32_t r_min = 0u;
                for (uint32_t r = 1u; r < world_size; ++r) {
                    if (global_bytes[r] > global_bytes[r_max]) r_max = r;
                    if (global_bytes[r] < global_bytes[r_min]) r_min = r;
                }
                const bool need_cap_fix =
                    (cap_per_gpu > 0ull) &&
                    (total_exp_bytes <= static_cast<uint64_t>(world_size) * cap_per_gpu) &&
                    (global_bytes[r_max] > cap_per_gpu) &&
                    (global_bytes[r_min] < cap_per_gpu);
                const bool need_skew_polish =
                    compute_max_rel_skew_pct_u64(global_bytes) > 0.25;
                if (!need_cap_fix && !need_skew_polish) {
                    break;
                }

                const uint64_t cur_gap = global_bytes[r_max] - global_bytes[r_min];
                if (cur_gap == 0ull) {
                    break;
                }

                double   best_skew    = 1e9;
                int32_t  best_m       = -1;
                uint32_t best_e1      = 0u;
                uint32_t best_e2      = 0u;
                bool     best_is_move = false;

                for (uint32_t m = 0u; m < n_layers; ++m) {
                    for (uint32_t e = 0u; e < n_exp; ++e) {
                        if (plan.owner_rank[m][e] != r_max) continue;
                        const auto& it = grid[static_cast<size_t>(m) * n_exp + e];
                        if (it.body_bytes == 0ull || it.body_bytes >= cur_gap) continue;
                        if (!need_cap_fix && cap_per_gpu > 0ull &&
                            global_bytes[r_min] + it.body_bytes > cap_per_gpu) {
                            continue;
                        }
                        if (need_cap_fix && global_bytes[r_min] + it.body_bytes > cap_per_gpu) {
                            continue;
                        }
                        auto cand_lh = layer_rank_heat[m];
                        cand_lh[r_max] -= it.heat;
                        cand_lh[r_min] += it.heat;
                        const double sk = compute_max_rel_skew_pct(cand_lh);
                        if (sk < 1.8 && sk < best_skew) {
                            best_skew    = sk;
                            best_m       = static_cast<int32_t>(m);
                            best_e1      = e;
                            best_is_move = true;
                        }
                    }
                    for (uint32_t e1 = 0u; e1 < n_exp; ++e1) {
                        if (plan.owner_rank[m][e1] != r_max) continue;
                        const auto& it1 = grid[static_cast<size_t>(m) * n_exp + e1];
                        for (uint32_t e2 = 0u; e2 < n_exp; ++e2) {
                            if (plan.owner_rank[m][e2] != r_min) continue;
                            const auto& it2 = grid[static_cast<size_t>(m) * n_exp + e2];
                            if (it1.body_bytes <= it2.body_bytes) continue;
                            const uint64_t delta = it1.body_bytes - it2.body_bytes;
                            if (delta >= cur_gap) continue;
                            if (cap_per_gpu > 0ull && global_bytes[r_min] + delta > cap_per_gpu &&
                                (need_cap_fix || global_bytes[r_min] <= cap_per_gpu)) {
                                continue;
                            }
                            auto cand_lh = layer_rank_heat[m];
                            cand_lh[r_max] = cand_lh[r_max] - it1.heat + it2.heat;
                            cand_lh[r_min] = cand_lh[r_min] - it2.heat + it1.heat;
                            const double sk = compute_max_rel_skew_pct(cand_lh);
                            if (sk < 1.8 && sk < best_skew) {
                                best_skew    = sk;
                                best_m       = static_cast<int32_t>(m);
                                best_e1      = e1;
                                best_e2      = e2;
                                best_is_move = false;
                            }
                        }
                    }
                }

                if (best_m < 0) {
                    break;
                }
                const uint32_t m = static_cast<uint32_t>(best_m);
                if (best_is_move) {
                    const auto& it = grid[static_cast<size_t>(m) * n_exp + best_e1];
                    plan.owner_rank[m][best_e1] = static_cast<uint8_t>(r_min);
                    layer_rank_heat[m][r_max]  -= it.heat;
                    layer_rank_heat[m][r_min]  += it.heat;
                    layer_rank_bytes[m][r_max] -= it.body_bytes;
                    layer_rank_bytes[m][r_min] += it.body_bytes;
                    global_bytes[r_max]        -= it.body_bytes;
                    global_bytes[r_min]        += it.body_bytes;
                } else {
                    const auto& it1 = grid[static_cast<size_t>(m) * n_exp + best_e1];
                    const auto& it2 = grid[static_cast<size_t>(m) * n_exp + best_e2];
                    plan.owner_rank[m][best_e1] = static_cast<uint8_t>(r_min);
                    plan.owner_rank[m][best_e2] = static_cast<uint8_t>(r_max);
                    layer_rank_heat[m][r_max]   = layer_rank_heat[m][r_max] - it1.heat + it2.heat;
                    layer_rank_heat[m][r_min]   = layer_rank_heat[m][r_min] - it2.heat + it1.heat;
                    layer_rank_bytes[m][r_max]  = layer_rank_bytes[m][r_max] - it1.body_bytes + it2.body_bytes;
                    layer_rank_bytes[m][r_min]  = layer_rank_bytes[m][r_min] - it2.body_bytes + it1.body_bytes;
                    global_bytes[r_max]         = global_bytes[r_max] - it1.body_bytes + it2.body_bytes;
                    global_bytes[r_min]         = global_bytes[r_min] - it2.body_bytes + it1.body_bytes;
                }
            }
        }
    } else {
        for (uint32_t m = 0u; m < n_layers; ++m) {
            for (uint32_t e = 0u; e < n_exp; ++e) {
                const auto& it = grid[static_cast<size_t>(m) * n_exp + e];
                layer_rank_heat[m][0]  += it.heat;
                layer_rank_bytes[m][0] += it.body_bytes;
            }
        }
    }

    // Populate rank summaries & exact per-rank VRAM residency
    std::vector<std::vector<size_t>> owned_by_rank(world_size);
    for (uint32_t m = 0u; m < n_layers; ++m) {
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const uint32_t r = plan.owner_rank[m][e];
            const size_t gidx = static_cast<size_t>(m) * n_exp + e;
            const auto& it = grid[gidx];
            owned_by_rank[r].push_back(gidx);
            ++plan.rank_expert_counts[r];
            plan.rank_expert_bytes[r] += it.body_bytes;
            plan.rank_heat_sums[r]    += it.heat;
        }
        plan.max_layer_heat_skew_pct = std::max(
            plan.max_layer_heat_skew_pct, compute_max_rel_skew_pct(layer_rank_heat[m])
        );
        plan.max_layer_byte_skew_pct = std::max(
            plan.max_layer_byte_skew_pct, compute_max_rel_skew_pct_u64(layer_rank_bytes[m])
        );
    }

    plan.global_heat_skew_pct  = compute_max_rel_skew_pct(plan.rank_heat_sums);
    plan.max_strp_heat_skew_pct = std::max(plan.global_heat_skew_pct, plan.max_layer_heat_skew_pct);
    plan.max_byte_skew_pct     = compute_max_rel_skew_pct_u64(plan.rank_expert_bytes);

    bool all_resident = true;
    for (uint32_t r = 0u; r < world_size; ++r) {
        auto& vec = owned_by_rank[r];
        std::sort(vec.begin(), vec.end(), [&](size_t a, size_t b) {
            if (grid[a].heat != grid[b].heat) return grid[a].heat > grid[b].heat;
            if (grid[a].body_bytes != grid[b].body_bytes) return grid[a].body_bytes < grid[b].body_bytes;
            return a < b;
        });

        uint64_t used_exp_vram = 0ull;
        for (size_t gidx : vec) {
            const auto& it = grid[gidx];
            if (used_exp_vram + it.body_bytes <= cap_per_gpu) {
                plan.resident_in_vram[it.moe_slot][it.expert_id] = 1u;
                used_exp_vram += it.body_bytes;
                ++plan.rank_vram_resident_counts[r];
            } else {
                plan.resident_in_vram[it.moe_slot][it.expert_id] = 0u;
                ++plan.rank_host_spill_counts[r];
                all_resident = false;
            }
        }
        plan.rank_vram_expert_bytes[r]     = used_exp_vram;
        plan.rank_total_vram_used_bytes[r] = fixed_gpu_bytes + used_exp_vram;
    }

    plan.zero_pcie_miss_all_vram = all_resident;
    plan.fits_100pct_vram        = all_resident;
    plan.ok                      = true;
    return plan;
}

// -----------------------------------------------------------------------------
// 2. `LatentEpTransport`
// -----------------------------------------------------------------------------
LatentEpTransport::~LatentEpTransport() {
    shutdown();
}

void LatentEpTransport::release_pinned_ring() noexcept {
    if (pinned_ring_ptr_ != nullptr) {
        free_ep_pinned_buffer(pinned_ring_ptr_, pinned_alloc_sz_, pinned_locked_, pinned_cuda_alloc_);
    }
    pinned_ring_ptr_   = nullptr;
    pinned_alloc_sz_   = 0u;
    pinned_ring_bytes_ = 0ull;
    pinned_locked_     = false;
    pinned_cuda_alloc_ = false;
    ring_slot_cursor_  = 0u;
    ring_slot_stride_  = 0ull;
}

void LatentEpTransport::shutdown() noexcept {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            cv_.notify_all();
        }
        for (std::thread& th : workers_) {
            if (th.joinable()) {
                th.join();
            }
        }
        workers_.clear();
    }
    release_pinned_ring();
    ranks_.clear();
    p2p_accessible_.clear();
    initialized_ = false;
    stop_        = false;
    epoch_       = 0ull;
}

bool LatentEpTransport::p2p_peer_access_enabled(uint32_t src_rank, uint32_t dst_rank) const noexcept {
    if (src_rank >= opts_.world_size || dst_rank >= opts_.world_size) {
        return false;
    }
    if (src_rank == dst_rank) {
        return true;
    }
    const size_t idx = static_cast<size_t>(src_rank) * opts_.world_size + dst_rank;
    return idx < p2p_accessible_.size() && p2p_accessible_[idx] != 0u;
}

bool LatentEpTransport::init(const EpTransportOptions& opts, std::string* err) {
    shutdown();

    if (opts.world_size != 1u && opts.world_size != 2u && opts.world_size != 4u) {
        if (err) *err = "LatentEpTransport world_size must be 1, 2, or 4";
        return false;
    }
    if (opts.max_rows == 0u || opts.dim == 0u || opts.latent_dim == 0u) {
        if (err) *err = "LatentEpTransport dimensions must be > 0";
        return false;
    }

    opts_ = opts;
    const uint32_t W = opts_.world_size;

    ranks_.clear();
    ranks_.reserve(W);
    for (uint32_t r = 0u; r < W; ++r) {
        auto rb = std::make_unique<RankBuffers>();
        rb->rank = r;
        rb->hit_rows.reserve(opts_.max_rows);
        rb->scatter_wire.resize(static_cast<size_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float), 0u);
        rb->gather_latent_wire.resize(static_cast<size_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float), 0u);
        rb->gather_shared_wire.resize(static_cast<size_t>(opts_.max_rows) * opts_.dim * sizeof(float), 0u);
        rb->z_in_unpacked.assign(static_cast<size_t>(opts_.max_rows) * opts_.latent_dim, 0.0f);
        rb->z_partial_f32.assign(static_cast<size_t>(opts_.max_rows) * opts_.latent_dim, 0.0f);
        rb->u_shared_f32.assign(static_cast<size_t>(opts_.max_rows) * opts_.dim, 0.0f);
        if (opts_.transport_kind == TransportKind::NvlinkOrPcieP2P) {
            rb->p2p_peer_rx_slot.resize(rb->scatter_wire.size(), 0u);
            rb->p2p_peer_tx_slot.resize(rb->gather_latent_wire.size() + rb->gather_shared_wire.size(), 0u);
        }
        ranks_.push_back(std::move(rb));
    }

    // Configure P2P peer access matrix
    p2p_accessible_.assign(static_cast<size_t>(W) * W, 0u);
    for (uint32_t a = 0u; a < W; ++a) {
        p2p_accessible_[static_cast<size_t>(a) * W + a] = 1u;
    }
    if (opts_.transport_kind == TransportKind::NvlinkOrPcieP2P) {
#if STRATA_NC_EP_GPU
        if (opts_.gpu_device_ids.size() == W) {
            for (uint32_t a = 0u; a < W; ++a) {
                for (uint32_t b = 0u; b < W; ++b) {
                    if (a == b) continue;
                    int can = 0;
#if defined(__HIPCC__)
                    if (hipDeviceCanAccessPeer(&can, opts_.gpu_device_ids[a], opts_.gpu_device_ids[b]) == hipSuccess && can != 0) {
                        (void)hipSetDevice(opts_.gpu_device_ids[a]);
                        (void)hipDeviceEnablePeerAccess(opts_.gpu_device_ids[b], 0);
                        p2p_accessible_[static_cast<size_t>(a) * W + b] = 1u;
                    }
#else
                    if (cudaDeviceCanAccessPeer(&can, opts_.gpu_device_ids[a], opts_.gpu_device_ids[b]) == cudaSuccess && can != 0) {
                        (void)cudaSetDevice(opts_.gpu_device_ids[a]);
                        (void)cudaDeviceEnablePeerAccess(opts_.gpu_device_ids[b], 0);
                        p2p_accessible_[static_cast<size_t>(a) * W + b] = 1u;
                    }
#endif
                }
            }
        } else {
            for (uint32_t a = 0u; a < W; ++a) {
                for (uint32_t b = 0u; b < W; ++b) {
                    p2p_accessible_[static_cast<size_t>(a) * W + b] = 1u;
                }
            }
        }
#else
        for (uint32_t a = 0u; a < W; ++a) {
            for (uint32_t b = 0u; b < W; ++b) {
                p2p_accessible_[static_cast<size_t>(a) * W + b] = 1u;
            }
        }
#endif
    }

    // Allocate page-locked ring buffer for `HostPinnedRing`
    if (opts_.transport_kind == TransportKind::HostPinnedRing) {
        constexpr uint32_t kRingSlots = 2u;
        const uint64_t per_rank_bytes =
            static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float) +
            static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float) +
            static_cast<uint64_t>(opts_.max_rows) * opts_.dim * sizeof(float);
        ring_slot_stride_  = align_up_u64(static_cast<uint64_t>(W) * per_rank_bytes, 4096ull);
        pinned_ring_bytes_ = static_cast<uint64_t>(kRingSlots) * ring_slot_stride_;
        void* p = alloc_ep_pinned_buffer(
            static_cast<size_t>(pinned_ring_bytes_),
            pinned_alloc_sz_,
            pinned_locked_,
            pinned_cuda_alloc_
        );
        if (p == nullptr) {
            if (err) *err = "Failed to allocate HostPinnedRing exchange buffer";
            return false;
        }
        pinned_ring_ptr_ = static_cast<uint8_t*>(p);
        std::memset(pinned_ring_ptr_, 0, pinned_alloc_sz_);
    }

    // Spawn persistent worker threads for multi-GPU concurrent rank dispatch (`W > 1`)
    if (W > 1u) {
        stop_  = false;
        epoch_ = 0ull;
        workers_.reserve(W);
        for (uint32_t r = 0u; r < W; ++r) {
            workers_.emplace_back(&LatentEpTransport::worker_loop, this, r);
        }
    }

    initialized_ = true;
    return true;
}

void LatentEpTransport::worker_loop(uint32_t rank_idx) {
    uint64_t seen_epoch = 0ull;
    for (;;) {
        const RankWorkerFn* fn    = nullptr;
        uint32_t            M     = 0u;
        const float*        x_sh  = nullptr;
        const uint8_t*      amask = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stop_ || epoch_ > seen_epoch; });
            if (stop_) {
                break;
            }
            seen_epoch = epoch_;
            fn         = active_fn_;
            M          = active_M_;
            x_sh       = active_x_shared_;
            amask      = active_mask_;
        }

        RankBuffers& rb = *ranks_[rank_idx];
        RankDispatchView view{};
        view.rank            = rank_idx;
        view.M               = M;
        view.dim             = opts_.dim;
        view.latent_dim      = opts_.latent_dim;
        view.hit_rows        = rb.hit_rows.empty() ? nullptr : rb.hit_rows.data();
        view.hit_row_count   = static_cast<uint32_t>(rb.hit_rows.size());
        view.z_in_packed_f32 = rb.z_in_unpacked.data();
        view.x_shared_f32    = x_sh;
        view.active_mask     = amask;
        view.z_partial_out   = rb.z_partial_f32.data();
        view.u_shared_out    = rb.u_shared_f32.data();
        view.stream          = &rb.stream;

        if (fn != nullptr && *fn) {
            (*fn)(view);
        }

        // Compress outgoing rank partial buffers onto the wire/ring
        const size_t lat_elems = static_cast<size_t>(view.hit_row_count) * opts_.latent_dim;
        const size_t sh_elems  = static_cast<size_t>(M) * opts_.dim;
        if (lat_elems > 0u) {
            compress_f32_to_wire(rb.z_partial_f32.data(), lat_elems, opts_.latent_precision, rb.gather_latent_wire.data());
        }
        compress_f32_to_wire(rb.u_shared_f32.data(), sh_elems, opts_.shared_precision, rb.gather_shared_wire.data());

        if (opts_.transport_kind == TransportKind::HostPinnedRing && pinned_ring_ptr_ != nullptr) {
            const uint64_t per_rank_bytes =
                static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float) * 2ull +
                static_cast<uint64_t>(opts_.max_rows) * opts_.dim * sizeof(float);
            const uint64_t lat_cap = static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float);
            uint8_t* slot_base = pinned_ring_ptr_ + static_cast<uint64_t>(ring_slot_cursor_) * ring_slot_stride_ +
                                 static_cast<uint64_t>(rank_idx) * per_rank_bytes;
            const size_t lat_bytes = lat_elems * precision_elem_bytes(opts_.latent_precision);
            const size_t sh_bytes  = sh_elems * precision_elem_bytes(opts_.shared_precision);
            if (lat_bytes > 0u) {
                std::memcpy(slot_base + lat_cap, rb.gather_latent_wire.data(), lat_bytes);
            }
            if (sh_bytes > 0u) {
                std::memcpy(slot_base + 2ull * lat_cap, rb.gather_shared_wire.data(), sh_bytes);
            }
        } else if (opts_.transport_kind == TransportKind::NvlinkOrPcieP2P) {
            const size_t lat_bytes = lat_elems * precision_elem_bytes(opts_.latent_precision);
            const size_t sh_bytes  = sh_elems * precision_elem_bytes(opts_.shared_precision);
            if (lat_bytes > 0u) {
                std::memcpy(rb.p2p_peer_tx_slot.data(), rb.gather_latent_wire.data(), lat_bytes);
            }
            if (sh_bytes > 0u) {
                std::memcpy(rb.p2p_peer_tx_slot.data() + lat_bytes, rb.gather_shared_wire.data(), sh_bytes);
            }
        }

        if (pending_workers_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            std::lock_guard<std::mutex> dlk(mu_);
            done_cv_.notify_one();
        }
    }
}

void LatentEpTransport::build_routing_bitmap(
    uint32_t              M,
    uint32_t              top_k,
    const int32_t*        topk_ids,
    const uint8_t*        active_mask,
    uint32_t              moe_slot,
    const EpClusterPlan&  plan,
    uint32_t              world_size,
    std::vector<uint8_t>& out_packed_bitmap,
    std::vector<uint8_t>& out_row_masks
) {
    out_row_masks.assign(M, 0u);
    const size_t packed_bytes = (static_cast<size_t>(M) * world_size + 7u) / 8u;
    out_packed_bitmap.assign(packed_bytes, 0u);

    for (uint32_t r = 0u; r < M; ++r) {
        if (active_mask != nullptr && active_mask[r] == 0u) {
            continue;
        }
        uint8_t mask = 0u;
        const int32_t* ids_r = topk_ids + static_cast<size_t>(r) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = ids_r[k];
            if (eid >= 0) {
                const uint8_t owner = plan.owner_of(moe_slot, static_cast<uint32_t>(eid));
                if (owner < world_size) {
                    mask |= static_cast<uint8_t>(1u << owner);
                }
            }
        }
        out_row_masks[r] = mask;
        for (uint32_t p = 0u; p < world_size; ++p) {
            if ((mask & (1u << p)) != 0u) {
                const size_t bit_idx = static_cast<size_t>(r) * world_size + p;
                out_packed_bitmap[bit_idx >> 3] |= static_cast<uint8_t>(1u << (bit_idx & 7u));
            }
        }
    }
}

bool LatentEpTransport::query_routing_bitmap(
    const uint8_t* packed_bitmap,
    uint32_t       row,
    uint32_t       rank,
    uint32_t       world_size
) noexcept {
    if (packed_bitmap == nullptr || rank >= world_size) {
        return false;
    }
    const size_t bit_idx = static_cast<size_t>(row) * world_size + rank;
    return ((packed_bitmap[bit_idx >> 3] >> (bit_idx & 7u)) & 1u) != 0u;
}

bool LatentEpTransport::dispatch_and_reduce(
    uint32_t              M,
    const float*          z_in,
    const float*          x_shared,
    const uint8_t*        active_mask,
    const uint8_t*        row_rank_masks,
    uint32_t              bitmap_bytes,
    const RankWorkerFn&   worker_fn,
    float*                z_routed_out,
    float*                u_shared_out,
    EpTransportStepStats* out_stats,
    std::string*          err
) {
    if (!initialized_) {
        if (err) *err = "LatentEpTransport is not initialized";
        return false;
    }
    if (M > opts_.max_rows) {
        if (err) *err = "Batch rows M exceeds transport max_rows";
        return false;
    }
    if (M == 0u) {
        if (out_stats != nullptr) {
            *out_stats = EpTransportStepStats{};
            out_stats->per_rank_rows_dispatched.assign(opts_.world_size, 0ull);
        }
        return true;
    }

    const uint32_t W = opts_.world_size;
    const size_t lat_elem_b = precision_elem_bytes(opts_.latent_precision);
    const size_t sh_elem_b  = precision_elem_bytes(opts_.shared_precision);

    EpTransportStepStats stats{};
    stats.per_rank_rows_dispatched.assign(W, 0ull);

    // Fast path for single-GPU (`EP-1`): zero network/PCIe/host-ring transfers
    if (W == 1u) {
        RankBuffers& rb = *ranks_[0];
        rb.hit_rows.clear();
        for (uint32_t r = 0u; r < M; ++r) {
            if (active_mask != nullptr && active_mask[r] == 0u) continue;
            if ((row_rank_masks[r] & 1u) != 0u) {
                const uint32_t local_idx = static_cast<uint32_t>(rb.hit_rows.size());
                rb.hit_rows.push_back(r);
                std::copy_n(
                    z_in + static_cast<size_t>(r) * opts_.latent_dim,
                    opts_.latent_dim,
                    rb.z_in_unpacked.data() + static_cast<size_t>(local_idx) * opts_.latent_dim
                );
            }
        }
        std::fill_n(rb.z_partial_f32.data(), rb.hit_rows.size() * opts_.latent_dim, 0.0f);
        std::fill_n(rb.u_shared_f32.data(), static_cast<size_t>(M) * opts_.dim, 0.0f);

        RankDispatchView view{};
        view.rank            = 0u;
        view.M               = M;
        view.dim             = opts_.dim;
        view.latent_dim      = opts_.latent_dim;
        view.hit_rows        = rb.hit_rows.empty() ? nullptr : rb.hit_rows.data();
        view.hit_row_count   = static_cast<uint32_t>(rb.hit_rows.size());
        view.z_in_packed_f32 = rb.z_in_unpacked.data();
        view.x_shared_f32    = x_shared;
        view.active_mask     = active_mask;
        view.z_partial_out   = rb.z_partial_f32.data();
        view.u_shared_out    = rb.u_shared_f32.data();
        view.stream          = &rb.stream;

        if (worker_fn) {
            worker_fn(view);
        }

        std::fill_n(z_routed_out, static_cast<size_t>(M) * opts_.latent_dim, 0.0f);
        for (size_t i = 0; i < rb.hit_rows.size(); ++i) {
            const uint32_t r = rb.hit_rows[i];
            std::copy_n(
                rb.z_partial_f32.data() + i * opts_.latent_dim,
                opts_.latent_dim,
                z_routed_out + static_cast<size_t>(r) * opts_.latent_dim
            );
        }
        std::copy_n(rb.u_shared_f32.data(), static_cast<size_t>(M) * opts_.dim, u_shared_out);

        stats.per_rank_rows_dispatched[0] = rb.hit_rows.size();
        if (out_stats != nullptr) {
            *out_stats = std::move(stats);
        }
        return true;
    }

    // Multi-GPU (`EP-2` / `EP-4`):
    // 1. Compress ONLY hit rows `[H_p, latent_dim]` per rank `p` using compact routing bitmap!
    ring_slot_cursor_ = (ring_slot_cursor_ + 1u) & 1u;
    const uint64_t per_rank_ring_bytes =
        static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float) * 2ull +
        static_cast<uint64_t>(opts_.max_rows) * opts_.dim * sizeof(float);

    uint32_t active_row_count = 0u;
    for (uint32_t r = 0u; r < M; ++r) {
        if (active_mask == nullptr || active_mask[r] != 0u) {
            ++active_row_count;
        }
    }

    for (uint32_t p = 0u; p < W; ++p) {
        RankBuffers& rb = *ranks_[p];
        rb.hit_rows.clear();
        for (uint32_t r = 0u; r < M; ++r) {
            if (active_mask != nullptr && active_mask[r] == 0u) continue;
            if ((row_rank_masks[r] & (1u << p)) != 0u) {
                rb.hit_rows.push_back(r);
            } else {
                ++stats.skipped_rank_row_transmissions;
            }
        }
        stats.per_rank_rows_dispatched[p] = rb.hit_rows.size();

        const uint32_t hp = static_cast<uint32_t>(rb.hit_rows.size());
        const size_t lat_row_bytes = static_cast<size_t>(opts_.latent_dim) * lat_elem_b;
        const size_t pkt_bytes     = static_cast<size_t>(hp) * lat_row_bytes;

        for (uint32_t i = 0u; i < hp; ++i) {
            const uint32_t r = rb.hit_rows[i];
            compress_f32_to_wire(
                z_in + static_cast<size_t>(r) * opts_.latent_dim,
                opts_.latent_dim,
                opts_.latent_precision,
                rb.scatter_wire.data() + static_cast<size_t>(i) * lat_row_bytes
            );
        }

        if (pkt_bytes > 0u) {
            if (opts_.transport_kind == TransportKind::HostPinnedRing && pinned_ring_ptr_ != nullptr) {
                uint8_t* slot_base = pinned_ring_ptr_ + static_cast<uint64_t>(ring_slot_cursor_) * ring_slot_stride_ +
                                     static_cast<uint64_t>(p) * per_rank_ring_bytes;
                std::memcpy(slot_base, rb.scatter_wire.data(), pkt_bytes);
                decompress_wire_to_f32(slot_base, static_cast<size_t>(hp) * opts_.latent_dim, opts_.latent_precision, rb.z_in_unpacked.data());
            } else if (opts_.transport_kind == TransportKind::NvlinkOrPcieP2P) {
                std::memcpy(rb.p2p_peer_rx_slot.data(), rb.scatter_wire.data(), pkt_bytes);
                decompress_wire_to_f32(rb.p2p_peer_rx_slot.data(), static_cast<size_t>(hp) * opts_.latent_dim, opts_.latent_precision, rb.z_in_unpacked.data());
            } else {
                decompress_wire_to_f32(rb.scatter_wire.data(), static_cast<size_t>(hp) * opts_.latent_dim, opts_.latent_precision, rb.z_in_unpacked.data());
            }
        }

        std::fill_n(rb.z_partial_f32.data(), static_cast<size_t>(hp) * opts_.latent_dim, 0.0f);
        std::fill_n(rb.u_shared_f32.data(), static_cast<size_t>(M) * opts_.dim, 0.0f);

        stats.bytes_transferred_scatter += pkt_bytes;
        stats.bytes_transferred_gather  += pkt_bytes;
        stats.bytes_transferred_shared  += static_cast<uint64_t>(active_row_count) * opts_.dim * sh_elem_b;
    }
    stats.bytes_transferred_bitmap = static_cast<uint64_t>(W) * bitmap_bytes;
    stats.bytes_transferred_latent =
        stats.bytes_transferred_scatter + stats.bytes_transferred_gather + stats.bytes_transferred_bitmap;

    // 2. Concurrent multi-rank dispatch
    {
        std::unique_lock<std::mutex> lk(mu_);
        active_fn_       = &worker_fn;
        active_M_        = M;
        active_x_shared_ = x_shared;
        active_mask_     = active_mask;
        pending_workers_.store(W, std::memory_order_release);
        ++epoch_;
        cv_.notify_all();
        done_cv_.wait(lk, [&]() { return pending_workers_.load(std::memory_order_acquire) == 0u; });
        active_fn_ = nullptr;
    }

    // 3. Strict deterministic ascending rank-order reduce (`rank 0 + rank 1 + ... + rank (W - 1)`)
    std::fill_n(z_routed_out, static_cast<size_t>(M) * opts_.latent_dim, 0.0f);
    std::fill_n(u_shared_out, static_cast<size_t>(M) * opts_.dim, 0.0f);

    const uint64_t lat_cap = static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float);
    for (uint32_t p = 0u; p < W; ++p) {
        const RankBuffers& rb = *ranks_[p];
        const size_t hp       = rb.hit_rows.size();
        const size_t lat_row_bytes = static_cast<size_t>(opts_.latent_dim) * lat_elem_b;

        const uint8_t* lat_wire_ptr = rb.gather_latent_wire.data();
        const uint8_t* sh_wire_ptr  = rb.gather_shared_wire.data();

        if (opts_.transport_kind == TransportKind::HostPinnedRing && pinned_ring_ptr_ != nullptr) {
            const uint8_t* slot_base = pinned_ring_ptr_ + static_cast<uint64_t>(ring_slot_cursor_) * ring_slot_stride_ +
                                       static_cast<uint64_t>(p) * per_rank_ring_bytes;
            lat_wire_ptr = slot_base + lat_cap;
            sh_wire_ptr  = slot_base + 2ull * lat_cap;
        } else if (opts_.transport_kind == TransportKind::NvlinkOrPcieP2P) {
            const size_t lat_bytes = hp * lat_row_bytes;
            lat_wire_ptr = rb.p2p_peer_tx_slot.data();
            sh_wire_ptr  = rb.p2p_peer_tx_slot.data() + lat_bytes;
        }

        for (size_t i = 0u; i < hp; ++i) {
            const uint32_t r = rb.hit_rows[i];
            accum_wire_to_f32(
                lat_wire_ptr + i * lat_row_bytes,
                opts_.latent_dim,
                opts_.latent_precision,
                z_routed_out + static_cast<size_t>(r) * opts_.latent_dim
            );
        }

        const size_t sh_row_bytes = static_cast<size_t>(opts_.dim) * sh_elem_b;
        for (uint32_t r = 0u; r < M; ++r) {
            if (active_mask != nullptr && active_mask[r] == 0u) continue;
            accum_wire_to_f32(
                sh_wire_ptr + static_cast<size_t>(r) * sh_row_bytes,
                opts_.dim,
                opts_.shared_precision,
                u_shared_out + static_cast<size_t>(r) * opts_.dim
            );
        }
    }

    if (out_stats != nullptr) {
        *out_stats = std::move(stats);
    }
    return true;
}

// -----------------------------------------------------------------------------
// 3. `EpShortcutMoEExecutor`
// -----------------------------------------------------------------------------
bool EpShortcutMoEExecutor::build_shared_expert_shards(std::string* err) {
    const uint32_t W = plan_.world_size;
    const uint32_t L = cfg_.n_moe_layers;
    const uint32_t dim = cfg_.dim;
    const uint32_t sh_hid = cfg_.shared_hidden_dim;
    const uint8_t* e8p = e8p_table_ ? e8p_table_ : builtin_fallback_e8p_table().data();

    layer_shards_.clear();
    layer_shards_.resize(L);

    telemetry_.per_rank_shared_weight_bytes.assign(W, 0ull);
    telemetry_.total_shared_weight_bytes = 0ull;

    for (uint32_t m = 0u; m < L; ++m) {
        const MoeLayerParams& mp = (*moe_layers_)[m];
        auto& ls = layer_shards_[m];
        ls.shared_by_rank.resize(W);

        if (mp.shared_w1.empty() || mp.shared_w2.empty() || sh_hid == 0u) {
            continue;
        }
        if (mp.shared_w1.rows != sh_hid || mp.shared_w1.cols != dim ||
            mp.shared_w2.rows != dim || mp.shared_w2.cols != sh_hid) {
            if (err) *err = "SharedExpert matrix shape mismatch in layer " + std::to_string(m);
            return false;
        }

        const uint32_t base = sh_hid / W;
        const uint32_t rem  = sh_hid % W;
        uint32_t cursor = 0u;

        std::vector<float> tmp_row(sh_hid, 0.0f);

        for (uint32_t p = 0u; p < W; ++p) {
            auto& sh = ls.shared_by_rank[p];
            sh.col_begin = cursor;
            sh.col_count = base + ((p < rem) ? 1u : 0u);
            cursor += sh.col_count;
            if (sh.col_count == 0u) {
                continue;
            }

            // 1) Row-slice `shared_w1 [sh_hid, dim]` -> `[col_count, dim]`
            if (mp.shared_w1.code_id == CODEC_MXFP4) {
                sh.w1_shard.rows    = sh.col_count;
                sh.w1_shard.cols    = dim;
                sh.w1_shard.code_id = CODEC_MXFP4;
                sh.w1_shard.fwht128 = mp.shared_w1.fwht128;
                const size_t k_half = dim / 2u;
                const size_t k_blk  = dim / 32u;
                const size_t p0_bytes = static_cast<size_t>(sh.col_count) * k_half;
                const size_t p1_bytes = static_cast<size_t>(sh.col_count) * k_blk;
                sh.w1_shard.storage.resize(p0_bytes + p1_bytes);
                const uint8_t* src_p0 = mp.shared_w1.data() + static_cast<size_t>(sh.col_begin) * k_half;
                const uint8_t* src_p1 = mp.shared_w1.data() + static_cast<size_t>(sh_hid) * k_half +
                                        static_cast<size_t>(sh.col_begin) * k_blk;
                std::memcpy(sh.w1_shard.storage.data(), src_p0, p0_bytes);
                std::memcpy(sh.w1_shard.storage.data() + p0_bytes, src_p1, p1_bytes);
            } else {
                const size_t row_bytes = encoded_matrix_bytes(1u, dim, mp.shared_w1.code_id);
                sh.w1_shard = QuantizedMatrix::from_external(
                    sh.col_count, dim, mp.shared_w1.code_id,
                    mp.shared_w1.data() + static_cast<size_t>(sh.col_begin) * row_bytes,
                    mp.shared_w1.fwht128
                );
            }

            // 2) Column-slice `shared_w2 [dim, sh_hid]` -> `[dim, col_count]`
            const uint8_t w2_code = mp.shared_w2.code_id;
            const bool exact_aligned =
                (w2_code == CODEC_F32) ||
                (w2_code == CODEC_BF16) ||
                (w2_code == CODEC_MXFP4 && (sh.col_begin % 32u) == 0u && (sh.col_count % 32u) == 0u) ||
                ((sh.col_begin % kSuperblockWeights) == 0u && (sh.col_count % kSuperblockWeights) == 0u);

            if (exact_aligned) {
                sh.w2_shard.rows    = dim;
                sh.w2_shard.cols    = sh.col_count;
                sh.w2_shard.code_id = w2_code;
                sh.w2_shard.fwht128 = mp.shared_w2.fwht128;

                if (w2_code == CODEC_F32 || w2_code == CODEC_BF16) {
                    const size_t elem_b = (w2_code == CODEC_F32) ? 4u : 2u;
                    const size_t src_stride = static_cast<size_t>(sh_hid) * elem_b;
                    const size_t dst_stride = static_cast<size_t>(sh.col_count) * elem_b;
                    sh.w2_shard.storage.resize(static_cast<size_t>(dim) * dst_stride);
                    for (uint32_t i = 0u; i < dim; ++i) {
                        std::memcpy(
                            sh.w2_shard.storage.data() + static_cast<size_t>(i) * dst_stride,
                            mp.shared_w2.data() + static_cast<size_t>(i) * src_stride + static_cast<size_t>(sh.col_begin) * elem_b,
                            dst_stride
                        );
                    }
                } else if (w2_code == CODEC_MXFP4) {
                    const size_t src_half = sh_hid / 2u;
                    const size_t src_blk  = sh_hid / 32u;
                    const size_t dst_half = sh.col_count / 2u;
                    const size_t dst_blk  = sh.col_count / 32u;
                    const size_t p0_bytes = static_cast<size_t>(dim) * dst_half;
                    const size_t p1_bytes = static_cast<size_t>(dim) * dst_blk;
                    sh.w2_shard.storage.resize(p0_bytes + p1_bytes);
                    const uint8_t* src_p0 = mp.shared_w2.data();
                    const uint8_t* src_p1 = mp.shared_w2.data() + static_cast<size_t>(dim) * src_half;
                    for (uint32_t i = 0u; i < dim; ++i) {
                        std::memcpy(
                            sh.w2_shard.storage.data() + static_cast<size_t>(i) * dst_half,
                            src_p0 + static_cast<size_t>(i) * src_half + (sh.col_begin / 2u),
                            dst_half
                        );
                        std::memcpy(
                            sh.w2_shard.storage.data() + p0_bytes + static_cast<size_t>(i) * dst_blk,
                            src_p1 + static_cast<size_t>(i) * src_blk + (sh.col_begin / 32u),
                            dst_blk
                        );
                    }
                } else {
                    const uint32_t bs = codec_bytes_per_256(w2_code);
                    const size_t src_sb_row = sh_hid / kSuperblockWeights;
                    const size_t dst_sb_row = sh.col_count / kSuperblockWeights;
                    const size_t sb_off     = sh.col_begin / kSuperblockWeights;
                    const size_t dst_row_b  = dst_sb_row * bs;
                    sh.w2_shard.storage.resize(static_cast<size_t>(dim) * dst_row_b);
                    for (uint32_t i = 0u; i < dim; ++i) {
                        std::memcpy(
                            sh.w2_shard.storage.data() + static_cast<size_t>(i) * dst_row_b,
                            mp.shared_w2.data() + (static_cast<size_t>(i) * src_sb_row + sb_off) * bs,
                            dst_row_b
                        );
                    }
                }
            } else {
                // Sub-superblock fallback for tiny non-256-aligned test fixtures
                sh.w2_shard.rows    = dim;
                sh.w2_shard.cols    = sh.col_count;
                sh.w2_shard.code_id = CODEC_F32;
                sh.w2_shard.storage.resize(static_cast<size_t>(dim) * sh.col_count * sizeof(float));
                float* dst_f = reinterpret_cast<float*>(sh.w2_shard.storage.data());
                for (uint32_t i = 0u; i < dim; ++i) {
                    builtin_dequantize_matrix_row(mp.shared_w2, i, tmp_row.data(), e8p);
                    std::memcpy(
                        dst_f + static_cast<size_t>(i) * sh.col_count,
                        tmp_row.data() + sh.col_begin,
                        static_cast<size_t>(sh.col_count) * sizeof(float)
                    );
                }
            }

            sh.shard_bytes =
                encoded_matrix_bytes(sh.w1_shard.rows, sh.w1_shard.cols, sh.w1_shard.code_id) +
                encoded_matrix_bytes(sh.w2_shard.rows, sh.w2_shard.cols, sh.w2_shard.code_id);
            telemetry_.per_rank_shared_weight_bytes[p] += sh.shard_bytes;
            telemetry_.total_shared_weight_bytes       += sh.shard_bytes;
        }
    }

    return true;
}

bool EpShortcutMoEExecutor::init(
    const ModelConfig&                 cfg,
    const std::vector<MoeLayerParams>& moe_layers,
    const EpClusterPlan&               plan,
    const EpTransportOptions&          transport_opts,
    const uint8_t*                     e8p_table,
    const CodecOps*                    codec_ops,
    std::string*                       err
) {
    initialized_ = false;
    if (!plan.ok) {
        if (err) *err = "EpClusterPlan is invalid: " + plan.error;
        return false;
    }
    if (moe_layers.size() != cfg.n_moe_layers) {
        if (err) *err = "moe_layers size does not match cfg.n_moe_layers";
        return false;
    }
    if (plan.n_moe_layers != cfg.n_moe_layers || plan.n_experts != cfg.n_experts) {
        if (err) *err = "EpClusterPlan topology does not match ModelConfig";
        return false;
    }
    if (transport_opts.world_size != plan.world_size) {
        if (err) *err = "transport_opts.world_size does not match plan.world_size";
        return false;
    }

    cfg_        = cfg;
    moe_layers_ = &moe_layers;
    plan_       = plan;

    if (e8p_table != nullptr) {
        std::memcpy(e8p_storage_.data(), e8p_table, 2048u);
        e8p_table_ = e8p_storage_.data();
    } else {
        const auto& def = builtin_fallback_e8p_table();
        std::memcpy(e8p_storage_.data(), def.data(), 2048u);
        e8p_table_ = e8p_storage_.data();
    }

    if (codec_ops != nullptr) {
        codec_ops_     = *codec_ops;
        has_codec_ops_ = true;
    } else {
        codec_ops_     = CodecOps{};
        has_codec_ops_ = false;
    }

    EpTransportOptions topts = transport_opts;
    topts.dim        = cfg_.dim;
    topts.latent_dim = cfg_.latent_dim;
    if (topts.max_rows == 0u) {
        topts.max_rows = kMaxBatchVerifyRows;
    }
    if (!transport_.init(topts, err)) {
        return false;
    }

    const uint32_t max_r = topts.max_rows;
    const uint32_t W     = plan_.world_size;
    const uint32_t top_k = std::min(cfg_.experts_top_k, cfg_.n_experts);

    router_logits_.assign(static_cast<size_t>(max_r) * cfg_.n_experts, 0.0f);
    topk_ids_.assign(static_cast<size_t>(max_r) * top_k, 0);
    topk_weights_.assign(static_cast<size_t>(max_r) * top_k, 0.0f);
    z_in_.assign(static_cast<size_t>(max_r) * cfg_.latent_dim, 0.0f);
    z_routed_.assign(static_cast<size_t>(max_r) * cfg_.latent_dim, 0.0f);
    z_norm_.assign(static_cast<size_t>(max_r) * cfg_.latent_dim, 0.0f);
    u_routed_.assign(static_cast<size_t>(max_r) * cfg_.dim, 0.0f);
    u_shared_.assign(static_cast<size_t>(max_r) * cfg_.dim, 0.0f);
    packed_bitmap_.assign((static_cast<size_t>(max_r) * W + 7u) / 8u, 0u);
    row_rank_masks_.assign(max_r, 0u);

    const uint32_t max_sh_per_rank = (cfg_.shared_hidden_dim + W - 1u) / W;
    rank_sh_hidden_.resize(W);
    rank_exp_hidden_.resize(W);
    rank_exp_out_.resize(W);
    for (uint32_t p = 0u; p < W; ++p) {
        rank_sh_hidden_[p].assign(static_cast<size_t>(max_r) * max_sh_per_rank, 0.0f);
        rank_exp_hidden_[p].assign(static_cast<size_t>(max_r) * cfg_.expert_hidden_dim, 0.0f);
        rank_exp_out_[p].assign(static_cast<size_t>(max_r) * top_k * cfg_.latent_dim, 0.0f);
    }

    if (!build_shared_expert_shards(err)) {
        return false;
    }

    reset_telemetry();
    initialized_ = true;
    return true;
}

bool EpShortcutMoEExecutor::init(
    const NemoChonkModelWeights& weights,
    const EpClusterPlan&         plan,
    const EpTransportOptions&    transport_opts,
    const CodecOps*              codec_ops,
    std::string*                 err
) {
    const uint8_t* e8p = weights.e8p_tables.size() == 2048u ? weights.e8p_tables.data() : nullptr;
    return init(weights.config, weights.moe_layers, plan, transport_opts, e8p, codec_ops, err);
}

void EpShortcutMoEExecutor::reset_telemetry() noexcept {
    const uint32_t W = plan_.world_size ? plan_.world_size : 1u;
    const auto saved_shared_bytes = telemetry_.per_rank_shared_weight_bytes;
    const uint64_t saved_total_sh = telemetry_.total_shared_weight_bytes;

    telemetry_ = EpExecutorTelemetry{};
    telemetry_.world_size                 = W;
    telemetry_.transport_kind             = transport_.options().transport_kind;
    telemetry_.latent_precision           = transport_.options().latent_precision;
    telemetry_.shared_precision           = transport_.options().shared_precision;
    telemetry_.zero_pcie_miss_all_vram    = plan_.zero_pcie_miss_all_vram;
    telemetry_.per_rank_hit_counts.assign(W, 0ull);
    telemetry_.per_rank_shared_weight_bytes = saved_shared_bytes;
    telemetry_.total_shared_weight_bytes    = saved_total_sh;
}

bool EpShortcutMoEExecutor::forward_layer(
    uint32_t        moe_slot,
    const float*    x_sc,
    const float*    x_shared,
    float*          u_ffn,
    uint32_t        M,
    const uint8_t*  active_mask,
    EpLayerMetrics* out_metrics,
    std::string*    err
) {
    if (!initialized_) {
        if (err) *err = "EpShortcutMoEExecutor is not initialized";
        return false;
    }
    if (moe_slot >= cfg_.n_moe_layers) {
        if (err) *err = "moe_slot out of range";
        return false;
    }
    if (M == 0u || M > transport_.options().max_rows) {
        if (err) *err = "M out of valid [1 .. max_rows] range";
        return false;
    }
    if (x_sc == nullptr || x_shared == nullptr || u_ffn == nullptr) {
        if (err) *err = "Null input/output pointer passed to forward_layer";
        return false;
    }

    const MoeLayerParams& mp       = (*moe_layers_)[moe_slot];
    const uint32_t        dim      = cfg_.dim;
    const uint32_t        lat_dim  = cfg_.latent_dim;
    const uint32_t        n_exp    = cfg_.n_experts;
    const uint32_t        top_k    = std::min(cfg_.experts_top_k, n_exp);
    const uint32_t        exp_hid  = cfg_.expert_hidden_dim;
    const uint32_t        W        = plan_.world_size;
    const float           clamp    = cfg_.clamp_scale;
    const float           eps      = cfg_.rms_eps;
    const CodecOps*       cops     = has_codec_ops_ ? &codec_ops_ : nullptr;

    std::vector<const float*> active_x_sc;
    std::vector<float*>       active_logits_ptrs;
    std::vector<float*>       active_zin_ptrs;
    std::vector<uint32_t>     active_row_ids;
    active_x_sc.reserve(M);
    active_logits_ptrs.reserve(M);
    active_zin_ptrs.reserve(M);
    active_row_ids.reserve(M);

    for (uint32_t m = 0u; m < M; ++m) {
        if (active_mask != nullptr && active_mask[m] == 0u) {
            std::fill_n(topk_ids_.data() + static_cast<size_t>(m) * top_k, top_k, 0);
            std::fill_n(topk_weights_.data() + static_cast<size_t>(m) * top_k, top_k, 0.0f);
            std::fill_n(z_in_.data() + static_cast<size_t>(m) * lat_dim, lat_dim, 0.0f);
            std::fill_n(u_ffn + static_cast<size_t>(m) * dim, dim, 0.0f);
            continue;
        }
        active_row_ids.push_back(m);
        active_x_sc.push_back(x_sc + static_cast<size_t>(m) * dim);
        active_logits_ptrs.push_back(router_logits_.data() + static_cast<size_t>(m) * n_exp);
        active_zin_ptrs.push_back(z_in_.data() + static_cast<size_t>(m) * lat_dim);
    }

    const uint32_t n_active = static_cast<uint32_t>(active_row_ids.size());
    if (n_active == 0u) {
        if (out_metrics != nullptr) {
            *out_metrics = EpLayerMetrics{};
            out_metrics->moe_slot   = moe_slot;
            out_metrics->batch_rows = M;
            out_metrics->per_rank_hit_counts.assign(W, 0ull);
            out_metrics->per_rank_rows_dispatched.assign(W, 0ull);
            out_metrics->per_rank_shared_cols.assign(W, 0ull);
            out_metrics->per_rank_shared_weight_bytes.assign(W, 0ull);
        }
        return true;
    }

    // 1. Batched Router Gate + Latent `down_proj` on replicated trunk
    quantized_matmul_batch_exact(
        mp.gate, active_x_sc.data(), active_logits_ptrs.data(), n_active, e8p_table_, cops
    );
    quantized_matmul_batch_exact(
        mp.down_proj, active_x_sc.data(), active_zin_ptrs.data(), n_active, e8p_table_, cops
    );

    // Normalized Sigmoid Top-K selection (`routed_scale`)
    std::vector<float>    p_raw(n_exp, 0.0f);
    std::vector<uint32_t> order(n_exp, 0u);
    std::vector<uint64_t> rank_hits(W, 0ull);

    for (uint32_t m : active_row_ids) {
        const float* l_m  = router_logits_.data() + static_cast<size_t>(m) * n_exp;
        int32_t*     ids  = topk_ids_.data()      + static_cast<size_t>(m) * top_k;
        float*       wts  = topk_weights_.data()  + static_cast<size_t>(m) * top_k;

        for (uint32_t e = 0u; e < n_exp; ++e) {
            p_raw[e] = sigmoid_f32(l_m[e]);
            order[e] = e;
        }
        auto score_of = [&](uint32_t e) noexcept -> float {
            const float bias = (e < mp.router_biases.size()) ? mp.router_biases[e] : 0.0f;
            return p_raw[e] + bias;
        };
        std::partial_sort(
            order.begin(),
            order.begin() + static_cast<ptrdiff_t>(top_k),
            order.end(),
            [&](uint32_t a, uint32_t b) {
                const float sa = score_of(a);
                const float sb = score_of(b);
                if (sa != sb) return sa > sb;
                return a < b;
            }
        );

        float p_sum = 0.0f;
        for (uint32_t r = 0u; r < top_k; ++r) {
            p_sum += p_raw[order[r]];
        }
        const float norm_sc = cfg_.routed_scale / (p_sum + 1e-20f);
        for (uint32_t r = 0u; r < top_k; ++r) {
            const uint32_t eid = order[r];
            ids[r] = static_cast<int32_t>(eid);
            wts[r] = p_raw[eid] * norm_sc;
            const uint8_t owner = plan_.owner_of(moe_slot, eid);
            if (owner < W) {
                ++rank_hits[owner];
            }
        }
    }

    // 2. Build compact routing bitmap (`W` bits per row)
    LatentEpTransport::build_routing_bitmap(
        M, top_k, topk_ids_.data(), active_mask, moe_slot, plan_, W,
        packed_bitmap_, row_rank_masks_
    );

    const uint32_t tile_sz = (exp_hid >= 128u && (exp_hid % 128u) == 0u)
                           ? 128u
                           : ((exp_hid >= 64u && (exp_hid % 64u) == 0u) ? 64u : exp_hid);
    const uint32_t n_tiles = (exp_hid + tile_sz - 1u) / tile_sz;
    struct alignas(64) PaddedU32 { uint32_t value = 0u; };
    std::vector<PaddedU32> rank_host_misses(W);

    // 3. Disjoint per-rank worker callback (concurrent across all `W` ranks)
    auto worker_fn = [&](LatentEpTransport::RankDispatchView& view) {
        const uint32_t p  = view.rank;
        const uint32_t hp = view.hit_row_count;

        // 3a) Routed Experts owned by rank `p`
        if (hp > 0u) {
            // Group `(local_row_idx, slot_r)` by `expert_id` for slab locality while preserving
            // per-row canonical slot `r` addition order into `view.z_partial_out`.
            struct LocalPair {
                uint32_t local_row;
                uint32_t slot_r;
                float    weight;
            };
            std::vector<std::vector<LocalPair>> pairs_by_expert(n_exp);
            float* pair_outs = rank_exp_out_[p].data();
            std::fill_n(pair_outs, static_cast<size_t>(hp) * top_k * lat_dim, 0.0f);

            for (uint32_t li = 0u; li < hp; ++li) {
                const uint32_t global_r = view.hit_rows[li];
                const int32_t* ids_r = topk_ids_.data()     + static_cast<size_t>(global_r) * top_k;
                const float*   wts_r = topk_weights_.data() + static_cast<size_t>(global_r) * top_k;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t eid = ids_r[k];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < n_exp &&
                        plan_.owner_of(moe_slot, static_cast<uint32_t>(eid)) == p) {
                        pairs_by_expert[static_cast<uint32_t>(eid)].push_back(LocalPair{li, k, wts_r[k]});
                    }
                }
            }

            std::vector<const float*> exp_x_ptrs;
            std::vector<float*>       exp_h_ptrs;
            std::vector<const float*> exp_hc_ptrs;
            std::vector<float*>       exp_o_ptrs;
            std::vector<uint8_t>      tile_nz;
            std::vector<float>        z_fwht_tmp;

            for (uint32_t eid = 0u; eid < n_exp; ++eid) {
                const auto& plist = pairs_by_expert[eid];
                if (plist.empty()) continue;

                if (!plan_.is_vram_resident(moe_slot, eid)) {
                    ++rank_host_misses[p].value;
                }

                const QuantizedMatrix& w1 = mp.expert_w1[eid];
                const QuantizedMatrix& w2 = mp.expert_w2[eid];
                if (w1.empty() || w2.empty()) continue;

                const bool apply_w1_fwht = (eid < mp.expert_entries.size())
                                         ? mp.expert_entries[eid].w1_fwht128()
                                         : w1.fwht128;
                const bool apply_w2_fwht = (eid < mp.expert_entries.size())
                                         ? mp.expert_entries[eid].w2_fwht128()
                                         : w2.fwht128;

                const uint32_t B = static_cast<uint32_t>(plist.size());
                exp_x_ptrs.resize(B);
                exp_h_ptrs.resize(B);
                exp_hc_ptrs.resize(B);
                exp_o_ptrs.resize(B);
                tile_nz.assign(static_cast<size_t>(B) * n_tiles, 0u);

                if (apply_w1_fwht && lat_dim >= 128u && (lat_dim % 128u) == 0u) {
                    z_fwht_tmp.resize(static_cast<size_t>(B) * lat_dim);
                    for (uint32_t b = 0u; b < B; ++b) {
                        const float* z_src = view.z_in_packed_f32 + static_cast<size_t>(plist[b].local_row) * lat_dim;
                        float* z_dst = z_fwht_tmp.data() + static_cast<size_t>(b) * lat_dim;
                        std::copy_n(z_src, lat_dim, z_dst);
                        fwht128_blocks_inplace(z_dst, lat_dim);
                        exp_x_ptrs[b] = z_dst;
                    }
                } else {
                    for (uint32_t b = 0u; b < B; ++b) {
                        exp_x_ptrs[b] = view.z_in_packed_f32 + static_cast<size_t>(plist[b].local_row) * lat_dim;
                    }
                }

                for (uint32_t b = 0u; b < B; ++b) {
                    exp_h_ptrs[b]  = rank_exp_hidden_[p].data() + static_cast<size_t>(b) * exp_hid;
                    exp_hc_ptrs[b] = exp_h_ptrs[b];
                    const size_t po_idx = static_cast<size_t>(plist[b].local_row) * top_k + plist[b].slot_r;
                    exp_o_ptrs[b]  = pair_outs + po_idx * lat_dim;
                }

                // Batched `w1` across all rows hitting expert `eid` on rank `p`
                quantized_matmul_batch_exact(w1, exp_x_ptrs.data(), exp_h_ptrs.data(), B, e8p_table_, cops);

                for (uint32_t b = 0u; b < B; ++b) {
                    float* hm = exp_h_ptrs[b];
                    for (uint32_t h = 0u; h < exp_hid; ++h) {
                        hm[h] = clamped_relu2(hm[h], clamp);
                    }
                    uint8_t* tnz = tile_nz.data() + static_cast<size_t>(b) * n_tiles;
                    for (uint32_t t = 0u; t < n_tiles; ++t) {
                        const uint32_t k0 = t * tile_sz;
                        const uint32_t k1 = std::min(exp_hid, k0 + tile_sz);
                        bool nz = false;
                        for (uint32_t k = k0; k < k1; ++k) {
                            if (hm[k] != 0.0f) {
                                nz = true;
                                break;
                            }
                        }
                        tnz[t] = nz ? 1u : 0u;
                        if (nz && apply_w2_fwht && tile_sz == 128u) {
                            fwht128_blocks_inplace(hm + k0, 128u);
                        }
                    }
                }

                // Batched `w2` with zero-tile skip
                quantized_matmul_batch_skip_zero_tiles(
                    w2, exp_hc_ptrs.data(), exp_o_ptrs.data(), tile_nz.data(),
                    B, tile_sz, n_tiles, e8p_table_, cops
                );
            }

            // Accumulate partial `[hp, latent_dim]` in canonical ascending slot order `k`
            for (uint32_t li = 0u; li < hp; ++li) {
                const uint32_t global_r = view.hit_rows[li];
                const int32_t* ids_r = topk_ids_.data()     + static_cast<size_t>(global_r) * top_k;
                const float*   wts_r = topk_weights_.data() + static_cast<size_t>(global_r) * top_k;
                float*         zp    = view.z_partial_out   + static_cast<size_t>(li) * lat_dim;
                std::fill_n(zp, lat_dim, 0.0f);

                for (uint32_t k = 0u; k < top_k; ++k) {
                    const int32_t eid = ids_r[k];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < n_exp &&
                        plan_.owner_of(moe_slot, static_cast<uint32_t>(eid)) == p) {
                        const float gw = wts_r[k];
                        const size_t po_idx = static_cast<size_t>(li) * top_k + k;
                        const float* po = pair_outs + po_idx * lat_dim;
                        for (uint32_t d = 0u; d < lat_dim; ++d) {
                            zp[d] += gw * po[d];
                        }
                    }
                }
            }
        }

        // 3b) Sharded `SharedExpert` (`shared_hidden_dim / W` columns per rank!)
        const SharedExpertRankShard& sh_shard = layer_shards_[moe_slot].shared_by_rank[p];
        if (sh_shard.col_count > 0u && !sh_shard.w1_shard.empty() && !sh_shard.w2_shard.empty()) {
            std::vector<const float*> sh_x_ptrs(n_active);
            std::vector<float*>       sh_h_ptrs(n_active);
            std::vector<const float*> sh_hc_ptrs(n_active);
            std::vector<float*>       sh_u_ptrs(n_active);

            for (uint32_t idx = 0u; idx < n_active; ++idx) {
                const uint32_t m = active_row_ids[idx];
                sh_x_ptrs[idx]  = view.x_shared_f32 + static_cast<size_t>(m) * dim;
                sh_h_ptrs[idx]  = rank_sh_hidden_[p].data() + static_cast<size_t>(idx) * sh_shard.col_count;
                sh_hc_ptrs[idx] = sh_h_ptrs[idx];
                sh_u_ptrs[idx]  = view.u_shared_out + static_cast<size_t>(m) * dim;
            }

            quantized_matmul_batch_exact(
                sh_shard.w1_shard, sh_x_ptrs.data(), sh_h_ptrs.data(), n_active, e8p_table_, cops
            );
            for (uint32_t idx = 0u; idx < n_active; ++idx) {
                float* h_ptr = sh_h_ptrs[idx];
                for (uint32_t h = 0u; h < sh_shard.col_count; ++h) {
                    h_ptr[h] = clamped_relu2(h_ptr[h], clamp);
                }
            }
            quantized_matmul_batch_exact(
                sh_shard.w2_shard, sh_hc_ptrs.data(), sh_u_ptrs.data(), n_active, e8p_table_, cops
            );
        }
    };

    EpTransportStepStats tstats{};
    if (!transport_.dispatch_and_reduce(
            M,
            z_in_.data(),
            x_shared,
            active_mask,
            row_rank_masks_.data(),
            static_cast<uint32_t>(packed_bitmap_.size()),
            worker_fn,
            z_routed_.data(),
            u_shared_.data(),
            &tstats,
            err)) {
        return false;
    }

    // 4. Unit-gain `RMSNorm_1(z_routed)` + batched `up_proj` + combine `u_routed + u_shared`
    std::vector<const float*> active_znorm_ptrs(n_active);
    std::vector<float*>       active_urouted_ptrs(n_active);
    for (uint32_t idx = 0u; idx < n_active; ++idx) {
        const uint32_t m = active_row_ids[idx];
        rmsnorm_row(
            z_routed_.data() + static_cast<size_t>(m) * lat_dim,
            nullptr,
            z_norm_.data() + static_cast<size_t>(m) * lat_dim,
            lat_dim,
            eps
        );
        active_znorm_ptrs[idx]   = z_norm_.data()   + static_cast<size_t>(m) * lat_dim;
        active_urouted_ptrs[idx] = u_routed_.data() + static_cast<size_t>(m) * dim;
    }

    quantized_matmul_batch_exact(
        mp.up_proj, active_znorm_ptrs.data(), active_urouted_ptrs.data(), n_active, e8p_table_, cops
    );

    for (uint32_t m : active_row_ids) {
        const float* ur = u_routed_.data() + static_cast<size_t>(m) * dim;
        const float* us = u_shared_.data() + static_cast<size_t>(m) * dim;
        float*       ym = u_ffn            + static_cast<size_t>(m) * dim;
        for (uint32_t i = 0u; i < dim; ++i) {
            ym[i] = ur[i] + us[i];
        }
    }

    // 5. Update telemetry
    uint32_t total_host_misses = 0u;
    for (uint32_t p = 0u; p < W; ++p) {
        total_host_misses += rank_host_misses[p].value;
        telemetry_.per_rank_hit_counts[p] += rank_hits[p];
    }
    const uint64_t full_oneway = static_cast<uint64_t>(M) * dim * sizeof(float) * W;
    const uint64_t full_bidir  = 2ull * full_oneway;

    ++telemetry_.total_layer_calls;
    telemetry_.bytes_transferred_latent               += tstats.bytes_transferred_latent;
    telemetry_.bytes_transferred_shared               += tstats.bytes_transferred_shared;
    telemetry_.full_dim_fp32_oneway_bytes             += full_oneway;
    telemetry_.full_dim_fp32_bidir_bytes              += full_bidir;
    telemetry_.total_skipped_rank_row_transmissions   += tstats.skipped_rank_row_transmissions;
    telemetry_.total_host_miss_dispatches             += total_host_misses;
    if (telemetry_.bytes_transferred_latent > 0ull) {
        telemetry_.compression_ratio_vs_full_dim =
            static_cast<double>(telemetry_.full_dim_fp32_bidir_bytes) /
            static_cast<double>(telemetry_.bytes_transferred_latent);
    } else {
        telemetry_.compression_ratio_vs_full_dim = 1.0;
    }

    if (out_metrics != nullptr) {
        EpLayerMetrics lm{};
        lm.moe_slot                       = moe_slot;
        lm.batch_rows                     = M;
        lm.active_rows                    = n_active;
        lm.bytes_transferred_latent       = tstats.bytes_transferred_latent;
        lm.bytes_transferred_scatter      = tstats.bytes_transferred_scatter;
        lm.bytes_transferred_gather       = tstats.bytes_transferred_gather;
        lm.bytes_transferred_bitmap       = tstats.bytes_transferred_bitmap;
        lm.bytes_transferred_shared       = tstats.bytes_transferred_shared;
        lm.full_dim_fp32_oneway_bytes     = full_oneway;
        lm.full_dim_fp32_bidir_bytes      = full_bidir;
        lm.compression_ratio_vs_full_dim  = (tstats.bytes_transferred_latent > 0ull)
            ? (static_cast<double>(full_bidir) / static_cast<double>(tstats.bytes_transferred_latent))
            : 1.0;
        lm.latent_to_full_oneway_ratio    = (full_oneway > 0ull)
            ? (static_cast<double>(tstats.bytes_transferred_latent) / static_cast<double>(full_oneway))
            : 0.0;
        lm.skipped_rank_row_transmissions = tstats.skipped_rank_row_transmissions;
        lm.host_miss_dispatches           = total_host_misses;
        lm.per_rank_hit_counts            = std::move(rank_hits);
        lm.per_rank_rows_dispatched       = std::move(tstats.per_rank_rows_dispatched);
        lm.per_rank_shared_cols.resize(W);
        lm.per_rank_shared_weight_bytes.resize(W);
        for (uint32_t p = 0u; p < W; ++p) {
            lm.per_rank_shared_cols[p]         = layer_shards_[moe_slot].shared_by_rank[p].col_count;
            lm.per_rank_shared_weight_bytes[p] = layer_shards_[moe_slot].shared_by_rank[p].shard_bytes;
        }
        *out_metrics = std::move(lm);
    }

    return true;
}

bool EpShortcutMoEExecutor::forward_all_moe_layers(
    const float*                 x_sc_init,
    const float*                 x_shared_init,
    float*                       u_ffn_out,
    uint32_t                     M,
    const uint8_t*               active_mask,
    std::vector<EpLayerMetrics>* out_per_layer_metrics,
    std::string*                 err
) {
    if (!initialized_) {
        if (err) *err = "EpShortcutMoEExecutor is not initialized";
        return false;
    }
    if (M == 0u || M > transport_.options().max_rows) {
        if (err) *err = "M out of valid [1 .. max_rows] range";
        return false;
    }
    if (x_sc_init == nullptr || x_shared_init == nullptr || u_ffn_out == nullptr) {
        if (err) *err = "Null buffer in forward_all_moe_layers";
        return false;
    }

    const uint32_t dim = cfg_.dim;
    const size_t total_elems = static_cast<size_t>(M) * dim;
    std::vector<float> cur_sc(x_sc_init, x_sc_init + total_elems);
    std::vector<float> cur_sh(x_shared_init, x_shared_init + total_elems);
    std::vector<float> layer_u(total_elems, 0.0f);
    std::vector<float> mixed(dim, 0.0f);

    if (out_per_layer_metrics != nullptr) {
        out_per_layer_metrics->clear();
        out_per_layer_metrics->reserve(cfg_.n_moe_layers);
    }

    for (uint32_t m_slot = 0u; m_slot < cfg_.n_moe_layers; ++m_slot) {
        EpLayerMetrics lm{};
        if (!forward_layer(
                m_slot, cur_sc.data(), cur_sh.data(), layer_u.data(),
                M, active_mask, out_per_layer_metrics ? &lm : nullptr, err)) {
            return false;
        }
        if (out_per_layer_metrics != nullptr) {
            out_per_layer_metrics->push_back(std::move(lm));
        }

        if (m_slot + 1u < cfg_.n_moe_layers) {
            for (uint32_t r = 0u; r < M; ++r) {
                if (active_mask != nullptr && active_mask[r] == 0u) continue;
                const size_t off = static_cast<size_t>(r) * dim;
                for (uint32_t i = 0u; i < dim; ++i) {
                    mixed[i] = cur_sc[off + i] + 0.1f * layer_u[off + i];
                }
                rmsnorm_row(mixed.data(), nullptr, cur_sc.data() + off, dim, cfg_.rms_eps);
                for (uint32_t i = 0u; i < dim; ++i) {
                    mixed[i] = cur_sh[off + i] + 0.1f * layer_u[off + i];
                }
                rmsnorm_row(mixed.data(), nullptr, cur_sh.data() + off, dim, cfg_.rms_eps);
            }
        }
    }

    std::copy(layer_u.begin(), layer_u.end(), u_ffn_out);
    return true;
}

} // namespace strata::nemochonk
