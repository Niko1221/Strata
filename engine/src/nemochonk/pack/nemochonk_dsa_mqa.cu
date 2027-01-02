// =============================================================================
// engine/src/nemochonk/nemochonk_dsa_mqa.cu
//
// Zero-RoPE (`nope = true`) 16:1 Sparse-MQA over Shared 512-Wide Latent
// (`[K_256 | V_256]`) + PDL-Fronted Top-2048 DSA Lightning Indexer:
//   - 64-row chunked online softmax + attention sink merge (`mqa_latent512_chunk64_attend`)
//   - FP8_E4M3 (5.0 KiB/tok), K8V4_Paged (clamped finite half scales), BF16_Exact
//   - Host-ring gather for 1M context
//   - 16-token FP8 min/max bounding envelope pruning (bypassed when kv_len <= dsa_topk)
//   - 8x8 tree causal mask & ragged C1..C8 batch slot KV tables
//   - Split-D accumulation past 32,768 cells
// =============================================================================

#if __has_include("strata/nemochonk/nemochonk_kernels.hpp")
#include "strata/nemochonk/nemochonk_kernels.hpp"
#else
#include "../../include/strata/nemochonk/nemochonk_kernels.hpp"
#endif

#include "nemochonk_cuda_stage.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// Real GPU Device Kernels (PDL + RDNA3/4 Nontemporal Cache Bypass)
// -----------------------------------------------------------------------------
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
namespace dev {

__global__ void dsa_indexer_block_ub_kernel(
    const float*   __restrict__ q_idx,
    const float*   __restrict__ w_idx,
    const uint8_t* __restrict__ ik_env_minmax,
    float*         __restrict__ out_ub,
    uint32_t num_blocks,
    uint32_t idx_heads,
    uint32_t idx_dim
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;

    // Prefetch pointers BEFORE `pdl_wait_primary()`
    const uint8_t* __restrict__ env_min = ik_env_minmax + static_cast<size_t>(b) * 2u * idx_dim;
    const uint8_t* __restrict__ env_max = env_min + idx_dim;
    gpu::pdl_wait_primary();

    float ub = 0.0f;
    for (uint32_t h = 0u; h < idx_heads; ++h) {
        const float* __restrict__ qh = q_idx + h * idx_dim;
        const float wh = w_idx[h];
        float dot_b = 0.0f;
        for (uint32_t d = 0u; d < idx_dim; ++d) {
            const uint8_t raw_mn = arch::nt_load(env_min + d);
            const uint8_t raw_mx = arch::nt_load(env_max + d);
            const float mn = fp8_e4m3_to_fp32(raw_mn);
            const float mx = fp8_e4m3_to_fp32(raw_mx);
            dot_b += (wh >= 0.0f) ? fmaxf(qh[d] * mn, qh[d] * mx)
                                  : fminf(qh[d] * mn, qh[d] * mx);
        }
        ub += wh * fmaxf(0.0f, dot_b);
    }
    out_ub[b] = ub;
    gpu::pdl_trigger_dependents();
}

} // namespace dev
#endif

namespace {

inline void allocate_kv_page_storage(
    DsaKvPage&    page,
    KvCacheFormat fmt,
    uint32_t      head_dim,
    uint32_t      idx_dim,
    bool          in_host_ring
) {
    page.in_host_ring = in_host_ring;
    page.used_tokens  = 0u;
    page.ik_fp8.assign(static_cast<size_t>(kDsaKvPageTokens) * idx_dim, 0u);
    page.ik_env_min.assign(idx_dim, 0u);
    page.ik_env_max.assign(idx_dim, 0u);

    switch (fmt) {
        case KvCacheFormat::FP8_E4M3:
            page.k_fp8.assign(static_cast<size_t>(kDsaKvPageTokens) * head_dim, 0u);
            page.v_fp8.assign(static_cast<size_t>(kDsaKvPageTokens) * head_dim, 0u);
            break;
        case KvCacheFormat::K8V4_Paged: {
            const uint32_t n_groups = std::max(1u, head_dim / 32u);
            page.k_i8.assign(static_cast<size_t>(kDsaKvPageTokens) * head_dim, 0);
            page.v_i4.assign(static_cast<size_t>(kDsaKvPageTokens) * (head_dim / 2u), 0u);
            page.k_scales_f16.assign(static_cast<size_t>(kDsaKvPageTokens) * n_groups, 0u);
            page.v_scales_f16.assign(static_cast<size_t>(kDsaKvPageTokens) * n_groups, 0u);
            break;
        }
        case KvCacheFormat::BF16_Exact:
            page.k_bf16.assign(static_cast<size_t>(kDsaKvPageTokens) * head_dim, 0u);
            page.v_bf16.assign(static_cast<size_t>(kDsaKvPageTokens) * head_dim, 0u);
            break;
    }
}

// Host-ring / local-page transparent KV gather to FP32
inline void gather_kv_row_to_f32(
    const DsaKvCache& cache,
    uint32_t          abs_pos,
    float*            out_k,
    float*            out_v
) noexcept {
    const uint32_t p_idx = abs_pos / kDsaKvPageTokens;
    const uint32_t t_idx = abs_pos % kDsaKvPageTokens;
    const DsaKvPage& page = cache.pages[p_idx];
    const uint32_t hd = cache.head_dim;

    switch (cache.format) {
        case KvCacheFormat::FP8_E4M3: {
            const uint8_t* kp = page.k_fp8.data() + static_cast<size_t>(t_idx) * hd;
            const uint8_t* vp = page.v_fp8.data() + static_cast<size_t>(t_idx) * hd;
            for (uint32_t d = 0u; d < hd; ++d) {
                out_k[d] = fp8_e4m3_to_fp32(kp[d]);
                out_v[d] = fp8_e4m3_to_fp32(vp[d]);
            }
            break;
        }
        case KvCacheFormat::K8V4_Paged: {
            const uint32_t g_size   = std::min(32u, hd);
            const uint32_t n_groups = std::max(1u, hd / g_size);
            const int8_t*   kp = page.k_i8.data() + static_cast<size_t>(t_idx) * hd;
            const uint8_t*  vp = page.v_i4.data() + static_cast<size_t>(t_idx) * (hd / 2u);
            const uint16_t* ks = page.k_scales_f16.data() + static_cast<size_t>(t_idx) * n_groups;
            const uint16_t* vs = page.v_scales_f16.data() + static_cast<size_t>(t_idx) * n_groups;
            for (uint32_t g = 0u; g < n_groups; ++g) {
                float k_sc = fp16_to_fp32(ks[g]);
                float v_sc = fp16_to_fp32(vs[g]);
                if (!std::isfinite(k_sc)) k_sc = 0.0f;
                if (!std::isfinite(v_sc)) v_sc = 0.0f;
                const uint32_t d0 = g * g_size;
                for (uint32_t j = 0u; j < g_size; ++j) {
                    const uint32_t d = d0 + j;
                    out_k[d] = static_cast<float>(kp[d]) * k_sc;
                    const uint8_t byte_v = vp[d >> 1];
                    const uint8_t nib = (d & 1u) ? ((byte_v >> 4) & 0x0Fu) : (byte_v & 0x0Fu);
                    out_v[d] = (static_cast<float>(nib) - 7.5f) * v_sc;
                }
            }
            break;
        }
        case KvCacheFormat::BF16_Exact: {
            const uint16_t* kp = page.k_bf16.data() + static_cast<size_t>(t_idx) * hd;
            const uint16_t* vp = page.v_bf16.data() + static_cast<size_t>(t_idx) * hd;
            for (uint32_t d = 0u; d < hd; ++d) {
                out_k[d] = bf16_to_fp32(kp[d]);
                out_v[d] = bf16_to_fp32(vp[d]);
            }
            break;
        }
    }
}

inline bool is_kv_pos_visible(
    uint32_t       s,
    const uint8_t* causal_mask_8x8,
    uint32_t       node_u,
    uint32_t       prefix_len
) noexcept {
    if (causal_mask_8x8 == nullptr || s < prefix_len) {
        return true;
    }
    const uint32_t a = s - prefix_len;
    if (a >= kMaxSpecTreeNodes || node_u >= kMaxSpecTreeNodes) return false;
    return causal_mask_8x8[node_u * kMaxSpecTreeNodes + a] != 0u;
}

} // namespace

// -----------------------------------------------------------------------------
// Exported DSA + Sparse-MQA Functions
// -----------------------------------------------------------------------------
void dsa_append_kv_token(
    DsaKvCache&  cache,
    const float* k_f32,
    const float* v_f32,
    const float* ik_f32
) noexcept {
    const uint32_t hd = cache.head_dim;
    const uint32_t id = cache.idx_dim;
    const uint32_t p_idx = cache.len / kDsaKvPageTokens;
    const uint32_t t_idx = cache.len % kDsaKvPageTokens;

    if (p_idx >= cache.pages.size()) {
        cache.pages.emplace_back();
        const bool spill_to_host_ring = (cache.vram_page_budget > 0u) && (p_idx >= cache.vram_page_budget);
        allocate_kv_page_storage(cache.pages.back(), cache.format, hd, id, spill_to_host_ring);
    }

    DsaKvPage& page = cache.pages[p_idx];
    page.used_tokens = std::max(page.used_tokens, t_idx + 1u);

    // 1) Store `IK` in FP8 E4M3 and maintain 16-token FP8 min/max bounding envelope
    uint8_t* ik_dst = page.ik_fp8.data() + static_cast<size_t>(t_idx) * id;
    for (uint32_t d = 0u; d < id; ++d) {
        const uint8_t q_ik = fp32_to_fp8_e4m3(ik_f32[d]);
        ik_dst[d] = q_ik;
        if (t_idx == 0u) {
            page.ik_env_min[d] = q_ik;
            page.ik_env_max[d] = q_ik;
        } else {
            const float v_cur = fp8_e4m3_to_fp32(q_ik);
            const float v_min = fp8_e4m3_to_fp32(page.ik_env_min[d]);
            const float v_max = fp8_e4m3_to_fp32(page.ik_env_max[d]);
            if (v_cur < v_min) page.ik_env_min[d] = q_ik;
            if (v_cur > v_max) page.ik_env_max[d] = q_ik;
        }
    }

    // 2) Store `K` and `V` according to active `KvCacheFormat`
    switch (cache.format) {
        case KvCacheFormat::FP8_E4M3: {
            uint8_t* kd = page.k_fp8.data() + static_cast<size_t>(t_idx) * hd;
            uint8_t* vd = page.v_fp8.data() + static_cast<size_t>(t_idx) * hd;
            for (uint32_t d = 0u; d < hd; ++d) {
                kd[d] = fp32_to_fp8_e4m3(k_f32[d]);
                vd[d] = fp32_to_fp8_e4m3(v_f32[d]);
            }
            break;
        }
        case KvCacheFormat::K8V4_Paged: {
            // Clamp INT8 & 4-bit group scales strictly to finite FP16 range (`<= 65504.0f`)
            // so extreme outliers NEVER produce Inf/NaN and poison attention softmax!
            constexpr float kMaxF16Finite = 65504.0f;
            const uint32_t g_size   = std::min(32u, hd);
            const uint32_t n_groups = std::max(1u, hd / g_size);

            int8_t*   kd = page.k_i8.data() + static_cast<size_t>(t_idx) * hd;
            uint8_t*  vd = page.v_i4.data() + static_cast<size_t>(t_idx) * (hd / 2u);
            uint16_t* ks = page.k_scales_f16.data() + static_cast<size_t>(t_idx) * n_groups;
            uint16_t* vs = page.v_scales_f16.data() + static_cast<size_t>(t_idx) * n_groups;

            for (uint32_t g = 0u; g < n_groups; ++g) {
                const uint32_t d0 = g * g_size;
                float k_amax = 0.0f;
                float v_amax = 0.0f;
                for (uint32_t j = 0u; j < g_size; ++j) {
                    const float kv = std::isfinite(k_f32[d0 + j]) ? std::fabs(k_f32[d0 + j]) : kMaxF16Finite;
                    const float vv = std::isfinite(v_f32[d0 + j]) ? std::fabs(v_f32[d0 + j]) : kMaxF16Finite;
                    k_amax = std::max(k_amax, kv);
                    v_amax = std::max(v_amax, vv);
                }
                const float k_sc_raw = std::min(k_amax / 127.0f, kMaxF16Finite);
                const float v_sc_raw = std::min(v_amax / 7.5f, kMaxF16Finite);
                const uint16_t k_sc16 = fp32_to_fp16(k_sc_raw);
                const uint16_t v_sc16 = fp32_to_fp16(v_sc_raw);
                ks[g] = k_sc16;
                vs[g] = v_sc16;

                const float k_sc = fp16_to_fp32(k_sc16);
                const float v_sc = fp16_to_fp32(v_sc16);
                const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
                const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

                for (uint32_t j = 0u; j < g_size; ++j) {
                    const uint32_t d = d0 + j;
                    const float kf = std::isfinite(k_f32[d]) ? k_f32[d] : (k_f32[d] > 0.0f ? kMaxF16Finite : -kMaxF16Finite);
                    const float vf = std::isfinite(v_f32[d]) ? v_f32[d] : (v_f32[d] > 0.0f ? kMaxF16Finite : -kMaxF16Finite);

                    int kq = static_cast<int>(std::lround(kf * k_inv));
                    kq = std::clamp(kq, -127, 127);
                    kd[d] = static_cast<int8_t>(kq);

                    int vq = static_cast<int>(std::lround(vf * v_inv + 7.5f));
                    vq = std::clamp(vq, 0, 15);
                    if ((d & 1u) == 0u) {
                        vd[d >> 1] = static_cast<uint8_t>(vq & 0x0F);
                    } else {
                        vd[d >> 1] = static_cast<uint8_t>((vd[d >> 1] & 0x0Fu) | ((vq & 0x0F) << 4));
                    }
                }
            }
            break;
        }
        case KvCacheFormat::BF16_Exact: {
            uint16_t* kd = page.k_bf16.data() + static_cast<size_t>(t_idx) * hd;
            uint16_t* vd = page.v_bf16.data() + static_cast<size_t>(t_idx) * hd;
            for (uint32_t d = 0u; d < hd; ++d) {
                kd[d] = fp32_to_bf16(k_f32[d]);
                vd[d] = fp32_to_bf16(v_f32[d]);
            }
            break;
        }
    }

    ++cache.len;
}

void dsa_lightning_select_topk(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const DsaLayerParams& params,
    const float*          x_mix,
    DsaKvCache* const*    row_caches,
    const uint32_t*       row_kv_lens,
    int32_t*              out_indices,
    uint32_t*             out_counts,
    DsaWorkspace&         ws,
    uint32_t              M,
    const uint8_t*        active_mask,
    const uint8_t*        causal_mask_8x8,
    const uint32_t*       tree_node_ids,
    const uint32_t*       tree_prefix_len,
    const uint8_t*        e8p_table,
    const CodecOps*       codec_ops
) {
    ws.ensure(M, cfg);
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
    const auto native_st = stream.native_handle();
#endif
    stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim       = cfg.dim;
        const uint32_t idx_heads = cfg.dsa_idx_heads;
        const uint32_t idx_dim   = cfg.dsa_idx_dim;
        const uint32_t topk      = cfg.dsa_topk;
        const float    w_scale   = 1.0f / std::sqrt(static_cast<float>(idx_heads * idx_dim));

        std::vector<float> x_norm(dim, 0.0f);
        struct BlockUb {
            uint32_t blk;
            float    ub;
        };
        struct HeapEntry {
            float    score;
            uint32_t pos;
            bool operator>(const HeapEntry& o) const noexcept {
                // Min-heap puts WORST candidate (lowest score, or larger pos on tie) on top
                if (score != o.score) return score > o.score;
                return pos < o.pos;
            }
        };

        for (uint32_t m = 0u; m < M; ++m) {
            int32_t* idx_dst = out_indices + static_cast<size_t>(m) * topk;
            if ((active_mask != nullptr && active_mask[m] == 0u) || row_caches[m] == nullptr) {
                out_counts[m] = 0u;
                continue;
            }

            const DsaKvCache& cache  = *row_caches[m];
            const uint32_t    kv_len = std::min(row_kv_lens[m], cache.len);
            const uint32_t    node_u = (tree_node_ids != nullptr) ? tree_node_ids[m] : 0u;
            const uint32_t    p_len  = (tree_prefix_len != nullptr) ? tree_prefix_len[m] : kv_len;

            // Completely bypass indexer projections & scoring when kv_len <= dsa_topk
            if (kv_len <= topk) {
                uint32_t cnt = 0u;
                for (uint32_t s = 0u; s < kv_len; ++s) {
                    if (is_kv_pos_visible(s, causal_mask_8x8, node_u, p_len)) {
                        idx_dst[cnt++] = static_cast<int32_t>(s);
                    }
                }
                out_counts[m] = cnt;
                continue;
            }

            const float* xm = x_mix + static_cast<size_t>(m) * dim;
            const float* qnw = params.idx_q_norm_w.empty() ? nullptr : params.idx_q_norm_w.data();
            const float* qnb = params.idx_q_norm_b.empty() ? nullptr : params.idx_q_norm_b.data();
            layernorm_row(xm, qnw, qnb, x_norm.data(), dim, 1e-6f);

            float* q_idx_m = ws.q_idx.data() + static_cast<size_t>(m) * idx_heads * idx_dim;
            float* w_idx_m = ws.w_idx.data() + static_cast<size_t>(m) * idx_heads;
            for (uint32_t r = 0u; r < idx_heads * idx_dim; ++r) {
                q_idx_m[r] = quantized_dot_row(params.idx_wq_b, r, x_norm.data(), e8p_table, codec_ops);
            }
            for (uint32_t h = 0u; h < idx_heads; ++h) {
                w_idx_m[h] = quantized_dot_row(params.idx_w_proj, h, xm, e8p_table, codec_ops) * w_scale;
            }

            const uint32_t num_blocks = (kv_len + kDsaKvPageTokens - 1u) / kDsaKvPageTokens;
            const bool     split_d    = (kv_len > kDsaSplitDThreshold);
            const uint32_t half_d     = idx_dim / 2u;

            // 16-token FP8 min/max bounding envelope upper bound per block
            std::vector<BlockUb> block_ubs;
            block_ubs.reserve(num_blocks);
            bool ubs_on_device = false;
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
            // Real device envelope upper bounds (`dsa_indexer_block_ub_kernel`, one thread
            // per 16-token block). The kernel accumulates all of `idx_dim` in one pass; the
            // host split-D path (kv_len > 32,768) differs only in fp32 summation order,
            // and the bound is used solely for pruning (with a 1e-4 slack).
            {
                std::vector<uint8_t> env(static_cast<size_t>(num_blocks) * 2u * idx_dim);
                for (uint32_t b = 0u; b < num_blocks; ++b) {
                    const DsaKvPage& pg = cache.pages[b];
                    std::memcpy(env.data() + static_cast<size_t>(b) * 2u * idx_dim, pg.ik_env_min.data(), idx_dim);
                    std::memcpy(env.data() + (static_cast<size_t>(b) * 2u + 1u) * idx_dim, pg.ik_env_max.data(), idx_dim);
                }
                std::vector<float> ub_dev(num_blocks, 0.0f);
                devstage::Stager sg(native_st);
                const float*   d_q   = sg.in(q_idx_m, static_cast<size_t>(idx_heads) * idx_dim);
                const float*   d_w   = sg.in(w_idx_m, idx_heads);
                const uint8_t* d_env = sg.in(env.data(), env.size());
                float*         d_ub  = sg.out(ub_dev.data(), ub_dev.size());
                if (sg.ok()) {
                    dev::dsa_indexer_block_ub_kernel<<<(num_blocks + 127u) / 128u, 128u, 0, native_st>>>(
                        d_q, d_w, d_env, d_ub, num_blocks, idx_heads, idx_dim);
                }
                ubs_on_device = sg.finish("dsa_indexer_block_ub_kernel");
                gpu::note_device_launch(ubs_on_device);
                if (ubs_on_device) {
                    for (uint32_t b = 0u; b < num_blocks; ++b) block_ubs.push_back(BlockUb{b, ub_dev[b]});
                }
            }
#endif
            for (uint32_t b = 0u; b < num_blocks && !ubs_on_device; ++b) {
                const DsaKvPage& pg = cache.pages[b];
                float ub = 0.0f;
                for (uint32_t h = 0u; h < idx_heads; ++h) {
                    const float* qh = q_idx_m + h * idx_dim;
                    const float  wh = w_idx_m[h];
                    float dot_b = 0.0f;
                    if (wh >= 0.0f) {
                        if (split_d) {
                            float d0 = 0.0f, d1 = 0.0f;
                            for (uint32_t d = 0u; d < half_d; ++d) {
                                const float mn = fp8_e4m3_to_fp32(pg.ik_env_min[d]);
                                const float mx = fp8_e4m3_to_fp32(pg.ik_env_max[d]);
                                d0 += std::max(qh[d] * mn, qh[d] * mx);
                            }
                            for (uint32_t d = half_d; d < idx_dim; ++d) {
                                const float mn = fp8_e4m3_to_fp32(pg.ik_env_min[d]);
                                const float mx = fp8_e4m3_to_fp32(pg.ik_env_max[d]);
                                d1 += std::max(qh[d] * mn, qh[d] * mx);
                            }
                            dot_b = d0 + d1;
                        } else {
                            for (uint32_t d = 0u; d < idx_dim; ++d) {
                                const float mn = fp8_e4m3_to_fp32(pg.ik_env_min[d]);
                                const float mx = fp8_e4m3_to_fp32(pg.ik_env_max[d]);
                                dot_b += std::max(qh[d] * mn, qh[d] * mx);
                            }
                        }
                    } else {
                        for (uint32_t d = 0u; d < idx_dim; ++d) {
                            const float mn = fp8_e4m3_to_fp32(pg.ik_env_min[d]);
                            const float mx = fp8_e4m3_to_fp32(pg.ik_env_max[d]);
                            dot_b += std::min(qh[d] * mn, qh[d] * mx);
                        }
                    }
                    ub += wh * std::max(0.0f, dot_b);
                }
                block_ubs.push_back(BlockUb{b, ub});
            }

            std::sort(block_ubs.begin(), block_ubs.end(), [](const BlockUb& a, const BlockUb& b) {
                if (a.ub != b.ub) return a.ub > b.ub;
                return a.blk < b.blk;
            });

            std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> top_heap;
            for (const BlockUb& bu : block_ubs) {
                // Prune dominated blocks whose exact UB cannot beat current K-th score
                if (top_heap.size() >= topk && (bu.ub + 1e-4f) < top_heap.top().score) {
                    break;
                }
                const DsaKvPage& pg = cache.pages[bu.blk];
                const uint32_t s_base = bu.blk * kDsaKvPageTokens;
                const uint32_t s_end  = std::min(kv_len, s_base + kDsaKvPageTokens);

                for (uint32_t s = s_base; s < s_end; ++s) {
                    if (!is_kv_pos_visible(s, causal_mask_8x8, node_u, p_len)) continue;
                    const uint8_t* ik_s = pg.ik_fp8.data() + static_cast<size_t>(s - s_base) * idx_dim;
                    float score = 0.0f;
                    for (uint32_t h = 0u; h < idx_heads; ++h) {
                        const float* qh = q_idx_m + h * idx_dim;
                        float dot_s = 0.0f;
                        if (split_d) {
                            float d0 = 0.0f, d1 = 0.0f;
                            for (uint32_t d = 0u; d < half_d; ++d) d0 += qh[d] * fp8_e4m3_to_fp32(ik_s[d]);
                            for (uint32_t d = half_d; d < idx_dim; ++d) d1 += qh[d] * fp8_e4m3_to_fp32(ik_s[d]);
                            dot_s = d0 + d1;
                        } else {
                            for (uint32_t d = 0u; d < idx_dim; ++d) dot_s += qh[d] * fp8_e4m3_to_fp32(ik_s[d]);
                        }
                        score += w_idx_m[h] * std::max(0.0f, dot_s);
                    }
                    if (top_heap.size() < topk) {
                        top_heap.push(HeapEntry{score, s});
                    } else if (score > top_heap.top().score ||
                               (score == top_heap.top().score && s < top_heap.top().pos)) {
                        top_heap.pop();
                        top_heap.push(HeapEntry{score, s});
                    }
                }
            }

            const uint32_t cnt = static_cast<uint32_t>(top_heap.size());
            out_counts[m] = cnt;
            for (uint32_t i = 0u; i < cnt; ++i) {
                idx_dst[i] = static_cast<int32_t>(top_heap.top().pos);
                top_heap.pop();
            }
            std::sort(idx_dst, idx_dst + cnt);
        }
    });
}

void mqa_latent512_chunk64_attend(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const DsaLayerParams& params,
    const float*          q_all,
    DsaKvCache* const*    row_caches,
    const uint32_t*       row_kv_lens,
    const int32_t*        topk_indices,
    const uint32_t*       topk_counts,
    float*                attn_out,
    uint32_t              M,
    const uint8_t*        active_mask,
    const uint8_t*        causal_mask_8x8,
    const uint32_t*       tree_node_ids,
    const uint32_t*       tree_prefix_len
) {
    stream.enqueue([=, &cfg, &params]() {
        const uint32_t q_heads  = cfg.dsa_q_heads;
        const uint32_t head_dim = cfg.dsa_head_dim;
        const uint32_t topk_cap = cfg.dsa_topk;
        const float    scale    = 1.0f / std::sqrt(static_cast<float>(head_dim));
        constexpr uint32_t kChunkRows = 64u;

        std::vector<float> k_buf(head_dim, 0.0f);
        std::vector<float> v_buf(head_dim, 0.0f);
        std::vector<float> k_chunk(kChunkRows * head_dim, 0.0f);
        std::vector<float> v_chunk(kChunkRows * head_dim, 0.0f);
        std::vector<float> scores(kChunkRows, 0.0f);
        std::vector<float> weights(kChunkRows, 0.0f);
        std::vector<float> o_chunk(head_dim, 0.0f);
        std::vector<int32_t> sel_local;

        for (uint32_t m = 0u; m < M; ++m) {
            float* out_m = attn_out + static_cast<size_t>(m) * q_heads * head_dim;
            if ((active_mask != nullptr && active_mask[m] == 0u) || row_caches[m] == nullptr) {
                std::fill_n(out_m, static_cast<size_t>(q_heads) * head_dim, 0.0f);
                continue;
            }

            const DsaKvCache& cache  = *row_caches[m];
            const uint32_t    kv_len = std::min(row_kv_lens[m], cache.len);
            const uint32_t    node_u = (tree_node_ids != nullptr) ? tree_node_ids[m] : 0u;
            const uint32_t    p_len  = (tree_prefix_len != nullptr) ? tree_prefix_len[m] : kv_len;

            const int32_t* sel_ptr = nullptr;
            uint32_t       n_sel   = 0u;
            if (kv_len <= topk_cap) {
                sel_local.clear();
                for (uint32_t s = 0u; s < kv_len; ++s) {
                    if (is_kv_pos_visible(s, causal_mask_8x8, node_u, p_len)) {
                        sel_local.push_back(static_cast<int32_t>(s));
                    }
                }
                sel_ptr = sel_local.data();
                n_sel   = static_cast<uint32_t>(sel_local.size());
            } else {
                sel_ptr = topk_indices + static_cast<size_t>(m) * topk_cap;
                n_sel   = topk_counts[m];
            }

            if (n_sel == 0u) {
                std::fill_n(out_m, static_cast<size_t>(q_heads) * head_dim, 0.0f);
                continue;
            }

            const bool split_d = (kv_len > kDsaSplitDThreshold);
            const uint32_t half_d = head_dim / 2u;

            std::vector<float> m_acc(q_heads, -std::numeric_limits<float>::infinity());
            std::vector<float> l_acc(q_heads, 0.0f);
            std::vector<float> o_acc(static_cast<size_t>(q_heads) * head_dim, 0.0f);

            for (uint32_t c0 = 0u; c0 < n_sel; c0 += kChunkRows) {
                const uint32_t clen = std::min(kChunkRows, n_sel - c0);
                // Gather 64-row KV latent tile (seamlessly handling host-ring pages up to 1M context)
                for (uint32_t j = 0u; j < clen; ++j) {
                    const uint32_t pos = static_cast<uint32_t>(sel_ptr[c0 + j]);
                    gather_kv_row_to_f32(cache, pos, k_buf.data(), v_buf.data());
                    std::copy_n(k_buf.data(), head_dim, k_chunk.data() + static_cast<size_t>(j) * head_dim);
                    std::copy_n(v_buf.data(), head_dim, v_chunk.data() + static_cast<size_t>(j) * head_dim);
                }

                for (uint32_t qh = 0u; qh < q_heads; ++qh) {
                    const float* q_ptr = q_all + (static_cast<size_t>(m) * q_heads + qh) * head_dim;
                    float m_chunk = -std::numeric_limits<float>::infinity();

                    for (uint32_t j = 0u; j < clen; ++j) {
                        const float* kj = k_chunk.data() + static_cast<size_t>(j) * head_dim;
                        float dot_qk = 0.0f;
                        if (split_d) {
                            float d0 = 0.0f, d1 = 0.0f;
                            for (uint32_t d = 0u; d < half_d; ++d) d0 += q_ptr[d] * kj[d];
                            for (uint32_t d = half_d; d < head_dim; ++d) d1 += q_ptr[d] * kj[d];
                            dot_qk = d0 + d1;
                        } else {
                            for (uint32_t d = 0u; d < head_dim; ++d) dot_qk += q_ptr[d] * kj[d];
                        }
                        const float sc = dot_qk * scale;
                        scores[j] = sc;
                        if (sc > m_chunk) m_chunk = sc;
                    }

                    float l_chunk = 0.0f;
                    for (uint32_t j = 0u; j < clen; ++j) {
                        const float w = std::exp(scores[j] - m_chunk);
                        weights[j] = w;
                        l_chunk += w;
                    }

                    std::fill_n(o_chunk.data(), head_dim, 0.0f);
                    for (uint32_t j = 0u; j < clen; ++j) {
                        const float w = weights[j];
                        const float* vj = v_chunk.data() + static_cast<size_t>(j) * head_dim;
                        for (uint32_t d = 0u; d < head_dim; ++d) {
                            o_chunk[d] += w * vj[d];
                        }
                    }

                    // Online softmax merge across 64-row chunks
                    const float m_old = m_acc[qh];
                    const float m_new = std::max(m_old, m_chunk);
                    const float alpha = std::isfinite(m_old) ? std::exp(m_old - m_new) : 0.0f;
                    const float beta  = std::exp(m_chunk - m_new);
                    l_acc[qh] = alpha * l_acc[qh] + beta * l_chunk;
                    float* oa = o_acc.data() + static_cast<size_t>(qh) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        oa[d] = alpha * oa[d] + beta * o_chunk[d];
                    }
                    m_acc[qh] = m_new;
                }
            }

            // Final normalization + optional attention sink merge
            for (uint32_t qh = 0u; qh < q_heads; ++qh) {
                float*       dst = out_m + static_cast<size_t>(qh) * head_dim;
                const float* oa  = o_acc.data() + static_cast<size_t>(qh) * head_dim;
                if (qh < params.attn_sinks.size()) {
                    const float sink    = params.attn_sinks[qh];
                    const float m_final = std::max(m_acc[qh], sink);
                    const float alpha_s = std::isfinite(m_acc[qh]) ? std::exp(m_acc[qh] - m_final) : 0.0f;
                    const float l_final = alpha_s * l_acc[qh] + std::exp(sink - m_final);
                    const float inv_l   = (l_final > 0.0f) ? (alpha_s / l_final) : 0.0f;
                    for (uint32_t d = 0u; d < head_dim; ++d) dst[d] = oa[d] * inv_l;
                } else {
                    const float inv_l = (l_acc[qh] > 0.0f) ? (1.0f / l_acc[qh]) : 0.0f;
                    for (uint32_t d = 0u; d < head_dim; ++d) dst[d] = oa[d] * inv_l;
                }
            }
        }
    });
}

void dsa_sublayer_forward(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const DsaLayerParams& params,
    DsaKvCache* const*    row_caches,
    const int32_t*        row_slots,
    uint32_t              layer_idx,
    const float*          x_mix,
    float*                u_mix,
    DsaWorkspace&         ws,
    uint32_t              M,
    bool                  single_slot_contiguous,
    const uint8_t*        active_mask,
    const uint8_t*        causal_mask_8x8,
    const uint32_t*       tree_node_ids,
    const uint8_t*        e8p_table,
    const CodecOps*       codec_ops
) {
    (void)layer_idx;
    if (M == 0u) return;
    ws.ensure(M, cfg);

    stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim      = cfg.dim;
        const uint32_t q_dim    = cfg.dsa_q_heads * cfg.dsa_head_dim;
        const uint32_t head_dim = cfg.dsa_head_dim;
        const uint32_t idx_dim  = cfg.dsa_idx_dim;
        const uint32_t base_len = (single_slot_contiguous && row_caches[0] != nullptr) ? row_caches[0]->len : 0u;

        std::vector<float> ik_raw(idx_dim, 0.0f);
        const float* knw = params.idx_k_norm_w.empty() ? nullptr : params.idx_k_norm_w.data();
        const float* knb = params.idx_k_norm_b.empty() ? nullptr : params.idx_k_norm_b.data();

        for (uint32_t m = 0u; m < M; ++m) {
            float* qm  = ws.q.data()      + static_cast<size_t>(m) * q_dim;
            float* km  = ws.k_new.data()  + static_cast<size_t>(m) * head_dim;
            float* vm  = ws.v_new.data()  + static_cast<size_t>(m) * head_dim;
            float* ikm = ws.ik_new.data() + static_cast<size_t>(m) * idx_dim;

            const bool row_active = (active_mask == nullptr || active_mask[m] != 0u) &&
                                    (row_slots == nullptr || row_slots[m] >= 0) &&
                                    (row_caches[m] != nullptr);
            if (!row_active) {
                std::fill_n(qm, q_dim, 0.0f);
                std::fill_n(km, head_dim, 0.0f);
                std::fill_n(vm, head_dim, 0.0f);
                std::fill_n(ikm, idx_dim, 0.0f);
                ws.row_kv_lens[m] = 0u;
                ws.tree_prefix[m] = 0u;
                continue;
            }

            const float* xm = x_mix + static_cast<size_t>(m) * dim;
            for (uint32_t r = 0u; r < q_dim; ++r) {
                qm[r] = quantized_dot_row(params.wq, r, xm, e8p_table, codec_ops);
            }
            for (uint32_t d = 0u; d < head_dim; ++d) {
                km[d] = quantized_dot_row(params.wk, d, xm, e8p_table, codec_ops);
                vm[d] = quantized_dot_row(params.wv, d, xm, e8p_table, codec_ops);
            }
            for (uint32_t d = 0u; d < idx_dim; ++d) {
                ik_raw[d] = quantized_dot_row(params.idx_wk, d, xm, e8p_table, codec_ops);
            }
            layernorm_row(ik_raw.data(), knw, knb, ikm, idx_dim, 1e-6f);

            DsaKvCache* c = row_caches[m];
            ws.tree_prefix[m] = base_len;
            dsa_append_kv_token(*c, km, vm, ikm);
            ws.row_kv_lens[m] = c->len;
        }

        if (causal_mask_8x8 != nullptr && single_slot_contiguous && row_caches[0] != nullptr) {
            const uint32_t total_len = row_caches[0]->len;
            for (uint32_t m = 0u; m < M; ++m) {
                ws.row_kv_lens[m] = total_len;
                ws.tree_prefix[m] = base_len;
            }
        }
    });

    dsa_lightning_select_topk(
        stream, cfg, params, x_mix, row_caches, ws.row_kv_lens.data(),
        ws.topk_indices.data(), ws.topk_counts.data(), ws, M,
        active_mask, causal_mask_8x8, tree_node_ids,
        (causal_mask_8x8 != nullptr) ? ws.tree_prefix.data() : nullptr,
        e8p_table, codec_ops
    );

    mqa_latent512_chunk64_attend(
        stream, cfg, params, ws.q.data(), row_caches, ws.row_kv_lens.data(),
        ws.topk_indices.data(), ws.topk_counts.data(), ws.attn_out.data(), M,
        active_mask, causal_mask_8x8, tree_node_ids,
        (causal_mask_8x8 != nullptr) ? ws.tree_prefix.data() : nullptr
    );

    stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim   = cfg.dim;
        const uint32_t q_dim = cfg.dsa_q_heads * cfg.dsa_head_dim;
        for (uint32_t m = 0u; m < M; ++m) {
            float* um = u_mix + static_cast<size_t>(m) * dim;
            if ((active_mask != nullptr && active_mask[m] == 0u) ||
                (row_slots != nullptr && row_slots[m] < 0) ||
                row_caches[m] == nullptr) {
                std::fill_n(um, dim, 0.0f);
                continue;
            }
            const float* am = ws.attn_out.data() + static_cast<size_t>(m) * q_dim;
            for (uint32_t r = 0u; r < dim; ++r) {
                um[r] = quantized_dot_row(params.wo, r, am, e8p_table, codec_ops);
            }
        }
    });
}

} // namespace strata::nemochonk
