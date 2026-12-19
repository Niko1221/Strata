// =============================================================================
// engine/src/nemochonk/nemochonk_moe_tc.cu
//
// Fused 3-Stream WideResidual (`wide_read_rmsnorm` + `wide_write`),
// Clamped-ReLU^2 DenseFFN, and Latent-768 2-Matrix Clamped-ReLU^2 ShortcutMoE:
//   - Routed MoE reads PRE-mixer `streams_pre` (`x_sc`)
//   - Shared Expert reads POST-mixer `streams_mid` (`x_shared`)
//   - Normalized Sigmoid Top-K (`K=10`, `routed_scale=3.16f`)
//   - Latent `down_proj`, grouped `w1`, Clamped-ReLU^2, conditional `FWHT-128`,
//     zero-block skip on post-ReLU^2 zero tiles, `w2`, `JoinWord` synchronization
//     with external CPU host-miss callback, unit-gain `RMSNorm_1(z_routed, 1e-5f)`,
//     and `up_proj`.
// =============================================================================

#if __has_include("strata/nemochonk/nemochonk_kernels.hpp")
#include "strata/nemochonk/nemochonk_kernels.hpp"
#else
#include "../../include/strata/nemochonk/nemochonk_kernels.hpp"
#endif

#include "nemochonk_cuda_stage.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// Real GPU Device Kernels (FWHT-128 Warp Butterfly + WideResidual + S32->F32)
// -----------------------------------------------------------------------------
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
namespace dev {

__device__ __forceinline__ void fwht128_warp(float v[4], int lane) noexcept {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__HIP_DEVICE_COMPILE__)
            const float peer = __shfl_xor(v[i], mask);
#else
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
#endif
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

__global__ void wide_write_kernel(
    const float* __restrict__ streams_in,
    const float* __restrict__ update,
    float w0, float w1, float w2,
    float g0, float g1, float g2,
    float* __restrict__ streams_out,
    uint32_t M,
    uint32_t dim
) {
    const uint32_t m = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || i >= dim) return;
    const float* __restrict__ src = streams_in + static_cast<size_t>(m) * 3u * dim;
    float*       __restrict__ dst = streams_out + static_cast<size_t>(m) * 3u * dim;
    const float u = update[static_cast<size_t>(m) * dim + i];
    // Explicit round-to-nearest mul/add (no FMA contraction): bit-identical to the host path
    dst[0u * dim + i] = __fadd_rn(__fmul_rn(g0, src[0u * dim + i]), __fmul_rn(w0, u));
    dst[1u * dim + i] = __fadd_rn(__fmul_rn(g1, src[1u * dim + i]), __fmul_rn(w1, u));
    dst[2u * dim + i] = __fadd_rn(__fmul_rn(g2, src[2u * dim + i]), __fmul_rn(w2, u));
}

} // namespace dev
#endif

namespace {

inline float quantized_dot_row_skip_zero_tiles(
    const QuantizedMatrix& mat,
    uint32_t               row,
    const float*           x_f32,
    uint32_t               tile_sz,
    const uint8_t*         tile_nonzero,
    uint32_t               num_tiles,
    const uint8_t*         e8p_table,
    const CodecOps*        codec_ops
) noexcept {
    if (mat.empty() || row >= mat.rows) return 0.0f;
    const uint32_t K = mat.cols;
    const uint8_t* base = mat.data();

    if (mat.code_id == CODEC_F32) {
        const float* w = reinterpret_cast<const float*>(base) + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        for (uint32_t t = 0u; t < num_tiles; ++t) {
            if (!tile_nonzero[t]) continue;
            const uint32_t k0 = t * tile_sz;
            const uint32_t k1 = std::min(K, k0 + tile_sz);
            for (uint32_t k = k0; k < k1; ++k) acc += w[k] * x_f32[k];
        }
        return acc;
    }

    if (mat.code_id == CODEC_BF16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        for (uint32_t t = 0u; t < num_tiles; ++t) {
            if (!tile_nonzero[t]) continue;
            const uint32_t k0 = t * tile_sz;
            const uint32_t k1 = std::min(K, k0 + tile_sz);
            for (uint32_t k = k0; k < k1; ++k) acc += bf16_to_fp32(w[k]) * x_f32[k];
        }
        return acc;
    }

    if (mat.code_id == CODEC_MXFP4 && (tile_sz % 32u == 0u)) {
        const uint32_t k_half = K / 2u;
        const uint32_t k_blk  = K / 32u;
        const uint8_t* w_row = base + static_cast<size_t>(row) * k_half;
        const uint8_t* s_row = base + static_cast<size_t>(mat.rows) * k_half + static_cast<size_t>(row) * k_blk;
        float acc = 0.0f;
        for (uint32_t t = 0u; t < num_tiles; ++t) {
            if (!tile_nonzero[t]) continue;
            const uint32_t b0 = (t * tile_sz) / 32u;
            const uint32_t b1 = std::min(k_blk, ((t + 1u) * tile_sz) / 32u);
            for (uint32_t b = b0; b < b1; ++b) {
                const float sc = ue8m0_to_scale(s_row[b]);
                const uint8_t* wb = w_row + b * 16u;
                const float* xb = x_f32 + b * 32u;
                float blk_sum = 0.0f;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t bv = wb[j];
                    blk_sum += kMxfp4E2m1Lut[bv & 0x0Fu] * xb[2u * j + 0u]
                             + kMxfp4E2m1Lut[(bv >> 4) & 0x0Fu] * xb[2u * j + 1u];
                }
                acc += sc * blk_sum;
            }
        }
        return acc;
    }

    if (K >= kSuperblockWeights && (K % kSuperblockWeights) == 0u &&
        (tile_sz == 128u || tile_sz == 64u || tile_sz == 256u)) {
        const uint32_t bs   = codec_bytes_per_256(mat.code_id);
        const uint32_t n_sb = K / kSuperblockWeights;
        const uint32_t tiles_per_sb = kSuperblockWeights / tile_sz;
        const uint8_t* row_ptr = base + static_cast<size_t>(row) * n_sb * bs;
        const uint8_t* e8p = e8p_table ? e8p_table : builtin_fallback_e8p_table().data();
        std::array<float, 256> w_buf{};
        float acc = 0.0f;
        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            bool any_nz = false;
            const uint32_t t0 = sb * tiles_per_sb;
            for (uint32_t tt = 0u; tt < tiles_per_sb; ++tt) {
                if (t0 + tt < num_tiles && tile_nonzero[t0 + tt]) {
                    any_nz = true;
                    break;
                }
            }
            if (!any_nz) continue;

            if (codec_ops != nullptr && codec_ops->dot_row_fn != nullptr) {
                acc += codec_ops->dot_row_fn(
                    codec_ops->ctx, mat.code_id, row_ptr + static_cast<size_t>(sb) * bs,
                    x_f32 + sb * 256u, 256u, e8p
                );
            } else {
                QuantizedMatrix single_sb = QuantizedMatrix::from_external(
                    1u, 256u, mat.code_id, row_ptr + static_cast<size_t>(sb) * bs
                );
                builtin_dequantize_matrix_row(single_sb, 0u, w_buf.data(), e8p);
                const float* xs = x_f32 + sb * 256u;
                for (uint32_t tt = 0u; tt < tiles_per_sb; ++tt) {
                    if (t0 + tt >= num_tiles || !tile_nonzero[t0 + tt]) continue;
                    const uint32_t k0 = tt * tile_sz;
                    const uint32_t k1 = k0 + tile_sz;
                    for (uint32_t k = k0; k < k1; ++k) acc += w_buf[k] * xs[k];
                }
            }
        }
        return acc;
    }

    return quantized_dot_row(mat, row, x_f32, e8p_table, codec_ops);
}

} // namespace

// -----------------------------------------------------------------------------
// Exported WideResidual, DenseFFN & ShortcutMoE Functions
// -----------------------------------------------------------------------------
void wide_read_rmsnorm(
    gpu::Stream&   stream,
    const float*   streams,
    const float    alpha[3],
    const float*   norm_w,
    float*         x_out,
    uint32_t       M,
    uint32_t       dim,
    float          eps,
    const uint8_t* active_mask
) {
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2];
    stream.enqueue([=]() {
        std::vector<float> mixed(dim, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            float* xm = x_out + static_cast<size_t>(m) * dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(xm, dim, 0.0f);
                continue;
            }
            const float* s0 = streams + (static_cast<size_t>(m) * 3u + 0u) * dim;
            const float* s1 = streams + (static_cast<size_t>(m) * 3u + 1u) * dim;
            const float* s2 = streams + (static_cast<size_t>(m) * 3u + 2u) * dim;
            for (uint32_t i = 0u; i < dim; ++i) {
                mixed[i] = a0 * s0[i] + a1 * s1[i] + a2 * s2[i];
            }
            rmsnorm_row(mixed.data(), norm_w, xm, dim, eps);
        }
    });
}

void wide_write(
    gpu::Stream&   stream,
    const float*   streams_in,
    const float*   update,
    const float    w[3],
    const float    gamma[3],
    float*         streams_out,
    uint32_t       M,
    uint32_t       dim,
    const uint8_t* active_mask
) {
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    const float g0 = gamma[0], g1 = gamma[1], g2 = gamma[2];
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
    const auto native_st = stream.native_handle();
#endif
    stream.enqueue([=]() {
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
        // Real device WideResidual write (rows masked off by `active_mask` are zeroed
        // on the host afterwards, so the device path needs no mask argument).
        if (M > 0u && dim > 0u) {
            devstage::Stager sg(native_st);
            const size_t n3 = static_cast<size_t>(M) * 3u * dim;
            const float* d_in  = sg.in(streams_in, n3);
            const float* d_upd = sg.in(update, static_cast<size_t>(M) * dim);
            float*       d_out = sg.out(streams_out, n3);
            if (sg.ok()) {
                const dim3 grid((dim + 127u) / 128u, M);
                dev::wide_write_kernel<<<grid, 128u, 0, native_st>>>(d_in, d_upd, w0, w1, w2, g0, g1, g2, d_out, M, dim);
            }
            const bool dev_ok = sg.finish("wide_write_kernel");
            gpu::note_device_launch(dev_ok);
            if (dev_ok) {
                // The pack engine passes host buffers here (staged above)
                if (active_mask != nullptr) {
                    for (uint32_t m = 0u; m < M; ++m) {
                        if (active_mask[m] == 0u) {
                            std::fill_n(streams_out + static_cast<size_t>(m) * 3u * dim, static_cast<size_t>(3u) * dim, 0.0f);
                        }
                    }
                }
                return;
            }
        }
#endif
        const float ws[3] = {w0, w1, w2};
        const float gs[3] = {g0, g1, g2};
        for (uint32_t m = 0u; m < M; ++m) {
            float* dst_m = streams_out + static_cast<size_t>(m) * 3u * dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(dst_m, static_cast<size_t>(3u) * dim, 0.0f);
                continue;
            }
            const float* src_m = streams_in + static_cast<size_t>(m) * 3u * dim;
            const float* upd_m = update + static_cast<size_t>(m) * dim;
            for (uint32_t s = 0u; s < 3u; ++s) {
                const float gs_v = gs[s];
                const float ws_v = ws[s];
                const float* src_s = src_m + static_cast<size_t>(s) * dim;
                float*       dst_s = dst_m + static_cast<size_t>(s) * dim;
                for (uint32_t i = 0u; i < dim; ++i) {
                    dst_s[i] = gs_v * src_s[i] + ws_v * upd_m[i];
                }
            }
        }
    });
}

void dense_clamped_relu2_ffn(
    gpu::Stream&            stream,
    const ModelConfig&      cfg,
    const DenseLayerParams& params,
    const float*            x_ffn,
    float*                  u_ffn,
    MoeWorkspace&           ws,
    uint32_t                M,
    const uint8_t*          active_mask,
    const uint8_t*          e8p_table,
    const CodecOps*         codec_ops
) {
    ws.ensure(M, cfg);
    stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim    = cfg.dim;
        const uint32_t hidden = cfg.dense_hidden_dim;
        const float    clamp  = cfg.clamp_scale;

        for (uint32_t m = 0u; m < M; ++m) {
            float* ym = u_ffn + static_cast<size_t>(m) * dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(ym, dim, 0.0f);
                continue;
            }
            const float* xm = x_ffn + static_cast<size_t>(m) * dim;
            float*       hm = ws.dense_hidden.data() + static_cast<size_t>(m) * hidden;
            for (uint32_t r = 0u; r < hidden; ++r) {
                const float z = quantized_dot_row(params.w1, r, xm, e8p_table, codec_ops);
                hm[r] = clamped_relu2(z, clamp);
            }
            for (uint32_t r = 0u; r < dim; ++r) {
                ym[r] = quantized_dot_row(params.w2, r, hm, e8p_table, codec_ops);
            }
        }
    });
}

void moe_route_sigmoid_topk(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const MoeLayerParams& params,
    const float*          x_sc,
    int32_t*              topk_ids,
    float*                topk_w,
    float*                logits_buf,
    uint32_t              M,
    const uint8_t*        active_mask,
    const uint8_t*        e8p_table,
    const CodecOps*       codec_ops
) {
    stream.enqueue([=, &cfg, &params]() {
        const uint32_t dim         = cfg.dim;
        const uint32_t n_experts   = cfg.n_experts;
        const uint32_t top_k       = std::min(cfg.experts_top_k, n_experts);
        const float    routed_sc   = cfg.routed_scale;

        std::vector<float> p_raw(n_experts, 0.0f);
        std::vector<uint32_t> order(n_experts, 0u);

        for (uint32_t m = 0u; m < M; ++m) {
            int32_t* ids_m = topk_ids + static_cast<size_t>(m) * cfg.experts_top_k;
            float*   w_m   = topk_w   + static_cast<size_t>(m) * cfg.experts_top_k;
            float*   l_m   = logits_buf + static_cast<size_t>(m) * n_experts;

            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(ids_m, cfg.experts_top_k, 0);
                std::fill_n(w_m, cfg.experts_top_k, 0.0f);
                std::fill_n(l_m, n_experts, 0.0f);
                continue;
            }

            const float* xm = x_sc + static_cast<size_t>(m) * dim;
            for (uint32_t e = 0u; e < n_experts; ++e) {
                const float z = quantized_dot_row(params.gate, e, xm, e8p_table, codec_ops);
                l_m[e]   = z;
                p_raw[e] = sigmoid_f32(z);
                order[e] = e;
            }

            auto score_of = [&](uint32_t e) noexcept -> float {
                const float bias = (e < params.router_biases.size()) ? params.router_biases[e] : 0.0f;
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
            const float norm_scale = routed_sc / (p_sum + 1e-20f);
            for (uint32_t r = 0u; r < top_k; ++r) {
                const uint32_t e = order[r];
                ids_m[r] = static_cast<int32_t>(e);
                w_m[r]   = p_raw[e] * norm_scale;
            }
            for (uint32_t r = top_k; r < cfg.experts_top_k; ++r) {
                ids_m[r] = 0;
                w_m[r]   = 0.0f;
            }
        }
    });
}

void shortcut_moe_forward(
    gpu::Stream&            stream,
    const ModelConfig&      cfg,
    const MoeLayerParams&   params,
    uint32_t                moe_slot,
    const float*            x_sc,
    const float*            x_shared,
    float*                  u_ffn,
    MoeWorkspace&           ws,
    uint32_t                M,
    JoinWord*               join_word,
    uint64_t*               epoch_counter,
    const uint8_t*          active_mask,
    const uint8_t*          e8p_table,
    const CodecOps*         codec_ops,
    const TierDispatchHook* tier_hook
) {
    if (M == 0u) return;
    ws.ensure(M, cfg);

    // 1. Normalized Sigmoid Top-K Routing on `x_sc` (read from PRE-mixer `streams_pre`)
    moe_route_sigmoid_topk(
        stream, cfg, params, x_sc,
        ws.topk_ids.data(), ws.topk_weights.data(), ws.logits.data(),
        M, active_mask, e8p_table, codec_ops
    );

    // 2. Latent `down_proj` + grouped `w1 -> Clamped-ReLU^2 -> FWHT-128 -> zero-skip w2`
    //    + `JoinWord` CPU host-miss sync + unit-gain `RMSNorm_1` + `up_proj` + Shared Expert
    stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim        = cfg.dim;
        const uint32_t latent_dim = cfg.latent_dim;
        const uint32_t n_experts  = cfg.n_experts;
        const uint32_t top_k      = std::min(cfg.experts_top_k, n_experts);
        const uint32_t exp_hid    = cfg.expert_hidden_dim;
        const uint32_t sh_hid     = cfg.shared_hidden_dim;
        const float    clamp      = cfg.clamp_scale;
        const float    eps        = cfg.rms_eps;

        // 2a) `z_in = x_sc @ down_proj^T`
        for (uint32_t m = 0u; m < M; ++m) {
            float* zm = ws.z_in.data() + static_cast<size_t>(m) * latent_dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(zm, latent_dim, 0.0f);
                continue;
            }
            const float* xm = x_sc + static_cast<size_t>(m) * dim;
            for (uint32_t d = 0u; d < latent_dim; ++d) {
                zm[d] = quantized_dot_row(params.down_proj, d, xm, e8p_table, codec_ops);
            }
        }

        // 2b) Optional tiering prepare hook
        const uint8_t* const* tiered_slabs = nullptr;
        if (tier_hook != nullptr && tier_hook->prepare_experts_fn != nullptr) {
            tiered_slabs = tier_hook->prepare_experts_fn(
                tier_hook->ctx, moe_slot, M, ws.topk_ids.data(), top_k, nullptr
            );
        }

        // 2c) Group active `(m, r)` pairs by expert ID for slab reuse while keeping
        //     per-pair accumulation deterministic for C1 vs C8 bitwise identity
        std::vector<std::vector<uint32_t>> expert_pairs(n_experts);
        for (uint32_t m = 0u; m < M; ++m) {
            if (active_mask != nullptr && active_mask[m] == 0u) continue;
            for (uint32_t r = 0u; r < top_k; ++r) {
                const int32_t eid = ws.topk_ids[static_cast<size_t>(m) * cfg.experts_top_k + r];
                if (eid >= 0 && static_cast<uint32_t>(eid) < n_experts) {
                    expert_pairs[static_cast<uint32_t>(eid)].push_back(m * cfg.experts_top_k + r);
                }
            }
        }

        const uint32_t tile_sz = (exp_hid >= 128u && (exp_hid % 128u) == 0u)
                               ? 128u
                               : ((exp_hid >= 64u && (exp_hid % 64u) == 0u) ? 64u : exp_hid);
        const uint32_t n_tiles = (exp_hid + tile_sz - 1u) / tile_sz;
        std::vector<uint8_t> tile_nonzero(n_tiles, 0u);

        std::vector<int32_t> host_tok_idx;
        std::vector<int32_t> host_exp_id;
        std::vector<float>   host_w;

        for (uint32_t e = 0u; e < n_experts; ++e) {
            const auto& pairs = expert_pairs[e];
            if (pairs.empty()) continue;

            // Resolve w1/w2 matrices from resident weights or tiered slab hook
            QuantizedMatrix w1_view;
            QuantizedMatrix w2_view;
            const QuantizedMatrix* w1_ptr = nullptr;
            const QuantizedMatrix* w2_ptr = nullptr;
            bool apply_w2_fwht = false;

            const bool has_entry = (e < params.expert_entries.size());
            if (tiered_slabs != nullptr && tiered_slabs[e] != nullptr && has_entry) {
                const StrataExpertEntryV11& ent = params.expert_entries[e];
                w1_view = QuantizedMatrix::from_external(exp_hid, latent_dim, ent.w1_code_id, tiered_slabs[e], ent.w1_fwht128());
                w2_view = QuantizedMatrix::from_external(latent_dim, exp_hid, ent.w2_code_id, tiered_slabs[e] + ent.w2_offset, ent.w2_fwht128());
                w1_ptr = &w1_view;
                w2_ptr = &w2_view;
                apply_w2_fwht = ent.w2_fwht128();
            } else if (e < params.expert_w1.size() && e < params.expert_w2.size() &&
                       !params.expert_w1[e].empty() && !params.expert_w2[e].empty()) {
                w1_ptr = &params.expert_w1[e];
                w2_ptr = &params.expert_w2[e];
                apply_w2_fwht = has_entry ? params.expert_entries[e].w2_fwht128() : w2_ptr->fwht128;
            }

            if (w1_ptr == nullptr || w2_ptr == nullptr) {
                for (uint32_t pr : pairs) {
                    const uint32_t m = pr / cfg.experts_top_k;
                    const uint32_t r = pr % cfg.experts_top_k;
                    host_tok_idx.push_back(static_cast<int32_t>(m));
                    host_exp_id.push_back(static_cast<int32_t>(e));
                    host_w.push_back(ws.topk_weights[pr]);
                    std::fill_n(ws.pair_out.data() + static_cast<size_t>(pr) * latent_dim, latent_dim, 0.0f);
                    (void)r;
                }
                continue;
            }

            for (uint32_t pr : pairs) {
                const uint32_t m = pr / cfg.experts_top_k;
                const float* zm  = ws.z_in.data() + static_cast<size_t>(m) * latent_dim;
                float*       hm  = ws.pair_hidden.data() + static_cast<size_t>(pr) * exp_hid;
                float*       om  = ws.pair_out.data()    + static_cast<size_t>(pr) * latent_dim;

                // w1 + Clamped-ReLU^2
                for (uint32_t h = 0u; h < exp_hid; ++h) {
                    const float z = quantized_dot_row(*w1_ptr, h, zm, e8p_table, codec_ops);
                    hm[h] = clamped_relu2(z, clamp);
                }

                // Zero-block skip detection + conditional FWHT-128 on non-zero 128-tiles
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
                    tile_nonzero[t] = nz ? 1u : 0u;
                    if (nz && apply_w2_fwht && tile_sz == 128u) {
                        fwht128_blocks_inplace(hm + k0, 128u);
                    }
                }

                // w2 with zero-block skip
                for (uint32_t d = 0u; d < latent_dim; ++d) {
                    om[d] = quantized_dot_row_skip_zero_tiles(
                        *w2_ptr, d, hm, tile_sz, tile_nonzero.data(), n_tiles, e8p_table, codec_ops
                    );
                }
            }
        }

        // 2d) Parallel JoinWord sync with external CPU host-miss callback (if any missing experts)
        std::fill_n(ws.host_partial.data(), static_cast<size_t>(M) * latent_dim, 0.0f);
        if (!host_tok_idx.empty() && tier_hook != nullptr && tier_hook->dispatch_host_experts_fn != nullptr) {
            JoinWord local_join;
            JoinWord* jw = join_word ? join_word : &local_join;
            const uint64_t next_epoch = epoch_counter ? (++(*epoch_counter)) : 1ull;
            jw->arm(1u);
            tier_hook->dispatch_host_experts_fn(
                tier_hook->ctx,
                moe_slot,
                static_cast<uint32_t>(host_tok_idx.size()),
                host_tok_idx.data(),
                host_exp_id.data(),
                host_w.data(),
                ws.z_in.data(),
                ws.host_partial.data(),
                latent_dim,
                exp_hid,
                jw,
                next_epoch
            );
            jw->wait_epoch(next_epoch);
        }

        // 2e) Fixed-order combine (`r = 0..top_k-1`) + parameter-free unit-gain RMSNorm_1 + up_proj
        //     + Shared Expert (`x_shared`) -> `u_ffn = u_routed + u_shared`
        for (uint32_t m = 0u; m < M; ++m) {
            float* ym = u_ffn + static_cast<size_t>(m) * dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(ym, dim, 0.0f);
                continue;
            }

            float* zr = ws.z_routed.data() + static_cast<size_t>(m) * latent_dim;
            const float* hp = ws.host_partial.data() + static_cast<size_t>(m) * latent_dim;
            std::copy_n(hp, latent_dim, zr);

            for (uint32_t r = 0u; r < top_k; ++r) {
                const uint32_t pr = m * cfg.experts_top_k + r;
                const float    gw = ws.topk_weights[pr];
                const float*   po = ws.pair_out.data() + static_cast<size_t>(pr) * latent_dim;
                for (uint32_t d = 0u; d < latent_dim; ++d) {
                    zr[d] += gw * po[d];
                }
            }

            // Parameter-free unit-gain RMSNorm_1(z_routed, eps=1e-5f)
            float* zn = ws.z_norm.data() + static_cast<size_t>(m) * latent_dim;
            rmsnorm_row(zr, nullptr, zn, latent_dim, eps);

            // up_proj
            float* ur = ws.u_routed.data() + static_cast<size_t>(m) * dim;
            for (uint32_t i = 0u; i < dim; ++i) {
                ur[i] = quantized_dot_row(params.up_proj, i, zn, e8p_table, codec_ops);
            }

            // Shared Expert on `x_shared` (POST-mixer `streams_mid`)
            const float* xsh = x_shared + static_cast<size_t>(m) * dim;
            float*       sh  = ws.sh_hidden.data() + static_cast<size_t>(m) * sh_hid;
            float*       ush = ws.u_shared.data()  + static_cast<size_t>(m) * dim;
            const bool   has_shared = !params.shared_w1.empty() && !params.shared_w2.empty();
            if (has_shared) {
                for (uint32_t h = 0u; h < sh_hid; ++h) {
                    const float z = quantized_dot_row(params.shared_w1, h, xsh, e8p_table, codec_ops);
                    sh[h] = clamped_relu2(z, clamp);
                }
                for (uint32_t i = 0u; i < dim; ++i) {
                    ush[i] = quantized_dot_row(params.shared_w2, i, sh, e8p_table, codec_ops);
                }
            } else {
                std::fill_n(ush, dim, 0.0f);
            }

            for (uint32_t i = 0u; i < dim; ++i) {
                ym[i] = ur[i] + ush[i];
            }
        }
    });
}

} // namespace strata::nemochonk
