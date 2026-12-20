// =============================================================================
// engine/src/nemochonk/nemochonk_gdp.cu
//
// Gated DeltaProduct (`GDP P=3` Householder) Sublayer Kernels:
//   - Fused `w_gdp_in` projection (`[M, dim] -> [M, gdp_fused_in_dim]`)
//   - 4-tap causal `conv1d + SiLU` (sequential, single-step, and tree `conv4_taps`)
//   - Per-head `L2` normalization (`q * dk^-0.5`, `k`), `decay`, and `beta`
//   - `[8, 128]` (`4 KiB` register tile) row-decoupled `GDP P=3` scan (`gdp_p3_forward`)
//   - Chunk-64 WY parallel representation scan (`gdp_p3_chunk64_wy_forward`)
//   - `gdp_commit_lazy` forked-stream state writeback
//   - Mamba2 post-SiLU gated `RMSNorm + wo`
//   - Graph warmup pad-row zeroing + `sanitize_gdp_warmup_state`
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
// Real GPU Device Kernel (`__CUDA_ARCH__` / `__HIP_DEVICE_COMPILE__`)
// -----------------------------------------------------------------------------
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
namespace dev {

template <uint32_t BLOCK_V>
__global__ void gdp_p3_row_tile_kernel(
    const float* __restrict__ q_seq,
    const float* __restrict__ k_seq,
    const float* __restrict__ v_seq,
    const float* __restrict__ beta_seq,
    const float* __restrict__ decay_seq,
    const float* __restrict__ s_init,
    float*       __restrict__ out_seq,
    float*       __restrict__ s_final,
    uint32_t T,
    uint32_t H,
    uint32_t Dk,
    uint32_t Dv,
    uint32_t P
) {
    const uint32_t h = blockIdx.x;
    const uint32_t v_off = blockIdx.y * BLOCK_V;
    if (h >= H || v_off >= Dv) return;

    // Prefetch initial state pointers BEFORE `pdl_wait_primary()`!
    const float* __restrict__ s_src_h = s_init + static_cast<size_t>(h) * Dv * Dk;
    float*       __restrict__ s_dst_h = s_final + static_cast<size_t>(h) * Dv * Dk;

    gpu::pdl_wait_primary();

    const uint32_t lane = threadIdx.x;
    if (lane >= Dk) return;

    // Register-resident `[BLOCK_V]` column slice per lane (`[8, 128]` = 4 KiB across 128 lanes)
    float s_col[BLOCK_V];
#pragma unroll
    for (uint32_t r = 0u; r < BLOCK_V; ++r) {
        s_col[r] = (v_off + r < Dv) ? s_src_h[static_cast<size_t>(v_off + r) * Dk + lane] : 0.0f;
    }

    __shared__ float sm_reduce[BLOCK_V * 4u];
    const uint32_t warp_id = lane >> 5;
    const uint32_t warp_lane = lane & 31u;
    const uint32_t num_warps = (Dk + 31u) >> 5;

    for (uint32_t t = 0u; t < T; ++t) {
        const float dec = decay_seq[static_cast<size_t>(t) * H + h];
#pragma unroll
        for (uint32_t r = 0u; r < BLOCK_V; ++r) {
            s_col[r] *= dec;
        }

        for (uint32_t p = 0u; p < P; ++p) {
            const float* __restrict__ kp = k_seq + (static_cast<size_t>(t * H + h) * P + p) * Dk;
            const float* __restrict__ vp = v_seq + (static_cast<size_t>(t * H + h) * P + p) * Dv + v_off;
            const float bp = beta_seq[(static_cast<size_t>(t) * H + h) * P + p];
            const float k_val = kp[lane];

#pragma unroll
            for (uint32_t r = 0u; r < BLOCK_V; ++r) {
                float p_sum = s_col[r] * k_val;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
#if defined(__HIP_DEVICE_COMPILE__)
                    p_sum += __shfl_xor(p_sum, off);
#else
                    p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off);
#endif
                }
                if (warp_lane == 0u) sm_reduce[r * 4u + warp_id] = p_sum;
            }
            __syncthreads();

#pragma unroll
            for (uint32_t r = 0u; r < BLOCK_V; ++r) {
                if (v_off + r < Dv) {
                    float pred = 0.0f;
                    for (uint32_t w = 0u; w < num_warps; ++w) pred += sm_reduce[r * 4u + w];
                    const float delta = (vp[r] - pred) * bp;
                    s_col[r] += delta * k_val;
                }
            }
            __syncthreads();
        }

        const float* __restrict__ qt = q_seq + (static_cast<size_t>(t) * H + h) * Dk;
        const float q_val = qt[lane];
#pragma unroll
        for (uint32_t r = 0u; r < BLOCK_V; ++r) {
            float o_sum = s_col[r] * q_val;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
#if defined(__HIP_DEVICE_COMPILE__)
                o_sum += __shfl_xor(o_sum, off);
#else
                o_sum += __shfl_xor_sync(0xFFFFFFFFu, o_sum, off);
#endif
            }
            if (warp_lane == 0u) sm_reduce[r * 4u + warp_id] = o_sum;
        }
        __syncthreads();

        if (lane < BLOCK_V && (v_off + lane) < Dv) {
            float acc = 0.0f;
            for (uint32_t w = 0u; w < num_warps; ++w) acc += sm_reduce[lane * 4u + w];
            out_seq[(static_cast<size_t>(t) * H + h) * Dv + v_off + lane] = acc;
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0u; r < BLOCK_V; ++r) {
        if (v_off + r < Dv) {
            s_dst_h[static_cast<size_t>(v_off + r) * Dk + lane] = s_col[r];
        }
    }

    gpu::pdl_trigger_dependents();
}

} // namespace dev

namespace {

inline bool gdp_p3_device_shape_ok(uint32_t Dk, uint32_t Dv) noexcept {
    // One CTA per (head, 8-row V slice) with Dk lanes: full warps only, and at most 4
    // warps because `sm_reduce` holds 4 partials per row.
    return Dv % 8u == 0u && Dk % 32u == 0u && Dk >= 32u && Dk <= 128u;
}

// Real device GDP P=3 scan on host or device buffers. `s_init` may equal `s_final`
// (in-place single-step update): every CTA reads its own state slice into registers
// before writing the same slice back, so one shared device buffer is safe.
// Returns false if the shape is not supported or CUDA failed (host path then runs).
bool gdp_p3_device_scan(
    devstage::stream_t st,
    const float* q_seq, const float* k_seq, const float* v_seq,
    const float* beta_seq, const float* decay_seq,
    const float* s_init, float* out_seq, float* s_final,
    uint32_t T, uint32_t H, uint32_t Dk, uint32_t Dv, uint32_t P
) {
    if (T == 0u || H == 0u || !gdp_p3_device_shape_ok(Dk, Dv)) return false;
    devstage::Stager sg(st);
    const size_t state_n = static_cast<size_t>(H) * Dv * Dk;
    const float* d_q  = sg.in(q_seq, static_cast<size_t>(T) * H * Dk);
    const float* d_k  = sg.in(k_seq, static_cast<size_t>(T) * H * P * Dk);
    const float* d_v  = sg.in(v_seq, static_cast<size_t>(T) * H * P * Dv);
    const float* d_b  = sg.in(beta_seq, static_cast<size_t>(T) * H * P);
    const float* d_dc = sg.in(decay_seq, static_cast<size_t>(T) * H);
    const float* d_s0 = sg.in(s_init, state_n);
    float*       d_o  = sg.out(out_seq, static_cast<size_t>(T) * H * Dv);
    float*       d_s1 = sg.out(s_final, state_n);
    if (sg.ok()) {
        const dim3 grid(H, Dv / 8u);
        const dim3 block(Dk);
        dev::gdp_p3_row_tile_kernel<8u><<<grid, block, 0, st>>>(
            d_q, d_k, d_v, d_b, d_dc, d_s0, d_o, d_s1, T, H, Dk, Dv, P
        );
    }
    const bool ok = sg.finish("gdp_p3_row_tile_kernel");
    gpu::note_device_launch(ok);
    return ok;
}

} // namespace
#endif

namespace {

// Exact `[BLOCK_V, Dk]` row-decoupled scan body (portable C++20)
inline void gdp_p3_row_tile_cpu(
    const float* q_seq,
    const float* k_seq,
    const float* v_seq,
    const float* beta_seq,
    const float* decay_seq,
    const float* s_init_h,
    float*       out_seq,
    float*       s_final_h,
    uint32_t     T,
    uint32_t     h,
    uint32_t     H,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     P,
    uint32_t     v_off,
    uint32_t     block_v
) noexcept {
    // Stack buffer up to [8, 128] = 4 KiB register tile, or vector fallback for custom Dk > 256
    std::array<float, 8u * 256u> stack_tile{};
    std::vector<float> heap_tile;
    float* s_reg = nullptr;
    if (block_v <= 8u && Dk <= 256u) {
        s_reg = stack_tile.data();
    } else {
        heap_tile.resize(static_cast<size_t>(block_v) * Dk);
        s_reg = heap_tile.data();
    }

    for (uint32_t r = 0u; r < block_v; ++r) {
        const float* src = s_init_h + static_cast<size_t>(v_off + r) * Dk;
        std::copy_n(src, Dk, s_reg + static_cast<size_t>(r) * Dk);
    }

    for (uint32_t t = 0u; t < T; ++t) {
        const float dec = decay_seq[static_cast<size_t>(t) * H + h];
        for (uint32_t r = 0u; r < block_v; ++r) {
            float* sr = s_reg + static_cast<size_t>(r) * Dk;
            for (uint32_t c = 0u; c < Dk; ++c) {
                sr[c] *= dec;
            }
        }

        for (uint32_t p = 0u; p < P; ++p) {
            const float* kp = k_seq + (static_cast<size_t>(t * H + h) * P + p) * Dk;
            const float* vp = v_seq + (static_cast<size_t>(t * H + h) * P + p) * Dv + v_off;
            const float  bp = beta_seq[(static_cast<size_t>(t) * H + h) * P + p];

            for (uint32_t r = 0u; r < block_v; ++r) {
                float* sr = s_reg + static_cast<size_t>(r) * Dk;
                float pred = 0.0f;
                for (uint32_t c = 0u; c < Dk; ++c) {
                    pred += sr[c] * kp[c];
                }
                const float delta = (vp[r] - pred) * bp;
                for (uint32_t c = 0u; c < Dk; ++c) {
                    sr[c] += delta * kp[c];
                }
            }
        }

        const float* qt = q_seq + (static_cast<size_t>(t) * H + h) * Dk;
        float*       ot = out_seq + (static_cast<size_t>(t) * H + h) * Dv + v_off;
        for (uint32_t r = 0u; r < block_v; ++r) {
            const float* sr = s_reg + static_cast<size_t>(r) * Dk;
            float acc = 0.0f;
            for (uint32_t c = 0u; c < Dk; ++c) {
                acc += sr[c] * qt[c];
            }
            ot[r] = acc;
        }
    }

    for (uint32_t r = 0u; r < block_v; ++r) {
        float* dst = s_final_h + static_cast<size_t>(v_off + r) * Dk;
        std::copy_n(s_reg + static_cast<size_t>(r) * Dk, Dk, dst);
    }
}

inline void gdp_conv1d_row_cpu(
    const ModelConfig&    cfg,
    const GdpLayerParams& params,
    const float*          proj_all,
    const float*          proj_row,
    const float*          conv_state_in,
    uint32_t              row_idx,
    const int8_t*         taps_row, // nullable
    float*                q_norm_row,
    float*                k_norm_row,
    float*                v_conv_row,
    float*                beta_row,
    float*                decay_row
) noexcept {
    const uint32_t q_dim     = cfg.gdp_q_dim();
    const uint32_t k_dim     = cfg.gdp_k_dim();
    const uint32_t v_dim     = cfg.gdp_v_dim();
    const uint32_t conv_ch   = cfg.gdp_conv_channels();
    const uint32_t gate_dim  = cfg.gdp_gate_dim();
    const uint32_t H         = cfg.gdp_heads;
    const uint32_t Dk        = cfg.gdp_dk;
    const uint32_t Dv        = cfg.gdp_dv;
    const uint32_t P         = cfg.gdp_householder_p;
    const uint32_t fused_dim = cfg.gdp_fused_in_dim();

    std::vector<float> q_tmp(q_dim, 0.0f);
    std::vector<float> k_tmp(k_dim, 0.0f);

    std::array<float, 4> w_tap{0.0f, 0.0f, 0.0f, 1.0f};
    const bool has_conv_w = !params.w_conv.empty();

    for (uint32_t c = 0u; c < conv_ch; ++c) {
        if (has_conv_w) {
            builtin_dequantize_matrix_row(params.w_conv, c, w_tap.data());
        }
        float acc = 0.0f;
        for (uint32_t j = 0u; j < 4u; ++j) {
            float x_val = 0.0f;
            if (taps_row != nullptr) {
                const int8_t tap = taps_row[j];
                if (tap < 0) {
                    const int32_t hist_idx = 3 + static_cast<int32_t>(tap);
                    x_val = (conv_state_in != nullptr && hist_idx >= 0 && hist_idx < 3)
                          ? conv_state_in[static_cast<size_t>(c) * 3u + static_cast<size_t>(hist_idx)]
                          : 0.0f;
                } else {
                    x_val = proj_all[static_cast<size_t>(tap) * fused_dim + c];
                }
            } else {
                const int32_t rel = static_cast<int32_t>(row_idx) - 3 + static_cast<int32_t>(j);
                if (rel >= 0) {
                    x_val = proj_all[static_cast<size_t>(rel) * fused_dim + c];
                } else {
                    const int32_t hist_idx = 3 + rel;
                    x_val = (conv_state_in != nullptr && hist_idx >= 0 && hist_idx < 3)
                          ? conv_state_in[static_cast<size_t>(c) * 3u + static_cast<size_t>(hist_idx)]
                          : 0.0f;
                }
            }
            acc += w_tap[j] * x_val;
        }
        const float y = silu_f32(acc);
        if (c < q_dim) {
            q_tmp[c] = y;
        } else if (c < q_dim + k_dim) {
            k_tmp[c - q_dim] = y;
        } else {
            v_conv_row[c - q_dim - k_dim] = y;
        }
    }
    (void)v_dim;

    // L2 norm q * dk^-0.5, L2 norm k, decay, beta
    const float q_post = 1.0f / std::sqrt(static_cast<float>(Dk));
    for (uint32_t h = 0u; h < H; ++h) {
        const float* qh_in  = q_tmp.data() + h * Dk;
        float*       qh_out = q_norm_row + h * Dk;
        float sum_sq = 0.0f;
        for (uint32_t i = 0u; i < Dk; ++i) sum_sq += qh_in[i] * qh_in[i];
        const float inv_q = q_post / std::sqrt(sum_sq + 1e-6f);
        for (uint32_t i = 0u; i < Dk; ++i) qh_out[i] = qh_in[i] * inv_q;

        for (uint32_t p = 0u; p < P; ++p) {
            const float* kh_in  = k_tmp.data() + (static_cast<size_t>(h) * P + p) * Dk;
            float*       kh_out = k_norm_row + (static_cast<size_t>(h) * P + p) * Dk;
            float k_sq = 0.0f;
            for (uint32_t i = 0u; i < Dk; ++i) k_sq += kh_in[i] * kh_in[i];
            const float inv_k = 1.0f / std::sqrt(k_sq + 1e-6f);
            for (uint32_t i = 0u; i < Dk; ++i) kh_out[i] = kh_in[i] * inv_k;

            const float b_raw = proj_row[conv_ch + gate_dim + H + h * P + p];
            beta_row[h * P + p] = sigmoid_f32(b_raw);
        }

        const float a_raw   = proj_row[conv_ch + gate_dim + h];
        const float A_log   = (h < params.A_log.size()) ? params.A_log[h] : 0.0f;
        const float dt_bias = (h < params.dt_bias.size()) ? params.dt_bias[h] : 0.0f;
        decay_row[h] = std::exp(-std::exp(A_log) * softplus_f32(a_raw + dt_bias));
    }
    (void)Dv;
}

} // namespace

// -----------------------------------------------------------------------------
// Exported GDP Kernel Entry Points
// -----------------------------------------------------------------------------
void gdp_fused_in_proj(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const GdpLayerParams& params,
    const float*          x_mix,
    float*                proj_out,
    uint32_t              M,
    const uint8_t*        active_mask,
    const uint8_t*        e8p_table,
    const CodecOps*       codec_ops
) {
    stream.enqueue([=, &cfg, &params]() {
        const uint32_t dim = cfg.dim;
        const uint32_t out_dim = cfg.gdp_fused_in_dim();
        for (uint32_t m = 0u; m < M; ++m) {
            float* ym = proj_out + static_cast<size_t>(m) * out_dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(ym, out_dim, 0.0f);
                continue;
            }
            const float* xm = x_mix + static_cast<size_t>(m) * dim;
            for (uint32_t n = 0u; n < out_dim; ++n) {
                ym[n] = quantized_dot_row(params.w_in, n, xm, e8p_table, codec_ops);
            }
        }
    });
}

void gdp_conv1d_silu_l2_prep(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const GdpLayerParams& params,
    const float*          proj_in,
    const float*          conv_state_in,
    float*                q_norm_out,
    float*                k_norm_out,
    float*                v_conv_out,
    float*                beta_out,
    float*                decay_out,
    float*                conv_pending,
    uint32_t              M,
    const int8_t*         conv4_taps_flat,
    const uint8_t*        active_mask
) {
    stream.enqueue([=, &cfg, &params]() {
        const uint32_t q_dim     = cfg.gdp_q_dim();
        const uint32_t k_dim     = cfg.gdp_k_dim();
        const uint32_t v_dim     = cfg.gdp_v_dim();
        const uint32_t conv_ch   = cfg.gdp_conv_channels();
        const uint32_t H         = cfg.gdp_heads;
        const uint32_t P         = cfg.gdp_householder_p;
        const uint32_t fused_dim = cfg.gdp_fused_in_dim();

        uint32_t active_seq_count = 0u;
        for (uint32_t t = 0u; t < M; ++t) {
            float* qt = q_norm_out + static_cast<size_t>(t) * q_dim;
            float* kt = k_norm_out + static_cast<size_t>(t) * k_dim;
            float* vt = v_conv_out + static_cast<size_t>(t) * v_dim;
            float* bt = beta_out   + static_cast<size_t>(t) * H * P;
            float* dt = decay_out  + static_cast<size_t>(t) * H;

            if (active_mask != nullptr && active_mask[t] == 0u) {
                std::fill_n(qt, q_dim, 0.0f);
                std::fill_n(kt, k_dim, 0.0f);
                std::fill_n(vt, v_dim, 0.0f);
                std::fill_n(bt, H * P, 0.0f);
                std::fill_n(dt, H, 1.0f);
                continue;
            }
            ++active_seq_count;
            const int8_t* taps_row = (conv4_taps_flat != nullptr) ? (conv4_taps_flat + static_cast<size_t>(t) * 4u) : nullptr;
            gdp_conv1d_row_cpu(
                cfg, params, proj_in, proj_in + static_cast<size_t>(t) * fused_dim,
                conv_state_in, t, taps_row, qt, kt, vt, bt, dt
            );
        }

        if (conv_pending != nullptr && conv4_taps_flat == nullptr) {
            for (uint32_t c = 0u; c < conv_ch; ++c) {
                float nw[3]{};
                for (uint32_t j = 0u; j < 3u; ++j) {
                    const int32_t idx = static_cast<int32_t>(active_seq_count) - 3 + static_cast<int32_t>(j);
                    if (idx >= 0) {
                        nw[j] = proj_in[static_cast<size_t>(idx) * fused_dim + c];
                    } else {
                        nw[j] = (conv_state_in != nullptr)
                              ? conv_state_in[static_cast<size_t>(c) * 3u + static_cast<size_t>(3 + idx)]
                              : 0.0f;
                    }
                }
                conv_pending[static_cast<size_t>(c) * 3u + 0u] = nw[0];
                conv_pending[static_cast<size_t>(c) * 3u + 1u] = nw[1];
                conv_pending[static_cast<size_t>(c) * 3u + 2u] = nw[2];
            }
        }
    });
}

void gdp_p3_chunk64_wy_forward(
    gpu::Stream& stream,
    const float* q_seq,
    const float* k_seq,
    const float* v_seq,
    const float* beta_seq,
    const float* decay_seq,
    const float* s_init,
    float*       out_seq,
    float*       s_final,
    uint32_t     T,
    uint32_t     H,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     P
) {
    stream.enqueue([=]() {
        if (T == 0u) {
            if (s_final != s_init) {
                std::copy_n(s_init, static_cast<size_t>(H) * Dv * Dk, s_final);
            }
            return;
        }
        constexpr uint32_t kChunkTokens = 64u;
        const size_t state_sz = static_cast<size_t>(Dv) * Dk;

        std::vector<float> S_head(state_sz);
        std::vector<float> K_flat, V_flat, beta_flat, g_val;
        std::vector<double> log_g;
        std::vector<uint32_t> zero_epoch;
        std::vector<float> M_tri, U_mat, Wk_mat, D_mat, kq_coeff;

        for (uint32_t h = 0u; h < H; ++h) {
            std::copy_n(s_init + static_cast<size_t>(h) * state_sz, state_sz, S_head.data());

            for (uint32_t t0 = 0u; t0 < T; t0 += kChunkTokens) {
                const uint32_t C = std::min(kChunkTokens, T - t0);
                const uint32_t N = C * P;

                K_flat.assign(static_cast<size_t>(N) * Dk, 0.0f);
                V_flat.assign(static_cast<size_t>(N) * Dv, 0.0f);
                beta_flat.assign(N, 0.0f);
                g_val.assign(N, 0.0f);
                log_g.assign(N, 0.0);
                zero_epoch.assign(N, 0u);

                double running_log_g = 0.0;
                uint32_t cur_zero_epoch = 0u;

                for (uint32_t u = 0u; u < C; ++u) {
                    const uint32_t t = t0 + u;
                    const float dec = decay_seq[static_cast<size_t>(t) * H + h];
                    if (dec <= 0.0f) {
                        ++cur_zero_epoch;
                        running_log_g = 0.0;
                    } else {
                        running_log_g += std::log(static_cast<double>(dec));
                    }
                    const float g_tok = (cur_zero_epoch == 0u) ? static_cast<float>(std::exp(running_log_g)) : 0.0f;

                    for (uint32_t p = 0u; p < P; ++p) {
                        const uint32_t j = u * P + p;
                        const float* kp = k_seq + (static_cast<size_t>(t * H + h) * P + p) * Dk;
                        const float* vp = v_seq + (static_cast<size_t>(t * H + h) * P + p) * Dv;
                        std::copy_n(kp, Dk, K_flat.data() + static_cast<size_t>(j) * Dk);
                        std::copy_n(vp, Dv, V_flat.data() + static_cast<size_t>(j) * Dv);
                        beta_flat[j]  = beta_seq[(static_cast<size_t>(t) * H + h) * P + p];
                        log_g[j]      = running_log_g;
                        g_val[j]      = g_tok;
                        zero_epoch[j] = cur_zero_epoch;
                    }
                }

                // Strictly lower-triangular WY interaction matrix M[j, i]
                M_tri.assign(static_cast<size_t>(N) * N, 0.0f);
                for (uint32_t j = 0u; j < N; ++j) {
                    const float* kj = K_flat.data() + static_cast<size_t>(j) * Dk;
                    const float  bj = beta_flat[j];
                    for (uint32_t i = 0u; i < j; ++i) {
                        if (zero_epoch[i] != zero_epoch[j]) continue;
                        const float* ki = K_flat.data() + static_cast<size_t>(i) * Dk;
                        float kk = 0.0f;
                        for (uint32_t c = 0u; c < Dk; ++c) kk += ki[c] * kj[c];
                        const float ratio = static_cast<float>(std::exp(log_g[j] - log_g[i]));
                        M_tri[static_cast<size_t>(j) * N + i] = bj * ratio * kk;
                    }
                }

                // Forward-substitute `(I + M) U = diag(beta) V` and `(I + M) W_k = diag(beta * g) K`
                U_mat.assign(static_cast<size_t>(N) * Dv, 0.0f);
                Wk_mat.assign(static_cast<size_t>(N) * Dk, 0.0f);
                for (uint32_t j = 0u; j < N; ++j) {
                    const float  bj   = beta_flat[j];
                    const float  bgj  = bj * g_val[j];
                    const float* vj   = V_flat.data() + static_cast<size_t>(j) * Dv;
                    const float* kj   = K_flat.data() + static_cast<size_t>(j) * Dk;
                    float*       uj   = U_mat.data()  + static_cast<size_t>(j) * Dv;
                    float*       wkj  = Wk_mat.data() + static_cast<size_t>(j) * Dk;
                    for (uint32_t r = 0u; r < Dv; ++r) uj[r] = bj * vj[r];
                    for (uint32_t c = 0u; c < Dk; ++c) wkj[c] = bgj * kj[c];

                    for (uint32_t i = 0u; i < j; ++i) {
                        const float m_ji = M_tri[static_cast<size_t>(j) * N + i];
                        if (m_ji == 0.0f) continue;
                        const float* ui  = U_mat.data()  + static_cast<size_t>(i) * Dv;
                        const float* wki = Wk_mat.data() + static_cast<size_t>(i) * Dk;
                        for (uint32_t r = 0u; r < Dv; ++r) uj[r] -= m_ji * ui[r];
                        for (uint32_t c = 0u; c < Dk; ++c) wkj[c] -= m_ji * wki[c];
                    }
                }

                // Resolve rank-1 deltas `D = U - W_k @ S_head^T` (`[N, Dv]`)
                D_mat.assign(static_cast<size_t>(N) * Dv, 0.0f);
                for (uint32_t j = 0u; j < N; ++j) {
                    const float* wkj = Wk_mat.data() + static_cast<size_t>(j) * Dk;
                    const float* uj  = U_mat.data()  + static_cast<size_t>(j) * Dv;
                    float*       dj  = D_mat.data()  + static_cast<size_t>(j) * Dv;
                    for (uint32_t r = 0u; r < Dv; ++r) {
                        const float* sr = S_head.data() + static_cast<size_t>(r) * Dk;
                        float dot_sw = 0.0f;
                        for (uint32_t c = 0u; c < Dk; ++c) dot_sw += sr[c] * wkj[c];
                        dj[r] = uj[r] - dot_sw;
                    }
                }

                // Intra-chunk token outputs `o_t = g_tok * (S_head @ q_t) + sum_{i <= j_end} ratio * (k_i . q_t) * D_i`
                kq_coeff.resize(N);
                for (uint32_t u = 0u; u < C; ++u) {
                    const uint32_t t = t0 + u;
                    const uint32_t j_end = (u + 1u) * P - 1u;
                    const float* qt = q_seq + (static_cast<size_t>(t) * H + h) * Dk;
                    float*       ot = out_seq + (static_cast<size_t>(t) * H + h) * Dv;

                    for (uint32_t i = 0u; i <= j_end; ++i) {
                        if (zero_epoch[i] != zero_epoch[j_end]) {
                            kq_coeff[i] = 0.0f;
                            continue;
                        }
                        const float* ki = K_flat.data() + static_cast<size_t>(i) * Dk;
                        float kq = 0.0f;
                        for (uint32_t c = 0u; c < Dk; ++c) kq += ki[c] * qt[c];
                        kq_coeff[i] = static_cast<float>(std::exp(log_g[j_end] - log_g[i])) * kq;
                    }

                    const float g_t = (zero_epoch[j_end] == 0u) ? g_val[j_end] : 0.0f;
                    for (uint32_t r = 0u; r < Dv; ++r) {
                        const float* sr = S_head.data() + static_cast<size_t>(r) * Dk;
                        float acc = 0.0f;
                        if (g_t != 0.0f) {
                            float sq = 0.0f;
                            for (uint32_t c = 0u; c < Dk; ++c) sq += sr[c] * qt[c];
                            acc = g_t * sq;
                        }
                        for (uint32_t i = 0u; i <= j_end; ++i) {
                            acc += kq_coeff[i] * D_mat[static_cast<size_t>(i) * Dv + r];
                        }
                        ot[r] = acc;
                    }
                }

                // Update `S_head` to chunk end
                const uint32_t j_last = N - 1u;
                const float g_end = (zero_epoch[j_last] == 0u) ? g_val[j_last] : 0.0f;
                for (size_t i = 0u; i < state_sz; ++i) S_head[i] *= g_end;
                for (uint32_t i = 0u; i < N; ++i) {
                    if (zero_epoch[i] != zero_epoch[j_last]) continue;
                    const float dec_i = static_cast<float>(std::exp(log_g[j_last] - log_g[i]));
                    const float* ki = K_flat.data() + static_cast<size_t>(i) * Dk;
                    const float* di = D_mat.data()  + static_cast<size_t>(i) * Dv;
                    for (uint32_t r = 0u; r < Dv; ++r) {
                        const float sd = dec_i * di[r];
                        float* sr = S_head.data() + static_cast<size_t>(r) * Dk;
                        for (uint32_t c = 0u; c < Dk; ++c) {
                            sr[c] += sd * ki[c];
                        }
                    }
                }
            }

            std::copy_n(S_head.data(), state_sz, s_final + static_cast<size_t>(h) * state_sz);
        }
    });
}

void gdp_p3_forward(
    gpu::Stream& stream,
    const float* q_seq,
    const float* k_seq,
    const float* v_seq,
    const float* beta_seq,
    const float* decay_seq,
    const float* s_init,
    float*       out_seq,
    float*       s_final,
    uint32_t     T,
    uint32_t     H,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     P
) {
    if (T >= 128u) {
        gdp_p3_chunk64_wy_forward(stream, q_seq, k_seq, v_seq, beta_seq, decay_seq, s_init, out_seq, s_final, T, H, Dk, Dv, P);
        return;
    }
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
    const auto native_st = stream.native_handle();
#endif
    stream.enqueue([=]() {
        if (T == 0u) {
            if (s_final != s_init) {
                std::copy_n(s_init, static_cast<size_t>(H) * Dv * Dk, s_final);
            }
            return;
        }
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
        if (gdp_p3_device_scan(native_st, q_seq, k_seq, v_seq, beta_seq, decay_seq,
                               s_init, out_seq, s_final, T, H, Dk, Dv, P)) {
            return;
        }
        // fall through to the host scan (shape not supported, or CUDA failure counted
        // in gpu::device_fallbacks())
#endif
        // Row-decoupled `[8, 128]` register-tile scan (or smaller `Dv` tile on compact fixtures)
        const uint32_t tile_v = (Dv >= 8u && (Dv % 8u == 0u)) ? 8u : Dv;
        for (uint32_t h = 0u; h < H; ++h) {
            const float* s_init_h  = s_init  + static_cast<size_t>(h) * Dv * Dk;
            float*       s_final_h = s_final + static_cast<size_t>(h) * Dv * Dk;
            for (uint32_t v_off = 0u; v_off < Dv; v_off += tile_v) {
                gdp_p3_row_tile_cpu(
                    q_seq, k_seq, v_seq, beta_seq, decay_seq,
                    s_init_h, out_seq, s_final_h,
                    T, h, H, Dk, Dv, P, v_off, tile_v
                );
            }
        }
    });
}

void gdp_mamba2_gated_rmsnorm_wo(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const GdpLayerParams& params,
    const float*          o_heads,
    const float*          proj_in,
    float*                u_gated_scratch,
    float*                out_dim,
    uint32_t              M,
    const uint8_t*        active_mask,
    const uint8_t*        e8p_table,
    const CodecOps*       codec_ops
) {
    stream.enqueue([=, &cfg, &params]() {
        const uint32_t H         = cfg.gdp_heads;
        const uint32_t Dv        = cfg.gdp_dv;
        const uint32_t gate_dim  = cfg.gdp_gate_dim();
        const uint32_t conv_ch   = cfg.gdp_conv_channels();
        const uint32_t fused_dim = cfg.gdp_fused_in_dim();
        const uint32_t dim       = cfg.dim;
        const float    eps       = cfg.rms_eps;

        std::vector<float> tmp(Dv, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            float* um = u_gated_scratch + static_cast<size_t>(m) * gate_dim;
            float* ym = out_dim         + static_cast<size_t>(m) * dim;
            if (active_mask != nullptr && active_mask[m] == 0u) {
                std::fill_n(um, gate_dim, 0.0f);
                std::fill_n(ym, dim, 0.0f);
                continue;
            }
            const float* om = o_heads + static_cast<size_t>(m) * gate_dim;
            const float* zm = proj_in + static_cast<size_t>(m) * fused_dim + conv_ch;
            for (uint32_t h = 0u; h < H; ++h) {
                const float* oh = om + h * Dv;
                const float* zh = zm + h * Dv;
                float*       uh = um + h * Dv;
                float mean_sq = 0.0f;
                for (uint32_t i = 0u; i < Dv; ++i) {
                    const float g = oh[i] * silu_f32(zh[i]);
                    tmp[i] = g;
                    mean_sq += g * g;
                }
                mean_sq /= static_cast<float>(Dv);
                const float inv_rms = 1.0f / std::sqrt(mean_sq + eps);
                for (uint32_t i = 0u; i < Dv; ++i) {
                    const float nw = (h * Dv + i < params.o_norm.size()) ? params.o_norm[h * Dv + i] : 1.0f;
                    uh[i] = tmp[i] * inv_rms * nw;
                }
            }
            for (uint32_t n = 0u; n < dim; ++n) {
                ym[n] = quantized_dot_row(params.wo, n, um, e8p_table, codec_ops);
            }
        }
    });
}

void gdp_commit_lazy(
    gpu::Stream&        compute_stream,
    gpu::Stream&        aux_commit_stream,
    GdpLayerState&      state,
    GdpLazyCommitToken& token
) {
    gpu::Event ev_ready;
    compute_stream.record(ev_ready);
    aux_commit_stream.wait_event(ev_ready);
    aux_commit_stream.enqueue([&state]() {
        std::copy(state.s_pending.begin(), state.s_pending.end(), state.s_state.begin());
        std::copy(state.conv_pending.begin(), state.conv_pending.end(), state.conv_state.begin());
    });
    aux_commit_stream.record(token.done_event);
    token.pending = true;
}

void gdp_sublayer_forward(
    gpu::Stream&          compute_stream,
    gpu::Stream*          aux_commit_stream,
    const ModelConfig&    cfg,
    const GdpLayerParams& params,
    GdpLayerState* const* slot_states,
    const int32_t*        row_slots,
    uint32_t              layer_idx,
    const float*          x_mix,
    float*                u_mix,
    GdpWorkspace&         ws,
    uint32_t              M,
    bool                  single_slot_contiguous,
    const uint8_t*        active_mask,
    const int8_t*         conv4_taps_flat,
    GdpLazyCommitToken*   lazy_token,
    const uint8_t*        e8p_table,
    const CodecOps*       codec_ops
) {
    (void)layer_idx;
    if (M == 0u) return;
    ws.ensure(M, cfg);

    if (single_slot_contiguous) {
        GdpLayerState* st = slot_states[0];
        if (st == nullptr) return;
        gdp_fused_in_proj(compute_stream, cfg, params, x_mix, ws.proj.data(), M, active_mask, e8p_table, codec_ops);
        gdp_conv1d_silu_l2_prep(
            compute_stream, cfg, params, ws.proj.data(), st->conv_state.data(),
            ws.q_norm.data(), ws.k_norm.data(), ws.v_conv.data(),
            ws.beta.data(), ws.decay.data(), st->conv_pending.data(),
            M, conv4_taps_flat, active_mask
        );
        gdp_p3_forward(
            compute_stream,
            ws.q_norm.data(), ws.k_norm.data(), ws.v_conv.data(),
            ws.beta.data(), ws.decay.data(),
            st->s_state.data(), ws.o_heads.data(), st->s_pending.data(),
            M, cfg.gdp_heads, cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_householder_p
        );
        gdp_mamba2_gated_rmsnorm_wo(
            compute_stream, cfg, params, ws.o_heads.data(), ws.proj.data(),
            ws.u_gated.data(), u_mix, M, active_mask, e8p_table, codec_ops
        );
        if (aux_commit_stream != nullptr && lazy_token != nullptr) {
            gdp_commit_lazy(compute_stream, *aux_commit_stream, *st, *lazy_token);
        } else {
            compute_stream.enqueue([st]() {
                std::copy(st->s_pending.begin(), st->s_pending.end(), st->s_state.begin());
                std::copy(st->conv_pending.begin(), st->conv_pending.end(), st->conv_state.begin());
            });
        }
        return;
    }

    // Ragged multi-slot `C1..C8` window: each row updates ONLY its own slot (`row_slots[r]`)
    // in ascending row order so multiple tokens of the same slot (short-prompt folding) stay
    // bit-for-bit identical to single-slot sequential decode.
    gdp_fused_in_proj(compute_stream, cfg, params, x_mix, ws.proj.data(), M, active_mask, e8p_table, codec_ops);

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
    const auto native_st = compute_stream.native_handle();
#endif
    compute_stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t q_dim     = cfg.gdp_q_dim();
        const uint32_t k_dim     = cfg.gdp_k_dim();
        const uint32_t v_dim     = cfg.gdp_v_dim();
        const uint32_t conv_ch   = cfg.gdp_conv_channels();
        const uint32_t H         = cfg.gdp_heads;
        const uint32_t Dk        = cfg.gdp_dk;
        const uint32_t Dv        = cfg.gdp_dv;
        const uint32_t P         = cfg.gdp_householder_p;
        const uint32_t fused_dim = cfg.gdp_fused_in_dim();

        // Track distinct slots touched in this window to initialize `pending` from `state` once
        std::array<GdpLayerState*, kMaxBatchVerifyRows> touched{};
        uint32_t n_touched = 0u;
        auto is_touched = [&](GdpLayerState* ptr) -> bool {
            for (uint32_t i = 0u; i < n_touched; ++i) {
                if (touched[i] == ptr) return true;
            }
            return false;
        };

        for (uint32_t r = 0u; r < M; ++r) {
            float* qr = ws.q_norm.data()  + static_cast<size_t>(r) * q_dim;
            float* kr = ws.k_norm.data()  + static_cast<size_t>(r) * k_dim;
            float* vr = ws.v_conv.data()  + static_cast<size_t>(r) * v_dim;
            float* br = ws.beta.data()    + static_cast<size_t>(r) * H * P;
            float* dr = ws.decay.data()   + static_cast<size_t>(r) * H;
            float* orow = ws.o_heads.data() + static_cast<size_t>(r) * H * Dv;

            const bool row_active = (active_mask == nullptr || active_mask[r] != 0u) &&
                                    (row_slots == nullptr || row_slots[r] >= 0) &&
                                    (slot_states[r] != nullptr);
            if (!row_active) {
                std::fill_n(qr, q_dim, 0.0f);
                std::fill_n(kr, k_dim, 0.0f);
                std::fill_n(vr, v_dim, 0.0f);
                std::fill_n(br, H * P, 0.0f);
                std::fill_n(dr, H, 1.0f);
                std::fill_n(orow, H * Dv, 0.0f);
                continue;
            }

            GdpLayerState* st = slot_states[r];
            if (!is_touched(st)) {
                std::copy(st->s_state.begin(), st->s_state.end(), st->s_pending.begin());
                std::copy(st->conv_state.begin(), st->conv_state.end(), st->conv_pending.begin());
                touched[n_touched++] = st;
            }

            const float* proj_row = ws.proj.data() + static_cast<size_t>(r) * fused_dim;
            // Single-step conv1d against `st->conv_pending` (using 3 historical taps)
            gdp_conv1d_row_cpu(
                cfg, params, proj_row, proj_row,
                st->conv_pending.data(), 0u, nullptr, qr, kr, vr, br, dr
            );
            // Advance `st->conv_pending` by 1 token
            for (uint32_t c = 0u; c < conv_ch; ++c) {
                float* cp = st->conv_pending.data() + static_cast<size_t>(c) * 3u;
                cp[0] = cp[1];
                cp[1] = cp[2];
                cp[2] = proj_row[c];
            }

            // Single-step row-decoupled `[8, 128]` GDP P=3 update in `st->s_pending`
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
            // Same device kernel as the single-slot path (T = 1, in place), so a slot
            // decoded alone and the same slot inside a C1..C8 window stay bit-identical.
            if (gdp_p3_device_scan(native_st, qr, kr, vr, br, dr,
                                   st->s_pending.data(), orow, st->s_pending.data(),
                                   1u, H, Dk, Dv, P)) {
                continue;
            }
#endif
            const uint32_t tile_v = (Dv >= 8u && (Dv % 8u == 0u)) ? 8u : Dv;
            for (uint32_t h = 0u; h < H; ++h) {
                float* sh = st->s_pending.data() + static_cast<size_t>(h) * Dv * Dk;
                for (uint32_t v_off = 0u; v_off < Dv; v_off += tile_v) {
                    gdp_p3_row_tile_cpu(
                        qr, kr, vr, br, dr, sh, orow, sh,
                        1u, h, H, Dk, Dv, P, v_off, tile_v
                    );
                }
            }
        }
    });

    gdp_mamba2_gated_rmsnorm_wo(
        compute_stream, cfg, params, ws.o_heads.data(), ws.proj.data(),
        ws.u_gated.data(), u_mix, M, active_mask, e8p_table, codec_ops
    );

    if (aux_commit_stream != nullptr && lazy_token != nullptr) {
        gpu::Event ev_ready;
        compute_stream.record(ev_ready);
        aux_commit_stream->wait_event(ev_ready);
        aux_commit_stream->enqueue([=]() {
            std::array<GdpLayerState*, kMaxBatchVerifyRows> committed{};
            uint32_t n_committed = 0u;
            for (uint32_t r = 0u; r < M; ++r) {
                if (active_mask != nullptr && active_mask[r] == 0u) continue;
                if (row_slots != nullptr && row_slots[r] < 0) continue;
                GdpLayerState* st = slot_states[r];
                if (st == nullptr) continue;
                bool dup = false;
                for (uint32_t i = 0u; i < n_committed; ++i) {
                    if (committed[i] == st) { dup = true; break; }
                }
                if (dup) continue;
                committed[n_committed++] = st;
                std::copy(st->s_pending.begin(), st->s_pending.end(), st->s_state.begin());
                std::copy(st->conv_pending.begin(), st->conv_pending.end(), st->conv_state.begin());
            }
        });
        aux_commit_stream->record(lazy_token->done_event);
        lazy_token->pending = true;
    } else {
        compute_stream.enqueue([=]() {
            std::array<GdpLayerState*, kMaxBatchVerifyRows> committed{};
            uint32_t n_committed = 0u;
            for (uint32_t r = 0u; r < M; ++r) {
                if (active_mask != nullptr && active_mask[r] == 0u) continue;
                if (row_slots != nullptr && row_slots[r] < 0) continue;
                GdpLayerState* st = slot_states[r];
                if (st == nullptr) continue;
                bool dup = false;
                for (uint32_t i = 0u; i < n_committed; ++i) {
                    if (committed[i] == st) { dup = true; break; }
                }
                if (dup) continue;
                committed[n_committed++] = st;
                std::copy(st->s_pending.begin(), st->s_pending.end(), st->s_state.begin());
                std::copy(st->conv_pending.begin(), st->conv_pending.end(), st->conv_state.begin());
            }
        });
    }
}

uint64_t sanitize_gdp_warmup_state(
    GdpSlotState& slot_state,
    float*        workspace_buf,
    size_t        workspace_len,
    bool          zero_state
) noexcept {
    uint64_t sanitized = 0u;
    auto clean_vec = [&](std::vector<float>& v) {
        if (zero_state) {
            for (float& x : v) {
                if (!std::isfinite(x)) ++sanitized;
                x = 0.0f;
            }
        } else {
            for (float& x : v) {
                if (!std::isfinite(x)) {
                    x = 0.0f;
                    ++sanitized;
                }
            }
        }
    };
    for (auto& layer : slot_state.layers) {
        clean_vec(layer.s_state);
        clean_vec(layer.conv_state);
        clean_vec(layer.s_pending);
        clean_vec(layer.conv_pending);
    }
    if (workspace_buf != nullptr && workspace_len > 0u) {
        for (size_t i = 0u; i < workspace_len; ++i) {
            if (zero_state || !std::isfinite(workspace_buf[i])) {
                if (!std::isfinite(workspace_buf[i])) ++sanitized;
                workspace_buf[i] = 0.0f;
            }
        }
    }
    return sanitized;
}

void zero_pad_rows(
    gpu::Stream& stream,
    float*       buf,
    uint32_t     active_rows,
    uint32_t     total_rows,
    uint32_t     row_stride
) {
    stream.enqueue([=]() {
        if (buf == nullptr || active_rows >= total_rows || row_stride == 0u) return;
        const size_t start = static_cast<size_t>(active_rows) * row_stride;
        const size_t count = static_cast<size_t>(total_rows - active_rows) * row_stride;
        std::fill_n(buf + start, count, 0.0f);
    });
}

} // namespace strata::nemochonk
