// =============================================================================
// engine/src/nemochonk/sycl/nemochonk_sy_k_gdp.cpp
//
// Gated DeltaProduct (GDP P=3 Householder) kernels on Intel SYCL (SG16):
//   - Fused conv1d(k=4) + SiLU + L2_norm + conv_hist update
//   - 4 SG16 sub-groups (64 work-items) per [8, 128] GDP P=3 tile using
//     `sycl::reduce_over_group` (each SG16 owns 2 rows x 128 keys = 8 floats/lane)
//   - Mamba2 post-SiLU gated RMSNorm (rmsnorm(o, w, eps) * silu(g))
// =============================================================================

#include "nemochonk_sy.hpp"

namespace strata::nemochonk::sy {

void sy_gdp_conv_silu_l2norm(const float* proj, const float* conv_w, float* conv_hist,
                             float* q_out, float* k_out, float* v_out,
                             int N, int H, int dk, int dv, int P, int proj_stride,
                             bool update_hist, cudaStream_t s) {
    // 128 work-items (8 SG16 sub-groups) per (token, head)
    constexpr int kThreads = 128;
    constexpr int kNumSg = kThreads / kSg; // 8 SG16 sub-groups
    launch_sg16(s, N * H, kThreads, kNumSg * sizeof(float), [=](Blk b, char* smemp) {
        float* sm = reinterpret_cast<float*>(smemp);
        const int t = b.bid() % N;
        const int h = b.bid() / N;
        const int tid = b.tid();
        if (tid >= dk) return;

        const int q_dim = H * dk;
        const int k_dim = H * P * dk;

        auto group_sum = [&](float val) -> float {
            const float part = sycl::reduce_over_group(b.it.get_sub_group(), val, sycl::plus<float>());
            if (b.lane() == 0) sm[b.sg_id()] = part;
            b.sync();
            float tot = 0.0f;
            for (int i = 0; i < kNumSg; ++i) tot += sm[i];
            b.sync();
            return tot;
        };

        // 1. Q channel conv1d(k=4) + SiLU + L2_norm * 1/sqrt(dk)
        {
            const int c = h * dk + tid;
            const float* w = conv_w + static_cast<size_t>(c) * 4;
            float acc = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const int idx = t - 3 + j;
                const float x = (idx >= 0)
                    ? proj[static_cast<size_t>(idx) * proj_stride + c]
                    : conv_hist[static_cast<size_t>(c) * 3 + (3 + idx)];
                acc += w[j] * x;
            }
            const float yq = siluf(acc);
            const float n2 = group_sum(yq * yq);
            const float inv = sycl::rsqrt(n2 + 1e-6f) * sycl::rsqrt(static_cast<float>(dk));
            q_out[(static_cast<size_t>(t) * H + h) * dk + tid] = yq * inv;
        }

        // 2. Householder K channels (p = 0..P-1)
        for (int p = 0; p < P; ++p) {
            const int c = q_dim + (h * P + p) * dk + tid;
            const float* w = conv_w + static_cast<size_t>(c) * 4;
            float acc = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const int idx = t - 3 + j;
                const float x = (idx >= 0)
                    ? proj[static_cast<size_t>(idx) * proj_stride + c]
                    : conv_hist[static_cast<size_t>(c) * 3 + (3 + idx)];
                acc += w[j] * x;
            }
            const float yk = siluf(acc);
            const float n2 = group_sum(yk * yk);
            const float inv = sycl::rsqrt(n2 + 1e-6f);
            k_out[((static_cast<size_t>(t) * H + h) * P + p) * dk + tid] = yk * inv;
        }

        // 3. Value channels (p = 0..P-1, dv = 64)
        if (tid < dv) {
            for (int p = 0; p < P; ++p) {
                const int c = q_dim + k_dim + (h * P + p) * dv + tid;
                const float* w = conv_w + static_cast<size_t>(c) * 4;
                float acc = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const int idx = t - 3 + j;
                    const float x = (idx >= 0)
                        ? proj[static_cast<size_t>(idx) * proj_stride + c]
                        : conv_hist[static_cast<size_t>(c) * 3 + (3 + idx)];
                    acc += w[j] * x;
                }
                v_out[((static_cast<size_t>(t) * H + h) * P + p) * dv + tid] = siluf(acc);
            }
        }

        if (update_hist && t == N - 1) {
            const int c_q = h * dk + tid;
            for (int j = 0; j < 3; ++j) {
                const int idx = N - 3 + j;
                conv_hist[static_cast<size_t>(c_q) * 3 + j] =
                    (idx >= 0) ? proj[static_cast<size_t>(idx) * proj_stride + c_q]
                               : conv_hist[static_cast<size_t>(c_q) * 3 + (3 + idx)];
            }
            for (int p = 0; p < P; ++p) {
                const int c_k = q_dim + (h * P + p) * dk + tid;
                for (int j = 0; j < 3; ++j) {
                    const int idx = N - 3 + j;
                    conv_hist[static_cast<size_t>(c_k) * 3 + j] =
                        (idx >= 0) ? proj[static_cast<size_t>(idx) * proj_stride + c_k]
                                   : conv_hist[static_cast<size_t>(c_k) * 3 + (3 + idx)];
                }
                if (tid < dv) {
                    const int c_v = q_dim + k_dim + (h * P + p) * dv + tid;
                    for (int j = 0; j < 3; ++j) {
                        const int idx = N - 3 + j;
                        conv_hist[static_cast<size_t>(c_v) * 3 + j] =
                            (idx >= 0) ? proj[static_cast<size_t>(idx) * proj_stride + c_v]
                                       : conv_hist[static_cast<size_t>(c_v) * 3 + (3 + idx)];
                    }
                }
            }
        }
    });
}

void sy_gdp_p3_scan_and_norm(float* S_state, const float* q_in, const float* k_in, const float* v_in,
                             const float* f_gate, const float* beta_raw, const float* A_log,
                             const float* dt_bias, const float* g_raw, const float* o_norm_w,
                             float* y_out, int N, int H, int dk, int dv, int P,
                             float lower_bound, float eps, cudaStream_t s) {
    // 4 SG16 sub-groups (64 work-items) per [8, 128] tile:
    // Each SG16 owns 2 value rows x 128 key cols (8 k-elements per lane across 16 lanes).
    const int v_tiles = dv / 8;
    const int wg_count = H * v_tiles;

    launch_sg16(s, wg_count, 64, 16 * sizeof(float), [=](Blk b, char* smemp) {
        float* s_o = reinterpret_cast<float*>(smemp); // [8] tile outputs for Mamba2 gated RMSNorm
        const int h = b.bid() / v_tiles;
        const int v_tile = b.bid() % v_tiles;
        const int v0 = v_tile * 8;
        const int sg = b.sg_id();  // 0..3
        const int lane = b.lane(); // 0..15
        const int k_base = lane * 8;
        const int row0 = v0 + sg * 2 + 0;
        const int row1 = v0 + sg * 2 + 1;

        float* Sh0 = S_state + (static_cast<size_t>(h) * dv + row0) * dk;
        float* Sh1 = S_state + (static_cast<size_t>(h) * dv + row1) * dk;

        float s0[8], s1[8];
        for (int j = 0; j < 8; ++j) {
            s0[j] = Sh0[k_base + j];
            s1[j] = Sh1[k_base + j];
        }

        const float a_exp = sycl::exp(A_log[h]);
        const float h_dt = dt_bias[h];
        auto sub_group = b.it.get_sub_group();

        for (int t = 0; t < N; ++t) {
            const float decay = sycl::exp(lower_bound * sigmoidf(a_exp * (f_gate[static_cast<size_t>(t) * H + h] + h_dt)));
            for (int j = 0; j < 8; ++j) {
                s0[j] *= decay;
                s1[j] *= decay;
            }

            // P = 3 Householder delta steps via sycl::reduce_over_group (SG16)
            for (int p = 0; p < P; ++p) {
                const float* kp = k_in + ((static_cast<size_t>(t) * H + h) * P + p) * dk + k_base;
                const float beta = sigmoidf(beta_raw[(static_cast<size_t>(t) * H + h) * P + p]);
                const float* vp = v_in + ((static_cast<size_t>(t) * H + h) * P + p) * dv;

                float kv[8];
                float dot0 = 0.0f, dot1 = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    kv[j] = kp[j];
                    dot0 += s0[j] * kv[j];
                    dot1 += s1[j] * kv[j];
                }
                const float pred0 = sycl::reduce_over_group(sub_group, dot0, sycl::plus<float>());
                const float pred1 = sycl::reduce_over_group(sub_group, dot1, sycl::plus<float>());
                const float d0 = beta * (vp[row0] - pred0);
                const float d1 = beta * (vp[row1] - pred1);
                for (int j = 0; j < 8; ++j) {
                    s0[j] += kv[j] * d0;
                    s1[j] += kv[j] * d1;
                }
            }

            // Query readout via sycl::reduce_over_group
            const float* qp = q_in + (static_cast<size_t>(t) * H + h) * dk + k_base;
            float qdot0 = 0.0f, qdot1 = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const float qv = qp[j];
                qdot0 += s0[j] * qv;
                qdot1 += s1[j] * qv;
            }
            const float out0 = sycl::reduce_over_group(sub_group, qdot0, sycl::plus<float>());
            const float out1 = sycl::reduce_over_group(sub_group, qdot1, sycl::plus<float>());
            if (lane == 0) {
                s_o[sg * 2 + 0] = out0;
                s_o[sg * 2 + 1] = out1;
            }
            b.sync();

            // Write pre-norm tile output; final Mamba2 gated RMSNorm across dv=64 follows cleanly
            if (b.tid() < 8) {
                const int r = b.tid();
                const size_t out_idx = (static_cast<size_t>(t) * H + h) * dv + v0 + r;
                y_out[out_idx] = s_o[r];
            }
            b.sync();
        }

        for (int j = 0; j < 8; ++j) {
            Sh0[k_base + j] = s0[j];
            Sh1[k_base + j] = s1[j];
        }
    });

    // Mamba2 post-SiLU gated RMSNorm over full head dimension dv=64 (4 SG16 sub-groups)
    launch_sg16(s, N * H, 64, 4 * sizeof(float), [=](Blk b, char* smemp) {
        float* sm = reinterpret_cast<float*>(smemp);
        const int t = b.bid() % N;
        const int h = b.bid() / N;
        const int tid = b.tid();
        if (tid >= dv) return;

        const size_t off = (static_cast<size_t>(t) * H + h) * dv + tid;
        const float v = y_out[off];
        const float part = sycl::reduce_over_group(b.it.get_sub_group(), v * v, sycl::plus<float>());
        if (b.lane() == 0) sm[b.sg_id()] = part;
        b.sync();
        const float ss = sm[0] + sm[1] + sm[2] + sm[3];
        const float inv_rms = sycl::rsqrt(ss / static_cast<float>(dv) + eps);
        y_out[off] = (v * inv_rms * o_norm_w[tid]) * siluf(g_raw[off]);
    });
}

} // namespace strata::nemochonk::sy
