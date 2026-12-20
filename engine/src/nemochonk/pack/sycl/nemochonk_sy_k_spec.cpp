// =============================================================================
// engine/src/nemochonk/sycl/nemochonk_sy_k_spec.cpp
//
// Speculative Decoding (DMTP-5) & Split 4b+4b Bitplane LM Head on SYCL (SG16):
//   - Level Zero `command_graph` DMTP-5 LoRA drafter (M=1 + M=4 rank-64 LoRA)
//   - 32K + dynamic_ctx_rows MXFP4 draft head (using GRF select_from_group LUT)
//   - 5.75 MiB anchor-immutable GDP rank-3 delta ring verify & O(1) commit
//   - 64 B Philox-4x32-10 on-GPU stochastic LiteTree verifier
//   - Split 4b+4b Cauchy-Schwarz Bitplane LM Head Pass-1 & Pass-2
// =============================================================================

#include "nemochonk_sy.hpp"

#include <cstring>

namespace strata::nemochonk::sy {
namespace {

inline float philox4x32_10_u01(uint64_t seed, uint64_t ctr, uint32_t stream) {
    uint32_t c0 = static_cast<uint32_t>(ctr);
    uint32_t c1 = static_cast<uint32_t>(ctr >> 32);
    uint32_t c2 = stream;
    uint32_t c3 = 0x5BD1E995u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n1 = static_cast<uint32_t>(p1);
        const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        const uint32_t n3 = static_cast<uint32_t>(p0);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

} // namespace

// -----------------------------------------------------------------------------
// 1. Split 4b+4b Cauchy-Schwarz Bitplane LM Head Pass-1 & Pass-2 (SG16)
// -----------------------------------------------------------------------------
void sy_lm_head_bitplane_pass1_pass2(const uint8_t* W_hi, const uint8_t* W_lo,
                                     const float* row_scale, const float* lo_scale,
                                     const float* cs_err_norm, const float* x,
                                     float x_l2_norm, float tau_bound, int* surv_ids,
                                     float* surv_hi, uint32_t* surv_count, float* out_logits,
                                     int V, int D, int max_surv, cudaStream_t s) {
    // Pass-1: 4 SG16 sub-groups (64 work-items) -> 4 vocab rows per workgroup
    const int gx1 = (V + 3) / 4;
    launch_sg16(s, gx1, 64, 0, [=](Blk b, char*) {
        const int row = b.bid() * 4 + b.sg_id();
        if (row >= V) return;
        const int lane = b.lane(); // 0..15
        const uint8_t* rp = W_hi + static_cast<size_t>(row) * (D >> 1);

        float dot_hi = 0.0f;
        for (int k = lane * 8; k < D; k += 128) {
            const uint32_t p = ld32_u16(rp + (k >> 1));
            for (int j = 0; j < 8; ++j) {
                const float w_hi = static_cast<float>((p >> (4 * j)) & 0xFu) - 8.0f;
                dot_hi += w_hi * x[k + j];
            }
        }
        dot_hi = b.sg_sum(dot_hi) * row_scale[row];
        if (lane == 0) {
            const float ub = dot_hi + x_l2_norm * cs_err_norm[row];
            if (ub >= tau_bound) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::device,
                                 sycl::access::address_space::global_space> cnt(*surv_count);
                const uint32_t slot = cnt.fetch_add(1u);
                if (static_cast<int>(slot) < max_surv) {
                    surv_ids[slot] = row;
                    surv_hi[slot] = dot_hi;
                }
            }
        }
    });

    // Pass-2: refine surviving rows with W_lo
    const int gx2 = (max_surv + 3) / 4;
    launch_sg16(s, gx2, 64, 0, [=](Blk b, char*) {
        const int n_surv = sycl::min(static_cast<int>(*surv_count), max_surv);
        const int idx = b.bid() * 4 + b.sg_id();
        if (idx >= n_surv) return;
        const int lane = b.lane();
        const int row = surv_ids[idx];
        const uint8_t* rp = W_lo + static_cast<size_t>(row) * (D >> 1);

        float dot_lo = 0.0f;
        for (int k = lane * 8; k < D; k += 128) {
            const uint32_t p = ld32_u16(rp + (k >> 1));
            for (int j = 0; j < 8; ++j) {
                const float w_lo = static_cast<float>((p >> (4 * j)) & 0xFu) - 7.5f;
                dot_lo += w_lo * x[k + j];
            }
        }
        dot_lo = b.sg_sum(dot_lo) * lo_scale[row];
        if (lane == 0) {
            out_logits[idx] = surv_hi[idx] + dot_lo;
        }
    });
}

// -----------------------------------------------------------------------------
// 2. DMTP-5 Draft + MXFP4 Screen + 5.75 MiB GDP Delta Ring Verify/Commit + Philox Verify
//    Designed for capture & replay inside Level Zero `command_graph`.
// -----------------------------------------------------------------------------
void sy_dmtp5_lora_screen_verify_commit(const float* h_anchor, const float* emb_toks,
                                        const float* lora_A, const float* lora_B,
                                        const float* base_proj, float* h_draft_out,
                                        const uint8_t* W_e2m1, const uint8_t* W_ue8m0,
                                        const float* dyn_rows, float* screen_logits,
                                        float* S_anchor, const float* q_node, const float* k_node,
                                        const float* v_node, const float* decay_node,
                                        const float* beta_node, sycl::half* ring_k, sycl::half* ring_d,
                                        float* ring_decay, float* o_verify,
                                        int* rec_out_64b, const int* draft_ids, const int* tree_parents,
                                        const float* target_tv, const int* target_ti,
                                        const float* draft_qp, int D, int M_slots, int lora_rank,
                                        float lora_scale, int screen_vocab, int dyn_count,
                                        int n_nodes, int H, int dk, int dv, int K_topk,
                                        float temp, uint64_t seed, cudaStream_t s) {
    // Stage 1: M=4 rank-64 LoRA continuation slots (SG16)
    const int n_d_blk = (D + 127) / 128;
    launch_sg16(s, M_slots * n_d_blk, 128, (64 + 8) * sizeof(float), [=](Blk b, char* smemp) {
        float* sz = reinterpret_cast<float*>(smemp);
        float* sm = sz + 64;
        const int slot = b.bid() / n_d_blk;
        const int d_out = (b.bid() % n_d_blk) * 128 + b.tid();
        const int tid = b.tid();

        for (int r = 0; r < lora_rank; ++r) {
            const float* ar = lora_A + (static_cast<size_t>(slot) * lora_rank + r) * D;
            const float* er = emb_toks + static_cast<size_t>(slot) * D;
            float acc = 0.0f;
            for (int d = tid; d < D; d += 128) acc += ar[d] * (h_anchor[d] + er[d]);
            const float part = b.sg_sum(acc);
            if (b.lane() == 0) sm[b.sg_id()] = part;
            b.sync();
            if (tid == 0) {
                float tot = 0.0f;
                for (int sg = 0; sg < 8; ++sg) tot += sm[sg];
                sz[r] = tot;
            }
            b.sync();
        }
        if (d_out < D) {
            const float* br = lora_B + (static_cast<size_t>(slot) * D + d_out) * lora_rank;
            float delta = 0.0f;
            for (int r = 0; r < lora_rank; ++r) delta += br[r] * sz[r];
            h_draft_out[static_cast<size_t>(slot) * D + d_out] = base_proj[d_out] + lora_scale * delta;
        }
    });

    // Stage 2: 32K + dynamic_ctx_rows MXFP4 draft screening head (using 1-cycle GRF select_from_group LUT)
    const int total_screen_rows = screen_vocab + dyn_count;
    const int gx_scr = (total_screen_rows + 3) / 4;
    launch_sg16(s, gx_scr * M_slots, 64, 0, [=](Blk b, char*) {
        auto sg = b.it.get_sub_group();
        const int lane = b.lane(); // 0..15
        const int8_t lut_val = kMxfp4DoubledInt8Lut[lane];

        const int row = (b.bid() % gx_scr) * 4 + b.sg_id();
        const int tok = b.bid() / gx_scr;
        if (row >= total_screen_rows || tok >= M_slots) return;

        const float* xr = h_draft_out + static_cast<size_t>(tok) * D;
        float acc = 0.0f;
        if (row < screen_vocab) {
            const int nblk32 = D >> 5;
            const uint8_t* rq = W_e2m1 + static_cast<size_t>(row) * (D >> 1);
            const uint8_t* rs = W_ue8m0 + static_cast<size_t>(row) * nblk32;
            for (int kb = 0; kb < nblk32; ++kb) {
                const float sc = 0.5f * ue8m0_to_f32(rs[kb]);
                const uint8_t packed = rq[kb * 16 + lane];
                const int8_t w0 = sycl::select_from_group(sg, lut_val, packed & 0xFu);
                const int8_t w1 = sycl::select_from_group(sg, lut_val, (packed >> 4) & 0xFu);
                const float dot32 = static_cast<float>(w0) * xr[kb * 32 + lane * 2 + 0]
                                  + static_cast<float>(w1) * xr[kb * 32 + lane * 2 + 1];
                acc += sc * b.sg_sum(dot32);
            }
        } else {
            const float* wr = dyn_rows + static_cast<size_t>(row - screen_vocab) * D;
            float part = 0.0f;
            for (int d = lane; d < D; d += 16) part += wr[d] * xr[d];
            acc = b.sg_sum(part);
        }
        if (lane == 0) screen_logits[static_cast<size_t>(tok) * total_screen_rows + row] = acc;
    });

    // Stage 3: Anchor-immutable 5.75 MiB GDP rank-3 delta ring verify (SG16)
    const int v_tiles = dv / 8;
    launch_sg16(s, n_nodes * H * v_tiles, 64, 0, [=](Blk b, char*) {
        const int v_tile = b.bid() % v_tiles;
        const int tmp = b.bid() / v_tiles;
        const int h = tmp % H;
        const int node = tmp / H;
        const int v0 = v_tile * 8;
        const int sg_i = b.sg_id();
        const int lane = b.lane();
        const int k_base = lane * 8;
        const int row0 = v0 + sg_i * 2 + 0;
        const int row1 = v0 + sg_i * 2 + 1;

        const float decay = decay_node[static_cast<size_t>(node) * H + h];
        if (v0 == 0 && sg_i == 0 && lane == 0) ring_decay[static_cast<size_t>(node) * H + h] = decay;

        const float* Sh0 = S_anchor + (static_cast<size_t>(h) * dv + row0) * dk;
        const float* Sh1 = S_anchor + (static_cast<size_t>(h) * dv + row1) * dk;
        float s0[8], s1[8];
        for (int j = 0; j < 8; ++j) {
            s0[j] = Sh0[k_base + j] * decay;
            s1[j] = Sh1[k_base + j] * decay;
        }
        auto sub_group = b.it.get_sub_group();
        for (int p = 0; p < 3; ++p) {
            const float* kp = k_node + ((static_cast<size_t>(node) * H + h) * 3 + p) * dk + k_base;
            const float beta = sigmoidf(beta_node[(static_cast<size_t>(node) * H + h) * 3 + p]);
            const float* vp = v_node + ((static_cast<size_t>(node) * H + h) * 3 + p) * dv;
            float kv[8], d0 = 0.0f, d1 = 0.0f;
            for (int j = 0; j < 8; ++j) {
                kv[j] = kp[j];
                if (v0 == 0 && sg_i == 0) ring_k[((static_cast<size_t>(node) * H + h) * 3 + p) * dk + k_base + j] = static_cast<sycl::half>(kv[j]);
                d0 += s0[j] * kv[j];
                d1 += s1[j] * kv[j];
            }
            const float del0 = beta * (vp[row0] - sycl::reduce_over_group(sub_group, d0, sycl::plus<float>()));
            const float del1 = beta * (vp[row1] - sycl::reduce_over_group(sub_group, d1, sycl::plus<float>()));
            if (lane == 0) {
                ring_d[((static_cast<size_t>(node) * H + h) * 3 + p) * dv + row0] = static_cast<sycl::half>(del0);
                ring_d[((static_cast<size_t>(node) * H + h) * 3 + p) * dv + row1] = static_cast<sycl::half>(del1);
            }
            for (int j = 0; j < 8; ++j) {
                s0[j] += kv[j] * del0;
                s1[j] += kv[j] * del1;
            }
        }
        const float* qp = q_node + (static_cast<size_t>(node) * H + h) * dk + k_base;
        float qo0 = 0.0f, qo1 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            qo0 += s0[j] * qp[j];
            qo1 += s1[j] * qp[j];
        }
        const float f0 = sycl::reduce_over_group(sub_group, qo0, sycl::plus<float>());
        const float f1 = sycl::reduce_over_group(sub_group, qo1, sycl::plus<float>());
        if (lane == 0) {
            o_verify[(static_cast<size_t>(node) * H + h) * dv + row0] = f0;
            o_verify[(static_cast<size_t>(node) * H + h) * dv + row1] = f1;
        }
    });

    // Stage 4: 64 B Philox-4x32-10 stochastic LiteTree verifier (SG16)
    launch_sg16(s, 1, 16, 0, [=](Blk b, char*) {
        if (b.tid() != 0) return;
        uint64_t ctr = 0;
        std::memcpy(&ctr, rec_out_64b + 12, sizeof(uint64_t));
        int cur = 0, acc = 0, bonus = target_ti[0];
        if (temp <= 0.0f) {
            for (int depth = 1; depth < 6; ++depth) {
                const int best = target_ti[cur * K_topk];
                int child = -1;
                for (int n = 1; n < n_nodes; ++n) {
                    if (tree_parents[n] == cur && draft_ids[n] == best) { child = n; break; }
                }
                if (child < 0) { bonus = best; break; }
                rec_out_64b[1 + acc++] = best;
                cur = child;
                bonus = target_ti[cur * K_topk];
            }
        } else {
            for (int depth = 1; depth < 6; ++depth) {
                const float mx = target_tv[cur * K_topk];
                float z = 0.0f;
                for (int j = 0; j < K_topk; ++j) z += sycl::exp((target_tv[cur * K_topk + j] - mx) / temp);
                int child = -1;
                for (int n = 1; n < n_nodes; ++n) {
                    if (tree_parents[n] != cur) continue;
                    const int tok = draft_ids[n];
                    float p_t = 0.0f;
                    for (int j = 0; j < K_topk; ++j) {
                        if (target_ti[cur * K_topk + j] == tok) {
                            p_t = sycl::exp((target_tv[cur * K_topk + j] - mx) / temp) / z;
                            break;
                        }
                    }
                    const float u = philox4x32_10_u01(seed, ctr, static_cast<uint32_t>(depth * 16 + n));
                    if (u * sycl::fmax(draft_qp[n], 1e-12f) < p_t) { child = n; break; }
                }
                if (child < 0) {
                    const float u2 = philox4x32_10_u01(seed, ctr, static_cast<uint32_t>(depth * 16 + 15));
                    float cdf = 0.0f;
                    int pick = K_topk - 1;
                    for (int j = 0; j < K_topk; ++j) {
                        cdf += sycl::exp((target_tv[cur * K_topk + j] - mx) / temp) / z;
                        if (u2 <= cdf) { pick = j; break; }
                    }
                    bonus = target_ti[cur * K_topk + pick];
                    break;
                }
                rec_out_64b[1 + acc++] = draft_ids[child];
                cur = child;
                bonus = target_ti[cur * K_topk];
            }
        }
        rec_out_64b[0] = acc;
        rec_out_64b[6] = bonus;
        rec_out_64b[7] = cur;
        ctr += 1ull;
        std::memcpy(rec_out_64b + 12, &ctr, sizeof(uint64_t));
    });

    // Stage 5: O(1) accepted-path GDP delta ring commit (SG16)
    launch_sg16(s, H * dv, 16, 0, [=](Blk b, char*) {
        const int acc_steps = rec_out_64b[0];
        if (acc_steps <= 0) return;
        const int acc_node = rec_out_64b[7];
        const int h = b.bid() / dv;
        const int v_row = b.bid() % dv;
        const int k_base = b.lane() * 8;
        float* sp = S_anchor + (static_cast<size_t>(h) * dv + v_row) * dk + k_base;
        const float decay = ring_decay[static_cast<size_t>(acc_node) * H + h];
        for (int j = 0; j < 8; ++j) sp[j] *= decay;
        for (int p = 0; p < 3; ++p) {
            const sycl::half* rk = ring_k + ((static_cast<size_t>(acc_node) * H + h) * 3 + p) * dk + k_base;
            const float del = static_cast<float>(ring_d[((static_cast<size_t>(acc_node) * H + h) * 3 + p) * dv + v_row]);
            for (int j = 0; j < 8; ++j) sp[j] += static_cast<float>(rk[j]) * del;
        }
    });
}

} // namespace strata::nemochonk::sy
