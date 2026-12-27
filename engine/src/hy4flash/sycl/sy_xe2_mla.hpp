// SPDX-License-Identifier: MIT
// sy_xe2_mla.hpp - Hy4.1-Flash MLA upgrades for Intel Arc SYCL:
//   1. SwaRingJournal: exact rollback journal for the 30x512 SWA ring KV caches so speculative
//      draft rejection / Tree-8 rewind NEVER corrupts evicted ring entries across 511/512/513 wrap boundaries!
//   2. Compressed KV latent cache formats (`KV_FP16`, `KV_Q8_0`, `KV_Q4_0`) for 128K-1M context:
//      - FP16 SWA-ring: 1.70 GiB @ 128K (-4.20 GiB vs uncompacted 5.91 GiB!)
//      - Q8_0 SWA-ring: 0.96 GiB @ 128K (512 latent as Q8_0 16x34B + 64 RoPE FP16 = 672 B/slot)
//      - Q4_0 SWA-ring: 0.62 GiB @ 128K (512 latent as Q4_0 16x18B + 64 RoPE FP16 = 416 B/slot)
//   3. Direct GGUF `attn_k_b` [NH][512][192] and `attn_v_b` [NH][256][512] MLA prep_q / vup kernels
//      for Q8_0(8), BF16(30), F16(1), F32(0) — zero persistent FP16 wk_b/wv_b allocation on decode/verify!
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

#include "sy_common.h"
#include "sy_mla.h"

namespace hy4s {

enum KvFmt : int {
    KV_FP16 = 0,  // 576 halves = 1,152 B/slot
    KV_Q8_0 = 1,  // 16 x 34 B Q8_0 (512 latent) + 64 halves (RoPE) = 672 B/slot
    KV_Q4_0 = 2,  // 16 x 18 B Q4_0 (512 latent) + 64 halves (RoPE) = 416 B/slot
};

constexpr size_t mla_slot_bytes(int kv_fmt) {
    return kv_fmt == KV_Q8_0 ? (16 * 34 + 64 * 2)
         : kv_fmt == KV_Q4_0 ? (16 * 18 + 64 * 2)
                             : (MLA_ROW * sizeof(half));
}

inline size_t mla_cache_bytes_fmt(int slots, int kv_fmt) {
    return static_cast<size_t>(slots) * mla_slot_bytes(kv_fmt);
}

// -----------------------------------------------------------------------------
// SWA Ring Rollback Journal (30 SWA layers x up to 8 speculative verify slots)
// Saves the exact overwritten SWA ring slots BEFORE a speculative verify chunk
// writes [p0 .. p0 + M - 1], and restores any rejected tail slots [p0 + accepted .. p0 + M - 1]
// so wrap-around at positions 511 / 512 / 513 is 100% bit-exact!
// -----------------------------------------------------------------------------
struct SwaRingJournal {
    static constexpr int MAX_SLOTS = 8;
    int n_swa = 0;
    int ring = 0;
    int kv_fmt = KV_FP16;
    size_t slot_b = MLA_ROW * sizeof(half);
    std::vector<int> swa_layers;
    uint8_t* d_saved = nullptr;  // [n_swa][MAX_SLOTS][slot_b]
    int saved_p0 = -1;
    int saved_M = 0;

    void init(const std::vector<int>& is_swa_flags, int ring_size, int fmt) {
        release();
        ring = ring_size;
        kv_fmt = fmt;
        slot_b = mla_slot_bytes(fmt);
        swa_layers.clear();
        for (size_t il = 0; il < is_swa_flags.size(); ++il) {
            if (is_swa_flags[il]) swa_layers.push_back(static_cast<int>(il));
        }
        n_swa = static_cast<int>(swa_layers.size());
        if (n_swa > 0 && ring > 0) {
            d_saved = dalloc<uint8_t>(static_cast<size_t>(n_swa) * MAX_SLOTS * slot_b);
        }
    }

    void release() {
        if (d_saved) { dfree(d_saved); d_saved = nullptr; }
        n_swa = 0;
        saved_p0 = -1;
        saved_M = 0;
    }

    ~SwaRingJournal() { release(); }

    // Save slots [(p0 + t) % ring] for t = 0..M-1 across all 30 SWA layers before speculative verify.
    void save(const std::vector<half*>& kcache, int p0, int M) {
        if (!d_saved || M <= 0 || M > MAX_SLOTS || ring <= 0) return;
        saved_p0 = p0;
        saved_M = M;
        for (int s = 0; s < n_swa; ++s) {
            const uint8_t* cache = reinterpret_cast<const uint8_t*>(kcache[swa_layers[s]]);
            uint8_t* dst_l = d_saved + static_cast<size_t>(s) * MAX_SLOTS * slot_b;
            for (int t = 0; t < M; ++t) {
                const int slot = (p0 + t) % ring;
                d2d(dst_l + static_cast<size_t>(t) * slot_b, cache + static_cast<size_t>(slot) * slot_b, slot_b);
            }
        }
    }

    // Restore rejected tail slots t = keep_count .. saved_M - 1 (where keep_count = accepted + 1).
    void rollback(const std::vector<half*>& kcache, int keep_count) {
        if (!d_saved || saved_p0 < 0 || keep_count >= saved_M) {
            saved_p0 = -1;
            saved_M = 0;
            return;
        }
        const int start_t = std::max(0, keep_count);
        for (int s = 0; s < n_swa; ++s) {
            uint8_t* cache = reinterpret_cast<uint8_t*>(kcache[swa_layers[s]]);
            const uint8_t* src_l = d_saved + static_cast<size_t>(s) * MAX_SLOTS * slot_b;
            for (int t = start_t; t < saved_M; ++t) {
                const int slot = (saved_p0 + t) % ring;
                d2d(cache + static_cast<size_t>(slot) * slot_b, src_l + static_cast<size_t>(t) * slot_b, slot_b);
            }
        }
        saved_p0 = -1;
        saved_M = 0;
    }
};

// -----------------------------------------------------------------------------
// Compressed Q8_0 / Q4_0 KV Latent Cache Write & Attend Kernels
// -----------------------------------------------------------------------------
inline void mla_write_kv_quant(int kv_fmt, const float* kv_a, const float* norm_w,
                               uint8_t* cache, int M, int p0_host, const StepParams* d_step,
                               bool use_dfly_a, int ring, float theta, float eps, TreePos tp_host = {}) {
    if (kv_fmt == KV_FP16) {
        if (d_step) mla_write_kv_dev(kv_a, norm_w, reinterpret_cast<half*>(cache), 0, M, d_step, use_dfly_a, ring, theta, eps);
        else        mla_write_kv(kv_a, norm_w, reinterpret_cast<half*>(cache), 0, M, p0_host, ring, theta, eps, tp_host);
        return;
    }
    const size_t sb = mla_slot_bytes(kv_fmt);
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(32, h);
        sycl::local_accessor<float, 1> latent(MLA_KV_LORA, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * 256, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const int p0 = d_step ? (use_dfly_a ? d_step->a : d_step->p0) : p0_host;
            const bool tree_on = !use_dfly_a && (d_step ? (d_step->tree_on != 0) : (tp_host.n > 0));
            const float* row = kv_a + static_cast<size_t>(t) * MLA_ROW;
            const float v0 = row[2 * tid], v1 = row[2 * tid + 1];
            const float ss = wg_sum(it, v0 * v0 + v1 * v1, sh.get_multi_ptr<sycl::access::decorated::no>());
            const float inv = 1.0f / sycl::sqrt(ss / static_cast<float>(MLA_KV_LORA) + eps);
            latent[2 * tid]     = v0 * inv * norm_w[2 * tid];
            latent[2 * tid + 1] = v1 * inv * norm_w[2 * tid + 1];
            sycl::group_barrier(it.get_group());

            const int phys_pos = p0 + t;
            const int rope_pos = p0 + (tree_on ? static_cast<int>(d_step ? d_step->tree.depth[t] : tp_host.depth[t]) : t);
            const int slot = ring > 0 ? (phys_pos % ring) : phys_pos;
            uint8_t* dst = cache + static_cast<size_t>(slot) * sb;

            // 16 blocks of 32 latent elements quantized by first 16 subgroups (Wait: 256 threads = 8 subgroups of 32 -> 2 blocks/subgroup)
            const int sg_id = tid >> 5;
            const int lane = tid & 31;
            auto sg = it.get_sub_group();
            for (int pass = 0; pass < 2; ++pass) {
                const int b = sg_id + pass * 8;  // 0..15
                const float x = latent[b * 32 + lane];
                const float amax = sycl::reduce_over_group(sg, sycl::fabs(x), sycl::maximum<float>());
                if (kv_fmt == KV_Q8_0) {
                    const float d = amax * (1.0f / 127.0f);
                    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                    uint8_t* blk = dst + static_cast<size_t>(b) * 34;
                    if (lane == 0) {
                        const uint16_t dh = sycl::bit_cast<uint16_t>(static_cast<half>(d));
                        blk[0] = static_cast<uint8_t>(dh & 0xFFu);
                        blk[1] = static_cast<uint8_t>(dh >> 8);
                    }
                    blk[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(sycl::clamp(static_cast<int>(sycl::rint(x * inv_d)), -127, 127)));
                } else {
                    // KV_Q4_0: d = max_abs_signed / -8 -> 4-bit unsigned stored as q + 8 in [0..15]
                    const float d = amax * (1.0f / 7.5f);
                    const float inv_d = amax > 0.0f ? (7.5f / amax) : 0.0f;
                    const int q = sycl::clamp(static_cast<int>(sycl::rint(x * inv_d)) + 8, 0, 15);
                    const int q_hi = sycl::select_from_group(sg, q, static_cast<unsigned>((lane & 15) + 16));
                    uint8_t* blk = dst + static_cast<size_t>(b) * 18;
                    if (lane == 0) {
                        const uint16_t dh = sycl::bit_cast<uint16_t>(static_cast<half>(d));
                        blk[0] = static_cast<uint8_t>(dh & 0xFFu);
                        blk[1] = static_cast<uint8_t>(dh >> 8);
                    }
                    if (lane < 16) blk[2 + lane] = static_cast<uint8_t>((q & 15) | ((q_hi & 15) << 4));
                }
            }
            // Store 64 RoPE dims as exact FP16 at the tail of the slot
            if (tid < 32) {
                const float freq = 1.0f / sycl::pow(theta, static_cast<float>(2 * tid) / 64.0f);
                const float ang = static_cast<float>(rope_pos) * freq;
                float cs;
                const float sn = sycl::sincos(ang, &cs);
                const float x0 = row[MLA_KV_LORA + 2 * tid], x1 = row[MLA_KV_LORA + 2 * tid + 1];
                half* rope_dst = reinterpret_cast<half*>(dst + (kv_fmt == KV_Q8_0 ? 16 * 34 : 16 * 18));
                rope_dst[2 * tid]     = static_cast<half>(x0 * cs - x1 * sn);
                rope_dst[2 * tid + 1] = static_cast<half>(x0 * sn + x1 * cs);
            }
        });
    });
}

// Compressed Q8_0 / Q4_0 MLA attention kernel (decode & prefill, supports CAUSAL, WINDOW ring, LIST sparse, Tree-8).
inline void mla_attend_quant(int kv_fmt, const half* qa, const uint8_t* cache, const float* sinks,
                             half* ctx, const MlaAttnArgs& a, const StepParams* d_step, bool use_dfly_a,
                             void* ws, size_t ws_bytes) {
    if (kv_fmt == KV_FP16) {
        if (d_step) {
            int TK = 64, S = 1, tps = 1;
            mla_choose_splits(a, TK, S, tps);
            mla_attend_dev(qa, reinterpret_cast<const half*>(cache), sinks, ctx, a, d_step, use_dfly_a, TK, S, tps, ws, ws_bytes);
        } else {
            mla_attend(qa, reinterpret_cast<const half*>(cache), sinks, ctx, a, ws, ws_bytes);
        }
        return;
    }
    const size_t sb = mla_slot_bytes(kv_fmt);
    const size_t rope_off = (kv_fmt == KV_Q8_0) ? (16 * 34) : (16 * 18);
    // 1 WG (256 threads = 8 SG32) per (token, head) -> streaming online softmax over compressed Q8_0/Q4_0 latent slots!
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(32, h);
        sycl::local_accessor<float, 1> q_lat(MLA_KV_LORA, h);
        sycl::local_accessor<float, 1> q_rope(MLA_ROPE, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(a.M) * a.NH * 256, 256), [=](sycl::nd_item<1> it) REQD_SG32 {
            const int g = static_cast<int>(it.get_group(0));
            const int t = g / a.NH;
            const int hh = g % a.NH;
            const int tid = static_cast<int>(it.get_local_id(0));
            const int p0 = d_step ? (use_dfly_a ? d_step->a : d_step->p0) : a.p0;
            const TreePos tp = (!use_dfly_a && d_step && d_step->tree_on) ? d_step->tree : a.tree;
            const int pos = p0 + (tp.n > 0 ? static_cast<int>(tp.depth[t]) : t);

            const half* qp = qa + (static_cast<size_t>(t) * a.NH + hh) * MLA_ROW;
            q_lat[2 * tid]     = static_cast<float>(qp[2 * tid]);
            q_lat[2 * tid + 1] = static_cast<float>(qp[2 * tid + 1]);
            if (tid < MLA_ROPE) q_rope[tid] = static_cast<float>(qp[MLA_KV_LORA + tid]);
            sycl::group_barrier(it.get_group());

            int lo = 0, nkeys = 0;
            if (a.mode == MLA_CAUSAL) { lo = 0; nkeys = pos + 1; }
            else if (a.mode == MLA_WINDOW) { lo = pos + 1 > a.window ? (pos + 1 - a.window) : 0; nkeys = pos + 1 - lo; }
            else { nkeys = a.nkeys[t]; }

            float m_run = sinks ? sinks[hh] : -1e30f;
            float l_run = sinks ? 1.0f : 0.0f;
            float o0 = 0.0f, o1 = 0.0f;

            for (int j = 0; j < nkeys; ++j) {
                int lp = (a.mode == MLA_CAUSAL) ? j : (a.mode == MLA_WINDOW) ? (lo + j) : a.keys[static_cast<size_t>(t) * a.kmax + j];
                if (lp < 0) continue;
                if (tp.n > 0 && lp >= p0) lp = p0 + static_cast<int>(tp.anc[t][(lp - p0) & 7]);
                const int slot = (a.ring > 0) ? (lp % a.ring) : lp;
                const uint8_t* sp = cache + static_cast<size_t>(slot) * sb;

                // Dequantize 2 latent elements owned by this thread (2*tid, 2*tid+1)
                const int idx0 = 2 * tid, idx1 = idx0 + 1;
                const int b = idx0 >> 5;
                const int k0 = idx0 & 31, k1 = idx1 & 31;
                float v0 = 0.0f, v1 = 0.0f;
                if (kv_fmt == KV_Q8_0) {
                    const uint8_t* blk = sp + static_cast<size_t>(b) * 34;
                    const float d = h2f_bits(ld16(blk));
                    v0 = d * static_cast<float>(static_cast<int8_t>(blk[2 + k0]));
                    v1 = d * static_cast<float>(static_cast<int8_t>(blk[2 + k1]));
                } else {
                    const uint8_t* blk = sp + static_cast<size_t>(b) * 18;
                    const float d = h2f_bits(ld16(blk));
                    const int q0 = (k0 < 16) ? (blk[2 + k0] & 15) : (blk[2 + (k0 - 16)] >> 4);
                    const int q1 = (k1 < 16) ? (blk[2 + k1] & 15) : (blk[2 + (k1 - 16)] >> 4);
                    v0 = d * static_cast<float>(q0 - 8);
                    v1 = d * static_cast<float>(q1 - 8);
                }
                float dot = q_lat[idx0] * v0 + q_lat[idx1] * v1;
                if (tid < 32) {
                    const half* rp = reinterpret_cast<const half*>(sp + rope_off);
                    dot += q_rope[2 * tid] * static_cast<float>(rp[2 * tid]) +
                           q_rope[2 * tid + 1] * static_cast<float>(rp[2 * tid + 1]);
                }
                const float sc = wg_sum(it, dot, sh.get_multi_ptr<sycl::access::decorated::no>()) * a.scale;
                const float m_new = sycl::fmax(m_run, sc);
                const float alpha = sycl::exp(m_run - m_new);
                const float w = sycl::exp(sc - m_new);
                l_run = l_run * alpha + w;
                o0 = o0 * alpha + w * v0;
                o1 = o1 * alpha + w * v1;
                m_run = m_new;
            }
            const float inv_l = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
            half* dst = ctx + (static_cast<size_t>(t) * a.NH + hh) * MLA_KV_LORA;
            dst[2 * tid]     = static_cast<half>(o0 * inv_l);
            dst[2 * tid + 1] = static_cast<half>(o1 * inv_l);
        });
    });
}

// -----------------------------------------------------------------------------
// Direct GGUF MLA Absorb (attn_k_b) & V-Up + Gate (attn_v_b) for Decode/Verify
// Zero persistent FP16 wk_b / wv_b VRAM needed! Works on Xe2 AND Alchemist!
//   W_kb: GGUF [192, 512, NH] -> rows are (h*512 + c), 192 elements per row (Q8_0 / BF16 / F16 / F32)
//   W_vb: GGUF [512, 256, NH] -> rows are (h*256 + v), 512 elements per row (Q8_0 / BF16 / F16 / F32)
// -----------------------------------------------------------------------------
// A subgroup owns C output rows. Keep the 32-lane dot order and reuse each
// weight across R query positions. A full tile includes its rotary tail.
template <bool Prep>
inline void mla_bf16_direct(const uint16_t* weights, const float* query, const half* context, const float* gate,
                            half* dst, int rows, int heads, int p0, float theta, TreePos tp) {
    constexpr int C = 2;
    constexpr int In = Prep ? MLA_NOPE : MLA_KV_LORA;
    constexpr int Out = Prep ? MLA_KV_LORA : MLA_VHEAD;
    constexpr int Groups = 4;
    static_assert(Out % (C * Groups) == 0);
    auto submit = [&](auto count) {
        constexpr int R = decltype(count)::value;
        Q().submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(heads), size_t(Out / C) * 32}, {1, 32 * Groups}),
                           [=](sycl::nd_item<2> it) REQD_SG32 {
                const int hh = static_cast<int>(it.get_group(0));
                const auto sg = it.get_sub_group();
                const int lane = sg.get_local_linear_id();
                const int first = C * (it.get_group(1) * Groups + sg.get_group_linear_id());
                float acc[R][C]{};
#pragma unroll
                for (int k = 0; k < In; k += 32) {
                    float w[C];
#pragma unroll
                    for (int j = 0; j < C; ++j) {
                        const int index = ((hh * Out + first + j) * In) + k + lane;
                        w[j] = sycl::bit_cast<float>(static_cast<uint32_t>(weights[index]) << 16);
                    }
#pragma unroll
                    for (int t = 0; t < R; ++t) {
                        const int row = t * heads + hh;
                        float x;
                        if constexpr (Prep) x = query[row * MLA_QHEAD + k + lane];
                        else x = static_cast<float>(context[row * MLA_KV_LORA + k + lane]);
#pragma unroll
                        for (int j = 0; j < C; ++j) acc[t][j] += w[j] * x;
                    }
                }
#pragma unroll
                for (int t = 0; t < R; ++t) {
                    const int row = t * heads + hh;
#pragma unroll
                    for (int j = 0; j < C; ++j) {
                        const float sum = sg_sum(it, acc[t][j]);
                        if (lane == 0) {
                            if constexpr (Prep) dst[row * MLA_ROW + first + j] = static_cast<half>(sum);
                            else {
                                const size_t oi = row * MLA_VHEAD + first + j;
                                const float gval = gate ? sigmoidf_(gate[oi]) : 1.0f;
                                dst[oi] = static_cast<half>(sum * gval);
                            }
                        }
                    }
                }
                if constexpr (Prep) {
                    if (first == 0) {
                        const float freq = 1.0f / sycl::pow(theta, static_cast<float>(2 * lane) / 64.0f);
#pragma unroll 1
                        for (int t = 0; t < R; ++t) {
                            const int row = t * heads + hh;
                            const int pos = p0 + (tp.n > 0 ? static_cast<int>(tp.depth[t]) : t);
                            const float ang = static_cast<float>(pos) * freq;
                            float cs;
                            const float sn = sycl::sincos(ang, &cs);
                            const float* qn = query + row * MLA_QHEAD + MLA_NOPE;
                            const float x0 = qn[2 * lane], x1 = qn[2 * lane + 1];
                            half* tail = dst + row * MLA_ROW + MLA_KV_LORA;
                            tail[2 * lane] = static_cast<half>(x0 * cs - x1 * sn);
                            tail[2 * lane + 1] = static_cast<half>(x0 * sn + x1 * cs);
                        }
                    }
                }
            });
        });
    };
    switch (rows) {
        case 1: return submit(std::integral_constant<int, 1>{});
        case 2: return submit(std::integral_constant<int, 2>{});
        case 3: return submit(std::integral_constant<int, 3>{});
        case 4: return submit(std::integral_constant<int, 4>{});
        case 5: return submit(std::integral_constant<int, 5>{});
        case 6: return submit(std::integral_constant<int, 6>{});
        case 7: return submit(std::integral_constant<int, 7>{});
        case 8: return submit(std::integral_constant<int, 8>{});
    }
}

// Cache one lane of all Q8_0 blocks of a column in registers.
// The lane assignment, FP32 order and final subgroup sum match the
// direct projection. The position tail still uses the query's RoPE.
template<bool Prep>
inline void mla_q8_draft_regs(const void* weights, const float* query, const half* context, const float* gate,
                              half* out, int M, int NH, int p0, float theta) {
    constexpr int columns = Prep ? MLA_KV_LORA : MLA_VHEAD;
    constexpr int depth = Prep ? MLA_NOPE : MLA_KV_LORA;
    constexpr int blocks = depth / 32;
    static_assert(columns % 8 == 0 && depth % 32 == 0);
    const uint8_t* w = static_cast<const uint8_t*>(weights);
    Q().parallel_for(NR(NH * (columns / 8), 256), [=](sycl::nd_item<1> it) REQD_SG32 {
        const int gid = int(it.get_global_linear_id());
        const int lane = gid & 31;
        const int col = (gid >> 5) % columns;
        const int head = (gid >> 5) / columns;
        const uint8_t* row = w + (head * columns + col) * (blocks * 34);
        float values[blocks];
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = row + b * 34;
            values[b] = h2f_bits(ld16(p)) * static_cast<float>(static_cast<int8_t>(p[2 + lane]));
        }
        for (int t = 0; t < M; ++t) {
            const int i = t * NH + head;
            float acc = 0;
#pragma unroll
            for (int b = 0; b < blocks; ++b) {
                const int k = b * 32 + lane;
                if constexpr (Prep)
                    acc += values[b] * query[i * MLA_QHEAD + k];
                else
                    acc += values[b] * static_cast<float>(context[i * MLA_KV_LORA + k]);
            }
            const float sum = sg_sum(it, acc);
            if constexpr (Prep) {
                if (!lane) out[i * MLA_ROW + col] = static_cast<half>(sum);
                if (!col) {
                    const float* q = query + i * MLA_QHEAD + MLA_NOPE;
                    const float f = 1.0f / sycl::pow(theta, static_cast<float>(2 * lane) / 64.0f);
                    float cs;
                    const float sn = sycl::sincos(static_cast<float>(p0 + t) * f, &cs);
                    half* y = out + i * MLA_ROW + MLA_KV_LORA;
                    const float a = q[2 * lane], b = q[2 * lane + 1];
                    y[2 * lane] = static_cast<half>(a * cs - b * sn);
                    y[2 * lane + 1] = static_cast<half>(a * sn + b * cs);
                }
            } else if (!lane) {
                const int offset = i * MLA_VHEAD + col;
                out[offset] = static_cast<half>(sum * (gate ? sigmoidf_(gate[offset]) : 1.0f));
            }
        }
    });
}

template <int FMT>
inline void mla_prep_q_gguf_t(const uint8_t* W_kb, const float* q_b, half* qa,
                              int M, int NH, int p0_host, const StepParams* d_step, bool use_dfly_a,
                              float theta, TreePos tp_host) {
    const size_t rb = gguf_row_bytes(FMT, MLA_NOPE);
    Q().submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(NH, (MLA_KV_LORA / 8) * 256), sycl::range<2>(1, 256)),
                       [=](sycl::nd_item<2> it) REQD_SG32 {
            const int hh = static_cast<int>(it.get_group(0));
            const int cb = static_cast<int>(it.get_group(1));
            const int wave = static_cast<int>(it.get_local_id(1)) >> 5;
            const int lane = static_cast<int>(it.get_local_id(1)) & 31;
            const int c = cb * 8 + wave;
            const uint8_t* row = W_kb + (static_cast<size_t>(hh) * MLA_KV_LORA + c) * rb;
            const int p0 = d_step ? (use_dfly_a ? d_step->a : d_step->p0) : p0_host;
            const bool tree_on = !use_dfly_a && (d_step ? (d_step->tree_on != 0) : (tp_host.n > 0));

            for (int t = 0; t < M; ++t) {
                const float* qn = q_b + (static_cast<size_t>(t) * NH + hh) * MLA_QHEAD;
                float acc = 0.0f;
                if constexpr (FMT == FMT_GGUF_Q8_0) {
                    for (int b = 0; b < 6; ++b) {
                        const uint8_t* blk = row + static_cast<size_t>(b) * 34;
                        const float d = h2f_bits(ld16(blk));
                        acc += (d * static_cast<float>(static_cast<int8_t>(blk[2 + lane]))) * qn[b * 32 + lane];
                    }
                } else if constexpr (FMT == FMT_GGUF_BF16) {
                    const uint16_t* wb = reinterpret_cast<const uint16_t*>(row);
                    for (int k = lane; k < MLA_NOPE; k += 32) {
                        const float wv = sycl::bit_cast<float>(static_cast<uint32_t>(wb[k]) << 16);
                        acc += wv * qn[k];
                    }
                } else if constexpr (FMT == FMT_GGUF_F16) {
                    const half* wh = reinterpret_cast<const half*>(row);
                    for (int k = lane; k < MLA_NOPE; k += 32) acc += static_cast<float>(wh[k]) * qn[k];
                } else {
                    const float* wf = reinterpret_cast<const float*>(row);
                    for (int k = lane; k < MLA_NOPE; k += 32) acc += wf[k] * qn[k];
                }
                const float sum = sg_sum(it, acc);
                if (lane == 0) {
                    qa[(static_cast<size_t>(t) * NH + hh) * MLA_ROW + c] = static_cast<half>(sum);
                }
                if (cb == 0 && wave == 0) {
                    const int rope_pos = p0 + (tree_on ? static_cast<int>(d_step ? d_step->tree.depth[t] : tp_host.depth[t]) : t);
                    const float freq = 1.0f / sycl::pow(theta, static_cast<float>(2 * lane) / 64.0f);
                    const float ang = static_cast<float>(rope_pos) * freq;
                    float cs;
                    const float sn = sycl::sincos(ang, &cs);
                    const float x0 = qn[MLA_NOPE + 2 * lane], x1 = qn[MLA_NOPE + 2 * lane + 1];
                    half* dst = qa + (static_cast<size_t>(t) * NH + hh) * MLA_ROW + MLA_KV_LORA;
                    dst[2 * lane]     = static_cast<half>(x0 * cs - x1 * sn);
                    dst[2 * lane + 1] = static_cast<half>(x0 * sn + x1 * cs);
                }
            }
        });
    });
}

inline void mla_prep_q_gguf(int fmt, const void* W_kb_v, const float* q_b, half* qa,
                            int M, int NH, int p0_host, const StepParams* d_step, bool use_dfly_a,
                            float theta, TreePos tp_host = {}) {
    const uint8_t* W_kb = static_cast<const uint8_t*>(W_kb_v);
    if (fmt == FMT_GGUF_Q8_0)      mla_prep_q_gguf_t<FMT_GGUF_Q8_0>(W_kb, q_b, qa, M, NH, p0_host, d_step, use_dfly_a, theta, tp_host);
    else if (fmt == FMT_GGUF_BF16) mla_prep_q_gguf_t<FMT_GGUF_BF16>(W_kb, q_b, qa, M, NH, p0_host, d_step, use_dfly_a, theta, tp_host);
    else if (fmt == FMT_GGUF_F16)  mla_prep_q_gguf_t<FMT_GGUF_F16>(W_kb, q_b, qa, M, NH, p0_host, d_step, use_dfly_a, theta, tp_host);
    else                           mla_prep_q_gguf_t<FMT_GGUF_F32>(W_kb, q_b, qa, M, NH, p0_host, d_step, use_dfly_a, theta, tp_host);
}

inline void mla_vup_gguf(int fmt, const void* W_vb_v, const half* ctx, const float* gate,
                         half* o, int M, int NH) {
    const uint8_t* W_vb = static_cast<const uint8_t*>(W_vb_v);
    const size_t rb = gguf_row_bytes(fmt, MLA_KV_LORA);
    Q().submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(NH, (MLA_VHEAD / 8) * 256), sycl::range<2>(1, 256)),
                       [=](sycl::nd_item<2> it) REQD_SG32 {
            const int hh = static_cast<int>(it.get_group(0));
            const int vb = static_cast<int>(it.get_group(1));
            const int wave = static_cast<int>(it.get_local_id(1)) >> 5;
            const int lane = static_cast<int>(it.get_local_id(1)) & 31;
            const int v = vb * 8 + wave;
            const uint8_t* row = W_vb + (static_cast<size_t>(hh) * MLA_VHEAD + v) * rb;

            for (int t = 0; t < M; ++t) {
                const half* cp = ctx + (static_cast<size_t>(t) * NH + hh) * MLA_KV_LORA;
                float acc = 0.0f;
                if (fmt == FMT_GGUF_Q8_0) {
                    // 512 = 16 Q8_0 blocks of 32
                    for (int b = 0; b < 16; ++b) {
                        const uint8_t* blk = row + static_cast<size_t>(b) * 34;
                        const float d = h2f_bits(ld16(blk));
                        acc += (d * static_cast<float>(static_cast<int8_t>(blk[2 + lane]))) * static_cast<float>(cp[b * 32 + lane]);
                    }
                } else if (fmt == FMT_GGUF_BF16) {
                    const uint16_t* wb = reinterpret_cast<const uint16_t*>(row);
                    for (int k = lane; k < MLA_KV_LORA; k += 32) {
                        const float wv = sycl::bit_cast<float>(static_cast<uint32_t>(wb[k]) << 16);
                        acc += wv * static_cast<float>(cp[k]);
                    }
                } else if (fmt == FMT_GGUF_F16) {
                    const half* wh = reinterpret_cast<const half*>(row);
                    for (int k = lane; k < MLA_KV_LORA; k += 32) acc += static_cast<float>(wh[k]) * static_cast<float>(cp[k]);
                } else {
                    const float* wf = reinterpret_cast<const float*>(row);
                    for (int k = lane; k < MLA_KV_LORA; k += 32) acc += wf[k] * static_cast<float>(cp[k]);
                }
                const float sum = sg_sum(it, acc);
                if (lane == 0) {
                    const size_t oidx = (static_cast<size_t>(t) * NH + hh) * MLA_VHEAD + v;
                    const float gval = gate ? sigmoidf_(gate[oidx]) : 1.0f;
                    o[oidx] = static_cast<half>(sum * gval);
                }
            }
        });
    });
}

}  // namespace hy4s
