// ink_sy_dflash2.h - Native Intel Arc SYCL SG16 DFlash 2 Block-Diffusion Drafter (dflash2.safetensors)
// CRITICAL BATTLEMAGE B70 RULE: 100% INK_REQD_SG16 (ZERO reqd_sub_group_size(8) anywhere!).
// Faithful SYCL port of engine/src/inkling2/cuda/ink_dflash2*.cuh:
//   - 5 SWA-2048 block-diffusion layers, H=2304, 32Q/8KV x 128, FF=6912, SwiGLU, 2-tap group-16 dynamic causal convs
//   - 4-tap ingest (visits 5, 23, 41 + final normed state) -> fc -> hidden_norm -> K/V FP16 ring (2112 cells)
//   - Rank-256 bilinear candidate selector (exact top-16 + full-vocab softcapped tail confidence)
//   - ceiling.py MoE expert-union adaptive draft width M* (1/4/6/8) + optional PLD suffix match
//   - On-GPU greedy verification + exact lossless stochastic verification (Leviathan et al., 2023)
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "../../image/vae/safetensors_lite.hpp"
#include "../ink_dflash2_mix.h"
#include "ink_sy_codecs.h"
#include "ink_sy_common.h"
#include "ink_sy_intelarc_cfg.h"
#include "ink_sy_ops.h"
#include "ink_sy_b70_megakernels.h"

namespace ink_sycl {

namespace df2_cfg {
constexpr int   kL       = 5;
constexpr int   kH       = 2304;
constexpr int   kQH      = 32;
constexpr int   kKVH     = 8;
constexpr int   kHD      = 128;
constexpr int   kQ       = kQH * kHD;    // 4096
constexpr int   kKV      = kKVH * kHD;   // 1024
constexpr int   kFF      = 6912;
constexpr int   kGroup   = 16;
constexpr int   kNG      = kH / kGroup;  // 144
constexpr int   kDyn     = 4 * kNG;      // 576
constexpr int   kBlock   = 8;
constexpr int   kRank    = 256;
constexpr int   kTopK    = 16;
constexpr int   kWindow  = 2048;
constexpr int   kRingCap = 2112;
constexpr float kTheta   = 10000.0f;
constexpr float kCap     = 30.0f;
constexpr float kEps     = 1e-6f;
constexpr int   kMaskId  = 200056;
constexpr int   kV       = 200058;
}  // namespace df2_cfg

inline bool df2_file_exists(const std::string& p) {
    if (p.empty()) return false;
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

// DFlash 2 on SYCL loads by default whenever dflash2.safetensors sits beside the model (0.1.101 parity;
// tight cards are still auto-protected by draft_adjust_reserve + hybrid draft_plain_now, and --draft off disables it).
inline constexpr bool kSyclDflash2DefaultOn = true;

inline bool df2_requested_env() {
    const char* e = std::getenv("STRATA_INK_DRAFTER");
    if (!e || !e[0]) return kSyclDflash2DefaultOn;
    std::string s = to_lower_ascii(e);
    return s == "dflash2" || s == "df2" || s == "auto" || s == "1";
}

inline std::string df2_check_file_or_dir(const std::string& p) {
    if (p.empty()) return "";
    if (df2_file_exists(p)) return p;
    std::string d = p;
    while (!d.empty() && (d.back() == '/' || d.back() == '\\')) d.pop_back();
    if (df2_file_exists(d + "/model.safetensors")) return d + "/model.safetensors";
    if (df2_file_exists(d + "/dflash2.safetensors")) return d + "/dflash2.safetensors";
    return "";
}

inline std::string df2_resolve_path(const std::string& model_path, const std::string& explicit_path = "") {
    if (!df2_requested_env()) return "";
    if (const char* e = std::getenv("STRATA_INK_DFLASH2"); e && e[0]) {
        std::string hit = df2_check_file_or_dir(e);
        if (!hit.empty()) return hit;
    }
    if (const char* e = std::getenv("STRATA_INK_DFLASH2_PATH"); e && e[0]) {
        std::string hit = df2_check_file_or_dir(e);
        if (!hit.empty()) return hit;
    }
    if (!explicit_path.empty()) {
        std::string hit = df2_check_file_or_dir(explicit_path);
        if (!hit.empty() && hit.size() > 12 &&
            hit.compare(hit.size() - 12, 12, ".safetensors") == 0) {
            return hit;
        }
    }
    std::string dir;
    size_t sl = model_path.find_last_of("/\\");
    if (sl != std::string::npos) dir = model_path.substr(0, sl + 1);
    std::string parent;
    if (dir.size() > 1) {
        size_t sl2 = dir.find_last_of("/\\", dir.size() - 2);
        if (sl2 != std::string::npos) parent = dir.substr(0, sl2 + 1);
    }
    const std::string cands[] = {
        dir + "dflash2.safetensors",
        dir + "dflash2/model.safetensors",
        dir + "Inkling-2-Mini-DFlash2/model.safetensors",
        dir + "Inkling-2-Mini-DFlash2/dflash2.safetensors",
        dir + "Inkling-2-Mini-DFlash2.safetensors",
        parent + "Inkling-2-Mini-DFlash2/model.safetensors",
        parent + "Inkling-2-Mini-DFlash2/dflash2.safetensors",
        parent + "dflash2.safetensors"
    };
    for (const auto& c : cands) {
        if (!c.empty() && df2_file_exists(c)) return c;
    }
    return "";
}

// ---- DFlash 2 SYCL SG16 Kernels ----

// Concatenate 4 taps [t0, t1, t2, t3] (each [M, 2304]) -> [M, 9216]
inline void k_df2_concat4_sg16(const float* taps4, float* out9216, int M, int M_stride_taps) {
    const int total = M * 4 * df2_cfg::kH;
    Q().parallel_for(NR((total + 255) / 256, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int idx = (int)it.get_global_id(0);
        if (idx >= total) return;
        const int m = idx / (4 * df2_cfg::kH);
        const int rem = idx % (4 * df2_cfg::kH);
        const int t = rem / df2_cfg::kH;
        const int d = rem % df2_cfg::kH;
        out9216[idx] = taps4[(size_t)t * M_stride_taps + (size_t)m * df2_cfg::kH + d];
    });
}

// Head-RMSNorm + NeoX half-split RoPE (theta=10000) + store K/V into FP16 ring [slot, pos%2112, 1024]
inline void k_df2_ctx_kv_store_sg16(
    const float* k_in, const float* v_in, const float* k_norm_w,
    half* ring_k, half* ring_v, const int* slot_ids, const int* pos_buf, int M,
    const int32_t* d_valid_m = nullptr) {
    Q().parallel_for(NR2(df2_cfg::kKVH, (size_t)M, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int m = (int)it.get_group(0), kh = (int)it.get_group(1), d = (int)it.get_local_id(1);
        if (d_valid_m != nullptr && m >= *d_valid_m) return;
        const int slot = slot_ids[m], pos = pos_buf[m];
        const int cell = ((pos % df2_cfg::kRingCap) + df2_cfg::kRingCap) % df2_cfg::kRingCap;
        const float* kp = k_in + ((size_t)m * df2_cfg::kKVH + kh) * df2_cfg::kHD;
        const float* vp = v_in + ((size_t)m * df2_cfg::kKVH + kh) * df2_cfg::kHD;

        const float kv = kp[d];
        const float inv = sycl::rsqrt(wg_sum16(it, kv * kv, sh) / (float)df2_cfg::kHD + df2_cfg::kEps);
        const float kn = kv * inv * k_norm_w[d];

        // Store normalized k into local memory to apply NeoX half-split RoPE (d vs d+64)
        float* sk = sh;  // wait: sh is 16 floats! Use sub-group / 2-step or local_accessor.
        (void)sk;
        // Compute paired partner directly without extra SLM:
        const int half_d = d & 63;
        const int other = (d < 64) ? (d + 64) : (d - 64);
        const float kv_o = kp[other];
        const float kn_o = kv_o * inv * k_norm_w[other];
        const float ang = (float)pos * sycl::pow(df2_cfg::kTheta, -2.0f * (float)half_d / (float)df2_cfg::kHD);
        const float cs = sycl::cos(ang), sn = sycl::sin(ang);
        const float kr = (d < 64) ? (kn * cs - kn_o * sn) : (kn * cs + kn_o * sn);

        const size_t dst = (((size_t)slot * df2_cfg::kRingCap + cell) * df2_cfg::kKVH + kh) * df2_cfg::kHD + d;
        ring_k[dst] = (half)kr;
        ring_v[dst] = (half)vp[d];
    });
}

struct alignas(16) Df2StepMeta {
    int32_t slot;
    int32_t anchor_tok;
    int32_t anchor_pos;
    int32_t clo;
    int32_t chi;
    int32_t pad[3];
};

struct Df2ForkInfo {
    int32_t fork_step   = -1;     // best fork step f1 in 0..4
    int32_t alt_id      = -1;     // runner-up token at f1
    float   alt_conf    = 0.0f;   // conditional prob at f1
    float   alt_ev      = 0.0f;   // cum_surv[f1] * alt_conf
    int32_t br1_tok[2]  = {-1, -1}; // conditioned rollout at f1+1, f1+2
    float   br1_conf[2] = {0.0f, 0.0f};
    int32_t fork2_step  = -1;     // 2nd-best fork step f2 in 0..4 (or f1 for 3rd-best!)
    int32_t alt2_id     = -1;
    float   alt2_conf   = 0.0f;
    float   alt2_ev     = 0.0f;
    int32_t br2_tok1    = -1;     // conditioned rollout at f2+1
    float   br2_conf1   = 0.0f;
};

// Block-8 initialization: row 0 = embed_norm(anchor_tok), rows 1..7 = embed_norm(200056)
inline void k_df2_init_block_sg16(
    const InkTensorInfo& eti, const float* norm_w, float* out8, int anchor_tok, int V_padded,
    const Df2StepMeta* d_meta = nullptr) {
    const uint8_t* ew = eti.dev_ptr;
    const bool is_bf16 = (eti.fmt == FMT_BF16);
    Q().parallel_for(NR(df2_cfg::kBlock, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        float* sh = lmem<float, 16>(it);
        const int r = (int)it.get_group(0), tid = (int)it.get_local_id(0);
        const int atok = d_meta ? d_meta->anchor_tok : anchor_tok;
        const int id = (r == 0) ? atok : df2_cfg::kMaskId;
        float ss = 0.0f;
        if (is_bf16) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(ew) + (size_t)id * df2_cfg::kH;
            for (int d = tid; d < df2_cfg::kH; d += 256) { float v = bf16_to_f32(row[d]); ss += v * v; }
            const float inv = sycl::rsqrt(wg_sum16(it, ss, sh) / (float)df2_cfg::kH + df2_cfg::kEps);
            for (int d = tid; d < df2_cfg::kH; d += 256) out8[(size_t)r * df2_cfg::kH + d] = bf16_to_f32(row[d]) * inv * norm_w[d];
        } else {
            const float sc = reinterpret_cast<const float*>(ew)[id];
            const int8_t* row = reinterpret_cast<const int8_t*>(ew + (size_t)V_padded * 4) + (size_t)id * df2_cfg::kH;
            for (int d = tid; d < df2_cfg::kH; d += 256) { float v = (float)row[d] * sc; ss += v * v; }
            const float inv = sycl::rsqrt(wg_sum16(it, ss, sh) / (float)df2_cfg::kH + df2_cfg::kEps);
            for (int d = tid; d < df2_cfg::kH; d += 256) out8[(size_t)r * df2_cfg::kH + d] = (float)row[d] * sc * inv * norm_w[d];
        }
    });
}

// 2-tap group-16 dynamic causal conv pre:
// xp[r, c] = (b0[c] + dyn[r, g]) * xn[r, c] + (t > 0 ? (b1[c] + dyn[r, 144 + g]) * xn[r - 1, c] : 0)
inline void k_df2_conv_pre_sg16(
    const float* xn, const float* base_k, const float* dyn, float* xp, int B_rows) {
    Q().parallel_for(NR2((df2_cfg::kH + 255) / 256, (size_t)B_rows, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int r = (int)it.get_group(0);
        const int c = (int)it.get_group(1) * 256 + (int)it.get_local_id(1);
        if (c >= df2_cfg::kH) return;
        const int t = r & 7;
        const int g = c >> 4;  // c / 16
        const float* dr = dyn + (size_t)r * df2_cfg::kDyn;
        const float w0 = base_k[0 * df2_cfg::kH + c] + dr[g];
        float v = w0 * xn[(size_t)r * df2_cfg::kH + c];
        if (t > 0) {
            const float w1 = base_k[1 * df2_cfg::kH + c] + dr[df2_cfg::kNG + g];
            v += w1 * xn[(size_t)(r - 1) * df2_cfg::kH + c];
        }
        xp[(size_t)r * df2_cfg::kH + c] = v;
    });
}

// 2-tap group-16 dynamic causal conv post-add:
// x[r, c] += (b2[c] + dyn[r, 288 + g]) * z[r, c] + (t > 0 ? (b3[c] + dyn[r, 432 + g]) * z[r - 1, c] : 0)
inline void k_df2_conv_post_add_sg16(
    float* x, const float* z, const float* base_k, const float* dyn, int B_rows) {
    Q().parallel_for(NR2((df2_cfg::kH + 255) / 256, (size_t)B_rows, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int r = (int)it.get_group(0);
        const int c = (int)it.get_group(1) * 256 + (int)it.get_local_id(1);
        if (c >= df2_cfg::kH) return;
        const int t = r & 7;
        const int g = c >> 4;
        const float* dr = dyn + (size_t)r * df2_cfg::kDyn;
        const float w2 = base_k[2 * df2_cfg::kH + c] + dr[2 * df2_cfg::kNG + g];
        float v = w2 * z[(size_t)r * df2_cfg::kH + c];
        if (t > 0) {
            const float w3 = base_k[3 * df2_cfg::kH + c] + dr[3 * df2_cfg::kNG + g];
            v += w3 * z[(size_t)(r - 1) * df2_cfg::kH + c];
        }
        x[(size_t)r * df2_cfg::kH + c] += v;
    });
}

// Fused Q [8, 32, 128] + K [8, 8, 128] RMSNorm + NeoX RoPE in 1 launch (40 heads x 8 rows = 320 WGs!)
inline void k_df2_qk_both_norm_rope_sg16(
    float* q_buf, const float* q_norm_w, float* k_buf, const float* k_norm_w, int pos0,
    const Df2StepMeta* d_meta = nullptr) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        sycl::local_accessor<float, 1> xn(128, h);
        h.parallel_for(NR2(df2_cfg::kQH + df2_cfg::kKVH, df2_cfg::kBlock, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int r = (int)it.get_group(0), hd_all = (int)it.get_group(1), d = (int)it.get_local_id(1);
            const int p0 = d_meta ? d_meta->anchor_pos : pos0;
            const bool is_k = (hd_all >= df2_cfg::kQH);
            const int hd = is_k ? (hd_all - df2_cfg::kQH) : hd_all;
            const int n_heads = is_k ? df2_cfg::kKVH : df2_cfg::kQH;
            float* p = (is_k ? k_buf : q_buf) + ((size_t)r * n_heads + hd) * df2_cfg::kHD;
            const float* nw = is_k ? k_norm_w : q_norm_w;
            const float v = p[d];
            const float inv = sycl::rsqrt(wg_sum16(it, v * v, sh) / (float)df2_cfg::kHD + df2_cfg::kEps);
            xn[d] = v * inv * nw[d];
            sycl::group_barrier(it.get_group());
            const int half_d = d & 63;
            const int other = (d < 64) ? (d + 64) : (d - 64);
            const float ang = (float)(p0 + r) * sycl::pow(df2_cfg::kTheta, -2.0f * (float)half_d / (float)df2_cfg::kHD);
            const float cs = sycl::cos(ang), sn = sycl::sin(ang);
            p[d] = (d < 64) ? (xn[d] * cs - xn[other] * sn) : (xn[d] * cs + xn[other] * sn);
        });
    });
}

// Fast Q4_32 4-bit Unembed Screen (247 MiB vs 463-926 MiB, dp4a_s8 nibble unpack with SLM-cached X_q8 -> ~0.48 ms!)
inline void k_df2_build_screen_q4_sg16(
    const InkTensorInfo& unemb, int V_un, uint8_t* out_q4, half* out_sc) {
    const uint8_t* raw = unemb.dev_ptr;
    const int fmt = unemb.fmt;
    const int n_tot = (int)unemb.rows();
    constexpr int K = df2_cfg::kH;
    constexpr int NB = K / 32;  // 72 blocks of 32
    Q().parallel_for(NR2(NB, (size_t)((V_un + 3) / 4), 32), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
        const int rb = (int)it.get_group(0);
        const int blk = (int)it.get_group(1);
        const int tid = (int)it.get_local_id(1);
        const int sg_id = tid >> 4, lane = tid & 15;
        auto sg = it.get_sub_group();
        for (int sub = 0; sub < 2; ++sub) {
            const int row = rb * 4 + sg_id * 2 + sub;
            if (row >= V_un) continue;
            const int c0 = blk * 32;
            float v0 = 0.0f, v1 = 0.0f;
            if (fmt == FMT_MX8) {
                const uint8_t* wr = raw + (size_t)row * K + c0;
                const uint8_t* sr = raw + (size_t)n_tot * K + (size_t)row * NB;
                const float msc = ue8m0_to_f32(sr[blk]);
                v0 = e4m3_to_f32(wr[lane]) * msc;
                v1 = e4m3_to_f32(wr[lane + 16]) * msc;
            } else if (fmt == FMT_Q8ROW) {
                const float rsc = reinterpret_cast<const float*>(raw)[row];
                const int8_t* wr = reinterpret_cast<const int8_t*>(raw + (size_t)n_tot * 4) + (size_t)row * K + c0;
                v0 = (float)wr[lane] * rsc;
                v1 = (float)wr[lane + 16] * rsc;
            } else if (fmt == FMT_BF16) {
                const uint16_t* wr = reinterpret_cast<const uint16_t*>(raw) + (size_t)row * K + c0;
                v0 = bf16_to_f32(wr[lane]);
                v1 = bf16_to_f32(wr[lane + 16]);
            }
            const float lmax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
            const float gmax = sycl::reduce_over_group(sg, lmax, sycl::maximum<float>());
            const float sc = (gmax > 0.0f) ? (gmax * (1.0f / 7.0f)) : 0.0f;
            const float inv = (gmax > 0.0f) ? (7.0f / gmax) : 0.0f;
            const int q0 = (int)sycl::clamp(sycl::rint(v0 * inv), -8.0f, 7.0f) + 8;
            const int q1 = (int)sycl::clamp(sycl::rint(v1 * inv), -8.0f, 7.0f) + 8;
            out_q4[(size_t)row * (K / 2) + blk * 16 + lane] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            if (lane == 0) out_sc[(size_t)row * NB + blk] = (half)sc;
        }
    });
}

inline void k_df2_screen_q4_m7_sg16(
    const uint8_t* scr_q4, const half* scr_sc, int V_un,
    const int8_t* x_q8, const float* x_sc, float* raw_lg) {
    constexpr int K = df2_cfg::kH;
    constexpr int NB = K / 32;  // 72 blocks of 32 (matches Xe2 8x16x32 INT8 XMX K=32 1-to-1!)
#if INK_SY_HAS_JOINT_MATRIX
    if (is_bmg_gpu() && !env_truthy_arc("STRATA_INK_NO_DF2_XMX_SCR")) {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        const int n_wg64 = (V_un + 63) / 64;
        Q().submit([&](sycl::handler& h) {
            sycl::local_accessor<int8_t, 1>  sA(8 * 64, h);    // 0.50 KiB
            sycl::local_accessor<int8_t, 1>  sB(16 * 272, h);  // 4.25 KiB
            sycl::local_accessor<int32_t, 1> sC(4 * 128, h);   // 2.00 KiB -> 6.75 KiB total (8 WGs/core!)
            sycl::local_accessor<half, 1>    sSc(2 * 64, h);   // 0.25 KiB
            h.parallel_for(NR((size_t)n_wg64, 64), [V_un, scr_q4, scr_sc, x_q8, x_sc, raw_lg, sA, sB, sC, sSc](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int wg_row0 = (int)it.get_group(0) * 64;
                const int tid = (int)it.get_local_id(0);
                const int sgi = tid >> 4, lane = tid & 15;
                auto grp = it.get_group();
                auto sA_mp = sA.template get_multi_ptr<sycl::access::decorated::no>();
                auto sB_mp = sB.template get_multi_ptr<sycl::access::decorated::no>();
                auto sC_mp = sC.template get_multi_ptr<sycl::access::decorated::no>();
                (void)sA_mp; (void)sB_mp; (void)sC_mp;
#if INK_SY_DEV_JM_SG16
                auto sg = it.get_sub_group();
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> a_m;
                jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 16, jm::layout::ext_intel_packed> b_m;
                jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 16> c_m;
#endif
                int32_t* sB_i32 = reinterpret_cast<int32_t*>(sB.template get_multi_ptr<sycl::access::decorated::no>().get());
                sycl::uint4* sA_u4 = reinterpret_cast<sycl::uint4*>(sA.template get_multi_ptr<sycl::access::decorated::no>().get());
                const int gn_w = wg_row0 + tid;
                float f_acc[7] = {};

                auto unpack_lo4 = [](uint32_t v) -> int32_t {
                    const uint32_t b0 = (uint32_t)(uint8_t)((int8_t)((v & 0x0Fu) - 8));
                    const uint32_t b1 = (uint32_t)(uint8_t)((int8_t)(((v >> 8) & 0x0Fu) - 8));
                    const uint32_t b2 = (uint32_t)(uint8_t)((int8_t)(((v >> 16) & 0x0Fu) - 8));
                    const uint32_t b3 = (uint32_t)(uint8_t)((int8_t)(((v >> 24) & 0x0Fu) - 8));
                    return (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                };
                auto unpack_hi4 = [](uint32_t v) -> int32_t {
                    const uint32_t b0 = (uint32_t)(uint8_t)((int8_t)(((v >> 4) & 0x0Fu) - 8));
                    const uint32_t b1 = (uint32_t)(uint8_t)((int8_t)(((v >> 12) & 0x0Fu) - 8));
                    const uint32_t b2 = (uint32_t)(uint8_t)((int8_t)(((v >> 20) & 0x0Fu) - 8));
                    const uint32_t b3 = (uint32_t)(uint8_t)((int8_t)(((v >> 28) & 0x0Fu) - 8));
                    return (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                };

                for (int b0 = 0; b0 < NB; b0 += 2) {
                    if (tid < 32) {
                        const int r = tid >> 2, c16 = (tid & 3) * 16;
                        sA_u4[tid] = (r < 7) ? *reinterpret_cast<const sycl::uint4*>(x_q8 + (size_t)r * K + b0 * 32 + c16)
                                             : sycl::uint4(0u);
                    }
                    sycl::uint4 w0(0x88888888u), w1(0x88888888u);
                    sycl::half2 sc2((half)0.0f);
                    if (gn_w < V_un) {
                        const sycl::uint4* wp = reinterpret_cast<const sycl::uint4*>(scr_q4 + (size_t)gn_w * (K / 2)) + b0;
                        w0 = wp[0];
                        w1 = wp[1];
                        sc2 = *reinterpret_cast<const sycl::half2*>(scr_sc + (size_t)gn_w * NB + b0);
                    }
                    sSc[0 * 64 + tid] = sc2.x();
                    sSc[1 * 64 + tid] = sc2.y();
                    sB_i32[0  * 68 + tid] = unpack_lo4(w0.x()); sB_i32[1  * 68 + tid] = unpack_lo4(w0.y());
                    sB_i32[2  * 68 + tid] = unpack_lo4(w0.z()); sB_i32[3  * 68 + tid] = unpack_lo4(w0.w());
                    sB_i32[4  * 68 + tid] = unpack_hi4(w0.x()); sB_i32[5  * 68 + tid] = unpack_hi4(w0.y());
                    sB_i32[6  * 68 + tid] = unpack_hi4(w0.z()); sB_i32[7  * 68 + tid] = unpack_hi4(w0.w());
                    sB_i32[8  * 68 + tid] = unpack_lo4(w1.x()); sB_i32[9  * 68 + tid] = unpack_lo4(w1.y());
                    sB_i32[10 * 68 + tid] = unpack_lo4(w1.z()); sB_i32[11 * 68 + tid] = unpack_lo4(w1.w());
                    sB_i32[12 * 68 + tid] = unpack_hi4(w1.x()); sB_i32[13 * 68 + tid] = unpack_hi4(w1.y());
                    sB_i32[14 * 68 + tid] = unpack_hi4(w1.z()); sB_i32[15 * 68 + tid] = unpack_hi4(w1.w());
                    sycl::group_barrier(grp);
#if INK_SY_DEV_JM_SG16
                    auto pS = sC_mp + sgi * 128;
                    const float ws0 = (float)sSc[0 * 64 + tid];
                    const float ws1 = (float)sSc[1 * 64 + tid];
                    jm::joint_matrix_fill(sg, c_m, 0);
                    jm::joint_matrix_load(sg, a_m, sA_mp, 64);
                    jm::joint_matrix_load(sg, b_m, sB_mp + sgi * 64, 272);
                    jm::joint_matrix_mad(sg, c_m, a_m, b_m, c_m);
                    jm::joint_matrix_store(sg, c_m, pS, 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int m = 0; m < 7; ++m) f_acc[m] += (float)pS[m * 16 + lane] * ws0;
                    sycl::group_barrier(sg);

                    jm::joint_matrix_fill(sg, c_m, 0);
                    jm::joint_matrix_load(sg, a_m, sA_mp + 32, 64);
                    jm::joint_matrix_load(sg, b_m, sB_mp + 8 * 272 + sgi * 64, 272);
                    jm::joint_matrix_mad(sg, c_m, a_m, b_m, c_m);
                    jm::joint_matrix_store(sg, c_m, pS, 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int m = 0; m < 7; ++m) f_acc[m] += (float)pS[m * 16 + lane] * ws1;
#endif
                    sycl::group_barrier(grp);
                }
                if (gn_w < V_un) {
#pragma unroll
                    for (int m = 0; m < 7; ++m) raw_lg[(size_t)m * V_un + gn_w] = f_acc[m] * x_sc[m];
                }
                (void)lane;
            });
        });
        return;
    }
#endif
    const int n_wg = (V_un + 15) / 16;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::uint4, 1> sX_lo(7 * NB, h);
        sycl::local_accessor<sycl::uint4, 1> sX_hi(7 * NB, h);
        sycl::local_accessor<int32_t, 1> sX_off(7 * NB, h);
        h.parallel_for(NR((size_t)n_wg, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int tid = (int)it.get_local_id(0);
            for (int idx = tid; idx < 7 * NB; idx += 256) {
                const int m = idx / NB, b = idx % NB;
                const sycl::uint4* xp = reinterpret_cast<const sycl::uint4*>(x_q8 + (size_t)m * K + b * 32);
                const sycl::uint4 xl = xp[0], xh = xp[1];
                sX_lo[idx] = xl;
                sX_hi[idx] = xh;
                int32_t ones = 0x08080808;
                int32_t s8 = 0;
                s8 = dp4a_s8(ones, (int32_t)xl.x(), s8);
                s8 = dp4a_s8(ones, (int32_t)xl.y(), s8);
                s8 = dp4a_s8(ones, (int32_t)xl.z(), s8);
                s8 = dp4a_s8(ones, (int32_t)xl.w(), s8);
                s8 = dp4a_s8(ones, (int32_t)xh.x(), s8);
                s8 = dp4a_s8(ones, (int32_t)xh.y(), s8);
                s8 = dp4a_s8(ones, (int32_t)xh.z(), s8);
                s8 = dp4a_s8(ones, (int32_t)xh.w(), s8);
                sX_off[idx] = s8;
            }
            sycl::group_barrier(it.get_group());

            const int sgi = tid >> 4, lane = tid & 15;
            const int row = (int)it.get_group(0) * 16 + sgi;
            if (row >= V_un) return;
            const sycl::uint4* wp = reinterpret_cast<const sycl::uint4*>(scr_q4 + (size_t)row * (K / 2));
            const half* sp = scr_sc + (size_t)row * NB;
            float acc[7] = {};
            for (int b = lane; b < NB; b += 16) {
                const sycl::uint4 wv = wp[b];
                const float wsc = (float)sp[b];
                const uint32_t lo0 = wv.x() & 0x0F0F0F0Fu, lo1 = wv.y() & 0x0F0F0F0Fu;
                const uint32_t lo2 = wv.z() & 0x0F0F0F0Fu, lo3 = wv.w() & 0x0F0F0F0Fu;
                const uint32_t hi0 = (wv.x() >> 4) & 0x0F0F0F0Fu, hi1 = (wv.y() >> 4) & 0x0F0F0F0Fu;
                const uint32_t hi2 = (wv.z() >> 4) & 0x0F0F0F0Fu, hi3 = (wv.w() >> 4) & 0x0F0F0F0Fu;
#pragma unroll
                for (int m = 0; m < 7; ++m) {
                    const int idx = m * NB + b;
                    const sycl::uint4 xl = sX_lo[idx];
                    const sycl::uint4 xh = sX_hi[idx];
                    int32_t isum = -sX_off[idx];
                    isum = dp4a_s8((int32_t)lo0, (int32_t)xl.x(), isum);
                    isum = dp4a_s8((int32_t)lo1, (int32_t)xl.y(), isum);
                    isum = dp4a_s8((int32_t)lo2, (int32_t)xl.z(), isum);
                    isum = dp4a_s8((int32_t)lo3, (int32_t)xl.w(), isum);
                    isum = dp4a_s8((int32_t)hi0, (int32_t)xh.x(), isum);
                    isum = dp4a_s8((int32_t)hi1, (int32_t)xh.y(), isum);
                    isum = dp4a_s8((int32_t)hi2, (int32_t)xh.z(), isum);
                    isum = dp4a_s8((int32_t)hi3, (int32_t)xh.w(), isum);
                    acc[m] += (float)isum * wsc;
                }
            }
            for (int m = 0; m < 7; ++m) {
                const float s = sg_sum(it, acc[m]);
                if (lane == 0) raw_lg[(size_t)m * V_un + row] = s * x_sc[m];
            }
        });
    });
}

// 2-Launch Coalesced L2-Resident Disjoint-Partition Top-16 + Exact Softcapped Tail!
// Stage 1: 32 contiguous chunks per row (100% coalesced L2 reads!) emit local Top-16 (stg_v, stg_i) AND
//          local non-local-Top-16 tail (stg_m, stg_l) in L1 cache.
// Stage 2: 7 WGs Bitonic-sort the 512 chunk winners -> 0..15 = global Top-16, and 16..511 are ADDED
//          (positive-only, zero cancellation!) to (stg_m, stg_l) -> exact global (tail_m, tail_l)!
inline void k_df2_top16_tail_fast_sg16(
    const float* raw_logits, int V, int n_rows,
    float* top_val, int32_t* top_idx, float* tail_m, float* tail_l,
    float* stg_v, int32_t* stg_i, float* stg_m, float* stg_l) {
    const float cap = df2_cfg::kCap, icap = 1.0f / df2_cfg::kCap;
    const int chunk_sz = (V + 31) / 32;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> sh_top(16, h);
        sycl::local_accessor<float, 1> sh_red(16, h);
        h.parallel_for(NR2(32, (size_t)n_rows, 256), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int r = (int)it.get_group(0), g = (int)it.get_group(1), tid = (int)it.get_local_id(1);
            auto grp = it.get_group();
            const float* row = raw_logits + (size_t)r * V;
            const int i_beg = g * chunk_sz;
            const int i_end = sycl::min(V, i_beg + chunk_sz);
            constexpr int TK = 4;
            float lv[TK] = {-1e38f, -1e38f, -1e38f, -1e38f};
            int32_t li[TK] = {V, V, V, V};
            for (int i = i_beg + tid; i < i_end; i += 256) {
                const float v = row[i];
                if (v > lv[TK - 1] || (v == lv[TK - 1] && i < li[TK - 1])) {
                    int j = TK - 1;
                    while (j > 0 && (v > lv[j - 1] || (v == lv[j - 1] && i < li[j - 1]))) {
                        lv[j] = lv[j - 1]; li[j] = li[j - 1]; --j;
                    }
                    lv[j] = v; li[j] = i;
                }
            }
            int cur = 0;
            const size_t base = ((size_t)r * 32 + g) * 16;
            for (int k = 0; k < 16; ++k) {
                float cv = (cur < TK) ? lv[cur] : -1e38f;
                int32_t ci = (cur < TK) ? li[cur] : V;
                const float mx = sycl::reduce_over_group(grp, cv, sycl::maximum<float>());
                const int32_t bi = sycl::reduce_over_group(grp, (cv == mx) ? ci : V, sycl::minimum<int32_t>());
                if (tid == 0) {
                    stg_v[base + k] = mx;
                    stg_i[base + k] = bi;
                    sh_top[k] = bi;
                }
                if (ci == bi && cur < TK) {
                    ++cur;
                    if (cur == TK && k + 1 < 16) {
                        const float pv = lv[TK - 1]; const int32_t pi = li[TK - 1];
                        for (int q = 0; q < TK; ++q) { lv[q] = -1e38f; li[q] = V; }
                        for (int i = i_beg + tid; i < i_end; i += 256) {
                            const float v = row[i];
                            if (v > pv || (v == pv && i <= pi)) continue;
                            if (v > lv[TK - 1] || (v == lv[TK - 1] && i < li[TK - 1])) {
                                int j = TK - 1;
                                while (j > 0 && (v > lv[j - 1] || (v == lv[j - 1] && i < li[j - 1]))) {
                                    lv[j] = lv[j - 1]; li[j] = li[j - 1]; --j;
                                }
                                lv[j] = v; li[j] = i;
                            }
                        }
                        cur = 0;
                    }
                }
                sycl::group_barrier(grp);
            }
            float m_loc = -1e30f, l_loc = 0.0f;
            for (int i = i_beg + tid; i < i_end; i += 256) {
                bool in_top = false;
#pragma unroll
                for (int k = 0; k < 16; ++k) if (sh_top[k] == i) { in_top = true; break; }
                if (!in_top) {
                    const float sv = cap * sycl::tanh(sycl::clamp(row[i] * icap, -15.0f, 15.0f));
                    const float mn = sycl::fmax(m_loc, sv);
                    l_loc = l_loc * sycl::exp(m_loc - mn) + sycl::exp(sv - mn);
                    m_loc = mn;
                }
            }
            const float gm = sycl::reduce_over_group(grp, m_loc, sycl::maximum<float>());
            const float gl = (gm > -1e29f) ? wg_sum16(it, l_loc * sycl::exp(m_loc - gm), sh_red) : 0.0f;
            if (tid == 0) {
                stg_m[r * 32 + g] = gm;
                stg_l[r * 32 + g] = gl;
            }
        });
    });

    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sv(512, h);
        sycl::local_accessor<int32_t, 1> si(512, h);
        sycl::local_accessor<float, 1> sh_red(16, h);
        h.parallel_for(NR((size_t)n_rows, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int r = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            auto grp = it.get_group();
            const size_t base = (size_t)r * 512;
            sv[tid] = stg_v[base + tid]; si[tid] = stg_i[base + tid];
            sv[tid + 256] = stg_v[base + tid + 256]; si[tid + 256] = stg_i[base + tid + 256];
            sycl::group_barrier(grp);
            for (int k = 2; k <= 512; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int low = tid & (j - 1);
                    const int ix = (tid << 1) - low;
                    const int iy = ix ^ j;
                    const bool dir_desc = ((ix & k) == 0);
                    const float va = sv[ix], vb = sv[iy];
                    const int32_t ia = si[ix], ib = si[iy];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (a_better != dir_desc) { sv[ix] = vb; si[ix] = ib; sv[iy] = va; si[iy] = ia; }
                    sycl::group_barrier(grp);
                }
            }
            if (tid < df2_cfg::kTopK) {
                top_val[(size_t)r * df2_cfg::kTopK + tid] = sv[tid];
                top_idx[(size_t)r * df2_cfg::kTopK + tid] = si[tid];
            }
            // Merge (stg_m[0..31], stg_l[0..31]) + promoted non-global-Top16 candidates sv[16..511]!
            float m_loc = (tid < 32) ? stg_m[r * 32 + tid] : -1e30f;
            float l_loc = (tid < 32) ? stg_l[r * 32 + tid] : 0.0f;
            for (int q = tid; q < 512; q += 256) {
                if (q >= df2_cfg::kTopK && si[q] < V) {
                    const float scv = cap * sycl::tanh(sycl::clamp(sv[q] * icap, -15.0f, 15.0f));
                    const float mn = sycl::fmax(m_loc, scv);
                    l_loc = l_loc * sycl::exp(m_loc - mn) + sycl::exp(scv - mn);
                    m_loc = mn;
                }
            }
            const float gm = sycl::reduce_over_group(grp, m_loc, sycl::maximum<float>());
            const float gl = (gm > -1e29f) ? wg_sum16(it, l_loc * sycl::exp(m_loc - gm), sh_red) : 0.0f;
            if (tid == 0) {
                tail_m[r] = gm;
                tail_l[r] = gl;
            }
        });
    });
}

// In-place per-head RMSNorm + NeoX half-split RoPE (theta=10000) for block Q [8, 32, 128] or K [8, 8, 128]
inline void k_df2_qk_norm_rope_sg16(float* buf, const float* norm_w, int n_heads, int pos0) {
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        sycl::local_accessor<float, 1> xn(128, h);
        h.parallel_for(NR2((size_t)n_heads, df2_cfg::kBlock, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int r = (int)it.get_group(0), hd = (int)it.get_group(1), d = (int)it.get_local_id(1);
            float* p = buf + ((size_t)r * n_heads + hd) * df2_cfg::kHD;
            const float v = p[d];
            const float inv = sycl::rsqrt(wg_sum16(it, v * v, sh) / (float)df2_cfg::kHD + df2_cfg::kEps);
            xn[d] = v * inv * norm_w[d];
            sycl::group_barrier(it.get_group());
            const int half_d = d & 63;
            const int other = (d < 64) ? (d + 64) : (d - 64);
            const float ang = (float)(pos0 + r) * sycl::pow(df2_cfg::kTheta, -2.0f * (float)half_d / (float)df2_cfg::kHD);
            const float cs = sycl::cos(ang), sn = sycl::sin(ang);
            p[d] = (d < 64) ? (xn[d] * cs - xn[other] * sn) : (xn[d] * cs + xn[other] * sn);
        });
    });
}

// Non-causal intra-block + SWA-2048 ring-context attention (32Q : 8KV GQA, scale 1/sqrt(128))
// Row t in 0..7 attends to:
//   - context cells `cell` in [max(0, pos0 + t - 2047), min(ctx_hi, pos0)) from ring_k/ring_v
//   - all 8 block cells `b` in 0..7 (positions pos0..pos0+7) from blk_k/blk_v!
inline void k_df2_block_attn_sg16(
    const float* q_buf, const float* blk_k, const float* blk_v,
    const half* ring_k, const half* ring_v, float* out_buf,
    int slot, int pos0, int ctx_lo, int ctx_hi,
    const Df2StepMeta* d_meta = nullptr) {
    const float scale = 1.0f / std::sqrt((float)df2_cfg::kHD);
    // 4-Head GQA Shared + 128-bit LSC half8 Vectorized Attention (NR2(8, 8, 128) = 64 WGs -> 4.0x less KV DRAM/L2 traffic!)
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_m(4 * 8, h);
        sycl::local_accessor<float, 1> sh_l(4 * 8, h);
        sycl::local_accessor<float, 1> sh_o(4 * 8 * df2_cfg::kHD, h);  // 16.0 KiB
        h.parallel_for(NR2(df2_cfg::kKVH, df2_cfg::kBlock, 128), [=](sycl::nd_item<2> it) INK_REQD_SG16 {
            const int r = (int)it.get_group(0), kh = (int)it.get_group(1);
            const int tid = (int)it.get_local_id(1);
            const int sg = tid >> 4, lane = tid & 15;
            const int sl = d_meta ? d_meta->slot : slot;
            const int p0 = d_meta ? d_meta->anchor_pos : pos0;
            const int clo = d_meta ? d_meta->clo : ctx_lo;
            const int chi = d_meta ? d_meta->chi : ctx_hi;

            float qv[4][8], o_acc[4][8];
            float m_max[4], l_sum[4];
#pragma unroll
            for (int hs = 0; hs < 4; ++hs) {
                const int head = kh * 4 + hs;
                const float* qp = q_buf + ((size_t)r * df2_cfg::kQH + head) * df2_cfg::kHD + lane * 8;
                const sycl::float4 q0 = *reinterpret_cast<const sycl::float4*>(qp);
                const sycl::float4 q1 = *reinterpret_cast<const sycl::float4*>(qp + 4);
                qv[hs][0] = q0.x() * scale; qv[hs][1] = q0.y() * scale; qv[hs][2] = q0.z() * scale; qv[hs][3] = q0.w() * scale;
                qv[hs][4] = q1.x() * scale; qv[hs][5] = q1.y() * scale; qv[hs][6] = q1.z() * scale; qv[hs][7] = q1.w() * scale;
#pragma unroll
                for (int u = 0; u < 8; ++u) o_acc[hs][u] = 0.0f;
                m_max[hs] = -1e30f;
                l_sum[hs] = 0.0f;
            }

            const int lo = sycl::max(clo, p0 + r - (df2_cfg::kWindow - 1));
            const int c_end = sycl::min(chi, p0);
            const size_t slot_base = (size_t)sl * df2_cfg::kRingCap;

            // 1. Context cells in ring [lo, c_end) - 128-bit vec<half, 8> shared across all 4 GQA heads!
            for (int k = lo + sg; k < c_end; k += 8) {
                const int cell = k % df2_cfg::kRingCap;
                const size_t kv_off = ((slot_base + cell) * df2_cfg::kKVH + kh) * df2_cfg::kHD + lane * 8;
                const sycl::vec<half, 8> kv8 = *reinterpret_cast<const sycl::vec<half, 8>*>(ring_k + kv_off);
                const sycl::vec<half, 8> vv8 = *reinterpret_cast<const sycl::vec<half, 8>*>(ring_v + kv_off);
                float kf[8], vf[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) { kf[u] = (float)kv8[u]; vf[u] = (float)vv8[u]; }
#pragma unroll
                for (int hs = 0; hs < 4; ++hs) {
                    float dt = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) dt += qv[hs][u] * kf[u];
                    const float sc = sg_sum(it, dt);
                    const float mn = sycl::fmax(m_max[hs], sc);
                    const float corr = sycl::exp(m_max[hs] - mn);
                    const float p = sycl::exp(sc - mn);
                    l_sum[hs] = l_sum[hs] * corr + p;
                    m_max[hs] = mn;
#pragma unroll
                    for (int u = 0; u < 8; ++u) o_acc[hs][u] = o_acc[hs][u] * corr + p * vf[u];
                }
            }

            // 2. Non-causal intra-block cells 0..7 (each of 8 SGs takes 1 block cell sg, shared across 4 GQA heads!)
            {
                const int b = sg;
                const size_t boff = ((size_t)b * df2_cfg::kKVH + kh) * df2_cfg::kHD + lane * 8;
                const sycl::float4 k0 = *reinterpret_cast<const sycl::float4*>(blk_k + boff);
                const sycl::float4 k1 = *reinterpret_cast<const sycl::float4*>(blk_k + boff + 4);
                const sycl::float4 v0 = *reinterpret_cast<const sycl::float4*>(blk_v + boff);
                const sycl::float4 v1 = *reinterpret_cast<const sycl::float4*>(blk_v + boff + 4);
                const float kf[8] = {k0.x(), k0.y(), k0.z(), k0.w(), k1.x(), k1.y(), k1.z(), k1.w()};
                const float vf[8] = {v0.x(), v0.y(), v0.z(), v0.w(), v1.x(), v1.y(), v1.z(), v1.w()};
#pragma unroll
                for (int hs = 0; hs < 4; ++hs) {
                    float dt = 0.0f;
#pragma unroll
                    for (int u = 0; u < 8; ++u) dt += qv[hs][u] * kf[u];
                    const float sc = sg_sum(it, dt);
                    const float mn = sycl::fmax(m_max[hs], sc);
                    const float corr = sycl::exp(m_max[hs] - mn);
                    const float p = sycl::exp(sc - mn);
                    l_sum[hs] = l_sum[hs] * corr + p;
                    m_max[hs] = mn;
#pragma unroll
                    for (int u = 0; u < 8; ++u) o_acc[hs][u] = o_acc[hs][u] * corr + p * vf[u];
                }
            }

#pragma unroll
            for (int hs = 0; hs < 4; ++hs) {
                if (lane == 0) { sh_m[hs * 8 + sg] = m_max[hs]; sh_l[hs * 8 + sg] = l_sum[hs]; }
#pragma unroll
                for (int u = 0; u < 8; ++u) sh_o[(hs * 8 + sg) * df2_cfg::kHD + lane * 8 + u] = o_acc[hs][u];
            }
            sycl::group_barrier(it.get_group());

            if (sg < 4) {
                const int hs = sg;
                const int head = kh * 4 + hs;
                float gm = -1e30f;
                for (int s = 0; s < 8; ++s) gm = sycl::fmax(gm, sh_m[hs * 8 + s]);
                float gl = 0.0f, go[8] = {};
                for (int s = 0; s < 8; ++s) {
                    const float w = sycl::exp(sh_m[hs * 8 + s] - gm);
                    gl += sh_l[hs * 8 + s] * w;
#pragma unroll
                    for (int u = 0; u < 8; ++u) go[u] += sh_o[(hs * 8 + s) * df2_cfg::kHD + lane * 8 + u] * w;
                }
                const float il = 1.0f / gl;
                float* op = out_buf + ((size_t)r * df2_cfg::kQH + head) * df2_cfg::kHD + lane * 8;
#pragma unroll
                for (int u = 0; u < 8; ++u) op[u] = go[u] * il;
            }
        });
    });
}

// Standard SwiGLU: silu(gate) * up (NOT SITU!)
inline void k_df2_swiglu_sg16(const float* g, const float* u, float* out, int total) {
    Q().parallel_for(NR((total + 255) / 256, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
        const int i = (int)it.get_global_id(0);
        if (i < total) {
            const float gv = g[i];
            out[i] = (gv / (1.0f + sycl::exp(-gv))) * u[i];
        }
    });
}

// Extract exact top-16 raw logits + full-vocab softcapped tail (m_t, l_t) for 7 draft rows!
inline void k_df2_top16_tail_sg16(
    const float* raw_logits, int V, int n_rows,
    float* top_val, int32_t* top_idx, float* tail_m, float* tail_l) {
    const float cap = df2_cfg::kCap, icap = 1.0f / df2_cfg::kCap;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> sh_top(df2_cfg::kTopK, h);
        sycl::local_accessor<float, 1> sh_red(16, h);
        h.parallel_for(NR(n_rows, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int r = (int)it.get_group(0), tid = (int)it.get_local_id(0);
            auto grp = it.get_group();
            const float* row = raw_logits + (size_t)r * V;

            // 1. Per-thread top-4 exact tracking (16 rounds guaranteed exact across 256 threads with refill guard)
            constexpr int TK = 4;
            float lv[TK] = {-1e38f, -1e38f, -1e38f, -1e38f};
            int32_t li[TK] = {V, V, V, V};
            for (int i = tid; i < V; i += 256) {
                const float v = row[i];
                if (v > lv[TK - 1] || (v == lv[TK - 1] && i < li[TK - 1])) {
                    int j = TK - 1;
                    while (j > 0 && (v > lv[j - 1] || (v == lv[j - 1] && i < li[j - 1]))) {
                        lv[j] = lv[j - 1]; li[j] = li[j - 1]; --j;
                    }
                    lv[j] = v; li[j] = i;
                }
            }
            int cur = 0;
            for (int k = 0; k < df2_cfg::kTopK; ++k) {
                float cv = (cur < TK) ? lv[cur] : -1e38f;
                int32_t ci = (cur < TK) ? li[cur] : V;
                const float mx = sycl::reduce_over_group(grp, cv, sycl::maximum<float>());
                const int32_t cand = (cv == mx) ? ci : V;
                const int32_t bi = sycl::reduce_over_group(grp, cand, sycl::minimum<int32_t>());
                if (tid == 0) {
                    top_val[(size_t)r * df2_cfg::kTopK + k] = mx;
                    top_idx[(size_t)r * df2_cfg::kTopK + k] = bi;
                    sh_top[k] = bi;
                }
                if (ci == bi && cur < TK) {
                    ++cur;
                    if (cur == TK && k + 1 < df2_cfg::kTopK) {
                        float pv = lv[TK - 1]; int32_t pi = li[TK - 1];
                        for (int q = 0; q < TK; ++q) { lv[q] = -1e38f; li[q] = V; }
                        for (int i = tid; i < V; i += 256) {
                            const float v = row[i];
                            if (v > pv || (v == pv && i <= pi)) continue;
                            if (v > lv[TK - 1] || (v == lv[TK - 1] && i < li[TK - 1])) {
                                int j = TK - 1;
                                while (j > 0 && (v > lv[j - 1] || (v == lv[j - 1] && i < li[j - 1]))) {
                                    lv[j] = lv[j - 1]; li[j] = li[j - 1]; --j;
                                }
                                lv[j] = v; li[j] = i;
                            }
                        }
                        cur = 0;
                    }
                }
                sycl::group_barrier(grp);
            }

            // 2. Compute softcapped tail max m_t and sum l_t over all j not in sh_top[0..15]
            float lm = -1e30f;
            for (int i = tid; i < V; i += 256) {
                bool in_top = false;
                for (int k = 0; k < df2_cfg::kTopK; ++k) if (sh_top[k] == i) { in_top = true; break; }
                if (!in_top) {
                    const float sv = cap * sycl::tanh(sycl::clamp(row[i] * icap, -15.0f, 15.0f));
                    lm = sycl::fmax(lm, sv);
                }
            }
            const float gm = sycl::reduce_over_group(grp, lm, sycl::maximum<float>());
            float ls = 0.0f;
            for (int i = tid; i < V; i += 256) {
                bool in_top = false;
                for (int k = 0; k < df2_cfg::kTopK; ++k) if (sh_top[k] == i) { in_top = true; break; }
                if (!in_top) {
                    const float sv = cap * sycl::tanh(sycl::clamp(row[i] * icap, -15.0f, 15.0f));
                    ls += sycl::exp(sv - gm);
                }
            }
            const float gl = wg_sum16(it, ls, sh_red);
            if (tid == 0) {
                tail_m[r] = gm;
                tail_l[r] = gl;
            }
        });
    });
}

// Sequential 7-step rank-256 bilinear selector + conditioned 2-branch fork rollout on GPU
// (1 WG of 256 threads: 1 thread per rank dim k=0..255, 100% WG-uniform barriers, SYCL graph capturable!)
inline void k_df2_select7_sg16(
    const float* top_val, const int32_t* top_idx, const float* tail_m, const float* tail_l,
    const float* g_proj, const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
    int32_t anchor_tok, int32_t* out_draft, float* out_conf,
    const Df2StepMeta* d_meta = nullptr, Df2ForkInfo* out_fork = nullptr) {
    const float cap = df2_cfg::kCap, icap = 1.0f / df2_cfg::kCap;
    Q().submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_red(16, h);
        sycl::local_accessor<float, 1> sh_sc(df2_cfg::kTopK, h);
        sycl::local_accessor<int32_t, 1> sh_prev(4, h);
        h.parallel_for(NR(1, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int k = (int)it.get_local_id(0);
            auto grp = it.get_group();
            if (k == 0) {
                sh_prev[0] = d_meta ? d_meta->anchor_tok : anchor_tok;
                sh_prev[1] = -1; sh_prev[2] = -1; sh_prev[3] = -1;
                if (out_fork) {
                    out_fork->fork_step = -1; out_fork->alt_id = -1;
                    out_fork->alt_conf = 0.0f; out_fork->alt_ev = 0.0f;
                    out_fork->br1_tok[0] = -1; out_fork->br1_tok[1] = -1;
                    out_fork->br1_conf[0] = 0.0f; out_fork->br1_conf[1] = 0.0f;
                    out_fork->fork2_step = -1; out_fork->alt2_id = -1;
                    out_fork->alt2_conf = 0.0f; out_fork->alt2_ev = 0.0f;
                    out_fork->br2_tok1 = -1; out_fork->br2_conf1 = 0.0f;
                }
            }
            sycl::group_barrier(grp);

            float cum_surv = 1.0f;
            int32_t f1_step = -1, f1_id = -1, f2_step = -1, f2_id = -1;
            float   f1_conf = 0.0f, f1_ev = 0.0f, f2_conf = 0.0f, f2_ev = 0.0f;

            auto consider_fork = [&](int st, int32_t tid_c, float p_c, float ev_c) {
                if (tid_c < 0 || ev_c <= 0.0f) return;
                if (ev_c > f1_ev) {
                    f2_step = f1_step; f2_id = f1_id; f2_conf = f1_conf; f2_ev = f1_ev;
                    f1_step = st;      f1_id = tid_c; f1_conf = p_c;     f1_ev = ev_c;
                } else if (ev_c > f2_ev && !(st == f1_step && tid_c == f1_id)) {
                    f2_step = st;      f2_id = tid_c; f2_conf = p_c;     f2_ev = ev_c;
                }
            };

            for (int d = 0; d < 7; ++d) {
                const int32_t prev = sh_prev[0];
                const float pg = bf16_to_f32(pred_cb_bf16[(size_t)prev * df2_cfg::kRank + k])
                               * g_proj[(size_t)d * df2_cfg::kRank + k];
                for (int c = 0; c < df2_cfg::kTopK; ++c) {
                    const int32_t cid = top_idx[(size_t)d * df2_cfg::kTopK + c];
                    const float prod = pg * bf16_to_f32(succ_cb_bf16[(size_t)cid * df2_cfg::kRank + k]);
                    const float dot = wg_sum16(it, prod, sh_red);
                    if (k == 0) sh_sc[c] = top_val[(size_t)d * df2_cfg::kTopK + c] + dot;
                    sycl::group_barrier(grp);
                }
                if (k == 0) {
                    int best = 0, sec = -1, thd = -1;
                    float best_s = sh_sc[0], sec_s = -1e38f, thd_s = -1e38f;
                    for (int c = 1; c < df2_cfg::kTopK; ++c) {
                        if (sh_sc[c] > best_s) {
                            thd = sec; thd_s = sec_s;
                            sec = best; sec_s = best_s;
                            best_s = sh_sc[c]; best = c;
                        } else if (sh_sc[c] > sec_s) {
                            thd = sec; thd_s = sec_s;
                            sec = c; sec_s = sh_sc[c];
                        } else if (sh_sc[c] > thd_s) {
                            thd = c; thd_s = sh_sc[c];
                        }
                    }
                    const int32_t pick = top_idx[(size_t)d * df2_cfg::kTopK + best];
                    out_draft[d] = pick;
                    sh_prev[0] = pick;

                    // Calibrated softmax confidence with exact full-vocab tail!
                    float sc_cap[df2_cfg::kTopK];
                    float m_ref = tail_m[d];
                    for (int c = 0; c < df2_cfg::kTopK; ++c) {
                        sc_cap[c] = cap * sycl::tanh(sycl::clamp(sh_sc[c] * icap, -15.0f, 15.0f));
                        if (sc_cap[c] > m_ref) m_ref = sc_cap[c];
                    }
                    float sum16 = 0.0f;
                    for (int c = 0; c < df2_cfg::kTopK; ++c) sum16 += sycl::exp(sc_cap[c] - m_ref);
                    const float denom = sum16 + tail_l[d] * sycl::exp(tail_m[d] - m_ref);
                    const float p_best = (denom > 0.0f) ? (sycl::exp(sc_cap[best] - m_ref) / denom) : 0.0f;
                    out_conf[d] = p_best;
                    if (out_fork && d <= 4 && denom > 0.0f) {
                        if (sec >= 0) {
                            const float p_sec = sycl::exp(sc_cap[sec] - m_ref) / denom;
                            consider_fork(d, top_idx[(size_t)d * df2_cfg::kTopK + sec], p_sec, cum_surv * p_sec);
                        }
                        if (d <= 2 && thd >= 0) {
                            const float p_thd = sycl::exp(sc_cap[thd] - m_ref) / denom;
                            consider_fork(d, top_idx[(size_t)d * df2_cfg::kTopK + thd], p_thd, cum_surv * p_thd);
                        }
                    }
                    cum_surv *= p_best;
                }
                sycl::group_barrier(grp);
            }

            if (out_fork) {
                if (k == 0) {
                    out_fork->fork_step  = f1_step; out_fork->alt_id    = f1_id;
                    out_fork->alt_conf   = f1_conf; out_fork->alt_ev    = f1_ev;
                    out_fork->fork2_step = f2_step; out_fork->alt2_id   = f2_id;
                    out_fork->alt2_conf  = f2_conf; out_fork->alt2_ev   = f2_ev;
                    sh_prev[0] = f1_id;
                    sh_prev[1] = f1_step;
                    sh_prev[2] = f2_id;
                    sh_prev[3] = f2_step;
                }
                sycl::group_barrier(grp);

                // Conditioned 2-step rollout for Branch 1 (at f1_step + 1, f1_step + 2)
                const int b1_s = sh_prev[1];
                for (int r = 0; r < 2; ++r) {
                    const int dd = b1_s + 1 + r;
                    if (b1_s >= 0 && dd < 7) {
                        const int32_t prev = sh_prev[0];
                        const float pg = bf16_to_f32(pred_cb_bf16[(size_t)prev * df2_cfg::kRank + k])
                                       * g_proj[(size_t)dd * df2_cfg::kRank + k];
                        for (int c = 0; c < df2_cfg::kTopK; ++c) {
                            const int32_t cid = top_idx[(size_t)dd * df2_cfg::kTopK + c];
                            const float prod = pg * bf16_to_f32(succ_cb_bf16[(size_t)cid * df2_cfg::kRank + k]);
                            const float dot = wg_sum16(it, prod, sh_red);
                            if (k == 0) sh_sc[c] = top_val[(size_t)dd * df2_cfg::kTopK + c] + dot;
                            sycl::group_barrier(grp);
                        }
                        if (k == 0) {
                            int best = 0;
                            float best_s = sh_sc[0];
                            for (int c = 1; c < df2_cfg::kTopK; ++c) {
                                if (sh_sc[c] > best_s) { best_s = sh_sc[c]; best = c; }
                            }
                            const int32_t pick = top_idx[(size_t)dd * df2_cfg::kTopK + best];
                            sh_prev[0] = pick;
                            float sc_cap[df2_cfg::kTopK];
                            float m_ref = tail_m[dd];
                            for (int c = 0; c < df2_cfg::kTopK; ++c) {
                                sc_cap[c] = cap * sycl::tanh(sycl::clamp(sh_sc[c] * icap, -15.0f, 15.0f));
                                if (sc_cap[c] > m_ref) m_ref = sc_cap[c];
                            }
                            float sum16 = 0.0f;
                            for (int c = 0; c < df2_cfg::kTopK; ++c) sum16 += sycl::exp(sc_cap[c] - m_ref);
                            const float denom = sum16 + tail_l[dd] * sycl::exp(tail_m[dd] - m_ref);
                            out_fork->br1_tok[r]  = pick;
                            out_fork->br1_conf[r] = (denom > 0.0f) ? (sycl::exp(sc_cap[best] - m_ref) / denom) : 0.0f;
                        }
                        sycl::group_barrier(grp);
                    }
                }

                // Conditioned 1-step rollout for Branch 2 (at f2_step + 1)
                const int b2_s = sh_prev[3];
                const int dd2 = b2_s + 1;
                if (b2_s >= 0 && dd2 < 7) {
                    const int32_t prev2 = sh_prev[2];
                    const float pg2 = bf16_to_f32(pred_cb_bf16[(size_t)prev2 * df2_cfg::kRank + k])
                                    * g_proj[(size_t)dd2 * df2_cfg::kRank + k];
                    for (int c = 0; c < df2_cfg::kTopK; ++c) {
                        const int32_t cid = top_idx[(size_t)dd2 * df2_cfg::kTopK + c];
                        const float prod = pg2 * bf16_to_f32(succ_cb_bf16[(size_t)cid * df2_cfg::kRank + k]);
                        const float dot = wg_sum16(it, prod, sh_red);
                        if (k == 0) sh_sc[c] = top_val[(size_t)dd2 * df2_cfg::kTopK + c] + dot;
                        sycl::group_barrier(grp);
                    }
                    if (k == 0) {
                        int best = 0;
                        float best_s = sh_sc[0];
                        for (int c = 1; c < df2_cfg::kTopK; ++c) {
                            if (sh_sc[c] > best_s) { best_s = sh_sc[c]; best = c; }
                        }
                        const int32_t pick = top_idx[(size_t)dd2 * df2_cfg::kTopK + best];
                        float sc_cap[df2_cfg::kTopK];
                        float m_ref = tail_m[dd2];
                        for (int c = 0; c < df2_cfg::kTopK; ++c) {
                            sc_cap[c] = cap * sycl::tanh(sycl::clamp(sh_sc[c] * icap, -15.0f, 15.0f));
                            if (sc_cap[c] > m_ref) m_ref = sc_cap[c];
                        }
                        float sum16 = 0.0f;
                        for (int c = 0; c < df2_cfg::kTopK; ++c) sum16 += sycl::exp(sc_cap[c] - m_ref);
                        const float denom = sum16 + tail_l[dd2] * sycl::exp(tail_m[dd2] - m_ref);
                        out_fork->br2_tok1  = pick;
                        out_fork->br2_conf1 = (denom > 0.0f) ? (sycl::exp(sc_cap[best] - m_ref) / denom) : 0.0f;
                    }
                    sycl::group_barrier(grp);
                }
            }
        });
    });
}

// ============================================================================
// InkSyDFlash2 State & Runner
// ============================================================================

struct InkSyDFlash2 {
    struct Layer {
        float* in_norm = nullptr;
        float* post_norm = nullptr;
        uint8_t* attn_conv_proj = nullptr;  // Q8_ROW [576, 2304]
        float* attn_conv_base = nullptr;    // F32 [4, 2304]
        uint8_t* mlp_conv_proj = nullptr;   // Q8_ROW [576, 2304]
        float* mlp_conv_base = nullptr;     // F32 [4, 2304]
        uint8_t* wq = nullptr;              // Q8_ROW [4096, 2304] (when !INK_SY_HAS_JOINT_MATRIX)
        uint8_t* wk = nullptr;              // Q8_ROW [1024, 2304]
        uint8_t* wv = nullptr;              // Q8_ROW [1024, 2304]
        uint8_t* w_qkv = nullptr;           // Fused Q8_ROW [6144, 2304] ([wq; wk; wv])
        uint8_t* wo = nullptr;              // Q8_ROW [2304, 4096]
        float* q_norm = nullptr;            // F32 [128]
        float* k_norm = nullptr;            // F32 [128]
        uint8_t* w_gate = nullptr;          // Q8_ROW [6912, 2304] (when !INK_SY_HAS_JOINT_MATRIX)
        uint8_t* w_up = nullptr;            // Q8_ROW [6912, 2304]
        uint8_t* w_gu_ilv = nullptr;        // Fused 64-row interleaved Q8_ROW [13824, 2304] ([gate_64; up_64] * 54)
        uint8_t* w_dn = nullptr;            // Q8_ROW [2304, 6912]
    };

    bool loaded = false;
    std::string path;
    int max_slots = 1;
    int max_m_cap = 8;  // ceiling.py calibrated verify window cap (8 Hybrid, 16 all-VRAM)

    // Weights
    uint8_t* fc_q8 = nullptr;           // Q8_ROW [2304, 9216]
    float* hidden_norm = nullptr;       // F32 [2304]
    float* final_norm = nullptr;        // F32 [2304]
    float* sel_h_proj = nullptr;        // F32 [256, 2304]
    uint16_t* pred_cb = nullptr;        // BF16 [201024, 256]
    uint16_t* succ_cb = nullptr;        // BF16 [201024, 256]
    Layer layers[df2_cfg::kL]{};
    std::vector<void*> owned_ptrs;

    // Context KV ring per layer [max_slots, 2112, 1024] FP16 + per-slot [ctx_lo, ctx_hi) watermarks
    half* ring_k[df2_cfg::kL]{};
    half* ring_v[df2_cfg::kL]{};
    std::vector<int> ctx_lo;
    std::vector<int> ctx_hi;
    std::vector<int> prompt_hint;

    // Scratch buffers for Block-8 draft + Ingest
    float* d_cat9216 = nullptr;   // [max_batch_ing, 9216]
    int max_ing_m = 0;
    float* d_ing_h = nullptr;     // [max_batch_ing, 2304]
    float* d_ing_k = nullptr;     // [max_batch_ing, 1024]
    float* d_ing_v = nullptr;     // [max_batch_ing, 1024]

    float* b_x = nullptr;         // [8, 2304]
    float* b_xn = nullptr;        // [8, 2304]
    float* b_xp = nullptr;        // [8, 2304]
    float* b_dyn = nullptr;       // [8, 576]
    float* b_q = nullptr;         // [8, 4096]
    float* b_k = nullptr;         // [8, 1024]
    float* b_v = nullptr;         // [8, 1024]
    float* b_ao = nullptr;        // [8, 4096]
    float* b_z = nullptr;         // [8, 2304]
    float* b_mg = nullptr;        // [8, 6912]
    float* b_mu = nullptr;        // [8, 6912]
    float* b_mh = nullptr;        // [8, 6912]
    float* b_gproj = nullptr;     // [7, 256]
    float* b_raw_lg = nullptr;    // [7, V_unpadded]
    float* b_top_v = nullptr;     // [7, 16]
    int32_t* b_top_i = nullptr;   // [7, 16]
    float* b_tail_m = nullptr;    // [7]
    float* b_tail_l = nullptr;    // [7]
    float* b_stg_v = nullptr;     // [7 * 32 * 16]
    int32_t* b_stg_i = nullptr;   // [7 * 32 * 16]
    float* b_stg_m = nullptr;     // [7 * 32]
    float* b_stg_l = nullptr;     // [7 * 32]
    int32_t* b_draft = nullptr;   // [7]
    float* b_conf = nullptr;      // [7]
    int32_t* h_draft_stage = nullptr;
    float* h_conf_stage = nullptr;
    int8_t* b_xq = nullptr;       // [max(8, 256) * 9216]
    float* b_xsc = nullptr;       // [max(8, 256)]
    Df2StepMeta* d_meta = nullptr;
    Df2StepMeta* h_meta = nullptr;
    Df2ForkInfo* d_fork = nullptr;
    Df2ForkInfo* h_fork = nullptr;
    uint8_t* scr_q4 = nullptr;    // Q4_32 [V_un, 1152] (~220 MiB)
    half*    scr_sc = nullptr;    // FP16  [V_un, 72]   (~27.5 MiB)
    int      scr_v  = 0;
#if defined(SYCL_EXT_ONEAPI_GRAPH)
    std::shared_ptr<sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>> df2_graph_exec;
    const void* df2_graph_emb_ptr = nullptr;
    bool df2_graph_failed = false;
#endif

    // O(1) 65,536-Bucket Hash-Indexed 128K+ SuffixDrafter + Online Survival Calibration (100% Lossless!)
    struct SlotSuffixState {
        static constexpr int kBuckets = 65536;
        std::vector<int32_t> toks;
        std::vector<int32_t> ht_head;
        std::vector<int32_t> ht_prev;
        int      indexed_hi        = 0;
        int      gen_start_pos     = 0;
        uint64_t failed_pld[64]    = {};
        int      failed_wr         = 0;
        int      failed_cnt        = 0;
        double   pld_gen_step_p    = 0.90;
        double   pld_prompt_step_p = 0.88;
        double   ema_df2_rate      = 1.85;  // tokens / rel_cost

        void clear() {
            toks.clear();
            if (ht_head.size() != kBuckets) ht_head.assign(kBuckets, -1);
            else std::fill(ht_head.begin(), ht_head.end(), -1);
            ht_prev.clear();
            indexed_hi = 0;
            gen_start_pos = 0;
            failed_wr = 0;
            failed_cnt = 0;
            pld_gen_step_p = 0.90;
            pld_prompt_step_p = 0.88;
            ema_df2_rate = 1.85;
        }
    };
    std::vector<SlotSuffixState> sfx_state;

    static uint32_t hash4_toks(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint32_t h = (uint32_t)a * 2654435761u;
        h = (h ^ ((uint32_t)b * 2246822519u)) * 3266489917u;
        h = (h ^ ((uint32_t)c * 668265263u))  * 374761393u;
        h = (h ^ (uint32_t)d) * 2654435761u;
        return (h >> 16) & (SlotSuffixState::kBuckets - 1);
    }

    static uint64_t pack_pld_pair(int32_t a, int32_t b) noexcept {
        return ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
    }

    static bool is_pair_failed(const SlotSuffixState& st, int32_t a, int32_t b) noexcept {
        const uint64_t key = pack_pld_pair(a, b);
        for (int i = 0; i < st.failed_cnt; ++i) if (st.failed_pld[i] == key) return true;
        return false;
    }

    static void mark_pair_failed(SlotSuffixState& st, int32_t a, int32_t b) noexcept {
        const uint64_t key = pack_pld_pair(a, b);
        for (int i = 0; i < st.failed_cnt; ++i) if (st.failed_pld[i] == key) return;
        st.failed_pld[st.failed_wr] = key;
        st.failed_wr = (st.failed_wr + 1) & 63;
        if (st.failed_cnt < 64) ++st.failed_cnt;
    }

    ~InkSyDFlash2() { release(); }

    template <typename T>
    T* track_dalloc(size_t n) {
        T* p = dalloc<T>(n);
        owned_ptrs.push_back(p);
        return p;
    }

    void release() {
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        if (df2_graph_exec) {
            try { wait(); } catch (...) {}
            df2_graph_exec.reset();
        }
        df2_graph_emb_ptr = nullptr;
        df2_graph_failed = false;
#endif
        for (void* p : owned_ptrs) dfree(p);
        owned_ptrs.clear();
        dfree(h_draft_stage); dfree(h_conf_stage);
        dfree(h_meta); dfree(h_fork);
        h_draft_stage = nullptr; h_conf_stage = nullptr;
        h_meta = nullptr; h_fork = nullptr;
        d_meta = nullptr; d_fork = nullptr;
        scr_q4 = nullptr; scr_sc = nullptr; scr_v = 0;
        for (int l = 0; l < df2_cfg::kL; ++l) {
            ring_k[l] = ring_v[l] = nullptr;
            layers[l] = Layer{};
        }
        fc_q8 = nullptr; hidden_norm = final_norm = sel_h_proj = nullptr;
        pred_cb = succ_cb = nullptr;
        d_cat9216 = d_ing_h = d_ing_k = d_ing_v = nullptr;
        b_x = b_xn = b_xp = b_dyn = b_q = b_k = b_v = b_ao = b_z = b_mg = b_mu = b_mh = nullptr;
        b_gproj = b_raw_lg = b_top_v = b_tail_m = b_tail_l = b_conf = b_xsc = nullptr;
        b_stg_v = b_stg_m = b_stg_l = nullptr; b_stg_i = nullptr;
        b_top_i = b_draft = nullptr; b_xq = nullptr;
        max_ing_m = 0;
        ctx_lo.clear();
        ctx_hi.clear();
        prompt_hint.clear();
        sfx_state.clear();
        loaded = false;
    }

    struct RingSnap {
        int lo = 0, hi = 0;
        std::vector<uint16_t> rk[df2_cfg::kL], rv[df2_cfg::kL];
        void clear() {
            lo = hi = 0;
            for (int l = 0; l < df2_cfg::kL; ++l) {
                rk[l].clear(); rk[l].shrink_to_fit();
                rv[l].clear(); rv[l].shrink_to_fit();
            }
        }
        bool empty() const { return rk[0].empty(); }
    };

    void save_slot_ring(int slot, RingSnap& out) {
        out.clear();
        if (!loaded || slot < 0 || slot >= max_slots || !ring_k[0] || !ring_v[0]) return;
        const size_t n = (size_t)df2_cfg::kRingCap * df2_cfg::kKV;
        out.lo = (slot < (int)ctx_lo.size()) ? ctx_lo[slot] : 0;
        out.hi = (slot < (int)ctx_hi.size()) ? ctx_hi[slot] : 0;
        for (int l = 0; l < df2_cfg::kL; ++l) {
            out.rk[l].resize(n);
            out.rv[l].resize(n);
            d2h(out.rk[l].data(), ring_k[l] + (size_t)slot * n, n * sizeof(uint16_t));
            d2h(out.rv[l].data(), ring_v[l] + (size_t)slot * n, n * sizeof(uint16_t));
        }
    }

    void restore_slot_ring(int slot, const RingSnap& in) {
        if (!loaded || slot < 0 || slot >= max_slots || in.empty() || !ring_k[0] || !ring_v[0]) return;
        const size_t n = (size_t)df2_cfg::kRingCap * df2_cfg::kKV;
        for (int l = 0; l < df2_cfg::kL; ++l) {
            h2d(ring_k[l] + (size_t)slot * n, in.rk[l].data(), n * sizeof(uint16_t));
            h2d(ring_v[l] + (size_t)slot * n, in.rv[l].data(), n * sizeof(uint16_t));
        }
        if (slot < (int)ctx_lo.size()) ctx_lo[slot] = in.lo;
        if (slot < (int)ctx_hi.size()) ctx_hi[slot] = in.hi;
    }

    void reset_slot(int s, int pos = 0) {
        if (s >= 0 && s < (int)ctx_hi.size()) {
            const int p = std::max(0, pos);
            ctx_lo[s] = p;
            ctx_hi[s] = p;
            if (s < (int)prompt_hint.size()) prompt_hint[s] = 0;
            if (s < (int)sfx_state.size()) sfx_state[s].clear();
        }
    }

    void hint_prompt_len(int s, int plen) {
        if (s >= 0 && s < (int)prompt_hint.size()) {
            prompt_hint[s] = std::max(0, plen);
            if (s < (int)sfx_state.size() && plen > sfx_state[s].gen_start_pos) {
                sfx_state[s].gen_start_pos = plen;
            }
        }
    }

    void rollback_slot(int s, int keep_len) {
        if (s >= 0 && s < (int)ctx_hi.size()) {
            const int kl = std::max(0, keep_len);
            if (ctx_hi[s] > kl) ctx_hi[s] = kl;
            if (ctx_lo[s] > kl) ctx_lo[s] = kl;
            if (s < (int)sfx_state.size()) {
                auto& st = sfx_state[s];
                while (st.indexed_hi > kl) {
                    const int p = --st.indexed_hi;
                    if (p >= 3 && p < (int)st.toks.size() && p < (int)st.ht_prev.size()) {
                        const uint32_t h = hash4_toks(st.toks[p - 3], st.toks[p - 2], st.toks[p - 1], st.toks[p]);
                        if (st.ht_head[h] == p) st.ht_head[h] = st.ht_prev[p];
                    }
                }
                if ((int)st.toks.size() > kl) st.toks.resize((size_t)kl);
                if ((int)st.ht_prev.size() > kl) st.ht_prev.resize((size_t)kl);
            }
        }
    }

    void record_pld_tokens_pos(int s, const int32_t* ids, const int* pos, int n) {
        if (s < 0 || s >= (int)sfx_state.size() || n <= 0) return;
        auto& st = sfx_state[s];
        if (st.ht_head.size() != SlotSuffixState::kBuckets) st.clear();
        if (n >= 16 && pos[0] + n > st.gen_start_pos) {
            st.gen_start_pos = pos[n - 1] + 1;
        }
        // Roll back hash chains if positions overwrote a rejected speculative tail
        if (pos[0] >= 0 && pos[0] < st.indexed_hi) {
            while (st.indexed_hi > pos[0]) {
                const int p = --st.indexed_hi;
                if (p >= 3 && p < (int)st.toks.size() && p < (int)st.ht_prev.size()) {
                    const uint32_t h = hash4_toks(st.toks[p - 3], st.toks[p - 2], st.toks[p - 1], st.toks[p]);
                    if (st.ht_head[h] == p) st.ht_head[h] = st.ht_prev[p];
                }
            }
        }
        const int max_p = pos[n - 1];
        if (max_p >= 0 && (int)st.toks.size() <= max_p) {
            st.toks.resize((size_t)(max_p + 1), -1);
            st.ht_prev.resize((size_t)(max_p + 1), -1);
        }
        for (int i = 0; i < n; ++i) {
            const int p = pos[i];
            if (p < 0) continue;
            if ((int)st.toks.size() <= p) {
                st.toks.resize((size_t)(p + 1), -1);
                st.ht_prev.resize((size_t)(p + 1), -1);
            }
            st.toks[p] = ids[i];
            while (st.indexed_hi <= p) {
                const int q = st.indexed_hi++;
                if (q >= 3 && st.toks[q] >= 0 && st.toks[q - 1] >= 0 && st.toks[q - 2] >= 0 && st.toks[q - 3] >= 0) {
                    const uint32_t h = hash4_toks(st.toks[q - 3], st.toks[q - 2], st.toks[q - 1], st.toks[q]);
                    st.ht_prev[q] = st.ht_head[h];
                    st.ht_head[h] = q;
                }
            }
        }
    }

    // O(1) Hash-Chained Two-Zone 128K+ Suffix Lookup (Zone 1: Generated Span, Zone 2: Full 128K Prompt Span!)
    int find_suffix_guarded(
        int s, const int32_t* key, int klen, int anchor_pos,
        int min_n_gen, int min_n_prompt, int max_cont,
        int32_t* out_cont, int* out_match_n = nullptr, bool* out_from_gen = nullptr) const noexcept {
        if (s < 0 || s >= (int)sfx_state.size() || klen < 4 || max_cont <= 0 || anchor_pos < 4) return 0;
        const auto& st = sfx_state[s];
        const int lim = std::min((int)st.toks.size(), st.indexed_hi);
        if (lim < 5 || st.ht_head.size() != SlotSuffixState::kBuckets) return 0;

        const uint32_t h = hash4_toks(key[klen - 4], key[klen - 3], key[klen - 2], key[klen - 1]);
        const int32_t last_t = key[klen - 1];
        const int max_usable = std::min(anchor_pos, lim);

        int best_p = -1, best_n = 0;
        bool best_gen = false;
        int hops = 0;
        for (int p = st.ht_head[h]; p >= 3 && hops < 96; p = st.ht_prev[p], ++hops) {
            if (p >= max_usable - 2) continue;
            if (st.toks[p] != last_t || st.toks[p - 1] != key[klen - 2] ||
                st.toks[p - 2] != key[klen - 3] || st.toks[p - 3] != key[klen - 4]) continue;
            const int32_t c0 = st.toks[p + 1];
            if (c0 < 0 || is_pair_failed(st, last_t, c0)) continue;

            int mn = 4;
            while (mn < klen && p - mn >= 0 && st.toks[p - mn] == key[klen - 1 - mn]) ++mn;
            const bool is_gen = (p >= st.gen_start_pos);
            const int req_n = is_gen ? min_n_gen : min_n_prompt;
            if (mn < req_n) continue;

            // Prefer generated-span match, then longer n-gram match, then most recent position!
            const int score_cur  = (is_gen ? 100 : 0) + mn;
            const int score_best = (best_p >= 0) ? ((best_gen ? 100 : 0) + best_n) : -1;
            if (score_cur > score_best) {
                best_p = p; best_n = mn; best_gen = is_gen;
                if (is_gen && mn >= 6) break;
            }
        }
        if (best_p < 0) return 0;
        int cnt = 0;
        for (int k = 1; k <= max_cont && (best_p + k) < max_usable; ++k) {
            const int32_t ct = st.toks[best_p + k];
            if (ct < 0) break;
            out_cont[cnt++] = ct;
        }
        if (cnt < 2) return 0;
        if (out_match_n) *out_match_n = best_n;
        if (out_from_gen) *out_from_gen = best_gen;
        return cnt;
    }

    static float rel_verify_cost_b70(int M, int anchor_pos) noexcept {
        // B70 Step-3 + XMX Split-K verify relative cost curve
        // (Q8_ROW XMX BM=8, BF16 K-tiled SLM, MX8 unembed, and XMX Split-K read weights/KV 1x across M=1..16!):
        static constexpr float kBase[17] = {
            1.00f, 1.00f, 1.18f, 1.30f, 1.40f, 1.48f, 1.56f, 1.63f, 1.70f,
            1.78f, 1.86f, 1.94f, 2.02f, 2.10f, 2.18f, 2.26f, 2.34f
        };
        const float kv_share = std::min(0.45f, (float)std::max(0, anchor_pos) / 262144.0f);
        const float m_base = (M <= 1) ? 1.0f : ((M <= 16) ? kBase[M] : (kBase[16] + 0.08f * (M - 16)));
        return (1.0f - kv_share) * m_base + kv_share * (1.0f + 0.05f * (float)(M - 1));
    }

    void observe_spec_step(int s, int32_t anchor_tok, int anchor_pos,
                           bool was_root_pld, int32_t pld_first_cont, bool pld_from_gen,
                           int n_drafted, int n_emitted) noexcept {
        if (s < 0 || s >= (int)sfx_state.size() || n_drafted <= 0) return;
        auto& st = sfx_state[s];
        const int n_acc = std::max(0, n_emitted - 1);
        if (was_root_pld) {
            double& tp = pld_from_gen ? st.pld_gen_step_p : st.pld_prompt_step_p;
            if (n_acc == 0 && pld_first_cont >= 0) {
                mark_pair_failed(st, anchor_tok, pld_first_cont);
                tp = std::max(0.25, 0.45 * tp);
            } else if (n_acc <= 1) {
                tp = std::max(0.25, 0.55 * tp);
            } else {
                const double trials = (double)n_acc + ((n_acc < n_drafted) ? 1.0 : 0.0);
                if (trials > 0.0) tp = std::clamp(0.82 * tp + 0.18 * ((double)n_acc / trials), 0.25, 0.965);
            }
        } else {
            const double cost = 0.16 + (double)rel_verify_cost_b70(n_drafted + 1, anchor_pos);
            st.ema_df2_rate = 0.85 * st.ema_df2_rate + 0.15 * ((double)n_emitted / cost);
        }
    }

    bool build_unembed_screen(const InkTensorInfo& unemb, int V_un) {
        if (!loaded || scr_q4 != nullptr || V_un <= 0) return scr_q4 != nullptr;
        if (env_truthy_arc("STRATA_INK_DF2_NO_Q4_SCREEN")) return false;
        if (unemb.fmt != FMT_MX8 && unemb.fmt != FMT_Q8ROW && unemb.fmt != FMT_BF16) return false;
        const size_t q4_bytes = (size_t)V_un * (df2_cfg::kH / 2);
        const size_t sc_bytes = (size_t)V_un * (df2_cfg::kH / 32) * sizeof(half);
        const size_t gpu_mem = dev_caps().global_mem;
        const size_t used = dev_bytes_allocated();
        if (gpu_mem <= used || (gpu_mem - used) < q4_bytes + sc_bytes + (1024ull << 20)) return false;
        scr_q4 = track_dalloc<uint8_t>(q4_bytes);
        scr_sc = track_dalloc<half>(sc_bytes / sizeof(half));
        scr_v  = V_un;
        k_df2_build_screen_q4_sg16(unemb, V_un, scr_q4, scr_sc);
        wait();
        fprintf(stderr, "[ink_sycl_dflash2] built Q4_32 unembed screen (%.1f MiB) for fast Block-8 drafting\n",
                (double)(q4_bytes + sc_bytes) / 1048576.0);
        return true;
    }

    static std::vector<uint8_t> quantize_bf16_to_q8row(const uint16_t* bf16, int N, int K) {
        std::vector<uint8_t> out((size_t)N * 4 + (size_t)N * K);
        float* scales = reinterpret_cast<float*>(out.data());
        int8_t* qw = reinterpret_cast<int8_t*>(out.data() + (size_t)N * 4);
        for (int r = 0; r < N; ++r) {
            const uint16_t* src = bf16 + (size_t)r * K;
            float amax = 0.0f;
            for (int k = 0; k < K; ++k) {
                uint32_t u = (uint32_t)src[k] << 16;
                float v; std::memcpy(&v, &u, 4);
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            scales[r] = sc;
            int8_t* dst = qw + (size_t)r * K;
            for (int k = 0; k < K; ++k) {
                uint32_t u = (uint32_t)src[k] << 16;
                float v; std::memcpy(&v, &u, 4);
                int q = (int)std::lrint(v * inv);
                if (q > 127) q = 127; else if (q < -127) q = -127;
                dst[k] = (int8_t)q;
            }
        }
        return out;
    }

    bool load(const std::string& st_path, int slots, int cap_m, std::string& err) {
        release();
        double t0 = now_s();
        strata::image::StFile sf;
        err = strata::image::st_read_header(st_path, sf);
        if (!err.empty()) {
            err = "dflash2 open failed: " + err;
            return false;
        }
        std::unique_ptr<unsigned char[]> blob;
        size_t blob_sz = 0;
        err = strata::image::st_read_all_parallel(st_path, sf, blob, blob_sz, 4);
        if (!err.empty()) {
            err = "dflash2 read failed: " + err;
            return false;
        }
        path = st_path;
        max_slots = std::max(1, std::min(64, slots));
        max_m_cap = std::max(2, std::min(16, cap_m));
        ctx_lo.assign((size_t)max_slots, 0);
        ctx_hi.assign((size_t)max_slots, 0);
        prompt_hint.assign((size_t)max_slots, 0);
        sfx_state.resize((size_t)max_slots);
        for (int s = 0; s < max_slots; ++s) sfx_state[s].clear();

        auto find_t = [&](const std::string& name) -> const strata::image::StTensor* {
            auto it = sf.tensors.find(name);
            if (it == sf.tensors.end()) { err = "dflash2 missing tensor: " + name; return nullptr; }
            if (it->second.end > blob_sz || it->second.end < it->second.begin) {
                err = "dflash2 out-of-bounds tensor: " + name;
                return nullptr;
            }
            return &it->second;
        };

        auto decode_to_f32 = [](const strata::image::StTensor& t, const unsigned char* raw, size_t n, std::vector<float>& f) -> bool {
            f.resize(n);
            const size_t avail = (size_t)(t.end - t.begin);
            if (t.dtype == "BF16" && avail >= n * 2) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
                for (size_t i = 0; i < n; ++i) {
                    uint32_t u = (uint32_t)p[i] << 16;
                    std::memcpy(&f[i], &u, 4);
                }
                return true;
            }
            if (t.dtype == "F32" && avail >= n * 4) {
                std::memcpy(f.data(), raw, n * 4);
                return true;
            }
            if (t.dtype == "F16" && avail >= n * 2) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
                for (size_t i = 0; i < n; ++i) f[i] = h2f_bits(p[i]);
                return true;
            }
            return false;
        };

        auto load_f32 = [&](const std::string& name, size_t expected_elems) -> float* {
            const auto* t = find_t(name);
            if (!t) return nullptr;
            std::vector<float> f;
            if (!decode_to_f32(*t, blob.get() + t->begin, expected_elems, f)) {
                err = "dflash2 unsupported dtype/size for " + name;
                return nullptr;
            }
            float* d = track_dalloc<float>(expected_elems);
            h2d_sync(d, f.data(), expected_elems * sizeof(float));
            return d;
        };

        auto load_bf16_raw = [&](const std::string& name, size_t expected_elems) -> uint16_t* {
            const auto* t = find_t(name);
            if (!t) return nullptr;
            const unsigned char* raw = blob.get() + t->begin;
            std::vector<uint16_t> bf(expected_elems);
            if (t->dtype == "BF16" && (size_t)(t->end - t->begin) >= expected_elems * 2) {
                std::memcpy(bf.data(), raw, expected_elems * 2);
            } else {
                std::vector<float> f;
                if (!decode_to_f32(*t, raw, expected_elems, f)) { err = "dflash2 bad bf16 tensor " + name; return nullptr; }
                for (size_t i = 0; i < expected_elems; ++i) {
                    uint32_t u; std::memcpy(&u, &f[i], 4);
                    bf[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                }
            }
            uint16_t* d = track_dalloc<uint16_t>(expected_elems);
            h2d_sync(d, bf.data(), expected_elems * sizeof(uint16_t));
            return d;
        };

        auto load_q8_host = [&](const std::string& name, int N, int K, std::vector<uint8_t>& out_q8) -> bool {
            const size_t ne = (size_t)N * K;
            std::vector<uint16_t> bf;
            const uint16_t* bf_ptr = nullptr;
            if (sf.tensors.find(name + ".q") != sf.tensors.end()) {
                const auto* tq = find_t(name + ".q");
                const auto* ts = tq ? find_t(name + ".s") : nullptr;
                if (!tq || !ts) return false;
                const unsigned char* rq = blob.get() + tq->begin;
                const unsigned char* rs = blob.get() + ts->begin;
                if (tq->dtype == "I8" && ts->dtype == "F32" && (size_t)(tq->end - tq->begin) == ne && (size_t)(ts->end - ts->begin) == (size_t)N * 4) {
                    out_q8.resize((size_t)N * 4 + ne);
                    std::memcpy(out_q8.data(), rs, (size_t)N * 4);
                    std::memcpy(out_q8.data() + (size_t)N * 4, rq, ne);
                    return true;
                }
                const auto* to = find_t(name + ".o");
                if (!to) return false;
                if (!(tq->dtype == "U8" && ts->dtype == "U8" && to->dtype == "F32" && (size_t)(tq->end - tq->begin) == ne / 2 &&
                      (size_t)(ts->end - ts->begin) == ne / 16 && (size_t)(to->end - to->begin) == 4 && K % 16 == 0)) {
                    err = "dflash2 unsupported pre-quantized tensor " + name;
                    return false;
                }
                float outer; std::memcpy(&outer, blob.get() + to->begin, 4);
                bf.resize(ne);
                ink2::df2mix::sf4_to_bf16(rq, rs, outer, N, K, bf.data());
                out_q8 = quantize_bf16_to_q8row(bf.data(), N, K);
                return true;
            }
            const auto* t = find_t(name);
            if (!t) return false;
            const unsigned char* raw = blob.get() + t->begin;
            if (t->dtype == "BF16" && (size_t)(t->end - t->begin) >= ne * 2) {
                bf_ptr = reinterpret_cast<const uint16_t*>(raw);
            } else {
                std::vector<float> f;
                if (!decode_to_f32(*t, raw, ne, f)) { err = "dflash2 bad q8 tensor " + name; return false; }
                bf.resize(ne);
                for (size_t i = 0; i < ne; ++i) {
                    uint32_t u; std::memcpy(&u, &f[i], 4);
                    bf[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                }
                bf_ptr = bf.data();
            }
            out_q8 = quantize_bf16_to_q8row(bf_ptr, N, K);
            return true;
        };

        auto load_q8 = [&](const std::string& name, int N, int K) -> uint8_t* {
            std::vector<uint8_t> q8;
            if (!load_q8_host(name, N, K, q8)) return nullptr;
            uint8_t* d = track_dalloc<uint8_t>(q8.size());
            h2d_sync(d, q8.data(), q8.size());
            return d;
        };

        if (!(fc_q8 = load_q8("fc.weight", df2_cfg::kH, 4 * df2_cfg::kH))) return false;
        if (!(hidden_norm = load_f32("hidden_norm.weight", df2_cfg::kH))) return false;
        if (!(final_norm = load_f32("norm.weight", df2_cfg::kH))) return false;
        if (!(sel_h_proj = load_f32("candidate_selector.hidden_projection.weight", (size_t)df2_cfg::kRank * df2_cfg::kH))) return false;
        if (!(pred_cb = load_bf16_raw("candidate_selector.predecessor_codebook", (size_t)df2_cfg::kV * df2_cfg::kRank))) return false;
        if (!(succ_cb = load_bf16_raw("candidate_selector.successor_codebook", (size_t)df2_cfg::kV * df2_cfg::kRank))) return false;

        for (int l = 0; l < df2_cfg::kL; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& ly = layers[l];
            if (!(ly.in_norm        = load_f32(p + "input_layernorm.weight", df2_cfg::kH))) return false;
            if (!(ly.post_norm      = load_f32(p + "post_attention_layernorm.weight", df2_cfg::kH))) return false;
            if (!(ly.attn_conv_proj = load_q8 (p + "attention_conv.kernel_projection.weight", df2_cfg::kDyn, df2_cfg::kH))) return false;
            if (!(ly.attn_conv_base = load_f32(p + "attention_conv.base_kernel", 4ul * df2_cfg::kH))) return false;
            if (!(ly.mlp_conv_proj  = load_q8 (p + "mlp_conv.kernel_projection.weight", df2_cfg::kDyn, df2_cfg::kH))) return false;
            if (!(ly.mlp_conv_base  = load_f32(p + "mlp_conv.base_kernel", 4ul * df2_cfg::kH))) return false;
#if INK_SY_HAS_JOINT_MATRIX
            {
                std::vector<uint8_t> hq, hk, hv;
                if (!load_q8_host(p + "self_attn.q_proj.weight", df2_cfg::kQ,  df2_cfg::kH, hq)) return false;
                if (!load_q8_host(p + "self_attn.k_proj.weight", df2_cfg::kKV, df2_cfg::kH, hk)) return false;
                if (!load_q8_host(p + "self_attn.v_proj.weight", df2_cfg::kKV, df2_cfg::kH, hv)) return false;
                const int Nqkv = df2_cfg::kQ + 2 * df2_cfg::kKV;
                const int K = df2_cfg::kH;
                std::vector<uint8_t> hqkv((size_t)Nqkv * 4 + (size_t)Nqkv * K);
                std::memcpy(hqkv.data(),                              hq.data(), (size_t)df2_cfg::kQ * 4);
                std::memcpy(hqkv.data() + (size_t)df2_cfg::kQ * 4,    hk.data(), (size_t)df2_cfg::kKV * 4);
                std::memcpy(hqkv.data() + (size_t)(df2_cfg::kQ + df2_cfg::kKV) * 4, hv.data(), (size_t)df2_cfg::kKV * 4);
                uint8_t* wdst = hqkv.data() + (size_t)Nqkv * 4;
                std::memcpy(wdst,                                            hq.data() + (size_t)df2_cfg::kQ * 4,  (size_t)df2_cfg::kQ * K);
                std::memcpy(wdst + (size_t)df2_cfg::kQ * K,                  hk.data() + (size_t)df2_cfg::kKV * 4, (size_t)df2_cfg::kKV * K);
                std::memcpy(wdst + (size_t)(df2_cfg::kQ + df2_cfg::kKV) * K, hv.data() + (size_t)df2_cfg::kKV * 4, (size_t)df2_cfg::kKV * K);
                ly.w_qkv = track_dalloc<uint8_t>(hqkv.size());
                h2d_sync(ly.w_qkv, hqkv.data(), hqkv.size());
            }
            {
                std::vector<uint8_t> hg, hu;
                if (!load_q8_host(p + "mlp.gate_proj.weight", df2_cfg::kFF, df2_cfg::kH, hg)) return false;
                if (!load_q8_host(p + "mlp.up_proj.weight",   df2_cfg::kFF, df2_cfg::kH, hu)) return false;
                const int Ngu = 2 * df2_cfg::kFF;
                const int K = df2_cfg::kH;
                std::vector<uint8_t> hgu((size_t)Ngu * 4 + (size_t)Ngu * K);
                float* d_sc = reinterpret_cast<float*>(hgu.data());
                int8_t* d_w = reinterpret_cast<int8_t*>(hgu.data() + (size_t)Ngu * 4);
                const float* sg = reinterpret_cast<const float*>(hg.data());
                const float* su = reinterpret_cast<const float*>(hu.data());
                const int8_t* wg = reinterpret_cast<const int8_t*>(hg.data() + (size_t)df2_cfg::kFF * 4);
                const int8_t* wu = reinterpret_cast<const int8_t*>(hu.data() + (size_t)df2_cfg::kFF * 4);
                for (int blk = 0; blk < df2_cfg::kFF / 64; ++blk) {
                    std::memcpy(d_sc + blk * 128,      sg + blk * 64, 64 * sizeof(float));
                    std::memcpy(d_sc + blk * 128 + 64, su + blk * 64, 64 * sizeof(float));
                    std::memcpy(d_w + (size_t)(blk * 128) * K,      wg + (size_t)(blk * 64) * K, (size_t)64 * K);
                    std::memcpy(d_w + (size_t)(blk * 128 + 64) * K, wu + (size_t)(blk * 64) * K, (size_t)64 * K);
                }
                ly.w_gu_ilv = track_dalloc<uint8_t>(hgu.size());
                h2d_sync(ly.w_gu_ilv, hgu.data(), hgu.size());
            }
#else
            if (!(ly.wq             = load_q8 (p + "self_attn.q_proj.weight", df2_cfg::kQ, df2_cfg::kH))) return false;
            if (!(ly.wk             = load_q8 (p + "self_attn.k_proj.weight", df2_cfg::kKV, df2_cfg::kH))) return false;
            if (!(ly.wv             = load_q8 (p + "self_attn.v_proj.weight", df2_cfg::kKV, df2_cfg::kH))) return false;
            if (!(ly.w_gate         = load_q8 (p + "mlp.gate_proj.weight", df2_cfg::kFF, df2_cfg::kH))) return false;
            if (!(ly.w_up           = load_q8 (p + "mlp.up_proj.weight", df2_cfg::kFF, df2_cfg::kH))) return false;
#endif
            if (!(ly.wo             = load_q8 (p + "self_attn.o_proj.weight", df2_cfg::kH, df2_cfg::kQ))) return false;
            if (!(ly.q_norm         = load_f32(p + "self_attn.q_norm.weight", df2_cfg::kHD))) return false;
            if (!(ly.k_norm         = load_f32(p + "self_attn.k_norm.weight", df2_cfg::kHD))) return false;
            if (!(ly.w_dn           = load_q8 (p + "mlp.down_proj.weight", df2_cfg::kH, df2_cfg::kFF))) return false;

            const size_t ring_e = (size_t)max_slots * df2_cfg::kRingCap * df2_cfg::kKV;
            ring_k[l] = track_dalloc<half>(ring_e);
            ring_v[l] = track_dalloc<half>(ring_e);
        }

        // Scratch allocations for Block-8 draft + chunked ingest (256-token chunks keep ingest scratch ~12 MiB!)
        max_ing_m = 256;
        d_cat9216 = track_dalloc<float>((size_t)max_ing_m * 4 * df2_cfg::kH);
        d_ing_h   = track_dalloc<float>((size_t)max_ing_m * df2_cfg::kH);
        d_ing_k   = track_dalloc<float>((size_t)max_ing_m * df2_cfg::kKV);
        d_ing_v   = track_dalloc<float>((size_t)max_ing_m * df2_cfg::kKV);

        b_x      = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kH);
        b_xn     = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kH);
        b_xp     = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kH);
        b_dyn    = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kDyn);
        b_q      = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kQ);
        b_k      = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kKV);
        b_v      = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kKV);
        b_ao     = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kQ);
        b_z      = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kH);
        b_mg     = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kFF);
        b_mu     = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kFF);
        b_mh     = track_dalloc<float>(df2_cfg::kBlock * df2_cfg::kFF);
        b_gproj  = track_dalloc<float>(7ul * df2_cfg::kRank);
        b_raw_lg = track_dalloc<float>(7ul * df2_cfg::kV);
        b_top_v  = track_dalloc<float>(7ul * df2_cfg::kTopK);
        b_top_i  = track_dalloc<int32_t>(7ul * df2_cfg::kTopK);
        b_tail_m = track_dalloc<float>(7);
        b_tail_l = track_dalloc<float>(7);
        b_stg_v  = track_dalloc<float>(7ul * 32 * 16);
        b_stg_i  = track_dalloc<int32_t>(7ul * 32 * 16);
        b_stg_m  = track_dalloc<float>(7ul * 32);
        b_stg_l  = track_dalloc<float>(7ul * 32);
        b_draft  = track_dalloc<int32_t>(7);
        b_conf   = track_dalloc<float>(7);
        h_draft_stage = halloc<int32_t>(8);
        h_conf_stage  = halloc<float>(8);
        d_meta   = track_dalloc<Df2StepMeta>(1);
        h_meta   = halloc<Df2StepMeta>(1);
        d_fork   = track_dalloc<Df2ForkInfo>(1);
        h_fork   = halloc<Df2ForkInfo>(1);
        b_xq     = track_dalloc<int8_t>((size_t)max_ing_m * 4 * df2_cfg::kH);
        b_xsc    = track_dalloc<float>(max_ing_m);

        wait();
        loaded = true;
        fprintf(stderr, "[ink_sycl_dflash2] loaded %s in %.2fs (5 layers Q8_ROW, slots=%d, ring=%d, max_M*=%d)\n",
                st_path.c_str(), now_s() - t0, max_slots, df2_cfg::kRingCap, max_m_cap);
        return true;
    }

    void q8_linear(const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
        if (b70_kernels_enabled() && (K & 15) == 0) {
            k_quantize_x_q8_sg16(X, M, K, b_xq, b_xsc);
#if INK_SY_HAS_JOINT_MATRIX
            if (is_bmg_gpu() && M > 16 && (K & 31) == 0) {
                k_jm_gemm_q8row_s8_sg16(Q(), W, N, K, N, b_xq, b_xsc, Y, M);
                return;
            }
#endif
            const float* wsc = reinterpret_cast<const float*>(W);
            const int8_t* ws8 = reinterpret_cast<const int8_t*>(W + (size_t)N * 4);
            if (M <= 16) {
                k_b70_q8row_m8_xmx_sg16(wsc, ws8, N, K, b_xq, b_xsc, Y, N, nullptr, 0, nullptr, M);
            } else {
                k_linear_q8row_vec_dp4a_sg16(W, N, K, b_xq, b_xsc, Y, M, N);
            }
            return;
        }
        if (M >= 16) {
            k_gemm_q8row_sg16(W, N, K, X, Y, M, N);
        } else {
            k_quantize_x_q8_sg16(X, M, K, b_xq, b_xsc);
            k_linear_q8row_dp4a_sg16(W, N, K, b_xq, b_xsc, Y, M, N);
        }
    }

    // Returns true if this prefill batch (M > 1) lies completely before the 2096-token DFlash 2 sliding window!
    bool can_skip_prefill_ingest(const int* h_slot_ids, const int* h_pos, int M) {
        if (!loaded || M <= 1) return false;
        const int s0 = h_slot_ids[0];
        if (s0 < 0 || s0 >= (int)prompt_hint.size()) return false;
        const int plen = prompt_hint[s0];
        if (plen <= df2_cfg::kRingCap - 16) return false;
        const int keep_from = plen - (df2_cfg::kRingCap - 16);
        int max_p = -1;
        for (int m = 0; m < M; ++m) {
            if (h_slot_ids[m] != s0) return false;
            if (h_pos[m] >= keep_from) return false;
            if (h_pos[m] > max_p) max_p = h_pos[m];
        }
        if (max_p >= 0) {
            ctx_lo[s0] = std::max(ctx_lo[s0], max_p + 1);
            ctx_hi[s0] = std::max(ctx_hi[s0], max_p + 1);
        }
        return true;
    }

    // GPU-only ingest (100% SYCL command_graph capturable!)
    void ingest_gpu(const float* b_taps4, const int* b_slot_ids, const int* b_pos, int M) {
        if (!loaded || M <= 0) return;
        const int M_stride = M * df2_cfg::kH;
        const int keep_cap = df2_cfg::kRingCap - 16;
        const int start_off = (max_slots == 1 && M > keep_cap) ? (M - keep_cap) : 0;
        // Process in chunks of <= max_ing_m (256) so prefill of 8K tokens uses only 12 MiB scratch!
        float* dst_cat = d_cat9216;
        for (int off = start_off; off < M; off += max_ing_m) {
            const int chunk = std::min(max_ing_m, M - off);
            const int total = chunk * 4 * df2_cfg::kH;
            Q().parallel_for(NR((total + 255) / 256, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
                const int idx = (int)it.get_global_id(0);
                if (idx >= total) return;
                const int m = idx / (4 * df2_cfg::kH);
                const int rem = idx % (4 * df2_cfg::kH);
                const int t = rem / df2_cfg::kH;
                const int d = rem % df2_cfg::kH;
                dst_cat[idx] = b_taps4[(size_t)t * M_stride + (size_t)(off + m) * df2_cfg::kH + d];
            });
            q8_linear(fc_q8, df2_cfg::kH, 4 * df2_cfg::kH, d_cat9216, d_ing_h, chunk);
            k_rms_norm_sg16(d_ing_h, hidden_norm, d_ing_h, df2_cfg::kH, chunk);
#if INK_SY_HAS_JOINT_MATRIX
            if (layers[0].w_qkv != nullptr) {
                k_quantize_x_q8_sg16(d_ing_h, chunk, df2_cfg::kH, b_xq, b_xsc);
                const int Nqkv = df2_cfg::kQ + 2 * df2_cfg::kKV;
                for (int l = 0; l < df2_cfg::kL; ++l) {
                    const float* wsc_kv = reinterpret_cast<const float*>(layers[l].w_qkv) + df2_cfg::kQ;
                    const int8_t* ws8_kv = reinterpret_cast<const int8_t*>(layers[l].w_qkv + (size_t)Nqkv * 4) + (size_t)df2_cfg::kQ * df2_cfg::kH;
                    if (b70_kernels_enabled() && chunk <= 16) {
                        k_b70_q8row_m8_xmx_sg16(wsc_kv, ws8_kv, 2 * df2_cfg::kKV, df2_cfg::kH,
                                                b_xq, b_xsc, d_ing_k, df2_cfg::kKV, d_ing_v, df2_cfg::kKV, nullptr, chunk);
                    } else {
                        for (int r0 = 0; r0 < chunk; r0 += 16) {
                            const int rc = std::min(16, chunk - r0);
                            k_b70_q8row_m8_xmx_sg16(wsc_kv, ws8_kv, 2 * df2_cfg::kKV, df2_cfg::kH,
                                                    b_xq + (size_t)r0 * df2_cfg::kH, b_xsc + r0,
                                                    d_ing_k + (size_t)r0 * df2_cfg::kKV, df2_cfg::kKV,
                                                    d_ing_v + (size_t)r0 * df2_cfg::kKV, df2_cfg::kKV, nullptr, rc);
                        }
                    }
                    k_df2_ctx_kv_store_sg16(d_ing_k, d_ing_v, layers[l].k_norm,
                                            ring_k[l], ring_v[l],
                                            b_slot_ids + off, b_pos + off, chunk);
                }
                continue;
            }
#endif
            for (int l = 0; l < df2_cfg::kL; ++l) {
                q8_linear(layers[l].wk, df2_cfg::kKV, df2_cfg::kH, d_ing_h, d_ing_k, chunk);
                q8_linear(layers[l].wv, df2_cfg::kKV, df2_cfg::kH, d_ing_h, d_ing_v, chunk);
                k_df2_ctx_kv_store_sg16(d_ing_k, d_ing_v, layers[l].k_norm,
                                        ring_k[l], ring_v[l],
                                        b_slot_ids + off, b_pos + off, chunk);
            }
        }
    }

    // SYCL-Graph-Capturable Winning-Path Ingest (fixed chunk=16, writes ONLY rows m < *d_valid_m!)
    void ingest_gpu_win(const float* b_taps4_16, const int* b_slot_16, const int* b_pos_16, const int32_t* d_valid_m) {
        if (!loaded) return;
        constexpr int chunk = 16;
        constexpr int M_stride = chunk * df2_cfg::kH;
        constexpr int total = chunk * 4 * df2_cfg::kH;
        float* dst_cat = d_cat9216;
        Q().parallel_for(NR((total + 255) / 256, 256), [=](sycl::nd_item<1> it) INK_REQD_SG16 {
            const int idx = (int)it.get_global_id(0);
            if (idx >= total) return;
            const int m = idx / (4 * df2_cfg::kH);
            const int rem = idx % (4 * df2_cfg::kH);
            const int t = rem / df2_cfg::kH;
            const int d = rem % df2_cfg::kH;
            dst_cat[idx] = (m < *d_valid_m) ? b_taps4_16[(size_t)t * M_stride + (size_t)m * df2_cfg::kH + d] : 0.0f;
        });
        q8_linear(fc_q8, df2_cfg::kH, 4 * df2_cfg::kH, d_cat9216, d_ing_h, chunk);
        k_rms_norm_sg16(d_ing_h, hidden_norm, d_ing_h, df2_cfg::kH, chunk);
#if INK_SY_HAS_JOINT_MATRIX
        if (layers[0].w_qkv != nullptr && b70_kernels_enabled()) {
            k_quantize_x_q8_sg16(d_ing_h, chunk, df2_cfg::kH, b_xq, b_xsc);
            const int Nqkv = df2_cfg::kQ + 2 * df2_cfg::kKV;
            for (int l = 0; l < df2_cfg::kL; ++l) {
                const float* wsc_kv = reinterpret_cast<const float*>(layers[l].w_qkv) + df2_cfg::kQ;
                const int8_t* ws8_kv = reinterpret_cast<const int8_t*>(layers[l].w_qkv + (size_t)Nqkv * 4) + (size_t)df2_cfg::kQ * df2_cfg::kH;
                k_b70_q8row_m8_xmx_sg16(wsc_kv, ws8_kv, 2 * df2_cfg::kKV, df2_cfg::kH,
                                        b_xq, b_xsc, d_ing_k, df2_cfg::kKV, d_ing_v, df2_cfg::kKV, nullptr, chunk);
                k_df2_ctx_kv_store_sg16(d_ing_k, d_ing_v, layers[l].k_norm,
                                        ring_k[l], ring_v[l], b_slot_16, b_pos_16, chunk, d_valid_m);
            }
            return;
        }
#endif
        for (int l = 0; l < df2_cfg::kL; ++l) {
            q8_linear(layers[l].wk, df2_cfg::kKV, df2_cfg::kH, d_ing_h, d_ing_k, chunk);
            q8_linear(layers[l].wv, df2_cfg::kKV, df2_cfg::kH, d_ing_h, d_ing_v, chunk);
            k_df2_ctx_kv_store_sg16(d_ing_k, d_ing_v, layers[l].k_norm,
                                    ring_k[l], ring_v[l], b_slot_16, b_pos_16, chunk, d_valid_m);
        }
    }

    void update_ctx_hi(const int* h_slot_ids, const int* h_pos, int M) {
        if (!loaded || M <= 0) return;
        const int keep_cap = df2_cfg::kRingCap - 16;
        if (max_slots == 1 && M > keep_cap) {
            const int s0 = h_slot_ids[0];
            if (s0 >= 0 && s0 < (int)ctx_lo.size()) {
                ctx_lo[s0] = std::max(ctx_lo[s0], h_pos[M - keep_cap]);
            }
        }
        for (int m = 0; m < M; ++m) {
            const int s = h_slot_ids[m];
            const int p = h_pos[m] + 1;
            if (s >= 0 && s < (int)ctx_hi.size() && p > ctx_hi[s]) ctx_hi[s] = p;
        }
    }

    void ingest(const float* b_taps4, const int* b_slot_ids, const int* b_pos,
                const int* h_slot_ids, const int* h_pos, int M) {
        ingest_gpu(b_taps4, b_slot_ids, b_pos, M);
        update_ctx_hi(h_slot_ids, h_pos, M);
    }

    // Run Block-8 DFlash 2 forward + Q4_32 fast screen + SYCL graph + 128K Hash SuffixDrafter!
    template <class UnembedFn>
    int draft_block8(
        int slot, int32_t anchor_tok, int anchor_pos, int max_draft,
        const InkTensorInfo& emb_ti, const float* emb_norm_w, int V_padded,
        UnembedFn&& unembed_fn, int32_t* out_drafts, float* out_confs,
        bool allow_pld = false,
        Df2ForkInfo* out_fork_opt = nullptr,
        bool* out_was_root_pld = nullptr,
        int32_t* out_pld_first = nullptr,
        bool* out_pld_from_gen = nullptr,
        int32_t* out_raw_d7 = nullptr,
        float* out_raw_c7 = nullptr,
        bool record_only = false) {
        if (out_was_root_pld) *out_was_root_pld = false;
        if (out_pld_first) *out_pld_first = -1;
        if (out_pld_from_gen) *out_pld_from_gen = false;
        if (out_fork_opt) *out_fork_opt = Df2ForkInfo{};
        if (out_raw_d7) for (int i = 0; i < 7; ++i) out_raw_d7[i] = -1;
        if (out_raw_c7) for (int i = 0; i < 7; ++i) out_raw_c7[i] = 0.0f;
        if (!loaded || slot < 0 || slot >= max_slots || (!record_only && max_draft <= 0)) return 0;

        const int pld_cap = std::min({15, max_draft, max_m_cap - 1});
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        const char* g_env_top = std::getenv("INK_SY_GRAPH");
        const bool target_m48_graph = (!g_env_top || !g_env_top[0] || g_env_top[0] != '0') &&
                                      !sy_prof().on && !sy_kprof().on && max_draft >= 3 && max_m_cap >= 4;
#else
        const bool target_m48_graph = false;
#endif

        // 1. Choice A: Zero-Draft O(1) Hash-Indexed 128K+ Root-PLD (skips GPU drafter completely on strong suffix match!)
        //    When target_m48_graph is active, emits k=3 (M=4 SYCL graph) or k=7 (M=8 SYCL graph), or k=15 on >=92%-acc loops!
        if (!record_only && allow_pld && pld_cap >= 3 && anchor_pos >= 8 && slot < (int)sfx_state.size()) {
            const auto& st = sfx_state[slot];
            if ((int)st.toks.size() >= anchor_pos) {
                int32_t rkey[8];
                int klen = 0;
                const int start_p = std::max(0, anchor_pos - 7);
                bool ok = true;
                for (int p = start_p; p < anchor_pos; ++p) {
                    if (p >= (int)st.toks.size() || st.toks[p] < 0) { ok = false; break; }
                    rkey[klen++] = st.toks[p];
                }
                rkey[klen++] = anchor_tok;
                if (ok && klen >= 4) {
                    int32_t cont[16] = {};
                    int match_n = 0;
                    bool from_gen = false;
                    const int min_gen = (anchor_pos < 4352) ? 5 : 6;
                    const int min_pr  = 8;
                    const int nc = find_suffix_guarded(slot, rkey, klen, anchor_pos, min_gen, min_pr, pld_cap, cont, &match_n, &from_gen);
                    const double base_p = from_gen ? st.pld_gen_step_p : st.pld_prompt_step_p;
                    const bool strong_root = (from_gen && match_n >= 6 && base_p >= 0.72) || (match_n >= 8 && base_p >= 0.70);
                    if (strong_root && nc >= 3) {
                        const double boost  = (match_n >= 7) ? 1.05 : ((match_n == 6) ? 1.02 : 0.99);
                        const double p_step = std::clamp(base_p * boost, 0.28, 0.965);
                        double best_rate = -1.0;
                        int best_k_pld = 0;
                        if (target_m48_graph) {
                            double cum = 1.0, e_tok = 1.0;
                            for (int k = 1; k <= 3; ++k) { cum *= p_step; e_tok += cum; }
                            best_rate = e_tok / (double)rel_verify_cost_b70(4, anchor_pos);
                            best_k_pld = 3;
                            if (nc >= 7 && pld_cap >= 7) {
                                for (int k = 4; k <= 7; ++k) { cum *= p_step; e_tok += cum; }
                                const double r7 = e_tok / (double)rel_verify_cost_b70(8, anchor_pos);
                                if (r7 > best_rate) { best_rate = r7; best_k_pld = 7; }
                                if (match_n >= 8 && base_p >= 0.92 && nc >= 15 && pld_cap >= 15) {
                                    for (int k = 8; k <= 15; ++k) { cum *= p_step; e_tok += cum; }
                                    const double r15 = e_tok / (double)rel_verify_cost_b70(16, anchor_pos);
                                    if (r15 > best_rate * 1.05) { best_rate = r15; best_k_pld = 15; }
                                }
                            }
                        } else {
                            double cum = 1.0, e_tok = 1.0;
                            for (int k = 1; k <= nc; ++k) {
                                cum *= p_step;
                                e_tok += cum;
                                if (k >= 3) {
                                    const int m = 1 + k;
                                    if (m > 8 && (m & 1) != 0 && k < nc) continue;
                                    const double rate = e_tok / (double)rel_verify_cost_b70(m, anchor_pos);
                                    if (rate > best_rate) { best_rate = rate; best_k_pld = k; }
                                }
                            }
                        }
                        const double ref_rate = std::max(1.75, st.ema_df2_rate);
                        if (best_k_pld >= 3 && best_rate >= ref_rate * 1.04) {
                            for (int i = 0; i < best_k_pld; ++i) {
                                out_drafts[i] = cont[i];
                                out_confs[i] = (float)p_step;
                            }
                            if (out_was_root_pld) *out_was_root_pld = true;
                            if (out_pld_first) *out_pld_first = cont[0];
                            if (out_pld_from_gen) *out_pld_from_gen = from_gen;
                            return best_k_pld;
                        }
                    }
                }
            }
        }

        const int clo = ctx_lo[slot];
        const int chi = ctx_hi[slot];
        if (!record_only) {
            h_meta->slot = slot;
            h_meta->anchor_tok = anchor_tok;
            h_meta->anchor_pos = anchor_pos;
            h_meta->clo = clo;
            h_meta->chi = chi;
            h2d(d_meta, h_meta, sizeof(Df2StepMeta));
        }

        auto enqueue_df2 = [&]() {
            k_df2_init_block_sg16(emb_ti, emb_norm_w, b_x, anchor_tok, V_padded, d_meta);

            for (int l = 0; l < df2_cfg::kL; ++l) {
                const auto& ly = layers[l];
                k_rms_norm_sg16(b_x, ly.in_norm, b_xn, df2_cfg::kH, df2_cfg::kBlock);
                q8_linear(ly.attn_conv_proj, df2_cfg::kDyn, df2_cfg::kH, b_xn, b_dyn, df2_cfg::kBlock);
                k_df2_conv_pre_sg16(b_xn, ly.attn_conv_base, b_dyn, b_xp, df2_cfg::kBlock);
#if INK_SY_HAS_JOINT_MATRIX
                if (ly.w_qkv != nullptr) {
                    const int Nqkv = df2_cfg::kQ + 2 * df2_cfg::kKV;
                    const float* wsc_qkv = reinterpret_cast<const float*>(ly.w_qkv);
                    const int8_t* ws8_qkv = reinterpret_cast<const int8_t*>(ly.w_qkv + (size_t)Nqkv * 4);
                    k_quantize_x_q8_sg16(b_xp, df2_cfg::kBlock, df2_cfg::kH, b_xq, b_xsc);
                    k_b70_q8row_m8_xmx_sg16(wsc_qkv, ws8_qkv, Nqkv, df2_cfg::kH, b_xq, b_xsc,
                                            b_q, df2_cfg::kQ, b_k, df2_cfg::kKV, b_v, df2_cfg::kBlock);
                } else
#endif
                {
                    q8_linear(ly.wq, df2_cfg::kQ, df2_cfg::kH, b_xp, b_q, df2_cfg::kBlock);
                    q8_linear(ly.wk, df2_cfg::kKV, df2_cfg::kH, b_xp, b_k, df2_cfg::kBlock);
                    q8_linear(ly.wv, df2_cfg::kKV, df2_cfg::kH, b_xp, b_v, df2_cfg::kBlock);
                }
                k_df2_qk_both_norm_rope_sg16(b_q, ly.q_norm, b_k, ly.k_norm, anchor_pos, d_meta);
                k_df2_block_attn_sg16(b_q, b_k, b_v, ring_k[l], ring_v[l], b_ao, slot, anchor_pos, clo, chi, d_meta);
                q8_linear(ly.wo, df2_cfg::kH, df2_cfg::kQ, b_ao, b_z, df2_cfg::kBlock);
                k_df2_conv_post_add_sg16(b_x, b_z, ly.attn_conv_base, b_dyn, df2_cfg::kBlock);

                k_rms_norm_sg16(b_x, ly.post_norm, b_xn, df2_cfg::kH, df2_cfg::kBlock);
                q8_linear(ly.mlp_conv_proj, df2_cfg::kDyn, df2_cfg::kH, b_xn, b_dyn, df2_cfg::kBlock);
                k_df2_conv_pre_sg16(b_xn, ly.mlp_conv_base, b_dyn, b_xp, df2_cfg::kBlock);
#if INK_SY_HAS_JOINT_MATRIX
                if (ly.w_gu_ilv != nullptr) {
                    const int Ngu = 2 * df2_cfg::kFF;
                    const float* wsc_gu = reinterpret_cast<const float*>(ly.w_gu_ilv);
                    const int8_t* ws8_gu = reinterpret_cast<const int8_t*>(ly.w_gu_ilv + (size_t)Ngu * 4);
                    k_quantize_x_q8_sg16(b_xp, df2_cfg::kBlock, df2_cfg::kH, b_xq, b_xsc);
                    k_b70_q8row_m8_xmx_sg16(wsc_gu, ws8_gu, Ngu, df2_cfg::kH, b_xq, b_xsc,
                                            b_mh, 0, nullptr, 0, nullptr, df2_cfg::kBlock, /*fuse_swiglu_gu=*/true);
                } else
#endif
                {
                    q8_linear(ly.w_gate, df2_cfg::kFF, df2_cfg::kH, b_xp, b_mg, df2_cfg::kBlock);
                    q8_linear(ly.w_up,   df2_cfg::kFF, df2_cfg::kH, b_xp, b_mu, df2_cfg::kBlock);
                    k_df2_swiglu_sg16(b_mg, b_mu, b_mh, df2_cfg::kBlock * df2_cfg::kFF);
                }
                q8_linear(ly.w_dn, df2_cfg::kH, df2_cfg::kFF, b_mh, b_z, df2_cfg::kBlock);
                k_df2_conv_post_add_sg16(b_x, b_z, ly.mlp_conv_base, b_dyn, df2_cfg::kBlock);
            }

            k_rms_norm_sg16(b_x, final_norm, b_xn, df2_cfg::kH, df2_cfg::kBlock);
            const float* hd7 = b_xn + df2_cfg::kH;
            if (b70_kernels_enabled()) k_b70_linear_f32_hiocc_sg16(sel_h_proj, df2_cfg::kRank, df2_cfg::kH, hd7, b_gproj, 7);
            else k_linear_f32_sg16(sel_h_proj, df2_cfg::kRank, df2_cfg::kH, hd7, b_gproj, 7);
            if (scr_q4 != nullptr && scr_sc != nullptr && scr_v == df2_cfg::kV && b70_kernels_enabled()) {
                k_quantize_x_q8_sg16(hd7, 7, df2_cfg::kH, b_xq, b_xsc);
                k_df2_screen_q4_m7_sg16(scr_q4, scr_sc, scr_v, b_xq, b_xsc, b_raw_lg);
            } else {
                unembed_fn(hd7, b_raw_lg, 7);
            }
            if (b70_kernels_enabled() && b_stg_v) {
                k_df2_top16_tail_fast_sg16(b_raw_lg, df2_cfg::kV, 7, b_top_v, b_top_i, b_tail_m, b_tail_l,
                                           b_stg_v, b_stg_i, b_stg_m, b_stg_l);
            } else {
                k_df2_top16_tail_sg16(b_raw_lg, df2_cfg::kV, 7, b_top_v, b_top_i, b_tail_m, b_tail_l);
            }
            k_df2_select7_sg16(b_top_v, b_top_i, b_tail_m, b_tail_l, b_gproj, pred_cb, succ_cb,
                               anchor_tok, b_draft, b_conf, d_meta, d_fork);
        };

        bool g_done = false;
#if defined(SYCL_EXT_ONEAPI_GRAPH)
        const char* g_env = std::getenv("INK_SY_GRAPH");
        const bool g_allow = (!g_env || !g_env[0] || g_env[0] != '0') && !sy_prof().on && !sy_kprof().on && !df2_graph_failed;
        if (g_allow) {
            namespace sx = sycl::ext::oneapi::experimental;
            try {
                if (!df2_graph_exec || df2_graph_emb_ptr != emb_ti.dev_ptr) {
                    wait();
                    sx::command_graph<sx::graph_state::modifiable> g(Q().get_context(), Q().get_device());
                    g.begin_recording(Q());
                    try { enqueue_df2(); } catch (...) { try { g.end_recording(Q()); } catch (...) {} throw; }
                    g.end_recording(Q());
                    df2_graph_exec = std::make_shared<sx::command_graph<sx::graph_state::executable>>(g.finalize());
                    df2_graph_emb_ptr = emb_ti.dev_ptr;
                    fprintf(stderr, "[ink_sycl_dflash2] SYCL graph recorded for 5-layer Block-8 drafter\n");
                }
                if (record_only) return 0;
                Q().ext_oneapi_graph(*df2_graph_exec);
                g_done = true;
            } catch (const std::exception& e) {
                df2_graph_failed = true;
                df2_graph_exec.reset();
                fprintf(stderr, "[ink_sycl_dflash2] SYCL graph off: %s\n", e.what());
                try { wait(); } catch (...) {}
                if (record_only) return 0;
            }
        }
#endif
        if (record_only) return 0;
        if (sy_kprof().mode == 2) sy_kprof().rec = true;
        if (!g_done) enqueue_df2();

        d2h(h_draft_stage, b_draft, 7 * sizeof(int32_t));
        d2h(h_conf_stage, b_conf, 7 * sizeof(float));
        d2h(h_fork, d_fork, sizeof(Df2ForkInfo));
        wait();
        const int32_t* h_d = h_draft_stage;
        const float* h_c = h_conf_stage;
        if (out_fork_opt) *out_fork_opt = *h_fork;
        if (out_raw_d7) std::memcpy(out_raw_d7, h_d, 7 * sizeof(int32_t));
        if (out_raw_c7) std::memcpy(out_raw_c7, h_c, 7 * sizeof(float));

        // Calibrated adaptive draft width on B70 cost curve!
        const int k_max = std::min({7, max_draft, max_m_cap - 1});
        int best_k = k_max;
        float best_rate = 0.0f;
        float cum_arr[8] = {1.0f};
        float exp_arr[8] = {1.0f};
        float cum_p = 1.0f;
        float exp_emit = 1.0f;
        constexpr float kDraftOverhead = 0.16f;
        for (int k = 1; k <= k_max; ++k) {
            cum_p *= std::clamp(h_c[k - 1], 0.0f, 1.0f);
            exp_emit += cum_p;
            cum_arr[k] = cum_p;
            exp_arr[k] = exp_emit;
            const float rate = exp_emit / (kDraftOverhead + rel_verify_cost_b70(k + 1, anchor_pos));
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        if (target_m48_graph && k_max >= 3) {
            // 2-Bucket SYCL command_graph verify: M=4 (k=3) for low/moderate confidence, M=8 (k=7) for high confidence!
            const float rate4 = exp_arr[3] / (kDraftOverhead + rel_verify_cost_b70(4, anchor_pos));
            if (k_max >= 7) {
                const float rate8 = exp_arr[7] / (kDraftOverhead + rel_verify_cost_b70(8, anchor_pos));
                if (rate8 > rate4 * 1.02f) {
                    best_k = 7;
                    best_rate = rate8;
                } else {
                    best_k = 3;
                    best_rate = rate4;
                }
            } else {
                best_k = 3;
                best_rate = rate4;
            }
        } else if (best_rate < 0.65f && h_c[0] < 0.05f && k_max >= 1) {
            best_k = 0;
        }

        for (int i = 0; i < best_k; ++i) {
            out_drafts[i] = h_d[i];
            out_confs[i] = h_c[i];
        }

        // 2. Neural-Confirmed Mid-Chain Suffix Splice & Leaf-PLD (SYCL-graph aware, 100% lossless target verify!)
        if (allow_pld && best_k >= 2 && pld_cap >= best_k && anchor_pos >= 8 && slot < (int)sfx_state.size()) {
            const auto& st = sfx_state[slot];
            bool spliced = false;
            // 2a. Mid-chain neural-confirmed suffix splice (DFlash 2 drafted h_d[0..d-1] AND suffix history agrees cont[0] == h_d[d]!)
            for (int d = std::min(best_k - 1, 5); d >= 1 && !spliced; --d) {
                if (cum_arr[d] < 0.45f || d >= 7) continue;
                int32_t skey[8];
                int klen = 0;
                const int need_h = std::max(0, 8 - (d + 1));
                for (int p = anchor_pos - need_h; p < anchor_pos && klen < 8; ++p) {
                    if (p >= 0 && p < (int)st.toks.size() && st.toks[p] >= 0) skey[klen++] = st.toks[p];
                }
                skey[klen++] = anchor_tok;
                for (int j = 0; j < d && klen < 8; ++j) skey[klen++] = h_d[j];
                if (klen < 4) continue;
                int32_t cont[16] = {};
                int match_n = 0;
                bool from_gen = false;
                const int max_c = pld_cap - d;
                const int nc = find_suffix_guarded(slot, skey, klen, anchor_pos, 4, 5, max_c, cont, &match_n, &from_gen);
                const int min_nc = target_m48_graph ? std::max(1, (best_k <= 3 ? 3 : 7) - d) : (best_k - d + 1);
                if (nc >= min_nc && cont[0] == h_d[d]) {
                    const float sp = (float)std::clamp((from_gen ? st.pld_gen_step_p : st.pld_prompt_step_p) * (match_n >= 5 ? 1.03 : 0.97), 0.35, 0.955);
                    float c_run = cum_arr[d], e_run = exp_arr[d];
                    int best_nc = 0;
                    float best_sp_rate = best_rate * 1.015f;
                    for (int c = 1; c <= nc; ++c) {
                        const float step_p = (c == 1) ? std::max(h_c[d], sp) : sp;
                        c_run *= step_p;
                        e_run += c_run;
                        const int kt = d + c;
                        const int mt = 1 + kt;
                        if (target_m48_graph) {
                            if (kt == 3 || kt == 7) {
                                const float r_sp = e_run / (kDraftOverhead + rel_verify_cost_b70(mt, anchor_pos));
                                if (r_sp > best_sp_rate) { best_sp_rate = r_sp; best_nc = c; }
                            } else if (kt == 15 && match_n >= 8 && (from_gen ? st.pld_gen_step_p : st.pld_prompt_step_p) >= 0.92) {
                                const float r_sp = e_run / (kDraftOverhead + rel_verify_cost_b70(16, anchor_pos));
                                if (r_sp > best_sp_rate * 1.05f) { best_sp_rate = r_sp; best_nc = c; }
                            }
                        } else if (kt > best_k && !(mt > 8 && (mt & 1) != 0 && c < nc)) {
                            const float r_sp = e_run / (kDraftOverhead + rel_verify_cost_b70(mt, anchor_pos));
                            if (r_sp > best_sp_rate) { best_sp_rate = r_sp; best_nc = c; }
                        }
                    }
                    if (best_nc > 0) {
                        for (int c = 0; c < best_nc; ++c) {
                            out_drafts[d + c] = cont[c];
                            out_confs[d + c] = sp;
                        }
                        best_k = d + best_nc;
                        best_rate = best_sp_rate;
                        spliced = true;
                    }
                }
            }
            // 2b. High-confidence Leaf-PLD tail extension up to M=16 (or M=8 when best_k==3!)
            const int ext_cap = pld_cap - best_k;
            const bool allow_leaf_ext = !target_m48_graph ||
                                        (best_k == 3 && ext_cap >= 4) ||
                                        (best_k == 7 && (st.pld_gen_step_p >= 0.92 || st.pld_prompt_step_p >= 0.92) && ext_cap >= 8);
            if (!spliced && allow_leaf_ext && best_k >= 3 && ext_cap >= 2 && cum_arr[best_k] >= 0.42f) {
                int32_t lkey[8];
                int klen = 0;
                const int need_h = std::max(0, 8 - (best_k + 1));
                for (int p = anchor_pos - need_h; p < anchor_pos && klen < 8; ++p) {
                    if (p >= 0 && p < (int)st.toks.size() && st.toks[p] >= 0) lkey[klen++] = st.toks[p];
                }
                if (klen < 8 && best_k + 1 <= 8 - klen) lkey[klen++] = anchor_tok;
                for (int j = std::max(0, best_k - (8 - klen)); j < best_k && klen < 8; ++j) {
                    lkey[klen++] = out_drafts[j];
                }
                if (klen >= 4) {
                    int32_t cont[16] = {};
                    int match_n = 0;
                    bool from_gen = false;
                    const int nc = find_suffix_guarded(slot, lkey, klen, anchor_pos, 4, 5, ext_cap, cont, &match_n, &from_gen);
                    if (nc >= (target_m48_graph ? 4 : 2)) {
                        const float lp = (float)std::clamp((from_gen ? st.pld_gen_step_p : st.pld_prompt_step_p) * (match_n >= 5 ? 1.01 : 0.94), 0.32, 0.94);
                        float c_run = cum_arr[best_k], e_run = exp_arr[best_k];
                        int best_ext = 0;
                        float best_ext_rate = best_rate * 1.015f;
                        for (int c = 1; c <= nc; ++c) {
                            c_run *= lp;
                            e_run += c_run;
                            const int mt = 1 + best_k + c;
                            if (target_m48_graph) {
                                if (mt == 8) {
                                    const float r_ext = e_run / (kDraftOverhead + rel_verify_cost_b70(8, anchor_pos));
                                    if (r_ext > best_ext_rate) { best_ext_rate = r_ext; best_ext = c; }
                                } else if (mt == 16 && match_n >= 8 && (from_gen ? st.pld_gen_step_p : st.pld_prompt_step_p) >= 0.92) {
                                    const float r_ext = e_run / (kDraftOverhead + rel_verify_cost_b70(16, anchor_pos));
                                    if (r_ext > best_ext_rate * 1.05f) { best_ext_rate = r_ext; best_ext = c; }
                                }
                                continue;
                            }
                            if (mt > 8 && (mt & 1) != 0 && c < nc) continue;
                            const float r_ext = e_run / (kDraftOverhead + rel_verify_cost_b70(mt, anchor_pos));
                            if (r_ext > best_ext_rate) { best_ext_rate = r_ext; best_ext = c; }
                        }
                        if (best_ext > 0) {
                            for (int c = 0; c < best_ext; ++c) {
                                out_drafts[best_k + c] = cont[c];
                                out_confs[best_k + c] = lp;
                            }
                            best_k += best_ext;
                        }
                    }
                }
            }
        }

        return best_k;
    }
};

}  // namespace ink_sycl
