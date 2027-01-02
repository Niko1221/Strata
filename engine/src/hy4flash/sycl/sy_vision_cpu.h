// SPDX-License-Identifier: MIT
// sy_vision_cpu.h - Cleanroom multi-threaded CPU SigLIP2 Vision encoder (0 bytes GPU VRAM!) for Hy4.1-Flash.
// Default on discrete Intel Arc GPUs with < 22 GiB VRAM (B580 12 GB, A770 16 GB, A750 8 GB) or `--vision-mode cpu`.
// Supports both `mmproj-Hy4.1-flash-bf16.gguf` (441 tensors) and legacy `Hy4-Flash-Vision.strata`.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "hy4_vision.h"
#include "strata/artifact/gguf_reader.hpp"

namespace hy4s {
namespace vit_cpu {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (man == 0u) u = sign;
        else {
            float v = static_cast<float>(man) * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (man << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
inline float gelu_erf(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865476f));
}

template <class Fn>
inline void parallel_for_rows(int rows, int nthreads, Fn&& fn) {
    const int nt = std::max(1, std::min(nthreads, rows));
    if (nt == 1) { fn(0, rows); return; }
    std::vector<std::thread> th;
    th.reserve(static_cast<size_t>(nt));
    const int chunk = (rows + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        const int r0 = t * chunk;
        const int r1 = std::min(rows, r0 + chunk);
        if (r0 >= r1) break;
        th.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
    for (auto& x : th) x.join();
}

enum WeightDtype : int { WT_F32 = 0, WT_F16 = 1, WT_BF16 = 2, WT_Q8_0 = 3 };

struct TensorView {
    const uint8_t* data = nullptr;
    WeightDtype dtype = WT_F32;
    size_t elems = 0;
};

// Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] with optional epilogue:
// epi: 0=store, 1=gelu_tanh, 2=gelu_erf, 3=add_inplace, 4=add_pe
inline void matmul_cpu(const float* X, const TensorView& W, const float* bias,
                       float* Y, const float* pe, int M, int N, int K,
                       int epi, int nthreads, int rowmap_ow = 0) {
    parallel_for_rows(M, nthreads, [&](int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* xr = X + static_cast<size_t>(m) * K;
            const size_t dst_row = (rowmap_ow > 0) ? static_cast<size_t>(m + m / rowmap_ow) : static_cast<size_t>(m);
            float* yr = Y + dst_row * N;
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                if (W.dtype == WT_BF16) {
                    const uint16_t* wr = reinterpret_cast<const uint16_t*>(W.data) + static_cast<size_t>(n) * K;
                    for (int k = 0; k < K; ++k) acc += xr[k] * bf16_to_f32(wr[k]);
                } else if (W.dtype == WT_F16) {
                    const uint16_t* wr = reinterpret_cast<const uint16_t*>(W.data) + static_cast<size_t>(n) * K;
                    for (int k = 0; k < K; ++k) acc += xr[k] * fp16_to_f32(wr[k]);
                } else if (W.dtype == WT_Q8_0) {
                    const size_t row_bytes = static_cast<size_t>(K / 32) * 34u;
                    const uint8_t* row = W.data + static_cast<size_t>(n) * row_bytes;
                    const int nblocks = K / 32;
                    for (int b = 0; b < nblocks; ++b) {
                        const uint8_t* blk = row + static_cast<size_t>(b) * 34u;
                        const uint16_t dh = static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
                        const float d = fp16_to_f32(dh);
                        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                        const float* xb = xr + b * 32;
                        float bsum = 0.0f;
                        for (int j = 0; j < 32; ++j) bsum += xb[j] * static_cast<float>(qs[j]);
                        acc += d * bsum;
                    }
                } else {
                    const float* wr = reinterpret_cast<const float*>(W.data) + static_cast<size_t>(n) * K;
                    for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
                }
                const float v = acc + (bias ? bias[n] : 0.0f);
                if (epi == 0) yr[n] = v;
                else if (epi == 1) yr[n] = gelu_tanh(v);
                else if (epi == 2) yr[n] = gelu_erf(v);
                else if (epi == 3) yr[n] += v;
                else yr[n] = v + pe[static_cast<size_t>(m) * N + n];
            }
        }
    });
}

inline void layernorm_cpu(const float* X, const float* w, const float* b, float* Y,
                          int N, int D, float eps, int nthreads) {
    parallel_for_rows(N, nthreads, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* xr = X + static_cast<size_t>(r) * D;
            float* yr = Y + static_cast<size_t>(r) * D;
            double s = 0.0;
            for (int d = 0; d < D; ++d) s += xr[d];
            const float mean = static_cast<float>(s / D);
            double v = 0.0;
            for (int d = 0; d < D; ++d) { const float df = xr[d] - mean; v += df * df; }
            const float inv = 1.0f / std::sqrt(static_cast<float>(v / D) + eps);
            for (int d = 0; d < D; ++d) yr[d] = (xr[d] - mean) * inv * w[d] + b[d];
        }
    });
}

inline void attention_cpu(const float* Q, const float* K, const float* V, float* O,
                          int N, int D, int NH, float scale, int nthreads) {
    const int HD = D / NH;
    parallel_for_rows(NH, nthreads, [&](int h0, int h1) {
        std::vector<float> scores(static_cast<size_t>(N));
        for (int h = h0; h < h1; ++h) {
            const int off = h * HD;
            for (int i = 0; i < N; ++i) {
                const float* qi = Q + static_cast<size_t>(i) * D + off;
                float mx = -3.0e38f;
                for (int j = 0; j < N; ++j) {
                    const float* kj = K + static_cast<size_t>(j) * D + off;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qi[d] * kj[d];
                    scores[static_cast<size_t>(j)] = dot * scale;
                    if (scores[static_cast<size_t>(j)] > mx) mx = scores[static_cast<size_t>(j)];
                }
                float sum = 0.0f;
                for (int j = 0; j < N; ++j) {
                    scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - mx);
                    sum += scores[static_cast<size_t>(j)];
                }
                const float inv = 1.0f / sum;
                float* oi = O + static_cast<size_t>(i) * D + off;
                std::memset(oi, 0, static_cast<size_t>(HD) * sizeof(float));
                for (int j = 0; j < N; ++j) {
                    const float w = scores[static_cast<size_t>(j)] * inv;
                    const float* vj = V + static_cast<size_t>(j) * D + off;
                    for (int d = 0; d < HD; ++d) oi[d] += w * vj[d];
                }
            }
        }
    });
}

// Host-only Vision CPU encoder (0 bytes VRAM!).
struct CpuVisionEncoder {
    hy4::VitCfg cfg;
    bool loaded = false;
    bool is_gguf = false;
    bool pos_has_cls = false;
    bool gelu_tanh_ffn = true;
    int nthreads = 8;
    std::unique_ptr<strata::GgufFile> gf;
    std::vector<uint8_t> strata_buf;
    std::unordered_map<std::string, TensorView> T;

    const TensorView& tv(const std::string& name) const { return T.at(name); }
    const float* wf(const std::string& name) const { return reinterpret_cast<const float*>(T.at(name).data); }

    bool load_gguf(const std::string& path, std::string& err) {
        try {
            gf = std::make_unique<strata::GgufFile>(path);
            const auto* arch = gf->get("general.architecture");
            const auto* proj = gf->get("clip.projector_type");
            if (!arch || arch->s != "clip" || !proj || proj->s != "hy_v4_flash") {
                err = "GGUF mmproj is not hy_v4_flash clip vision encoder";
                return false;
            }
            if (const auto* v = gf->get("clip.vision.patch_size")) cfg.patch = (int)v->u;
            if (const auto* v = gf->get("clip.vision.embedding_length")) cfg.hidden = (int)v->u;
            if (const auto* v = gf->get("clip.vision.feed_forward_length")) cfg.ffn = (int)v->u;
            if (const auto* v = gf->get("clip.vision.block_count")) cfg.layers = (int)v->u;
            if (const auto* v = gf->get("clip.vision.attention.head_count")) cfg.heads = (int)v->u;
            if (const auto* v = gf->get("clip.vision.projection_dim")) cfg.out_hidden = (int)v->u;
            if (const auto* v = gf->get("clip.vision.spatial_merge_size")) cfg.merge = (int)v->u;
            if (const auto* v = gf->get("clip.vision.attention.layer_norm_epsilon")) cfg.eps = (float)v->num();
            cfg.pos_edge = 128;
            pos_has_cls = false;  // convert_mmproj_hy41.py drops CLS row 0 -> exact 16,384 rows!
            gelu_tanh_ffn = true;

            T.clear();
            for (const auto& t : gf->tensors()) {
                TensorView v;
                v.data = gf->tensor_data(t);
                if (!v.data) { err = "mmproj null tensor_data for " + t.name; return false; }
                if (t.type == 0u) v.dtype = WT_F32;
                else if (t.type == 30u) v.dtype = WT_BF16;
                else if (t.type == 1u) v.dtype = WT_F16;
                else if (t.type == 8u) v.dtype = WT_Q8_0;
                else { err = "unsupported mmproj tensor dtype for " + t.name; return false; }
                v.elems = 1;
                for (auto d : t.shape) v.elems *= static_cast<size_t>(d);
                T[t.name] = v;
            }
            is_gguf = true;
            loaded = true;
            nthreads = std::max(2, static_cast<int>(std::thread::hardware_concurrency()));
            fprintf(stderr, "[vision-cpu] loaded GGUF mmproj (%zu tensors, 0 B VRAM, %d CPU threads)\n", T.size(), nthreads);
            return true;
        } catch (const std::exception& e) {
            err = std::string("mmproj CPU load failed: ") + e.what();
            return false;
        }
    }

    // Encode host RGB [h][w][3] -> host fp32 rows_out[(h/32)*(w/32 + 1)][out_hidden] (0 bytes VRAM!)
    bool encode_host(const uint8_t* rgb, int h, int w, std::vector<float>& rows_out,
                     const std::atomic<bool>* cancel, std::string& err) const {
        if (!loaded) { err = "CPU vision encoder not loaded"; return false; }
        const int P = cfg.patch, D = cfg.hidden, NH = cfg.heads, FF = cfg.ffn, OD = cfg.out_hidden;
        if (h % (P * cfg.merge) || w % (P * cfg.merge) || h < 32 || w < 32) {
            err = "picture size must be a multiple of 32";
            return false;
        }
        const int gh = h / P, gw = w / P, N = gh * gw, oh = gh / 2, ow = gw / 2, M2 = oh * ow;

        // 1. Patchify [N][768]
        std::vector<float> pix(static_cast<size_t>(N) * 768);
        parallel_for_rows(N, nthreads, [&](int p0, int p1) {
            for (int pidx = p0; pidx < p1; ++pidx) {
                const int py = pidx / gw, px = pidx % gw;
                float* dst = pix.data() + static_cast<size_t>(pidx) * 768;
                for (int e = 0; e < 768; ++e) {
                    const int c = e >> 8, dy = (e >> 4) & 15, dx = e & 15;
                    const float v = static_cast<float>(rgb[(static_cast<size_t>(py * 16 + dy) * w + px * 16 + dx) * 3 + c]) * (1.0f / 255.0f);
                    dst[e] = (v - 0.5f) / 0.5f;
                }
            }
        });

        // 2. Bilinear position embedding
        std::vector<float> pe(static_cast<size_t>(N) * D);
        const TensorView& pos_t = tv(is_gguf ? "v.position_embd.weight" : "vit.embeddings.position_embedding.weight");
        const float sy = static_cast<float>(1.0 / ((static_cast<double>(gh) + 0.1) / cfg.pos_edge));
        const float sx = static_cast<float>(1.0 / ((static_cast<double>(gw) + 0.1) / cfg.pos_edge));
        const size_t cls_skip = pos_has_cls ? static_cast<size_t>(D) : 0u;
        parallel_for_rows(N, nthreads, [&](int p0, int p1) {
            for (int p = p0; p < p1; ++p) {
                const int y = p / gw, x = p % gw;
                float fy = std::max(0.0f, sy * (static_cast<float>(y) + 0.5f) - 0.5f);
                float fx = std::max(0.0f, sx * (static_cast<float>(x) + 0.5f) - 0.5f);
                int y0 = std::min(static_cast<int>(fy), cfg.pos_edge - 1);
                int x0 = std::min(static_cast<int>(fx), cfg.pos_edge - 1);
                const int y1 = std::min(y0 + 1, cfg.pos_edge - 1);
                const int x1 = std::min(x0 + 1, cfg.pos_edge - 1);
                const float ly = fy - static_cast<float>(y0), lx = fx - static_cast<float>(x0);
                auto rd = [&](int ry, int rx, int c) -> float {
                    const size_t idx = cls_skip + (static_cast<size_t>(ry) * cfg.pos_edge + rx) * D + c;
                    if (pos_t.dtype == WT_F32) return reinterpret_cast<const float*>(pos_t.data)[idx];
                    if (pos_t.dtype == WT_BF16) return bf16_to_f32(reinterpret_cast<const uint16_t*>(pos_t.data)[idx]);
                    return fp16_to_f32(reinterpret_cast<const uint16_t*>(pos_t.data)[idx]);
                };
                float* dst = pe.data() + static_cast<size_t>(p) * D;
                for (int c = 0; c < D; ++c) {
                    const float a = rd(y0, x0, c), b = rd(y0, x1, c), cc = rd(y1, x0, c), dd = rd(y1, x1, c);
                    dst[c] = (1.0f - ly) * ((1.0f - lx) * a + lx * b) + ly * ((1.0f - lx) * cc + lx * dd);
                }
            }
        });

        // 3. Patch embedding + pos
        std::vector<float> x(static_cast<size_t>(N) * D), hbuf(static_cast<size_t>(N) * D);
        std::vector<float> q(static_cast<size_t>(N) * D), k(static_cast<size_t>(N) * D), v(static_cast<size_t>(N) * D);
        std::vector<float> ff(static_cast<size_t>(N) * FF);
        matmul_cpu(pix.data(), tv(is_gguf ? "v.patch_embd.weight" : "vit.embeddings.patch_embedding.weight"),
                   wf(is_gguf ? "v.patch_embd.bias" : "vit.embeddings.patch_embedding.bias"),
                   x.data(), pe.data(), N, D, 768, 4, nthreads);

        // 4. 27 ViT layers
        const float scale = 1.0f / std::sqrt(static_cast<float>(D / NH));
        for (int il = 0; il < cfg.layers; ++il) {
            if (cancel && cancel->load()) { err = "cancelled"; return false; }
            const std::string p = is_gguf ? ("v.blk." + std::to_string(il) + ".") : ("vit.layers." + std::to_string(il) + ".");
            layernorm_cpu(x.data(), wf(p + (is_gguf ? "ln1.weight" : "input_layernorm.weight")),
                          wf(p + (is_gguf ? "ln1.bias" : "input_layernorm.bias")), hbuf.data(), N, D, cfg.eps, nthreads);
            matmul_cpu(hbuf.data(), tv(p + (is_gguf ? "attn_q.weight" : "self_attn.q_proj.weight")), wf(p + (is_gguf ? "attn_q.bias" : "self_attn.q_proj.bias")), q.data(), nullptr, N, D, D, 0, nthreads);
            matmul_cpu(hbuf.data(), tv(p + (is_gguf ? "attn_k.weight" : "self_attn.k_proj.weight")), wf(p + (is_gguf ? "attn_k.bias" : "self_attn.k_proj.bias")), k.data(), nullptr, N, D, D, 0, nthreads);
            matmul_cpu(hbuf.data(), tv(p + (is_gguf ? "attn_v.weight" : "self_attn.v_proj.weight")), wf(p + (is_gguf ? "attn_v.bias" : "self_attn.v_proj.bias")), v.data(), nullptr, N, D, D, 0, nthreads);
            attention_cpu(q.data(), k.data(), v.data(), hbuf.data(), N, D, NH, scale, nthreads);
            matmul_cpu(hbuf.data(), tv(p + (is_gguf ? "attn_out.weight" : "self_attn.o_proj.weight")), wf(p + (is_gguf ? "attn_out.bias" : "self_attn.o_proj.bias")), x.data(), nullptr, N, D, D, 3, nthreads);
            layernorm_cpu(x.data(), wf(p + (is_gguf ? "ln2.weight" : "post_attention_layernorm.weight")),
                          wf(p + (is_gguf ? "ln2.bias" : "post_attention_layernorm.bias")), hbuf.data(), N, D, cfg.eps, nthreads);
            matmul_cpu(hbuf.data(), tv(p + (is_gguf ? "ffn_up.weight" : "mlp.dense_h_to_4h.weight")), wf(p + (is_gguf ? "ffn_up.bias" : "mlp.dense_h_to_4h.bias")), ff.data(), nullptr, N, FF, D, gelu_tanh_ffn ? 1 : 2, nthreads);
            matmul_cpu(ff.data(), tv(p + (is_gguf ? "ffn_down.weight" : "mlp.dense_4h_to_h.weight")), wf(p + (is_gguf ? "ffn_down.bias" : "mlp.dense_4h_to_h.bias")), x.data(), nullptr, N, D, FF, 3, nthreads);
        }

        // 5. RMSNorm + 2x2 spatial merge -> mm.0 (GELU-erf) -> mm.2 + image_newline
        std::vector<float> A(static_cast<size_t>(M2) * D * 4, 0.0f);
        const float* pre_w = wf(is_gguf ? "mm.pre_norm.weight" : "vit.perceive.norm.weight");
        parallel_for_rows(N, nthreads, [&](int p0, int p1) {
            for (int p = p0; p < p1; ++p) {
                const int y = p / gw, xx = p % gw;
                const float* xr = x.data() + static_cast<size_t>(p) * D;
                double ss = 0.0;
                for (int i = 0; i < D; ++i) ss += xr[i] * xr[i];
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + cfg.eps);
                const size_t cell = static_cast<size_t>(y >> 1) * (gw >> 1) + (xx >> 1);
                const int sub = (y & 1) * 2 + (xx & 1);
                for (int i = 0; i < D; ++i) A[cell * (D * 4) + static_cast<size_t>(i) * 4 + sub] = xr[i] * inv * pre_w[i];
            }
        });
        std::vector<float> mid(static_cast<size_t>(M2) * D * 4);
        matmul_cpu(A.data(), tv(is_gguf ? "mm.0.weight" : "vit.perceive.proj.0.weight"),
                   wf(is_gguf ? "mm.0.bias" : "vit.perceive.proj.0.bias"),
                   mid.data(), nullptr, M2, D * 4, D * 4, 2, nthreads);
        rows_out.assign(static_cast<size_t>(oh) * (ow + 1) * OD, 0.0f);
        matmul_cpu(mid.data(), tv(is_gguf ? "mm.2.weight" : "vit.perceive.proj.2.weight"),
                   wf(is_gguf ? "mm.2.bias" : "vit.perceive.proj.2.bias"),
                   rows_out.data(), nullptr, M2, OD, D * 4, 0, nthreads, ow);
        const float* nl = wf(is_gguf ? "v.image_newline" : "vit.perceive.image_newline");
        for (int r = 0; r < oh; ++r) {
            std::memcpy(rows_out.data() + (static_cast<size_t>(r) * (ow + 1) + ow) * OD, nl, static_cast<size_t>(OD) * sizeof(float));
        }
        return true;
    }
};

}  // namespace vit_cpu
}  // namespace hy4s
