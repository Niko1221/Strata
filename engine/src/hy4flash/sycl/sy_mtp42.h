// SPDX-License-Identifier: MIT
// sy_mtp42.h - Built-in blk.42 Multi-Token Prediction (MTP) drafter fallback for Hy4.1-Flash GGUF on Intel Arc SYCL.
// Used when `--draft mtp` is selected or when `--draft auto` runs without an external Hy4.1-flash-DFly2.1-*.gguf.
// Loads blk.42 trunk tensors from Shard 1 on demand (optionally quantizing BF16 matrices to Q8_0 at load time to cut
// VRAM footprint in half) and runs 1-token speculative prediction reusing Runner's lm_head & token embeddings.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "sy_dfly2.h"

namespace hy4s {

// Quantize a host BF16 matrix [rows, cols] (cols % 32 == 0) to GGUF Q8_0 [rows, cols/32 * 34 B] on the fly.
inline void quantize_bf16_to_q8_0_host(const uint16_t* bf16, uint8_t* dst, int rows, int cols) {
    const int nb = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const uint16_t* row = bf16 + static_cast<size_t>(r) * cols;
        uint8_t* out = dst + static_cast<size_t>(r) * nb * 34;
        for (int b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                uint32_t u = static_cast<uint32_t>(row[b * 32 + k]) << 16;
                float v;
                std::memcpy(&v, &u, 4);
                vals[k] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const float d = amax / 127.0f;
            const sycl::half dh = static_cast<sycl::half>(d);
            uint16_t dh_bits = 0;
            std::memcpy(&dh_bits, &dh, 2);
            const float d_f32 = static_cast<float>(dh);
            const float inv_d = d_f32 > 0.0f ? (1.0f / d_f32) : 0.0f;
            uint8_t* blk = out + static_cast<size_t>(b) * 34;
            blk[0] = static_cast<uint8_t>(dh_bits & 0xFFu);
            blk[1] = static_cast<uint8_t>(dh_bits >> 8);
            for (int k = 0; k < 32; ++k) {
                int q = static_cast<int>(std::lrintf(vals[k] * inv_d));
                q = std::max(-127, std::min(127, q));
                blk[2 + k] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
}

struct SyMtp42 {
    Runner& r;
    bool ok = false;
    bool quant_q8 = true;
    uint8_t* slab = nullptr;
    std::unordered_map<std::string, const uint8_t*> ptr;
    std::unordered_map<std::string, hy4::TInfo> ti;
    std::unordered_set<std::string> xe2_packed;

    // Device scratch for single-step blk.42 MTP forward
    float* h_emb = nullptr;
    float* h_prev = nullptr;
    half* h_cat = nullptr;
    float* h_cur = nullptr;
    half* h_cur_h = nullptr;
    float* h_f1 = nullptr;
    float* h_f2 = nullptr;
    float* h_f3 = nullptr;
    float* h_f4 = nullptr;
    half* h_qr = nullptr;
    half* h_qa = nullptr;
    half* h_ctx = nullptr;
    half* h_o = nullptr;
    half* h_mlp = nullptr;
    half* h_fin = nullptr;
    half* kv_cache = nullptr;
    int32_t* d_tok = nullptr;
    int32_t* d_out_tok = nullptr;
    int kv_slots = 0;

    explicit SyMtp42(Runner& rr) : r(rr) {}

    ~SyMtp42() {
        if (slab) dfree(slab);
        if (kv_cache) dfree(kv_cache);
        for (void* p : {(void*)h_emb, (void*)h_prev, (void*)h_cat, (void*)h_cur, (void*)h_cur_h,
                        (void*)h_f1, (void*)h_f2, (void*)h_f3, (void*)h_f4, (void*)h_qr,
                        (void*)h_qa, (void*)h_ctx, (void*)h_o, (void*)h_mlp, (void*)h_fin,
                        (void*)d_tok, (void*)d_out_tok}) {
            if (p) dfree(p);
        }
    }

    bool init(std::string& err, bool use_q8_on_load = true) {
        if (!r.g.is_gguf || !r.g.gguf.has_blk42_mtp) {
            err = "model has no built-in blk.42 MTP layer";
            return false;
        }
        quant_q8 = use_q8_on_load;
        const bool use_xe2 = xe2::esimd_enabled();
        std::unique_ptr<strata::GgufFile> owned_gf;
        if (!r.g.gguf.gf) {
            try {
                owned_gf = std::make_unique<strata::GgufFile>(r.g.gguf.shard1_path);
            } catch (const std::exception& e) {
                err = std::string("blk.42 MTP open failed: ") + e.what();
                return false;
            }
        }
        const auto& gf = r.g.gguf.gf ? *r.g.gguf.gf : *owned_gf;

        struct Item {
            const strata::TensorInfo* gt = nullptr;
            int src_fmt = 0, dst_fmt = 0;
            int rows = 0, cols = 0;
            uint64_t raw_bytes = 0, dev_bytes = 0;
            bool conv_q8 = false;
            bool pack_xe2 = false;
        };
        std::vector<Item> items;
        uint64_t total_dev = 0, max_buf = 0;
        for (const auto& t : gf.tensors()) {
            if (t.name.rfind("blk.42.", 0) != 0) continue;
            if (t.name.find("_exps.weight") != std::string::npos) continue;  // dense shared + attention + nextn only
            Item it;
            it.gt = &t;
            it.src_fmt = gguf_type_to_fmt(static_cast<int>(t.type));
            it.raw_bytes = gguf_tensor_byte_size(t);
            if (t.shape.size() == 2) { it.cols = (int)t.shape[0]; it.rows = (int)t.shape[1]; }
            else if (t.shape.size() == 1) { it.rows = (int)t.shape[0]; it.cols = 1; }
            else if (t.shape.size() == 3) { it.cols = (int)t.shape[0]; it.rows = (int)(t.shape[1] * t.shape[2]); }
            const bool is_kvb = (t.name.find("attn_k_b") != std::string::npos || t.name.find("attn_v_b") != std::string::npos);
            it.conv_q8 = quant_q8 && (it.src_fmt == FMT_GGUF_BF16) && (t.shape.size() == 2) && (it.cols % 32 == 0) && !is_kvb;
            it.dst_fmt = it.conv_q8 ? FMT_GGUF_Q8_0 : it.src_fmt;
            it.pack_xe2 = !is_kvb && t.shape.size() == 2 && use_xe2 && xe2::pack_supported(it.dst_fmt, it.cols);
            const uint64_t stage_b = it.conv_q8 ? (static_cast<uint64_t>(it.rows) * gguf_row_bytes(FMT_GGUF_Q8_0, it.cols)) : it.raw_bytes;
            const uint64_t db = it.pack_xe2 ? xe2::packed_bytes(it.dst_fmt, it.rows, it.cols) : stage_b;
            it.dev_bytes = (db + 255ull) & ~255ull;
            total_dev += it.dev_bytes;
            max_buf = std::max(max_buf, std::max(stage_b, it.dev_bytes));

            hy4::TInfo e;
            e.name = t.name;
            e.fmt = it.dst_fmt;
            e.bytes = stage_b;
            if (t.shape.size() == 2) e.shape = {it.rows, it.cols};
            else if (t.shape.size() == 1) e.shape = {it.rows};
            else for (auto d : t.shape) e.shape.push_back((int64_t)d);
            ti[t.name] = e;
            items.push_back(it);
        }
        if (items.empty() || !ti.count("blk.42.nextn.eh_proj.weight")) {
            err = "blk.42 MTP missing nextn projection tensors";
            return false;
        }
        slab = dalloc<uint8_t>(total_dev);
        std::vector<uint8_t> tmp_q8(max_buf + 4096);
        uint8_t* pbuf = halloc<uint8_t>(max_buf + 4096);
        uint64_t pos = 0;
        for (const auto& it : items) {
            const uint8_t* src = gf.tensor_data(*it.gt);
            if (!src) {
                sycl::free(pbuf, Q());
                err = "blk.42 null tensor_data for " + it.gt->name;
                return false;
            }
            const uint8_t* cur_src = src;
            uint64_t cur_bytes = it.raw_bytes;
            if (it.conv_q8) {
                quantize_bf16_to_q8_0_host(reinterpret_cast<const uint16_t*>(src), tmp_q8.data(), it.rows, it.cols);
                cur_src = tmp_q8.data();
                cur_bytes = static_cast<uint64_t>(it.rows) * gguf_row_bytes(FMT_GGUF_Q8_0, it.cols);
            }
            if (it.pack_xe2) {
                const size_t pb = xe2::packed_bytes(it.dst_fmt, it.rows, it.cols);
                xe2::pack_weights_host(it.dst_fmt, cur_src, pbuf, it.rows, it.cols);
                Q().memcpy(slab + pos, pbuf, pb).wait();
                xe2_packed.insert(it.gt->name);
            } else {
                Q().memcpy(slab + pos, cur_src, cur_bytes).wait();
            }
            ptr[it.gt->name] = slab + pos;
            pos += it.dev_bytes;
        }
        sycl::free(pbuf, Q());

        h_emb = dalloc<float>(HID);
        h_prev = dalloc<float>(HID);
        h_cat = dalloc<half>(2 * HID);
        h_cur = dalloc<float>(HID);
        h_cur_h = dalloc<half>(HID);
        h_f1 = dalloc<float>(16384);
        h_f2 = dalloc<float>(16384);
        h_f3 = dalloc<float>(16384);
        h_f4 = dalloc<float>(16384);
        h_qr = dalloc<half>(1024);
        h_qa = dalloc<half>(32 * 576);
        h_ctx = dalloc<half>(32 * 512);
        h_o = dalloc<half>(8192);
        h_mlp = dalloc<half>(2048);
        h_fin = dalloc<half>(HID);
        d_tok = dalloc<int32_t>(4);
        d_out_tok = dalloc<int32_t>(4);
        kv_slots = r.slots_sparse;
        const size_t kv_b = mla_cache_bytes_fmt(kv_slots, r.kv_fmt);
        kv_cache = reinterpret_cast<half*>(dalloc<uint8_t>(kv_b));
        dzero(kv_cache, kv_b);
        wait();
        ok = true;
        fprintf(stderr, "[mtp42] loaded built-in blk.42 MTP fallback (%.1f MiB VRAM, q8=%d, %zu Xe2-packed)\n",
                total_dev / 1048576.0, (int)quant_q8, xe2_packed.size());
        return true;
    }

    void snap_h(int row) {
        if (!ok) return;
        dfly_h2f(r.hfin + static_cast<size_t>(row) * HID, h_prev, HID);
    }

    void lin42(const std::string& n, const half* X, float* Y) const {
        const auto& t = ti.at(n);
        gguf_kern::linear_gguf_auto(t.fmt, ptr.at(n), (int)t.rows(), (int)t.cols(), X, Y, 1, xe2_packed.count(n) != 0);
    }
    const float* wf42(const std::string& n) const { return reinterpret_cast<const float*>(ptr.at(n)); }

    // Predict 1 draft token at position `a` given anchor token `xa` and snapped trunk hidden state `h_prev`.
    bool draft_one(int a, int32_t xa, int32_t& out_tok) {
        if (!ok || a + 2 >= kv_slots) return false;
        h2d(d_tok, &xa, 4);
        const auto& et = r.ti("model.embed_tokens.weight");
        gguf_kern::embed_rows_gguf(et.fmt, r.tw("model.embed_tokens.weight"), d_tok, h_emb, 1);
        dfly_cat2(h_emb, wf42("blk.42.nextn.enorm.weight"), h_prev, wf42("blk.42.nextn.hnorm.weight"), h_cat, r.c.rms_eps);
        lin42("blk.42.nextn.eh_proj.weight", h_cat, h_cur);

        // Single-layer MLA attention + shared FFN (blk.42)
        rms_rows(h_cur, wf42("blk.42.attn_norm.weight"), nullptr, h_cur_h, HID, r.c.rms_eps, 1, 256);
        lin42("blk.42.attn_q_a.weight", h_cur_h, h_f1);
        rms_rows(h_f1, wf42("blk.42.attn_q_a_norm.weight"), nullptr, h_qr, r.c.q_lora, r.c.rms_eps, 1, 256);
        lin42("blk.42.attn_q_b.weight", h_qr, h_f2);
        lin42("blk.42.attn_kv_a_mqa.weight", h_cur_h, h_f3);
        mla_write_kv_quant(r.kv_fmt, h_f3, wf42("blk.42.attn_kv_a_norm.weight"),
                           reinterpret_cast<uint8_t*>(kv_cache), 1, a, nullptr, false, 0,
                           (float)r.c.theta_sparse, r.c.rms_eps);
        mla_prep_q_gguf(ti.at("blk.42.attn_k_b.weight").fmt, ptr.at("blk.42.attn_k_b.weight"),
                        h_f2, h_qa, 1, 32, a, nullptr, false, (float)r.c.theta_sparse);
        lin42("blk.42.attn_gate.weight", h_cur_h, h_f4);
        MlaAttnArgs ma;
        ma.M = 1; ma.NH = 32; ma.p0 = a; ma.cache_slots = kv_slots; ma.mode = MLA_CAUSAL;
        r.ensure_mla_ws(mla_workspace_bytes(ma));
        mla_attend_quant(r.kv_fmt, h_qa, reinterpret_cast<const uint8_t*>(kv_cache),
                         wf42("blk.42.attn_sinks.weight"), h_ctx, ma, nullptr, false, r.mla_ws, r.mla_ws_bytes);
        mla_vup_gguf(ti.at("blk.42.attn_v_b.weight").fmt, ptr.at("blk.42.attn_v_b.weight"),
                     h_ctx, h_f4, h_o, 1, 32);
        lin42("blk.42.attn_output.weight", h_o, h_f1);
        dfly_rms_resid(h_f1, wf42("blk.42.post_attention_norm.weight"), h_cur, r.c.rms_eps, 1);

        // Shared FFN
        rms_rows(h_cur, wf42("blk.42.ffn_norm.weight"), nullptr, h_cur_h, HID, r.c.rms_eps, 1, 256);
        lin42("blk.42.ffn_gate_shexp.weight", h_cur_h, h_f1);
        lin42("blk.42.ffn_up_shexp.weight", h_cur_h, h_f2);
        swiglu_h(h_f1, h_f2, h_mlp, 1536);
        lin42("blk.42.ffn_down_shexp.weight", h_mlp, h_f3);
        dfly_rms_resid(h_f3, wf42("blk.42.post_ffw_norm.weight"), h_cur, r.c.rms_eps, 1);

        // Shared head norm + trunk lm_head argmax
        rms_rows(h_cur, wf42("blk.42.nextn.shared_head_norm.weight"), nullptr, h_fin, HID, r.c.rms_eps, 1, 256);
        const hy4::TInfo& lm = r.ti("lm_head.weight");
        gguf_kern::linear_gguf_auto(lm.fmt, r.tw("lm_head.weight"), (int)lm.rows(), (int)lm.cols(),
                                    h_fin, r.logits, 1, r.g.is_xe2_packed("lm_head.weight"));
        argmax_row(r.logits, r.c.vocab, d_out_tok);
        d2h(&out_tok, d_out_tok, 4);
        wait();
        return true;
    }
};

// Auto-discover companion DFly2.1 GGUF in the same directory as trunk GGUF.
inline std::string discover_dfly21_gguf(const std::string& shard1_path) {
    const std::filesystem::path dir = std::filesystem::path(shard1_path).parent_path();
    for (const char* name : {
             "Hy4.1-flash-DFly2.1-Q8_0.gguf",
             "Hy4.1-flash-DFly2.1-BF16.gguf",
             "Hy4.1-flash-DFly2.1-q8_0.gguf",
             "Hy4.1-flash-DFly2.1-bf16.gguf",
             "dfly-Hy4.1-flash-Q8_0.gguf",
             "dfly-Hy4.1-flash-BF16.gguf",
             "dfly-Q8_0.gguf",
             "dfly-BF16.gguf",
             "dfly-q8_0.gguf",
             "dfly-bf16.gguf"}) {
        const std::filesystem::path p = dir / name;
        if (std::filesystem::exists(p)) return p.string();
    }
    return {};
}

// F13 + I6: Pure draft-mode resolver (unit-testable!):
//   * Explicit `--draft off` / `--draft none` NEVER auto-discovers a sibling DFly2.1 file and ignores `--draft-model`.
//   * `--draft auto` NEVER reserves/enables dead `sy_mtp42` (`want_mtp` is always false, I6).
struct DraftResolution {
    bool draft_off = false;
    bool want_dfly = false;
    bool want_mtp = false;
    bool auto_discovered = false;
    std::string resolved_dfly21;
    std::string error;
};

inline DraftResolution resolve_draft_selection(const std::string& draft_flag,
                                               const std::string& draft_model_arg,
                                               const std::string& model_path,
                                               bool is_gguf,
                                               bool has_strata_dfly2,
                                               int chunk) {
    DraftResolution res;
    std::string d = draft_flag.empty() ? "auto" : draft_flag;
    if (d == "none") d = "off";
    else if (d == "dfly" || d == "dfly2.1") d = "dfly21";

    if (d == "off") {
        res.draft_off = true;
        return res;
    }
    if (d == "mtp") {
        // I6: Built-in blk.42 MTP is not wired into decode and previously wasted ~500 MiB VRAM doing nothing.
        res.error = "--draft mtp: blk.42 MTP drafting is disabled on SYCL (use --draft dfly21 or --draft off)";
        return res;
    }
    if (d != "auto" && d != "dfly2" && d != "dfly21") {
        res.error = "--draft " + d + ": expected off, none, dfly, dfly2, dfly21, dfly2.1, or auto";
        return res;
    }
    res.resolved_dfly21 = draft_model_arg;
    if (is_gguf && res.resolved_dfly21.empty()) {
        res.resolved_dfly21 = discover_dfly21_gguf(model_path);
        res.auto_discovered = !res.resolved_dfly21.empty();
    }
    const bool has_dfly21 = is_gguf && !res.resolved_dfly21.empty();
    if ((d == "dfly2" && !has_strata_dfly2 && !has_dfly21) || (d == "dfly21" && !has_dfly21)) {
        res.error = "--draft " + d + ": drafter weights not found (pass --draft-model Hy4.1-flash-DFly2.1-Q8_0.gguf)";
        return res;
    }
    if ((d == "dfly2" || d == "dfly21") && chunk < 8) {
        res.error = "--draft " + d + " needs --chunk >= 8";
        return res;
    }
    res.want_dfly = (has_dfly21 || has_strata_dfly2) && chunk >= 8;
    res.want_mtp = false;  // I6: never reserve dead blk.42 MTP VRAM
    return res;
}

}  // namespace hy4s
