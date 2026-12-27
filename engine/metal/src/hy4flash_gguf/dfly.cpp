// engine/metal/src/hy4flash_gguf/dfly.cpp - Official Hy4.1 DFly2.1 external drafter on Apple Silicon Metal.
#include "dfly.h"

#include "dispatch.h"
#include "gguf_lite.h"
#include "own_quant.h"
#include "resident_uma_v2.h"
#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <functional>
#include <map>
#include <random>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace strata::hy4_flash {
namespace {

struct NormArgs {
    uint32_t n, x_stride, y_stride;
    float eps;
};
struct RopeArgs {
    uint32_t n_rot, n_head, head_dim, off, x_stride, y_stride;
    float theta_scale;
    uint32_t pos_stride;
    uint32_t mlen1, mlen2;
};
struct GluArgs {
    uint32_t n, g_stride, u_stride, y_stride;
    float limit;
};
struct KvFinishArgs {
    uint32_t n, n_rot, row, kvn_stride;
    float eps, theta_scale;
    uint32_t pos_stride;
    uint32_t mlen1, mlen2;
    uint32_t kv_ring;
    uint32_t p0;
};
struct ElemArgs {
    uint32_t n, a_stride, b_stride, y_stride;
};
struct ArgmaxArgs {
    uint32_t n, stride;
};
struct DflyFuseArgs {
    uint32_t n_embd, n_tok;
};
struct DflyAttnArgs {
    uint32_t n_head, d_qk, d_v, kv_stride, q_stride, o_stride, anchor_pos, n_tok, causal;
    float kq_scale;
};
struct DflyV2SplitArgs {
    uint32_t n_head, d_qk, d_v, kv_stride, q_stride, o_stride, anchor_pos, n_tok, causal;
    float kq_scale;
    uint32_t n_split;
};
struct DflyAxpyArgs {
    uint32_t n, slot;
};
struct DflyConfArgs {
    uint32_t n_embd, lc_rank, slot;
};
struct DflyGatherArgs {
    uint32_t n_embd, row_bytes, vocab, slot;
};
struct DflyTopnArgs {
    uint32_t vocab, n_cand, k_slots;
};
struct DflyLcCandArgs {
    uint32_t n_cand, lc_rank, row_bytes, out_type, slot;
};
struct DflyCandArgmaxArgs {
    uint32_t n_cand;
};

int dfly_rv_setting() {
    static const int rv = [] {
        if (const char* e = std::getenv("HY4_FLASH_DFLY_RV"); e != nullptr && *e != '\0')
            return std::max(0, std::atoi(e));
        return 512;   // default-ON radix top-512 candidate gather (-70% draft latency)
    }();
    return rv;
}

enum LayerSlot {
    L_ATTN_NORM, L_Q_A, L_Q_A_NORM, L_Q_B, L_KV_A, L_KV_NORM, L_K_B, L_V_B, L_SINKS, L_GATE, L_WO, L_POST_NORM,
    L_FFN_NORM, L_FFN_GATE, L_FFN_UP, L_FFN_DOWN, L_COUNT
};
const char* kLayerSuffix[L_COUNT] = {
    "attn_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight",
    "attn_kv_a_norm.weight", "attn_k_b.weight", "attn_v_b.weight", "attn_sinks.weight", "attn_gate.weight",
    "attn_output.weight", "post_attention_norm.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight",
    "ffn_down.weight",
};

enum GlobalSlot {
    G_OUT_NORM, G_F_ENORM, G_F_HNORM, G_F_EH, G_F_GATE, G_F_GATE1, G_F_GATE2,
    G_LC_HNORM, G_LC_ENORM, G_LC_GATE, G_LC_UP, G_LC_DOWN, G_LC_OUT, G_LC_SCALE,
    G_CONF_W, G_CONF_B, G_COUNT
};
const char* kGlobalName[G_COUNT] = {
    "output_norm.weight", "dfly_fusion_enorm.weight", "dfly_fusion_hnorm.weight", "dfly_fusion_eh.weight",
    "dfly_fusion_gate.weight", "dfly_fusion_gate1.weight", "dfly_fusion_gate2.weight",
    "dfly_logit_correction_hnorm.weight", "dfly_logit_correction_enorm.weight", "dfly_logit_correction_gate.weight",
    "dfly_logit_correction_up.weight", "dfly_logit_correction_down.weight", "dfly_logit_correction_out.weight",
    "dfly_logit_correction_slot_scale.weight", "dfly_confidence.weight", "dfly_confidence.bias",
};
// Compact DFly2.1 v2 naming (dfly-Q8_0.gguf / dfly-BF16.gguf): dfly_correction_* + dfly_correction_scale.weight.
const char* kGlobalNameCompact[G_COUNT] = {
    "output_norm.weight", "dfly_fusion_enorm.weight", "dfly_fusion_hnorm.weight", "dfly_fusion_eh.weight",
    "dfly_fusion_gate.weight", "dfly_fusion_gate1.weight", "dfly_fusion_gate2.weight",
    "dfly_correction_hnorm.weight", "dfly_correction_enorm.weight", "dfly_correction_gate.weight",
    "dfly_correction_up.weight", "dfly_correction_down.weight", "dfly_correction_out.weight",
    "dfly_correction_scale.weight", "dfly_confidence.weight", "dfly_confidence.bias",
};

bool is_layer_1d_f32(int s) {
    return s == L_ATTN_NORM || s == L_Q_A_NORM || s == L_KV_NORM || s == L_SINKS || s == L_POST_NORM ||
           s == L_FFN_NORM;
}

bool is_global_1d_f32(int g) {
    return g == G_OUT_NORM || g == G_F_ENORM || g == G_F_HNORM || g == G_F_GATE || g == G_F_GATE1 || g == G_F_GATE2 ||
           g == G_LC_HNORM || g == G_LC_ENORM || g == G_LC_SCALE || g == G_CONF_W || g == G_CONF_B;
}

std::string parse_dfly21_header(const gguf::File& gf, const std::string& gguf_path, DflyHeaderInfo& info,
                                const char* const*& gnames_out, int trunk_hidden, int trunk_kv_lora,
                                int trunk_rope_dim, int trunk_qk, int trunk_v, int trunk_vocab,
                                float trunk_rope_base) {
    const auto gstr = [&](const std::string& k, const std::string& def) -> std::string {
        auto it = gf.meta_str.find(k);
        return it == gf.meta_str.end() ? def : it->second;
    };
    const auto ghas = [&](const std::string& k) -> bool { return gf.meta_num.find(k) != gf.meta_num.end(); };
    const auto gnum = [&](const std::string& k, double def) -> double {
        auto it = gf.meta_num.find(k);
        return it == gf.meta_num.end() ? def : it->second;
    };

    const std::string arch = gstr("general.architecture", "");
    if (arch != "hy_v4_next_dfly")
        return "unexpected DFly2.1 architecture '" + arch + "' (expected hy_v4_next_dfly)";

    const std::string A = "hy_v4_next_dfly.";
    info = DflyHeaderInfo{};
    info.schema_version = (int) std::llround(gnum(A + "schema_version", 0.0));
    if (info.schema_version != 2)
        return "DFly2.1 requires schema_version=2, got " + std::to_string(info.schema_version);

    info.compact_v2 = gf.find("dfly_correction_out.weight") != nullptr &&
                      gf.find("dfly_logit_correction_out.weight") == nullptr;
    const char* const* gnames = info.compact_v2 ? kGlobalNameCompact : kGlobalName;
    gnames_out = gnames;

    auto shape_dim = [&](const std::string& name, size_t idx, int def) -> int {
        const gguf::Tensor* t = gf.find(name);
        return (t != nullptr && idx < t->shape.size() && t->shape[idx] > 0) ? (int) t->shape[idx] : def;
    };

    info.block_size = (int) std::llround(gnum(A + "block_size", 8.0));
    info.n_layers = (int) std::llround(gnum(A + "block_count", 5.0));
    const int def_embd = shape_dim("output_norm.weight", 0, trunk_hidden > 0 ? trunk_hidden : 3072);
    info.n_embd = (int) std::llround(gnum(A + "embedding_length", (double) def_embd));
    const int def_ff = shape_dim("blk.0.ffn_gate.weight", 1, 9216);
    info.n_ff = (int) std::llround(gnum(A + "feed_forward_length", (double) def_ff));
    const int def_head = shape_dim("blk.0.attn_sinks.weight", 0, 32);
    info.n_head = (int) std::llround(gnum(A + "attention.head_count", (double) def_head));
    const int def_q_lora = shape_dim("blk.0.attn_q_a.weight", 1, 1024);
    info.q_lora = (int) std::llround(gnum(A + "attention.q_lora_rank", (double) def_q_lora));
    const int def_kv_lora = shape_dim("blk.0.attn_kv_a_norm.weight", 0, trunk_kv_lora > 0 ? trunk_kv_lora : 512);
    info.kv_lora = (int) std::llround(gnum(A + "attention.kv_lora_rank", (double) def_kv_lora));
    info.rope_dim = (int) std::llround(gnum(A + "rope.dimension_count",
                                            (double) (trunk_rope_dim > 0 ? trunk_rope_dim : 64)));
    const int def_kv_w = shape_dim("blk.0.attn_kv_a_mqa.weight", 1, info.kv_lora + info.rope_dim);
    info.kv_w = (int) std::llround(gnum(A + "attention.key_length", (double) def_kv_w));
    const int def_nope = shape_dim("blk.0.attn_k_b.weight", 0, (trunk_qk > 0 ? trunk_qk : 256) - info.rope_dim);
    info.qk = (int) std::llround(gnum(A + "attention.key_length_mla", (double) (def_nope + info.rope_dim)));
    const int def_v = shape_dim("blk.0.attn_v_b.weight", 1, trunk_v > 0 ? trunk_v : 256);
    info.v_head = (int) std::llround(gnum(A + "attention.value_length_mla", (double) def_v));
    info.eps = (float) gnum(A + "attention.layer_norm_rms_epsilon", 1e-5);
    info.rope_base = (float) gnum(A + "rope.freq_base", (double) trunk_rope_base);
    info.mask_id = (int) std::llround(gnum("tokenizer.ggml.mask_token_id", 120009.0));

    // Shape-inferable logit-correction & confidence metadata (may be omitted in compact GSQ-RCO DFly2.1 GGUFs).
    const int def_lc_inter = shape_dim(gnames[G_LC_GATE], 1, 3072);
    const int def_lc_rank = shape_dim(gnames[G_LC_DOWN], 1, shape_dim(gnames[G_LC_OUT], 0, 128));
    const int def_lc_slots = shape_dim(gnames[G_LC_SCALE], 0, 7);
    info.lc_inter = (int) std::llround(gnum(A + "logit_correction_length", (double) def_lc_inter));
    info.lc_rank = (int) std::llround(gnum(A + "logit_correction_rank", (double) def_lc_rank));
    info.lc_slots = (int) std::llround(gnum(A + "logit_correction_num_slots", (double) def_lc_slots));
    const bool infer_has_lc = gf.find(gnames[G_LC_OUT]) != nullptr && info.lc_rank > 0;
    info.has_lc = ghas(A + "has_logit_correction") ? (gnum(A + "has_logit_correction", 1.0) != 0.0) : infer_has_lc;
    const int conf_w_dim = shape_dim(gnames[G_CONF_W], 0, info.n_embd + info.lc_rank);
    const bool infer_conf_lc = (conf_w_dim == info.n_embd + info.lc_rank);
    info.conf_with_lc = ghas(A + "confidence_head_with_lc") ? (gnum(A + "confidence_head_with_lc", 1.0) != 0.0)
                                                            : infer_conf_lc;
    info.causal = gnum(A + "attention.causal", 1.0) != 0.0;
    info.sample_from_anchor = ghas(A + "sample_from_anchor") ? (gnum(A + "sample_from_anchor", 1.0) != 0.0) : true;
    info.vocab = trunk_vocab > 0 ? trunk_vocab : shape_dim(gnames[G_LC_OUT], 1, 120832);
    info.max_drafts = std::min({Dfly21::kMaxK, std::max(1, info.block_size - 1), std::max(1, info.lc_slots)});

    if (info.n_layers != 5) return "DFly2.1 expected 5 layers, got " + std::to_string(info.n_layers);
    if (!info.has_lc || info.lc_rank <= 0 || info.lc_slots <= 0)
        return "DFly2.1 schema_version=2 requires rank-based logit correction";

    try {
        const strata::GgufFile full_gf(gguf_path);
        const strata::MetaValue* kv_layers = full_gf.get(A + "target_kv_layers");
        if (kv_layers != nullptr) {
            const bool int_elem = kv_layers->elem == strata::MetaType::U32 ||
                                  kv_layers->elem == strata::MetaType::I32 ||
                                  kv_layers->elem == strata::MetaType::U64 ||
                                  kv_layers->elem == strata::MetaType::I64;
            if (kv_layers->type != strata::MetaType::ARRAY || !int_elem || kv_layers->items.size() != 5)
                return "DFly2.1 invalid target_kv_layers array (expected 5 integer entries)";
            const bool is_signed = kv_layers->elem == strata::MetaType::I32 || kv_layers->elem == strata::MetaType::I64;
            for (int i = 0; i < 5; ++i) {
                const uint64_t raw = kv_layers->items[(size_t) i].u;
                if (is_signed && static_cast<int64_t>(raw) < 0)
                    return "DFly2.1 negative entry in target_kv_layers";
                info.target_layers[i] = (int) raw;
            }
        }
    } catch (const std::exception& e) {
        return std::string("DFly2.1 failed reading metadata: ") + e.what();
    }

    if (const gguf::Tensor* qa = gf.find("blk.0.attn_q_a.weight")) info.matrix_type = qa->type;
    return {};
}

struct WRef {
    size_t off = 0;
    int type = 0;
    uint32_t d0 = 0, d1 = 0, d2 = 0;
};

bool pread_all(int fd, uint8_t* dst, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, len - done, (off_t) (off + done));
        if (r <= 0) return false;
        done += (size_t) r;
    }
    return true;
}

float dfly_conf_thresh() {
    static const float v = [] {
        if (const char* e = std::getenv("STRATA_DFLY_CONF_THRESH"); e != nullptr && *e != '\0')
            return (float) std::atof(e);
        return 0.0f;
    }();
    return v;
}

bool dfly_adaptive_on() {
    static const bool on = [] {
        if (const char* e = std::getenv("STRATA_DFLY_NO_ADAPTIVE"); e != nullptr && *e != '\0' && std::atoi(e) != 0)
            return false;
        return true;
    }();
    return on;
}

}  // namespace

struct Dfly21::Impl {
    Model* m = nullptr;
    mtl::Context* cx = nullptr;
    int lib = -1;
    std::string path;

    // geometry
    int n_layers = 5;
    int block_size = 8;
    int max_drafts = 7;
    int n_embd = 3072;
    int n_ff = 9216;
    int n_head = 32;
    int q_lora = 1024;
    int kv_lora = 512;
    int rope_dim = 64;
    int kv_w = 576;
    int qk = 256;
    int nope = 192;
    int v_head = 256;
    int vocab = 120832;
    int mask_id = 120009;
    int lc_inter = 3072;
    int lc_rank = 128;
    int lc_slots = 7;
    bool causal = true;
    bool conf_with_lc = true;
    bool sample_from_anchor = true;
    float eps = 1e-5f;
    float rope_base = 1e7f;
    float tscale = 0.0f;
    int target_layers[5] = {25, 29, 33, 37, 41};

    // resident weights buffer
    mtl::Buffer wbuf;
    WRef L[5][L_COUNT];
    WRef G[G_COUNT];
    // trunk output.weight and token_embd.weight info
    const gguf::Tensor* t_out = nullptr;
    const gguf::Tensor* t_emb = nullptr;
    bool emb_resident = false;
    size_t emb_row_bytes = 0;
    std::vector<float> mask_emb_f32;

    // pipelines
    mtl::Pipeline p_rms_w, p_rope, p_glu, p_kv_finish, p_copy, p_add, p_gate_mul, p_argmax;
    mtl::Pipeline p_fuse012, p_mla, p_mla_batched, p_mla_split, p_mla_reduce, p_axpy, p_conf_lc, p_gather_q8, p_gather_bf16;
    mtl::Pipeline p_topn, p_lc_cand, p_cand_argmax;
    std::map<std::array<uint64_t, 3>, DenseGemvF32> gv_;
    std::map<std::array<uint64_t, 6>, DenseGemvF32> gvh_;

    // scratch (B <= 8)
    mtl::Buffer x_buf, anorm, fnorm, h_prev, f_cat, f_delta, pos_b;
    mtl::Buffer q_resid, qb, Q, kvp, kvn, local_kv, attn_o, mla_o_part, mla_ml_part, kqv, gproj, gated, attn_out, badflag;
    static constexpr uint32_t kMlaSplit = 8;
    bool use_v2_mla = false;
    mtl::Buffer ffg, ffu, ffa, ffo, hs;
    mtl::Buffer base_logits, lc_cat, lc_g, lc_u, lc_a, lc_vec, lc_logits, final_logits;
    mtl::Buffer cand_ids, cand_base, cand_scores;
    mtl::Buffer prev_emb, out_ids, out_conf;
    int rv = 0;
    uint32_t lc_out_row_bytes = 0;

    const DenseGemvF32& gv(int type, uint32_t n_in, uint32_t n_out) {
        const std::array<uint64_t, 3> k{(uint64_t) type, n_in, n_out};
        auto it = gv_.find(k);
        if (it == gv_.end())
            it = gv_.emplace(k, DenseGemvF32(*cx, lib, type, n_in, n_out, (uint32_t) hy4q::row_bytes(type, n_in)))
                     .first;
        return it->second;
    }
    const DenseGemvF32& gvh(int type, uint32_t n_in, uint32_t n_out, GemvHeads h) {
        const std::array<uint64_t, 6> k{(uint64_t) type, n_in, n_out, h.w, h.x, h.y};
        auto it = gvh_.find(k);
        if (it == gvh_.end())
            it = gvh_.emplace(k, DenseGemvF32(*cx, lib, type, n_in, n_out, (uint32_t) hy4q::row_bytes(type, n_in), h))
                     .first;
        return it->second;
    }

    void rms(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, size_t x_off, uint32_t x_stride, size_t w_off,
             const mtl::Buffer& y, size_t y_off, uint32_t y_stride, uint32_t n, int rows) {
        NormArgs a{n, x_stride, y_stride, eps};
        mtl::Dispatch d;
        d.p = &p_rms_w;
        d.args = {mtl::Arg::B(x, x_off), mtl::Arg::B(wbuf, w_off), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
        d.grid[0] = (uint32_t) rows;
        d.tg[0] = 256;
        mtl::require_fit(d, "hy4_flash_rmsnorm (dfly)");
        ds.push_back(d);
    }

    void elem(std::vector<mtl::Dispatch>& ds, const mtl::Pipeline& p, std::vector<mtl::Arg> args, uint32_t n,
              int rows, const char* where) {
        mtl::Dispatch d;
        d.p = &p;
        d.args = std::move(args);
        d.tg[0] = 256;
        d.grid[0] = (n + 255) / 256;
        d.grid[1] = (uint32_t) rows;
        mtl::require_fit(d, where);
        ds.push_back(d);
    }

    bool read_emb_row(int32_t tok, float* dst) const {
        if (tok < 0 || tok >= vocab) return false;
        std::vector<uint8_t> raw(emb_row_bytes);
        if (!m->tensor_bytes("token_embd.weight", (uint64_t) tok * emb_row_bytes, emb_row_bytes, raw.data()))
            return false;
        hy4q::dequant_row(t_emb->type, raw.data(), dst, (size_t) n_embd);
        return true;
    }
};

Dfly21::~Dfly21() { delete im_; }

std::string inspect_dfly21_header(const std::string& gguf_path, DflyHeaderInfo& out, int trunk_hidden,
                                  int trunk_kv_lora, int trunk_rope_dim, int trunk_qk, int trunk_v, int trunk_vocab,
                                  float trunk_rope_base) {
    gguf::File gf;
    std::string gerr;
    if (!gf.open(gguf_path, gerr)) return "cannot open DFly2.1 GGUF: " + gerr;
    const char* const* gnames = nullptr;
    if (const std::string perr = parse_dfly21_header(gf, gguf_path, out, gnames, trunk_hidden, trunk_kv_lora,
                                                     trunk_rope_dim, trunk_qk, trunk_v, trunk_vocab, trunk_rope_base);
        !perr.empty())
        return perr;
    auto check_t = [&](const std::string& name, bool must_f32) -> std::string {
        const gguf::Tensor* t = gf.find(name);
        if (t == nullptr) return "DFly2.1 missing tensor " + name;
        if (must_f32) {
            if (t->type != hy4q::F32)
                return "DFly2.1 tensor " + name + " has type " + std::to_string(t->type) + ", expected F32";
        } else if (t->type != hy4q::F32 && t->type != hy4q::Q8_0 && t->type != hy4q::BF16) {
            return "DFly2.1 unsupported tensor type " + std::to_string(t->type) + " on " + name;
        }
        return {};
    };
    for (int l = 0; l < 5; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (int s = 0; s < L_COUNT; ++s)
            if (const std::string e = check_t(p + kLayerSuffix[s], is_layer_1d_f32(s)); !e.empty()) return e;
    }
    for (int g = 0; g < G_COUNT; ++g)
        if (const std::string e = check_t(gnames[g], is_global_1d_f32(g)); !e.empty()) return e;
    return {};
}

std::string Dfly21::open(Model& m, Forward& fw, mtl::Context& cx, const std::string& gguf_path) {
    if (im_ != nullptr) return "DFly2.1 already open";
    gguf::File gf;
    std::string gerr;
    if (!gf.open(gguf_path, gerr)) return "cannot open DFly2.1 GGUF: " + gerr;

    DflyHeaderInfo info;
    const char* const* gnames = nullptr;
    if (const std::string perr = parse_dfly21_header(gf, gguf_path, info, gnames, m.geo.hidden_dim, m.geo.kv_lora_rank,
                                                     m.geo.rope_dim, m.geo.qk_head_dim, m.geo.v_head_dim,
                                                     m.geo.vocab_size, m.geo.rope_theta_sparse);
        !perr.empty())
        return perr;

    auto im = std::make_unique<Impl>();
    im->m = &m;
    im->cx = &cx;
    im->lib = fw.library();
    im->path = gguf_path;

    im->block_size = info.block_size;
    im->max_drafts = info.max_drafts;
    im->n_layers = info.n_layers;
    im->n_embd = info.n_embd;
    im->n_ff = info.n_ff;
    im->n_head = info.n_head;
    im->q_lora = info.q_lora;
    im->kv_lora = info.kv_lora;
    im->rope_dim = info.rope_dim;
    im->kv_w = info.kv_w;
    im->qk = info.qk;
    im->nope = im->qk - im->rope_dim;
    im->v_head = info.v_head;
    im->eps = info.eps;
    im->rope_base = info.rope_base;
    im->tscale = std::pow(im->rope_base, -2.0f / (float) im->rope_dim);
    im->mask_id = info.mask_id;
    im->lc_inter = info.lc_inter;
    im->lc_rank = info.lc_rank;
    im->lc_slots = info.lc_slots;
    im->causal = info.causal;
    im->conf_with_lc = info.conf_with_lc;
    im->sample_from_anchor = info.sample_from_anchor;
    im->vocab = m.geo.vocab_size;
    for (int i = 0; i < 5; ++i) im->target_layers[i] = info.target_layers[i];

    if (im->n_embd != m.geo.hidden_dim) return "DFly2.1 embedding_length does not match trunk";
    if (im->kv_w != m.geo.kv_a_width || im->kv_lora != m.geo.kv_lora_rank)
        return "DFly2.1 MLA KV dims do not match trunk";
    if (im->mask_id < 0 || im->mask_id >= im->vocab) return "DFly2.1 mask_token_id outside trunk vocab";
    for (int i = 0; i < 5; ++i)
        if (im->target_layers[i] < 0 || im->target_layers[i] >= m.geo.trunk_blocks)
            return "DFly2.1 target_kv_layers entry out of trunk range";

    // Resolve all 96 tensors and compute packed buffer size (64-byte aligned per tensor)
    struct LoadItem {
        const gguf::Tensor* t;
        WRef* dst;
        size_t bytes;
    };
    std::vector<LoadItem> items;
    size_t total_bytes = 0;
    auto add_tensor = [&](const std::string& name, WRef& dst, bool must_f32) -> std::string {
        const gguf::Tensor* t = gf.find(name);
        if (t == nullptr) return "DFly2.1 missing tensor " + name;
        if (must_f32) {
            if (t->type != hy4q::F32)
                return "DFly2.1 tensor " + name + " has type " + std::to_string(t->type) + ", expected F32";
        } else if (t->type != hy4q::F32 && t->type != hy4q::Q8_0 && t->type != hy4q::BF16) {
            return "DFly2.1 unsupported tensor type " + std::to_string(t->type) + " on " + name;
        }
        const size_t n0 = t->shape.size() > 0 ? (size_t) t->shape[0] : 1;
        size_t rows = 1;
        for (size_t i = 1; i < t->shape.size(); ++i) rows *= (size_t) t->shape[i];
        const size_t nb = hy4q::try_row_bytes(t->type, n0) * rows;
        if (nb == 0) return "DFly2.1 invalid geometry on " + name;
        total_bytes = (total_bytes + 63u) & ~(size_t) 63u;
        dst.off = total_bytes;
        dst.type = t->type;
        dst.d0 = (uint32_t) (t->shape.size() > 0 ? t->shape[0] : 1);
        dst.d1 = (uint32_t) (t->shape.size() > 1 ? t->shape[1] : 1);
        dst.d2 = (uint32_t) (t->shape.size() > 2 ? t->shape[2] : 1);
        items.push_back({t, &dst, nb});
        total_bytes += nb;
        return {};
    };
    for (int l = 0; l < 5; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (int s = 0; s < L_COUNT; ++s)
            if (const std::string e = add_tensor(p + kLayerSuffix[s], im->L[l][s], is_layer_1d_f32(s)); !e.empty())
                return e;
    }
    for (int g = 0; g < G_COUNT; ++g)
        if (const std::string e = add_tensor(gnames[g], im->G[g], is_global_1d_f32(g)); !e.empty()) return e;
    if ((int) im->G[G_LC_OUT].d1 != im->vocab)
        return "DFly2.1 logit-correction out_proj vocab does not match trunk";
    const uint32_t want_conf = (uint32_t) (im->n_embd + (im->conf_with_lc ? im->lc_rank : 0));
    if (im->G[G_CONF_W].d0 != want_conf)
        return "DFly2.1 confidence head width mismatch";

    im->t_out = m.find("output.weight");
    im->t_emb = m.find("token_embd.weight");
    if (im->t_out == nullptr || im->t_emb == nullptr)
        return "DFly2.1 requires trunk output.weight and token_embd.weight";
    im->emb_row_bytes = hy4q::row_bytes(im->t_emb->type, (size_t) im->n_embd);
    im->emb_resident = (m.on_file.find("token_embd.weight") == m.on_file.end()) &&
                       (im->t_emb->type == hy4q::Q8_0 || im->t_emb->type == hy4q::BF16);

    // Load DFly2.1 weights with F_NOCACHE preads into one resident shared Metal buffer
    im->wbuf = cx.alloc(std::max<size_t>(total_bytes, 64));
    const int fd = ::open(gguf_path.c_str(), O_RDONLY);
    if (fd < 0) return "DFly2.1 cannot open " + gguf_path;
#ifdef F_NOCACHE
    ::fcntl(fd, F_NOCACHE, 1);
#endif
    uint8_t* base = (uint8_t*) im->wbuf.ptr;
    for (const LoadItem& it : items) {
        // gguf::Tensor::offset is already absolute from the start of the GGUF file (gguf_lite.h).
        if (!pread_all(fd, base + it.dst->off, it.bytes, it.t->offset)) {
            ::close(fd);
            return "DFly2.1 read failed on " + it.t->name;
        }
    }
    ::close(fd);

    // Pre-decode the static mask embedding row once
    im->mask_emb_f32.resize((size_t) im->n_embd);
    if (!im->read_emb_row(im->mask_id, im->mask_emb_f32.data()))
        return "DFly2.1 failed to read mask token embedding " + std::to_string(im->mask_id);

    // Pipelines (reusing the compiled hy4-flash library)
    im->p_rms_w = cx.pipeline(im->lib, "hy4_flash_rmsnorm", mtl::Constants().b(40, true));
    im->p_rope = cx.pipeline(im->lib, "hy4_flash_rope_norm");
    im->p_glu = cx.pipeline(im->lib, "hy4_flash_swiglu_clamp");
    im->p_kv_finish = cx.pipeline(im->lib, "hy4_flash_kv_finish");
    im->p_copy = cx.pipeline(im->lib, "hy4_flash_copy_f32");
    im->p_add = cx.pipeline(im->lib, "hy4_flash_add_f32");
    im->p_gate_mul = cx.pipeline(im->lib, "hy4_flash_gate_mul");
    im->p_argmax = cx.pipeline(im->lib, "hy4_flash_argmax");
    im->p_fuse012 = cx.pipeline(im->lib, "hy4_flash_dfly_fuse012");
    im->p_mla = cx.pipeline(im->lib, "hy4_flash_dfly_mla");
    const bool v2_mla_shape = (im->kv_w == 576 && im->kv_lora == 512 && im->n_head <= 64);
    const char* v2_mla_env = std::getenv("HY4_FLASH_V2_DFLY_MLA");
    im->use_v2_mla = v2_mla_shape && !(v2_mla_env != nullptr && *v2_mla_env != '\0' && std::atoi(v2_mla_env) == 0);
    if (im->use_v2_mla) {
        im->p_mla_batched = cx.pipeline(im->lib, "hy4_v2_dfly_mla_batched");
        im->p_mla_split = cx.pipeline(im->lib, "hy4_v2_dfly_mla_split");
        im->p_mla_reduce = cx.pipeline(im->lib, "hy4_v2_dfly_mla_reduce");
    }
    im->p_axpy = cx.pipeline(im->lib, "hy4_flash_dfly_axpy");
    im->p_conf_lc = cx.pipeline(im->lib, "hy4_flash_dfly_conf_lc");
    im->p_gather_q8 = cx.pipeline(im->lib, "hy4_flash_dfly_gather_q8");
    im->p_gather_bf16 = cx.pipeline(im->lib, "hy4_flash_dfly_gather_bf16");
    im->p_topn = cx.pipeline(im->lib, "hy4_flash_dfly_topn");
    im->p_lc_cand = cx.pipeline(im->lib, "hy4_flash_dfly_lc_cand_score");
    im->p_cand_argmax = cx.pipeline(im->lib, "hy4_flash_dfly_cand_argmax");

    const int lc_out_t = im->G[G_LC_OUT].type;
    const bool cand_type_ok =
        lc_out_t == hy4q::Q8_0 || lc_out_t == hy4q::BF16 || lc_out_t == hy4q::F16 || lc_out_t == hy4q::F32;
    const int req_rv = dfly_rv_setting();
    im->rv = (req_rv > 0 && cand_type_ok && im->lc_rank <= 512 &&
              (lc_out_t != hy4q::Q8_0 || (im->lc_rank % 32) == 0))
                 ? req_rv
                 : 0;
    im->lc_out_row_bytes = (uint32_t) hy4q::row_bytes(lc_out_t, (size_t) im->lc_rank);

    // Scratch buffers (tiny: B = 8)
    const size_t B = (size_t) (kMaxK + 1);
    auto f32 = [&](size_t n) { return cx.alloc(4 * n); };
    im->x_buf = f32(B * (size_t) im->n_embd);
    im->anorm = f32(B * (size_t) im->n_embd);
    im->fnorm = f32(B * (size_t) im->n_embd);
    im->h_prev = f32((size_t) im->n_embd);
    im->f_cat = f32(2ull * (size_t) im->n_embd);
    im->f_delta = f32((size_t) im->n_embd);
    im->pos_b = cx.alloc(4 * B);
    im->q_resid = f32(B * (size_t) im->q_lora);
    im->qb = f32(B * (size_t) im->n_head * (size_t) im->qk);
    im->Q = f32(B * (size_t) im->n_head * (size_t) im->kv_w);
    im->kvp = f32(B * (size_t) im->kv_w);
    im->kvn = f32(B * (size_t) im->kv_lora);
    im->local_kv = cx.alloc(2 * B * (size_t) im->kv_w);
    im->attn_o = f32(B * (size_t) im->n_head * (size_t) im->kv_lora);
    if (im->use_v2_mla) {
        im->mla_o_part = f32((size_t) im->n_head * Impl::kMlaSplit * 8ull * (size_t) im->kv_lora);
        im->mla_ml_part = f32((size_t) im->n_head * Impl::kMlaSplit * 8ull * 2ull);
    }
    im->kqv = f32(B * (size_t) im->n_head * (size_t) im->v_head);
    im->gproj = f32(B * (size_t) im->n_head * (size_t) im->v_head);
    im->gated = f32(B * (size_t) im->n_head * (size_t) im->v_head);
    im->attn_out = f32(B * (size_t) im->n_embd);
    im->badflag = cx.alloc(16);
    std::memset(im->badflag.ptr, 0, 16);
    im->ffg = f32(B * (size_t) im->n_ff);
    im->ffu = f32(B * (size_t) im->n_ff);
    im->ffa = f32(B * (size_t) im->n_ff);
    im->ffo = f32(B * (size_t) im->n_embd);
    im->hs = f32(B * (size_t) im->n_embd);
    im->base_logits = f32((size_t) kMaxK * (size_t) im->vocab);
    im->lc_cat = f32(2ull * (size_t) im->n_embd);
    im->lc_g = f32((size_t) im->lc_inter);
    im->lc_u = f32((size_t) im->lc_inter);
    im->lc_a = f32((size_t) im->lc_inter);
    im->lc_vec = f32((size_t) im->lc_rank);
    im->lc_logits = f32(im->rv > 0 ? 4ull : (size_t) im->vocab);
    im->final_logits = f32(im->rv > 0 ? 4ull : (size_t) im->vocab);
    if (im->rv > 0) {
        im->cand_ids = cx.alloc(4ull * (size_t) kMaxK * (size_t) im->rv);
        im->cand_base = f32((size_t) kMaxK * (size_t) im->rv);
        im->cand_scores = f32((size_t) im->rv);
    }
    im->prev_emb = f32((size_t) im->n_embd);
    im->out_ids = cx.alloc(4 * (size_t) kMaxK);
    im->out_conf = f32((size_t) kMaxK);

    // Enable target sparse-selection capture on the trunk's 5 DFly layers
    fw.enable_dfly_capture(im->target_layers);
    im_ = im.release();
    return {};
}

int Dfly21::max_drafts() const { return im_ == nullptr ? 0 : im_->max_drafts; }
int Dfly21::mask_token_id() const { return im_ == nullptr ? 0 : im_->mask_id; }
int Dfly21::rv_candidates() const { return im_ == nullptr ? 0 : im_->rv; }
size_t Dfly21::weight_bytes() const { return im_ == nullptr ? 0 : im_->wbuf.bytes; }

std::string Dfly21::describe() const {
    if (im_ == nullptr) return "dfly2.1        off";
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "dfly2.1        %.1f MiB (%s, %dL, block=%d, kMax=%d, fuse012 + lc-r%d, rv=%d, embd=%s, layers=[%d,%d,%d,%d,%d])",
                  (double) im_->wbuf.bytes / (1024.0 * 1024.0), hy4q::type_name(im_->L[0][L_Q_A].type),
                  im_->n_layers, im_->block_size, im_->max_drafts, im_->lc_rank, im_->rv,
                  im_->emb_resident ? "resident" : "on-file", im_->target_layers[0],
                  im_->target_layers[1], im_->target_layers[2], im_->target_layers[3], im_->target_layers[4]);
    return buf;
}

std::string Dfly21::propose(const Forward& fw, int32_t anchor_tok, int anchor_pos, const float* anchor_hidden,
                            int sel_slot, int k, int32_t* drafts, float* conf) {
    if (im_ == nullptr) return "DFly2.1 is not open";
    Impl& im = *im_;
    if (k < 1 || k > im.max_drafts) return "DFly2.1 k out of range";
    // When sample_from_anchor is true (DFly2.1), slots 0..k-1 predict draft[0..k-1], so running
    // B = k causal slots [anchor, MASK x (k-1)] gives bit-exact hs[0..k-1] with less work.
    const int B = im.sample_from_anchor ? k : (k + 1);
    const uint32_t uB = (uint32_t) B, uE = (uint32_t) im.n_embd, uH = (uint32_t) im.n_head;
    const Forward::DflyTargetView tv = fw.dfly_target_view();
    if (tv.kv == nullptr || tv.sel == nullptr || tv.nsel == nullptr) return "DFly2.1 target view not available";

    // Prepare x = [emb(anchor), emb(MASK) x k], h_prev = anchor_hidden, pos_b = [a .. a + k]
    float* x0 = im.x_buf.as<float>();
    if (!im.read_emb_row(anchor_tok, x0))
        return "DFly2.1 failed to read anchor embedding " + std::to_string(anchor_tok);
    for (int j = 1; j < B; ++j)
        std::memcpy(x0 + (size_t) j * (size_t) im.n_embd, im.mask_emb_f32.data(), 4 * (size_t) im.n_embd);
    std::memcpy(im.h_prev.ptr, anchor_hidden, 4 * (size_t) im.n_embd);
    int32_t* pb = im.pos_b.as<int32_t>();
    for (int j = 0; j < B; ++j) pb[j] = anchor_pos + j;

    std::vector<mtl::Dispatch> ds;
    // ---- Step 1: fuse012 ([rms(emb(anchor))*enorm ; rms(h_prev)*hnorm] -> eh_proj -> gate/gate1/gate2 into slots 0..2)
    im.rms(ds, im.x_buf, 0, uE, im.G[G_F_ENORM].off, im.f_cat, 0, 2 * uE, uE, 1);
    im.rms(ds, im.h_prev, 0, uE, im.G[G_F_HNORM].off, im.f_cat, 4 * (size_t) uE, 2 * uE, uE, 1);
    im.gv(im.G[G_F_EH].type, 2 * uE, uE).append(ds, im.wbuf, im.G[G_F_EH].off, im.f_cat, 2 * uE, im.f_delta, uE, 0, 1);
    {
        DflyFuseArgs fa{uE, uB};
        mtl::Dispatch d;
        d.p = &im.p_fuse012;
        d.args = {mtl::Arg::B(im.x_buf), mtl::Arg::B(im.f_delta),
                  mtl::Arg::B(im.wbuf, im.G[G_F_GATE].off),
                  mtl::Arg::B(im.wbuf, im.G[G_F_GATE1].off),
                  mtl::Arg::B(im.wbuf, im.G[G_F_GATE2].off),
                  mtl::Arg::V(fa)};
        d.tg[0] = 256;
        d.grid[0] = (uE + 255) / 256;
        mtl::require_fit(d, "hy4_flash_dfly_fuse012");
        ds.push_back(d);
    }

    // ---- Step 2: 5 DFly2.1 layers sharing trunk KV & sparse top-2048 selections from [25, 29, 33, 37, 41]
    const float kq_scale = 1.0f / std::sqrt((float) im.qk);
    const int sslot = std::clamp(sel_slot, 0, Forward::kMaxWindow - 1);
    for (int l = 0; l < 5; ++l) {
        const WRef* lw = im.L[l];
        im.rms(ds, im.x_buf, 0, uE, lw[L_ATTN_NORM].off, im.anorm, 0, uE, uE, B);
        // Q path
        im.gv(lw[L_Q_A].type, uE, (uint32_t) im.q_lora)
            .append(ds, im.wbuf, lw[L_Q_A].off, im.anorm, uE, im.q_resid, (uint32_t) im.q_lora, 0, uB);
        im.rms(ds, im.q_resid, 0, (uint32_t) im.q_lora, lw[L_Q_A_NORM].off, im.q_resid, 0, (uint32_t) im.q_lora,
               (uint32_t) im.q_lora, B);
        im.gv(lw[L_Q_B].type, (uint32_t) im.q_lora, uH * (uint32_t) im.qk)
            .append(ds, im.wbuf, lw[L_Q_B].off, im.q_resid, (uint32_t) im.q_lora, im.qb, uH * (uint32_t) im.qk, 0, uB);
        {
            mtl::Dispatch d;
            d.p = &im.p_rope;
            RopeArgs ra{(uint32_t) im.rope_dim, uH, (uint32_t) im.qk, (uint32_t) im.nope, uH * (uint32_t) im.qk,
                        uH * (uint32_t) im.qk, im.tscale, 0u, 0u, 0u};
            d.args = {mtl::Arg::B(im.qb), mtl::Arg::B(im.qb), mtl::Arg::B(im.pos_b), mtl::Arg::V(ra)};
            d.grid[0] = (uint32_t) im.rope_dim / 2;
            d.grid[1] = uH;
            d.grid[2] = uB;
            d.tg[0] = 32;
            mtl::require_fit(d, "hy4_flash_rope_norm (dfly q)");
            ds.push_back(d);
        }
        const size_t kb_head = (size_t) im.kv_lora * hy4q::row_bytes(lw[L_K_B].type, (size_t) im.nope);
        im.gvh(lw[L_K_B].type, (uint32_t) im.nope, (uint32_t) im.kv_lora,
               GemvHeads{(uint32_t) kb_head, (uint32_t) im.qk, (uint32_t) im.kv_w})
            .append_heads(ds, im.wbuf, lw[L_K_B].off, im.qb, uH * (uint32_t) im.qk, im.Q, uH * (uint32_t) im.kv_w,
                          0, uB, uH);
        {
            ElemArgs ca{(uint32_t) im.rope_dim, (uint32_t) im.qk, 0, (uint32_t) im.kv_w};
            im.elem(ds, im.p_copy,
                    {mtl::Arg::B(im.qb, 4 * (size_t) im.nope), mtl::Arg::B(im.Q, 4 * (size_t) im.kv_lora),
                     mtl::Arg::V(ca)},
                    ca.n, B * im.n_head, "hy4_flash_copy_f32 (dfly q_pe)");
        }
        // KV path -> local_kv[0..B-1]
        im.gv(lw[L_KV_A].type, uE, (uint32_t) im.kv_w)
            .append(ds, im.wbuf, lw[L_KV_A].off, im.anorm, uE, im.kvp, (uint32_t) im.kv_w, 0, uB);
        {
            mtl::Dispatch d;
            d.p = &im.p_kv_finish;
            KvFinishArgs ka{(uint32_t) im.kv_lora, (uint32_t) im.rope_dim, (uint32_t) im.kv_w, (uint32_t) im.kv_lora,
                            im.eps, im.tscale, 0u, 0u, 0u, 0u, 0u};
            d.args = {mtl::Arg::B(im.kvp), mtl::Arg::B(im.wbuf, lw[L_KV_NORM].off), mtl::Arg::B(im.kvn),
                      mtl::Arg::B(im.local_kv), mtl::Arg::B(im.pos_b), mtl::Arg::B(im.badflag), mtl::Arg::V(ka)};
            d.grid[0] = uB;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_flash_kv_finish (dfly)");
            ds.push_back(d);
        }
        // Shared-KV causal MLA attention: v2 split-KV / batched 9.7 KiB half8x8 (4.64x faster)
        {
            const size_t sel_off = 4ull * ((size_t) l * (size_t) Forward::kMaxWindow + (size_t) sslot) *
                                   (size_t) Forward::kSelCap;
            const size_t nsel_off = 4ull * ((size_t) l * (size_t) Forward::kMaxWindow + (size_t) sslot);
            if (im.use_v2_mla && anchor_pos >= 128) {
                DflyV2SplitArgs sa{uH, (uint32_t) im.kv_w, (uint32_t) im.kv_lora, tv.kv_stride,
                                   uH * (uint32_t) im.kv_w, uH * (uint32_t) im.kv_lora,
                                   (uint32_t) std::max(0, anchor_pos), uB, im.causal ? 1u : 0u, kq_scale,
                                   Impl::kMlaSplit};
                mtl::Dispatch d0;
                d0.p = &im.p_mla_split;
                d0.args = {mtl::Arg::B(im.Q), mtl::Arg::B(*tv.kv, 2 * (size_t) tv.kv_off[l]),
                           mtl::Arg::B(im.local_kv), mtl::Arg::B(im.wbuf, lw[L_SINKS].off),
                           mtl::Arg::B(*tv.sel, sel_off), mtl::Arg::B(*tv.nsel, nsel_off),
                           mtl::Arg::B(im.mla_o_part), mtl::Arg::B(im.mla_ml_part), mtl::Arg::V(sa)};
                d0.grid[0] = uH;
                d0.grid[1] = Impl::kMlaSplit;
                d0.tg[0] = 128;
                mtl::require_fit(d0, "hy4_v2_dfly_mla_split");
                ds.push_back(d0);

                mtl::Dispatch d1;
                d1.p = &im.p_mla_reduce;
                d1.args = {mtl::Arg::B(im.mla_o_part), mtl::Arg::B(im.mla_ml_part), mtl::Arg::B(im.attn_o),
                           mtl::Arg::V(sa)};
                d1.grid[0] = uH;
                d1.grid[1] = uB;
                d1.tg[0] = 256;
                mtl::require_fit(d1, "hy4_v2_dfly_mla_reduce");
                ds.push_back(d1);
                st_.mla_batched_hits++;
            } else if (im.use_v2_mla) {
                DflyAttnArgs aa{uH, (uint32_t) im.kv_w, (uint32_t) im.kv_lora, tv.kv_stride, uH * (uint32_t) im.kv_w,
                                uH * (uint32_t) im.kv_lora, (uint32_t) std::max(0, anchor_pos), uB,
                                im.causal ? 1u : 0u, kq_scale};
                mtl::Dispatch d;
                d.p = &im.p_mla_batched;
                d.args = {mtl::Arg::B(im.Q), mtl::Arg::B(*tv.kv, 2 * (size_t) tv.kv_off[l]),
                          mtl::Arg::B(im.local_kv), mtl::Arg::B(im.wbuf, lw[L_SINKS].off),
                          mtl::Arg::B(*tv.sel, sel_off), mtl::Arg::B(*tv.nsel, nsel_off),
                          mtl::Arg::B(im.attn_o), mtl::Arg::V(aa)};
                d.grid[0] = uH;
                d.grid[1] = 1;
                d.tg[0] = 128;
                mtl::require_fit(d, "hy4_v2_dfly_mla_batched");
                ds.push_back(d);
                st_.mla_batched_hits++;
            } else {
                DflyAttnArgs aa{uH, (uint32_t) im.kv_w, (uint32_t) im.kv_lora, tv.kv_stride, uH * (uint32_t) im.kv_w,
                                uH * (uint32_t) im.kv_lora, (uint32_t) std::max(0, anchor_pos), uB,
                                im.causal ? 1u : 0u, kq_scale};
                mtl::Dispatch d;
                d.p = &im.p_mla;
                d.args = {mtl::Arg::B(im.Q), mtl::Arg::B(*tv.kv, 2 * (size_t) tv.kv_off[l]),
                          mtl::Arg::B(im.local_kv), mtl::Arg::B(im.wbuf, lw[L_SINKS].off),
                          mtl::Arg::B(*tv.sel, sel_off), mtl::Arg::B(*tv.nsel, nsel_off),
                          mtl::Arg::B(im.attn_o), mtl::Arg::V(aa)};
                d.grid[0] = uH;
                d.grid[1] = uB;
                d.tg[0] = 256;
                mtl::require_fit(d, "hy4_flash_dfly_mla");
                ds.push_back(d);
            }
        }
        // V_B, attn_gate, attn_output, post_attention_norm, residual add
        const size_t vb_head = (size_t) im.v_head * hy4q::row_bytes(lw[L_V_B].type, (size_t) im.kv_lora);
        im.gvh(lw[L_V_B].type, (uint32_t) im.kv_lora, (uint32_t) im.v_head,
               GemvHeads{(uint32_t) vb_head, (uint32_t) im.kv_lora, (uint32_t) im.v_head})
            .append_heads(ds, im.wbuf, lw[L_V_B].off, im.attn_o, uH * (uint32_t) im.kv_lora, im.kqv,
                          uH * (uint32_t) im.v_head, 0, uB, uH);
        im.gv(lw[L_GATE].type, uE, uH * (uint32_t) im.v_head)
            .append(ds, im.wbuf, lw[L_GATE].off, im.anorm, uE, im.gproj, uH * (uint32_t) im.v_head, 0, uB);
        {
            const uint32_t n = uH * (uint32_t) im.v_head;
            ElemArgs ga{n, n, n, n};
            im.elem(ds, im.p_gate_mul,
                    {mtl::Arg::B(im.kqv), mtl::Arg::B(im.gproj), mtl::Arg::B(im.gated), mtl::Arg::V(ga)}, n, B,
                    "hy4_flash_gate_mul (dfly)");
        }
        im.gv(lw[L_WO].type, uH * (uint32_t) im.v_head, uE)
            .append(ds, im.wbuf, lw[L_WO].off, im.gated, uH * (uint32_t) im.v_head, im.attn_out, uE, 0, uB);
        im.rms(ds, im.attn_out, 0, uE, lw[L_POST_NORM].off, im.attn_out, 0, uE, uE, B);
        {
            ElemArgs ea{uE, uE, uE, uE};
            im.elem(ds, im.p_add, {mtl::Arg::B(im.x_buf), mtl::Arg::B(im.attn_out), mtl::Arg::B(im.x_buf), mtl::Arg::V(ea)},
                    uE, B, "hy4_flash_add_f32 (dfly attn)");
        }
        // Dense FFN (9216, no clamp, no post-FFN norm)
        im.rms(ds, im.x_buf, 0, uE, lw[L_FFN_NORM].off, im.fnorm, 0, uE, uE, B);
        im.gv(lw[L_FFN_GATE].type, uE, (uint32_t) im.n_ff)
            .append(ds, im.wbuf, lw[L_FFN_GATE].off, im.fnorm, uE, im.ffg, (uint32_t) im.n_ff, 0, uB);
        im.gv(lw[L_FFN_UP].type, uE, (uint32_t) im.n_ff)
            .append(ds, im.wbuf, lw[L_FFN_UP].off, im.fnorm, uE, im.ffu, (uint32_t) im.n_ff, 0, uB);
        {
            GluArgs ga{(uint32_t) im.n_ff, (uint32_t) im.n_ff, (uint32_t) im.n_ff, (uint32_t) im.n_ff, INFINITY};
            im.elem(ds, im.p_glu, {mtl::Arg::B(im.ffg), mtl::Arg::B(im.ffu), mtl::Arg::B(im.ffa), mtl::Arg::V(ga)},
                    (uint32_t) im.n_ff, B, "hy4_flash_swiglu_clamp (dfly ffn)");
        }
        im.gv(lw[L_FFN_DOWN].type, (uint32_t) im.n_ff, uE)
            .append(ds, im.wbuf, lw[L_FFN_DOWN].off, im.ffa, (uint32_t) im.n_ff, im.ffo, uE, 0, uB);
        {
            ElemArgs ea{uE, uE, uE, uE};
            im.elem(ds, im.p_add, {mtl::Arg::B(im.x_buf), mtl::Arg::B(im.ffo), mtl::Arg::B(im.x_buf), mtl::Arg::V(ea)},
                    uE, B, "hy4_flash_add_f32 (dfly ffn)");
        }
    }

    // ---- Step 3: Final norm + batched base_logits for slots 0..k-1 (sample_from_anchor) or 1..k (DFly2.0)
    im.rms(ds, im.x_buf, 0, uE, im.G[G_OUT_NORM].off, im.hs, 0, uE, uE, B);
    const size_t h_base_elems = im.sample_from_anchor ? 0 : (size_t) uE;
    im.gv(im.t_out->type, uE, (uint32_t) im.vocab)
        .append(ds, im.m->dense, im.t_out->offset, im.hs, uE, im.base_logits, (uint32_t) im.vocab, 0, (uint32_t) k,
                h_base_elems, 0);
    if (im.rv > 0) {
        // One batched radix top-N pass across all k slots: trims 120,832 -> rv (512) candidates per slot.
        DflyTopnArgs ta{(uint32_t) im.vocab, (uint32_t) im.rv, (uint32_t) k};
        mtl::Dispatch d;
        d.p = &im.p_topn;
        d.args = {mtl::Arg::B(im.base_logits), mtl::Arg::B(im.cand_ids), mtl::Arg::B(im.cand_base), mtl::Arg::V(ta)};
        d.grid[0] = (uint32_t) k;
        d.tg[0] = 256;
        mtl::require_fit(d, "hy4_flash_dfly_topn");
        ds.push_back(d);
        st_.topn_hits++;
    }

    // ---- Step 4: Sequential rank-128 logit_correction + confidence_head_with_lc across slots j = 1..k
    auto encode_lc_slot = [&](int j) {
        const uint32_t slot = (uint32_t) (j - 1);
        const size_t h_idx = im.sample_from_anchor ? (size_t) slot : (size_t) j;
        const size_t hj_off = 4 * h_idx * (size_t) uE;
        // c_in = [rms(hs[j]) * hidden_norm ; rms(prev_emb) * embed_norm]
        im.rms(ds, im.hs, hj_off, uE, im.G[G_LC_HNORM].off, im.lc_cat, 0, 2 * uE, uE, 1);
        im.rms(ds, im.prev_emb, 0, uE, im.G[G_LC_ENORM].off, im.lc_cat, 4 * (size_t) uE, 2 * uE, uE, 1);
        im.gv(im.G[G_LC_GATE].type, 2 * uE, (uint32_t) im.lc_inter)
            .append(ds, im.wbuf, im.G[G_LC_GATE].off, im.lc_cat, 2 * uE, im.lc_g, (uint32_t) im.lc_inter, 0, 1);
        im.gv(im.G[G_LC_UP].type, 2 * uE, (uint32_t) im.lc_inter)
            .append(ds, im.wbuf, im.G[G_LC_UP].off, im.lc_cat, 2 * uE, im.lc_u, (uint32_t) im.lc_inter, 0, 1);
        {
            GluArgs ga{(uint32_t) im.lc_inter, (uint32_t) im.lc_inter, (uint32_t) im.lc_inter, (uint32_t) im.lc_inter,
                       INFINITY};
            im.elem(ds, im.p_glu, {mtl::Arg::B(im.lc_g), mtl::Arg::B(im.lc_u), mtl::Arg::B(im.lc_a), mtl::Arg::V(ga)},
                    (uint32_t) im.lc_inter, 1, "hy4_flash_swiglu_clamp (dfly lc)");
        }
        im.gv(im.G[G_LC_DOWN].type, (uint32_t) im.lc_inter, (uint32_t) im.lc_rank)
            .append(ds, im.wbuf, im.G[G_LC_DOWN].off, im.lc_a, (uint32_t) im.lc_inter, im.lc_vec,
                    (uint32_t) im.lc_rank, 0, 1);
        // Confidence head: sigmoid(cw[0..E-1].hs[j] + cw[E..E+R-1].(slot_scale[slot] * lc) + cb[0])
        {
            DflyConfArgs ca{uE, im.conf_with_lc ? (uint32_t) im.lc_rank : 0u, slot};
            mtl::Dispatch d;
            d.p = &im.p_conf_lc;
            d.args = {mtl::Arg::B(im.hs, hj_off), mtl::Arg::B(im.lc_vec),
                      mtl::Arg::B(im.wbuf, im.G[G_CONF_W].off), mtl::Arg::B(im.wbuf, im.G[G_CONF_B].off),
                      mtl::Arg::B(im.wbuf, im.G[G_LC_SCALE].off),
                      mtl::Arg::B(im.out_conf, 4 * (size_t) slot), mtl::Arg::V(ca)};
            d.grid[0] = 1;
            d.tg[0] = 256;
            mtl::require_fit(d, "hy4_flash_dfly_conf_lc");
            ds.push_back(d);
        }
        // Rank-128 logit delta: candidate-gather path (rv=512 default) or full-vocab fallback (rv=0).
        if (im.rv > 0) {
            const size_t cand_off = 4ull * (size_t) slot * (size_t) im.rv;
            {
                DflyLcCandArgs la{(uint32_t) im.rv, (uint32_t) im.lc_rank, im.lc_out_row_bytes,
                                  (uint32_t) im.G[G_LC_OUT].type, slot};
                mtl::Dispatch d;
                d.p = &im.p_lc_cand;
                d.args = {mtl::Arg::B(im.wbuf, im.G[G_LC_OUT].off), mtl::Arg::B(im.cand_ids, cand_off),
                          mtl::Arg::B(im.cand_base, cand_off), mtl::Arg::B(im.lc_vec),
                          mtl::Arg::B(im.wbuf, im.G[G_LC_SCALE].off), mtl::Arg::B(im.cand_scores), mtl::Arg::V(la)};
                d.grid[0] = ((uint32_t) im.rv + 7u) / 8u;
                d.tg[0] = 256;
                mtl::require_fit(d, "hy4_flash_dfly_lc_cand_score");
                ds.push_back(d);
                st_.cand_hits++;
            }
            {
                DflyCandArgmaxArgs ca{(uint32_t) im.rv};
                mtl::Dispatch d;
                d.p = &im.p_cand_argmax;
                d.args = {mtl::Arg::B(im.cand_scores), mtl::Arg::B(im.cand_ids, cand_off),
                          mtl::Arg::B(im.out_ids, 4 * (size_t) slot), mtl::Arg::V(ca)};
                d.grid[0] = 1;
                d.tg[0] = 256;
                mtl::require_fit(d, "hy4_flash_dfly_cand_argmax");
                ds.push_back(d);
            }
        } else {
            im.gv(im.G[G_LC_OUT].type, (uint32_t) im.lc_rank, (uint32_t) im.vocab)
                .append(ds, im.wbuf, im.G[G_LC_OUT].off, im.lc_vec, (uint32_t) im.lc_rank, im.lc_logits,
                        (uint32_t) im.vocab, 0, 1);
            {
                DflyAxpyArgs aa{(uint32_t) im.vocab, slot};
                mtl::Dispatch d;
                d.p = &im.p_axpy;
                d.args = {mtl::Arg::B(im.base_logits, 4 * (size_t) slot * (size_t) im.vocab),
                          mtl::Arg::B(im.lc_logits), mtl::Arg::B(im.wbuf, im.G[G_LC_SCALE].off),
                          mtl::Arg::B(im.final_logits), mtl::Arg::V(aa)};
                d.tg[0] = 256;
                d.grid[0] = ((uint32_t) im.vocab + 255) / 256;
                mtl::require_fit(d, "hy4_flash_dfly_axpy");
                ds.push_back(d);
            }
            {
                ArgmaxArgs aa{(uint32_t) im.vocab, (uint32_t) im.vocab};
                mtl::Dispatch d;
                d.p = &im.p_argmax;
                d.args = {mtl::Arg::B(im.final_logits), mtl::Arg::B(im.out_ids, 4 * (size_t) slot), mtl::Arg::V(aa)};
                d.grid[0] = 1;
                d.tg[0] = 256;
                mtl::require_fit(d, "hy4_flash_argmax (dfly)");
                ds.push_back(d);
            }
        }
    };

    if (im.emb_resident) {
        // Entire DFly2.1 proposal (5 layers + batched lm_head + all k logit-correction slots) in ONE command buffer!
        // Note: slot 0 in x_buf was modified by fuse012, so copy clean emb(anchor) into prev_emb for j == 1!
        std::memcpy(im.prev_emb.ptr, x0, 4 * (size_t) im.n_embd);
        for (int j = 1; j <= k; ++j) {
            encode_lc_slot(j);
            if (j < k) {
                const uint32_t slot = (uint32_t) (j - 1);
                DflyGatherArgs ga{uE, (uint32_t) im.emb_row_bytes, (uint32_t) im.vocab, slot};
                mtl::Dispatch d;
                d.p = (im.t_emb->type == hy4q::Q8_0) ? &im.p_gather_q8 : &im.p_gather_bf16;
                d.args = {mtl::Arg::B(im.m->dense, im.t_emb->offset), mtl::Arg::B(im.out_ids),
                          mtl::Arg::B(im.prev_emb), mtl::Arg::V(ga)};
                d.tg[0] = 256;
                d.grid[0] = (uE + 255) / 256;
                mtl::require_fit(d, "hy4_flash_dfly_gather");
                ds.push_back(d);
            }
        }
        auto buf_key = [](const mtl::Buffer* b) -> const void* {
            return b->chunks ? (const void*) b->chunks.get() : b->handle;
        };
        std::vector<const void*> ro = {buf_key(&im.wbuf), buf_key(&im.m->dense), buf_key(tv.kv),
                                       buf_key(tv.sel), buf_key(tv.nsel), buf_key(&im.pos_b)};
        v2::prune_redundant_barriers(ds, nullptr, &ro);
        im.cx->run_graph(ds);
    } else {
        // Fallback when token_embd lives on disk (low-RAM mode): run layers + base_logits, then per-slot host gather.
        std::memcpy(im.prev_emb.ptr, x0, 4 * (size_t) im.n_embd);
        im.cx->run_graph(ds);
        for (int j = 1; j <= k; ++j) {
            ds.clear();
            encode_lc_slot(j);
            im.cx->run_graph(ds);
            const int32_t tok = im.out_ids.as<int32_t>()[j - 1];
            if (j < k && !im.read_emb_row(tok, im.prev_emb.as<float>()))
                return "DFly2.1 failed to read draft token embedding " + std::to_string(tok);
        }
    }

    const int32_t* ids = im.out_ids.as<int32_t>();
    const float* cf = im.out_conf.as<float>();
    for (int j = 0; j < k; ++j) {
        if (ids[j] < 0 || ids[j] >= im.vocab) return "DFly2.1 produced out-of-range draft token";
        drafts[j] = ids[j];
        if (conf != nullptr) conf[j] = cf[j];
    }
    return {};
}

std::string auto_discover_dfly21(const std::string& model_path) {
    auto scan_dir = [](const std::string& dir) -> std::string {
        DIR* d = ::opendir(dir.c_str());
        if (d == nullptr) return {};
        std::vector<std::string> names;
        while (struct dirent* e = ::readdir(d)) {
            std::string name(e->d_name);
            if (name.size() < 6 || name.substr(name.size() - 5) != ".gguf") continue;
            std::string low = name;
            for (char& c : low) c = (char) std::tolower((unsigned char) c);
            if (low.find("dfly") == std::string::npos) continue;
            names.push_back(std::move(name));
        }
        ::closedir(d);
        if (names.empty()) return {};
        std::sort(names.begin(), names.end());
        auto rank = [](const std::string& name) -> int {
            std::string low = name;
            for (char& c : low) c = (char) std::tolower((unsigned char) c);
            const bool is_21 = low.find("2.1") != std::string::npos || low.find("4.1") != std::string::npos ||
                               low.find("dfly21") != std::string::npos;
            const bool is_q8 = low.find("q8_0") != std::string::npos || low.find("q8") != std::string::npos;
            return (is_21 ? 2 : 0) + (is_q8 ? 1 : 0);
        };
        std::string best = names[0];
        int best_r = rank(best);
        for (size_t i = 1; i < names.size(); ++i) {
            const int r = rank(names[i]);
            if (r > best_r) { best = names[i]; best_r = r; }
        }
        return dir + "/" + best;
    };
    const size_t sl = model_path.find_last_of('/');
    const std::string dir = sl == std::string::npos ? "." : model_path.substr(0, sl);
    if (const std::string hit = scan_dir(dir); !hit.empty()) return hit;
    const size_t psl = dir.find_last_of('/');
    if (psl != std::string::npos && psl > 0) return scan_dir(dir.substr(0, psl));
    return {};
}

std::string dfly_speculative_decode(Forward& fw, Dfly21& dfly, std::vector<int32_t>& seq, int max_new, int k,
                                    int context, const SamplerConfig& scfg, const std::function<bool(int32_t)>& is_stop,
                                    const std::function<void(int32_t)>& emit, const char*& finish_out) {
    finish_out = "length";
    const int vocab = fw.vocab();
    const bool greedy = scfg.greedy();
    Sampler sampler(scfg);
    DflyStats& st = dfly.stats();
    const int max_k = std::min({k, dfly.max_drafts(), Forward::kMaxWindow - 1});
    if ((int) st.accept_hist.size() < max_k + 1) st.accept_hist.assign((size_t) (max_k + 1), 0);

    SpecController ctrl(max_k);
    const bool adaptive = dfly_adaptive_on();
    const float cthresh = dfly_conf_thresh();

    int made = 0;
    bool stopped = false;
    auto commit_tok = [&](int32_t tok) -> bool {
        if (tok < 0 || tok >= vocab) {
            finish_out = "nonfinite";
            stopped = true;
            return false;
        }
        if (is_stop(tok)) {
            finish_out = "stop";
            stopped = true;
            return false;
        }
        seq.push_back(tok);
        ++made;
        emit(tok);
        return true;
    };

    // First token from prompt's final logits; remember trunk's last_hidden and sel_slot for anchor!
    std::vector<float> anchor_h(fw.last_hidden(), fw.last_hidden() + 3072);
    int sel_slot = fw.dfly_target_view().last_sel_slot;
    {
        int32_t first = greedy ? fw.last_token() : (int32_t) sampler.pick(fw.last_logits(), vocab, seq);
        if (!commit_tok(first)) return {};
    }

    std::vector<int32_t> tmp;
    int32_t drafts[Dfly21::kMaxK];
    float conf[Dfly21::kMaxK];
    std::mt19937_64 spec_rng(scfg.seed ? scfg.seed ^ 0xD41F2101ULL : 0x5EED21D4ULL);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    while (made < max_new && (int) seq.size() < context && !stopped) {
        const int a = (int) seq.size() - 1;   // anchor position (trunk ran [0..a-1], seq[a] is next token to verify)
        int want_k = adaptive ? ctrl.next_k() : max_k;
        int kk = std::min({want_k, max_new - made - 1, context - (int) seq.size() - 1, Forward::kMaxWindow - 1});
        kk = std::max(kk, 0);

        if (kk == 0) {
            if (want_k == 0 && max_k > 0) st.skipped_rounds++;
            if (const std::string e = fw.window(seq.data(), a, 1); !e.empty()) return e;
            std::memcpy(anchor_h.data(), fw.result_norm(), 4 * anchor_h.size());
            sel_slot = 0;
            const int32_t nxt = greedy ? fw.last_token() : (int32_t) sampler.pick(fw.last_logits(), vocab, seq);
            if (!commit_tok(nxt)) break;
            continue;
        }

        // ---- Draft kk tokens with DFly2.1
        const double td = mtl::now_s();
        const std::string derr = dfly.propose(fw, seq[(size_t) a], a, anchor_h.data(), sel_slot, kk, drafts, conf);
        const double draft_ms = (mtl::now_s() - td) * 1e3;
        st.draft_ms += draft_ms;
        if (!derr.empty()) {
            // Safe fallback to single-token target decode on any non-fatal drafter issue
            if (const std::string e = fw.window(seq.data(), a, 1); !e.empty()) return e;
            std::memcpy(anchor_h.data(), fw.result_norm(), 4 * anchor_h.size());
            sel_slot = 0;
            const int32_t nxt = greedy ? fw.last_token() : (int32_t) sampler.pick(fw.last_logits(), vocab, seq);
            if (!commit_tok(nxt)) break;
            continue;
        }

        // Optional confidence trimming (lossless: still verified by trunk)
        if (cthresh > 0.0f) {
            int keep = 0;
            while (keep < kk && conf[keep] >= cthresh) ++keep;
            kk = std::max(1, keep);
        }

        tmp = seq;
        for (int j = 0; j < kk; ++j) tmp.push_back(drafts[j]);

        // ---- Verify [a .. a + kk] in ONE trunk window (T = kk + 1 <= 8)
        const double tv = mtl::now_s();
        if (const std::string e = fw.window(tmp.data(), a, kk + 1); !e.empty()) return e;
        const double verify_ms = (mtl::now_s() - tv) * 1e3;
        st.verify_ms += verify_ms;

        int acc = 0;
        int32_t bonus = -1;
        if (greedy) {
            const int32_t* varg = fw.argmax();
            for (int j = 0; j <= kk; ++j) {
                if (varg[j] < 0 || varg[j] >= vocab)
                    return std::string(Forward::kNonfinite) + ": trunk argmax out of range";
            }
            while (acc < kk && drafts[acc] == varg[acc]) ++acc;
            bonus = varg[acc];
        } else {
            // Exact lossless SpecInfer verification against the filtered target distribution (matching Sampler::pick
            // verbatim: excluded_token, repeat_penalty over repeat_last, temperature, top_k, softmax, top_p).
            // Since DFly2.1's draft proposal is deterministic argmax (q(d_j) = 1), accepting d_j with probability
            // p_target(d_j) and on rejection sampling from p_target(v != d_j) / (1 - p_target(d_j)) is 100% lossless!
            auto build_filtered_dist = [&](const float* row, const std::vector<int32_t>& hist,
                                           std::vector<std::pair<float, int32_t>>& cand) -> bool {
                cand.clear();
                cand.reserve((size_t) vocab);
                for (int v = 0; v < vocab; ++v) {
                    if (!std::isfinite(row[v])) return false;
                    if (v != scfg.excluded_token) cand.emplace_back(row[v], (int32_t) v);
                }
                if (cand.empty()) return false;
                if (scfg.repeat_penalty != 1.0f && scfg.repeat_last > 0 && !hist.empty()) {
                    const size_t from = hist.size() > (size_t) scfg.repeat_last
                                            ? hist.size() - (size_t) scfg.repeat_last
                                            : 0;
                    std::unordered_set<int32_t> seen(hist.begin() + (long) from, hist.end());
                    for (auto& c : cand)
                        if (seen.count(c.second) != 0)
                            c.first = c.first > 0.0f ? c.first / scfg.repeat_penalty : c.first * scfg.repeat_penalty;
                }
                const float inv_t = 1.0f / std::max(scfg.temperature, 1e-6f);
                if (inv_t != 1.0f)
                    for (auto& c : cand) c.first *= inv_t;
                const size_t tk = scfg.top_k > 0 ? std::min<size_t>((size_t) scfg.top_k, cand.size()) : cand.size();
                const auto order = [](const std::pair<float, int32_t>& x, const std::pair<float, int32_t>& y) {
                    return x.first > y.first || (x.first == y.first && x.second < y.second);
                };
                if (tk == cand.size()) std::sort(cand.begin(), cand.end(), order);
                else std::partial_sort(cand.begin(), cand.begin() + (long) tk, cand.end(), order);
                cand.resize(tk);
                const float mx = cand[0].first;
                double sum = 0.0;
                for (auto& c : cand) {
                    c.first = std::exp(c.first - mx);
                    sum += (double) c.first;
                }
                if (!(sum > 0.0)) {
                    cand.resize(1);
                    cand[0].first = 1.0f;
                    return true;
                }
                for (auto& c : cand) c.first = (float) ((double) c.first / sum);
                if (scfg.top_p < 1.0f) {
                    double cum = 0.0;
                    size_t keep = 0;
                    for (; keep < cand.size(); ++keep) {
                        cum += (double) cand[keep].first;
                        if (cum >= (double) scfg.top_p) { ++keep; break; }
                    }
                    if (keep == 0) keep = 1;
                    cand.resize(keep);
                    double renorm = 0.0;
                    for (const auto& c : cand) renorm += (double) c.first;
                    if (renorm > 0.0)
                        for (auto& c : cand) c.first = (float) ((double) c.first / renorm);
                }
                return true;
            };
            const float* tlog = fw.logits();
            std::vector<std::pair<float, int32_t>> cand;
            std::vector<int32_t> hcur = seq;
            for (int j = 0; j < kk; ++j) {
                const float* row = tlog + (size_t) j * (size_t) vocab;
                if (!build_filtered_dist(row, hcur, cand))
                    return std::string(Forward::kNonfinite) + ": non-finite target logits";
                float p_draft = 0.0f;
                for (const auto& c : cand)
                    if (c.second == drafts[j]) { p_draft = c.first; break; }
                if (u01(spec_rng) <= p_draft) {
                    hcur.push_back(drafts[j]);
                    ++acc;
                } else {
                    // Exact residual distribution: p_target(v != d_j) / (1 - p_target(d_j))
                    double rem = 0.0;
                    for (const auto& c : cand)
                        if (c.second != drafts[j]) rem += (double) c.first;
                    if (rem <= 0.0) {
                        bonus = drafts[j];
                    } else {
                        const double target_u = (double) u01(spec_rng) * rem;
                        double cum = 0.0;
                        bonus = cand.back().second;
                        for (const auto& c : cand) {
                            if (c.second == drafts[j]) continue;
                            cum += (double) c.first;
                            if (target_u <= cum) { bonus = c.second; break; }
                        }
                    }
                    break;
                }
            }
            if (acc == kk) {
                const float* brow = tlog + (size_t) kk * (size_t) vocab;
                bonus = (int32_t) sampler.pick(brow, vocab, hcur);
            }
        }

        // Roll back rejected SWA ring slots & indexer pools_done for positions >= a + acc + 1
        if (acc < kk) fw.rollback_swa(a + acc + 1);

        // Save anchor hidden & captured sparse selection slot for the last verified position (a + acc)
        std::memcpy(anchor_h.data(), fw.result_norm() + (size_t) acc * anchor_h.size(), 4 * anchor_h.size());
        sel_slot = acc;

        st.rounds++;
        st.offered += (uint64_t) kk;
        st.accepted += (uint64_t) acc;
        if ((size_t) acc < st.accept_hist.size()) st.accept_hist[(size_t) acc]++;
        if (adaptive) ctrl.observe(kk, acc, draft_ms, verify_ms);

        for (int j = 0; j < acc && made < max_new && !stopped; ++j) commit_tok(drafts[j]);
        if (made < max_new && !stopped) commit_tok(bonus);
    }
    return {};
}

}  // namespace strata::hy4_flash
