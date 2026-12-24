// engine/src/universal_gguf/universal_ple.hpp
// PLE / Engram n-gram layer for the universal runner (glm-loop included).
//
// The n-gram layer ("PLE" = per-layer embedding, the "Engram" tables of the DSV4.1-1214 and
// Qwen4 GGUF sets) is a hash table over the last N-1 token ids: every token hashes to
// PLE_N_HEADS rows of the table, each row dequantizes to head_dim floats, and the
// head-slowest concatenation of the rows is one hidden-width vector that the model injects
// into its layers. This file reimplements the published hash semantics (XOR mixing, % vocab,
// per-head offsets, EOS forward cut, LLAMA_TOKEN_NULL for missing context) and reads the
// table straight from any GGUF that carries `per_layer_token_embd.weight` - a table-only
// sidecar, a set's Engram shard, or the model's own shard set.
//
// The hash constants come from the table file's own metadata (`<arch>.ple.*`); the DSV4.1-1214
// GGUFs carry them in the model metadata itself, so pointing --ngram-table at that shard set
// works without extra files. For GLM-5.4 (which ships no PLE metadata of its own yet) the
// sidecar file provides everything; heads*head_dim must equal n_embd for the add to be well
// defined - the runner reports a clear error otherwise.
#pragma once

#include "universal_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::universal {

inline constexpr int PLE_DEFAULT_NGRAM_SIZE = 3;
inline constexpr int PLE_DEFAULT_HEADS_PER_NGRAM = 8;
inline constexpr int64_t PLE_TOKEN_NULL = -1;   // LLAMA_TOKEN_NULL: a missing predecessor

class PleSidecar {
public:
    bool open(const GgufModel& table_file, const ModelConfig& cfg, std::string& err);
    bool open_with_model(const GgufModel& table_file, const GgufModel& model_meta,
                         const ModelConfig& cfg, std::string& err);

    bool valid() const noexcept { return valid_; }
    int heads() const noexcept { return n_heads_; }
    int head_dim() const noexcept { return head_dim_; }
    int ngram_size() const noexcept { return ngram_size_; }
    const std::string& source() const noexcept { return source_; }
    int64_t table_rows() const noexcept { return n_rows_; }

    // The row indices for the token at `pos` of `tokens` (tokens[pos] must equal `tok`).
    // Missing predecessors (start of sequence or after EOS handling) are TOKEN_NULL.
    void row_indices(const int32_t* tokens, int64_t pos, int32_t tok, uint64_t* out_rows) const;

    // Gather + dequantize the rows for one token into `out` (n_heads_*_head_dim floats,
    // head-slowest concatenation). Returns false when a row index falls outside the table
    // (the caller then skips the injection for this token, like the mmap path's zero rows).
    bool gather(const uint64_t* rows, std::vector<float>& out, std::vector<float>& row_buf) const;

    // Which layers receive the PLE vector (a stable default: every layer).
    bool layer_enabled(int64_t l) const {
        if (layers_.empty()) return true;
        return std::find(layers_.begin(), layers_.end(), l) != layers_.end();
    }

    void set_layers(std::vector<int64_t> layers) { layers_ = std::move(layers); }
    void set_scale(float s) { scale_ = s; }
    float scale() const noexcept { return scale_; }
    void set_end_tokens(std::vector<int32_t> ids) { end_tokens_ = std::move(ids); }
    /// Keep the table's GgufFile alive: `table_ptr_` points into its mmapped shard.
    void keep_alive(std::shared_ptr<GgufModel> owner) { owner_ = std::move(owner); }
    /// Injection width check: heads*head_dim must match the model's residual width.
    bool fits(int64_t n_embd) const noexcept {
        return valid_ && static_cast<int64_t>(n_heads_) * static_cast<int64_t>(head_dim_) == n_embd;
    }
    int64_t inject_width() const noexcept {
        return static_cast<int64_t>(n_heads_) * static_cast<int64_t>(head_dim_);
    }

private:
    bool valid_ = false;
    int n_heads_ = 0;
    int head_dim_ = 0;
    int ngram_size_ = PLE_DEFAULT_NGRAM_SIZE;
    float scale_ = 1.0f;
    int64_t n_rows_ = 0;
    std::vector<uint64_t> mult_;      // [ngram_size] per-context-slot multipliers
    std::vector<uint64_t> vocab_;     // [n_heads] per-head vocab sizes (not powers of two)
    std::vector<uint64_t> offset_;    // [n_heads] running head offsets
    std::vector<int32_t> end_tokens_; // tokens that cut the n-gram context (EOS/EOT/EOM)
    std::string source_;
    std::vector<int64_t> layers_;     // empty = every layer
    std::shared_ptr<GgufModel> owner_;  // keeps the mmapped table file alive

    // raw tensor access into the table file (mmap'd shard holding the table)
    const uint8_t* table_ptr_ = nullptr;
    size_t row_bytes_ = 0;
    int32_t table_qtype_ = 0;
    int64_t table_cols_ = 0;
};

inline bool PleSidecar::open(const GgufModel& table_file, const ModelConfig& cfg, std::string& err) {
    return open_with_model(table_file, table_file, cfg, err);
}

inline bool PleSidecar::open_with_model(const GgufModel& table_file, const GgufModel& model_meta,
                                        const ModelConfig& cfg, std::string& err) {
    valid_ = false;
    const GgufFile& tf = table_file.meta();
    const GgufFile& mf = model_meta.meta();
    const std::string tarch = meta_str(tf, "general.architecture", "unknown");
    const std::string march = cfg.arch;

    // the table tensor: `per_layer_token_embd.weight` (a table-only sidecar or an Engram shard)
    size_t shard = 0;
    const TensorInfo* t = table_file.find("per_layer_token_embd.weight", &shard);
    if (!t || t->shape.size() < 1) {
        err = "ngram table file has no per_layer_token_embd.weight tensor";
        return false;
    }
    // a table-only file stores [head_dim, rows]; the Engram in-model tensor stores the same
    head_dim_ = static_cast<int>(t->shape[0]);
    n_rows_ = 1;
    for (size_t i = 1; i < t->shape.size(); ++i) n_rows_ *= static_cast<int64_t>(t->shape[i]);
    table_qtype_ = static_cast<int32_t>(t->type);
    table_cols_ = head_dim_;
    row_bytes_ = strata_cpu_quant_row_bytes(table_qtype_, table_cols_);
    table_ptr_ = table_file.shard(shard).tensor_data(*t);
    if (!table_ptr_ || row_bytes_ == 0) {
        err = "ngram table tensor has no readable data";
        return false;
    }
    source_ = "ngram table";

    // hash constants: prefer the table file's own <arch>.ple.* metadata, fall back to the
    // model metadata's, then to the engine-side artifact defaults shipped in ngram.hpp.
    const GgufFile* meta_src = &tf;
    auto read_u64_arr = [&](const GgufFile& f, const std::string& key, std::vector<uint64_t>& out) {
        out.clear();
        const MetaValue* v = f.get(key);
        if (!v || v->type != MetaType::ARRAY) return false;
        for (const auto& e : v->items) {
            if (!e.is_num()) return false;
            out.push_back(static_cast<uint64_t>(e.u));
        }
        return !out.empty();
    };
    std::vector<uint64_t> mult, vsize, voff;
    bool have = read_u64_arr(tf, tarch + ".ple.layer_multipliers", mult) &&
                read_u64_arr(tf, tarch + ".ple.head_vocab_sizes", vsize) &&
                read_u64_arr(tf, tarch + ".ple.head_offsets", voff);
    if (!have) have = read_u64_arr(mf, march + ".ple.layer_multipliers", mult) &&
                      read_u64_arr(mf, march + ".ple.head_vocab_sizes", vsize) &&
                      read_u64_arr(mf, march + ".ple.head_offsets", voff);
    if (!have) {
        err = "ngram table carries no <arch>.ple.{layer_multipliers,head_vocab_sizes,head_offsets} metadata";
        return false;
    }

    ngram_size_ = static_cast<int>(meta_i64(tf, tarch + ".ple.ngram_size",
                                            meta_i64(mf, march + ".ple.ngram_size", PLE_DEFAULT_NGRAM_SIZE)));
    if (ngram_size_ < 2) ngram_size_ = PLE_DEFAULT_NGRAM_SIZE;
    const int hpn = static_cast<int>(meta_i64(tf, tarch + ".ple.heads_per_ngram",
                                              meta_i64(mf, march + ".ple.heads_per_ngram",
                                                       PLE_DEFAULT_HEADS_PER_NGRAM)));
    n_heads_ = (ngram_size_ - 1) * (hpn > 0 ? hpn : PLE_DEFAULT_HEADS_PER_NGRAM);
    if (static_cast<int>(vsize.size()) != n_heads_ || static_cast<int>(voff.size()) != n_heads_) {
        // the head arrays are authoritative (e.g. deepseek41 carries 48 bucket vocab sizes)
        n_heads_ = static_cast<int>(vsize.size());
    }
    if (static_cast<int>(mult.size()) != ngram_size_ ||
        static_cast<int>(vsize.size()) != n_heads_ ||
        static_cast<int>(voff.size()) != n_heads_) {
        err = "ngram metadata does not match ngram_size/heads_per_ngram (" +
              std::to_string(mult.size()) + "/" + std::to_string(vsize.size()) + "/" +
              std::to_string(voff.size()) + ")";
        return false;
    }
    for (int h = 0; h < n_heads_; ++h) {
        if (vsize[static_cast<size_t>(h)] == 0 ||
            voff[static_cast<size_t>(h)] + vsize[static_cast<size_t>(h)] > static_cast<uint64_t>(n_rows_)) {
            err = "ngram head range outside the table";
            return false;
        }
    }
    mult_ = std::move(mult);
    vocab_ = std::move(vsize);
    offset_ = std::move(voff);
    valid_ = true;
    return true;
}

inline void PleSidecar::row_indices(const int32_t* tokens, int64_t pos, int32_t tok,
                                    uint64_t* out_rows) const {
    // EOS forward cut: an EOS-like token at ANY position replaces that position AND every
    // older one with TOKEN_NULL (a missing predecessor is TOKEN_NULL, tested as t < 0;
    // token id 0 is a REAL token). The current token's own EOS status does not cut itself.
    int64_t cut = -1;
    for (int64_t p = 0; p < pos; ++p) {
        const int32_t tp = tokens[p];
        for (int e : end_tokens_) {
            if (tp == e) { cut = p; break; }
        }
        if (cut >= 0) break;
    }
    for (int h = 0; h < n_heads_; ++h) {
        uint64_t mixv = 0;
        for (int s = 0; s < ngram_size_; ++s) {
            const int64_t p = pos - s;     // s = 0 is the current token
            int64_t t;
            if (p < 0 || p <= cut) {
                t = PLE_TOKEN_NULL;
            } else {
                t = (s == 0) ? tok : tokens[p];
            }
            mixv ^= static_cast<uint64_t>(static_cast<int64_t>(t)) * mult_[static_cast<size_t>(s)];
        }
        const uint64_t vs = vocab_[static_cast<size_t>(h)];
        out_rows[static_cast<size_t>(h)] = offset_[static_cast<size_t>(h)] + (mixv % vs);
    }
}

inline bool PleSidecar::gather(const uint64_t* rows, std::vector<float>& out,
                               std::vector<float>& row_buf) const {
    if (!valid_) return false;
    const size_t hd = static_cast<size_t>(head_dim_);
    out.assign(static_cast<size_t>(n_heads_) * hd, 0.0f);
    row_buf.resize(hd);
    for (int h = 0; h < n_heads_; ++h) {
        const uint64_t r = rows[static_cast<size_t>(h)];
        if (r >= static_cast<uint64_t>(n_rows_)) return false;   // like the mmap path: zero rows
        strata_cpu_dequant_row(table_qtype_, table_ptr_ + static_cast<size_t>(r) * row_bytes_,
                               row_buf.data(), table_cols_);
        // head-slowest flatten: head h occupies out[h*head_dim .. (h+1)*head_dim)
        std::copy(row_buf.begin(), row_buf.end(), out.begin() + static_cast<size_t>(h) * hd);
    }
    if (scale_ != 1.0f) {
        for (float& v : out) v *= scale_;
    }
    return true;
}

}  // namespace strata::universal
