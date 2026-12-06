// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_config.hpp - Amazon-FMR/Ergo (1.1T / 55B active MoE) configuration
// and 12 GB VRAM budget planner (layer-streaming trunk + 3-tier LRU experts + SWA/Global FP8 KV).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../inkling2/ink_json.h"

namespace strata::ergo {

struct ErgoConfig {
    int hidden_size                   = 8192;
    int num_hidden_layers             = 64;
    int num_dense_blocks              = 1;
    int first_dense_intermediate_size = 32768;
    int moe_intermediate_size         = 4096;
    int shared_intermediate_size      = 8192;
    int num_experts                   = 256;
    int num_experts_per_tok           = 8;
    int num_attention_heads           = 64;
    int num_key_value_heads           = 8;
    int head_dim                      = 128;
    int local_attention_window        = 512;
    int global_attention_every_n      = 4;
    int max_position_embeddings       = 1048576;
    int vocab_size                    = 262144;
    int bos_token_id                  = 2;
    int eos_token_id                  = 1;
    int pad_token_id                  = 0;

    float rms_norm_eps                = 1e-12f;
    float rope_theta                  = 1000000.0f;
    float moe_routed_scaling_factor   = 2.8284271247461903f;  // sqrt(8)
    bool  moe_expert_output_rms_norm  = true;
    bool  tie_word_embeddings         = false;
    bool  is_mxfp4                    = true;

    int q_dim() const noexcept { return num_attention_heads * head_dim; }
    int kv_dim() const noexcept { return num_key_value_heads * head_dim; }
    int qkv_dim() const noexcept { return q_dim() + 2 * kv_dim(); }
    int num_kv_groups() const noexcept { return num_attention_heads / std::max(1, num_key_value_heads); }

    bool is_dense_layer(int il) const noexcept { return il < num_dense_blocks; }
    bool is_swa_layer(int il) const noexcept {
        if (global_attention_every_n <= 0) return false;
        return ((il + 1) % global_attention_every_n) != 0;
    }
    bool is_global_layer(int il) const noexcept { return !is_swa_layer(il); }

    int num_swa_layers() const noexcept {
        int c = 0;
        for (int i = 0; i < num_hidden_layers; ++i) {
            if (is_swa_layer(i)) ++c;
        }
        return c;
    }
    int num_global_layers() const noexcept { return num_hidden_layers - num_swa_layers(); }
    int num_moe_layers() const noexcept { return std::max(0, num_hidden_layers - num_dense_blocks); }

    // Byte size of a single routed expert (up_proj + down_proj + scales + output norm).
    uint64_t routed_expert_bytes() const noexcept {
        const uint64_t H = static_cast<uint64_t>(hidden_size);
        const uint64_t I = static_cast<uint64_t>(moe_intermediate_size);
        const uint64_t norm_bytes = H * sizeof(float);
        if (is_mxfp4) {
            // up_proj: [I, H/2] U8 + [I, H/32] U8
            // down_proj: [H, I/2] U8 + [H, I/32] U8
            const uint64_t up_b = I * (H / 2) + I * (H / 32);
            const uint64_t dn_b = H * (I / 2) + H * (I / 32);
            return up_b + dn_b + norm_bytes;
        }
        // BF16 fallback: [I, H] * 2 + [H, I] * 2
        return (I * H * 2ULL) + (H * I * 2ULL) + norm_bytes;
    }

    // Byte size of one MoE layer's trunk weights (attention + shared expert + router + norms).
    uint64_t moe_trunk_layer_bytes() const noexcept {
        const uint64_t H   = static_cast<uint64_t>(hidden_size);
        const uint64_t QKV = static_cast<uint64_t>(qkv_dim());
        const uint64_t Q   = static_cast<uint64_t>(q_dim());
        const uint64_t SH  = static_cast<uint64_t>(shared_intermediate_size);
        const uint64_t E   = static_cast<uint64_t>(num_experts);

        const uint64_t wqkv = QKV * H * 2ULL;       // BF16
        const uint64_t wo   = H * Q * 2ULL;         // BF16
        const uint64_t sh_u = SH * H * 2ULL;        // BF16
        const uint64_t sh_d = H * SH * 2ULL;        // BF16
        const uint64_t gate = H * E * 2ULL;         // BF16
        const uint64_t norms = (8ULL * H + 2ULL * static_cast<uint64_t>(head_dim) + E) * sizeof(float);
        return wqkv + wo + sh_u + sh_d + gate + norms;
    }
};

enum class KvDtype : int {
    FP8_E4M3 = 0,
    FP16     = 1,
};

struct ErgoRuntimeOpts {
    uint64_t vram_budget_mib = 11264;   // 11.0 GiB default (fits 12 GB VRAM cards with 1 GiB OS/driver headroom)
    uint64_t ram_budget_mib  = 16384;   // 16.0 GiB pinned/host expert LRU cache
    int      max_seq_len     = 32768;   // Global NoPE KV capacity (SWA layers always stay fixed at 512)
    int      lm_head_chunk   = 32768;   // Stream output.weight in vocab chunks so 4 GiB lm_head never OOMs 12 GB VRAM
    int      dense_ffn_chunk = 8192;    // Stream Layer 0 dense FFN (32768 inter) in chunks reusing trunk staging
    KvDtype  kv_dtype        = KvDtype::FP8_E4M3;
    int      device_id       = 0;
    bool     use_cpu         = false;

    // CUDA devices to split the layers over (empty = only device_id). vram_budget_mib is per device;
    // 0 means all free VRAM minus 512 MiB.
    std::vector<int> devices;
    // 0 = auto (keep every layer's trunk in VRAM when it fits, else as many layers as fit),
    // 1 = stream every layer per token through the double buffer, 2 = resident or fail.
    int      trunk_mode      = 0;
    int      io_threads      = 16;     // parallel shard reads
    bool     direct_io       = true;   // read experts with O_DIRECT where the file system allows it
    bool     host_trunk_cache = true;  // keep streamed layers' trunk in host RAM instead of re-reading per token
    int      cpu_experts     = 0;      // 1 = compute experts that are not in VRAM on the CPU from host RAM
    int      trunk_dtype     = 0;      // 0 = BF16 as stored, 1 = int8 per row, 2 = MXFP4, for resident trunks and LM head (lossy)
    int      split_experts   = 1;      // with cpu_experts and several GPUs: run a layer's experts on all GPUs at once
    int      cpu_threads     = 0;      // threads for CPU experts (0 = all hardware threads)
    int      upload_per_layer = 0;     // with cpu_experts: experts per layer sent to the GPU for one use
    int      layers_per_device = 0;    // cap on layers per device in the resident layout (0 = fill by VRAM)
};

struct ErgoVramPlan {
    uint64_t vram_budget_bytes       = 0;
    uint64_t trunk_double_buf_bytes  = 0;
    uint64_t expert_staging_bytes    = 0;
    uint64_t lm_head_chunk_bytes     = 0;
    uint64_t kv_swa_bytes            = 0;
    uint64_t kv_global_bytes         = 0;
    uint64_t activations_bytes       = 0;
    uint64_t fixed_working_bytes     = 0;
    uint64_t vram_expert_cache_bytes = 0;
    int      vram_expert_cache_slots = 0;
    int      ram_expert_cache_slots  = 0;
    int      lm_head_chunk_rows      = 0;
    int      dense_ffn_chunk_rows    = 0;
    uint64_t total_planned_bytes     = 0;
    bool     fits                    = false;
    std::string reason;
};

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline ErgoVramPlan plan_ergo_vram(const ErgoConfig& cfg, const ErgoRuntimeOpts& opts) noexcept {
    ErgoVramPlan p{};
    p.vram_budget_bytes = opts.vram_budget_mib * 1024ULL * 1024ULL;

    const uint64_t H   = static_cast<uint64_t>(cfg.hidden_size);
    const uint64_t KV  = static_cast<uint64_t>(cfg.kv_dim());
    const uint64_t QKV = static_cast<uint64_t>(cfg.qkv_dim());
    const uint64_t Q   = static_cast<uint64_t>(cfg.q_dim());

    // 1. Double-buffered layer trunk (allows async H2D of layer L+1 while layer L computes).
    // Layer 0 dense FFN is streamed in chunks of dense_ffn_chunk rows (<= shared_intermediate_size)
    // so it reuses the exact same trunk buffer without extra peak VRAM.
    const int dense_chunk = std::clamp(opts.dense_ffn_chunk, 1024, std::max(1024, cfg.first_dense_intermediate_size));
    p.dense_ffn_chunk_rows = dense_chunk;
    const uint64_t dense_chunk_bytes =
        QKV * H * 2ULL + H * Q * 2ULL + 2ULL * static_cast<uint64_t>(dense_chunk) * H * 2ULL + 10ULL * H * 4ULL;
    const uint64_t single_trunk = align_up_u64(std::max(cfg.moe_trunk_layer_bytes(), dense_chunk_bytes), 4096ULL);
    p.trunk_double_buf_bytes = 2ULL * single_trunk;

    // 2. Active routed experts staging ring (2 x top_k slots for async overlap of cache misses).
    const uint64_t exp_bytes = align_up_u64(cfg.routed_expert_bytes(), 4096ULL);
    const int staging_slots = std::max(2, 2 * cfg.num_experts_per_tok);
    p.expert_staging_bytes = static_cast<uint64_t>(staging_slots) * exp_bytes;

    // 3. Chunked LM head (streams output.weight in chunks of lm_head_chunk_rows; double-buffered or single-chunk).
    const int chunk_rows = std::clamp(opts.lm_head_chunk, 1024, std::max(1024, cfg.vocab_size));
    p.lm_head_chunk_rows = chunk_rows;
    p.lm_head_chunk_bytes = align_up_u64(static_cast<uint64_t>(chunk_rows) * H * 2ULL, 4096ULL);

    // 4. Hybrid KV Cache:
    //    - SWA layers: fixed ring of local_attention_window tokens (constant even at 1M context!)
    //    - Global NoPE layers: max_seq_len tokens
    const uint64_t kv_elem_bytes = (opts.kv_dtype == KvDtype::FP8_E4M3) ? 1ULL : 2ULL;
    const uint64_t kv_scale_per_tok = (opts.kv_dtype == KvDtype::FP8_E4M3)
        ? (2ULL * static_cast<uint64_t>(cfg.num_key_value_heads) * sizeof(float))
        : 0ULL;
    const uint64_t kv_bytes_per_tok_layer = 2ULL * KV * kv_elem_bytes + kv_scale_per_tok;

    p.kv_swa_bytes = align_up_u64(
        static_cast<uint64_t>(cfg.num_swa_layers()) *
        static_cast<uint64_t>(cfg.local_attention_window) *
        kv_bytes_per_tok_layer, 4096ULL);
    p.kv_global_bytes = align_up_u64(
        static_cast<uint64_t>(cfg.num_global_layers()) *
        static_cast<uint64_t>(std::max(1, opts.max_seq_len)) *
        kv_bytes_per_tok_layer, 4096ULL);

    // 5. Activations, logits, attention scratch, and CUDA runtime headroom.
    const uint64_t act_est =
        (16ULL * H + QKV + static_cast<uint64_t>(cfg.first_dense_intermediate_size) +
         static_cast<uint64_t>(cfg.vocab_size) + static_cast<uint64_t>(cfg.num_experts) * 4ULL) * sizeof(float) +
        64ULL * 1024ULL * 1024ULL;  // 64 MiB workspace/runtime margin
    p.activations_bytes = align_up_u64(act_est, 4096ULL);

    p.fixed_working_bytes =
        p.trunk_double_buf_bytes +
        p.expert_staging_bytes +
        p.lm_head_chunk_bytes +
        p.kv_swa_bytes +
        p.kv_global_bytes +
        p.activations_bytes;

    if (p.fixed_working_bytes > p.vram_budget_bytes) {
        p.fits = false;
        p.total_planned_bytes = p.fixed_working_bytes;
        p.reason = "Fixed working set exceeds VRAM budget; reduce --ctx, use --kv-dtype fp8, or reduce --lm-head-chunk.";
        return p;
    }

    // 6. Fill remaining VRAM budget with Tier-0 Hot Expert LRU Cache (capped at total model experts).
    const uint64_t rem = p.vram_budget_bytes - p.fixed_working_bytes;
    const uint64_t total_model_experts =
        static_cast<uint64_t>(cfg.num_moe_layers()) * static_cast<uint64_t>(cfg.num_experts);
    const uint64_t max_vram_slots = (exp_bytes > 0) ? (rem / exp_bytes) : 0ULL;
    p.vram_expert_cache_slots = static_cast<int>(std::min<uint64_t>(max_vram_slots, total_model_experts));
    p.vram_expert_cache_bytes = static_cast<uint64_t>(p.vram_expert_cache_slots) * exp_bytes;

    // 7. Tier-1 Host RAM Expert LRU Cache slots.
    const uint64_t ram_bytes = opts.ram_budget_mib * 1024ULL * 1024ULL;
    const uint64_t max_ram_slots = (exp_bytes > 0) ? (ram_bytes / exp_bytes) : 0ULL;
    p.ram_expert_cache_slots = static_cast<int>(std::min<uint64_t>(max_ram_slots, total_model_experts));

    p.total_planned_bytes = p.fixed_working_bytes + p.vram_expert_cache_bytes;
    p.fits = (p.total_planned_bytes <= p.vram_budget_bytes);
    p.reason = "OK";
    return p;
}

inline bool load_ergo_config(const std::string& json_path, ErgoConfig& cfg, std::string& err) {
    std::ifstream f(json_path, std::ios::binary);
    if (!f) {
        err = "Cannot open config.json: " + json_path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();

    try {
        const ink2::JVal root = ink2::json_parse(text);
        auto get_i = [&](const char* k, int def) -> int {
            const auto* v = root.get(k);
            return (v && v->t == ink2::JVal::NUM) ? static_cast<int>(v->i()) : def;
        };
        auto get_f = [&](const char* k, float def) -> float {
            const auto* v = root.get(k);
            return (v && v->t == ink2::JVal::NUM) ? static_cast<float>(v->f()) : def;
        };
        auto get_b = [&](const char* k, bool def) -> bool {
            const auto* v = root.get(k);
            return (v && v->t == ink2::JVal::BOOL) ? v->bv() : def;
        };

        cfg.hidden_size                   = get_i("hidden_size", cfg.hidden_size);
        cfg.num_hidden_layers             = get_i("num_hidden_layers", cfg.num_hidden_layers);
        cfg.num_dense_blocks              = get_i("num_dense_blocks", cfg.num_dense_blocks);
        cfg.first_dense_intermediate_size = get_i("first_dense_intermediate_size", cfg.first_dense_intermediate_size);
        cfg.moe_intermediate_size         = get_i("moe_intermediate_size", get_i("intermediate_size", cfg.moe_intermediate_size));
        cfg.shared_intermediate_size      = get_i("shared_intermediate_size", cfg.shared_intermediate_size);
        cfg.num_experts                   = get_i("num_experts", cfg.num_experts);
        cfg.num_experts_per_tok           = get_i("num_experts_per_tok", cfg.num_experts_per_tok);
        cfg.num_attention_heads           = get_i("num_attention_heads", cfg.num_attention_heads);
        cfg.num_key_value_heads           = get_i("num_key_value_heads", cfg.num_key_value_heads);
        cfg.head_dim                      = get_i("head_dim", cfg.head_dim);
        cfg.local_attention_window        = get_i("local_attention_window", cfg.local_attention_window);
        cfg.global_attention_every_n      = get_i("global_attention_every_n_layers", cfg.global_attention_every_n);
        cfg.max_position_embeddings       = get_i("max_position_embeddings", cfg.max_position_embeddings);
        cfg.vocab_size                    = get_i("vocab_size", cfg.vocab_size);
        cfg.bos_token_id                  = get_i("bos_token_id", cfg.bos_token_id);
        cfg.eos_token_id                  = get_i("eos_token_id", cfg.eos_token_id);
        cfg.pad_token_id                  = get_i("pad_token_id", cfg.pad_token_id);

        cfg.rms_norm_eps                  = get_f("rms_norm_eps", cfg.rms_norm_eps);
        cfg.rope_theta                    = get_f("rope_theta", cfg.rope_theta);
        cfg.moe_routed_scaling_factor     = get_f("moe_routed_scaling_factor", cfg.moe_routed_scaling_factor);
        cfg.moe_expert_output_rms_norm    = get_b("moe_expert_output_rms_norm", cfg.moe_expert_output_rms_norm);
        cfg.tie_word_embeddings           = get_b("tie_word_embeddings", cfg.tie_word_embeddings);

        cfg.is_mxfp4 = false;
        if (const auto* qc = root.get("quantization_config"); qc && qc->t == ink2::JVal::OBJ) {
            if (const auto* qm = qc->get("quant_method"); qm && qm->t == ink2::JVal::STR) {
                cfg.is_mxfp4 = (qm->str() == "mxfp4");
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("config.json parse error: ") + e.what();
        return false;
    }
}

inline std::string format_vram_plan(const ErgoConfig& cfg, const ErgoRuntimeOpts& opts, const ErgoVramPlan& p) {
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    std::ostringstream os;
    char buf[2048];
    std::snprintf(buf, sizeof(buf),
        "Ergo 12GB-VRAM Plan (%dL = %d dense + %d MoE, H=%d, E=%d top-%d, %s):\n"
        "  VRAM budget           : %8.1f MiB (%5.2f GiB)\n"
        "  Trunk double-buffer   : %8.1f MiB (2 layers overlapped DMA)\n"
        "  Expert miss staging   : %8.1f MiB (%d slots x %.2f MiB)\n"
        "  LM head chunk buffer  : %8.1f MiB (%d vocab rows/chunk)\n"
        "  KV cache (SWA-%d x%d) : %8.1f MiB (%s, constant up to 1M ctx)\n"
        "  KV cache (Global x%d) : %8.1f MiB (%s @ %d ctx)\n"
        "  Activations + scratch : %8.1f MiB\n"
        "  ------------------------------------------------------------\n"
        "  Fixed working set     : %8.1f MiB (%5.2f GiB)\n"
        "  Tier-0 VRAM LRU cache : %8.1f MiB (%d hot experts resident)\n"
        "  Tier-1 Host RAM LRU   : %8.1f MiB (%d hot experts in RAM)\n"
        "  TOTAL PLANNED VRAM    : %8.1f MiB (%5.2f GiB) -> %s\n",
        cfg.num_hidden_layers, cfg.num_dense_blocks, cfg.num_moe_layers(),
        cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok,
        cfg.is_mxfp4 ? "MXFP4" : "BF16",
        mib(p.vram_budget_bytes), mib(p.vram_budget_bytes) / 1024.0,
        mib(p.trunk_double_buf_bytes),
        mib(p.expert_staging_bytes), std::max(2, 2 * cfg.num_experts_per_tok), mib(cfg.routed_expert_bytes()),
        mib(p.lm_head_chunk_bytes), p.lm_head_chunk_rows,
        cfg.local_attention_window, cfg.num_swa_layers(), mib(p.kv_swa_bytes),
        opts.kv_dtype == KvDtype::FP8_E4M3 ? "FP8" : "FP16",
        cfg.num_global_layers(), mib(p.kv_global_bytes),
        opts.kv_dtype == KvDtype::FP8_E4M3 ? "FP8" : "FP16", opts.max_seq_len,
        mib(p.activations_bytes),
        mib(p.fixed_working_bytes), mib(p.fixed_working_bytes) / 1024.0,
        mib(p.vram_expert_cache_bytes), p.vram_expert_cache_slots,
        static_cast<double>(opts.ram_budget_mib), p.ram_expert_cache_slots,
        mib(p.total_planned_bytes), mib(p.total_planned_bytes) / 1024.0,
        p.fits ? "FITS" : p.reason.c_str());
    os << buf;
    return os.str();
}

}  // namespace strata::ergo
