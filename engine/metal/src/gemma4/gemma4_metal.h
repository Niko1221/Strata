// metal/src/gemma4/gemma4_metal.h - Gemma 4 26B-A4B-IT Metal engine (resident GGUF & SSD ExpertStream).
//
// Single session, no batch, no MTP.  The arithmetic follows
// engine/third_party/strata-llama/src/models/gemma4.cpp exactly (read as the spec,
// never linked): sqrt(hidden) embedding scale, FP32 RMSNorm with eps 1e-6 and the
// GGUF weight as-is, 16 Q heads with learned Q/K norms, V from the raw K projection
// with an unweighted norm, scale-1.0 causal GQA, partial NEOX RoPE by absolute
// position (sliding layers base 10000 n_rot 256; full layers base 1000000 with the
// rope_freqs proportional factors n_rot 128), F16 KV caches (sliding layers a 1024-row
// ring, full layers ctx rows), shared + routed (top-8 of 128, renormalized softmax)
// GELU-tanh FFNs with per-expert down scales, and 30*tanh(logit/30) on the tied head.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::metal_gemma4 {

struct Options {
    int ctx = 8192;             // max positions, 1..262144 (never claim 262K tested)
    bool silent = false;
    bool stream = false;        // SSD expert arena (engine/stream.h); else resident
    double arena_gb = -1.0;     // arena budget in GiB (<= 0: auto from free memory)
    bool cpu_ref = false;       // --cpu-ref: keep the CPU reference path (parity baseline); default is Metal dispatch
    std::string profile_path;   // STRP v1 expert profile (strictly validated)
    int q_trace_layer = -1;     // diagnostic-only raw Q trace; disabled when negative
    std::string q_trace_prefix;
};

struct StreamStats {
    bool streamed = false;
    bool using_contig = false;
    uint64_t dense_bytes = 0;
    uint64_t arena_bytes = 0;
    uint64_t reads = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t pre_hits = 0;
    uint64_t pre_issued = 0;
    uint64_t bytes_read = 0;
};

class Gemma4MetalEngine {
public:
    Gemma4MetalEngine();
    ~Gemma4MetalEngine();

    // Opens the GGUF, parses and gate-checks the Gemma4 layout (anything that is not
    // the 26B-A4B-IT geometry fails here, before READY, naming the key or tensor),
    // then sets up resident buffers or the SSD arena.  False: err explains why.
    bool open(const std::string& gguf_path, const Options& opt, std::string& err);
    void reset();

    // Runs ids[0..n_tok) (1 <= n_tok <= 32) at the current position. use_q_mm
    // opts into dense-MM for attn_q only; otherwise prompt and decode use GEMV.
    // Decode callers always pass false.
    bool forward_chunk(const int32_t* ids, int n_tok, bool need_logits, bool use_q_mm,
                       const float*& logits_out, std::string& err);

    int pos() const;
    int64_t n_vocab() const;
    int64_t n_embd() const;
    StreamStats stream_stats() const;
    bool save_expert_profile(const std::string& path, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::metal_gemma4
