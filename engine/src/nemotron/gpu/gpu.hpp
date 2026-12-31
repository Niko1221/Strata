// gpu: the first CUDA decode path for Nemotron 3.5 Lightning.
// src/nemotron/nemotron_gpu.hpp - the first CUDA decode path for Nemotron 3.5 Lightning.
// Dense matrices and expert slices go through strata_kernels's native_mmvq (quantized weights live in VRAM),
// the MoE experts sit in an LRU slot cache (host mmap -> VRAM), attention runs as three small CUDA kernels over an
// fp16 K/V cache; RMSNorm, the Mamba-2 conv/scan and the MoE bookkeeping stay on the CPU.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "geometry/geometry.hpp"
#include "weights/weights.hpp"

namespace strata::nemotron {

class GpuForward {
public:
    GpuForward();
    ~GpuForward();
    GpuForward(const GpuForward&) = delete;
    GpuForward& operator=(const GpuForward&) = delete;

    /// Caps the prefill batch (the batch buffers and the slot budget follow it); call before init().
    void set_batch_cap(int n);
    /// Uploads the dense weights, allocates the K/V cache for max_ctx tokens and the expert slots.
    bool init(const Geometry& g, const Weights& w, int64_t max_ctx, double vram_fraction, std::string& err);
    void reset();
    /// Re-allocates the batch buffers for a new batch cap and re-budgets the expert slots from the free VRAM
    /// (a small cap after the prefill leaves room for many more slots: the per-token decode does not use them).
    void resize_batch(int n);
    /// Saves the recurrent (mamba) state after the first n tokens and those tokens: the next request that starts
    /// with the same token prefix resumes from here instead of re-reading its whole prompt.
    void save_prefix_snapshot(const int32_t* tokens, int64_t n);
    /// Restores the snapshot when tokens[0..n) equals the saved prefix; returns n (the new pos) or 0.
    int64_t try_resume_prefix(const int32_t* tokens, int64_t n);
    /// NEMO-REUSE (STRATA_NEMO_REUSE_V2): resume a chat request from a device-resident slot at the longest
    /// user-turn boundary row that is an exact prefix of the new prompt. Returns the position to continue reading
    /// from, or -1 when no slot matches and the caller reloads everything.
    int64_t try_resume_chat(const std::vector<int32_t>& prompt);
    /// Saves the live conv/ssm state (device-to-device) plus ids[0..n) - the request rendered up to its last user
    /// turn - into the ring's next slot; n must be the position the saved state stands at.
    void save_chat_slot(const int32_t* ids, int64_t n);
    /// After a request wrote KV rows [start, fw.pos()): drop every other slot whose boundary row reaches past
    /// start and diverges from prompt - their KV prefix was overwritten with different tokens.
    void invalidate_reuse(const std::vector<int32_t>& prompt, int64_t start);
    /// One token through the trunk; fills logits() [n_vocab].
    void step(int32_t token);
    /// Batched prefill: up to 8 tokens at a time through the trunk (logits() is the last token's).
    void step_many(const int32_t* tokens, int n);
    /// Whole-prompt prefill: chunk-sequential, or (STRATA_NEMOTRON_BAND=<chunks>) band-major, which streams the
    /// expert weights once per band instead of once per chunk. Prints per-chunk/band measures when timing.
    void prefill(const int32_t* tokens, int64_t n, bool timing);
    /// Multi-sequence slots (STRATA_NEMOTRON_SEQS): prefill a prompt into slot s from a clean sequence state.
    void prefill_seq(int s, const int32_t* tokens, int64_t n);
    /// One decode step for n slots (slots[i] is the slot of row i; the per-slot positions are kept); the logits
    /// of row i are batch_logits()[i*n_vocab, (i+1)*n_vocab).
    void step_batch(const int32_t* tokens, const int* slots, int n);
    const std::vector<float>& batch_logits() const;
    int n_seqs() const;

    const std::vector<float>& logits() const { return logits_; }
    const std::vector<float>& hidden() const;
    /// True when the GGUF carries the nextn (MTP) block and its weights were loaded.
    bool has_nextn() const;
    /// MTP draft: one pass of the nextn block on (token, the trunk hidden state of the last step or of the
    /// last row of the last step_many/prefill) and the argmax of its logits - the predicted next token.
    /// Uses the per-step scratch; the trunk KV cache and the mamba state are not modified.
    int32_t nextn_draft(int32_t token);
    /// step_many that also keeps the logits of every row (row i at [i*n_vocab, (i+1)*n_vocab) in verify_logits()).
    void step_many_verify(const int32_t* tokens, int n);
    /// The logits of each row of the last step_many_verify.
    const std::vector<float>& verify_logits() const;
    /// One-step rollback snapshot of the mamba conv/ssm state (device scratch): call before a speculative verify.
    void save_verify_state();
    /// Restores that snapshot and the position: the KV rows past it are overwritten by the next step.
    void restore_verify_state();
    int64_t pos() const { return pos_; }
    int batch_cap() const { return batch_cap_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t slot_count() const { return slots_; }
    double last_step_ms() const { return last_step_ms_; }
    std::string vram_report() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    /// Layer-major sweep of a band of chunks; false when the band stream does not fit, so the caller falls back.
    bool prefill_band(const int32_t* tokens, int64_t n, int band, bool timing);
    int batch_cap_ = 0;
    std::vector<float> logits_;
    int64_t pos_ = 0;
    uint64_t hits_ = 0, misses_ = 0, slots_ = 0;
    double last_step_ms_ = 0.0;
};

/// Diagnostic micro-benchmark (--bench-gpu): mmvq ncols=1/8, quantize, H2D from pageable/pinned memory.
void gpu_microbench(const Geometry& g, const Weights& w, int iters);

}  // namespace strata::nemotron
