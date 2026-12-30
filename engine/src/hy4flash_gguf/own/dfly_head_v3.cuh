#pragma once
// Cleanroom DFly2.1 Head Turbo v3 CUDA kernels & 2-Tier Active-Vocab Shortlist builder:
//   1. Batched 3-pass 11+11+10-bit radix Top-N (rv = 512) candidate gather with integrated nonfinite check
//      and optional shortlist row-ID remapping (fully CUDA-Graph capturable).
//   2. Single-CTA 512-thread `fused_lc_out_cand512_argmax_k` (233x less lc_out HBM bandwidth: 109.7 MiB ->
//      0.47 MiB/round, zero global atomics, outputs optional top1-top2 margin for Tier-0 shortlist gating).
//   3. IQ4_NL split logit-correction SwiGLU kernels (`dfly_lc_gate_up_h_batch_iq4nl` +
//      `dfly_lc_gate_up_e_swiglu_iq4nl`) preserving h-batching & fused_quant_lc_down_k under Hybrid IQ4_NL.
//   4. 2-Tier Dynamic Active-Vocab Shortlist (`DflyActiveVocabShortlist`: BPE frequency core + Hy4.1 control
//      tokens + prompt unique IDs + recent output ring, 0 B extra weight VRAM via bf16_gemv_r4_indexed).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::hy4_flash::own {

inline constexpr int kDflyCandRv = 512;

/// Batched Top-N (`n_cand <= 512`) radix gather from `base_logits` (`[ncols, n_rows]`).
/// - `row_ids`: optional `[n_rows]` vocab-ID table (nullptr => identity `0..n_rows-1`).
/// - `cand_ids`: device `[ncols, n_cand]` output vocab IDs (-1 for padded entries if `n_rows < n_cand`).
/// - `cand_base`: device `[ncols, n_cand]` output base logits corresponding to `cand_ids`.
/// - `slot_nonfinite`: device `[ncols]` output flags (1 if any NaN/Inf appeared in that slot's row).
/// Fully CUDA-Graph capturable, zero allocations, 0 B register spills.
bool dfly_topn512_gather(const float* base_logits, const std::int32_t* row_ids,
                         int n_rows, int ncols, int n_cand,
                         std::int32_t* cand_ids, float* cand_base,
                         std::uint32_t* slot_nonfinite, void* stream);

/// Single-CTA 512-thread rank-128 Q8_0 `lc_out` candidate scorer + argmax + nonfinite + optional top-2 margin.
/// Evaluates ONLY the `n_cand` (512) candidate rows in `cand_ids[0..n_cand-1]` (`69.6 KiB` L2-resident read
/// vs `15.67 MiB` full vocab scan = 233x reduction!), fusing `base + slot_scale[slot_idx] * dot(lc_delta, lc_out)`.
/// - `slot_nonfinite`: device pointer to this slot's 1-word nonfinite flag from `dfly_topn512_gather` (may be null).
/// - `out_margin`: optional device float receiving `(top1_val - top2_val)` (for Tier-0 shortlist gating on slot 0).
/// - `out_flags`: device `[nonfinite_blocks]` receiving nonfinite indicator in `out_flags[0]` (rest cleared to 0).
bool dfly_lc_out_cand512_argmax(const std::int32_t* cand_ids, const float* cand_base,
                                const char* w_lc_out_q8, const float* lc_delta,
                                const float* slot_scale, int slot_idx, int vocab, int n_cand,
                                const std::uint32_t* slot_nonfinite,
                                std::int32_t* out_id, float* out_margin,
                                std::uint32_t* out_flags, int nonfinite_blocks, void* stream);

/// Batched h-half (`[0..n)`) IQ4_NL gate+up projection across `k` draft slots into `acc_h` (`[k, n_corr, 64]`).
bool dfly_lc_gate_up_h_batch_iq4nl(const char* w_gate_iq4, const char* w_up_iq4,
                                   const char* x_h_q8, std::size_t x_stride,
                                   int n, int n_corr, int k, float* acc_h, void* stream);

/// Sequential e-half (`[n..2n)`) IQ4_NL gate+up + fused SwiGLU into `h_out[0..n_corr-1]`.
bool dfly_lc_gate_up_e_swiglu_iq4nl(const char* w_gate_iq4, const char* w_up_iq4,
                                    const char* x_e_q8, const float* acc_h_step,
                                    float* h_out, int n, int n_corr, void* stream);

/// Coalesced GPU row-gather packing `n_rows` active rows (by `row_ids[0..n_rows-1]`) from a quantized
/// `output.weight` matrix (`[vocab, row_bytes]`) into contiguous `dst_weights` (`[n_rows, row_bytes]`).
bool dfly_gather_weight_rows(const void* src_weights, const std::int32_t* row_ids,
                             int n_rows, int vocab, std::size_t row_bytes,
                             void* dst_weights, void* stream);

/// W2-3: 94.03 MiB 2-Bit Lloyd-Max `DFly2.1` LM-Head Shortlist (`34 B / 128 weights` = `2.125 bpw`,
/// 7.53x smaller than BF16, 4.0x smaller than Q8_0, 3.1x smaller than Q6_K).
/// Centroids `{-10, -3, +3, +10}` decoded in 1 cycle via `__byte_perm(0x0A03FDF6u, 0, sel)` + `__dp4a`.
struct alignas(2) DflyLm2BitBlock {
    std::uint8_t q[32];      ///< 128 x 2-bit codes (4 codes per byte)
    std::uint16_t scale_f16; ///< FP16 scale * 0.1 (so integer dot * scale_f16 * da == exact dot)
};
static_assert(sizeof(DflyLm2BitBlock) == 34, "DflyLm2BitBlock must be 34 B (94.03 MiB for 120832x3072)");

constexpr std::size_t dfly_lm2bit_bytes(int n_in, int vocab) noexcept {
    return static_cast<std::size_t>(vocab) * static_cast<std::size_t>(n_in / 128) * sizeof(DflyLm2BitBlock);
}

/// True for `output.weight` GGUF types supported by W2-3 2-bit pack + exact top-512 rescore (BF16=30, Q8_0=8, Q6_K=14).
constexpr bool dfly_lm2bit_supported(int output_type) noexcept {
    return output_type == 30 || output_type == 8 || output_type == 14;
}

/// Load-time GPU packer (< 0.5 ms): packs BF16, Q8_0, or Q6_K `output.weight` into `DflyLm2BitBlock`.
bool dfly_lm2bit_pack_gpu(int output_type, const void* src_weights, DflyLm2BitBlock* dst_blocks,
                          int n_in, int vocab, void* stream);

/// Full-vocab 2-bit Lloyd-Max screening GEMV (`94 MiB` read for `ncols = 1..8`) -> `scores[ncols, vocab]`.
bool dfly_lm2bit_screen(const DflyLm2BitBlock* w_2bit, const void* x_q8, float* scores,
                        int n_in, int vocab, int ncols, void* stream);

/// Exact full-precision (`BF16`, `Q8_0`, or `Q6_K`) rescore ONLY on the `n_cand` (`<= 512`) selected rows
/// in `cand_ids[ncols, n_cand]` (`1.3-3.0 MiB` read vs `295-708 MiB` full vocab!), overwriting `cand_base`.
bool dfly_lm2bit_rescore_exact(int output_type, const void* src_weights,
                               const float* h_f32, const void* x_q8,
                               const std::int32_t* cand_ids, float* cand_base,
                               int n_in, int vocab, int ncols, int n_cand, void* stream);

/// Host-side dynamic active-vocab shortlist builder for T2.2 (`K_short` in {8192, 16384}).
/// Builds a deduplicated, sorted-friendly list of `K_short` distinct token IDs:
///   - Static top-frequency BPE merge core `[0 .. K_static - 65]`
///   - Hy4.1 special/control tokens `[120000 .. 120063]` (incl. `<think:opensource>` 120029, `</think:opensource>` 120030)
///   - Prompt unique tail IDs (up to `prompt_cap`, scanning most-recent first)
///   - Rolling recent output ring (up to `ring_cap` newly generated out-of-core IDs)
///   - Remaining capacity filled sequentially with next highest-frequency BPE IDs (zero duplicates, zero wasted rows).
class DflyActiveVocabShortlist {
public:
    static constexpr int kSpecialBegin = 120000;
    static constexpr int kSpecialCount = 64;   // 120000..120063 covers BOS/EOS/EOT/MASK/think/tool_call
    static constexpr int kMaxShortlist = 16384;

    void configure(int vocab_size, int k_short);
    void reset_for_prompt(const std::int32_t* prompt, std::size_t n_prompt);
    bool observe_output_tokens(const std::int32_t* tokens, std::size_t n_tokens);

    int vocab() const noexcept { return vocab_; }
    int size() const noexcept { return k_short_; }
    bool dirty() const noexcept { return dirty_; }
    void clear_dirty() noexcept { dirty_ = false; }
    const std::vector<std::int32_t>& ids() const noexcept { return ids_; }
    int dynamic_count() const noexcept { return dynamic_count_; }

private:
    void rebuild_locked();

    int vocab_ = 0;
    int k_short_ = 0;
    int k_static_ = 0;
    int prompt_cap_ = 0;
    int ring_cap_ = 0;
    int dynamic_count_ = 0;
    bool dirty_ = false;
    std::vector<std::int32_t> prompt_dyn_;
    std::vector<std::int32_t> ring_dyn_;
    std::size_t ring_head_ = 0;
    std::vector<std::int32_t> ids_;
    std::vector<std::uint8_t> seen_;
};

/// Zero-env dispatch telemetry for DFly Head Turbo v3 kernels.
struct DflyHeadV3Stats {
    std::uint64_t rv512_gather_calls = 0;
    std::uint64_t rv512_lc_cand_calls = 0;
    std::uint64_t iq4_lc_split_calls = 0;
    std::uint64_t lm2bit_screen_calls = 0;
    std::uint64_t lm2bit_rescore_calls = 0;
};
DflyHeadV3Stats dfly_head_v3_stats() noexcept;
void dfly_head_v3_stats_reset() noexcept;

}  // namespace strata::hy4_flash::own
