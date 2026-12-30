#pragma once
// The DFly drafter reads hidden states and sparse selections from five target layers.

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::hy4_flash {

struct Geometry;
struct KvCache;
struct DenseResidency;
struct DflyCapture;

enum class DflyResult {
    ok,              ///< k ids in the vocab; the stream drained; writes only in [a, a+w) of the five layers
    safe_fallback,   ///< drained, prefix and counters untouched, nothing pending: run a one-token step instead
    abort_request,   ///< the state cannot be trusted (or a precondition failed): dfly_abort_reset
    restart_worker   ///< the CUDA context cannot be trusted: exit the worker
};
const char* dfly_result_name(DflyResult r);

/// A read-only view of one row of a COMPLETED capture. Borrows the capture's device buffers; becomes stale as
/// soon as the capture is filled again, which `propose` detects through `generation`.
struct DflyContext {
    int source_pos = -1;                  ///< the position the row came from; must be the anchor's minus one
    const float* hidden = nullptr;        ///< device [n_embd], after the target's output_norm
    std::array<const int32_t*, 5> sel{};  ///< device [n_sel] per drafter layer; null when not engaged
    int n_sel = 0;
    bool engaged = false;                 ///< the selection was in force for the source row
    const DflyCapture* owner = nullptr;
    uint64_t generation = 0;
};

/// Row `row` of `cap`, with the selection of each of `layers` found BY BLOCK ID in `cap.sel_blocks` (never by
/// its position in that list). False when the capture is not valid or does not hold one of the layers.
bool dfly_context_from_capture(const DflyCapture& cap, int row, const std::array<int, 5>& layers,
                               DflyContext& out, std::string& err);

class DflyDrafter {
public:
    static constexpr int kLayers = 5;
    static constexpr int kMaxK = 7;   ///< DFly2.1 block_size=8 (anchor + up to 7 draft candidates; also supports DFly2.0 k<=5)

    DflyDrafter();
    ~DflyDrafter();
    DflyDrafter(const DflyDrafter&) = delete;
    DflyDrafter& operator=(const DflyDrafter&) = delete;

    /// Read and check the file (schema v1: keys, 92 tensor names, shapes and types) against the target's
    /// geometry, and upload the weights. No target state is touched.
    bool load(const std::string& path, const Geometry& target, std::string& err);

    struct BindOptions {
        /// Reverse target layers only for the drafter self-test's negative control.
        bool reverse_layers = false;
    };
    /// Borrow E/O from `res` (after a whole pass with logits) and the KV of `cache`; compute E(MASK); allocate
    /// the scratch for `cache.max_tokens`. `res` and `cache` must outlive the binding.
    bool bind(const DenseResidency& res, KvCache& cache, std::string& err);
    bool bind(const DenseResidency& res, KvCache& cache, std::string& err, const BindOptions& o);
    /// Drop the borrowed pointers and the scratch. Call before the residency or the cache goes away.
    void unbind();

    /// Propose `k` (0..kMaxK) tokens after `anchor`, which sits at position `a` == `cache.len`. `draft` and
    /// `confidence` take k entries. `confidence` is read only by `--draft-window confidence` (dfly_policy.hpp),
    /// which decides from it how many of the drafts the verify takes.
    /// Optional `rope_delta` shifts RoPE positions (`d_pos_rope[j] = a + rope_delta + j`) while keeping KV slot
    /// and sparse indexer positions unshifted (`a + j`) for post-image multimodal text continuations (T1.1).
    DflyResult propose(int32_t anchor, int a, const DflyContext& ctx, int k, int32_t* draft, float* confidence,
                       std::string& err, int rope_delta = 0);

    /// T2.2 Dynamic Active-Vocab Shortlist hooks (no-op when shortlist is inactive).
    void reset_shortlist_for_prompt(const int32_t* prompt, std::size_t n_prompt);
    void observe_output_tokens(const int32_t* tokens, std::size_t n_tokens);
    void observe_round_outcome(int kv, int accepted);

    /// A successful proposal (a, w) that the same-window verify has not consumed yet. `w` is the rows the
    /// proposal wrote, [a, a+w) of the five layers.
    struct Pending {
        bool active = false;
        int a = 0, w = 0;
        uint64_t generation = 0;
    };
    const Pending& pending() const;
    void drop_pending();
    /// Verify a prefix of the pending proposal from the same anchor and cache state.
    bool consume_pending(int a, int verify_w, uint64_t generation, std::string& err);

    bool loaded() const;
    bool bound() const;
    const std::array<int, 5>& target_layers() const;   ///< as bound (reversed under the negative control)
    int max_drafts() const;
    int schema_version() const;
    int mask_id() const;
    int vocab() const;
    std::size_t weight_bytes() const;
    std::size_t scratch_bytes() const;
    bool iq4_nl_active() const;
    std::size_t vram_saved_bytes() const;
    double load_ms() const;
    int shortlist_size() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

/// Zero-env telemetry counters for DFly2.1 Head Turbo v3 (ARCH-13).
struct DflyTurboV3Stats {
    int iq4_nl_active = 0;
    double vram_saved_mib = 0.0;
    double load_ms = 0.0;
    uint64_t rv512_hits = 0;
    uint64_t engaged0_clamp_hits = 0;
    uint64_t suffix_bypass_rounds = 0;
    int capture_blocks = 0;
    uint64_t think_gate_updates = 0;
    uint64_t answer_gate_updates = 0;
    int shortlist_k = 0;
    uint64_t shortlist_tier0_hits = 0;
    uint64_t shortlist_tier1_fallbacks = 0;
    uint64_t rope_delta_rounds = 0;
    uint64_t lm2bit_rounds = 0;
};
DflyTurboV3Stats dfly_turbo_v3_stats() noexcept;
void dfly_turbo_v3_stats_reset() noexcept;
void dfly_turbo_v3_record_loop_stats(uint64_t suffix_bypass_delta, int capture_blocks,
                                     uint64_t think_updates_delta, uint64_t answer_updates_delta) noexcept;

}  // namespace strata::hy4_flash
