#pragma once
// Run DFly proposal, target verification and rollback against one shared target cache.
#include "strata/hy4flash_gguf/cost_learner.hpp"
#include "strata/hy4flash_gguf/dfly.hpp"
#include "strata/hy4flash_gguf/dfly_policy.hpp"
#include "strata/hy4flash_gguf/forward.hpp"
#include "strata/hy4flash_gguf/sampler.hpp"
#include "strata/hy4flash_gguf/suffix_sam.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::hy4_flash {

struct Geometry;
struct KvCache;
struct DenseResidency;

struct DflyStats {
    // Rounds with kv > 0 drafts verified whose verify and rewind completed (the acceptance rate's definition).
    long rounds = 0, offered = 0, accepted = 0, round_outputs = 0;
    long drafted = 0;      ///< drafts proposed; more than `offered` when the confidence gate cut a verify
    long gated = 0;        ///< rounds whose verify the confidence gate cut below the drafts (kv < k)
    long ar_steps = 0;     ///< one-row verifies: k = 0 by budget, by the engaged boundary or after a
                           ///< fallback, or kv = 0 by the window
    long fallbacks = 0;    ///< proposals that came back safe_fallback
    long kv0_chosen = 0;   ///< of `ar_steps`: k > 0 drafts were made and the window verified none
    long suffix_proposed = 0;  ///< Plan 2 E2-E4: tokens proposed by zero-VRAM SuffixLookupDrafter
    long suffix_accepted = 0;  ///< Plan 2 E2-E4: suffix-proposed tokens accepted losslessly
    std::vector<long> k_rounds;                ///< committed rounds by the kv they verified (0..kMaxK)
    std::vector<long> reach, hit;              ///< per draft position: compared, matched
    std::map<std::pair<int, int>, long> kr;    ///< (kv, r) of each counted round
    double prefill_ms = 0, decode_ms = 0, propose_ms = 0, verify_ms = 0;
};

enum class DflyFinish { stop, length, nonfinite, cancel, error, restart_worker };
const char* dfly_finish_name(DflyFinish f);

/// What one process keeps across requests: the drafter and the two capture buffers.
struct DflyRuntime {
    DflyDrafter drafter;
    DflyCapture tail;      ///< one row, the prompt's last position
    DflyCapture win;       ///< up to kMaxK + 1 rows, a verify window
    /// Stage W2 / T1.4: 128K Incremental Suffix-SAM + polynomial numeric + lazy shadow drafter (0 B VRAM).
    SuffixSamDrafter suffix;
    /// Per-context-bucket trimmed-mean CostLearner (0..6K, 6K..24K, 24K+).
    CostLearner cost_learner;
    /// The confidence window's measured cost of a round minus its proposal, by kv. It describes the card, so
    /// requests share it.
    DflyWindowCosts verify_costs;
    /// false after a failure (`dfly_generate` reset the target to 0, or the worker must restart). A request
    /// then needs `cache.len == 0`; a caller that has put the cache back into a known state some other way
    /// (serve restoring a parked conversation whole) may set it true again.
    bool trusted = true;
};
/// Allocate the two captures (every sparse block's selection is kept; the drafter picks its five by block id).
bool dfly_runtime_init(DflyRuntime& rt, const Geometry& g, std::string& err);

struct DflyRequest {
    const std::vector<int32_t>* prompt = nullptr;
    int max_new = 1;
    int k_max = DflyDrafter::kMaxK;
    /// OPT-IN: how many of the k drafts a round verifies (dfly_policy.hpp). The output is the same for every
    /// choice; only the speed differs. fixed: all of them, every round.
    DflyWindow window = DflyWindow::fixed;
    const std::vector<int32_t>* stop_tokens = nullptr;
    /// The plain path's sampler settings, any of them. Used to build a host `Sampler` when `pick` is empty.
    SamplerConfig sampler;
    /// Sample the first token from the prompt's last row and subsequent tokens from verification rows.
    std::function<int64_t(const float* row, const std::vector<int32_t>& history)> pick;
    /// The rows `pick` and `emit` are given live on the device (`ForwardOptions::device_logits_out`) and
    /// are valid until the next pass; false: host copies.
    bool device_logits = false;
    /// True iff `emit` reads its `const float* row` argument (e.g. `HY4_FLASH_LOGITS_DIR`); when false,
    /// greedy rounds use single-launch GPU argmax+accept (C8/C11) with zero full-vocab D2H logits copy!
    bool emit_uses_logits = false;
    /// The final prompt row supplies the first token's logits.
    bool tail_last_row_only = false;
    std::string draft_path;                                      ///< loaded and bound after the first prefill (empty = standalone suffix-only E2)
    /// Plan 2 E2-E4: enable zero-VRAM suffix lookup drafter (chained after DFly2.1 or standalone when draft_path is empty).
    bool enable_suffix = false;
    /// Plan 2 E3: max copy verify span (up to 32 tokens, verified in <= 8-row GPU graph chunks).
    int suffix_copy_max = 16;
    /// Plan 2 E4: optional predicted output tokens (e.g. OpenAI `prediction` field) seeded into suffix drafter.
    const std::vector<int32_t>* prediction = nullptr;
    /// C6: Optional tokenizer digit '0' token ID + shadow codec for SuffixSamDrafter numeric/JSON/diff helpers.
    int32_t vocab_digit0_id = -1;
    SuffixShadowCodec suffix_codec{};
    bool has_suffix_codec = false;
    /// T1.1 / 18A: optional picture prompt for multimodal GENI prefill + scalar RoPE position offset
    /// (`pos_rope = a + rope_delta + j`) for post-image multimodal text decode!
    VisionPrompt* picture = nullptr;
    int32_t rope_delta = 0;
    /// One committed token and the target logits row it was picked from (see `device_logits`). false: the
    /// caller wants to stop.
    std::function<bool(int32_t, const float*)> emit;
    /// Checked between prompt chunks and at each commit boundary; true ends the request with `cancel`.
    std::function<bool()> should_stop;
    /// After each whole prompt chunk before the last: the positions now in the cache and the prompt's length.
    std::function<void(int, int)> on_prompt_chunk;
    /// C1: Optional system-prompt checkpoint boundary (aligned to kpool, > reuse and < prompt.size()).
    int system_checkpoint_pos = 0;
    /// C1: Called right after prefilling up to `system_checkpoint_pos` so the server can snapshot SWA rings.
    std::function<void(int)> on_system_checkpoint;
    /// C1: Called right after the prompt's final chunk finishes prefilling (at `cache.len == N`), before decode.
    std::function<void(int)> on_prefill_done;
};

/// Reuse only a pool-aligned prefix shorter than the prompt. Replay the final prompt token to obtain its
/// prediction.
DflyFinish dfly_generate(const std::string& gguf, const Geometry& g, const std::string& pack,
                         const ForwardOptions& fo, DenseResidency& dense, KvCache& cache, DflyRuntime& rt,
                         const DflyRequest& req, std::vector<int32_t>& produced, DflyStats& st, std::string& err);

/// Zero-env Stage W2 DFly telemetry counters (SuffixSamDrafter 128K + CostLearner + T>0 survival).
struct DflyV2Telemetry {
    std::uint64_t sam128k_queries = 0;
    std::uint64_t sam128k_hits = 0;
    std::uint64_t cost_learner_rounds = 0;
    std::uint64_t t_cal_updates = 0;
};
DflyV2Telemetry dfly_v2_telemetry() noexcept;

}  // namespace strata::hy4_flash
