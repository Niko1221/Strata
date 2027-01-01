// Cleanroom multi-tenant scheduling, mixed-tenant speculative batch isolation,
// and stack-resident runaway repetition loop guard for strata-dsv41.
#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#undef min
#pragma push_macro("max")
#undef max

#include "strata/execution/compiled_backend.hpp"
#include "strata/execution/engine_builder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::ds4::sched {

// The request-ID protocol can advance several groups in one scheduler tick.
// The loaded model can hold fewer sequences than requested after a memory
// limit or tight-VRAM adjustment. A strict request must fail before READY.
inline constexpr int max_conversations = 8;

inline constexpr execution::Backend serve_backend() noexcept {
    const auto b = execution::compiled_backend();
    return b == execution::Backend::cpu ? execution::Backend::cuda : b;
}

inline execution::ExecutionSchedule serve_schedule(execution::Backend backend, int requested,
                                                    int loaded, int verify_rows) {
    if (backend == execution::Backend::cpu) {
        execution::ExecutionSchedule fail{};
        fail.error = "DeepSeek-V4.1 requires a GPU backend";
        return fail;
    }
    execution::ExecutionCapabilities caps{};
    caps.backend = backend;
    caps.max_sequences = (std::min)(loaded, max_conversations);
    caps.max_decode_rows = verify_rows;
    caps.max_verify_rows = verify_rows;
    caps.split_windows = true;
    // DeepSeek compressed KV is kKvFp4 (INFO kv=fp4; local window ring win is kKvFp8).
    caps.kv = memory::KvFormat::CompressedLatentFp4;
    // DeepSeek speculation is strictly opportunistic (falls back to plain decode or
    // splits mixed batches rather than requiring spare verify rows at admission).
    caps.draft_reservation = execution::SpeculationReservation::opportunistic_spare_rows;
    caps.features.private_state = true;
    caps.features.cancel = true;
    caps.features.sampling = true;

    execution::ExecutionRequest req{};
    req.backend = backend;
    req.sequences = requested;
    req.kv = memory::KvFormat::CompressedLatentFp4;
    req.required.cancel = requested > 1;
    req.required.sampling = true;
    return execution::EngineBuilder{}.with_capabilities(caps).build_schedule(req, verify_rows);
}

inline int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v) return dflt;
    return static_cast<int>(val);
}

// ============================================================================
// 1. Prefill-vs-Decode Interleaving (DS4_INTERLEAVE_MIN_REM / BURST)
// ============================================================================
struct InterleaveCfg {
    int min_rem = 8192;            // DS4_INTERLEAVE_MIN_REM (0 disables interleaving)
    int interactive_burst = 2;     // DS4_INTERACTIVE_BURST (0 disables interleaving)
    int short_prompt_max = 1024;   // DS4_INTERLEAVE_SHORT_MAX (short prompt priority cap)
    int short_burst_cap = 4;       // max consecutive short prompts before yielding back to decode

    bool enabled() const {
        return min_rem > 0 && interactive_burst > 0;
    }

    bool is_long_prefill(size_t rem_toks) const {
        return enabled() && rem_toks >= static_cast<size_t>(min_rem);
    }

    bool is_short_prompt(size_t rem_toks) const {
        return enabled() && short_prompt_max > 0 && rem_toks > 0 &&
               rem_toks <= static_cast<size_t>(short_prompt_max);
    }

    static InterleaveCfg from_env() {
        InterleaveCfg c;
        c.min_rem = std::max(0, env_int("DS4_INTERLEAVE_MIN_REM", 8192));
        c.interactive_burst = std::max(0, env_int("DS4_INTERACTIVE_BURST", 2));
        c.short_prompt_max = std::max(0, env_int("DS4_INTERLEAVE_SHORT_MAX", 1024));
        c.short_burst_cap = std::max(1, env_int("DS4_INTERLEAVE_SHORT_BURST", 4));
        return c;
    }

    static const InterleaveCfg& get() {
        static const InterleaveCfg cfg = from_env();
        return cfg;
    }
};

enum class TurnChoice : uint8_t {
    kIdle = 0,
    kDecode = 1,
    kPrefill = 2,
};

struct InterleaveState {
    InterleaveCfg cfg;
    bool quit_deferred = false;
    int short_burst = 0;

    explicit InterleaveState(InterleaveCfg c = InterleaveCfg::get()) : cfg(c) {}

    // True when a newly admitted prompt should enter read_line instead of running
    // synchronously inside admit(), so it can yield at chunk boundaries if siblings arrive.
    bool should_chunk_admit(size_t rem_toks, int prompt_chunk) const {
        return prompt_chunk > 0 && cfg.is_long_prefill(rem_toks);
    }

    // True if a reader prompt is mid-yield (started reading, still has unread tokens,
    // and originally qualified as a long prefill).
    bool is_yielded_prefill(bool reading, bool done, size_t prompt_from,
                            size_t prompt_done, size_t prompt_total) const {
        if (!cfg.enabled() || !reading || done) return false;
        if (prompt_done <= prompt_from || prompt_done >= prompt_total) return false;
        const size_t orig_rem = prompt_total - prompt_from;
        return cfg.is_long_prefill(orig_rem);
    }

    // Defer synchronous vision encoding (GENI) and QUIT teardown safely across a
    // yielded prefill chunk boundary so bound KV/checkpoint state is never disturbed.
    bool should_defer_vision(bool has_yielded_prefill) const {
        return cfg.enabled() && has_yielded_prefill;
    }

    bool should_defer_quit(bool has_yielded_prefill) const {
        return cfg.enabled() && has_yielded_prefill;
    }

    // Decide whether the next event-loop turn runs prefill or decode.
    // Preserves legacy base_read_rounds behavior identically when disabled or
    // when no long prefill (>= min_rem) is queued.
    TurnChoice choose_turn(bool has_readers,
                           bool has_answering,
                           bool has_long_reader,
                           bool has_short_reader,
                           int rounds_since_piece,
                           int base_read_rounds) {
        if (!has_readers && !has_answering) return TurnChoice::kIdle;
        if (!has_readers) {
            short_burst = 0;
            return TurnChoice::kDecode;
        }
        if (!has_answering) {
            short_burst = 0;
            return TurnChoice::kPrefill;
        }
        if (!cfg.enabled()) {
            return (rounds_since_piece >= base_read_rounds)
                ? TurnChoice::kPrefill
                : TurnChoice::kDecode;
        }
        // Short interactive prompts (<= short_prompt_max) jump ahead of long prefills
        // without starving ongoing decode (bounded by short_burst_cap).
        if (has_short_reader && short_burst < cfg.short_burst_cap) {
            ++short_burst;
            return TurnChoice::kPrefill;
        }
        // When a long prefill is waiting, guarantee interactive_burst decode steps
        // between consecutive long-prefill chunks.
        const int target_rounds = has_long_reader
            ? std::max(base_read_rounds, cfg.interactive_burst)
            : base_read_rounds;
        if (rounds_since_piece >= target_rounds) {
            short_burst = 0;
            return TurnChoice::kPrefill;
        }
        short_burst = 0;
        return TurnChoice::kDecode;
    }

    // Pick preferred reader index from read_line: when interleaving is enabled and a
    // short prompt (<= short_prompt_max) is waiting behind a long prefill, serve the
    // short prompt first (FIFO among short prompts). Returns -1 if caller should use
    // its default FIFO order.
    int pick_short_reader(const std::vector<size_t>& rems) const {
        if (!cfg.enabled() || rems.size() < 2) return -1;
        bool any_long = false;
        int first_short = -1;
        for (size_t i = 0; i < rems.size(); ++i) {
            if (cfg.is_long_prefill(rems[i])) any_long = true;
            if (first_short < 0 && cfg.is_short_prompt(rems[i])) {
                first_short = static_cast<int>(i);
            }
        }
        return any_long ? first_short : -1;
    }
};

// ============================================================================
// 2. Mixed-Tenant Speculative Batch Isolation (DS4_SPEC_MIXED_ISOLATE=1)
// ============================================================================
struct SpecIsolationCfg {
    bool enabled = true;   // DS4_SPEC_MIXED_ISOLATE (0 restores legacy homogeneous coupling)

    static SpecIsolationCfg from_env() {
        SpecIsolationCfg c;
        c.enabled = env_int("DS4_SPEC_MIXED_ISOLATE", 1) != 0;
        return c;
    }

    static const SpecIsolationCfg& get() {
        static const SpecIsolationCfg cfg = from_env();
        return cfg;
    }
};

struct SpecSlotInfo {
    bool want_spec = false;   // drafter active && (r.spec < 0 ? global_spec : r.spec != 0) && !cool
    int room = 1;             // remaining token room before max_new / max_context

    bool spec_eligible() const {
        return want_spec && room > 1;
    }
};

struct SpecPartition {
    std::vector<int> spec_idx;      // unconstrained slots eligible for speculative drafting
    std::vector<int> nospec_idx;    // spec=0 / cooldown / room<=1 slots

    bool is_mixed() const {
        return !spec_idx.empty() && !nospec_idx.empty();
    }
};

inline SpecPartition partition_spec_batch(const std::vector<SpecSlotInfo>& slots) {
    SpecPartition out;
    out.spec_idx.reserve(slots.size());
    out.nospec_idx.reserve(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        if (slots[i].spec_eligible()) {
            out.spec_idx.push_back(static_cast<int>(i));
        } else {
            out.nospec_idx.push_back(static_cast<int>(i));
        }
    }
    return out;
}

// Compute per-spec-slot row share inside a mixed group of `n_total` slots where
// `n_nospec` slots consume exactly 1 row each and `n_spec` slots share the rest.
inline int mixed_spec_share(int row_budget, int n_total, int n_spec, bool isolate_enabled) {
    if (n_total <= 0) return 1;
    if (!isolate_enabled || n_spec <= 0 || n_spec >= n_total) {
        return std::max(1, row_budget / n_total);
    }
    const int n_nospec = n_total - n_spec;
    const int rem_rows = row_budget - n_nospec;
    if (rem_rows < n_spec) return 1;
    return std::max(1, rem_rows / n_spec);
}

// True iff a mixed batch cannot fit in one step_multi_spec pass without starving
// spec-eligible slots below 2 rows each (1 anchor + >= 1 draft). Small mixed batches
// (e.g., 3 spec + 1 cool <= 64) stay 1-pass; oversized mixed batches (e.g., 40 nospec
// + 24 spec > 64) split nospec onto step_multi so spec siblings keep full drafting.
inline bool should_split_mixed_verify(int n_spec, int n_nospec, int vmax) {
    if (n_spec <= 0 || n_nospec <= 0) return false;
    if (vmax < 2) return true;
    return (n_nospec + 2 * n_spec) > vmax;
}

// ============================================================================
// 3. Stack-Resident RunawayDetector (DS4_RUNAWAY_GUARD=1, <= 2 KiB/slot)
// ============================================================================
struct RunawayCfg {
    bool enabled = true;     // DS4_RUNAWAY_GUARD (0 disables)
    int max_reps = 48;       // DS4_RUNAWAY_REPS (default 48x 16-token loop)

    static RunawayCfg from_env() {
        RunawayCfg c;
        c.enabled = env_int("DS4_RUNAWAY_GUARD", 1) != 0;
        const int r = env_int("DS4_RUNAWAY_REPS", 48);
        if (r <= 0) {
            c.enabled = false;
            c.max_reps = 48;
        } else {
            c.max_reps = std::clamp(r, 2, 16384);
        }
        return c;
    }

    static const RunawayCfg& get() {
        static const RunawayCfg cfg = from_env();
        return cfg;
    }
};

struct RunawayDetector {
    static constexpr int kWin = 16;
    static constexpr int kSets = 32;
    static constexpr int kWays = 4;
    static constexpr int kEntries = kSets * kWays;   // 128 entries
    static constexpr int kBloomWords = 32;           // 2048 bits (256 B) for short-prompt fallback
    static constexpr uint16_t kCheckedMask = 0x8000u;
    static constexpr uint16_t kCountMask = 0x7FFFu;

    struct Entry {
        uint32_t tag_lo = 0;
        uint32_t tag_hi = 0;
        uint16_t count_flags = 0;   // bit 15: exact prompt_cnt checked; bits 0..14: output count
        uint16_t prompt_cnt = 0;    // cached prompt multiplicity for this 16-gram
    };

    std::array<Entry, kEntries> table{};
    std::array<uint64_t, kBloomWords> prompt_bloom{};
    std::array<int32_t, kWin> ring{};
    std::array<uint8_t, kSets> rr{};
    uint32_t step = 0;
    uint16_t max_reps = 48;
    uint8_t ring_pos = 0;
    uint8_t ring_fill = 0;
    uint8_t enabled = 1;
    uint8_t triggered = 0;
    uint8_t bloom_active = 0;
    uint8_t pad = 0;

    static uint64_t mix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    static uint64_t hash_window_linear(const int32_t* p) {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int i = 0; i < kWin; ++i) {
            const uint64_t v = static_cast<uint32_t>(p[i]);
            h ^= mix64(v ^ (static_cast<uint64_t>(i + 1) * 0x517CC1B727220A95ULL));
            h *= 0x100000001B3ULL;
        }
        h = mix64(h);
        return h == 0 ? 1ULL : h;
    }

    uint64_t hash_ring() const {
        int32_t ordered[kWin];
        for (int i = 0; i < kWin; ++i) {
            ordered[i] = ring[static_cast<size_t>((ring_pos + i) & (kWin - 1))];
        }
        return hash_window_linear(ordered);
    }

    void extract_window(int32_t (&out)[kWin]) const {
        for (int i = 0; i < kWin; ++i) {
            out[i] = ring[static_cast<size_t>((ring_pos + i) & (kWin - 1))];
        }
    }

    void bloom_insert(uint64_t h) {
        const uint32_t b1 = static_cast<uint32_t>(h) & 2047u;
        const uint32_t b2 = static_cast<uint32_t>(h >> 32) & 2047u;
        prompt_bloom[b1 >> 6] |= (1ULL << (b1 & 63u));
        prompt_bloom[b2 >> 6] |= (1ULL << (b2 & 63u));
    }

    bool bloom_contains(uint64_t h) const {
        const uint32_t b1 = static_cast<uint32_t>(h) & 2047u;
        const uint32_t b2 = static_cast<uint32_t>(h >> 32) & 2047u;
        return ((prompt_bloom[b1 >> 6] >> (b1 & 63u)) & 1ULL) != 0ULL &&
               ((prompt_bloom[b2 >> 6] >> (b2 & 63u)) & 1ULL) != 0ULL;
    }

    static uint16_t count_exact_in_prompt(const int32_t (&win)[kWin],
                                          const int32_t* prompt_ids,
                                          size_t prompt_len) {
        if (prompt_ids == nullptr || prompt_len < static_cast<size_t>(kWin)) return 0;
        const int32_t w0 = win[0];
        const int32_t wlast = win[kWin - 1];
        const size_t lim = prompt_len - static_cast<size_t>(kWin);
        uint32_t hits = 0;
        for (size_t i = 0; i <= lim; ++i) {
            if (prompt_ids[i] != w0 || prompt_ids[i + static_cast<size_t>(kWin - 1)] != wlast) {
                continue;
            }
            if (std::memcmp(prompt_ids + i, win, sizeof(win)) == 0) {
                ++hits;
                if (hits >= 65535u) return 65535u;
            }
        }
        return static_cast<uint16_t>(hits);
    }

    void reset() {
        table.fill(Entry{});
        prompt_bloom.fill(0ULL);
        ring.fill(0);
        rr.fill(0);
        step = 0;
        ring_pos = 0;
        ring_fill = 0;
        triggered = 0;
        bloom_active = 0;
    }

    void init(const RunawayCfg& cfg, const int32_t* prompt_ids = nullptr, size_t prompt_len = 0) {
        reset();
        enabled = cfg.enabled ? 1 : 0;
        max_reps = static_cast<uint16_t>(std::clamp(cfg.max_reps, 2, 16384));
        if (!enabled) return;
        // Populate inline fallback bloom only for short prompts so it never saturates.
        // For all prompts when prompt_ids is passed to on_token(), exact verification is used.
        if (prompt_ids != nullptr && prompt_len >= static_cast<size_t>(kWin) && prompt_len <= 512u) {
            bloom_active = 1;
            const size_t lim = prompt_len - static_cast<size_t>(kWin);
            for (size_t i = 0; i <= lim; ++i) {
                bloom_insert(hash_window_linear(prompt_ids + i));
            }
        }
    }

    // Feed one emitted token. Returns true iff a non-prompt-exempt 16-token loop
    // has reached `max_reps` excess repetitions.
    bool on_token(int32_t tok, const int32_t* prompt_ids = nullptr, size_t prompt_len = 0) {
        if (!enabled) return false;
        if (triggered) return true;
        ring[ring_pos] = tok;
        ring_pos = static_cast<uint8_t>((ring_pos + 1) & (kWin - 1));
        if (ring_fill < kWin) {
            ++ring_fill;
            if (ring_fill < kWin) return false;
        }
        ++step;
        const uint64_t h = hash_ring();
        const uint32_t tlo = static_cast<uint32_t>(h);
        const uint32_t thi = static_cast<uint32_t>(h >> 32);
        const size_t set_idx = static_cast<size_t>(tlo & (kSets - 1));
        const size_t base = set_idx * kWays;

        int hit = -1;
        int empty_way = -1;
        int min_way = 0;
        uint16_t min_cnt = 0xFFFFu;
        const uint8_t start_w = static_cast<uint8_t>(rr[set_idx] & (kWays - 1));
        for (int k = 0; k < kWays; ++k) {
            const int w = (start_w + k) & (kWays - 1);
            const Entry& e = table[base + static_cast<size_t>(w)];
            const uint16_t c = static_cast<uint16_t>(e.count_flags & kCountMask);
            if (c == 0) {
                if (empty_way < 0) empty_way = w;
                continue;
            }
            if (e.tag_lo == tlo && e.tag_hi == thi) {
                hit = w;
                break;
            }
            if (c < min_cnt) {
                min_cnt = c;
                min_way = w;
            }
        }

        int idx_w = hit;
        if (idx_w < 0) {
            idx_w = (empty_way >= 0) ? empty_way : min_way;
            rr[set_idx] = static_cast<uint8_t>((idx_w + 1) & (kWays - 1));
            Entry& e = table[base + static_cast<size_t>(idx_w)];
            e.tag_lo = tlo;
            e.tag_hi = thi;
            e.count_flags = 1u;
            e.prompt_cnt = 0u;
            return false;
        }

        Entry& e = table[base + static_cast<size_t>(idx_w)];
        uint16_t c = static_cast<uint16_t>(e.count_flags & kCountMask);
        if (c < kCountMask) ++c;
        e.count_flags = static_cast<uint16_t>((e.count_flags & kCheckedMask) | c);

        if (c < max_reps) return false;

        // Threshold reached: apply prompt-copy exemption (exact scan once per window when
        // prompt_ids is available; fallback to short-prompt bloom otherwise).
        if (prompt_ids != nullptr && prompt_len >= static_cast<size_t>(kWin)) {
            if ((e.count_flags & kCheckedMask) == 0) {
                int32_t win[kWin];
                extract_window(win);
                e.prompt_cnt = count_exact_in_prompt(win, prompt_ids, prompt_len);
                e.count_flags = static_cast<uint16_t>(e.count_flags | kCheckedMask);
            }
            const uint32_t excess = (c > e.prompt_cnt) ? static_cast<uint32_t>(c - e.prompt_cnt) : 0u;
            if (excess >= static_cast<uint32_t>(max_reps)) {
                triggered = 1;
                return true;
            }
            return false;
        }

        if (bloom_active && bloom_contains(h)) {
            return false;
        }
        triggered = 1;
        return true;
    }
};

static_assert(sizeof(RunawayDetector) <= 2048,
              "RunawayDetector must stay stack-resident within 2 KiB per-slot budget");

}   // namespace strata::ds4::sched

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
