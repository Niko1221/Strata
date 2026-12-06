// include/strata/spec/draft_vocab.hpp - which draft-vocabulary file a DFlash2-alone start reads its draft head from.
//
// The subset is `--mtp-draft-vocab FILE`, else `<--mtp DIR>/draft_vocab.bin`.  A start without it would run the drafter's head over the whole vocabulary without a word
// (+0.7 ms a round measured on Metal), so a missing file is an error at start.  One exception: a build that ships its own default subset and can name it (the Metal
// engine: data/draft_vocab.bin beside the build, the file Window::df2_bind has always fallen back to; the Mac's MTP folder is empty by design) passes that path
// as `packaged_default`; it is used only when the person did not name a file, and only when it exists.  CUDA, HIP and SYCL pass "": a missing file stays an error.
// `whole_head_ok` is the person's own STRATA_METAL_DRAFT_VOCAB=full (the whole head, asked for on purpose).  Header only, no device types.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::spec {

struct Df2Vocab {
    bool ok = false;
    std::string path;        ///< the file the drafter binds (the wanted path, even when it is missing and the whole head was asked for)
    bool packaged = false;   ///< `path` is the build's packaged default, not <mtp>/draft_vocab.bin
    bool whole_head = false; ///< no file, on purpose: the drafter runs its head over the whole vocabulary
    std::string why;         ///< ok == false: the line for stderr
};

inline Df2Vocab df2_vocab_resolve(const std::string& mtp_dir, const std::string& explicit_file, const std::string& packaged_default, bool whole_head_ok,
                                  const std::function<bool(const std::string&)>& exists) {
    Df2Vocab r;
    const std::string wanted = explicit_file.empty() ? mtp_dir + "/draft_vocab.bin" : explicit_file;
    if (exists(wanted)) { r.ok = true; r.path = wanted; return r; }
    if (explicit_file.empty() && !packaged_default.empty() && exists(packaged_default)) { r.ok = true; r.path = packaged_default; r.packaged = true; return r; }
    if (whole_head_ok) { r.ok = true; r.path = wanted; r.whole_head = true; return r; }
    r.path = wanted;
    r.why = "--draft dflash2: the draft vocabulary " + wanted + " does not exist (--mtp DIR needs DIR/draft_vocab.bin, or --mtp-draft-vocab FILE); the drafter would run its head over the whole vocabulary";
    return r;
}


inline constexpr int64_t kDf2L2HeadDefaultTotal = 32768;
inline constexpr int64_t kDf2L2HeadDynSlots = 512;

/// Parse STRATA_DF2_L2_HEAD env value (or nullptr if unset):
///   -1 : unset (caller uses device default: 32768 on desktop sm_120, 0 elsewhere)
///    0 : explicitly disabled
///  > 0 : target total draft-head rows (rounded down to multiple of 256, clamped to [4096, 131072])
inline int df2_l2_head_parse_env(const char* val) {
    if (val == nullptr || val[0] == '\0') return -1;
    const int v = std::atoi(val);
    if (v <= 0) return 0;
    if (v == 1) return (int) kDf2L2HeadDefaultTotal;
    int rows = v;
    if (rows < 4096) rows = 4096;
    if (rows > 131072) rows = 131072;
    return rows & ~255;
}

/// Pure-CPU plan for a fixed-size L2-resident draft head (`n_static` static core + `n_dyn` per-prompt OOV tail slots).
struct Df2L2VocabPlan {
    std::vector<int32_t> init_vocab;      ///< length `n_static + n_dyn`: static core followed by fallback_tail
    std::vector<int32_t> fallback_tail;   ///< length `n_dyn`: strictly disjoint from static core
    std::vector<uint8_t> static_bits;     ///< bitset over [0, vocab_size) marking static core membership
    int64_t vocab_size = 0;
    int64_t n_static = 0;
    int64_t n_dyn = 0;
};

/// Build a deterministic `total_rows = (total_rows - dyn_slots) + dyn_slots` plan from `full_vocab`.
/// Keeps all special tokens (`id >= vocab_size - 512`) present in `full_vocab`, fills the rest of the static
/// core with the lowest BPE token IDs (highest merge rank), and takes the next `dyn_slots` IDs as fallback_tail.
/// Returns false when `full_vocab` does not exceed `total_rows` unique valid IDs.
inline bool df2_l2_vocab_plan(const std::vector<int32_t>& full_vocab, int64_t target_vocab_size,
                              int64_t total_rows, int64_t dyn_slots, Df2L2VocabPlan& out) {
    out = {};
    if (target_vocab_size <= 0 || dyn_slots <= 0 || total_rows <= dyn_slots) return false;
    if ((int64_t) full_vocab.size() <= total_rows) return false;

    const size_t bit_bytes = (size_t) ((target_vocab_size + 7) / 8);
    std::vector<uint8_t> seen(bit_bytes, 0u);
    const int64_t spec_floor = std::max<int64_t>(0, target_vocab_size - 512);
    std::vector<int32_t> specials;
    std::vector<int32_t> regulars;
    regulars.reserve(full_vocab.size());
    for (int32_t id : full_vocab) {
        if (id < 0 || id >= target_vocab_size) continue;
        const size_t byte_idx = (size_t) id >> 3;
        const uint8_t mask = (uint8_t) (1u << (id & 7));
        if (seen[byte_idx] & mask) continue;
        seen[byte_idx] |= mask;
        if (id >= spec_floor) specials.push_back(id);
        else regulars.push_back(id);
    }
    const int64_t n_unique = (int64_t) specials.size() + (int64_t) regulars.size();
    if (n_unique <= total_rows) return false;

    std::sort(specials.begin(), specials.end());
    std::sort(regulars.begin(), regulars.end());

    const int64_t n_static = total_rows - dyn_slots;
    const int64_t keep_spec = std::min<int64_t>((int64_t) specials.size(), n_static);
    const int64_t keep_reg = n_static - keep_spec;
    if (keep_reg > (int64_t) regulars.size()) return false;

    out.vocab_size = target_vocab_size;
    out.n_static = n_static;
    out.n_dyn = dyn_slots;
    out.static_bits.assign(bit_bytes, 0u);
    out.init_vocab.reserve((size_t) total_rows);

    for (int64_t i = 0; i < keep_reg; ++i) {
        const int32_t id = regulars[(size_t) i];
        out.init_vocab.push_back(id);
        out.static_bits[(size_t) id >> 3] |= (uint8_t) (1u << (id & 7));
    }
    for (int64_t i = 0; i < keep_spec; ++i) {
        const int32_t id = specials[(size_t) i];
        out.init_vocab.push_back(id);
        out.static_bits[(size_t) id >> 3] |= (uint8_t) (1u << (id & 7));
    }
    std::sort(out.init_vocab.begin(), out.init_vocab.end());

    out.fallback_tail.reserve((size_t) dyn_slots);
    for (int64_t i = keep_reg; i < (int64_t) regulars.size() && (int64_t) out.fallback_tail.size() < dyn_slots; ++i) {
        out.fallback_tail.push_back(regulars[(size_t) i]);
    }
    for (int64_t i = keep_spec; i < (int64_t) specials.size() && (int64_t) out.fallback_tail.size() < dyn_slots; ++i) {
        out.fallback_tail.push_back(specials[(size_t) i]);
    }
    if ((int64_t) out.fallback_tail.size() != dyn_slots) {
        out = {};
        return false;
    }
    out.init_vocab.insert(out.init_vocab.end(), out.fallback_tail.begin(), out.fallback_tail.end());
    return true;
}

/// Fill the `plan.n_dyn` dynamic tail slots from `prompt_ids[0..n_prompt)` with top unique OOV tokens
/// ranked deterministically by `(frequency desc, last_pos desc, id asc)`, padded with disjoint `plan.fallback_tail`.
/// Updates `tail_cur` and returns true iff `tail_cur` changed.
inline bool df2_l2_vocab_fill_tail(const Df2L2VocabPlan& plan, const int32_t* prompt_ids, size_t n_prompt,
                                   std::vector<int32_t>& tail_cur) {
    if (plan.n_dyn <= 0 || (int64_t) plan.fallback_tail.size() != plan.n_dyn) return false;
    struct OovStat { uint32_t count; size_t last_pos; };
    std::unordered_map<int32_t, OovStat> oov;
    if (prompt_ids != nullptr && n_prompt > 0) {
        for (size_t pos = 0; pos < n_prompt; ++pos) {
            const int32_t id = prompt_ids[pos];
            if (id < 0 || id >= plan.vocab_size) continue;
            if (plan.static_bits[(size_t) id >> 3] & (uint8_t) (1u << (id & 7))) continue;
            auto it = oov.find(id);
            if (it == oov.end()) oov.emplace(id, OovStat{1u, pos});
            else { ++it->second.count; it->second.last_pos = pos; }
        }
    }
    std::vector<std::pair<int32_t, OovStat>> ranked;
    ranked.reserve(oov.size());
    for (const auto& kv : oov) ranked.push_back(kv);
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.second.count != b.second.count) return a.second.count > b.second.count;
        if (a.second.last_pos != b.second.last_pos) return a.second.last_pos > b.second.last_pos;
        return a.first < b.first;
    });

    std::vector<int32_t> next_tail;
    next_tail.reserve((size_t) plan.n_dyn);
    const size_t take = std::min<size_t>(ranked.size(), (size_t) plan.n_dyn);
    for (size_t i = 0; i < take; ++i) next_tail.push_back(ranked[i].first);

    if ((int64_t) next_tail.size() < plan.n_dyn) {
        for (int32_t fb : plan.fallback_tail) {
            if ((int64_t) next_tail.size() >= plan.n_dyn) break;
            if (oov.find(fb) != oov.end()) {
                // Only skip if fb was actually placed in next_tail (take == ranked.size() here since take < n_dyn)
                continue;
            }
            next_tail.push_back(fb);
        }
    }
    if (next_tail == tail_cur) return false;
    tail_cur = std::move(next_tail);
    return true;
}

}  // namespace strata::spec
