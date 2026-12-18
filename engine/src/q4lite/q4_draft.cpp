// src/q4lite/q4_draft.cpp - see q4_draft.hpp.  The lookup, the consensus rule and the numeric progression drafter live in src/spec/suffix_drafter.cpp (shared with the GGUF engine).
#include "q4_draft.hpp"

#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>

namespace strata::q4lite {

int numeric_progression_draft(const std::vector<int>& hist, int digit0, int max_k, int* out) {
    return strata::spec::numeric_progression_draft(hist, digit0, max_k, reinterpret_cast<int32_t*>(out));
}

HostDrafter::HostDrafter(const LookupCfg& cfg, size_t capacity_tokens) : cfg_(cfg), cap_(capacity_tokens) {
    sfx_.reset(new strata::spec::SuffixDrafter(std::max(3, cfg_.min_match > 0 ? cfg_.min_match : 3), 64, cap_));
    sfx_->set_consensus(cfg_.cons_single);
    sfx_->set_numeric(cfg_.digit0);
}

HostDrafter::~HostDrafter() = default;

void HostDrafter::rebuild(const std::vector<int>& seq) {
    sfx_->reset();
    sfx_->append(reinterpret_cast<const int32_t*>(seq.data()), seq.size());
}

void HostDrafter::sync(const std::vector<int>& seq) {
    const size_t have = sfx_->size();
    if (seq.size() < have) { rebuild(seq); return; }
    if (seq.size() > have) sfx_->append(reinterpret_cast<const int32_t*>(seq.data()) + have, seq.size() - have);
}

int HostDrafter::propose(int max_k, int* out, int* src, int* match) {
    *src = kSrcMtp;
    *match = 0;
    if (max_k <= 0) return 0;
    max_k = std::min(max_k, 63);
    const int n = sfx_->propose(max_k, reinterpret_cast<int32_t*>(out));
    if (n < cfg_.min_len) return 0;
    const int sfx_src = sfx_->last_source();
    // the lookup is off (min_match 0): only a numeric proposal counts
    if (sfx_src != 2 && cfg_.min_match <= 0) return 0;
    *src = sfx_src == 2 ? kSrcNumeric : kSrcLookup;
    *match = sfx_->last_match();
    return n;
}

void HostDrafter::set_shadow_codec(const strata::spec::ShadowCodec& codec) {
    sfx_->set_shadow_codec(codec);
}

void HostDrafter::set_prompt_len(size_t prompt_len) {
    sfx_->set_prompt_len(prompt_len);
}

void HostDrafter::observe(int proposed, int accepted) {
    sfx_->observe(proposed, accepted);
}

int HostDrafter::last_source() const {
    return sfx_->last_source();
}

}  // namespace strata::q4lite
