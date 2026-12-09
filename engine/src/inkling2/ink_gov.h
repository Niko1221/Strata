// ink_gov.h - the probe schedule of the drafting window governor (--draft-adapt, 0.2.25 item 6), host-only.
//
// The governor (ink_serve.h gov_step) measures one window of 12 speculative steps; when the smoothed gain (tokens per step over the step cost, against a plain step) is below 0.93 it
// runs plain steps and then probes again. Until 0.2.24 the pause was always 40 plain steps: at 65K to 131K tokens of context every probe loses (a window reads more K/V and more
// experts than a plain step and the drafts are accepted about a third of the time), so about one step in five was a losing speculative step for the whole reply.
// Now the pause grows after consecutive failed windows (40, 80, 160, 320 steps) and returns to 40 as soon as a window pays. Drafting stays exact (the same tokens as without it);
// only when it runs changes. STRATA_INK_GOV_BACKOFF=0 restores the fixed 40.
#pragma once

namespace ink2 {

inline constexpr int kGovPlainBase = 40;
inline constexpr int kGovMaxDoublings = 3;

/// Plain steps to run after the `fail`-th consecutive failed window (fail = 0 for the first failure).
inline int gov_plain_steps(int fail, bool backoff) {
    if (!backoff || fail <= 0) return kGovPlainBase;
    const int d = fail < kGovMaxDoublings ? fail : kGovMaxDoublings;
    return kGovPlainBase << d;
}

}  // namespace ink2
