// src/q4lite/q4_spec_guard.hpp - the two small decisions that keep a finished request's resident state reusable (#9193).
//
// Prefix reuse is all-or-nothing (the recurrent state cannot be rewound), and a speculative window's device commit
// cannot be rewound either: whatever a verify window commits stays in the KV / GDN state.  The resident state is
// only reusable when it covers exactly the tokens a client can re-send -- the previous prompt plus the completion
// the API reported.  These two predicates are the host-side decisions that keep that true.  No GPU, no state:
// unit-tested on their own (tests/q4lite/q4_reuse_reason_test.cpp).
#pragma once

namespace strata::q4lite {

/// Can a speculative window of `n` rows commit tokens past the request's remaining budget `rem`?  A window commits
/// its pending anchor (already counted in the tokens the reply reports) plus up to n - 1 new tokens, so it can
/// overrun exactly when n > rem + 1.  Launching such a window would leave the state ahead of the reply's tokens
/// (fed > the reported text), and no re-sent prompt could ever reuse it -- every later request would reset with a
/// misleading "ids differ" line.  The MTP path has always refused such a window ("a window could produce tokens
/// beyond the limit (they would be fed for nothing)"); the DFlash2 paths refuse it here.
inline bool q4_spec_window_overruns(int n, int rem) { return n > rem + 1; }

/// Did a finished request's resident state run ahead of its resident text?  `fed` is the number of positions the
/// engine committed; `text` the number of tokens the reply reports (tok.size()).  fed > text means the state holds
/// tokens the reply never reported (a window that overran max_new, or tree drafts accepted after the stop token):
/// the resident can never be reused, so it is dropped instead of misleading the next request's reuse check.
inline bool q4_resident_run_ahead(int fed, int text) { return fed > text; }

/// How many of a speculative round's accepted tokens may be emitted when one of them ends the reply.  `am` holds the
/// `n` accepted tokens in order, `stops`/`m` the model's stop ids.  A round emits its accepted tokens and commits all
/// but the last (the last one is the pending anchor for the next round); so a stop id has to be the LAST emitted
/// token: the caller commits everything before it and never feeds it.  Without the cut, every naturally ending reply
/// left the resident one position (or more) past the text a client re-sends, and no later request could reuse it.
/// Returns n when no stop id is present (the ordinary round).
inline int q4_spec_stop_cut(const int* am, int n, const int* stops, int m) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            if (am[i] == stops[j]) return i + 1;
        }
    }
    return n;
}

}   // namespace strata::q4lite