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

}   // namespace strata::q4lite