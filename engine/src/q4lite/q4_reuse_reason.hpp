// src/q4lite/q4_reuse_reason.hpp - why a resident conversation was not reused, as one short phrase for the log (#9193).
//
// Prefix reuse in this engine is all-or-nothing: the recurrent (GDN / conv) state cannot be rewound, so the resident text is
// reused only when the new prompt extends it by token id (`common >= fed`).  Anything else resets the whole prompt, and until
// this header the start simply showed `reused=0` with nothing said.  A client that resends its history as text and appends the
// reply loses the prefix whenever one token id of that history re-tokenises differently, which is the case #9193 reports.  The
// phrase names which of the reset causes applied, so a support log tells them apart without reading the engine's source.
//
// No GPU and no engine state: the callers pass what they compared (positions, the Loop mode, the common prefix, the resident
// length and the prompt length), so the choice is unit-tested on its own (tests/q4lite/q4_reuse_reason_test.cpp).
#pragma once

namespace strata::q4lite {

/// The resident positions are no longer `fed`: a speculator or an early STOP ended the previous decode on a committed window
/// that does not match the tokens the caller kept.  The prompt has to be read again whatever it contains.
inline const char* q4_reuse_pos_moved_why() { return "the resident positions moved (a speculator or a stop ended the decode early)"; }

/// The previous request ran in the other Loop mode: the resident state was built at another pass count.
inline const char* q4_reuse_loop_changed_why() { return "the Loop mode changed"; }

/// The prompt is not longer than the resident text: there is nothing to continue into.
inline const char* q4_reuse_not_longer_why() { return "the prompt is not longer than the resident text"; }

/// The prompt differs from the resident text *inside* the part that was resident: the usual cause is a client whose re-sent
/// history re-tokenises to other ids (#9193), so the text looks the same and the ids are not.
inline const char* q4_reuse_ids_differ_why() { return "the prompt's token ids differ inside the resident prefix (the client's text re-tokenises to other ids)"; }

/// The ids match all the way to the resident end, yet the prompt does not extend it in the way the reuse rule wants.
inline const char* q4_reuse_not_extension_why() { return "no longer a strict extension of the resident text"; }

/// Why `start` came out 0, in the order the reasons are checked.  `loop_changed` is false on the batched path, which has no Loop.
/// `pos_moved` is the caller's own comparison (`E.pos() != fed`, or the slot's `E.slot_pos(k) != fed`).
inline const char* q4_reuse_reset_why(bool pos_moved, bool loop_changed, int common, int fed, int T0) {
    if (pos_moved) return q4_reuse_pos_moved_why();
    if (loop_changed) return q4_reuse_loop_changed_why();
    if (fed >= T0) return q4_reuse_not_longer_why();
    if (common < fed) return q4_reuse_ids_differ_why();
    return q4_reuse_not_extension_why();
}

}   // namespace strata::q4lite