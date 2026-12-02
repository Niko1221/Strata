#pragma once
// include/strata/core/conversation_delta.hpp - extending a session file without rewriting it (#7648).
//
// A conversation's archive is rewritten as a whole every time it grows: a 277K-token conversation whose next turn adds
// 400 tokens writes all of it again (5 GB where 8 MB changed).  A delta is the part that changed: the ids past the base
// archive's depth and the K/V bytes past it, written beside the base.  Applying a chain of deltas to its base gives the
// same image a whole rewrite would have written - the test checks that byte for byte.
//
// Opt-in: STRATA_SESSION_DELTA=1.  With it unset nothing writes or reads a delta, and the whole-file path is untouched.

#include <cstdint>
#include <string>
#include <vector>

#include "strata/core/conversation_file.hpp"

namespace strata::core {

/// STRATA_SESSION_DELTA=1 enables reading deltas; writing is the caller's choice (it asks for the file by name).
bool session_delta_enabled();

/// Write the part of `image` past `from_tokens` beside `base_path`.  `from_tokens` must lie on a page boundary of every
/// layer (the engine's own page) and match the base archive's depth.  The delta carries the identity fingerprints, so a
/// delta of another model or configuration is refused on the way back in.
bool session_delta_write(const std::string& path, const std::string& base_path, const SavedConversation& image,
                         int64_t from_tokens, const SessionFileIdentity& id, size_t& bytes, std::string& error);

/// Read `base_path` and apply `deltas` in order: the result is the image the last delta's writer held.
bool session_delta_read(const std::string& base_path, const std::vector<std::string>& deltas,
                        const SessionFileIdentity& id, SavedConversation& out, size_t& bytes, std::string& error,
                        const SessionReadLimits& limits);

}   // namespace strata::core