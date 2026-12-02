#pragma once
// include/strata/core/conversation_partial.hpp - reading PART of a session file: the meta, the checkpoint at or below a
// depth, and the K/V pages up to it.  What a restore needs, and nothing past it: a 29K-token borrower of a 277K-token
// archive reads its prefix instead of the whole file (#7648).
//
// Background: the archive's K/V is contiguous per token with a page granularity, and a deeper checkpoint's K/V is a
// prefix of the shallower bytes (measured: 60/60 segments equal), so the prefix of a file IS a mountable state.  What
// stopped a partial restore was the reader, which only offered the whole file.
//
// This module is read-only and opt-in: STRATA_SESSION_PARTIAL=1 enables it, unset keeps the whole-file read and the
// "no checkpoint of this file is a prefix" refusal, byte for byte.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "strata/core/conversation_file.hpp"

namespace strata::core {

/// STRATA_SESSION_PARTIAL=1 enables the partial read; 0 or unset keeps the whole-file behaviour.
bool session_partial_enabled();

/// The largest multiple of \p page not past \p d (page <= 0 counts as 1).
int64_t session_partial_page_align(int64_t d, int64_t page);

/// The length of the common prefix of two token lists.
int64_t session_partial_lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b);

/// What the pick found: \p index indexes the list handed in (-1: nothing usable), \p depth is its token depth, \p lcp
/// the page-aligned usable depth it shares with the prompt, \p exact whether its ids are a prefix of the prompt.
struct PartialPick {
    int64_t index = -1;
    int64_t depth = 0;
    int64_t lcp = 0;
    bool exact = false;
    std::string why;   ///< why nothing was picked (index < 0)
};

/// Pick the checkpoint to mount for \p prompt: the deepest one no deeper than the common prefix, else the one with the
/// longest common prefix (a fork).  Both need an lcp of at least \p floor_tokens.
PartialPick session_partial_pick(const std::vector<std::vector<int32_t>>& ck_ids, const std::vector<int32_t>& prompt,
                                 int64_t page, int64_t floor_tokens = 1024);

/// Read the v1 file at \p path up to the checkpoint chosen for \p prompt: image.live is that checkpoint (ids and running
/// state) with the K/V truncated to its depth, so the caller rewinds the state to the prompt's common prefix and reads
/// the tail as usual.  \p fits is the RAM preflight for the bytes about to be read.
bool session_partial_read_prefix_v1(const std::string& path, const SessionFileIdentity& id,
                                    const std::vector<int32_t>& prompt, SavedConversation& image, size_t& bytes,
                                    std::string& error, const SessionReadLimits& limits,
                                    const std::function<bool(uint64_t image_bytes, std::string& why)>& fits,
                                    SessionStatus* status, bool* live_would_match, PartialPick* pick_out);

/// The file's shape without reading its payload: the live state's length, the checkpoints' depths and the K/V layer count.
struct V1PartialInfo {
    int64_t live_tokens = 0;
    std::vector<int64_t> ckpt_depths;
    int64_t layers = 0;
};
bool session_partial_v1_info(const std::string& path, const SessionFileIdentity& id, V1PartialInfo& out,
                             std::string& error);

}   // namespace strata::core
