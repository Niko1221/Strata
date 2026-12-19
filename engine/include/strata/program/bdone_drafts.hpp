// include/strata/program/bdone_drafts.hpp - the draft counters of a --batch slot in its BDONE line (#5890).
//
// With --batch-mtp the proposals are checked in the slot windows, and the engine counted them only in its totals ("strata batch: MTP proposals accepted N of M") and the
// log, so a response of a batch-path request read draft_n = 0 and draft_n_accepted = 0 while /metrics moved.  The slot now keeps its own counters (proposals checked, proposals
// kept since the admission) and its BDONE line carries them as ` drafts=<checked>:<kept>`; the server reads them like `read=<ms>`.  DFlash2 can have no spare row even when no proposal
// was checked. Both fields are optional and older servers ignore unknown keys. Pure: no GPU.
#pragma once

#include <cstdint>
#include <string>

namespace strata::program {

inline std::string bdone_drafts_text(int64_t checked, int64_t kept, int64_t dflash2_no_room = 0) {
    std::string out;
    if (checked > 0) {
        if (kept < 0) kept = 0;
        if (kept > checked) kept = checked;
        out += " drafts=" + std::to_string((long long) checked) + ":" + std::to_string((long long) kept);
    }
    if (dflash2_no_room > 0) {
        out += " dflash2_no_room=" + std::to_string((long long) dflash2_no_room);
    }
    return out;
}

}  // namespace strata::program
