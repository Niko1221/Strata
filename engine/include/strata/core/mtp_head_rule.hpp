// include/strata/core/mtp_head_rule.hpp - the bytes of one row of the MTP draft head's subset buffer (src/core/mtp.cpp bind / make_q4_head).
//
// #5841: --mtp-q4 head|all rewrote the gathered subset in place as Q4_0 rows (n_embd / 32 * 18 bytes), and a head in IQ4_XS (1,360 bytes against Q4_0's
// 1,440 at n_embd 2560) overflowed the buffer sized for its own row.  Now make_q4_head gathers and converts the rows a chunk at a time, so the buffer holds
// only Q4_0 rows: with --mtp-q4 the Q4_0 row, whatever the head's format (a Q8_0 head of 106,299 rows at n_embd 2048 kept ~104 MiB allocated and unused
// when the buffer took the wider row).  bind and bind_bytes (the expert cache's reserve) both use it.  Pure: no GPU.
#pragma once

#include <cstdint>

namespace strata::core {

/// the bytes a subset row takes: the Q4_0 row when --mtp-q4 converts the subset (and n_embd is a multiple of 32), else the head's own row
inline int64_t mtp_draft_head_row_cap(int64_t head_row_bytes, int64_t n_embd, bool q4_head) {
    return (q4_head && n_embd > 0 && n_embd % 32 == 0) ? (n_embd / 32) * 18 : head_row_bytes;
}

}  // namespace strata::core
