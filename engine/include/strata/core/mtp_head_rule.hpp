// include/strata/core/mtp_head_rule.hpp - the bytes of one row of the MTP draft head's subset buffer (src/core/mtp.cpp bind / make_q4_head).
//
// #5841: --mtp-q4 head|all rewrites the gathered subset in place as Q4_0 rows (n_embd / 32 * 18 bytes).  The buffer was sized for the head's own row, and a
// head in IQ4_XS (n_embd / 256 * 136 bytes: 1,360 against Q4_0's 1,440 at n_embd 2560) has the narrower row, so the host-to-device copy wrote 8.1 MiB past
// the buffer ("mtp: writing the draft head", exit 1).  The buffer takes the wider of the two rows.  Pure: no GPU.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

// Each drafter has private logits for the full vocabulary even when the
// gathered weights are shared. A second bind reuses the existing allocation.
inline uint64_t mtp_pending_logits_bytes(int rows, int64_t vocab, bool allocated) {
    return allocated ? 0 : (uint64_t) rows * (uint64_t) vocab * sizeof(float);
}

/// the bytes a subset row needs: the head's own row, or the Q4_0 row when --mtp-q4 rewrites the subset (and n_embd is a multiple of 32), whichever is wider
inline int64_t mtp_draft_head_row_cap(int64_t head_row_bytes, int64_t n_embd, bool q4_head) {
    const int64_t q4_row = (q4_head && n_embd > 0 && n_embd % 32 == 0) ? (n_embd / 32) * 18 : 0;
    return std::max(head_row_bytes, q4_row);
}

inline uint64_t mtp_q4_projection_bytes(uint64_t rows, uint64_t cols) {
    return (rows * (cols / 32) * 18 + 255) & ~255ull;
}

// native_q6_k_pack aligns the start of each plane. The final half plane has no padding.
inline uint64_t mtp_q6_packed_bytes(uint64_t rows, uint64_t width) {
    if (rows < 2048 || width < 4 * 256 || width % 256) return 0;
    const uint64_t blocks = rows * (width / 256);
    auto plane = [blocks](uint64_t bytes) { return (blocks * bytes + 255) & ~255ull; };
    return plane(128) + plane(64) + plane(16) + blocks * 2;
}

// Loading a pack, binding its subset and running a prompt are separate
// phases. Only the weights and the host copy of the subset IDs persist.
struct MtpPackBytes {
    uint64_t dense = 0, experts = 0, projections = 0, packed = 0;
    uint64_t expert_upload = 0, row_scratch = 0, ids = 0, head_scratch = 0;
    uint64_t subset_copy = 0;
    bool q6_packed = false, q8_sm60 = false;
    bool legacy_experts = true;

    void add_projection(uint64_t rows, uint64_t cols) {
        projections += mtp_q4_projection_bytes(rows, cols);
        row_scratch = std::max<uint64_t>(row_scratch, cols * sizeof(float));
    }
    void set_subset(uint64_t rows, uint64_t row, uint64_t width, bool q4) {
        ids = rows * sizeof(int32_t);
        subset_copy = 0;
        // make_q4_head retains the native source and the Q4 destination
        // on the host. The device rewrites the original subset in place.
        head_scratch = rows && q4 ? rows * (row + width / 32 * 18) + width * sizeof(float) : 0;
        if (!rows || q4) return;
        if (q6_packed && row == width / 256 * 210) {
            subset_copy = mtp_q6_packed_bytes(rows, width);
            if (subset_copy) head_scratch = rows * row + subset_copy;
        }
        // Pascal Q8 packs in place unless the eight-column kernel exceeds 48 KiB.
        if (q8_sm60 && width >= 128 && width % 32 == 0 && row == width / 32 * 34) {
            if (8 * (width + width / 32 * sizeof(float)) > 48 * 1024) subset_copy = rows * row;
            else head_scratch = 2 * rows * row;
        }
    }
    uint64_t extra_weights() const { return projections + packed + subset_copy; }
    uint64_t load_peak() const {
        // The dense blob leaves scope before the experts are streamed.
        return std::max(dense + projections + row_scratch, expert_upload);
    }
    uint64_t bind_peak() const {
        // Both raw and dvocab_host_ hold the IDs during the conversion.
        return 2 * ids + head_scratch;
    }
    uint64_t host_peak(uint64_t other_upload, uint64_t runtime_scratch) const {
        return std::max({load_peak(), other_upload, bind_peak(), ids + runtime_scratch});
    }
};

}  // namespace strata::core
