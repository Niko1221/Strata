// include/strata/image/qi21_dit_stream.hpp - the DiT's weight streaming (Qwen-Image-2.1): the block weights of the
// denoiser travel GPU <- RAM/SSD while the previous block computes, as the text encoder's layers already do
// (src/image/te/qwen3vl_te.cu).  The bytes are the GGUF's own (the reader's mmap: warm pages come from RAM, cold ones
// from the SSD) and the GEMMs read them exactly as they read the resident buffer, so a streamed step gives the same
// output as a resident one.
//
// resident mode (cards with room): every weight in one device buffer, as before.
// streamed mode (8 GiB cards): the non-block weights stay resident (small: img_in, txt_in, the time embedder, the
// modulation and the head); the per-block weights live in `slots` slot buffers, each the largest block, refilled by
// issue() one block ahead of the compute.  Streamed keeps (slots x slot_bytes + resident) on the device instead of the
// whole file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::image {

// One tensor's bytes: `src` is the mapped file's data, `bytes` its size, `off` where they go in the target
// (block-local for a block's items, the resident layout for the resident items).
struct DitStreamItem {
    const void* src = nullptr;
    size_t bytes = 0;
    size_t off = 0;
};

struct DitStreamer;

// blocks: per transformer block, its tensors with block-local offsets; resident: the non-block weights.  `mode`:
// nullptr / "auto" (resident on cards of 14 GiB and more, streamed otherwise, as the text encoder decides it), or
// "resident" / "streamed".  `budget_gib` (> 0): the most the streamed buffers may take; 0: the mode's default.
// nullptr on failure (*err says why).  The resident buffer is always allocated and filled (the streamed mode still
// keeps the non-block weights there).
DitStreamer* dit_streamer_open(const std::vector<std::vector<DitStreamItem>>& blocks,
                               const std::vector<DitStreamItem>& resident, size_t resident_bytes, size_t slot_bytes,
                               int device, void* compute_stream, const char* mode, double budget_gib, std::string* err);

bool dit_streamer_streamed(const DitStreamer* s);
size_t dit_streamer_slots(const DitStreamer* s);
// the streamed buffers' bytes (slots x slot_bytes); 0 when resident
size_t dit_streamer_slot_bytes_total(const DitStreamer* s);
// resident weights: the non-block buffer and, per block, where its weights start in it (resident mode only)
uint8_t* dit_streamer_resident(DitStreamer* s);
size_t dit_streamer_block_base(const DitStreamer* s, int block);
// the device address the block's weights are read from now (after wait()); nullptr before the first issue
uint8_t* dit_streamer_block(DitStreamer* s, int block);
// streamed: copy the block into its slot on the copy stream (the copy waits until the compute stream left the slot);
// the compute stream then wait()s for the copy.  Resident mode: both are no-ops.
void dit_streamer_issue(DitStreamer* s, int block);
void dit_streamer_wait(DitStreamer* s, int block);
// the compute stream is done with the block's slot (the next issue into it may start)
void dit_streamer_done(DitStreamer* s, int block);
// this run: blocks copied, bytes copied (the prefetch traffic)
size_t dit_streamer_blocks_copied(const DitStreamer* s);
size_t dit_streamer_bytes_copied(const DitStreamer* s);
void dit_streamer_close(DitStreamer* s);

}  // namespace strata::image
