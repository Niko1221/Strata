// metal/src/gguf_geometry.h - the one fact gguf_lite needs about a tensor type: how many elements a block holds and how many
// bytes it takes.  The reader asks; WHO ANSWERS is chosen at link time, so a binary that does not run the engines that need
// the full table does not carry it:
//   * gguf_geometry_ref.cpp (in mtl_rt, with ref_quant) answers for every type the Qwen / DeepSeek engines read;
//   * hy4flash_gguf/gguf_geometry_own.cpp answers for the types of the hy4-flash GGUF files (own_quant.h) and is linked into
//     the standalone strata_hy4_flash_metal only.
// Exactly one of the two is in a given binary.
#pragma once

#include <cstdint>

namespace gguf {

/// Elements per block and bytes per block of the GGUF tensor type `type`.  False (nothing written) for a type this binary
/// cannot size.
bool type_geometry(int type, uint64_t& block_elems, uint64_t& block_bytes);

}  // namespace gguf
