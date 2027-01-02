// metal/src/gguf_geometry_ref.cpp - gguf::type_geometry from main's ref_quant table (every type the Qwen / DeepSeek engines
// read).  Part of mtl_rt; the standalone hy4-flash binary links hy4flash_gguf/gguf_geometry_own.cpp instead (gguf_geometry.h).
#include "gguf_geometry.h"

#include "ref_quant.h"

namespace gguf {

bool type_geometry(int type, uint64_t& block_elems, uint64_t& block_bytes) {
    block_elems = (uint64_t) ref::block_elems(type);
    block_bytes = (uint64_t) ref::block_bytes(type);
    return true;   // an id ref_quant does not know ends the process there, as it always did
}

}  // namespace gguf
