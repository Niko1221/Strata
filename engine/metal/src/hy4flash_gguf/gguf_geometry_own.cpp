// engine/metal/src/hy4flash_gguf/gguf_geometry_own.cpp - gguf::type_geometry for the hy4-flash GGUF files, from own_quant.h
// (FORMAT-SPEC.md), so the standalone strata_hy4_flash_metal does not link ref_quant.  See metal/src/gguf_geometry.h.
#include "gguf_geometry.h"

#include "own_quant.h"

namespace gguf {

bool type_geometry(int type, uint64_t& block_elems, uint64_t& block_bytes) {
    const size_t e = hy4q::block_elems(type), b = hy4q::block_bytes(type);
    if (e == 0 || b == 0) return false;
    block_elems = e;
    block_bytes = b;
    return true;
}

}  // namespace gguf
