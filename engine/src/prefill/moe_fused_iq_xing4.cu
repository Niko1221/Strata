// src/prefill/moe_fused_iq_xing4.cu - Strata's fused int8 prompt-expert kernels (moe_fused_iq.cu) compiled a second
// time for Xing4.0-29B-A4B's expert shape (n_embd 3584, n_ff 1024), beside the copy for the compiled geometry
// (Flash-Next: 2560 / 640) and Qwen3.6's (2048 / 512), so the Xing4 engine reads its prompt experts with them instead
// of the per-row grouped matvec.  moe_fused_iq.cu is not changed: it is included here with the shape override of
// moe_fused.hpp and its namespace renamed to strata::prefill::fused_xing4, so every function of the original copy
// keeps its code and every name here is this copy's own.  The API the engine calls is declared in
// include/strata/prefill/moe_fused_xing4.hpp.
//
// CUDA only: the Xing4 engine is a CUDA build (src/xing4_gguf); the copy is not part of the HIP code objects.

// the headers the original includes, processed once here before the rename (none declares a name `fused`)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

#include "strata/core/emulate.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/nvfp4_prefill_mode.hpp"
#include "strata/prefill/pf_fused_override.hpp"

#define STRATA_FUSED_GEO_N_EMBD 3584
#define STRATA_FUSED_GEO_N_FF 1024
#define fused fused_xing4
#include "moe_fused_iq.cu"
#undef fused
#undef STRATA_FUSED_GEO_N_EMBD
#undef STRATA_FUSED_GEO_N_FF

#define STRATA_FUSED_XING4_TU 1
#include "strata/prefill/moe_fused_xing4.hpp"

namespace strata::prefill::fused {
bool requested();
}  // namespace strata::prefill::fused

namespace strata::prefill::fused_xing4 {
// the one function of moe_fused.cu (outside the renamed copy) the kernels' rules call: the same answer for every copy
bool requested() { return strata::prefill::fused::requested(); }

void debug_device() {
    const DevInfo& d = dev_info();
    std::fprintf(stderr,
                 "fused_xing4: ok=%d t75=%d t75_set=0x%x t75_w4=0x%x iq4xs_d=%d occ=%d occ_iq4xs_d=%d "
                 "native_supported(IQ4_XS,IQ4_XS)=%d\n",
                 (int) d.ok, (int) d.t75, d.t75_set, d.t75_w4, (int) d.iq4xs_d, d.occ, d.occ_iq4xs_d,
                 (int) native_supported(T_IQ4_XS, T_IQ4_XS));
}

// the hand-written API header (moe_fused_xing4.hpp) and this copy's types agree
static_assert(kMoeEmbd == kXing4Embd && kMoeFF == kXing4FF && kMaxBatch == kXing4MaxBatch, "the Xing4 shape");
static_assert(sizeof(Batch) == 2 * sizeof(int) + kXing4MaxBatch * sizeof(const uint8_t*) && offsetof(Batch, blob) == 2 * sizeof(int),
              "fused_xing4::Batch as moe_fused_xing4.hpp declares it");
static_assert(sizeof(NativeGeom) == 2 * sizeof(int) + 4 * sizeof(size_t) && offsetof(NativeGeom, up_off) == 2 * sizeof(int) + 2 * sizeof(size_t),
              "fused_xing4::NativeGeom as moe_fused_xing4.hpp declares it");
}  // namespace strata::prefill::fused_xing4
