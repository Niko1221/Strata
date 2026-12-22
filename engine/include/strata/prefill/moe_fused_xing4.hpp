// include/strata/prefill/moe_fused_xing4.hpp - the fused int8 prompt-expert kernels for Xing4.0-29B-A4B's expert shape
// (n_embd 3584, n_ff 1024): the copy of moe_fused_iq.cu that src/prefill/moe_fused_iq_xing4.cu compiles in its own
// namespace (CUDA).  The same API as moe_fused_iq.hpp's native entry points; the grouping (fused::group,
// fused::group_bytes, fused::act_bytes) does not depend on the shape and is moe_fused.cu's.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill::fused_xing4 {

constexpr int kXing4Embd = 3584, kXing4FF = 1024;   ///< the shape this copy is compiled for
constexpr int kXing4MaxBatch = 256;                ///< experts per launch (moe_fused.hpp's kMaxBatch)

#if !defined(STRATA_FUSED_XING4_TU)   // (moe_fused_iq_xing4.cu has the copy's own definitions of these)
struct Batch {
    int e0 = 0, e1 = 0;
    const uint8_t* blob[kXing4MaxBatch] = {};
};
struct NativeGeom {
    int gu_type = -1, d_type = -1;
    size_t gu_row = 0, d_row = 0;
    size_t up_off = 0, down_off = 0;
};
/// The kernels cover this gate/up and down pair on the current device (the rules of moe_fused_iq.cu's native_supported).
bool native_supported(int gu_type, int d_type);
/// x [rows][cols] FP32 -> int8 per 32 values in natural order (fused::act_bytes(rows, cols)).
void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);
/// One layer's experts [b.e0, b.e1): see moe_fused_iq.hpp's experts_native.
void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream);
/// Diagnostic (stderr): what the Xing4 copy set up on the current device and what it answers for IQ4_XS / IQ4_XS.
void debug_device();
#endif

}  // namespace strata::prefill::fused_xing4
