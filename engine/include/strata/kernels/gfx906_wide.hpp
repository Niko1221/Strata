// include/strata/kernels/gfx906_wide.hpp - the tile kernels of a wide verify window on gfx906 (gfx906_wide.cu).
#pragma once

#include <cstdint>

namespace strata::kernels {
struct FusedGrArgs;
/// Once per process, before the first window (Verifier::init): the 1 MiB buffer of the wide hyper-connection read.
void gfx906_wide_init();
/// y[j * n_out + row] for `ncols` q8_1 columns, as native_mmvq (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS; n_in a multiple of 256).  false: not
/// taken (another format or shape, fewer than STRATA_GFX906_WIDE_DENSE_MIN_T columns, or switched off) - nothing was launched.
bool gfx906_wide_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
/// fused_gr_read_multi for one conversation's window of 9..64 rows (bf16 weights, q4_lite's shapes).  false: not taken.
/// *q8_done: the rows' q8_1 images (q8_mixed) were written too.
bool gfx906_wide_hc_read(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, bool* q8_done);
/// bf16_gemv_fp32_mmvf_multi for 9..64 rows (n_out a multiple of 64, at least 128).  false: not taken.
bool gfx906_wide_bf16(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out, int n_tok, void* stream);
/// The router's logits (n_out = 256 bf16 rows of 2048) for 9..64 window rows and, with `gate`, the shared expert's gate product (one bf16
/// row).  On the stream of the hyper-connection reads only (one buffer for the partial sums).  false: not taken.
bool gfx906_wide_router(const float* x, const uint16_t* w, float* logits, const uint16_t* w_gate, float* gate, int n_in, int n_out, int n_tok, void* stream);
}  // namespace strata::kernels
