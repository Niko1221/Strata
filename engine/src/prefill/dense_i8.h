// src/prefill/dense_i8.h - opt-in STRATA_DENSE_I8=1, HIP gfx103x: the dense prompt GEMM as W8A8 int8.
#pragma once

#include <cstdint>

/// The per-Gemm buffers of the int8 path (activations in int8 and the two scale vectors), grown as needed.
struct StrataDenseI8Buf {
    int8_t* xq = nullptr;
    int64_t xq_bytes = 0;
    float* sx = nullptr;   // per token
    float* sw = nullptr;   // per weight row
    int64_t sx_n = 0, sw_n = 0;
    float* ref = nullptr;   // STRATA_DENSE_I8_CHECK: the FP16 reference rows (as half)
    int64_t ref_bytes = 0;
    int dev = -1;
};

/// STRATA_DENSE_I8_UPMIX=1: the hyper-connection read's up projection (N = 4 x n_embd) with gr_mix_r as its epilogue.
/// The int8 tile's 128 columns are 32 model dims x the 4 streams, so a thread holds all four streams of its dims and mixes
/// them in gr_mix_r_kernel<true>'s order on the FP16-rounded outputs (the same bits as the FP16 `gated` it would read);
/// `gated` is neither written nor read.  The f16 image is act16's FP16 form (hf_sat): the path only runs on prompt_f16().
struct StrataUpmixArgs {
    const float* R = nullptr;    // T x 4 n_embd residual streams
    const float* rs = nullptr;   // T x 4 row scales (gr_norm_rs)
    const float* w = nullptr;    // 4 n_embd norm weights
    float* mixed = nullptr;      // T x n_embd
    uint16_t* mixed16 = nullptr; // T x n_embd FP16 image (act16), may be null
    uint16_t* mixed_h = nullptr; // T x n_embd FP16 (hf), may be null
    int64_t n_embd = 0;
};
bool strata_dense_i8_upmix_on();

/// STRATA_DENSE_I8 read once: 0 off, 1 on.
int strata_dense_i8_mode();

/// Y (as FP16, row stride 2 * ldy halves) = X . W^T with W8A8: W is the FP16 weight the caller has just written into its
/// scratch (N x K, stride K) and is OVERWRITTEN in place by its int8 form (each row's first K bytes, row stride 2K bytes);
/// X (T x K FP16, stride K) is quantized per token into buf.  check_ref (may be null): an FP16 T' x N buffer (stride N)
/// holding the reference for the first T' rows, compared after the product.  False (nothing changed, W intact): shape not taken
/// or no memory - the caller runs its FP16 GEMM.
/// f32o: Y gets FP32 rows (stride ldy) holding the FP16-rounded outputs widened, instead of FP16 (stride 2 * ldy halves).
bool strata_dense_i8_f16o(const uint16_t* X, uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                          StrataDenseI8Buf& buf, void* stream, bool f32o = false, const StrataUpmixArgs* upmix = nullptr);
/// STRATA_DENSE_I8_F32O=1 (prints its line once).
bool strata_dense_i8_f32o_on();

/// STRATA_DENSE_I8_CHECK=N: the first N products are compared (0: none).  Counts the calls process-wide.
bool strata_dense_i8_check_take(int64_t& index);
/// After strata_dense_i8_f16o: compare Y's first rows (stride 2 * ldy halves) against ref (rows x N, stride N) and print.
void strata_dense_i8_check_report(int64_t index, const uint16_t* ref, const float* Y, int64_t rows, int64_t T, int64_t N,
                                  int64_t K, int64_t ldy, void* stream);
/// The FP16 reference buffer of STRATA_DENSE_I8_CHECK (grown; nullptr: no memory).
uint16_t* strata_dense_i8_ref(StrataDenseI8Buf& buf, int64_t bytes, void* stream);
void strata_dense_i8_free(StrataDenseI8Buf& buf);
