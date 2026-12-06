// include/strata/prefill/dense_q8_tc.hpp - Clean-room MIT exact per-32 Q8_0 planar INT8 Tensor Core dense prefill.
//
// MIT License
// Copyright (c) 2026 Strata contributors
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill::dense_q8_tc {

/// Per-Gemm scratch + opt-in activation reuse cache (CUDA device memory, freed by ~State).
struct State {
    uint8_t* buf = nullptr;
    size_t cap = 0;
    const uint16_t* cached_x = nullptr;
    int64_t cached_T = 0;
    int64_t cached_K = 0;
    bool reuse_enabled = false;

    State() = default;
    ~State();
    State(const State&) = delete;
    State& operator=(const State&) = delete;

    void invalidate() { cached_x = nullptr; }
    void set_reuse(bool on) {
        reuse_enabled = on;
        cached_x = nullptr;
    }
};

/// True when the current CUDA device has compute capability >= 8.0 and this binary carries an sm_80+ image for the kernel.
bool available();

/// True when STRATA_PF_Q8_TC enables the planar Q8_0 INT8 Tensor Core path on the current device
/// (=0 disables, =1 enables on any sm_80+, unset defaults ON for desktop sm_120 only).
bool enabled();

/// Y[T, N] (fp32, row stride ldy) = X_f16[T, K] (fp16) . W_q8_0[N, K]^T (GGUF block_q8_0, 34 B / 32 vals).
/// Quantizes X_f16 on the fly to exact per-32 symmetric INT8 + FP32 scale in `st` (reusing when `st.reuse_enabled`
/// matches `(X_f16, T, K)`), then runs 64x128 mma.s8.m16n8k32 directly against native block_q8_0 weights.
/// Returns false (nothing launched) when disabled, unsupported, or shape/alignment falls outside the fast path.
bool gemm_f16_q8_0(State& st, const uint16_t* X_f16, const void* W_q8_0, float* Y, int64_t T, int64_t N, int64_t K,
                   int64_t ldy, float beta, void* stream);

/// Direct entry point for parity/benchmark tests: bypasses the STRATA_PF_Q8_TC env check while still enforcing
/// `available()` and all shape/alignment guards.
bool gemm_f16_q8_0_direct(State& st, const uint16_t* X_f16, const void* W_q8_0, float* Y, int64_t T, int64_t N,
                          int64_t K, int64_t ldy, float beta, void* stream);

}  // namespace strata::prefill::dense_q8_tc
