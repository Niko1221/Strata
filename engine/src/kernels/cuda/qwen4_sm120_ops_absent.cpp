#include "strata/kernels/qwen4_sm120_ops.hpp"

namespace strata::kernels {

bool qwen4_sm120_ops_compiled() noexcept { return false; }
bool qwen4_sm120_ops_enabled() noexcept { return false; }
void qwen4_sm120_prewarm() noexcept {}

bool qwen4_sm120_try_dense_q8_0(const void*, const void*, float*, int, int, int, void*) noexcept { return false; }
bool qwen4_sm120_try_dense_q4_k(const void*, const void*, float*, int, int, int, void*) noexcept { return false; }
bool qwen4_sm120_try_dense_bf16(const void*, const float*, float*, int, int, int, void*) noexcept { return false; }

bool qwen4_sm120_bench_dense_f32(int, int, const void*, const float*, float*, int, void*, bool) noexcept { return false; }
bool qwen4_sm120_bench_dense_q81(int, int, const void*, const int8_t*, const void*, float*, int, void*, bool) noexcept { return false; }
bool qwen4_sm120_quantize_act(const float*, int8_t*, void*, int, int, void*, bool) noexcept { return false; }

}  // namespace strata::kernels
