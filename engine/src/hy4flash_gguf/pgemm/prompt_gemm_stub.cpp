// The prompt GEMM is not built yet: every query says "no", so the engine keeps its in-tree paths (the quantised
// matvec per column, or dequantise + cuBLAS). Replaced by prompt_gemm.cu once the kernels exist.
#include "prompt_gemm.hpp"

namespace strata::hy4_flash::pgemm {

bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, std::int64_t) { return false; }
std::size_t q8_bytes(std::int64_t, std::int64_t) { return 0; }
std::size_t matrix_bytes(int, std::int64_t, std::int64_t) { return 0; }
void quantize(const float*, const std::int32_t*, void*, int, std::int64_t, std::int64_t, std::int64_t, void*) {}
void quantize_scatter(const float*, const std::int32_t*, const std::int32_t*, void*, int, std::int64_t, std::int64_t,
                      std::int64_t, int, void*) {}
void iota(std::int32_t*, std::int64_t, void*) {}
std::size_t overread_bytes(int, std::int64_t) { return 0; }

Context::Context() = default;
Context::~Context() = default;
void Context::run(const Product&, void*) {}

}  // namespace strata::hy4_flash::pgemm
