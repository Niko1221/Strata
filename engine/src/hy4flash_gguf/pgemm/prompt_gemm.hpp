// Strata's own prompt GEMM for the Hy4-Flash GGUF engine: quantised weights times a batch of activation rows.
//
// Clean-room module. Written from the call contracts of the engine (mat.cu, prefill_moe.cu, forward.cu) and from
// phaseA-tests/hy4gguf/FORMAT-SPEC.md; no third-party kernel source was read for it.
//
// Weights stay in their GGUF blocks (Q4_K, Q6_K, Q8_0). Activations are rounded once per 32-value block to
// signed 8-bit integers with a float scale (`quantize`), the integer products are exact, and the per-block float scales are
// applied in fp32. `xq` is opaque to the callers: they only size it with `q8_bytes` and hand it back to `Context::run`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace strata::hy4_flash::pgemm {

/// The weight type ids are the GGUF ones (full 15-format quant coverage).
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ2_K = 10;
constexpr int kTypeQ3_K = 11;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeIQ2_XXS = 16;
constexpr int kTypeIQ2_XS = 17;
constexpr int kTypeIQ3_XXS = 18;
constexpr int kTypeIQ4_NL = 20;
constexpr int kTypeIQ3_S = 21;
constexpr int kTypeIQ2_S = 22;
constexpr int kTypeIQ4_XS = 23;
constexpr int kTypeMXFP4 = 39;
constexpr int kTypeNVFP4 = 40;
constexpr int kTypeQ1_0 = 41;

/// This build has the prompt-GEMM path.
bool built();

/// The type has a prompt kernel in this build.
bool supported(int ggml_type);

/// A kernel configuration exists for `w_rows` rows of this type. False never aborts: the caller keeps its own path.
bool fits(int ggml_type, std::int64_t w_rows);

/// Whether a DENSE projection (one matrix, every activation row) of this shape should take the int8 prompt GEMM.
/// Q8_0: no. Measured on an RTX A4000 (phaseA-tests/notes-hy4-clean-pg.md, `pgemm_test --bench --cfg -1 --only sweep`), our own
/// dequantise-to-fp16 + cuBLAS (DenseGemm) is as fast at 128 tokens and about 1.2 to 3 times faster from 256 tokens up for every Q8_0 dense
/// shape of the model, and 1.7 times faster at the 1024-token chunk; the int8 kernel only wins below ~100 tokens, and only on
/// large matrices. The answer does not depend on the token count on purpose: a token must not get different rounding
/// (int8 activation blocks vs fp16 inputs) because it landed in a short last chunk. K-quant dense weights (none occur in the model) take the
/// cuBLAS path as well (it handles them). STRATA_PGEMM_DENSE_INT8=1 sends every dense projection to the int8 kernel (A/B).
bool dense_fits(int ggml_type, std::int64_t w_rows, std::int64_t w_cols);

/// Whether any dense projection can take the int8 prompt GEMM in this process. Only STRATA_PGEMM_DENSE_INT8=1 makes it so: dense Q8_0 goes to
/// cuBLAS, and no dense K-quant weight occurs in the model (should one, its projection takes the cuBLAS path too, which handles K-quants).
/// The caller (mat_ctx) allocates the int8 activation images only when this is true.
bool dense_int8_possible();

/// Bytes of `rows` quantised activation rows of `cols` values: `ceil(cols / 32)` blocks of 40 bytes (own/act_format.hpp,
/// rule E) per row, no padding. `xq` must be 4-byte aligned (the engine's arenas are 16).
std::size_t q8_bytes(std::int64_t rows, std::int64_t cols);

/// Bytes of one `[rows, cols]` weight matrix in `type` (rows x cols/block x block bytes).
std::size_t matrix_bytes(int type, std::int64_t rows, std::int64_t cols);

/// Row `i` of the output is row `ids[i]` of `x` (or row `i` when `ids == nullptr`); `x` has `ld` floats per row.
void quantize(const float* x, const std::int32_t* ids, void* xq, int type, std::int64_t cols, std::int64_t ld,
              std::int64_t rows, void* stream);

/// The rows `quantize(x, src, ...)` would write for `tokens * k_used` expert-ordered rows, but each token's row is
/// rounded once and stored at every row `slot[t * k_used + j]` (`slot` is the inverse of `src`). Same bytes as the plain call.
void quantize_scatter(const float* x, const std::int32_t* slot, const std::int32_t* src, void* xq, int type,
                      std::int64_t cols, std::int64_t ld, std::int64_t tokens, int k_used, void* stream);

/// dst[i] = i
void iota(std::int32_t* dst, std::int64_t n, void* stream);

/// Bytes the kernels may read past the end of a weight matrix. Zero: the kernels stay inside the matrix.
std::size_t overread_bytes(int type, std::int64_t cols);
constexpr std::size_t kSlotGuard = 0;

/// One launch: for each of `n` weight matrices z, the activation rows [bounds[z], bounds[z+1]) of `xq` times matrix z
/// (`w_rows` x `w_cols`, `expert_bytes` apart from `w`), F32 into `dst[ids[r] * ld_dst + j]`. Overwrites; never accumulates.
struct Product {
    const void* w = nullptr;
    int type = 0;
    std::int64_t w_rows = 0, w_cols = 0;
    std::size_t expert_bytes = 0;
    int n = 1;
    const void* xq = nullptr;
    const std::int32_t* bounds = nullptr;   ///< device, n + 1 ints, absolute row numbers
    const std::int32_t* ids = nullptr;      ///< device: output row = ids[row]
    std::int64_t total_rows = 0;
    std::int64_t max_rows = 0;              ///< the largest range (sizes the grid)
    std::int64_t opt_rows = 0;              ///< a performance hint only; 0 = max_rows
    const std::int32_t* host_counts = nullptr;  ///< optional host array [n] of exact row counts per group for compact bucketed tile dispatch
    float* dst = nullptr;
    std::int64_t ld_dst = 0;
};

/// Enqueues on the given stream; never synchronises.
class Context {
public:
    Context();
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    /// True when `run` would launch this product (type, K multiple of the block, 2-byte aligned weights, 4-byte aligned
    /// activation image, a device of compute capability >= 6.1). `run` of a product that fails this launches nothing.
    bool can_run(const Product& p) const;
    void run(const Product& p, void* stream);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Zero-env dispatch telemetry counters for prompt GEMM turbo path.
struct Stats {
    std::uint64_t bucketed_launches = 0;
    std::uint64_t decoded_tile_launches = 0;
    std::uint64_t legacy_launches = 0;
};
Stats stats();

/// Test hook: path 0 = automatic (tensor cores on sm_80+, else dp4a), 1 = force the dp4a path; cfg -1 = automatic tile
/// configuration, 0..2 = force one. Every combination gives the same bits.
void test_force(int path, int cfg);

}  // namespace strata::hy4_flash::pgemm
