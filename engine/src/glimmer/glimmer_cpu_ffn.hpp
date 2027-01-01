#pragma once
// engine/src/glimmer/glimmer_cpu_ffn.hpp - Cleanroom CPU FFN slice & host KV attention interfaces.
//
// Computes host-owned SwiGLU FFN slices for T tokens (X [T, n_embd] FP32 -> Y_cpu [T, n_embd] FP32
// partial output, summed BEFORE post_ffw_norm):
//   A_s   = SiLU(X @ G_host.T) * (X @ U_host.T)   [T, C * group_dim]
//   Y_cpu = A_s @ D_host.T                         [T, n_embd]
//
// Supports all 25 standard GGUF quant types independently for gate, up, and down:
//   F32(0), F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q8_0(8),
//   Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14),
//   IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ1_S(19), IQ4_NL(20),
//   IQ3_S(21), IQ2_S(22), IQ4_XS(23), IQ1_M(29), BF16(30),
//   MXFP4(39), NVFP4(40), Q2_0(42).
//
// Strict per-TU SIMD isolation:
//   - glimmer_cpu_ffn_base.cpp    : baseline scalar + runtime CPUID dispatch (NO SIMD headers)
//   - glimmer_cpu_ffn_avx2.cpp    : AVX2 + FMA + F16C kernels only
//   - glimmer_cpu_ffn_avxvnni.cpp : AVX2 + FMA + F16C + 256-bit VEX AVX-VNNI kernels only
//   - glimmer_cpu_ffn_avx512.cpp  : AVX-512F/BW/VL/DQ + VNNI kernels only

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::glimmer {

// Standard GGUF tensor quantization type IDs (cleanroom qtype constants).
enum GlimmerQType : int {
    kQTypeF32     = 0,
    kQTypeF16     = 1,
    kQTypeQ4_0    = 2,
    kQTypeQ4_1    = 3,
    kQTypeQ5_0    = 6,
    kQTypeQ5_1    = 7,
    kQTypeQ8_0    = 8,
    kQTypeQ2_K    = 10,
    kQTypeQ3_K    = 11,
    kQTypeQ4_K    = 12,
    kQTypeQ5_K    = 13,
    kQTypeQ6_K    = 14,
    kQTypeIQ2_XXS = 16,
    kQTypeIQ2_XS  = 17,
    kQTypeIQ3_XXS = 18,
    kQTypeIQ1_S   = 19,
    kQTypeIQ4_NL  = 20,
    kQTypeIQ3_S   = 21,
    kQTypeIQ2_S   = 22,
    kQTypeIQ4_XS  = 23,
    kQTypeIQ1_M   = 29,
    kQTypeBF16    = 30,
    kQTypeMXFP4   = 39,
    kQTypeNVFP4   = 40,
    kQTypeQ2_0    = 42,
};

// Runtime SIMD backend selection.
enum class CpuSimdLevel : int {
    Auto       = -1,
    Base       = 0,
    Avx2       = 1,
    AvxVnni    = 2,
    Avx512Vnni = 3,
};

// Multi-token tiling width: weights are read once from RAM across up to kCpuFfnTileT tokens.
inline constexpr int kCpuFfnTileT = 16;

// Pre-quantized 32-element activation block (used by Q4_0/1, Q5_0/1, Q8_0, IQ4_NL, MXFP4, NVFP4, Q2_0).
// Keeps FP32 scale for precision and stores precomputed sums for asymmetric/offset dot products.
// `qs` is placed at offset 0 with alignas(32) so aligned 256-bit loads/stores never fault.
struct alignas(32) ActQ8_0Block {
    int8_t qs[32];
    float d;
    int32_t s;        // sum of qs[0..31]
    int16_t s16[2];   // sum of qs[0..15], qs[16..31] (for NVFP4 sub-blocks)
};

// Pre-quantized 256-element activation block (used by Q2_K..Q6_K, IQ1_*, IQ2_*, IQ3_*, IQ4_XS).
// `qs` is placed at offset 0 with alignas(32) so every 32-byte slice is 32-byte aligned.
struct alignas(32) ActQ8_KBlock {
    int8_t qs[256];
    int16_t bsums[16];  // sums of each 16-element slice
    float d;
};

// Reusable quantized activation workspace for a batch of T tokens and inner dimension K.
struct CpuFfnActBuf {
    int T = 0;
    int K = 0;
    bool has_q80 = false;
    bool has_q8k = false;
    const float* f32 = nullptr;   // borrowed pointer to [T, K] FP32 activations
    std::vector<ActQ8_0Block> q80; // [T * (K / 32)]
    std::vector<ActQ8_KBlock> q8k; // [T * (K / 256)]
};

// Read-only view of a quantized weight matrix with shape [n_out, n_in] in row-major block layout.
struct CpuMatrixView {
    const void* data = nullptr;
    int qtype = 0;
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
    float nvfp4_scale = 1.0f;
};

// Callback barrier invoked between (gate/up + SiLU) and down phases in multi-worker calls.
// Returning false signals cancellation.
using CpuFfnBarrierFn = void (*)(void* ctx, int phase);

// Parameters for a host-owned FFN slice covering C groups (n_ff_host = C * group_dim).
struct CpuFfnSliceParams {
    const float* x_f32 = nullptr;    // [T, n_embd]
    int T = 0;
    int n_embd = 6656;
    int c_groups = 0;                // host groups out of 78
    int group_dim = 256;

    CpuMatrixView gate;              // [c_groups * group_dim, n_embd]
    CpuMatrixView up;                // [c_groups * group_dim, n_embd]
    CpuMatrixView down;              // [n_embd, c_groups * group_dim]

    float* act_mid = nullptr;        // [T, c_groups * group_dim] scratch (SiLU(gate) * up)
    float* y_cpu = nullptr;          // [T, n_embd] output partial (summed BEFORE post_ffw_norm)

    CpuFfnActBuf* x_act = nullptr;   // optional pre-quantized input buffer for X
    CpuFfnActBuf* a_act = nullptr;   // optional pre-quantized intermediate buffer for A_s

    CpuSimdLevel simd_override = CpuSimdLevel::Auto;
    CpuFfnBarrierFn barrier_fn = nullptr;
    void* barrier_ctx = nullptr;
    bool accumulate_y = false;       // if true, adds into y_cpu instead of overwriting
};

// View of host-RAM global KV pages for optional CPU online-softmax attention partial.
struct CpuKvSliceView {
    const void* k_data = nullptr;
    const void* v_data = nullptr;
    int kv_qtype = kQTypeF16;        // supports F32(0), F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q8_0(8), BF16(30)
    int n_kv_heads = 2;
    int head_dim = 128;
    int page_size = 64;
    size_t k_page_bytes = 0;
    size_t v_page_bytes = 0;
    const int32_t* page_table = nullptr;
    int n_tokens = 0;
};

// --- Geometry & capability queries (implemented in glimmer_cpu_ffn_base.cpp) ---
bool cpu_ffn_block_geometry(int qtype, int& out_elems, int& out_bytes) noexcept;
size_t cpu_ffn_row_bytes(int qtype, int64_t cols) noexcept;
bool cpu_ffn_supported_qtype(int qtype) noexcept;
bool cpu_ffn_uses_q80(int qtype) noexcept;
bool cpu_ffn_uses_q8k(int qtype) noexcept;
const char* cpu_ffn_qtype_name(int qtype) noexcept;

CpuSimdLevel cpu_ffn_detect_simd() noexcept;
bool cpu_ffn_has_simd(CpuSimdLevel level) noexcept;
const char* cpu_ffn_simd_name(CpuSimdLevel level) noexcept;

// --- Activation quantization & tiled matvec/matmul dispatch ---
void cpu_ffn_quantize_acts(const float* x_f32, int T, int K,
                           bool need_q80, bool need_q8k,
                           CpuFfnActBuf& out,
                           CpuSimdLevel simd_override = CpuSimdLevel::Auto);

void cpu_ffn_dot_rows_tile(int qtype, const void* w_data, size_t w_row_bytes,
                           int n_in, int r0, int r1,
                           const CpuFfnActBuf& act, int t0, int nt,
                           float* out, int out_stride,
                           CpuSimdLevel simd_override = CpuSimdLevel::Auto);

// Pre-quantize input X once before waking worker threads (optional convenience).
void cpu_ffn_prepare_x(const CpuFfnSliceParams& p, CpuFfnActBuf& x_act_out);

// Row-parallel worker entrypoint.
// Shards output rows cleanly across [0, n_workers) with exactly 1 barrier between
// (gate/up + SiLU) and down phases.
void cpu_ffn_slice_worker(const CpuFfnSliceParams& p, int worker_id, int n_workers);

// Exact FP32 online-softmax attention partial over immutable host-RAM global KV pages.
// Outputs (m_cpu, l_cpu, u_cpu[head_dim]) where u_cpu[d] = sum exp(s_t - m_cpu) * v_t[d].
// Returns false if inputs or kv_qtype are unsupported.
bool cpu_attention_prefix_partial(const float* q_head, const CpuKvSliceView& kv,
                                  int kv_head_idx, int start_tok, int end_tok,
                                  float attn_scale,
                                  float& m_cpu, float& l_cpu, float* u_cpu);

// --- Internal per-TU dispatch hooks (do not call directly; use public API above) ---
namespace detail {

void quantize_acts_base(const float* x_f32, int T, int K,
                        bool need_q80, bool need_q8k, CpuFfnActBuf& out);
bool dot_rows_tile_base(int qtype, const void* w_data, size_t w_row_bytes,
                        int n_in, int r0, int r1,
                        const CpuFfnActBuf& act, int t0, int nt,
                        float* out, int out_stride);

bool quantize_acts_avx2(const float* x_f32, int T, int K,
                        bool need_q80, bool need_q8k, CpuFfnActBuf& out);
bool dot_rows_tile_avx2(int qtype, const void* w_data, size_t w_row_bytes,
                        int n_in, int r0, int r1,
                        const CpuFfnActBuf& act, int t0, int nt,
                        float* out, int out_stride);

bool dot_rows_tile_avxvnni(int qtype, const void* w_data, size_t w_row_bytes,
                           int n_in, int r0, int r1,
                           const CpuFfnActBuf& act, int t0, int nt,
                           float* out, int out_stride);

bool quantize_acts_avx512(const float* x_f32, int T, int K,
                          bool need_q80, bool need_q8k, CpuFfnActBuf& out);
bool dot_rows_tile_avx512(int qtype, const void* w_data, size_t w_row_bytes,
                          int n_in, int r0, int r1,
                          const CpuFfnActBuf& act, int t0, int nt,
                          float* out, int out_stride);

} // namespace detail
} // namespace strata::glimmer
