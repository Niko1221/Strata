// src/kernels/cuda/shared_expert.cu - P2.S2: the shared expert.
//
// `ref/moe.py::shared_expert`, transcribed:
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)      <- SILU GOES ON GATE, not on up
//     h = h @ down_shexp.T                                (nt, n_embd)
//     g = sigmoid(x @ gate_inp_shexp)                     (nt,) ONE SCALAR PER TOKEN
//     return h * g[:, None]
//
// TWO THINGS HERE WERE BELIEVED WRONG FOR MANY ROUNDS and `docs/semantics.md` records both.  SILU GOES ON THE
// GATE TENSOR: the opposite reading is plausible, produces the right shapes, and is wrong.  And
// `ffn_gate_inp_shexp` is `(n_embd,)` whose output is "one value per token" - a SCALAR gate obtained by dotting
// that vector with the hidden state, NOT a per-expert gate and NOT a per-dimension elementwise one.  Both were
// live readings of the same shapes until the source comment settled them.
//
// The result is ADDED to the routed output - not router-weighted, not renormalised against it.
//
// The legacy canonical projections use their explicit Q8_0/Q8_K activation images. The optional native
// BF16 path affects only the scalar gate: it reads the original F32 input and uses pinned CUDA MMVF plus
// an FP32 sigmoid. Native projection overrides independently select CUDA Q8_1 MMVQ and FP32 SwiGLU.
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/lora.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#include "strata/kernels/fuse_decode.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/program/batch_window_planner.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <atomic>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <climits>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 128;
bool native_bf16 = false;

// `f32_to_f16` used to live here as a private copy.  Round 198 found it - and the identical one in
// `quantize_act.cu` - returning a NaN for every FINITE value that overflows fp16 (1e30, 65536, 1e45) instead
// of saturating to inf, because `exp >= 31` conflates an f32 inf/NaN with an out-of-range finite exponent.
// This file's fixture is all O(1), so it could not see it.  The conversion now lives in one place, with the
// regimes spelled out.

// silu(x) = x / (1 + exp(-x)), written as `ref/moe.py` writes it, in DOUBLE then cast - the reference works in
// float64 and a float32 exp differs in the last bits.  The multiplication by `up` is the reference's order.
__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double x = (double) gate[i];
    out[i] = (float) (x / (1.0 + exp(-x))) * up[i];
}

__global__ void native_swiglu_kernel(const float* gate, const float* up, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Pinned CUDA unary.cuh op_silu, then unary_gated_op_kernel's multiply.
    // Explicit intrinsics reproduce its --use_fast_math operations without
    // changing compilation of the default legacy arithmetic in this file.
    out[i] = __fdividef(gate[i], 1.0f + __expf(-gate[i])) * up[i];
}


__global__ void to_f16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f16_from_f32(in[i]);
}

// The per-token scalar gate: sigmoid(dot(x, w)) with w = `ffn_gate_inp_shexp` (n_embd,).
//
// **ONE THREAD WAS THE LARGEST SINGLE KERNEL IN THE MODEL, AND THE COMMENT DEFENDING IT SAID WHY IT SHOULD
// NOT BE.**  It read: "n_embd is 2560, so this is a short serial loop and the parallelism is elsewhere."
// 2560 iterations is not short when each one is a DOUBLE multiply-add.  This card's double rate is **1/64** of
// its float rate, so the loop is a 2560-long dependency chain through a 1/64-rate unit - tens of microseconds
// from the chain alone, before counting 2560 sequential global loads issued by one thread with no coalescing.
//
// MEASURED, and this is what the number looks like from outside: `shared_expert` is **0.2374 ms of a
// 0.8883 ms block - 26.7% of the whole block, 11.4 ms per token** - for three projections that read 5.5 MB and
// whose memory floor is 0.009 ms.  It is seven kernels, and six of them are GEMVs or elementwise passes over
// 640-2560 elements.  This is the one that cannot be explained by bandwidth.
//
// THE DOUBLE ACCUMULATOR IS KEPT.  `ref/gr.py` reduces in float64 and `block_sum` in `gr.cu` exists for the
// same reason - the summation order of a tree is not the reference's, so the defence is enough precision that
// the order stops mattering.  What changes is the CHAIN: ten terms per thread instead of 2560, then a
// tree-reduce.  Through a sigmoid, a 1e-16 relative difference in the dot is not a difference.
//
// **BOTH OPERANDS ARE BF16, AND THAT IS THE REFERENCE'S CONTRACT, NOT A STORAGE DETAIL.**  `gate_inp_shexp` is a
// BF16 weight, so ggml converts the activation to its `vec_dot_type` - BF16 - exactly as it does for the router
// (`docs/activation-contract.md`).  This kernel used to take `const float* w` while the LOADER had already
// re-rounded the tensor to 2 B/elem, so it read 2560 floats out of a 5120-byte buffer: 5120 B past the end of
// the tensor, inside the 4.5 GiB arena, where nothing faults.  The dot came out astronomically large, sigmoid
// saturated to 1.0, and `scale_kernel` multiplied the shared expert's output by it - which is why the FIRST
// symptom was 2560 non-finite outputs rather than a wrong scalar.
//
// A wrong scalar here is the quiet failure mode: sigmoid bounds the damage to [0,1], so a gate that should be
// 0.5 and reads 1.0 scales the shared expert by 2x and produces perfectly finite, perfectly plausible logits.
__device__ __forceinline__ double warp_sum_d(double v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

__global__ void scalar_gate_kernel(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w_bf16,
                                   float* __restrict__ out, int n_embd) {
    __shared__ double scratch[8];   // 8 warps: the launch is <<<1, 256>>>
    double acc = 0.0;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x)
        acc += (double) f32_from_bf16(x_bf16[i]) * (double) f32_from_bf16(w_bf16[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    acc = warp_sum_d(acc);
    if (lane == 0) scratch[warp] = acc;
    __syncthreads();
    const int nw = ((int) blockDim.x + 31) >> 5;
    if (warp == 0) {
        acc = (threadIdx.x < nw) ? scratch[threadIdx.x] : 0.0;
        acc = warp_sum_d(acc);
        if (threadIdx.x == 0) out[0] = (float) (1.0 / (1.0 + exp(-acc)));
    }
}

__global__ void scale_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= g[0];
}

__global__ void native_scalar_sigmoid_kernel(float* gate) {
    // Match the single-token CUDA sigmoid's FP32 fast-math operations without changing legacy kernels'
    // compilation flags. The dot product was already reduced by the pinned native MMVF implementation.
    gate[0] = __fdividef(1.0f, 1.0f + __expf(-gate[0]));
}
__global__ void native_scalar_sigmoid_multi_kernel(float* gate) {   // thread t = token t, same expression
    gate[threadIdx.x] = __fdividef(1.0f, 1.0f + __expf(-gate[threadIdx.x]));
}

/// The MoE block's final combination.  See the header for the two readings it exists to pin.
__global__ void moe_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                   const float* __restrict__ shared, float* __restrict__ y, int n_embd,
                                   int k, int has_shared) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) return;
    // Accumulate in DOUBLE, in the reference's own order (`for i in range(k): out[t] += w[t,i] * g[0]`).
    // f32 would be defensible for ten terms, but the reference is float64 and this is one line.
    double acc = 0.0;
    for (int e = 0; e < k; ++e) acc += (double) weights[e] * (double) parts[(size_t) e * n_embd + j];
    // The SHARED output is added PLAIN - not router-weighted, not renormalised against the routed sum.
    if (has_shared) acc += (double) shared[j];
    y[j] = (float) acc;
}

}  // namespace

void shared_expert_set_native_bf16(bool enabled) { native_bf16 = enabled; }
bool shared_expert_native_bf16_enabled() { return native_bf16; }

namespace {
__global__ void scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[(size_t) t * n + i] *= g[t];
}

__global__ void sigmoid_scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-g[t]));
        out[(size_t) t * n + i] *= gt;
    }
}

__global__ void sigmoid_scale_rows_vec4_kernel(float4* __restrict__ out4, const float* __restrict__ g, int n4) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-__ldg(g + t)));
        float4 v = out4[(size_t) t * n4 + i];
        v.x *= gt;
        v.y *= gt;
        v.z *= gt;
        v.w *= gt;
        out4[(size_t) t * n4 + i] = v;
    }
}

void launch_sigmoid_scale_rows(float* out, const float* g, int n_embd, int n_tok, cudaStream_t cs) {
    if ((n_embd & 3) == 0 && ((uintptr_t) out & 15u) == 0) {
        const int n4 = n_embd >> 2;
        sigmoid_scale_rows_vec4_kernel<<<dim3((unsigned) ((n4 + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            reinterpret_cast<float4*>(out), g, n4);
    } else {
        sigmoid_scale_rows_kernel<<<dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            out, g, n_embd);
    }
}

bool fused_swiglu_q81_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_FUSED_SWIGLU_Q81");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
}  // namespace

#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
namespace sh_w64_tc {

constexpr int kBN = 8;
[[maybe_unused]] constexpr int kQ8B = 34;          // sizeof(block_q8_0) = 2B half scale + 32B int8 qs
[[maybe_unused]] constexpr int kRowChunkB = 272;   // 8 Q8_0 blocks (256 K-elems) = 272 B = 17 x 16 B (16B aligned, 4-bank stagger!)
[[maybe_unused]] constexpr int kXRowStride = 272;  // 256 B + 16 B pad -> 4-bank stagger across tokens g=0..7 (0-way bank conflicts!)

struct alignas(4) ShQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(ShQ81Block) == 36, "ShQ81Block must match ggml block_q8_1");

__device__ __forceinline__ float sh_q8_half(uint32_t bits) {
    return __half2float(__ushort_as_half((uint16_t) bits));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void sh_mma_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Per-warp Swap-AB INT8 TC accumulate for 1 K-chunk (256 elems = 8 Q8_0 blocks) across 16 rows x <=8 tokens.
// Both w0/w1 (stride 272 B) and s_xq (stride 272 B) stagger by 4 banks across g=0..7 -> 0-way SMEM bank conflicts.
__device__ __forceinline__ void sh_mma_q8_256(
    const uint8_t* w0, const uint8_t* w1,
    const int8_t* s_xq, const float* s_dx,
    int g, int tig, float (&acc)[4]) {
    const int t0 = 2 * tig, t1 = t0 + 1;
    const int8_t* const x_tok = s_xq + g * kXRowStride + tig * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        // b_even = 2*j: (b_even * 34) % 4 == 0
        {
            const int b = 2 * j;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * kQ8B);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * kQ8B);
            const float dw0 = sh_q8_half(p0[0] & 0xffffu);
            const float dw1 = sh_q8_half(p1[0] & 0xffffu);
            const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
            const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
            const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
            const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32 + 16);
            int32_t d[4] = {0, 0, 0, 0};
            sh_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const float dx0 = s_dx[t0 * 8 + b];
            const float dx1 = s_dx[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
        // b_odd = 2*j + 1: (b_odd * 34 - 2) % 4 == 0 -> qs are 32-bit aligned (zero funnelshift!)
        {
            const int b = 2 * j + 1;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * kQ8B - 2);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * kQ8B - 2);
            const float dw0 = sh_q8_half(p0[0] >> 16);
            const float dw1 = sh_q8_half(p1[0] >> 16);
            const uint32_t a0 = p0[1 + tig];
            const uint32_t a2 = p0[5 + tig];
            const uint32_t a1 = p1[1 + tig];
            const uint32_t a3 = p1[5 + tig];
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32 + 16);
            int32_t d[4] = {0, 0, 0, 0};
            sh_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const float dx0 = s_dx[t0 * 8 + b];
            const float dx1 = s_dx[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
}
#endif

// Stage 1: Fused Q8_0 Gate+Up + SwiGLU + Q8_1 quantize (+ optional fused BF16 scalar gate dot in blockIdx.x == n_ff/32).
// Eliminates separate gate, up, swiglu_quant, and 1..4 sequential 1-CTA bf16_gemv_fp32_mmvf_multi launches,
// eliminates sh_gate/sh_up DRAM traffic, and scales 8 CTAs -> 136 CTAs at T=64 (17x SM fill on RTX 5090!).
__global__ void __launch_bounds__(128, 4) sh_gu_swiglu_q8_tc_w64_kernel(
    const uint8_t* w_gate_,
    const uint8_t* w_up_,
    const ShQ81Block* x_,
    ShQ81Block* hq_,
    const float* x_f32_,
    const uint16_t* gate_inp_bf16_,
    float* g_out_,
    int n_embd,
    int n_ff,
    int n_tok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    const uint8_t* STRATA_PDL_RESTRICT w_gate = w_gate_;
    const uint8_t* STRATA_PDL_RESTRICT w_up = w_up_;
    const ShQ81Block* STRATA_PDL_RESTRICT X = x_;
    ShQ81Block* STRATA_PDL_RESTRICT hq = hq_;
    const float* STRATA_PDL_RESTRICT x_f32 = x_f32_;
    const uint16_t* STRATA_PDL_RESTRICT gate_inp_bf16 = gate_inp_bf16_;
    float* STRATA_PDL_RESTRICT g_out = g_out_;

    __shared__ union {
        alignas(16) uint8_t sw[64 * kRowChunkB];      // 17,408 B
        struct {
            float gate[kBN][32];                      //  1,024 B
            float up[kBN][32];                        //  1,024 B
        } epi;
    } u;
    __shared__ alignas(16) int8_t s_xq[kBN * kXRowStride]; // 2,176 B
    __shared__ alignas(16) float s_dx[kBN * 8];            //   256 B

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..1 gate [0..31], 2..3 up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m_tile = (int) blockIdx.x;              // 0..n_ff/32-1 (GU), or n_ff/32 (optional scalar gate)
    const int m_tiles = n_ff >> 5;
    const int t_base = (int) blockIdx.y * kBN;        // 0, 8, 16, ...
    const int r_cnt = min(kBN, n_tok - t_base);
    if (r_cnt <= 0) {
        pdl_trigger();
        return;
    }

    // CTA-uniform branch: optional fused BF16 scalar gate (x @ gate_inp_bf16) for <=8 tokens in this T-tile.
    if (m_tile == m_tiles) {
        const int tk0 = warp;
        const int tk1 = warp + 4;
        float sum0 = 0.0f, sum1 = 0.0f;
        const int n_vec4 = n_embd >> 2;
        const uint2* const w4 = reinterpret_cast<const uint2*>(gate_inp_bf16);
        const float4* const x0 =
            (tk0 < r_cnt) ? reinterpret_cast<const float4*>(x_f32 + (size_t) (t_base + tk0) * (size_t) n_embd) : nullptr;
        const float4* const x1 =
            (tk1 < r_cnt) ? reinterpret_cast<const float4*>(x_f32 + (size_t) (t_base + tk1) * (size_t) n_embd) : nullptr;
        for (int k4 = lane; k4 < n_vec4; k4 += 32) {
            const uint2 wb = w4[k4];
            const float w0 = f32_from_bf16((uint16_t) (wb.x & 0xffffu));
            const float w1 = f32_from_bf16((uint16_t) (wb.x >> 16));
            const float w2 = f32_from_bf16((uint16_t) (wb.y & 0xffffu));
            const float w3 = f32_from_bf16((uint16_t) (wb.y >> 16));
            if (x0 != nullptr) {
                const float4 vx = x0[k4];
                sum0 = fmaf(vx.x, w0, sum0);
                sum0 = fmaf(vx.y, w1, sum0);
                sum0 = fmaf(vx.z, w2, sum0);
                sum0 = fmaf(vx.w, w3, sum0);
            }
            if (x1 != nullptr) {
                const float4 vx = x1[k4];
                sum1 = fmaf(vx.x, w0, sum1);
                sum1 = fmaf(vx.y, w1, sum1);
                sum1 = fmaf(vx.z, w2, sum1);
                sum1 = fmaf(vx.w, w3, sum1);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
        }
        pdl_trigger();
        if (lane == 0) {
            if (tk0 < r_cnt) g_out[t_base + tk0] = sum0;
            if (tk1 < r_cnt) g_out[t_base + tk1] = sum1;
        }
        return;
    }

    const int n_chunks = n_embd >> 8;                 // n_embd / 256
    const int nb_x = n_embd >> 5;                     // n_embd / 32
    const size_t row_bytes = (size_t) nb_x * (size_t) kQ8B;
    const int m0 = m_tile * 32;
    const uint8_t* const wg_base = w_gate + (size_t) m0 * row_bytes;
    const uint8_t* const wu_base = w_up + (size_t) m0 * row_bytes;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kc = 0; kc < n_chunks; ++kc) {
        // Load <=8 tokens x 8 Q8_1 blocks (64 blocks total; qs is 4-byte aligned in 36B struct)
        if (tid < 64) {
            const int tk = tid >> 3;
            const int b8 = tid & 7;
            uint32_t* dq = reinterpret_cast<uint32_t*>(s_xq + tk * kXRowStride + b8 * 32);
            if (tk < r_cnt) {
                const ShQ81Block* xb = X + (size_t) (t_base + tk) * (size_t) nb_x + kc * 8 + b8;
                s_dx[tid] = __low2float(xb->ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
#pragma unroll
                for (int q = 0; q < 8; ++q) dq[q] = sq[q];
            } else {
                s_dx[tid] = 0.0f;
                uint4* dq4 = reinterpret_cast<uint4*>(dq);
                dq4[0] = make_uint4(0u, 0u, 0u, 0u);
                dq4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // Coalesced 16-byte load of 32 gate rows (warps 0..1) + 32 up rows (warps 2..3), 17 uint4/row
        if (lane < 17) {
            const uint8_t* const base = (warp < 2) ? wg_base : wu_base;
            const int r0 = (warp & 1) * 16;
            const size_t k_off = (size_t) kc * (size_t) kRowChunkB + (size_t) lane * 16u;
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                const int sr = warp * 16 + i;
                *reinterpret_cast<uint4*>(u.sw + (size_t) sr * kRowChunkB + (size_t) lane * 16u) =
                    *reinterpret_cast<const uint4*>(base + (size_t) (r0 + i) * row_bytes + k_off);
            }
        }
        __syncthreads();

        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        sh_mma_q8_256(u.sw + (size_t) wr0 * kRowChunkB, u.sw + (size_t) wr1 * kRowChunkB,
                      s_xq, s_dx, g, tig, acc);
        __syncthreads();
    }

    pdl_trigger();

    // Union-SMEM epilogue -> exact native_swiglu_quantize_q8_1 formula + #606 finite guard
    const bool is_up = (warp >= 2);
    const int lr0 = (warp & 1) * 16 + g;
    const int lr1 = lr0 + 8;
    const int t0 = 2 * tig, t1 = t0 + 1;
    float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
    if (t0 < r_cnt) { dst_mat[t0][lr0] = acc[0]; dst_mat[t0][lr1] = acc[2]; }
    if (t1 < r_cnt) { dst_mat[t1][lr0] = acc[1]; dst_mat[t1][lr1] = acc[3]; }
    __syncthreads();

    for (int t = warp; t < r_cnt; t += 4) {
        const float gi = u.epi.gate[t][lane];
        const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), u.epi.up[t][lane]);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = q8_1_finite(__fdividef(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        ShQ81Block* out_b = hq + (size_t) (t_base + t) * (size_t) m_tiles + m_tile;
        out_b->qs[lane] = q;
        if (lane == 0) out_b->ds = q8_1_ds(d, sum);
    }
#else
    (void) w_gate_; (void) w_up_; (void) x_; (void) hq_;
    (void) x_f32_; (void) gate_inp_bf16_; (void) g_out_;
    (void) n_embd; (void) n_ff; (void) n_tok;
    __trap();
#endif
}

// Stage 2: Lock-free Q8_0 Swap-AB INT8 TC Down projection (64 output rows x <=8 tokens, 128 threads, 19.8 KiB SMEM),
// with optional inline sigmoid(g_in[t]) epilogue scaling (eliminates launch_sigmoid_scale_rows + out DRAM RMW!).
__global__ void __launch_bounds__(128, 4) sh_down_q8_tc_w64_kernel(
    const uint8_t* w_down_,
    const ShQ81Block* hq_,
    const float* g_in_,
    float* out_,
    int n_ff,
    int n_embd,
    int n_tok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    const uint8_t* STRATA_PDL_RESTRICT w_down = w_down_;
    const ShQ81Block* STRATA_PDL_RESTRICT hq = hq_;
    const float* STRATA_PDL_RESTRICT g_in = g_in_;
    float* STRATA_PDL_RESTRICT out = out_;

    __shared__ union {
        alignas(16) uint8_t sw[64 * kRowChunkB];           // 17,408 B
        alignas(16) float sout[kBN][64];                   //  2,048 B
    } u;
    __shared__ alignas(16) int8_t s_xq[kBN * kXRowStride]; //  2,176 B
    __shared__ alignas(16) float s_dx[kBN * 8];            //    256 B

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> 64 output rows
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m_tile = (int) blockIdx.x;                   // 0 .. n_embd/64 - 1
    const int t_base = (int) blockIdx.y * kBN;
    const int r_cnt = min(kBN, n_tok - t_base);
    if (r_cnt <= 0) {
        pdl_trigger();
        return;
    }

    const int n_chunks = n_ff >> 8;                        // n_ff / 256
    const int nb_h = n_ff >> 5;                            // n_ff / 32
    const size_t row_bytes = (size_t) nb_h * (size_t) kQ8B;
    const int m0 = m_tile * 64;
    const uint8_t* const wd_base = w_down + (size_t) m0 * row_bytes;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kc = 0; kc < n_chunks; ++kc) {
        if (tid < 64) {
            const int tk = tid >> 3;
            const int b8 = tid & 7;
            uint32_t* dq = reinterpret_cast<uint32_t*>(s_xq + tk * kXRowStride + b8 * 32);
            if (tk < r_cnt) {
                const ShQ81Block* hb = hq + (size_t) (t_base + tk) * (size_t) nb_h + kc * 8 + b8;
                s_dx[tid] = __low2float(hb->ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
#pragma unroll
                for (int q = 0; q < 8; ++q) dq[q] = sq[q];
            } else {
                s_dx[tid] = 0.0f;
                uint4* dq4 = reinterpret_cast<uint4*>(dq);
                dq4[0] = make_uint4(0u, 0u, 0u, 0u);
                dq4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 17) {
            const int r0 = warp * 16;
            const size_t k_off = (size_t) kc * (size_t) kRowChunkB + (size_t) lane * 16u;
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                const int sr = r0 + i;
                *reinterpret_cast<uint4*>(u.sw + (size_t) sr * kRowChunkB + (size_t) lane * 16u) =
                    *reinterpret_cast<const uint4*>(wd_base + (size_t) sr * row_bytes + k_off);
            }
        }
        __syncthreads();

        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        sh_mma_q8_256(u.sw + (size_t) wr0 * kRowChunkB, u.sw + (size_t) wr1 * kRowChunkB,
                      s_xq, s_dx, g, tig, acc);
        __syncthreads();
    }

    pdl_trigger();

    const int lr0 = warp * 16 + g;
    const int lr1 = lr0 + 8;
    const int t0 = 2 * tig, t1 = t0 + 1;
    if (t0 < r_cnt) { u.sout[t0][lr0] = acc[0]; u.sout[t0][lr1] = acc[2]; }
    if (t1 < r_cnt) { u.sout[t1][lr0] = acc[1]; u.sout[t1][lr1] = acc[3]; }
    __syncthreads();

    // Coalesced float4 stores (+ inline sigmoid(g_in[t]) scaling when scalar gate was fused in Stage 1).
    const int r = tid >> 4;
    const int c = (tid & 15) << 2;
    if (r < r_cnt) {
        float4 v = *reinterpret_cast<const float4*>(&u.sout[r][c]);
        if (g_in != nullptr) {
            const float gt = __fdividef(1.0f, 1.0f + __expf(-g_in[t_base + r]));
            v.x *= gt;
            v.y *= gt;
            v.z *= gt;
            v.w *= gt;
        }
        *reinterpret_cast<float4*>(out + (size_t) (t_base + r) * (size_t) n_embd + m0 + c) = v;
    }
#else
    (void) w_down_; (void) hq_; (void) g_in_; (void) out_; (void) n_ff; (void) n_embd; (void) n_tok;
    __trap();
#endif
}

static int mode() {
    const char* e = std::getenv("STRATA_SH_W64_TC");
    int want = -1;
    if (e != nullptr && e[0] != '\0') {
        want = std::atoi(e);
        if (want <= 0) return 0;
    } else if (strata::core::kqp_cuda_active() || strata::core::kqp_parallel_exact()) {
        // In 0-ULP exact / KQP_CUDA mode, skip non-0-ULP sh_w64_tc so wide windows stay bit-exact with T<=8.
        return 0;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    static std::atomic<int> cap[64]{};   // 0=unknown, -1=unsupported, 1=sm80+ opt-in, 2=desktop sm_120 default ON
    int c = cap[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int maj = 0, mnr = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        strata::cc_major_of(maj) >= 8 &&
                        cudaFuncGetAttributes(&fa, sh_gu_swiglu_q8_tc_w64_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) {
            (void) cudaGetLastError();
            c = -1;
        } else {
            c = (strata::sm120_default(maj, mnr) && !strata::qwen_defaults_026() && strata::nv8211_device(dev)) ? 2 : 1;   // desktop sm_120, a #8211 part: opt-in (strata/core/nv8211.hpp); sm_121 Spark opt-in only
        }
        cap[dev].store(c, std::memory_order_release);
    }
    if (c <= 0) return 0;
    if (want > 0) return want;
    if (!strata::program::batch_window_planner::allow_tier2_w64_tc(
            want, strata::program::batch_window_planner::planner_mode())) return 0;
    return c == 2 ? 1 : 0;
}

static bool enabled() { return mode() > 0; }

static bool launch(int n_tok, const float* x_f32, const NativeSharedWeights& nw, const void* x_q8_1,
                   const uint16_t* gate_inp_bf16, float* gate_scratch, float* g_out, float* out,
                   int64_t n_embd, int64_t n_ff, bool want_fuse_gate, bool& fused_gate_done, cudaStream_t cs) {
    fused_gate_done = false;
    const int m = mode();
    if (m <= 0) return false;
    const int min_tok = (m >= 2) ? 9 : 24;   // Default mode 1: T>=24 (wins T=32/64, 0 overhead on T=12/16); mode 2: T>=9
    if (n_tok < min_tok || nw.gate_type != 8 || nw.up_type != 8 || nw.down_type != 8) return false;
    if ((n_embd % 256) != 0 || (n_ff % 256) != 0 || n_embd <= 0 || n_ff <= 0) return false;
    if ((reinterpret_cast<uintptr_t>(nw.gate_data) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(nw.up_data) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(nw.down_data) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(out) & 15u) != 0) return false;
    // Prevent in-place multi-CTA read/write byte-range aliasing when caller passed x_q8_1_ready == nullptr
    // (x_q8_1 == nw.q8_1) or mtp.cpp passes x_q8_1_ready == nw.q8_1: redirect hq into unused `gate` buffer
    // (4*n_ff >= 1.125*n_ff B/tok) and verify zero byte-range overlap + 4B alignment on both x_q8_1 and hq_dst.
    const auto ranges_overlap = [](const void* a, size_t na, const void* b, size_t nb) -> bool {
        const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
        const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
        return (ua < ub + nb) && (ub < ua + na);
    };
    const size_t x_bytes = (size_t) n_tok * (size_t) (n_embd >> 5) * sizeof(ShQ81Block);
    const size_t h_bytes = (size_t) n_tok * (size_t) (n_ff >> 5) * sizeof(ShQ81Block);
    const size_t o_bytes = (size_t) n_tok * (size_t) n_embd * sizeof(float);
    if (x_q8_1 == nullptr || (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0) return false;
    void* hq_dst = (nw.q8_1 != nullptr && !ranges_overlap(x_q8_1, x_bytes, nw.q8_1, h_bytes))
                       ? nw.q8_1
                       : static_cast<void*>(gate_scratch);
    if (hq_dst == nullptr || (reinterpret_cast<uintptr_t>(hq_dst) & 3u) != 0 ||
        ranges_overlap(x_q8_1, x_bytes, hq_dst, h_bytes) ||
        ranges_overlap(out, o_bytes, hq_dst, h_bytes)) return false;

    const bool do_gate = want_fuse_gate && x_f32 != nullptr && gate_inp_bf16 != nullptr && g_out != nullptr &&
                         ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(gate_inp_bf16) & 7u) == 0);
    const unsigned nt_tiles = (unsigned) ((n_tok + kBN - 1) / kBN);
    const dim3 g_gu((unsigned) (n_ff >> 5) + (do_gate ? 1u : 0u), nt_tiles);
    const dim3 g_dn((unsigned) (n_embd >> 6), nt_tiles);
    launch_pdl(sh_gu_swiglu_q8_tc_w64_kernel, g_gu, dim3(128), 0, cs,
               static_cast<const uint8_t*>(nw.gate_data), static_cast<const uint8_t*>(nw.up_data),
               static_cast<const ShQ81Block*>(x_q8_1), static_cast<ShQ81Block*>(hq_dst),
               do_gate ? x_f32 : nullptr, do_gate ? gate_inp_bf16 : nullptr, do_gate ? g_out : nullptr,
               (int) n_embd, (int) n_ff, n_tok);
    launch_pdl(sh_down_q8_tc_w64_kernel, g_dn, dim3(128), 0, cs,
               static_cast<const uint8_t*>(nw.down_data), static_cast<const ShQ81Block*>(hq_dst),
               do_gate ? g_out : nullptr, out, (int) n_ff, (int) n_embd, n_tok);
    fused_gate_done = do_gate;
    return true;
}

}  // namespace sh_w64_tc
#endif

bool shared_expert_w64_tc_enabled() {
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    return sh_w64_tc::enabled();
#else
    return false;
#endif
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace sh_r97_wmma {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R97_SH_HAS_WMMA 1
using i8x8_t  = int __attribute__((ext_vector_type(2)));
using i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ i32x8_t wmma_s8(i8x8_t a, i8x8_t b, i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#else
#define R97_SH_HAS_WMMA 0
#endif

struct ShQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(ShQ81Block) == 36);

__device__ __forceinline__ uint2 sh_ld64_u(const uint8_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}
__device__ __forceinline__ float ld_fp16_b2(const uint8_t* p) {
    uint16_t h = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(h));
}

// 64 CTAs = dim3(512/16, 2) x 256 threads (8 waves = 512 waves = 8 waves/CU!).
// All 8 waves share ONE 4.7 KB s_xq[16][264] and split the 8 Q8_0 blocks (b = wave) -> 8x L0 cache-line sharing!
__global__ void __launch_bounds__(256) shared_gu_wmma_r97_kernel(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const ShQ81Block* __restrict__ xq, float* __restrict__ out_gate, float* __restrict__ out_up, int n_tok) {
#if R97_SH_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kPad];        // 4,224 B
            float s_xd[16][8];                         //   512 B
        } x;
        float s_red[8][16][16];                        // 8,192 B -> 8.2 KB total LDS!
    } u_sh;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;   // 0..7: b = wave!
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const bool is_up = (blockIdx.y != 0);
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const uint8_t* w_my = (is_up ? w_up : w_gate) + (size_t) r_my * 64u * 34u;
    float* dst = is_up ? out_up : out_gate;

    if (tid < 128) {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        if (tk >= n_tok) {
            u_sh.x.s_xd[tk][b] = 0.0f;
            uint2* d2 = reinterpret_cast<uint2*>(&u_sh.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
            d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int ch = 0; ch < 8; ++ch) {
        const int kb0 = ch * 8;
        if (tid < n_tok * 8) {
            const int tk = tid >> 3;
            const int b  = tid & 7;
            const ShQ81Block& xb = xq[(size_t) tk * 64u + (kb0 + b)];
            u_sh.x.s_xd[tk][b] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_sh.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
        }
        __syncthreads();
        const uint8_t* blk = w_my + (size_t) (kb0 + wave) * 34u;
        const float dw_my = ld_fp16_b2(blk);
        const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
        const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
        const int2 bv0 = *reinterpret_cast<const int2*>(&u_sh.x.s_xq[l16][wave * 32 + hi * 8]);
        const int2 bv1 = *reinterpret_cast<const int2*>(&u_sh.x.s_xq[l16][wave * 32 + 16 + hi * 8]);
        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
        dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
        const float dx = u_sh.x.s_xd[l16][wave];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
            acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
        }
        __syncthreads();
    }
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u_sh.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    if (tid < n_tok * 16) {
        const int tk = tid >> 4;
        const int rr = tid & 15;
        dst[(size_t) tk * 512u + row0 + rr] =
            ((u_sh.s_red[0][tk][rr] + u_sh.s_red[1][tk][rr]) + (u_sh.s_red[2][tk][rr] + u_sh.s_red[3][tk][rr])) +
            ((u_sh.s_red[4][tk][rr] + u_sh.s_red[5][tk][rr]) + (u_sh.s_red[6][tk][rr] + u_sh.s_red[7][tk][rr]));
    }
#else
    (void) w_gate; (void) w_up; (void) xq; (void) out_gate; (void) out_up; (void) n_tok;
#endif
}

// 128 CTAs = 2048/16 (2 CTAs/CU!) x 128 threads (4 waves = 512 waves = 8 waves/CU!).
// All 4 waves share ONE 4.7 KB s_xq[16][264] and split b=2*wave, 2*wave+1 -> 4x L0 cache-line sharing!
__global__ void __launch_bounds__(128) shared_down_wmma_r97_kernel(
    const uint8_t* __restrict__ w_down, const ShQ81Block* __restrict__ hq,
    float* __restrict__ out, int n_tok) {
#if R97_SH_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kPad];        // 4,224 B
            float s_xd[16][8];                         //   512 B
        } x;
        float s_red[4][16][16];                        // 4,096 B -> 4.7 KB total LDS!
    } u_dn;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const uint8_t* w_my = w_down + (size_t) (row0 + l16) * 16u * 34u;

    const int tk = tid >> 3;
    const int b_ld = tid & 7;
    if (tk >= n_tok) {
        u_dn.x.s_xd[tk][b_ld] = 0.0f;
        uint2* d2 = reinterpret_cast<uint2*>(&u_dn.x.s_xq[tk][b_ld * 32]);
        d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
        d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int ch = 0; ch < 2; ++ch) {
        const int kb0 = ch * 8;
        if (tk < n_tok) {
            const ShQ81Block& xb = hq[(size_t) tk * 16u + (kb0 + b_ld)];
            u_dn.x.s_xd[tk][b_ld] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_dn.x.s_xq[tk][b_ld * 32]);
            d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
        }
        __syncthreads();
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const uint8_t* blk = w_my + (size_t) (kb0 + b) * 34u;
            const float dw_my = ld_fp16_b2(blk);
            const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
            const int2 bv0 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[l16][b * 32 + hi * 8]);
            const int2 bv1 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[l16][b * 32 + 16 + hi * 8]);
            i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
            dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
            dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
            const float dx = u_dn.x.s_xd[l16][b];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
            }
        }
        __syncthreads();
    }
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u_dn.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 128) {
        const int tk_o = idx >> 4;
        const int rr = idx & 15;
        out[(size_t) tk_o * 2048u + row0 + rr] =
            (u_dn.s_red[0][tk_o][rr] + u_dn.s_red[1][tk_o][rr]) +
            (u_dn.s_red[2][tk_o][rr] + u_dn.s_red[3][tk_o][rr]);
    }
#else
    (void) w_down; (void) hq; (void) out; (void) n_tok;
#endif
}

__global__ void __launch_bounds__(128, 4) shared_down_swiglu_wmma_r97_kernel(
    const uint8_t* __restrict__ w_down, const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, int n_tok) {
#if R97_SH_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kPad];        // 4,224 B
            float s_xd[16][8];                         //   512 B
        } x;
        float s_red[4][16][16];                        // 4,096 B -> 4.7 KB total LDS!
    } u_dn;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const uint8_t* w_my = w_down + (size_t) (row0 + l16) * 16u * 34u;

    {
        const int tk0 = tid >> 3;
        const int b0  = tid & 7;
        if (tk0 >= n_tok) {
            u_dn.x.s_xd[tk0][b0] = 0.0f;
            uint2* d2 = reinterpret_cast<uint2*>(&u_dn.x.s_xq[tk0][b0 * 32]);
            d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
            d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int ch = 0; ch < 2; ++ch) {
        const int kb0 = ch * 8;
        const int total_blks = n_tok * 8;
        for (int idx = wave; idx < total_blks; idx += 4) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            const size_t off = (size_t) tk * 512u + (size_t) (kb0 + b) * 32u + (size_t) lane;
            const float gi = gate[off];
            const float ui = up[off];
            const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), ui);
            float amax = fabsf(xi);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            u_dn.x.s_xq[tk][b * 32 + lane] = q;
            if (lane == 0) u_dn.x.s_xd[tk][b] = __half2float(__float2half(d));
        }
        __syncthreads();
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const uint8_t* blk = w_my + (size_t) (kb0 + b) * 34u;
            const float dw_my = ld_fp16_b2(blk);
            const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
            const int2 bv0 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[l16][b * 32 + hi * 8]);
            const int2 bv1 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[l16][b * 32 + 16 + hi * 8]);
            i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
            dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
            dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
            const float dx = u_dn.x.s_xd[l16][b];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
            }
        }
        __syncthreads();
    }
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u_dn.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 128) {
        const int tk_o = idx >> 4;
        const int rr = idx & 15;
        out[(size_t) tk_o * 2048u + row0 + rr] =
            (u_dn.s_red[0][tk_o][rr] + u_dn.s_red[1][tk_o][rr]) +
            (u_dn.s_red[2][tk_o][rr] + u_dn.s_red[3][tk_o][rr]);
    }
#else
    (void) w_down; (void) gate; (void) up; (void) out; (void) n_tok;
#endif
}


__global__ void __launch_bounds__(256) shared_gu_wmma_t32_r97_kernel(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const ShQ81Block* __restrict__ xq, float* __restrict__ out_gate, float* __restrict__ out_up, int n_tok) {
#if R97_SH_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[32][kPad];        // 8,448 B
            float s_xd[32][8];                         // 1,024 B
        } x;
        float s_red[8][32][16];                        // 16,384 B -> 16 KB LDS (4 CTAs/CU!)
    } u_sh;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const bool is_up = (blockIdx.y != 0);
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const uint8_t* w_my = (is_up ? w_up : w_gate) + (size_t) r_my * 64u * 34u;
    float* dst = is_up ? out_up : out_gate;

    {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        if (tk >= n_tok) {
            u_sh.x.s_xd[tk][b] = 0.0f;
            uint2* d2 = reinterpret_cast<uint2*>(&u_sh.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
            d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
        }
    }

    float acc[2][8] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
    for (int ch = 0; ch < 8; ++ch) {
        const int kb0 = ch * 8;
        if (tid < n_tok * 8) {
            const int tk = tid >> 3;
            const int b  = tid & 7;
            const ShQ81Block& xb = xq[(size_t) tk * 64u + (kb0 + b)];
            u_sh.x.s_xd[tk][b] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_sh.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
        }
        __syncthreads();
        const uint8_t* blk = w_my + (size_t) (kb0 + wave) * 34u;
        const float dw_my = ld_fp16_b2(blk);
        const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
        const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
        float dw_v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int tk = mt * 16 + l16;
            const int2 bv0 = *reinterpret_cast<const int2*>(&u_sh.x.s_xq[tk][wave * 32 + hi * 8]);
            const int2 bv1 = *reinterpret_cast<const int2*>(&u_sh.x.s_xq[tk][wave * 32 + 16 + hi * 8]);
            i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
            dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
            dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
            const float dx = u_sh.x.s_xd[tk][wave];
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < n_tok) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u_sh.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 256) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        dst[(size_t) tk * 512u + row0 + rr] =
            ((u_sh.s_red[0][tk][rr] + u_sh.s_red[1][tk][rr]) + (u_sh.s_red[2][tk][rr] + u_sh.s_red[3][tk][rr])) +
            ((u_sh.s_red[4][tk][rr] + u_sh.s_red[5][tk][rr]) + (u_sh.s_red[6][tk][rr] + u_sh.s_red[7][tk][rr]));
    }
#else
    (void) w_gate; (void) w_up; (void) xq; (void) out_gate; (void) out_up; (void) n_tok;
#endif
}

__global__ void __launch_bounds__(128) shared_down_wmma_t32_r97_kernel(
    const uint8_t* __restrict__ w_down, const ShQ81Block* __restrict__ hq,
    float* __restrict__ out, int n_tok) {
#if R97_SH_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[32][kPad];        // 8,448 B
            float s_xd[32][8];                         // 1,024 B
        } x;
        float s_red[4][32][16];                        // 8,192 B -> 9.5 KB LDS!
    } u_dn;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const uint8_t* w_my = w_down + (size_t) (row0 + l16) * 16u * 34u;

    for (int idx = tid; idx < 32 * 8; idx += 128) {
        const int tk = idx >> 3;
        const int b  = idx & 7;
        if (tk >= n_tok) {
            u_dn.x.s_xd[tk][b] = 0.0f;
            uint2* d2 = reinterpret_cast<uint2*>(&u_dn.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
            d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
        }
    }

    float acc[2][8] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
    for (int ch = 0; ch < 2; ++ch) {
        const int kb0 = ch * 8;
        for (int idx = tid; idx < n_tok * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            const ShQ81Block& xb = hq[(size_t) tk * 16u + (kb0 + b)];
            u_dn.x.s_xd[tk][b] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_dn.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
        }
        __syncthreads();
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const uint8_t* blk = w_my + (size_t) (kb0 + b) * 34u;
            const float dw_my = ld_fp16_b2(blk);
            const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u_dn.x.s_xd[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < n_tok) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u_dn.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 128) {
        const int tk_o = idx >> 4;
        const int rr = idx & 15;
        out[(size_t) tk_o * 2048u + row0 + rr] =
            (u_dn.s_red[0][tk_o][rr] + u_dn.s_red[1][tk_o][rr]) +
            (u_dn.s_red[2][tk_o][rr] + u_dn.s_red[3][tk_o][rr]);
    }
#else
    (void) w_down; (void) hq; (void) out; (void) n_tok;
#endif
}

static bool launch(int n_tok, const NativeSharedWeights& nw, const void* x_q8_1,
                   float* gate, float* up, float* out, int64_t n_embd, int64_t n_ff, cudaStream_t cs) {
    if (!strata::core::r9700_q4_sh_wmma()) return false;
    if (n_tok < strata::core::r9700_q4_dense_wmma_min_t() || n_tok > 64 || n_embd != 2048 || n_ff != 512) return false;
    if (nw.gate_type != 8 || nw.up_type != 8 || nw.down_type != 8) return false;
#ifdef STRATA_Q4_LITE
    if (native_q8_0_is_inplace(nw.gate_data) || native_q8_0_is_inplace(nw.up_data) ||
        native_q8_0_is_inplace(nw.down_data)) return false;
#endif
    const auto* xq_all = static_cast<const ShQ81Block*>(x_q8_1);
    if (n_tok > 16 && n_tok <= 64) {
        for (int t0 = 0; t0 < n_tok; t0 += 32) {
            const int nt = (n_tok - t0 > 32) ? 32 : (n_tok - t0);
            const ShQ81Block* xq_sub = xq_all + (size_t) t0 * (2048u / 32u);
            float* g_sub = gate + (size_t) t0 * 512u;
            float* u_sub = up + (size_t) t0 * 512u;
            float* o_sub = out + (size_t) t0 * 2048u;
            if (nt > 16) {
                shared_gu_wmma_t32_r97_kernel<<<dim3(32u, 2u), 256u, 0, cs>>>(
                    static_cast<const uint8_t*>(nw.gate_data), static_cast<const uint8_t*>(nw.up_data),
                    xq_sub, g_sub, u_sub, nt);
                native_swiglu_quantize_q8_1(g_sub, u_sub, nw.q8_1, 512, nt, cs);
                shared_down_wmma_t32_r97_kernel<<<128u, 128u, 0, cs>>>(
                    static_cast<const uint8_t*>(nw.down_data), static_cast<const ShQ81Block*>(nw.q8_1), o_sub, nt);
            } else {
                shared_gu_wmma_r97_kernel<<<dim3(32u, 2u), 256u, 0, cs>>>(
                    static_cast<const uint8_t*>(nw.gate_data), static_cast<const uint8_t*>(nw.up_data),
                    xq_sub, g_sub, u_sub, nt);
                if (strata::core::r9700_q4_sh_fuse_swiglu()) {
                    shared_down_swiglu_wmma_r97_kernel<<<128u, 128u, 0, cs>>>(
                        static_cast<const uint8_t*>(nw.down_data), g_sub, u_sub, o_sub, nt);
                } else {
                    native_swiglu_quantize_q8_1(g_sub, u_sub, nw.q8_1, 512, nt, cs);
                    shared_down_wmma_r97_kernel<<<128u, 128u, 0, cs>>>(
                        static_cast<const uint8_t*>(nw.down_data), static_cast<const ShQ81Block*>(nw.q8_1), o_sub, nt);
                }
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    for (int t0 = 0; t0 < n_tok; t0 += 16) {
        const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
        const ShQ81Block* xq_sub = xq_all + (size_t) t0 * (2048u / 32u);
        float* g_sub = gate + (size_t) t0 * 512u;
        float* u_sub = up + (size_t) t0 * 512u;
        float* o_sub = out + (size_t) t0 * 2048u;
        shared_gu_wmma_r97_kernel<<<dim3(32u, 2u), 256u, 0, cs>>>(
            static_cast<const uint8_t*>(nw.gate_data), static_cast<const uint8_t*>(nw.up_data),
            xq_sub, g_sub, u_sub, nt);
        if (strata::core::r9700_q4_sh_fuse_swiglu()) {
            shared_down_swiglu_wmma_r97_kernel<<<128u, 128u, 0, cs>>>(
                static_cast<const uint8_t*>(nw.down_data), g_sub, u_sub, o_sub, nt);
        } else {
            native_swiglu_quantize_q8_1(g_sub, u_sub, nw.q8_1, 512, nt, cs);
            shared_down_wmma_r97_kernel<<<128u, 128u, 0, cs>>>(
                static_cast<const uint8_t*>(nw.down_data), static_cast<const ShQ81Block*>(nw.q8_1), o_sub, nt);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}


// ---- Addition 2 Stage 3A: 64-CTA Cooperative Persistent Router + ScalarGate + VRAM-Sorted Plan + Shared Expert ----
struct RshCoopScratchR97 {
    float* router_part = nullptr;  // 4 * 32 * 256 floats = 128 KB
    uint32_t* bar = nullptr;       // 64 uint32s (4 cache-line-isolated monotonic barrier counters)
    bool attempted = false;
};
static RshCoopScratchR97 g_rsh_coop_scr[64];

static void rsh_coop_ensure_scratch(int dev) {
    if (dev < 0 || dev >= 64) return;
    RshCoopScratchR97& s = g_rsh_coop_scr[dev];
    if (s.router_part != nullptr || s.attempted) return;
    s.attempted = true;
    if (cudaMalloc(&s.router_part, (size_t) 4u * 32u * 256u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s.bar, 64u * sizeof(uint32_t)) != cudaSuccess) {
        if (s.router_part) cudaFree(s.router_part);
        if (s.bar) cudaFree(s.bar);
        s.router_part = nullptr; s.bar = nullptr;
        (void) cudaGetLastError();
    } else {
        (void) cudaMemset(s.bar, 0, 64u * sizeof(uint32_t));
        (void) cudaStreamSynchronize(nullptr);
    }
}

__device__ __forceinline__ float rsh_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__device__ __forceinline__ float rsh_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void rsh_topk_256x8_warp(const float* __restrict__ logits,
                                                    int32_t* __restrict__ ids,
                                                    float* __restrict__ weights,
                                                    int lane) {
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = logits[lane + i * 32];
        values[i] = __isnanf(v) ? -3.402823466e+38f : v;
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = w_raw / selected_sum;
    }
}

template <int MTILE>
__global__ void __launch_bounds__(256, 1) router_shared_coop_r97_kernel(
    RouterSharedCoopArgsR97 a, float* __restrict__ router_part,
    uint32_t* __restrict__ bar, int n_tok, int vsort_mode) {
#if R97_SH_HAS_WMMA
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    constexpr int kRows = MTILE * 16;
    constexpr int kPad  = 264;

    __shared__ uint32_t s_gen;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kPad];   // 4,224 B / 8,448 B
            float s_xd[kRows][8];                    //   512 B / 1,024 B
        } x;
        float s_red[8][kRows][16];                   // 8,192 B / 16,384 B
        struct {
            float s_logits[256];
            float s_wsum[8];
        } rt;
        struct {
            int32_t s_cnt[256];
            int32_t s_grp_start[256];
            uint32_t s_key[256];
            int32_t s_pref[256];
            int32_t s_ids[256];
            int32_t s_rank[256];
            int32_t s_err;
            int32_t s_wsum[8];
        } pl;
    } u;

    const int cid  = (int) blockIdx.x;   // 0..63
    const int tid  = (int) threadIdx.x;  // 0..255
    const int wave = tid >> 5;           // 0..7
    const int lane = tid & 31;           // 0..31
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    if (tid == 0) s_gen = __hip_atomic_load(bar + 48, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t target = (gen + 1u) * 64u;

    auto coop_bar = [&](int slot) {
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(bar + slot * 16, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            while ((int32_t)(__hip_atomic_load(bar + slot * 16, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    };

    // ==================== PHASE 0A: Router (256 x 2048 BF16, 16 tiles x 4 K-splits = 64 CTAs) ====================
    {
        const int row_tile = cid >> 2;  // 0..15
        const int ks       = cid & 3;   // 0..3
        const int row0     = row_tile * 16;
        const int r_my     = row0 + l16;
        const int k_base   = ks * 512 + wave * 64;
        const uint16_t* w_row = a.w_router + (size_t) r_my * 2048u + k_base;

        auto split2 = [](float v, uint32_t& h, uint32_t& m) {
            uint32_t uv = __float_as_uint(v);
            uint32_t uh = (uv + 0x7fffu + ((uv >> 16) & 1u)) & 0xffff0000u;
            float r1 = v - __uint_as_float(uh);
            uint32_t u1 = __float_as_uint(r1);
            uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16;
            h = uh >> 16; m = um;
        };

        f32x8_t c_hi[MTILE], c_cor[MTILE];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            c_hi[mt]  = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            c_cor[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        }
#pragma unroll 1
        for (int k_step = 0; k_step < 64; k_step += 16) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k_step + hi * 8);
            const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
            const bf16x8_t aa = __builtin_bit_cast(bf16x8_t, wa);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
                uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
                if (tk < n_tok) {
                    const float* xp = a.x + (size_t) tk * 2048u + k_base + k_step + hi * 8;
                    const float4 x0 = *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    uint32_t h0, m0, h1, m1;
                    split2(x0.x, h0, m0); split2(x0.y, h1, m1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16);
                    split2(x0.z, h0, m0); split2(x0.w, h1, m1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16);
                    split2(x1.x, h0, m0); split2(x1.y, h1, m1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16);
                    split2(x1.z, h0, m0); split2(x1.w, h1, m1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16);
                }
                c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, __builtin_bit_cast(bf16x8_t, xb_md), c_cor[mt]);
                c_hi[mt]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, __builtin_bit_cast(bf16x8_t, xb_hi), c_hi[mt]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < n_tok) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = c_hi[mt][k] + c_cor[mt][k];
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_tok * 16; idx += 256) {
            const int tk = idx >> 4;
            const int rr = idx & 15;
            const float sum = ((u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr])) +
                              ((u.s_red[4][tk][rr] + u.s_red[5][tk][rr]) + (u.s_red[6][tk][rr] + u.s_red[7][tk][rr]));
            router_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * 256u + row0 + rr] = sum;
        }
        __syncthreads();
    }

    // ==================== PHASE 0B: Shared Scalar Gate (1 x 2048 BF16, 1 CTA per token!) ====================
    if (cid < n_tok) {
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(a.w_sgi);
        const float2* x2 = reinterpret_cast<const float2*>(a.x + (size_t) cid * 2048u);
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int p = tid + q * 256;
            const uint32_t pk = __ldg(w2 + p);
            const float2 xv = x2[p];
            s = __fmaf_rn(rsh_bf16_to_f32((uint16_t) pk), xv.x, s);
            s = __fmaf_rn(rsh_bf16_to_f32((uint16_t) (pk >> 16)), xv.y, s);
        }
        s = rsh_warp_sum(s);
        if (lane == 0) u.rt.s_wsum[wave] = s;
        __syncthreads();
        if (tid == 0) {
            a.sh_g[cid] = (u.rt.s_wsum[0] + u.rt.s_wsum[1] + u.rt.s_wsum[2] + u.rt.s_wsum[3]) +
                          (u.rt.s_wsum[4] + u.rt.s_wsum[5] + u.rt.s_wsum[6] + u.rt.s_wsum[7]);
        }
        __syncthreads();
    }

    // ==================== PHASE 0C: Shared Gate (512) + Shared Up (512) = 64 CTAs ====================
    {
        const bool is_up = (cid >= 32);
        const int row0 = (cid & 31) * 16;
        const uint8_t* w_my = static_cast<const uint8_t*>(is_up ? a.w_sh_up : a.w_sh_gate) + (size_t) (row0 + l16) * 64u * 34u;
        float* dst = is_up ? a.sh_up : a.sh_gate;
        const auto* xq = static_cast<const ShQ81Block*>(a.x_q8_1);

        for (int idx = tid; idx < kRows * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk >= n_tok) {
                u.x.s_xd[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }

        float acc[MTILE][8];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

#pragma unroll 1
        for (int ch = 0; ch < 8; ++ch) {
            const int kb0 = ch * 8;
            for (int idx = tid; idx < n_tok * 8; idx += 256) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                const ShQ81Block& xb = xq[(size_t) tk * 64u + (kb0 + b)];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
            }
            __syncthreads();
            const uint8_t* blk = w_my + (size_t) (kb0 + wave) * 34u;
            const float dw_my = ld_fp16_b2(blk);
            const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[tk][wave];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < n_tok) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_tok * 16; idx += 256) {
            const int tk = idx >> 4;
            const int rr = idx & 15;
            dst[(size_t) tk * 512u + row0 + rr] =
                ((u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr])) +
                ((u.s_red[4][tk][rr] + u.s_red[5][tk][rr]) + (u.s_red[6][tk][rr] + u.s_red[7][tk][rr]));
        }
    }

    coop_bar(0);
    if (cid == 0 && tid == 0) {
        __hip_atomic_store(bar + 48, gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // ==================== PHASE 1 (OVERLAPPED): Router Reduce+TopK (CTAs 0..T-1) + SwiGLU+Q8 (CTAs 32..32+T-1) ====================
    if (cid < n_tok) {
        const int tk = cid;
        const float lv =
            (router_part[((size_t) 0 * n_tok + tk) * 256u + tid] + router_part[((size_t) 1 * n_tok + tk) * 256u + tid]) +
            (router_part[((size_t) 2 * n_tok + tk) * 256u + tid] + router_part[((size_t) 3 * n_tok + tk) * 256u + tid]);
        u.rt.s_logits[tid] = lv;
        a.logits[(size_t) tk * 256u + tid] = lv;
        __syncthreads();
        if (wave == 0) {
            rsh_topk_256x8_warp(u.rt.s_logits, a.ids + (size_t) tk * 8u, a.weights + (size_t) tk * 8u, lane);
        }
    } else if (cid >= 32 && cid < 32 + n_tok) {
        const int tk = cid - 32;
        auto* hq_out = static_cast<ShQ81Block*>(a.sh_hq) + (size_t) tk * 16u;
        const float* gp = a.sh_gate + (size_t) tk * 512u;
        const float* up = a.sh_up   + (size_t) tk * 512u;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int blk_i = p * 8 + wave;
            const int col = blk_i * 32 + lane;
            const float gv = gp[col];
            const float xi = (gv / (1.0f + __expf(-gv))) * up[col];
            float amax = fabsf(xi), qsum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t qq = q8_1_quant(xi, d, amax);
            hq_out[blk_i].qs[lane] = qq;
            if (lane == 0) hq_out[blk_i].ds = q8_1_ds(d, qsum);
        }
    }

    coop_bar(1);

    // ==================== PHASE 2A (CTA 0 ONLY, OVERLAPPED WITH SHARED DOWN): Physical-VRAM-Sorted RoutePlan ====================
    if (cid == 0) {
        const int n = n_tok * 8;
        u.pl.s_cnt[tid] = 0;
        if (tid == 0) u.pl.s_err = 0;
        __syncthreads();

        int32_t my_eid = -1;
        int32_t my_rank = 0;
        if (tid < n) {
            my_eid = a.ids[tid];
            u.pl.s_ids[tid] = my_eid;
            const int32_t slot = (my_eid >= 0 && my_eid < 256) ? a.res_layer[my_eid] : -1;
            if (slot < 0) u.pl.s_err = 1;
            else {
                my_rank = atomicAdd(&u.pl.s_cnt[my_eid], 1);
                u.pl.s_rank[tid] = my_rank;
            }
        }
        __syncthreads();

        int32_t* counts = a.plan;
        int32_t* start  = a.plan + 4;
        int32_t* dst    = start + a.capx + 1;
        int32_t* tok    = dst + a.capx;
        const long long ptr_off = ((4 + (a.capx + 1) + 2 * a.capx) + 1) & ~1ll;
        unsigned long long* ptr = reinterpret_cast<unsigned long long*>(a.plan + ptr_off);
        int32_t* start2 = a.plan + ptr_off + 4 * a.capx;

        if (u.pl.s_err != 0) {
            if (tid == 0) {
                counts[0] = 0; counts[1] = 0; counts[2] = 0;
                if (a.plan_err != nullptr) { *a.plan_err = 1; __threadfence_system(); }
            }
        } else {
            const int cnt = u.pl.s_cnt[tid];
            uint32_t key = 0xFFFFFFFFu;
            if (cnt > 0) {
                const uint32_t slot = (uint32_t) a.res_layer[tid];
                uint32_t bkt = 0u;
                if (vsort_mode == 2) bkt = (cnt >= 4) ? 0u : 1u;
                else if (vsort_mode == 0) bkt = (uint32_t) (64 - cnt);
                key = (bkt << 24) | ((slot & 0xFFFFu) << 8) | (uint32_t) tid;
            }
            u.pl.s_key[tid] = key;
            __syncthreads();

            // 256-element parallel Bitonic Sort in shared memory (~0.6 us)
            for (int k = 2; k <= 256; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const uint32_t a_k = u.pl.s_key[tid];
                        const uint32_t b_k = u.pl.s_key[ixj];
                        const bool asc = ((tid & k) == 0);
                        if ((a_k > b_k) == asc) {
                            u.pl.s_key[tid] = b_k;
                            u.pl.s_key[ixj] = a_k;
                        }
                    }
                    __syncthreads();
                }
            }

            // Parallel prefix sum over sorted active experts (counts & starts)
            const uint32_t sk = u.pl.s_key[tid];
            const bool active = (sk != 0xFFFFFFFFu);
            const int eid_s = active ? (int) (sk & 0xFFu) : 0;
            const int c_val = active ? u.pl.s_cnt[eid_s] : 0;
            const int g_val = active ? 1 : 0;
            int pack = (c_val << 16) | g_val;
            int pref = pack;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, pref, d);
                if (lane >= d) pref += up;
            }
            if (lane == 31) u.pl.s_wsum[wave] = pref;
            __syncthreads();
            if (wave == 0) {
                int wp = (lane < 8) ? u.pl.s_wsum[lane] : 0;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const int up = __shfl_up_sync(0xffffffffu, wp, d);
                    if (lane >= d) wp += up;
                }
                if (lane < 8) u.pl.s_wsum[lane] = wp;
            }
            __syncthreads();
            const int w_off = (wave > 0) ? u.pl.s_wsum[wave - 1] : 0;
            const int excl = (pref + w_off) - pack;
            const int ent_start = excl >> 16;
            if (active) {
                const int32_t slot = a.res_layer[eid_s];
                u.pl.s_grp_start[eid_s] = ent_start;
                ptr[tid] = (unsigned long long) (a.cache_base + (a.slot_off ? (size_t) a.slot_off[slot] : (size_t) slot * (size_t) a.blob));
                start[tid] = ent_start;
            }
            if (tid == 255) {
                const int tot_pack = pref + w_off;
                const int n_grp = tot_pack & 0xFFFF;
                start[n_grp] = n;
                start2[0] = n;
                counts[0] = n_grp;
                counts[1] = n;
                counts[2] = 0;
            }
            __syncthreads();
            if (tid < n) {
                const int out_idx = u.pl.s_grp_start[u.pl.s_ids[tid]] + u.pl.s_rank[tid];
                dst[out_idx] = tid;
                tok[out_idx] = tid >> 3;
            }
        }
        __syncthreads();
    }

    // ==================== PHASE 2B: Shared Down (2048 x 512, 64 CTAs x 32 rows = 2 tiles/CTA) + Sigmoid Scale ====================
    {
        const int row_base  = cid * 32;
        const int half_tile = wave >> 2;   // 0: rows 0..15, 1: rows 16..31
        const int sw        = wave & 3;    // 0..3: 2 blocks per sub-wave
        const int r_my      = row_base + half_tile * 16 + l16;
        const uint8_t* w_my = static_cast<const uint8_t*>(a.w_sh_down) + (size_t) r_my * 16u * 34u;
        const auto* hq      = static_cast<const ShQ81Block*>(a.sh_hq);

        for (int idx = tid; idx < kRows * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk >= n_tok) {
                u.x.s_xd[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }

        float acc[MTILE][8];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

#pragma unroll 1
        for (int ch = 0; ch < 2; ++ch) {
            const int kb0 = ch * 8;
            for (int idx = tid; idx < n_tok * 8; idx += 256) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                const ShQ81Block& xb = hq[(size_t) tk * 16u + (kb0 + b)];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
            }
            __syncthreads();
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = sw * 2 + bi;
                const uint8_t* blk = w_my + (size_t) (kb0 + b) * 34u;
                const float dw_my = ld_fp16_b2(blk);
                const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
                const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
                float dw_v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = u.x.s_xd[tk][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < n_tok) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
            }
        }
        __syncthreads();

        for (int idx = tid; idx < n_tok * 32; idx += 256) {
            const int tk = idx >> 5;
            const int c32 = idx & 31;
            const int ht = c32 >> 4;
            const int rr = c32 & 15;
            const int w0 = ht * 4;
            const float val = (u.s_red[w0 + 0][tk][rr] + u.s_red[w0 + 1][tk][rr]) +
                              (u.s_red[w0 + 2][tk][rr] + u.s_red[w0 + 3][tk][rr]);
            const float g_sig = 1.0f / (1.0f + __expf(-a.sh_g[tk]));
            a.sh_out[(size_t) tk * 2048u + row_base + c32] = val * g_sig;
        }
    }
#else
    (void) a; (void) router_part; (void) bar; (void) n_tok; (void) vsort_mode;
#endif
}

}  // namespace sh_r97_wmma
#endif

void shared_expert_coop_init_r97() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_active()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) sh_r97_wmma::rsh_coop_ensure_scratch(dev);
#endif
}

bool router_shared_coop_r97(const RouterSharedCoopArgsR97& a, int n_tok, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_router_wmma() || !strata::core::r9700_q4_sh_wmma()) return false;
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_COOP_RSH", true);
    if (!on) return false;
    if (n_tok < strata::core::r9700_q4_dense_wmma_min_t() || n_tok > 32 || stream == nullptr) return false;
    if (!a.x || !a.x_q8_1 || !a.w_router || !a.w_sgi || !a.w_sh_gate || !a.w_sh_up || !a.w_sh_down ||
        !a.logits || !a.ids || !a.weights || !a.res_layer || !a.plan || !a.sh_g || !a.sh_gate || !a.sh_up || !a.sh_hq || !a.sh_out)
        return false;
#ifdef STRATA_Q4_LITE
    if (native_q8_0_is_inplace(a.w_sh_gate) || native_q8_0_is_inplace(a.w_sh_up) ||
        native_q8_0_is_inplace(a.w_sh_down)) return false;
#endif
    if ((reinterpret_cast<uintptr_t>(a.x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(a.w_router) & 15u) != 0)
        return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (sh_r97_wmma::g_rsh_coop_scr[dev].router_part == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            sh_r97_wmma::rsh_coop_ensure_scratch(dev);
    }
    auto& scr = sh_r97_wmma::g_rsh_coop_scr[dev];
    if (scr.router_part == nullptr || scr.bar == nullptr) return false;
    static const int vsort_mode = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_MOE_VSORT", 2);
    if (n_tok <= 16)
        sh_r97_wmma::router_shared_coop_r97_kernel<1><<<64u, 256u, 0, cs>>>(a, scr.router_part, scr.bar, n_tok, vsort_mode);
    else
        sh_r97_wmma::router_shared_coop_r97_kernel<2><<<64u, 256u, 0, cs>>>(a, scr.router_part, scr.bar, n_tok, vsort_mode);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) a; (void) n_tok; (void) stream;
    return false;
#endif
}

int shared_expert_w64_tc_min_tok() {
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    const int m = sh_w64_tc::mode();
    if (m <= 0) return 0;
    return (m >= 2) ? 9 : 24;
#else
    return 0;
#endif
}

void shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, const void* x_q8_1_ready, int lfuse, int loop_pass,
                         int64_t loop_layer, int64_t lora_layer) {
    const bool gate_deferred = (lfuse & 1) != 0, pair = (lfuse & 2) != 0;
#ifdef STRATA_WITH_LOOP
    const bool has_sh_lora = loop_pass >= 0 && loop_layer >= 0 && loop_adapter().has_sh_lora(loop_pass, loop_layer);
#else
    (void) loop_pass; (void) loop_layer;
    const bool has_sh_lora = false;
#endif
    const Lora& lr = lora();
    const bool lora_g = lora_layer >= 0 && lr.covers(LoraTarget::kShGate, lora_layer);
    const bool lora_u = lora_layer >= 0 && lr.covers(LoraTarget::kShUp, lora_layer);
    const bool lora_d = lora_layer >= 0 && lr.covers(LoraTarget::kShDown, lora_layer);
    const bool lora_sh = lora_g || lora_u || lora_d;
    if (n_tok < 1 || n_tok > kVerifyMaxT || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream)
        throw std::invalid_argument("shared_expert_multi: needs 1..8 tokens (16 in a wide build), native weights, scratch and a stream");
    cudaStream_t cs = (cudaStream_t) stream;
    // the activation's q8_1: the caller's (STRATA_VERIFY_QDEDUP, x_q8_1_ready) or the descriptor's, else quantized here
    const void* x_q8_1 = x_q8_1_ready ? x_q8_1_ready : nw.x_q8_1;
    if (!x_q8_1) {
        native_quantize_q8_1(x, nw.q8_1, (int) n_embd, n_tok, stream);
        x_q8_1 = nw.q8_1;
    }
    static const bool batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    bool w64_tc_gate_done = false;
    const bool want_w64_gate = !gate_deferred && native_bf16 && batch && n_tok > 1;
    bool w64_tc_ran = false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
    if (n_tok > 16 && n_tok <= 32 && nw.gate_type == 8 && nw.up_type == 8
        && !has_sh_lora && !lora_sh
        && native_t32_dense_exact_q8_multi(x_q8_1, (int) n_embd, n_tok,
                                           nw.gate_data, gate, (int) n_ff,
                                           nw.up_data, up, (int) n_ff,
                                           nullptr, nullptr, 0, stream)) {
        const int n_sh = (int) (n_ff * n_tok);
        if (fused_swiglu_q81_enabled()) {
            native_swiglu_quantize_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
        } else {
            native_swiglu_kernel<<<(unsigned) ((n_sh + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate, up, gate, n_sh);
            native_quantize_q8_1(gate, nw.q8_1, (int) n_ff, n_tok, stream);
        }
        native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
        w64_tc_ran = true;
    }
#endif
    if (!w64_tc_ran) {
        w64_tc_ran = !has_sh_lora && !lora_sh &&
                     sh_w64_tc::launch(n_tok, x, nw, x_q8_1, gate_inp_bf16, gate, g, out, n_embd, n_ff,
                                       want_w64_gate, w64_tc_gate_done, cs);
    }
    if (w64_tc_ran && w64_tc_gate_done) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
        return;
    }
    if (!w64_tc_ran) {
#endif
    bool gu_w32_done = false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
    if (n_tok > 16 && n_tok <= 32 && nw.gate_type == 8 && nw.up_type == 8) {
        gu_w32_done = native_q8_0_tc_exact_w32_multi(
            x_q8_1, (int) n_embd, n_tok,
            nw.gate_data, gate, (int) n_ff,
            nw.up_data, up, (int) n_ff,
            nullptr, nullptr, 0, stream);
    }
#endif
    if (!gu_w32_done) {
    // S26 STRATA_LFUSE (gate_deferred): gate and up in one launch where the pair applies (bitwise the two calls).
    // When interleaved MMVQ covers gate/up (e.g. IQ4_XS / Q4_K / Q5_K / Q6_K) and q8_1_il scratch is provided,
    // use bit-exact native_mmvq_il instead of plain native_mmvq for much higher memory bandwidth.
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    const bool r97_sh_ran = !has_sh_lora && !lora_sh && sh_r97_wmma::launch(n_tok, nw, x_q8_1, gate, up, out, n_embd, n_ff, cs);
    if (!r97_sh_ran) {
#endif
    const bool use_gu_il = (nw.q8_1_il != nullptr) && (n_tok >= 2) &&
                           (native_mmvq_il_supported(nw.gate_type, n_tok, (int) n_ff) ||
                            native_mmvq_il_supported(nw.up_type, n_tok, (int) n_ff));
    if (use_gu_il) {
        native_q8_1_interleave(x_q8_1, nw.q8_1_il, (int) n_embd, n_tok, stream);
        native_mmvq_il(nw.gate_type, nw.gate_data, x_q8_1, nw.q8_1_il, gate, (int) n_embd, (int) n_ff, n_tok, stream);
        native_mmvq_il(nw.up_type, nw.up_data, x_q8_1, nw.q8_1_il, up, (int) n_embd, (int) n_ff, n_tok, stream);
    } else if (!(nw.gate_type == 8 && nw.up_type == 8 &&
                 (
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
                  (n_tok > 16 && n_tok <= 32 &&
                   native_t32_dense_exact_q8_multi(x_q8_1, (int) n_embd, n_tok,
                                                   nw.gate_data, gate, (int) n_ff,
                                                   nw.up_data, up, (int) n_ff,
                                                   nullptr, nullptr, 0, stream)) ||
#endif
                  native_q8_0_tc_exact_v2_multi(x_q8_1, (int) n_embd, n_tok,
                                                nw.gate_data, gate, (int) n_ff,
                                                nw.up_data, up, (int) n_ff,
                                                nullptr, nullptr, 0, stream))) &&
               !((pair
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                  || ((strata::core::r9700_q4_mmvq_lds() || strata::core::kqp_amd_dec()) && n_tok <= 16)
                  || (strata::core::kqp_amd_wmma_dense() && n_tok >= 4 && n_tok <= 128)
#endif
                 ) && nw.gate_type == nw.up_type &&
                 native_mmvq_pair(nw.gate_type, nw.gate_data, nw.up_data, x_q8_1, gate, up, (int) n_embd, (int) n_ff,
                                  n_tok, stream))) {
        native_mmvq(nw.gate_type, nw.gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, n_tok, stream);
        native_mmvq(nw.up_type, nw.up_data, x_q8_1, up, (int) n_embd, (int) n_ff, n_tok, stream);
    }
    }
#ifdef STRATA_WITH_LOOP
    if (has_sh_lora) {
        loop_lora_add(x, (int) n_embd, gate, (int) n_ff, loop_pass, loop_layer, LoopTarget::kShGate, n_tok, stream);
        loop_lora_add(x, (int) n_embd, up, (int) n_ff, loop_pass, loop_layer, LoopTarget::kShUp, n_tok, stream);
    }
    const bool has_down_lora =
        has_sh_lora && loop_adapter().has_lora(loop_pass, loop_layer, LoopTarget::kShDown);
#else
    const bool has_down_lora = false;
#endif
    if (lora_g && lora_u) {
        const LoraGroupItem sh_gu[2] = {
            {lr.slot(LoraTarget::kShGate, lora_layer), gate, n_ff},
            {lr.slot(LoraTarget::kShUp, lora_layer), up, n_ff},
        };
        lora_apply_group(sh_gu, 2, x, n_embd, n_tok, stream);
    } else if (lora_g) {
        lora_apply(lr.slot(LoraTarget::kShGate, lora_layer), x, n_embd, n_tok, gate, n_ff, stream);
    } else if (lora_u) {
        lora_apply(lr.slot(LoraTarget::kShUp, lora_layer), x, n_embd, n_tok, up, n_ff, stream);
    }
    const int n = (int) (n_ff * n_tok);
    if (fused_swiglu_q81_enabled() && !has_down_lora && !lora_d) {
        native_swiglu_quantize_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
    } else {
        native_swiglu_kernel<<<(unsigned) ((n + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate, up, gate, n);
        native_quantize_q8_1(gate, nw.q8_1, (int) n_ff, n_tok, stream);
    }
    if (nw.q8_1_il != nullptr && n_tok >= 2 && native_mmvq_il_supported(nw.down_type, n_tok, (int) n_embd)) {
        native_q8_1_interleave(nw.q8_1, nw.q8_1_il, (int) n_ff, n_tok, stream);
        native_mmvq_il(nw.down_type, nw.down_data, nw.q8_1, nw.q8_1_il, out, (int) n_ff, (int) n_embd, n_tok, stream);
    } else {
        native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
    }
#ifdef STRATA_WITH_LOOP
    if (has_down_lora) {
        loop_lora_add(gate, (int) n_ff, out, (int) n_embd, loop_pass, loop_layer, LoopTarget::kShDown, n_tok, stream);
    }
#endif
    if (lora_d) lora_apply(lr.slot(LoraTarget::kShDown, lora_layer), gate, n_ff, n_tok, out, n_embd, stream);
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    }
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    }
#endif
    if (gate_deferred) {   // the caller computed g (raw) with the router and scales `out` in the combine
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
        return;
    }
    if (native_bf16 && batch && n_tok > 1) {   // one gemv for all rows (outputs identical), fused sigmoid+scale
        bf16_gemv_fp32_mmvf_multi(x, n_embd, gate_inp_bf16, g, 1, n_embd, 1, n_tok, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, n_tok, cs);
    } else if (native_bf16 && n_tok == 1) {
        bf16_gemv_fp32_mmvf(x, gate_inp_bf16, g, n_embd, 1, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, 1, cs);
    } else {
        for (int t = 0; t < n_tok; ++t) {
            if (native_bf16) {
                bf16_gemv_fp32_mmvf(x + (size_t) t * n_embd, gate_inp_bf16, g + t, n_embd, 1, stream);
                native_scalar_sigmoid_kernel<<<1, 1, 0, cs>>>(g + t);
            } else {
                scalar_gate_kernel<<<1, 256, 0, cs>>>(x_bf16 + (size_t) t * n_embd, gate_inp_bf16, g + t, (int) n_embd);
            }
        }
        scale_rows_kernel<<<dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            out, g, (int) n_embd);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
}

uint64_t shared_expert_scratch_bytes(int64_t n_ff) {
    // gate (n_ff f32) | up (n_ff f32) | q8_0 (n_ff/32*34) | q8k (n_ff/256*292) | g (1 f32), 16-byte aligned
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    return a * 2 + q0 + qk + 32;
}

void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32,
                   const NativeSharedWeights* native) {
    if (n_embd <= 0 || n_ff <= 0) return;
    const bool use_native = native_bf16;
    const bool native_gate = native && native->gate_data && native_mmvq_supported(native->gate_type);
    const bool native_up = native && native->up_data && native_mmvq_supported(native->up_type);
    const bool native_down = native && native->down_data && native_mmvq_supported(native->down_type);
    const bool native_projection = native_gate || native_up || native_down;
    if ((use_native || native_gate || native_up) && !x_f32)
        throw std::invalid_argument("shared_expert native input projection requires unrounded x_f32");
    if (native_projection) {
        if (!native->q8_1 || !stream || n_embd > INT_MAX || n_ff > INT_MAX)
            throw std::invalid_argument("shared_expert native projections require scratch, stream and int32 dimensions");
        // Validate every active shape before any kernel is enqueued.
        if (native_gate) native_mmvq_weight_bytes(native->gate_type, (int) n_embd, (int) n_ff);
        if (native_up) native_mmvq_weight_bytes(native->up_type, (int) n_embd, (int) n_ff);
        if (native_down) native_mmvq_weight_bytes(native->down_type, (int) n_ff, (int) n_embd);
    }
    if (scratch == nullptr) {
        std::fprintf(stderr, "shared_expert: scratch is null; the caller owns it "
                             "(see shared_expert_scratch_bytes)\n");
        std::exit(1);
    }
    // CARVED FROM THE CALLER'S SCRATCH.  This used to be four `cudaMalloc`s and four `cudaFree`s per call, which
    // is illegal during stream capture AND a token-path allocation - P2.T10 forbids both.
    uint8_t* p = (uint8_t*) scratch;
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    float* gate = (float*) p;
    float* up = (float*) (p + a);
    uint8_t* h_q8_0 = (uint8_t*) (p + a * 2);
    uint8_t* h_q8k = (uint8_t*) (p + a * 2 + q0);
    float* g = (float*) (p + a * 2 + q0 + qk);

    // WHICH ACTIVATION THIS PROJECTION WANTS, READ FROM ITS OWN FORM.  See `SForm::act_kind`: the three
    // families cannot be told apart by the other fields, so the kind is carried rather than derived.
    auto gemv = [&](const SForm& f, const uint8_t* codes, const float* scales, const float* off,
                    const uint8_t* act80, const uint8_t* actq8k, float* y, int64_t nin, int64_t nout) {
        if (f.code_bits == 2) {
            s2_gemv_q8(act80, codes, scales, y, nin, nout, tpr, stream);
        } else if (f.act_kind == 1) {
            s_gemv_q8k_split(actq8k, codes, scales, off, y, nin, nout, f, stream);
        } else {
            s_gemv_q8_0_split(act80, codes, scales, off, y, nin, nout, f, stream);
        }
    };

    const unsigned g_ff = (unsigned) ((n_ff + THREADS - 1) / THREADS);
    const unsigned g_embd = (unsigned) ((n_embd + THREADS - 1) / THREADS);

#if defined(STRATA_EXPERIMENTAL_SM60)
        if (strata::kernels::fuse_decode()) {
    // V100 (experimental sm_70 build): gate and up projections, then silu(gate) * up - ONE kernel when both
    // projections are S-family (`s_gemv_pair_silu`: one read of x, SwiGLU in the epilogue, `up` never
    // materialised).  The pair kernel is bit-exact vs the three-kernel sequence (shared row math, shared
    // SwiGLU expression).  The ready-made engine's path below is untouched.
    bool paired = false;
    if (!native_gate && !native_up) {
        paired = s_gemv_pair_silu(x_q8_0, x_q8k, gate_form, gate_codes, gate_scales, gate_off,
                                  up_form, up_codes, up_scales, up_off, gate, n_embd, n_ff, 32,
                                  native_projection ? 2 : 0, stream);
    }
    if (paired) {
        // `gate` already holds the products
    } else {
        const void* x_q8_1 = (native && native->x_q8_1) ? native->x_q8_1 : nullptr;
        if ((native_gate || native_up) && !x_q8_1) {
            native_quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, stream);
            x_q8_1 = native->q8_1;
        }
        if (native_gate)
            native_mmvq(native->gate_type, native->gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
        else
            gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
        if (native_up)
            native_mmvq(native->up_type, native->up_data, x_q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
        else
            gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
    }

    // down: (n_ff) -> (n_embd), and THE INTERMEDIATE IS QUANTIZED TO THE DOWN WEIGHT'S OWN CONTRACT - which is
    // what `ggml_mul_mat` does for every matmul in the model.  It used to be rounded to fp16 with no
    // justification beyond "the kernel takes fp16".
    //
    // When the pair kernel ran, `gate` already holds the products and only the quantizer is left.  Otherwise
    // silu(gate) * up AND the quantization are ONE kernel (was: swiglu pass, then quantize); the products
    // land in `gate` exactly as `swiglu_kernel` left them and the blocks are the same bytes the standalone
    // quantizers produced.  The legacy silu is the double-precision `ref/moe.py` form (`swilu_kind` 0).
    if (paired) {
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
        }
    } else if (native_projection) {
        native_swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
        }
    } else if (native_down) {
        // no fused entry for the Q8_1 contract; the swilu pass and the q8_1 quantizer stay separate
        swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);
        native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
    } else if (down_form.act_kind == 1) {
        if (n_ff % 256 != 0) {
            std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                 "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
            std::exit(1);
        }
        swilu_quantize_q8_K(gate, up, gate, n_ff, 0, h_q8k, stream);
    } else {
        swilu_quantize_q8_0(gate, up, gate, n_ff, 0, h_q8_0, stream);
    }
    if (native_down) {
        native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
    } else {
        gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
    }
        } else
#endif
        {
    // gate and up projections, then silu(gate) * up in place in `gate`
    const void* x_q8_1 = (native && native->x_q8_1) ? native->x_q8_1 : nullptr;
    if ((native_gate || native_up) && !x_q8_1) {
        native_quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, stream);
        x_q8_1 = native->q8_1;
    }
    if (native_gate)
        native_mmvq(native->gate_type, native->gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
    else
        gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
    if (native_up)
        native_mmvq(native->up_type, native->up_data, x_q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
    else
        gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
    if (native_projection && native_down && fused_swiglu_q81_enabled()) {
        native_swiglu_quantize_q8_1(gate, up, native->q8_1, (int) n_ff, 1, stream);
        native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
    } else {
        if (native_projection)
            native_swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);
        else
            swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);

        // down: (n_ff) -> (n_embd), and THE INTERMEDIATE IS QUANTIZED TO THE DOWN WEIGHT'S OWN CONTRACT - which is
        // what `ggml_mul_mat` does for every matmul in the model.  It used to be rounded to fp16 with no
        // justification beyond "the kernel takes fp16".
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
            native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else if (down_form.code_bits == 2) {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        }
    }
        }

    // the per-token scalar gate, then the multiply.  Note the gate is computed from `x`, the ORIGINAL hidden
    // state, not from anything the expert produced. The historical branch uses BF16-rounded inputs; the
    // native branch uses the pinned CUDA FP32 activation contract.
    // `<<<1, 256>>>`: one block, because the output is ONE scalar and a second block would only add a global
    // round trip.  256 threads is the reduction's width, not the problem's size.
    if (use_native) {
        bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, g, n_embd, 1, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, 1, (cudaStream_t) stream);
    } else {
        scalar_gate_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(x_bf16, gate_inp_bf16, g, (int) n_embd);
        scale_kernel<<<g_embd, THREADS, 0, (cudaStream_t) stream>>>(out, g, (int) n_embd);
    }

    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "shared_expert: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd,
                 int64_t k, void* stream) {
    if (n_embd <= 0 || k <= 0) return;
    // k > 64 is refused rather than truncated: silently summing the first 64 of a longer list would be a
    // wrong answer that looks like a right one, and no geometry in this artifact comes close to it.
    if (k > 64) {
        std::fprintf(stderr, "moe_combine: k = %lld exceeds 64\n", (long long) k);
        std::exit(1);
    }
    const unsigned grid = (unsigned) ((n_embd + THREADS - 1) / THREADS);
    moe_combine_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(parts, weights, shared, y, (int) n_embd,
                                                                   (int) k, shared != nullptr);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "moe_combine: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

}  // namespace strata::kernels
