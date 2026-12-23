#pragma once
// =============================================================================
// ncsy_iq_esimd.hpp - Pure-ESIMD Xe2 INT8 XMX DPAS kernels for GGUF IQ*/Q4_K/Q8_0
// (0-byte-overhead SOA-16 + lossless R4 SOA-16) trunk, lm_head, and MoE experts.
// =============================================================================
#include "ncsy_iq.hpp"
#include "ncsy_kernels.hpp"

namespace ncsy {

// Quantize X[M, K] (F32, K % 256 == 0) into per-32 Q81Blk[M, K/32], plus Q81Tile8/Q81Tile8Split when M >= 2.
void iq_quant_x(sycl::queue& q, const float* X, int M, int K,
                Q81Blk* q_raw, Q81Tile8* q_tile8, Q81Tile8Split* q_split8);

// Fused clamped ReLU^2 + Q8_1 quantization for MoE W2 input H[M, 4096].
void iq_relu2_quant_x(sycl::queue& q, const float* H, int M, int K,
                      Q81Blk* q_raw, Q81Tile8* q_tile8, Q81Tile8Split* q_split8);

// Dense GEMV/GEMM: Y[M, N] = X[M, K] * W[N, K]^T for SOA-16 / R4_SOA16 matrices (N % 16 == 0, K % 256 == 0).
// Bit-exact across M=1 and M=2..8 verify!
bool iq_esimd_dense(sycl::queue& q, int code, const uint8_t* W, int N, int K, int M,
                    const Q81Blk* q_raw, const Q81Tile8* q_tile8, const Q81Tile8Split* q_split8,
                    float* Y, const IqTables& tbl);

// T=1 MoE decode: all `nitems` experts (same `code`, SOA-16 or R4_SOA16) in ONE launch.
// `q_raw` holds `nitems` quantized input rows (stride K/32 Q81Blks per item, or 1 shared row if shared_x=true).
bool iq_esimd_moe_multi(sycl::queue& q, int code, const MultiItem* items_d, int nitems, int N, int K,
                        const Q81Blk* q_raw, bool shared_x, const IqTables& tbl);

// T=2..8 deduplicated MoE verify: up to `max_items` unique experts (same `code`, SOA-16 or R4_SOA16),
// each with cnt=1..4 tokens sharing the expert weight load in ONE DPAS instruction (100% bit-exact to T=1!).
// `x_base` is the float base pointer (`xin10` for W1, `h10` for W2) so item.x[c] maps to q_raw row `(item.x[c] - x_base)/K`.
bool iq_esimd_moe_batch(sycl::queue& q, int code, const BatchMultiItem* bitems_d, int max_items,
                        const int32_t* d_nitems, int N, int K, const float* x_base,
                        const Q81Blk* q_raw, const IqTables& tbl);

// T>=9 prefill grouped MoE: `ntiles` tiles (each <= 16 rows, same `code`, SOA-16 or R4_SOA16) in ONE launch.
bool iq_esimd_moe_grouped(sycl::queue& q, int code, const Tile* tiles_d, int ntiles, int N, int K,
                          const Q81Blk* q_raw, float* Y, const int32_t* ymap, const IqTables& tbl);

}  // namespace ncsy
