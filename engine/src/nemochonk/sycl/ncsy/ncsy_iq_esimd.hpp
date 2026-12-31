#pragma once
// =============================================================================
// ncsy_iq_esimd.hpp - Wave-2 Pure-ESIMD Xe2 INT8 XMX DPAS kernels for GGUF
// IQ*/Q4_K/Q8_0 (0-byte-overhead SOA-16 + lossless R4 SOA-16) and F32 dense.
// =============================================================================
#include "ncsy_iq.hpp"
#include "ncsy_kernels.hpp"

namespace ncsy {

// Single-pass ESIMD GRF128 quantizer: X[M, K] (F32, K % 256 == 0) -> Q81Blk (if q_raw) and/or Q81Tile8 (if q_tile8).
void iq_quant_x(sycl::queue& q, const float* X, int M, int K,
                Q81Blk* q_raw, Q81Tile8* q_tile8, Q81Tile8Split* q_split8);

// Fused clamped ReLU^2 + Q8_1 quantization for MoE W2 input H[M, 4096].
void iq_relu2_quant_x(sycl::queue& q, const float* H, int M, int K,
                      Q81Blk* q_raw, Q81Tile8* q_tile8, Q81Tile8Split* q_split8);

// Fused MoE prefill tile quantizer into contiguous bucketed Q81Tile8[ntiles * (NT/8) * (K/32)]:
//   - If gather_rows != nullptr: reads X[gather_rows[tl.row0 + r]] directly (fuses gather + quantize for W1!)
//   - If do_relu2 == true: applies clamped ReLU^2 before quantizing (fuses relu2 + quantize for W2!)
void iq_quant_moe_tiles(sycl::queue& q, const float* X, const int32_t* gather_rows,
                        const Tile* tiles_d, int ntiles, int NT, int K,
                        bool do_relu2, Q81Tile8* qt8_out);

// Wave-2 Dense GEMV/GEMM: Y[M, N] = X[M, K] * W[N, K]^T for SOA-16 / R4_SOA16 matrices (K % 256 == 0).
// Bit-exact across M=1 and M=2..8 verify; Wave-2 NT=16/32 prefill v2 for M >= 9!
bool iq_esimd_dense(sycl::queue& q, int code, const uint8_t* W, int N, int K, int M,
                    const Q81Blk* q_raw, const Q81Tile8* q_tile8, const Q81Tile8Split* q_split8,
                    float* Y, const IqTables& tbl, bool bmg = false);

// Single-launch ESIMD GRF128 F32/BF16 GEMM/GEMV for C_F32 (gate) & C_BF16 (wdecay N=24, wbeta N=72) trunk matrices (K % 64 == 0).
// Bit-exact across M=1 and M=2..8 verify; Xe2 XMX DPAS (tf32/bf16) for M >= 9 prefill!
bool f32_esimd_dense(sycl::queue& q, const float* W, int N, int K, int M,
                     const float* X, float* Y);
bool bf16_esimd_dense(sycl::queue& q, const uint16_t* W, int N, int K, int M,
                      const float* X, float* Y, bool native_bmg);

// T=1 MoE decode: all `nitems` experts (same `code`, SOA-16 or R4_SOA16) in ONE launch.
bool iq_esimd_moe_multi(sycl::queue& q, int code, const MultiItem* items_d, int nitems, int N, int K,
                        const Q81Blk* q_raw, bool shared_x, const IqTables& tbl);

// T=2..8 deduplicated MoE verify: up to `max_items` unique experts (same `code`, SOA-16 or R4_SOA16),
// each with cnt=1..4 tokens sharing the expert weight load (100% bit-exact to T=1!).
bool iq_esimd_moe_batch(sycl::queue& q, int code, const BatchMultiItem* bitems_d, int max_items,
                        const int32_t* d_nitems, int N, int K, const float* x_base,
                        const Q81Blk* q_raw, const IqTables& tbl);

// T>=9 prefill bucketed grouped MoE (NT in {8, 16, 32}): reads pre-quantized contiguous `qt8` per tile.
bool iq_esimd_moe_grouped_bucket(sycl::queue& q, int code, const Tile* tiles_d, int ntiles, int NT,
                                 int N, int K, const Q81Tile8* qt8, float* Y, const int32_t* ymap,
                                 bool zero_skip, const IqTables& tbl);

// Legacy compatibility wrapper (unbucketed Q81Blk path).
bool iq_esimd_moe_grouped(sycl::queue& q, int code, const Tile* tiles_d, int ntiles, int N, int K,
                          const Q81Blk* q_raw, float* Y, const int32_t* ymap, const IqTables& tbl);

// Pure-ESIMD GRF128 Gated DeltaProduct (P=3) recurrence scan (96 WGs x 16 threads = exact 3 WGs/core on B70,
// 1 V-row = simd<float, 128> in registers, zero subgroup shuffles, 0 B spills!).
void gdp_scan_esimd(sycl::queue& q, float* S, const float* qn, const float* kn, const float* co,
                    const float* beta, const float* decay, float* out, int T);
void gdp_scan_hist_esimd(sycl::queue& q, float* S, float* S_hist, const float* qn, const float* kn, const float* co,
                         const float* beta, const float* decay, float* out, int T);

}  // namespace ncsy
