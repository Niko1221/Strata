// src/q4lite/q4_mtp_bw.hpp - Blackwell sm_120 MTP Sidecar Accelerators:
//   1. Q8_G64 (and optional sm_120a NVFP4) MTP trunk weight quantization: shrinks MTP trunk
//      from 203 MiB FP32 -> ~52.5 MiB Q8_G64 (3.87x smaller VRAM + 3.87x faster bandwidth!)
//      with __dp4a + 0x4B400000 fast exact I2F GEMV for N=1..16 (and tiled for N>16).
//   2. GPU-quantized Q4_G64 64K shortlist draft head built directly from target's S8_K lm_head
//      (works even when tgt->head.qp == nullptr on 5090 / 5080 / 5070 Ti! 68 MiB vs 509 MiB!).
//   NOTE: All drafter optimizations are 100% lossless for greedy target verification (EXACT=1)!
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::q4lite::gpu {

struct BwMtpQ8Mat {
    int8_t*   q = nullptr;     // [rows][cols] signed int8
    uint16_t* sc = nullptr;    // [rows][cols / 64] fp16 group scales (group size 64)
    int rows = 0;
    int cols = 0;
    bool valid() const { return q != nullptr && sc != nullptr && rows > 0 && cols > 0; }
};

struct BwMtpShortlistQ4 {
    uint8_t*  q4 = nullptr;     // [rows][cols / 2] packed 4-bit signed offset codes (0..15 -> 2*q - 15)
    uint16_t* sc = nullptr;     // [rows][cols / 64] fp16 group scales (carries 0.5 factor)
    int32_t*  id_map = nullptr; // optional [rows] mapping shortlist index -> true vocab ID (nullptr = identity 0..rows-1)
    int32_t*  d_idx = nullptr;  // device scratch int for argmax -> id_map gather
    int rows = 0;
    int cols = 0;
    size_t bytes = 0;
    bool valid() const { return q4 != nullptr && sc != nullptr && rows > 0 && cols > 0; }
};

inline constexpr size_t bw_mtp_q8_bytes(int rows, int cols) {
    const size_t qb = (static_cast<size_t>(rows) * cols + 255) & ~size_t(255);
    const size_t sb = (static_cast<size_t>(rows) * (cols / 64) * 2 + 255) & ~size_t(255);
    return qb + sb;
}

// Quantize a host FP32 matrix [rows][cols] (cols % 64 == 0) into device Q8_G64 memory at `dst` (at least bw_mtp_q8_bytes).
// Returns bytes consumed (256B aligned).
size_t bw_mtp_quantize_q8_h2d(const float* h_w, int rows, int cols, uint8_t* d_dst, BwMtpQ8Mat& out, std::string& err);

// Fast Blackwell Q8_G64 GEMV/GEMM: out[n][rows] = x[n][cols] @ W^T.
// Uses on-the-fly Q8_G64 activation quantization + __dp4a + 0x4B400000 fast I2F.
void bw_mtp_gemv_q8(const BwMtpQ8Mat& w, const float* x, int N, float* out, cudaStream_t s);

// Build a GPU-quantized Q4_G64 shortlist draft head from target's wire S8_K `lm_head`.
// When `h_id_map != nullptr`, gathers the `head_rows` specified vocab IDs; otherwise uses 0..head_rows-1.
// Works directly from wire S8_K (`head_s8k`) EVEN WHEN `head.qp == nullptr` (RTX 5090 / 5080 / 5070 Ti)!
bool bw_mtp_build_shortlist_q4(const uint8_t* head_s8k, int head_rows, int cols, BwMtpShortlistQ4& out, cudaStream_t s, std::string& err, const int32_t* h_id_map = nullptr);
void bw_mtp_free_shortlist_q4(BwMtpShortlistQ4& sl);

// Fast Q4_G64 shortlist head GEMV for N == 1 (MTP draft step): out_logits[rows] = x[cols] @ W_q4^T.
void bw_mtp_shortlist_gemv_q4(const BwMtpShortlistQ4& sl, const float* x, float* out_logits, cudaStream_t s);

// Extract top-2 token indices and top-1 probability (for confidence forks in Hybrid Tree16).
void bw_mtp_top2_and_conf(const float* logits, int V, int* out_top1, int* out_top2, float* out_conf, cudaStream_t s);

}  // namespace strata::q4lite::gpu
