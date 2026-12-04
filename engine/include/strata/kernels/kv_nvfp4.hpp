// include/strata/kernels/kv_nvfp4.hpp - native NVFP4-G16 KV storage for QSA layers (`--kv nvfp4`).
//
// Qwen4-35B-A3B is quantization-aware trained for an NVFP4 KV cache (E2M1 4-bit values with one unsigned E4M3FN
// scale per 16 values, dynamic scale = amax / 6.0f, no Hadamard rotation required).
//
// Per-head layout for head_dim = 256 (144 bytes/head, matching FlashInfer #6804 kRowBytes and kv_q4's byte stride):
//   [0   .. 127]: packed E2M1 nibbles (byte i: element 2*i in low nibble [3:0], element 2*i + 1 in high nibble [7:4])
//   [128 .. 143]: 16 UE4M3 (non-negative fp8_e4m3fn, 0x00..0x7E) block scales, 1 per 16-element sub-block.
//
// Both packed codes (offset 0) and scales (offset 128) are 16-byte aligned for every row (144 % 16 == 0).
// Every finite E2M1 x UE4M3 product is mathematically exact in IEEE FP16 (0.0 max error across all 1,016 pairs).
#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels {

inline constexpr int QK_KV_NVFP4 = 16;

/// Bytes per cell and KV head: head_dim / 2 packed E2M1 bytes + head_dim / 16 UE4M3 scale bytes (144 for head_dim 256).
inline constexpr uint64_t kv_nvfp4_bytes_per_head(int head_dim) {
    return (uint64_t) (head_dim / 2) + (uint64_t) (head_dim / QK_KV_NVFP4);
}

/// Bytes per cell (one token, one QSA layer): K and V across all KV heads (576 for 2 KV heads x 256 dim).
inline uint64_t kv_nvfp4_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_nvfp4_bytes_per_head((int) s.head_dim) * 2;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_NVFP4_HD __host__ __device__ __forceinline__
#else
#define STRATA_NVFP4_HD inline
#endif

/// Decode a 4-bit E2M1 nibble (bit 3 = sign, bits 2:0 = magnitude index 0..7) to float.
STRATA_NVFP4_HD float kv_nvfp4_e2m1_to_f32(uint8_t nibble) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

/// Quantize a float (already divided by the sub-block scale) to 4-bit E2M1 with IEEE round-to-nearest-even midpoints.
STRATA_NVFP4_HD uint8_t kv_nvfp4_f32_to_e2m1(float x) {
    const uint8_t sign = x < 0.0f ? 8u : 0u;
    const float a = x < 0.0f ? -x : x;
    uint8_t mag;
    if (a <= 0.25f)      mag = 0u;   // tie 0.25 -> 0 (even)
    else if (a < 0.75f)  mag = 1u;   // tie 0.75 -> 2 (even)
    else if (a <= 1.25f) mag = 2u;   // tie 1.25 -> 2 (even)
    else if (a < 1.75f)  mag = 3u;   // tie 1.75 -> 4 (even)
    else if (a <= 2.50f) mag = 4u;   // tie 2.50 -> 4 (even)
    else if (a < 3.50f)  mag = 5u;   // tie 3.50 -> 6 (even)
    else if (a <= 5.00f) mag = 6u;   // tie 5.00 -> 6 (even)
    else                 mag = 7u;
    return (uint8_t) (sign | mag);
}

/// Decode a non-negative E4M3FN byte (0x00..0x7E; 0x7F/negative -> 0) to exact float32.
STRATA_NVFP4_HD float kv_nvfp4_ue4m3_to_f32(uint8_t c) {
    if (c == 0u || c >= 0x7Fu) return 0.0f;
    if (c < 8u) return (float) c * (1.0f / 512.0f);
    const uint32_t bits = ((uint32_t) ((c >> 3) + 120u) << 23) | ((uint32_t) (c & 7u) << 20);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

/// Encode a non-negative float32 to E4M3FN (0x00..0x7E) using exact IEEE round-to-nearest-even, clamped to [0, 448].
STRATA_NVFP4_HD uint8_t kv_nvfp4_f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        const float v = x * 512.0f;
        int n = (int) v;
        const float f = v - (float) n;
        if (f > 0.5f || (f == 0.5f && (n & 1) != 0)) ++n;
        return (uint8_t) n;   // n == 8 yields 0x08 == 2^-6 (smallest normal)
    }
    uint32_t bits;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    bits = __float_as_uint(x);
#else
    std::memcpy(&bits, &x, sizeof(bits));
#endif
    const uint32_t lsb = (bits >> 20) & 1u;
    const uint32_t rounded = bits + (0x7FFFFu + lsb);
    const uint32_t exp = ((rounded >> 23) & 0xFFu) - 120u;
    const uint32_t mant = (rounded >> 20) & 7u;
    const uint32_t code = (exp << 3) | mant;
    return (uint8_t) (code > 0x7Eu ? 0x7Eu : code);
}

#undef STRATA_NVFP4_HD

/// Append n_steps cells (decode/verify windows) into NVFP4 K/V pools (and optional pinned host copy for KV streaming).
void kv_append_nvfp4_steps(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                           int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                           void* stream, const KvHostPools* host = nullptr);

void kv_append_nvfp4_step(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                          const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                          const KvHostPools* host = nullptr);

/// Prompt path: append T consecutive cells from pos0, K/V [T, n_head_kv, head_dim]; optional host & staging pools.
void kv_append_nvfp4(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, int64_t pos0, int64_t T,
                     const float* K, const float* V, const QsaShapes& s, void* stream,
                     const KvHostPools* host = nullptr, const KvHostPools* stage = nullptr);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch [id][kv_head][head_dim] (non-fused fallback path).
void kv_gather_nvfp4_step(const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, const int32_t* page_table,
                          const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                          uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

}  // namespace strata::kernels
