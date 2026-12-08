// include/strata/kernels/kv_manifold.hpp - ManifoldKV (2-bit and 4-bit) KV storage with Walsh-Hadamard rotation.
//
// ManifoldKV rotates every 256-dim head vector through the orthonormal Walsh-Hadamard transform (`fwht256_cuda`
// from `kv_q4.hpp`, scale 1/sqrt(256) = 1/16) so rotated coordinates are near-Gaussian N(0, sigma^2), then quantizes
// each 256-dim head with exact N(0, 1) Lloyd-Max centroids and asymmetric optimal scaling (0 extra bytes):
//   - Keys:   exact finite-D projection scale s_t* = ||y||_2^2 / <c, y>  (unbiased inner products E[<q, k_hat>] = <q, k>)
//   - Values: MSE-optimal OLS scale          s_t  = <c, y> / ||c||_2^2   (minimizes ||v_hat - v||_2^2)
//
// Per-head storage at head_dim = 256 (self-contained per cell, 4-byte aligned, compatible with paged pools,
// KV streaming, elastic VMM, speculative rollback, and captured graphs):
//   - manifold_4b (`block_manifold_4b`): 132 B/head (264 B K+V/head, 528 B/cell at 2 KV heads; 8.3% smaller than q4_0,
//     delta_4 = 0.0095 Lloyd-Max distortion with exact unbiased Key dot products via s_t*)
//   - manifold_2b (`block_manifold_2b`):  68 B/head (136 B K+V/head, 272 B/cell at 2 KV heads; 2.12x smaller than q4_0,
//     3.88x smaller than int8, 7.53x smaller than fp16)
#pragma once

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <cmath>
#include <cstdint>

namespace strata::kernels {

inline constexpr int kManifoldDim = 256;
inline constexpr int kManifoldNumSinks = 4;

/// 2-bit ManifoldKV block for one 256-dim rotated head: 68 bytes (4-byte aligned; 8 heads/page = 544 B, multiple of 16).
struct block_manifold_2b {
    uint16_t d;        ///< fp16 scale: exact projection s_t* (Keys) or OLS scale (Values)
    uint16_t pad;      ///< reserved (0) for 4-byte alignment
    uint8_t  qs[64];   ///< 256 x 2-bit Lloyd-Max codes: elem i at byte (i >> 2), shift ((i & 3) * 2)
};
static_assert(sizeof(block_manifold_2b) == 68, "block_manifold_2b must be 68 bytes");

/// 3-bit ManifoldKV block for one 256-dim rotated head: 100 bytes (4-byte aligned; 8 heads/page = 800 B, multiple of 16).
struct block_manifold_3b {
    uint16_t d;        ///< fp16 scale: exact projection s_t* (Keys) or OLS scale (Values)
    uint16_t pad;      ///< reserved (0) for 4-byte alignment
    uint8_t  qs[96];   ///< 32 groups x 3 bytes: group g packs 8 x 3-bit codes for [g*8 .. g*8+7] little-endian
};
static_assert(sizeof(block_manifold_3b) == 100, "block_manifold_3b must be 100 bytes");

/// 4-bit ManifoldKV block for one 256-dim rotated head: 132 bytes (4-byte aligned; 8 heads/page = 1,056 B, multiple of 16).
struct block_manifold_4b {
    uint16_t d;        ///< fp16 scale: exact projection s_t* (Keys) or OLS scale (Values)
    uint16_t pad;      ///< reserved (0) for 4-byte alignment
    uint8_t  qs[128];  ///< 256 x 4-bit Lloyd-Max codes: elem i at byte (i >> 1), low nibble (even) / high nibble (odd)
};
static_assert(sizeof(block_manifold_4b) == 132, "block_manifold_4b must be 132 bytes");

/// 5-bit ManifoldKV block for one 256-dim rotated head: 164 bytes (4-byte aligned; 8 heads/page = 1,312 B, multiple of 16).
struct block_manifold_5b {
    uint16_t d;        ///< fp16 scale: exact projection s_t* (Keys) or OLS scale (Values)
    uint16_t pad;      ///< reserved (0) for 4-byte alignment
    uint8_t  qs[160];  ///< 32 groups x 5 bytes: group g packs 8 x 5-bit codes for [g*8 .. g*8+7] little-endian
};
static_assert(sizeof(block_manifold_5b) == 164, "block_manifold_5b must be 164 bytes");

/// Bytes per head per plane (K or V) for `bits` in {2, 3, 4, 5} at `head_dim` (must be a multiple of 256).
inline uint64_t kv_manifold_bytes_per_head(int head_dim, int bits) {
    const uint64_t groups = (uint64_t) (head_dim / kManifoldDim);
    uint64_t blk = sizeof(block_manifold_4b);
    if (bits == 2) blk = sizeof(block_manifold_2b);
    else if (bits == 3) blk = sizeof(block_manifold_3b);
    else if (bits == 5) blk = sizeof(block_manifold_5b);
    return groups * blk;
}

/// Bytes per cell (K + V across all KV heads) for `bits` in {2, 4}.
inline uint64_t kv_manifold_bytes_per_cell(const QsaShapes& s, int bits) {
    return (uint64_t) s.n_head_kv * kv_manifold_bytes_per_head((int) s.head_dim, bits) * 2;
}

/// Exact symmetric N(0, 1) 2-bit Lloyd-Max centroid lookup (Max 1960; delta_2 = 0.11748021).
STRATA_HD inline float manifold_cb2(uint8_t q) {
    constexpr float kCb2[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
    return kCb2[q & 0x03u];
}

/// Exact symmetric N(0, 1) 3-bit Lloyd-Max centroid lookup (Max 1960; delta_3 = 0.03454776).
STRATA_HD inline float manifold_cb3(uint8_t q) {
    constexpr float kCb3[8] = {
        -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
         0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f,
    };
    return kCb3[q & 0x07u];
}

/// Exact symmetric N(0, 1) 4-bit Lloyd-Max centroid lookup (Max 1960; delta_4 = 0.00949700).
STRATA_HD inline float manifold_cb4(uint8_t q) {
    constexpr float kCb4[16] = {
        -2.7325926f, -2.0690169f, -1.6180494f, -1.2561598f,
        -0.9423438f, -0.6567580f, -0.3880492f, -0.1283978f,
         0.1283978f,  0.3880492f,  0.6567580f,  0.9423438f,
         1.2561598f,  1.6180494f,  2.0690169f,  2.7325926f,
    };
    return kCb4[q & 0x0Fu];
}

/// Exact symmetric N(0, 1) 5-bit Lloyd-Max centroid lookup (Max 1960; delta_5 = 0.00250467).
STRATA_HD inline float manifold_cb5(uint8_t q) {
    constexpr float kCb5[32] = {
        -3.2607325f, -2.6911196f, -2.3177394f, -2.0287284f,
        -1.7872332f, -1.5762281f, -1.3863403f, -1.2118044f,
        -1.0487833f, -0.8945651f, -0.7471357f, -0.6049336f,
        -0.4666995f, -0.3313783f, -0.1980518f, -0.0658897f,
         0.0658897f,  0.1980518f,  0.3313783f,  0.4666995f,
         0.6049336f,  0.7471357f,  0.8945651f,  1.0487833f,
         1.2118044f,  1.3863403f,  1.5762281f,  1.7872332f,
         2.0287284f,  2.3177394f,  2.6911196f,  3.2607325f,
    };
    return kCb5[q & 0x1Fu];
}

/// Quantize a standardized N(0, 1) scalar `z` to its nearest 2-bit Lloyd-Max index (0..3).
STRATA_HD inline uint8_t manifold_quant_2b(float z) {
    // Midpoints: -0.9815988, 0.0, +0.9815988
    const float a = z < 0.0f ? -z : z;
    const uint8_t hi = a > 0.9815988f ? 1u : 0u;
    return z < 0.0f ? (uint8_t) (1u - hi) : (uint8_t) (2u + hi);
}

/// Quantize a standardized N(0, 1) scalar `z` to its nearest 3-bit Lloyd-Max index (0..7).
STRATA_HD inline uint8_t manifold_quant_3b(float z) {
    // Positive half midpoints: 0.5005497, 1.0499573, 1.7479275
    const float a = z < 0.0f ? -z : z;
    uint8_t p;
    if (a < 1.0499573f) {
        p = a < 0.5005497f ? 0u : 1u;
    } else {
        p = a < 1.7479275f ? 2u : 3u;
    }
    return z < 0.0f ? (uint8_t) (3u - p) : (uint8_t) (4u + p);
}

/// Quantize a standardized N(0, 1) scalar `z` to its nearest 4-bit Lloyd-Max index (0..15).
STRATA_HD inline uint8_t manifold_quant_4b(float z) {
    // Positive half midpoints: 0.2582235, 0.5224036, 0.7995509, 1.0992518, 1.4371046, 1.84353315, 2.40080475
    const float a = z < 0.0f ? -z : z;
    uint8_t p;
    if (a < 1.0992518f) {
        if (a < 0.5224036f) {
            p = a < 0.2582235f ? 0u : 1u;
        } else {
            p = a < 0.7995509f ? 2u : 3u;
        }
    } else {
        if (a < 1.84353315f) {
            p = a < 1.4371046f ? 4u : 5u;
        } else {
            p = a < 2.40080475f ? 6u : 7u;
        }
    }
    return z < 0.0f ? (uint8_t) (7u - p) : (uint8_t) (8u + p);
}

/// Quantize a standardized N(0, 1) scalar `z` to its nearest 5-bit Lloyd-Max index (0..31).
STRATA_HD inline uint8_t manifold_quant_5b(float z) {
    // 15 positive half midpoints for 16 positive centroids (indices 16..31)
    const float a = z < 0.0f ? -z : z;
    uint8_t p;
    if (a < 1.1302938f) {
        if (a < 0.5358165f) {
            if (a < 0.2647151f) {
                p = a < 0.1319707f ? 0u : 1u;
            } else {
                p = a < 0.3990389f ? 2u : 3u;
            }
        } else {
            if (a < 0.8208504f) {
                p = a < 0.6760346f ? 4u : 5u;
            } else {
                p = a < 0.9716742f ? 6u : 7u;
            }
        }
    } else {
        if (a < 1.9079808f) {
            if (a < 1.4812842f) {
                p = a < 1.2990723f ? 8u : 9u;
            } else {
                p = a < 1.6817306f ? 10u : 11u;
            }
        } else {
            if (a < 2.5044295f) {
                p = a < 2.1732339f ? 12u : 13u;
            } else {
                p = a < 2.9759260f ? 14u : 15u;
            }
        }
    }
    return z < 0.0f ? (uint8_t) (15u - p) : (uint8_t) (16u + p);
}

/// Asymmetric optimal scale from sufficient statistics (yy = ||y||^2, cy = <c, y>, cc = ||c||^2, sigma = sqrt(yy/256)).
STRATA_HD inline float manifold_optimal_scale(float yy, float cy, float cc, float sigma, bool is_value) {
    if (sigma <= 0.0f) return 0.0f;
    if (!is_value) {
        // Keys: exact finite-D projection scale s_t* = ||y||_2^2 / <c, y>
        return (cy > 1e-12f * yy) ? (yy / cy) : sigma;
    }
    // Values: MSE-optimal OLS scale <c, y> / ||c||_2^2
    return (cc > 1e-12f) ? (cy / cc) : sigma;
}

/// Host reference quantizer for one 256-dim rotated head into `block_manifold_2b`.
inline void quantize_block_manifold_2b_host(const float* y, block_manifold_2b& blk, bool is_value) {
    float yy = 0.0f;
    for (int i = 0; i < kManifoldDim; ++i) yy += y[i] * y[i];
    const float sigma = std::sqrt(yy * (1.0f / (float) kManifoldDim));
    const float inv_sigma = sigma > 0.0f ? (1.0f / sigma) : 0.0f;
    float cy = 0.0f, cc = 0.0f;
    for (int b = 0; b < 64; ++b) {
        uint8_t packed = 0;
        for (int k = 0; k < 4; ++k) {
            const float x = y[b * 4 + k];
            const uint8_t q = manifold_quant_2b(x * inv_sigma);
            const float c = manifold_cb2(q);
            cy += c * x;
            cc += c * c;
            packed |= (uint8_t) (q << (k * 2));
        }
        blk.qs[b] = packed;
    }
    blk.d = f16_from_f32(manifold_optimal_scale(yy, cy, cc, sigma, is_value));
    blk.pad = 0;
}

/// Host reference quantizer for one 256-dim rotated head into `block_manifold_4b`.
inline void quantize_block_manifold_4b_host(const float* y, block_manifold_4b& blk, bool is_value) {
    float yy = 0.0f;
    for (int i = 0; i < kManifoldDim; ++i) yy += y[i] * y[i];
    const float sigma = std::sqrt(yy * (1.0f / (float) kManifoldDim));
    const float inv_sigma = sigma > 0.0f ? (1.0f / sigma) : 0.0f;
    float cy = 0.0f, cc = 0.0f;
    for (int b = 0; b < 128; ++b) {
        const float x0 = y[b * 2 + 0];
        const float x1 = y[b * 2 + 1];
        const uint8_t q0 = manifold_quant_4b(x0 * inv_sigma);
        const uint8_t q1 = manifold_quant_4b(x1 * inv_sigma);
        const float c0 = manifold_cb4(q0);
        const float c1 = manifold_cb4(q1);
        cy += c0 * x0 + c1 * x1;
        cc += c0 * c0 + c1 * c1;
        blk.qs[b] = (uint8_t) (q0 | (q1 << 4));
    }
    blk.d = f16_from_f32(manifold_optimal_scale(yy, cy, cc, sigma, is_value));
    blk.pad = 0;
}

/// Host reference dequantizer for one 256-dim `block_manifold_2b`.
inline void dequantize_block_manifold_2b_host(const block_manifold_2b& blk, float* out) {
    const float d = f32_from_f16(blk.d);
    for (int b = 0; b < 64; ++b) {
        const uint8_t byte = blk.qs[b];
        out[b * 4 + 0] = manifold_cb2((uint8_t) ((byte >> 0) & 0x03u)) * d;
        out[b * 4 + 1] = manifold_cb2((uint8_t) ((byte >> 2) & 0x03u)) * d;
        out[b * 4 + 2] = manifold_cb2((uint8_t) ((byte >> 4) & 0x03u)) * d;
        out[b * 4 + 3] = manifold_cb2((uint8_t) ((byte >> 6) & 0x03u)) * d;
    }
}

/// Host reference dequantizer for one 256-dim `block_manifold_4b`.
inline void dequantize_block_manifold_4b_host(const block_manifold_4b& blk, float* out) {
    const float d = f32_from_f16(blk.d);
    for (int b = 0; b < 128; ++b) {
        const uint8_t byte = blk.qs[b];
        out[b * 2 + 0] = manifold_cb4((uint8_t) (byte & 0x0Fu)) * d;
        out[b * 2 + 1] = manifold_cb4((uint8_t) (byte >> 4)) * d;
    }
}

/// Host reference quantizer for one 256-dim rotated head into `block_manifold_3b`.
inline void quantize_block_manifold_3b_host(const float* y, block_manifold_3b& blk, bool is_value) {
    float yy = 0.0f;
    for (int i = 0; i < kManifoldDim; ++i) yy += y[i] * y[i];
    const float sigma = std::sqrt(yy * (1.0f / (float) kManifoldDim));
    const float inv_sigma = sigma > 0.0f ? (1.0f / sigma) : 0.0f;
    float cy = 0.0f, cc = 0.0f;
    for (int g = 0; g < 32; ++g) {
        uint32_t u = 0;
        for (int m = 0; m < 8; ++m) {
            const float x = y[g * 8 + m];
            const uint8_t q = manifold_quant_3b(x * inv_sigma);
            const float c = manifold_cb3(q);
            cy += c * x;
            cc += c * c;
            u |= ((uint32_t) q) << (m * 3);
        }
        blk.qs[g * 3 + 0] = (uint8_t) (u & 0xFFu);
        blk.qs[g * 3 + 1] = (uint8_t) ((u >> 8) & 0xFFu);
        blk.qs[g * 3 + 2] = (uint8_t) ((u >> 16) & 0xFFu);
    }
    blk.d = f16_from_f32(manifold_optimal_scale(yy, cy, cc, sigma, is_value));
    blk.pad = 0;
}

/// Host reference dequantizer for one 256-dim `block_manifold_3b`.
inline void dequantize_block_manifold_3b_host(const block_manifold_3b& blk, float* out) {
    const float d = f32_from_f16(blk.d);
    for (int g = 0; g < 32; ++g) {
        const uint32_t u = (uint32_t) blk.qs[g * 3 + 0]
                         | ((uint32_t) blk.qs[g * 3 + 1] << 8)
                         | ((uint32_t) blk.qs[g * 3 + 2] << 16);
        for (int m = 0; m < 8; ++m) {
            out[g * 8 + m] = manifold_cb3((uint8_t) ((u >> (m * 3)) & 0x07u)) * d;
        }
    }
}

/// Host reference quantizer for one 256-dim rotated head into `block_manifold_5b`.
inline void quantize_block_manifold_5b_host(const float* y, block_manifold_5b& blk, bool is_value) {
    float yy = 0.0f;
    for (int i = 0; i < kManifoldDim; ++i) yy += y[i] * y[i];
    const float sigma = std::sqrt(yy * (1.0f / (float) kManifoldDim));
    const float inv_sigma = sigma > 0.0f ? (1.0f / sigma) : 0.0f;
    float cy = 0.0f, cc = 0.0f;
    for (int g = 0; g < 32; ++g) {
        uint64_t u = 0;
        for (int m = 0; m < 8; ++m) {
            const float x = y[g * 8 + m];
            const uint8_t q = manifold_quant_5b(x * inv_sigma);
            const float c = manifold_cb5(q);
            cy += c * x;
            cc += c * c;
            u |= ((uint64_t) q) << (m * 5);
        }
        blk.qs[g * 5 + 0] = (uint8_t) (u & 0xFFu);
        blk.qs[g * 5 + 1] = (uint8_t) ((u >> 8) & 0xFFu);
        blk.qs[g * 5 + 2] = (uint8_t) ((u >> 16) & 0xFFu);
        blk.qs[g * 5 + 3] = (uint8_t) ((u >> 24) & 0xFFu);
        blk.qs[g * 5 + 4] = (uint8_t) ((u >> 32) & 0xFFu);
    }
    blk.d = f16_from_f32(manifold_optimal_scale(yy, cy, cc, sigma, is_value));
    blk.pad = 0;
}

/// Host reference dequantizer for one 256-dim `block_manifold_5b`.
inline void dequantize_block_manifold_5b_host(const block_manifold_5b& blk, float* out) {
    const float d = f32_from_f16(blk.d);
    for (int g = 0; g < 32; ++g) {
        const uint64_t u = (uint64_t) blk.qs[g * 5 + 0]
                         | ((uint64_t) blk.qs[g * 5 + 1] << 8)
                         | ((uint64_t) blk.qs[g * 5 + 2] << 16)
                         | ((uint64_t) blk.qs[g * 5 + 3] << 24)
                         | ((uint64_t) blk.qs[g * 5 + 4] << 32);
        for (int m = 0; m < 8; ++m) {
            out[g * 8 + m] = manifold_cb5((uint8_t) ((u >> (m * 5)) & 0x1Fu)) * d;
        }
    }
}

/// Capturable single-token ManifoldKV append (`bits` in {2, 3, 4, 5}; kcur/vcur already rotated via `fwht256_inplace_cuda`).
/// When `mf_sink_k`/`mf_sink_v`/`mf_sink_mask` are non-null, positions `< kManifoldNumSinks` are also preserved in exact FP16.
void kv_append_manifold_step(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                             const float* kcur, const float* vcur, int bits, const QsaShapes& s, void* stream,
                             const KvHostPools* host = nullptr, uint16_t* mf_sink_k = nullptr,
                             uint16_t* mf_sink_v = nullptr, uint32_t* mf_sink_mask = nullptr);

/// Capturable `n`-token ManifoldKV append (`step` rows at stride `step_stride`).
void kv_append_manifold_steps(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                              int step_stride, int n, const float* kcur, const float* vcur, int bits,
                              const QsaShapes& s, void* stream, const KvHostPools* host = nullptr,
                              uint16_t* mf_sink_k = nullptr, uint16_t* mf_sink_v = nullptr,
                              uint32_t* mf_sink_mask = nullptr);

/// Prompt-path batch ManifoldKV append for positions `[pos0, pos0 + T)`.
void kv_append_manifold(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, int64_t pos0, int64_t T,
                        const float* K, const float* V, int bits, const QsaShapes& s, void* stream,
                        const KvHostPools* host = nullptr, const KvHostPools* stage = nullptr,
                        uint16_t* mf_sink_k = nullptr, uint16_t* mf_sink_v = nullptr,
                        uint32_t* mf_sink_mask = nullptr);

/// Capturable ManifoldKV gather: dequantizes selected cells into FP16 scratch (rotated domain).
void kv_gather_manifold_step(const uint8_t* k_mf, const uint8_t* v_mf, const int32_t* page_table, const int32_t* ids,
                             const int32_t* step, int64_t cap, int bits, const QsaShapes& s, uint16_t* k_scratch,
                             uint16_t* v_scratch, void* stream);

}  // namespace strata::kernels
