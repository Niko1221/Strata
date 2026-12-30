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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace strata::kernels {

inline constexpr int kManifoldDim = 256;
inline constexpr int kManifoldNumSinks = 4;
/// Tokens per block-DC mean block: block = position / kManifoldBlock.
inline constexpr int kManifoldBlock = 64;
/// Rows of the per-sequence staging ring the block mean is taken from: two blocks, so a block's 64 rows are
/// contiguous (64 divides 128) and are not overwritten before the block is flushed.
inline constexpr int kManifoldTailSlots = 128;
/// Asymmetric ManifoldKV v4/v5 preset: 4-bit Lloyd-Max Keys (132 B/head) + 2-bit S4D-2b++ Values (68 B/head).
inline constexpr int kManifoldMode4bS4d2b = 42;
/// APC-safe Causal Anchor-Page v4/v5 geometry (P=16, M=4 -> 64-token macro-block matching kManifoldBlock).
inline constexpr int kManifoldAnchorPageSize = 16;
inline constexpr int kManifoldAnchorMacroPeriod = 4;

STRATA_HD inline bool kv_manifold_mode_valid(int mode) {
    return (mode >= 2 && mode <= 5) || mode == kManifoldMode4bS4d2b;
}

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

/// Bytes per head per plane (K or V) for symmetric `bits` in {2, 3, 4, 5} at `head_dim` (multiple of 256).
inline uint64_t kv_manifold_bytes_per_head(int head_dim, int bits) {
    const uint64_t groups = (uint64_t) (head_dim / kManifoldDim);
    uint64_t blk = sizeof(block_manifold_4b);
    if (bits == 2) blk = sizeof(block_manifold_2b);
    else if (bits == 3) blk = sizeof(block_manifold_3b);
    else if (bits == 5) blk = sizeof(block_manifold_5b);
    return groups * blk;
}

/// Bytes per head for the Key plane (132 B for manifold_4b and manifold_4b_s4d2b).
inline uint64_t kv_manifold_k_bytes_per_head(int head_dim, int mode) {
    return kv_manifold_bytes_per_head(head_dim, mode == kManifoldMode4bS4d2b ? 4 : mode);
}

/// Bytes per head for the Value plane (68 B S4D-2b++ for manifold_4b_s4d2b).
inline uint64_t kv_manifold_v_bytes_per_head(int head_dim, int mode) {
    return kv_manifold_bytes_per_head(head_dim, mode == kManifoldMode4bS4d2b ? 2 : mode);
}

/// Bytes per cell (K + V across all KV heads) for symmetric {2,3,4,5} or asymmetric `kManifoldMode4bS4d2b`.
inline uint64_t kv_manifold_bytes_per_cell(const QsaShapes& s, int mode) {
    return (uint64_t) s.n_head_kv *
           (kv_manifold_k_bytes_per_head((int) s.head_dim, mode) +
            kv_manifold_v_bytes_per_head((int) s.head_dim, mode));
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
/// Enforces the ManifoldKV v5 NoPE / high-gain Erasure-Zeroing scale guard: degenerate, non-finite, or
/// antipodal rows return 0.0f instead of injecting unaligned fallback noise.
STRATA_HD inline float manifold_optimal_scale(float yy, float cy, float cc, float sigma, bool is_value) {
    if (!(yy > 1e-12f) || !(sigma > 0.0f) || !(yy == yy)) return 0.0f;
    if (!is_value) {
        // Keys: exact finite-D projection scale s_t* = ||y||_2^2 / <c, y> (erasure-zeroing guard)
        return (cy > 1e-12f * yy) ? (yy / cy) : 0.0f;
    }
    // Values: MSE-optimal OLS scale <c, y> / ||c||_2^2 (0 on degenerate/non-finite inputs; never fallback to sigma)
    return (cc > 1e-12f && cy == cy) ? (cy / cc) : 0.0f;
}

/// Signed-4D 16-shape (S4D-2b / S4D-2b++) positive-orthant 4D codebook (exact 2.00 bpw, 0 extra wire bytes).
/// Byte code layout: `(sign_bits << 4) | shape_idx` where bit `4 + j` is 1 iff coordinate `j` is negative.
STRATA_HD inline float manifold_s4d_shape_coord(int shape_idx, int coord) {
    constexpr float kS4dShapes[16][4] = {
        {0.3606643f, 0.3606643f, 0.3606643f, 0.3606643f}, // 0:  orbit 0
        {1.1860672f, 0.4364638f, 0.4364638f, 0.4364638f}, // 1:  orbit 1 (0)
        {0.4364638f, 1.1860672f, 0.4364638f, 0.4364638f}, // 2:  orbit 1 (1)
        {0.4364638f, 0.4364638f, 1.1860672f, 0.4364638f}, // 3:  orbit 1 (2)
        {0.4364638f, 0.4364638f, 0.4364638f, 1.1860672f}, // 4:  orbit 1 (3)
        {1.4812199f, 1.4812199f, 0.5284678f, 0.5284678f}, // 5:  orbit 2 (0,1)
        {1.4812199f, 0.5284678f, 1.4812199f, 0.5284678f}, // 6:  orbit 2 (0,2)
        {1.4812199f, 0.5284678f, 0.5284678f, 1.4812199f}, // 7:  orbit 2 (0,3)
        {0.5284678f, 1.4812199f, 1.4812199f, 0.5284678f}, // 8:  orbit 2 (1,2)
        {0.5284678f, 1.4812199f, 0.5284678f, 1.4812199f}, // 9:  orbit 2 (1,3)
        {0.5284678f, 0.5284678f, 1.4812199f, 1.4812199f}, // 10: orbit 2 (2,3)
        {2.3034594f, 0.5920911f, 0.5920911f, 0.5920911f}, // 11: orbit 3 (0)
        {0.5920911f, 2.3034594f, 0.5920911f, 0.5920911f}, // 12: orbit 3 (1)
        {0.5920911f, 0.5920911f, 2.3034594f, 0.5920911f}, // 13: orbit 3 (2)
        {0.5920911f, 0.5920911f, 0.5920911f, 2.3034594f}, // 14: orbit 3 (3)
        {1.4932555f, 1.4932555f, 1.4932555f, 1.4932555f}, // 15: orbit 4
    };
    return kS4dShapes[shape_idx & 15][coord & 3];
}

/// 16-shape SWAR sign-XOR decode of coordinate `coord` (0..3) from an S4D-2b++ byte code.
STRATA_HD inline float manifold_s4d_decode1(uint8_t byte_code, int coord) {
    const float mag = manifold_s4d_shape_coord((int) (byte_code & 0x0Fu), coord);
    const uint32_t sign_bit = (((uint32_t) byte_code >> (4 + (coord & 3))) & 1u) << 31;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(__float_as_uint(mag) ^ sign_bit);
#else
    uint32_t u = 0u;
    std::memcpy(&u, &mag, sizeof(u));
    u ^= sign_bit;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
#endif
}

/// Encode 4 normalized coordinates into one S4D-2b++ byte code and return the signed prototype in `c_out`.
STRATA_HD inline uint8_t manifold_s4d_encode4(float z0, float z1, float z2, float z3, float c_out[4]) {
    const float az0 = z0 < 0.0f ? -z0 : z0;
    const float az1 = z1 < 0.0f ? -z1 : z1;
    const float az2 = z2 < 0.0f ? -z2 : z2;
    const float az3 = z3 < 0.0f ? -z3 : z3;
    float best_d = 1e30f;
    uint32_t best_s = 0u;
    float b0 = 0.3606643f, b1 = 0.3606643f, b2 = 0.3606643f, b3 = 0.3606643f;
    for (int s = 0; s < 16; ++s) {
        const float s0 = manifold_s4d_shape_coord(s, 0);
        const float s1 = manifold_s4d_shape_coord(s, 1);
        const float s2 = manifold_s4d_shape_coord(s, 2);
        const float s3 = manifold_s4d_shape_coord(s, 3);
        const float sq = s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
        const float d = sq - 2.0f * (az0 * s0 + az1 * s1 + az2 * s2 + az3 * s3);
        if (d < best_d) {
            best_d = d;
            best_s = (uint32_t) s;
            b0 = s0; b1 = s1; b2 = s2; b3 = s3;
        }
    }
    const uint32_t n0 = z0 < 0.0f ? 1u : 0u;
    const uint32_t n1 = z1 < 0.0f ? 1u : 0u;
    const uint32_t n2 = z2 < 0.0f ? 1u : 0u;
    const uint32_t n3 = z3 < 0.0f ? 1u : 0u;
    c_out[0] = n0 ? -b0 : b0;
    c_out[1] = n1 ? -b1 : b1;
    c_out[2] = n2 ? -b2 : b2;
    c_out[3] = n3 ? -b3 : b3;
    return (uint8_t) (((n0 | (n1 << 1) | (n2 << 2) | (n3 << 3)) << 4) | best_s);
}

/// Pack a ManifoldKV scale into the fp16 `d` field, with the DC gate in its sign bit (0 extra bytes):
/// `(|s| clamped to [0, 65504], NaN -> 0, f16-rounded, -0.0 -> +0.0) | (gate << 15)`.
STRATA_HD inline uint16_t manifold_pack_scale(float s, bool gate) {
    // |s| without <cmath> so this stays device-callable everywhere: -0.0 keeps its sign here and is
    // normalized below, and a NaN fails the >= test and becomes 0.
    float a = s < 0.0f ? -s : s;
    if (!(a >= 0.0f)) a = 0.0f;
    if (a > 65504.0f) a = 65504.0f;
    uint16_t bits = f16_from_f32(a);
    if (bits == 0x8000u) bits = 0x0000u;
    return (uint16_t) ((bits & 0x7FFFu) | (gate ? 0x8000u : 0u));
}

/// The DC gate is the sign bit of the packed scale.
STRATA_HD inline bool manifold_unpack_gate(uint16_t bits) { return (bits & 0x8000u) != 0; }

/// The fp16 scale bits of a packed scale (the gate bit cleared).
STRATA_HD inline uint16_t manifold_unpack_scale_bits(uint16_t bits) { return (uint16_t) (bits & 0x7FFFu); }

/// Mirror a `bits`-wide Lloyd-Max code through 0: the codebook is symmetric, so cb(mirror(q)) == -cb(q).
STRATA_HD inline uint8_t manifold_mirror_code(int bits, uint8_t q) {
    return (uint8_t) ((1u << bits) - 1u - q);
}

/// FP16 block-DC mean of `n` rows of `dim` floats: float32 accumulation, then one f16 rounding per element.
inline void manifold_block_mean_host(const float* rows, int n, int dim, uint16_t* mu_fp16) {
    for (int i = 0; i < dim; ++i) {
        float sum = 0.0f;
        for (int r = 0; r < n; ++r) sum += rows[(size_t) r * (size_t) dim + (size_t) i];
        mu_fp16[i] = f16_from_f32(sum / (float) n);
    }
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

// ---------------------------------------------------------------------------------------------------------
// Block-DC + sign-bit gate host reference (Phase 1: CPU only, no kernel uses these yet).
//
// mu is the FP16 block mean; the gate is the pointwise-optimal test 2<x, mu> > <mu, mu> (strict, i.e.
// ||x - mu||^2 < ||x||^2 without the sqrt) and the encoded residual is y = x - g*mu. The scale's sign bit
// carries g, so a negative optimal scale is folded into mirrored codes: the codebook is symmetric, so
// s*cb(q) == (-s)*cb(mirror(q)) exactly.
// ---------------------------------------------------------------------------------------------------------

/// Shared core of the DC+gate host quantizers: gate, residual, Lloyd-Max codes and optimal scale.
/// Returns the (non-negative) scale; `codes` are already mirrored when the raw optimal scale was negative.
template <typename QuantFn, typename CbFn>
inline float manifold_dc_codes_host(const float* x, const uint16_t* mu_fp16, int bits, bool is_value,
                                   QuantFn quant, CbFn cb, uint8_t* codes, bool& gate) {
    float mu[kManifoldDim];
    float xmu = 0.0f, mumu = 0.0f;
    for (int i = 0; i < kManifoldDim; ++i) {
        mu[i] = f32_from_f16(mu_fp16[i]);
        xmu += x[i] * mu[i];
        mumu += mu[i] * mu[i];
    }
    gate = 2.0f * xmu > mumu;
    float y[kManifoldDim];
    float yy = 0.0f;
    for (int i = 0; i < kManifoldDim; ++i) {
        y[i] = gate ? x[i] - mu[i] : x[i];
        yy += y[i] * y[i];
    }
    const float sigma = std::sqrt(yy * (1.0f / (float) kManifoldDim));
    const float inv_sigma = sigma > 0.0f ? (1.0f / sigma) : 0.0f;
    float cy = 0.0f, cc = 0.0f;
    for (int i = 0; i < kManifoldDim; ++i) {
        codes[i] = quant(y[i] * inv_sigma);
        const float c = cb(codes[i]);
        cy += c * y[i];
        cc += c * c;
    }
    float s = manifold_optimal_scale(yy, cy, cc, sigma, is_value);
    if (s < 0.0f) {
        for (int i = 0; i < kManifoldDim; ++i) codes[i] = manifold_mirror_code(bits, codes[i]);
        s = -s;
    }
    return s;
}

/// Host reference DC+gate quantizer for one 256-dim rotated head into `block_manifold_2b`.
inline void quantize_block_manifold_2b_dc_host(const float* x, const uint16_t* mu_fp16,
                                               block_manifold_2b& blk, bool is_value) {
    uint8_t codes[kManifoldDim];
    bool gate = false;
    const float s = manifold_dc_codes_host(x, mu_fp16, 2, is_value, manifold_quant_2b, manifold_cb2, codes, gate);
    for (int b = 0; b < 64; ++b) {
        blk.qs[b] = (uint8_t) (codes[b * 4 + 0] | (codes[b * 4 + 1] << 2) |
                              (codes[b * 4 + 2] << 4) | (codes[b * 4 + 3] << 6));
    }
    blk.d = manifold_pack_scale(s, gate);
    blk.pad = 0;
}

/// Host reference DC+gate dequantizer for one 256-dim `block_manifold_2b`.
inline void dequantize_block_manifold_2b_dc_host(const block_manifold_2b& blk, const uint16_t* mu_fp16, float* out) {
    const bool gate = manifold_unpack_gate(blk.d);
    const float d = f32_from_f16(manifold_unpack_scale_bits(blk.d));
    for (int b = 0; b < 64; ++b) {
        const uint8_t byte = blk.qs[b];
        for (int k = 0; k < 4; ++k) {
            const int i = b * 4 + k;
            out[i] = d * manifold_cb2((uint8_t) ((byte >> (k * 2)) & 0x03u)) +
                     (gate ? f32_from_f16(mu_fp16[i]) : 0.0f);
        }
    }
}

/// Host reference DC+gate quantizer for one 256-dim rotated head into `block_manifold_3b`.
inline void quantize_block_manifold_3b_dc_host(const float* x, const uint16_t* mu_fp16,
                                               block_manifold_3b& blk, bool is_value) {
    uint8_t codes[kManifoldDim];
    bool gate = false;
    const float s = manifold_dc_codes_host(x, mu_fp16, 3, is_value, manifold_quant_3b, manifold_cb3, codes, gate);
    for (int g = 0; g < 32; ++g) {
        uint32_t u = 0;
        for (int m = 0; m < 8; ++m) u |= ((uint32_t) codes[g * 8 + m]) << (m * 3);
        blk.qs[g * 3 + 0] = (uint8_t) (u & 0xFFu);
        blk.qs[g * 3 + 1] = (uint8_t) ((u >> 8) & 0xFFu);
        blk.qs[g * 3 + 2] = (uint8_t) ((u >> 16) & 0xFFu);
    }
    blk.d = manifold_pack_scale(s, gate);
    blk.pad = 0;
}

/// Host reference DC+gate dequantizer for one 256-dim `block_manifold_3b`.
inline void dequantize_block_manifold_3b_dc_host(const block_manifold_3b& blk, const uint16_t* mu_fp16, float* out) {
    const bool gate = manifold_unpack_gate(blk.d);
    const float d = f32_from_f16(manifold_unpack_scale_bits(blk.d));
    for (int g = 0; g < 32; ++g) {
        const uint32_t u = (uint32_t) blk.qs[g * 3 + 0]
                         | ((uint32_t) blk.qs[g * 3 + 1] << 8)
                         | ((uint32_t) blk.qs[g * 3 + 2] << 16);
        for (int m = 0; m < 8; ++m) {
            const int i = g * 8 + m;
            out[i] = d * manifold_cb3((uint8_t) ((u >> (m * 3)) & 0x07u)) +
                     (gate ? f32_from_f16(mu_fp16[i]) : 0.0f);
        }
    }
}

/// Host reference DC+gate quantizer for one 256-dim rotated head into `block_manifold_4b`.
inline void quantize_block_manifold_4b_dc_host(const float* x, const uint16_t* mu_fp16,
                                               block_manifold_4b& blk, bool is_value) {
    uint8_t codes[kManifoldDim];
    bool gate = false;
    const float s = manifold_dc_codes_host(x, mu_fp16, 4, is_value, manifold_quant_4b, manifold_cb4, codes, gate);
    for (int b = 0; b < 128; ++b) blk.qs[b] = (uint8_t) (codes[b * 2] | (codes[b * 2 + 1] << 4));
    blk.d = manifold_pack_scale(s, gate);
    blk.pad = 0;
}

/// Host reference DC+gate dequantizer for one 256-dim `block_manifold_4b`.
inline void dequantize_block_manifold_4b_dc_host(const block_manifold_4b& blk, const uint16_t* mu_fp16, float* out) {
    const bool gate = manifold_unpack_gate(blk.d);
    const float d = f32_from_f16(manifold_unpack_scale_bits(blk.d));
    for (int b = 0; b < 128; ++b) {
        const uint8_t byte = blk.qs[b];
        for (int k = 0; k < 2; ++k) {
            const int i = b * 2 + k;
            out[i] = d * manifold_cb4((uint8_t) ((byte >> (k * 4)) & 0x0Fu)) +
                     (gate ? f32_from_f16(mu_fp16[i]) : 0.0f);
        }
    }
}

/// Host reference DC+gate quantizer for one 256-dim rotated head into `block_manifold_5b`.
inline void quantize_block_manifold_5b_dc_host(const float* x, const uint16_t* mu_fp16,
                                               block_manifold_5b& blk, bool is_value) {
    uint8_t codes[kManifoldDim];
    bool gate = false;
    const float s = manifold_dc_codes_host(x, mu_fp16, 5, is_value, manifold_quant_5b, manifold_cb5, codes, gate);
    for (int g = 0; g < 32; ++g) {
        uint64_t u = 0;
        for (int m = 0; m < 8; ++m) u |= ((uint64_t) codes[g * 8 + m]) << (m * 5);
        blk.qs[g * 5 + 0] = (uint8_t) (u & 0xFFu);
        blk.qs[g * 5 + 1] = (uint8_t) ((u >> 8) & 0xFFu);
        blk.qs[g * 5 + 2] = (uint8_t) ((u >> 16) & 0xFFu);
        blk.qs[g * 5 + 3] = (uint8_t) ((u >> 24) & 0xFFu);
        blk.qs[g * 5 + 4] = (uint8_t) ((u >> 32) & 0xFFu);
    }
    blk.d = manifold_pack_scale(s, gate);
    blk.pad = 0;
}

/// Host reference DC+gate dequantizer for one 256-dim `block_manifold_5b`.
inline void dequantize_block_manifold_5b_dc_host(const block_manifold_5b& blk, const uint16_t* mu_fp16, float* out) {
    const bool gate = manifold_unpack_gate(blk.d);
    const float d = f32_from_f16(manifold_unpack_scale_bits(blk.d));
    for (int g = 0; g < 32; ++g) {
        const uint64_t u = (uint64_t) blk.qs[g * 5 + 0]
                         | ((uint64_t) blk.qs[g * 5 + 1] << 8)
                         | ((uint64_t) blk.qs[g * 5 + 2] << 16)
                         | ((uint64_t) blk.qs[g * 5 + 3] << 24)
                         | ((uint64_t) blk.qs[g * 5 + 4] << 32);
        for (int m = 0; m < 8; ++m) {
            const int i = g * 8 + m;
            out[i] = d * manifold_cb5((uint8_t) ((u >> (m * 5)) & 0x1Fu)) +
                     (gate ? f32_from_f16(mu_fp16[i]) : 0.0f);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// CAUCHY-SCHWARZ PRECONDITIONING (Phase 3): a frozen Haar rotation Q paired with a per-channel d*.
//
//     d_c = clip( sqrt( gbar_k,c / gbar_q,c ), 0.25, 4.0 )
//     R_k = diag(d^-1) Q      (keys)          R_q = diag(d) Q      (queries)
//     <q R_q, k R_k> = <q, k>                 (exactly, on channels where d is finite and non-zero)
//
// gbar is the EFFECTIVE RMSNorm gain of attn_{q,k}_norm.  The engine's `rms_norm_weighted` is a plain weight
// multiply (not Gemma's 1+w), so channel c's gain is its weight.  RoPE mixes the pair (c, c + n_rot/2), so for
// c < n_rot the paper uses the pair average sqrt((g_c^2 + g_c'^2)/2): that makes d_c == d_c', which is what
// lets diag(d) commute with the rotation and keeps the preconditioner meaningful in the post-RoPE frame.
// Where gbar_k <= 1e-8 the paper zeroes d^-1 (that key channel carries no signal).  Values keep the
// Walsh-Hadamard rotation - only Q/K are preconditioned - so the attention output is still unrotated with H.
//
// Q is the float64 QR of a fixed seeded Gaussian (seed 1337 + dim) with the diagonal signs of R made positive;
// modified Gram-Schmidt below produces exactly that (its R diagonal is the column norm, so positive).  Any
// orthogonal Q preserves the dot product: the frozen draw only matters for reproducing the paper's numbers.
inline constexpr int kManifoldCsDim = kManifoldDim;

/// The frozen Haar rotation Q, row-major dim x dim, in float64 (see above).
inline void manifold_cs_haar_host(double* q, int dim) {
    std::vector<double> a((size_t) dim * (size_t) dim);
    std::mt19937 rng((std::mt19937::result_type) (1337 + dim));
    std::normal_distribution<double> nd(0.0, 1.0);
    for (double& x : a) x = nd(rng);
    // Two Gram-Schmidt passes: the first orthonormalizes, the second restores the orthogonality the first
    // loses to rounding (a Gaussian 256x256 is well conditioned, so this is belt and braces at ~10 ms once).
    for (int pass = 0; pass < 2; ++pass) {
        for (int j = 0; j < dim; ++j) {
            double* qj = q + (size_t) j;
            if (pass == 0)
                for (int i = 0; i < dim; ++i) qj[(size_t) i * dim] = a[(size_t) i * dim + j];
            for (int k = 0; k < j; ++k) {
                const double* qk = q + (size_t) k;
                double r = 0.0;
                for (int i = 0; i < dim; ++i) r += qk[(size_t) i * dim] * qj[(size_t) i * dim];
                for (int i = 0; i < dim; ++i) qj[(size_t) i * dim] -= r * qk[(size_t) i * dim];
            }
            double nrm = 0.0;
            for (int i = 0; i < dim; ++i) nrm += qj[(size_t) i * dim] * qj[(size_t) i * dim];
            nrm = std::sqrt(nrm);
            for (int i = 0; i < dim; ++i) qj[(size_t) i * dim] /= nrm;
        }
    }
}

/// The effective RMSNorm gain per channel of one weight vector, with the RoPE-pair average on [0, n_rot).
inline void manifold_cs_gbar_host(const float* w, int n_rot, int dim, float* gbar) {
    for (int c = 0; c < dim; ++c) {
        const double g = std::fabs((double) w[c]);
        if (c < n_rot) {
            const double g2 = std::fabs((double) w[(c + n_rot / 2) % n_rot]);
            const double m = g > g2 ? g : g2, n = g > g2 ? g2 : g;   // pair-symmetric, as the kernel
            gbar[c] = (float) std::sqrt(0.5 * (m * m + n * n));
        } else {
            gbar[c] = (float) g;
        }
    }
}

/// d* = clip(sqrt(gbar_k / gbar_q), 0.25, 4) and its reciprocal (0 where gbar_k <= 1e-8).
inline void manifold_cs_d_host(const float* gbar_q, const float* gbar_k, int dim, float* d, float* dinv) {
    for (int c = 0; c < dim; ++c) {
        const double gq = (double) gbar_q[c];
        const double gk = (double) gbar_k[c];
        // A zero query gain would make the ratio infinite: the clamp then gives 4 (1 where both vanish).
        const double ratio = gq > 1e-8 ? gk / gq : (gk > 1e-8 ? 1e8 : 1.0);
        double dc = std::sqrt(ratio);
        dc = dc < 0.25 ? 0.25 : (dc > 4.0 ? 4.0 : dc);
        d[c] = (float) dc;
        dinv[c] = gk <= 1e-8 ? 0.0f : (float) (1.0 / dc);
    }
}

/// y = diag(scale) Q x in float64 accumulation (scale may be null: plain Q x); the host reference of the
/// device rotation.
inline void manifold_cs_rotate_host(const double* q, const float* scale, const float* x, float* y, int dim) {
    for (int i = 0; i < dim; ++i) {
        double acc = 0.0;
        const double* qr = q + (size_t) i * dim;
        for (int j = 0; j < dim; ++j) acc += qr[j] * (double) x[j];
        y[i] = (float) (scale != nullptr ? acc * (double) scale[i] : acc);
    }
}

/// The process-wide frozen Haar Q on the device (built and uploaded on first call; 256 KiB).
const float* kv_cs_q_device();
/// d* and 1/d* from the two RMSNorm weight vectors (DEVICE pointers): dim channels, RoPE pairs of n_rot.
void kv_cs_gain_build_cuda(const float* wq, const float* wk, float* d, float* dinv, int n_rot, int dim,
                          void* stream);
/// In-place y = diag(scale) Q x for `rows` consecutive dim-wide rows (scale null: plain Q x).
void kv_cs_rotate_cuda(float* data, int64_t rows, const float* scale, const float* q, void* stream);

// BLOCK-DC STAGING (all trailing pointers optional; null keeps the pre-DC behavior exactly).
// `mf_mean_k/v` is [block][kv_head][head_dim] FP16, block = pos / kManifoldBlock. `mf_tail_k/v` is the FP16
// staging ring [kManifoldTailSlots][kv_head][head_dim], written at slot pos % kManifoldTailSlots by every appended
// row (the K plane also writes `mf_tail_tag[slot] = pos`). A complete, committed block is re-encoded with DC from
// the ring: the mean is computed, then its 64 rows are re-encoded with the gate. `mf_valid[block]` (device) is
// the truth for "this block's mean is final" - a replayed graph reads it, never a host cursor. `*mf_flushed` is
// the host cursor of the EAGER flush only (host-decided, for prompt/prefill and the STRATA_KV_FLUSH_WINDOW
// override); the capturable flush decides on the device from `step`, so it also flushes when the host cursor does
// not move. `commit_len < 0` means every row of the call is committed (batch: pos0 + T) and runs no eager flush;
// the device flush still runs.

/// Capturable single-token ManifoldKV append (`bits` in {2, 3, 4, 5}; kcur/vcur already rotated via `fwht256_inplace_cuda`).
/// When `mf_sink_k`/`mf_sink_v`/`mf_sink_mask` are non-null, positions `< kManifoldNumSinks` are also preserved in exact FP16.
void kv_append_manifold_step(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                             const float* kcur, const float* vcur, int bits, const QsaShapes& s, void* stream,
                             const KvHostPools* host = nullptr, uint16_t* mf_sink_k = nullptr,
                             uint16_t* mf_sink_v = nullptr, uint32_t* mf_sink_mask = nullptr,
                             uint16_t* mf_mean_k = nullptr, uint16_t* mf_mean_v = nullptr,
                             uint16_t* mf_tail_k = nullptr, uint16_t* mf_tail_v = nullptr,
                             int32_t* mf_tail_tag = nullptr, uint8_t* mf_valid = nullptr, int64_t* mf_flushed = nullptr,
                              int64_t commit_len = -1);

/// Capturable `n`-token ManifoldKV append (`step` rows at stride `step_stride`).
void kv_append_manifold_steps(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                              int step_stride, int n, const float* kcur, const float* vcur, int bits,
                              const QsaShapes& s, void* stream, const KvHostPools* host = nullptr,
                              uint16_t* mf_sink_k = nullptr, uint16_t* mf_sink_v = nullptr,
                              uint32_t* mf_sink_mask = nullptr, uint16_t* mf_mean_k = nullptr,
                              uint16_t* mf_mean_v = nullptr, uint16_t* mf_tail_k = nullptr,
                              uint16_t* mf_tail_v = nullptr, int32_t* mf_tail_tag = nullptr, uint8_t* mf_valid = nullptr,
                              int64_t* mf_flushed = nullptr, int64_t commit_len = -1);

/// Prompt-path batch ManifoldKV append for positions `[pos0, pos0 + T)`.
void kv_append_manifold(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, int64_t pos0, int64_t T,
                        const float* K, const float* V, int bits, const QsaShapes& s, void* stream,
                        const KvHostPools* host = nullptr, const KvHostPools* stage = nullptr,
                        uint16_t* mf_sink_k = nullptr, uint16_t* mf_sink_v = nullptr,
                        uint32_t* mf_sink_mask = nullptr, uint16_t* mf_mean_k = nullptr,
                        uint16_t* mf_mean_v = nullptr, uint16_t* mf_tail_k = nullptr,
                        uint16_t* mf_tail_v = nullptr, int32_t* mf_tail_tag = nullptr, uint8_t* mf_valid = nullptr,
                        int64_t* mf_flushed = nullptr, int64_t commit_len = -1);

/// Flushes every complete, committed manifold block (`block end <= commit_len`) of one state: the host-side
/// block-DC driver, callable outside a captured region so a window's true committed length is used.  Does nothing
/// without the staging ring.  `k_mf`/`v_mf` are the plane pools, `page_table` their logical page map.
void kv_manifold_flush(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, int64_t commit_len, int bits,
                       const QsaShapes& s, void* stream, uint16_t* mf_mean_k, uint16_t* mf_mean_v,
                       uint16_t* mf_tail_k, uint16_t* mf_tail_v, int32_t* mf_tail_tag, uint8_t* mf_valid,
                       int64_t* mf_flushed, const KvHostPools* host = nullptr);

/// Flushes the last, partial block of one state for a park: when `commit_len` is not a multiple of
/// kManifoldBlock, computes the mean of its `commit_len % kManifoldBlock` committed rows from the staging ring and
/// re-encodes them with it, then leaves `*mf_flushed` past that block.  A block whose mean is already valid is left
/// alone (its later rows are plain-encoded; rewriting them with the older mean would be wrong) except that the
/// cursor is moved past it.  Does nothing without the staging ring or when the length is block-aligned.
void kv_manifold_flush_partial(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, int64_t commit_len,
                               int bits, const QsaShapes& s, void* stream, uint16_t* mf_mean_k,
                               uint16_t* mf_mean_v, uint16_t* mf_tail_k, uint16_t* mf_tail_v,
                               int32_t* mf_tail_tag, uint8_t* mf_valid, int64_t* mf_flushed,
                               const KvHostPools* host = nullptr);

/// Capturable ManifoldKV gather: dequantizes selected cells into FP16 scratch (rotated domain).
void kv_gather_manifold_step(const uint8_t* k_mf, const uint8_t* v_mf, const int32_t* page_table, const int32_t* ids,
                             const int32_t* step, int64_t cap, int bits, const QsaShapes& s, uint16_t* k_scratch,
                             uint16_t* v_scratch, void* stream, uint16_t* mf_mean_k = nullptr,
                             uint16_t* mf_mean_v = nullptr, const uint8_t* mf_valid = nullptr);

// ---- ManifoldKV v4/v5 host helpers: S4D-2b++, Value-Coherence c_b*, NoPE guard, Causal Anchor-Page (P=16) ----

/// Host reference S4D-2b++ (cosine-optimal 5-gain + 2-polish search, optional block-DC + gate) quantizer into
/// `block_manifold_2b` (68 B/head, 0 extra wire bytes).
inline void quantize_block_manifold_s4d2b_pp_dc_host(const float* x, const uint16_t* mu_fp16,
                                                     block_manifold_2b& blk, bool is_value) {
    float y[kManifoldDim];
    bool gate = false;
    if (mu_fp16 != nullptr) {
        float xmu = 0.0f, mumu = 0.0f;
        for (int i = 0; i < kManifoldDim; ++i) {
            const float m = f32_from_f16(mu_fp16[i]);
            xmu += x[i] * m;
            mumu += m * m;
        }
        gate = 2.0f * xmu > mumu;
        for (int i = 0; i < kManifoldDim; ++i) y[i] = gate ? (x[i] - f32_from_f16(mu_fp16[i])) : x[i];
    } else {
        for (int i = 0; i < kManifoldDim; ++i) y[i] = x[i];
    }
    float yy = 0.0f;
    for (int i = 0; i < kManifoldDim; ++i) yy += y[i] * y[i];
    if (!(yy > 1e-12f) || !std::isfinite(yy)) {
        blk.d = manifold_pack_scale(0.0f, gate);
        blk.pad = 0;
        std::memset(blk.qs, 0, sizeof(blk.qs));
        return;
    }
    const float sigma = std::sqrt(yy * (1.0f / (float) kManifoldDim));
    const float inv_sigma = 1.0f / sigma;
    float z[kManifoldDim];
    for (int i = 0; i < kManifoldDim; ++i) z[i] = y[i] * inv_sigma;

    constexpr float kInvGains[5] = {1.0f / 0.85f, 1.0f / 0.93f, 1.0f, 1.0f / 1.08f, 1.0f / 1.18f};
    uint8_t best_qs[64]{};
    float best_score = -1.0f;
    float best_cz = 0.0f, best_cc = 0.0f;
    for (int it = 0; it < 7; ++it) {
        float inv_lam = 1.0f;
        if (it < 5) {
            inv_lam = kInvGains[it];
        } else {
            const float lam_opt = best_cc > 1e-12f ? std::clamp(best_cz / best_cc, 0.25f, 4.0f) : 1.0f;
            inv_lam = 1.0f / lam_opt;
        }
        uint8_t cand_qs[64];
        float cz = 0.0f, cc = 0.0f;
        for (int g = 0; g < 64; ++g) {
            float c4[4];
            cand_qs[g] = manifold_s4d_encode4(z[g * 4 + 0] * inv_lam, z[g * 4 + 1] * inv_lam,
                                              z[g * 4 + 2] * inv_lam, z[g * 4 + 3] * inv_lam, c4);
            for (int j = 0; j < 4; ++j) {
                cz += c4[j] * z[g * 4 + j];
                cc += c4[j] * c4[j];
            }
        }
        const float score = (cz > 0.0f && cc > 1e-12f) ? ((cz * cz) / cc) : 0.0f;
        if (score > best_score) {
            best_score = score;
            best_cz = cz;
            best_cc = cc;
            std::memcpy(best_qs, cand_qs, sizeof(best_qs));
        }
    }
    const float cy = best_cz * sigma;
    const float s = manifold_optimal_scale(yy, cy, best_cc, sigma, is_value);
    std::memcpy(blk.qs, best_qs, sizeof(best_qs));
    blk.d = mu_fp16 != nullptr ? manifold_pack_scale(s, gate) : manifold_pack_scale(s, false);
    blk.pad = 0;
}

inline void quantize_block_manifold_s4d2b_pp_host(const float* y, block_manifold_2b& blk, bool is_value) {
    quantize_block_manifold_s4d2b_pp_dc_host(y, nullptr, blk, is_value);
}

inline void dequantize_block_manifold_s4d2b_dc_host(const block_manifold_2b& blk, const uint16_t* mu_fp16, float* out) {
    const bool gate = mu_fp16 != nullptr && manifold_unpack_gate(blk.d);
    const float d = f32_from_f16(mu_fp16 != nullptr ? manifold_unpack_scale_bits(blk.d) : blk.d);
    for (int g = 0; g < 64; ++g) {
        const uint8_t b = blk.qs[g];
        for (int j = 0; j < 4; ++j) {
            const int i = g * 4 + j;
            out[i] = d * manifold_s4d_decode1(b, j) + (gate ? f32_from_f16(mu_fp16[i]) : 0.0f);
        }
    }
}

inline void dequantize_block_manifold_s4d2b_host(const block_manifold_2b& blk, float* out) {
    dequantize_block_manifold_s4d2b_dc_host(blk, nullptr, out);
}

/// Online per-block Value-coherence scale c_b* (Prop. 1(3), 0 extra wire bytes).
inline float manifold_online_value_coherence_scale_host(const float* y_v, const float* y_hat_ols, int n_tok, int dim) {
    if (y_v == nullptr || y_hat_ols == nullptr || n_tok <= 0 || dim <= 0) return 1.0f;
    std::vector<double> sum_y((size_t) dim, 0.0), sum_h((size_t) dim, 0.0);
    double sig_e = 0.0, err_e = 0.0, hh_e = 0.0, hy_e = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        for (int d = 0; d < dim; ++d) {
            const float yf = y_v[(size_t) t * (size_t) dim + (size_t) d];
            const float hf = y_hat_ols[(size_t) t * (size_t) dim + (size_t) d];
            const double y = std::isfinite(yf) ? (double) yf : 0.0;
            const double h = std::isfinite(hf) ? (double) hf : 0.0;
            sig_e += y * y;
            hh_e += h * h;
            hy_e += h * y;
            const double diff = y - h;
            err_e += diff * diff;
            sum_y[(size_t) d] += y;
            sum_h[(size_t) d] += h;
        }
    }
    if (!(sig_e > 1e-12)) return 1.0f;
    const double delta_b = std::clamp(err_e / sig_e, 0.0, 0.99);
    if (!(delta_b > 1e-9)) return 1.0f;
    const double omd = 1.0 - delta_b;
    const double eta_e = std::max(0.0, hh_e - 2.0 * omd * hy_e + omd * omd * sig_e);
    double sum_y_sq = 0.0, sum_eta_sq = 0.0;
    for (int d = 0; d < dim; ++d) {
        sum_y_sq += sum_y[(size_t) d] * sum_y[(size_t) d];
        const double se = sum_h[(size_t) d] - omd * sum_y[(size_t) d];
        sum_eta_sq += se * se;
    }
    const double rho_v = sum_y_sq / sig_e;
    const double rho_eta = eta_e > 1e-12 ? (sum_eta_sq / eta_e) : rho_v;
    const double denom = omd + delta_b * (rho_eta / std::max(rho_v, 1.0));
    const double max_gain = 1.0 / std::max(omd, 1e-2);
    const double c_star = std::clamp(1.0 / std::max(denom, 1e-6), 1.0, max_gain);
    return std::isfinite(c_star) ? (float) c_star : 1.0f;
}

/// ManifoldKV v5 NoPE / high-gain sensitivity policy (locks Keys >= 4 bits & enforces erasure-zeroing).
struct ManifoldNoPEHighGainPolicy {
    bool is_nope = false;
    bool is_high_gain = false;
    double gain_index = 1.0;
    bool skip_fast_band_phase_alu = false;
    bool enforce_erasure_zeroing = false;
    int min_key_bits = 2;
};

inline ManifoldNoPEHighGainPolicy manifold_detect_nope_high_gain_sensitivity(
    double rope_theta, double qk_scale_factor = 1.0, double gqa_ratio = 8.0, int head_dim = kManifoldDim,
    double high_gain_threshold = 4.0) {
    const double hd = std::max(1.0, (double) head_dim);
    const double gqa = std::max(1.0, gqa_ratio);
    const double gamma = std::isfinite(qk_scale_factor) ? qk_scale_factor : 1.0;
    const bool is_nope = (rope_theta == 0.0);
    const double gain_index = (gamma * gamma) * (gqa / 8.0) * (128.0 / hd);
    const bool is_high_gain = gain_index > high_gain_threshold;
    const bool protect = is_nope || is_high_gain;
    return {is_nope, is_high_gain, gain_index, is_nope, protect, protect ? 4 : 2};
}

/// APC-safe Causal Anchor-Page (P=16, M=4) geometry: every macro_period-th logical page owns a rotated FP16 DC mean
/// computed strictly from its own non-sink tokens, giving exact prefix invariance at P-token granularity while
/// matching Strata's kManifoldBlock=64 DC amortization (P * M = 64).
struct ManifoldCausalAnchorConfig {
    int head_dim = kManifoldDim;
    int page_size = kManifoldAnchorPageSize;
    int macro_period = kManifoldAnchorMacroPeriod;

    constexpr int macro_tokens() const { return page_size * macro_period; }
    constexpr int anchor_page_index(int logical_page_idx) const {
        return (logical_page_idx / macro_period) * macro_period;
    }
    constexpr bool is_anchor_page(int logical_page_idx) const {
        return logical_page_idx >= 0 && (logical_page_idx % macro_period) == 0;
    }
    constexpr uint64_t dc_slab_bytes_per_head() const { return (uint64_t) head_dim * 4u; }
    constexpr double dc_amortized_bytes_per_head_per_tok() const {
        return (double) dc_slab_bytes_per_head() / (double) macro_tokens();
    }
};

}  // namespace strata::kernels
