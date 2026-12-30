#pragma once
// =============================================================================
// ncsy_iq.hpp - Cleanroom GGUF IQ* / Q4_K / Q8_0 codec definitions, SOA-16
// layout converters (0-byte-overhead native SOA-16 + lossless 140 B/256 R4 SOA-16),
// device USM codebook tables, and SG16 helper decoders for Intel Arc SYCL.
// =============================================================================
#include "ncsy_iq_tables.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace ncsy {

// Codec IDs matching ncx::Code (31..40) + internal Xe2 SOA-16 repacked layouts (41..56)
enum : int {
    // Wire GGUF GSQ-RCO row-major codecs (same numeric IDs as ncx::Code)
    C_IQ1_S   = 31,  // 256 elems,  50 B
    C_IQ1_M   = 32,  // 256 elems,  56 B
    C_IQ2_XXS = 33,  // 256 elems,  66 B
    C_IQ2_XS  = 34,  // 256 elems,  74 B
    C_IQ2_S   = 35,  // 256 elems,  82 B
    C_IQ3_XXS = 36,  // 256 elems,  98 B
    C_IQ3_S   = 37,  // 256 elems, 110 B
    C_IQ4_XS  = 38,  // 256 elems, 136 B
    C_Q4_K    = 39,  // 256 elems, 144 B
    C_Q8_0    = 40,  //  32 elems,  34 B (272 B per 256 elems)

    // Lossless R4 SOA-16 repacked codecs (140 B / 256 elems = 2,240 B per 16x256 tile, ZERO LUTs)
    C_R4_IQ3S   = 41,  // from IQ3_S   (8x32 subblocks, +-{1,3,5,7,9,11,13,15})
    C_R4_IQ3XXS = 42,  // from IQ3_XXS (8x32 subblocks, +-{2,6,10,14,18,22,26,31})
    C_R4_IQ2_32 = 43,  // from IQ2_XXS (8x32 subblocks, +-{8,25,43})
    C_R4_IQ2_16 = 44,  // from IQ2_XS / IQ2_S (16x16 subblocks, +-{8,25,43})
    C_R4_IQ1_16 = 45,  // from IQ1_M   (16x16 subblocks, +-{1,7,9})
    C_R4_IQ1_32 = 46,  // from IQ1_S   (8x32 subblocks, +-{1,7,9})

    // 0-byte-overhead SOA-16 transposed native GGUF codecs (exact same byte count as wire GGUF!)
    C_SOA_IQ1_S   = 47,
    C_SOA_IQ1_M   = 48,
    C_SOA_IQ2_XXS = 49,
    C_SOA_IQ2_XS  = 50,
    C_SOA_IQ2_S   = 51,
    C_SOA_IQ3_XXS = 52,
    C_SOA_IQ3_S   = 53,
    C_SOA_IQ4_XS  = 54,
    C_SOA_Q4_K    = 55,
    C_SOA_Q8_0    = 56,
};

inline constexpr bool is_gguf_iq(int code) { return code >= C_IQ1_S && code <= C_Q8_0; }
inline constexpr bool is_r4_soa(int code)  { return code >= C_R4_IQ3S && code <= C_R4_IQ1_32; }
inline constexpr bool is_native_soa(int code) { return code >= C_SOA_IQ1_S && code <= C_SOA_Q8_0; }
inline constexpr bool is_any_iq(int code)  { return is_gguf_iq(code) || is_r4_soa(code) || is_native_soa(code); }

inline constexpr int soa_code_for(int wire_code) {
    return is_gguf_iq(wire_code) ? (C_SOA_IQ1_S + (wire_code - C_IQ1_S)) : wire_code;
}
inline constexpr int wire_code_for_soa(int soa_code) {
    return is_native_soa(soa_code) ? (C_IQ1_S + (soa_code - C_SOA_IQ1_S)) : soa_code;
}
inline constexpr int r4_code_for(int wire_code) {
    switch (wire_code) {
        case C_IQ3_S:   return C_R4_IQ3S;
        case C_IQ3_XXS: return C_R4_IQ3XXS;
        case C_IQ2_XXS: return C_R4_IQ2_32;
        case C_IQ2_XS:  return C_R4_IQ2_16;
        case C_IQ2_S:   return C_R4_IQ2_16;
        case C_IQ1_S:   return C_R4_IQ1_32;
        case C_IQ1_M:   return C_R4_IQ1_16;
        default:        return -1;
    }
}

inline constexpr int iq_sb_bytes(int code) {
    if (is_native_soa(code)) code = wire_code_for_soa(code);
    switch (code) {
        case C_IQ1_S:     return 50;
        case C_IQ1_M:     return 56;
        case C_IQ2_XXS:   return 66;
        case C_IQ2_XS:    return 74;
        case C_IQ2_S:     return 82;
        case C_IQ3_XXS:   return 98;
        case C_IQ3_S:     return 110;
        case C_IQ4_XS:    return 136;
        case C_Q4_K:      return 144;
        case C_Q8_0:      return 272;
        case C_R4_IQ3S:
        case C_R4_IQ3XXS:
        case C_R4_IQ2_32:
        case C_R4_IQ2_16:
        case C_R4_IQ1_16:
        case C_R4_IQ1_32: return 140;  // 2240 B / 16 rows
        default:          return 0;
    }
}

inline constexpr size_t iq_soa16_tile_bytes(int code) {
    return static_cast<size_t>(iq_sb_bytes(code)) * 16u;
}

inline size_t iq_mat_bytes(int code, size_t rows, size_t cols) {
    const size_t r = (is_native_soa(code) || is_r4_soa(code)) ? ((rows + 15u) & ~size_t(15u)) : rows;
    if (code == C_Q8_0 || code == C_SOA_Q8_0) return r * (cols / 32u) * 34u;
    const size_t sbb = static_cast<size_t>(iq_sb_bytes(code));
    return sbb ? r * (cols / 256u) * sbb : 0u;
}

// Device USM pointers for the 6 IQ codebook grids (33 KB total).
struct IqTables {
    const uint64_t* iq2xxs_grid = nullptr;  // [256]
    const uint64_t* iq2xs_grid  = nullptr;  // [512]
    const uint64_t* iq2s_grid   = nullptr;  // [1024]
    const uint32_t* iq3xxs_grid = nullptr;  // [256]
    const uint32_t* iq3s_grid   = nullptr;  // [512]
    const uint64_t* iq1s_grid   = nullptr;  // [2048] pre-unpacked 8 x int8_t in {-8, 0, +8}
    uint8_t* arena = nullptr;               // backing allocation (33,792 B)
};

inline IqTables iq_alloc_tables(sycl::queue& q) {
    const IqHostTables& ht = iq_host_tables();
    constexpr size_t b0 = 256u * 8u;
    constexpr size_t b1 = 512u * 8u;
    constexpr size_t b2 = 1024u * 8u;
    constexpr size_t b3 = 256u * 4u;
    constexpr size_t b4 = 512u * 4u;
    constexpr size_t b5 = 2048u * 8u;
    constexpr size_t tot = b0 + b1 + b2 + b3 + b4 + b5;
    uint8_t* d = sycl::malloc_device<uint8_t>(tot, q);
    if (!d) throw std::runtime_error("failed to allocate 33 KB IqTables");
    size_t off = 0;
    IqTables t{};
    t.arena = d;
    t.iq2xxs_grid = reinterpret_cast<const uint64_t*>(d + off); q.memcpy(d + off, ht.iq2xxs_grid, b0); off += b0;
    t.iq2xs_grid  = reinterpret_cast<const uint64_t*>(d + off); q.memcpy(d + off, ht.iq2xs_grid,  b1); off += b1;
    t.iq2s_grid   = reinterpret_cast<const uint64_t*>(d + off); q.memcpy(d + off, ht.iq2s_grid,   b2); off += b2;
    t.iq3xxs_grid = reinterpret_cast<const uint32_t*>(d + off); q.memcpy(d + off, ht.iq3xxs_grid, b3); off += b3;
    t.iq3s_grid   = reinterpret_cast<const uint32_t*>(d + off); q.memcpy(d + off, ht.iq3s_grid,   b4); off += b4;
    t.iq1s_grid   = reinterpret_cast<const uint64_t*>(d + off); q.memcpy(d + off, ht.iq1s_grid_s8x8, b5); off += b5;
    q.wait();
    return t;
}

// =============================================================================
// Quantized activation structures for Xe2 ESIMD INT8 XMX DPAS (exact per-32)
// =============================================================================
struct alignas(16) Q81Blk {
    float d;        // amax / 127.0f
    float s0;       // d * sum(qs[0..15])
    float s1;       // d * sum(qs[16..31])
    float s;        // d * sum(qs[0..31]) = s0 + s1
    int8_t qs[32];  // 32 symmetric int8 quantized activations
};
static_assert(sizeof(Q81Blk) == 48, "Q81Blk must be 48 bytes");

struct alignas(64) Q81Tile8 {
    int32_t qs[64]; // 8 rows x 8 int32 (32 int8/row) for single 256B block_load -> dpas
    float d[8];
    float s[8];
};
static_assert(sizeof(Q81Tile8) == 320, "Q81Tile8 must be 320 bytes");

struct alignas(64) Q81Tile8Split {
    // Legacy placeholder kept for ABI/header compatibility (superseded by in-register in_halves DPAS).
    int32_t qs[16];
};

// =============================================================================
// Host helpers: 0-byte-overhead SOA-16 transpose & lossless R4 SOA-16 repacker
// =============================================================================
inline uint16_t iq_h_rd16(const uint8_t* p) noexcept {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
inline uint32_t iq_h_rd32(const uint8_t* p) noexcept {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}
inline float iq_h_fp16(uint16_t h) noexcept {
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
}

// Transpose one 16-row x 256-col native GGUF superblock into 0-byte-overhead SOA-16 tile.
// Tile layouts (exact byte match to wire GGUF x 16 rows):
//   IQ1_M   ( 896 B): 14 u32 words x 16 rows (all 56 B = 14 u32 words)
//   IQ2_XXS (1056 B): 32 B d[16] + 16 u32 words x 16 rows
//   IQ2_XS  (1184 B): 32 B d[16] + 18 u32 words x 16 rows
//   IQ2_S   (1312 B): 32 B d[16] + 20 u32 words x 16 rows
//   IQ3_XXS (1568 B): 32 B d[16] + 24 u32 words x 16 rows
//   IQ3_S   (1760 B): 32 B d[16] + 27 u32 words x 16 rows
//   IQ4_XS  (2176 B): 34 u32 words x 16 rows (all 136 B = 34 u32 words)
//   Q4_K    (2304 B): 36 u32 words x 16 rows (all 144 B = 36 u32 words)
//   Q8_0    (4352 B): 8 sub-tiles of (32 B d[16] + 8 u32 words x 16 rows = 544 B)
inline void iq_transpose_tile16_host(int wire_code, const uint8_t* src, int N, int K, int r0, int sb, uint8_t* dtile) noexcept {
    const int nsb = K >> 8;
    const size_t sbb = static_cast<size_t>(iq_sb_bytes(wire_code));
    if (wire_code == C_Q8_0) {
        for (int r = 0; r < 16; ++r) {
            const bool valid = (r0 + r < N);
            const uint8_t* sblk = valid ? (src + (static_cast<size_t>(r0 + r) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * 272u) : nullptr;
            for (int sub = 0; sub < 8; ++sub) {
                uint8_t* dtp = dtile + static_cast<size_t>(sub) * 544u;
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dtp + 32u);
                if (valid) {
                    const uint8_t* sbp = sblk + static_cast<size_t>(sub) * 34u;
                    reinterpret_cast<uint16_t*>(dtp)[r] = iq_h_rd16(sbp);
                    for (int w = 0; w < 8; ++w) d32[w * 16 + r] = iq_h_rd32(sbp + 2u + w * 4u);
                } else {
                    reinterpret_cast<uint16_t*>(dtp)[r] = 0u;
                    for (int w = 0; w < 8; ++w) d32[w * 16 + r] = 0u;
                }
            }
        }
    } else if (wire_code == C_IQ1_M || wire_code == C_IQ4_XS || wire_code == C_Q4_K) {
        const int nwords = static_cast<int>(sbb >> 2);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile);
        for (int r = 0; r < 16; ++r) {
            if (r0 + r < N) {
                const uint8_t* sblk = src + (static_cast<size_t>(r0 + r) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * sbb;
                for (int w = 0; w < nwords; ++w) d32[w * 16 + r] = iq_h_rd32(sblk + w * 4u);
            } else {
                for (int w = 0; w < nwords; ++w) d32[w * 16 + r] = 0u;
            }
        }
    } else {
        // IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S: 2 B fp16 d + (sbb - 2)/4 u32 words
        const int nwords = static_cast<int>((sbb - 2u) >> 2);
        uint16_t* d16 = reinterpret_cast<uint16_t*>(dtile);
        uint32_t* d32 = reinterpret_cast<uint32_t*>(dtile + 32u);
        for (int r = 0; r < 16; ++r) {
            if (r0 + r < N) {
                const uint8_t* sblk = src + (static_cast<size_t>(r0 + r) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * sbb;
                d16[r] = iq_h_rd16(sblk);
                for (int w = 0; w < nwords; ++w) d32[w * 16 + r] = iq_h_rd32(sblk + 2u + w * 4u);
            } else {
                d16[r] = 0u;
                for (int w = 0; w < nwords; ++w) d32[w * 16 + r] = 0u;
            }
        }
    }
}

inline void iq_transpose_mat_soa16(int wire_code, const uint8_t* src, int N, int K, uint8_t* dst, int nthreads = 1) {
    const int nt = (N + 15) >> 4;
    const int nsb = K >> 8;
    const size_t tb = iq_soa16_tile_bytes(wire_code);
    auto work = [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            for (int sb = 0; sb < nsb; ++sb) {
                iq_transpose_tile16_host(wire_code, src, N, K, t * 16, sb,
                                         dst + (static_cast<size_t>(t) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * tb);
            }
        }
    };
    if (nthreads <= 1 || nt < 16) { work(0, nt); return; }
    std::vector<std::thread> th;
    const int chunk = (nt + nthreads - 1) / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        const int a = i * chunk, b = std::min(nt, a + chunk);
        if (a < b) th.emplace_back(work, a, b);
    }
    for (auto& x : th) x.join();
}

// Pack 32 4-bit codes q[0..31] into 4 uint32_t words in VNNI-4 nibble layout:
//   word j (0..3) byte b (0..3): lo nibble = q[4*j + b], hi nibble = q[16 + 4*j + b]
// So `q64 & 0x0F0F0F0Fu` yields VNNI-4 words 0..3 (elems 0..15) and `(q64>>4) & 0x0F0F0F0Fu` yields words 4..7 (elems 16..31)!
inline void r4_pack_sub32_vnni(const uint8_t q[32], uint32_t out4[4]) noexcept {
    for (int j = 0; j < 4; ++j) {
        uint32_t w = 0u;
        for (int b = 0; b < 4; ++b) {
            const uint32_t lo = static_cast<uint32_t>(q[j * 4 + b] & 0xFu);
            const uint32_t hi = static_cast<uint32_t>(q[16 + j * 4 + b] & 0xFu);
            w |= (lo | (hi << 4)) << (8 * b);
        }
        out4[j] = w;
    }
}

// Lossless repack of one 16-row x 256-col IQ* tile into 2,240 B R4_SOA16 tile:
//   [0..63]:    float    d_super[16]
//   [64..127]:  uint32_t sc0[16]     (bytes sc[0..3])
//   [128..191]: uint32_t sc1[16]     (bytes sc[4..7])
//   [192..2239]:uint32_t qs[32][16]  (8 subblocks x 4 u32 words x 16 rows)
inline void iq_repack_tile16_r4_host(int wire_code, const uint8_t* src, int N, int K, int r0, int sb, uint8_t* dtile) noexcept {
    const IqHostTables& ht = iq_host_tables();
    const int nsb = K >> 8;
    const size_t sbb = static_cast<size_t>(iq_sb_bytes(wire_code));
    float* d_out = reinterpret_cast<float*>(dtile);
    uint32_t* sc0_out = reinterpret_cast<uint32_t*>(dtile + 64u);
    uint32_t* sc1_out = reinterpret_cast<uint32_t*>(dtile + 128u);
    uint32_t* qs_out = reinterpret_cast<uint32_t*>(dtile + 192u);

    for (int r = 0; r < 16; ++r) {
        if (r0 + r >= N) {
            d_out[r] = 0.0f;
            sc0_out[r] = 0u;
            sc1_out[r] = 0u;
            for (int j = 0; j < 32; ++j) qs_out[j * 16 + r] = 0u;
            continue;
        }
        const uint8_t* blk = src + (static_cast<size_t>(r0 + r) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * sbb;
        uint8_t sc[8] = {};
        float d_super = 0.f;

        if (wire_code == C_IQ3_S) {
            d_super = iq_h_fp16(iq_h_rd16(blk));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* qs = blk + 2 + ib * 8;
                const uint8_t hb = blk[66 + ib];
                const uint8_t* sgn = blk + 74 + ib * 4;
                const uint8_t scb = blk[106 + (ib >> 1)];
                const uint8_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
                sc[ib] = static_cast<uint8_t>(1u + 2u * sc4);
                uint8_t q[32];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t i0 = static_cast<uint32_t>(qs[l * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
                    const uint32_t i1 = static_cast<uint32_t>(qs[l * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
                    const uint32_t g0 = ht.iq3s_grid[i0], g1 = ht.iq3s_grid[i1];
                    const uint8_t sb8 = sgn[l];
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t v0 = static_cast<uint8_t>((g0 >> (8 * j)) & 0xFFu);
                        const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                        q[l * 8 + j]     = static_cast<uint8_t>(((v0 - 1u) >> 1) | ((sb8 & (1u << j)) ? 8u : 0u));
                        q[l * 8 + j + 4] = static_cast<uint8_t>(((v1 - 1u) >> 1) | ((sb8 & (1u << (j + 4))) ? 8u : 0u));
                    }
                }
                uint32_t w4[4];
                r4_pack_sub32_vnni(q, w4);
                for (int j = 0; j < 4; ++j) qs_out[(ib * 4 + j) * 16 + r] = w4[j];
            }
        } else if (wire_code == C_IQ3_XXS) {
            d_super = iq_h_fp16(iq_h_rd16(blk)) * 0.5f;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* qs = blk + 2 + ib * 8;
                const uint32_t aux = iq_h_rd32(blk + 66 + ib * 4);
                sc[ib] = static_cast<uint8_t>(1u + 2u * (aux >> 28));
                uint8_t q[32];
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sb8 = ht.ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                    const uint32_t g0 = ht.iq3xxs_grid[qs[l * 2 + 0]];
                    const uint32_t g1 = ht.iq3xxs_grid[qs[l * 2 + 1]];
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t v0 = static_cast<uint8_t>((g0 >> (8 * j)) & 0xFFu);
                        const uint8_t v1 = static_cast<uint8_t>((g1 >> (8 * j)) & 0xFFu);
                        q[l * 8 + j]     = static_cast<uint8_t>((v0 >> 3) | ((sb8 & (1u << j)) ? 8u : 0u));
                        q[l * 8 + j + 4] = static_cast<uint8_t>((v1 >> 3) | ((sb8 & (1u << (j + 4))) ? 8u : 0u));
                    }
                }
                uint32_t w4[4];
                r4_pack_sub32_vnni(q, w4);
                for (int j = 0; j < 4; ++j) qs_out[(ib * 4 + j) * 16 + r] = w4[j];
            }
        } else if (wire_code == C_IQ2_XXS) {
            d_super = iq_h_fp16(iq_h_rd16(blk)) * 0.125f;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t* gidx = blk + 2 + ib * 8;
                const uint32_t aux = iq_h_rd32(gidx + 4);
                sc[ib] = static_cast<uint8_t>(1u + 2u * (aux >> 28));
                uint8_t q[32];
                for (int l = 0; l < 4; ++l) {
                    const uint64_t gval = ht.iq2xxs_grid[gidx[l]];
                    const uint8_t sb8 = ht.ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                        q[l * 8 + j] = static_cast<uint8_t>((mag >> 4) | ((sb8 & (1u << j)) ? 8u : 0u));
                    }
                }
                uint32_t w4[4];
                r4_pack_sub32_vnni(q, w4);
                for (int j = 0; j < 4; ++j) qs_out[(ib * 4 + j) * 16 + r] = w4[j];
            }
        } else if (wire_code == C_IQ2_XS) {
            d_super = iq_h_fp16(iq_h_rd16(blk)) * 0.125f;
            for (int ib = 0; ib < 8; ++ib) {
                sc[ib] = blk[66 + ib];  // lo nib = s0, hi nib = s1
                uint8_t q[32];
                for (int l = 0; l < 4; ++l) {
                    const uint16_t qw = iq_h_rd16(blk + 2 + (ib * 4 + l) * 2);
                    const uint64_t gval = ht.iq2xs_grid[qw & 511u];
                    const uint8_t sb8 = ht.ksigns_iq2xs[qw >> 9];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                        q[l * 8 + j] = static_cast<uint8_t>((mag >> 4) | ((sb8 & (1u << j)) ? 8u : 0u));
                    }
                }
                uint32_t w4[4];
                r4_pack_sub32_vnni(q, w4);
                for (int j = 0; j < 4; ++j) qs_out[(ib * 4 + j) * 16 + r] = w4[j];
            }
        } else if (wire_code == C_IQ2_S) {
            d_super = iq_h_fp16(iq_h_rd16(blk)) * 0.125f;
            for (int ib = 0; ib < 8; ++ib) {
                sc[ib] = blk[74 + ib];  // lo nib = s0, hi nib = s1
                const uint8_t hb = blk[66 + ib];
                uint8_t q[32];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = static_cast<uint32_t>(blk[2 + ib * 4 + l]) |
                                         ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 0x300u);
                    const uint64_t gval = ht.iq2s_grid[idx];
                    const uint8_t sb8 = blk[34 + ib * 4 + l];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t mag = static_cast<uint8_t>((gval >> (8 * j)) & 0xFFu);
                        q[l * 8 + j] = static_cast<uint8_t>((mag >> 4) | ((sb8 & (1u << j)) ? 8u : 0u));
                    }
                }
                uint32_t w4[4];
                r4_pack_sub32_vnni(q, w4);
                for (int j = 0; j < 4; ++j) qs_out[(ib * 4 + j) * 16 + r] = w4[j];
            }
        } else if (wire_code == C_IQ1_S) {
            d_super = iq_h_fp16(iq_h_rd16(blk)) * 0.125f;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t hw = iq_h_rd16(blk + 34 + ib * 2);
                sc[ib] = static_cast<uint8_t>(1u + 2u * ((hw >> 12) & 7u));
                const bool neg_delta = (hw & 0x8000u) != 0u;
                uint8_t q[32];
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = static_cast<uint32_t>(blk[2 + ib * 4 + l]) |
                                         (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
                    const uint64_t gv = ht.iq1s_grid_s8[idx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t val = static_cast<int8_t>((gv >> (8 * j)) & 0xFFu);
                        const int v8 = static_cast<int>(val) * 8 + (neg_delta ? -1 : 1); // in {-9,-7,-1,+1,+7,+9}
                        const uint8_t neg = (v8 < 0) ? 8u : 0u;
                        const int av = (v8 < 0) ? -v8 : v8; // 1, 7, 9
                        const uint8_t mc = (av == 1) ? 0u : (av == 7 ? 1u : 2u);
                        q[l * 8 + j] = static_cast<uint8_t>(mc | neg);
                    }
                }
                uint32_t w4[4];
                r4_pack_sub32_vnni(q, w4);
                for (int j = 0; j < 4; ++j) qs_out[(ib * 4 + j) * 16 + r] = w4[j];
            }
        } else if (wire_code == C_IQ1_M) {
            const uint16_t s0 = iq_h_rd16(blk + 48), s1 = iq_h_rd16(blk + 50);
            const uint16_t s2 = iq_h_rd16(blk + 52), s3 = iq_h_rd16(blk + 54);
            const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            d_super = iq_h_fp16(d_bits) * 0.125f;
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
                const int sh0 = 6 * (ib & 1);
                const uint8_t ls0 = static_cast<uint8_t>((sw >> sh0) & 7u);
                const uint8_t ls1 = static_cast<uint8_t>((sw >> (sh0 + 3)) & 7u);
                sc[ib] = static_cast<uint8_t>(ls0 | (ls1 << 4));
                uint8_t q[32];
                for (int l = 0; l < 4; ++l) {
                    const uint8_t hb = blk[32 + ib * 2 + (l >> 1)];
                    const uint32_t idx = static_cast<uint32_t>(blk[ib * 4 + l]) |
                                         ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                                  : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
                    const bool neg_delta = (hb & ((l & 1) ? 0x80u : 0x08u)) != 0u;
                    const uint64_t gv = ht.iq1s_grid_s8[idx];
                    for (int j = 0; j < 8; ++j) {
                        const int8_t val = static_cast<int8_t>((gv >> (8 * j)) & 0xFFu);
                        const int v8 = static_cast<int>(val) * 8 + (neg_delta ? -1 : 1); // in {-9,-7,-1,+1,+7,+9}
                        const uint8_t neg = (v8 < 0) ? 8u : 0u;
                        const int av = (v8 < 0) ? -v8 : v8; // 1, 7, 9
                        const uint8_t mc = (av == 1) ? 0u : (av == 7 ? 1u : 2u);
                        q[l * 8 + j] = static_cast<uint8_t>(mc | neg);
                    }
                }
                uint32_t w4[4];
                r4_pack_sub32_vnni(q, w4);
                for (int j = 0; j < 4; ++j) qs_out[(ib * 4 + j) * 16 + r] = w4[j];
            }
        }
        d_out[r] = d_super;
        sc0_out[r] = static_cast<uint32_t>(sc[0]) | (static_cast<uint32_t>(sc[1]) << 8) |
                     (static_cast<uint32_t>(sc[2]) << 16) | (static_cast<uint32_t>(sc[3]) << 24);
        sc1_out[r] = static_cast<uint32_t>(sc[4]) | (static_cast<uint32_t>(sc[5]) << 8) |
                     (static_cast<uint32_t>(sc[6]) << 16) | (static_cast<uint32_t>(sc[7]) << 24);
    }
}

inline void iq_repack_mat_r4_soa16(int wire_code, const uint8_t* src, int N, int K, uint8_t* dst, int nthreads = 1) {
    const int nt = (N + 15) >> 4;
    const int nsb = K >> 8;
    constexpr size_t tb = 2240u;
    auto work = [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            for (int sb = 0; sb < nsb; ++sb) {
                iq_repack_tile16_r4_host(wire_code, src, N, K, t * 16, sb,
                                         dst + (static_cast<size_t>(t) * static_cast<size_t>(nsb) + static_cast<size_t>(sb)) * tb);
            }
        }
    };
    if (nthreads <= 1 || nt < 16) { work(0, nt); return; }
    std::vector<std::thread> th;
    const int chunk = (nt + nthreads - 1) / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        const int a = i * chunk, b = std::min(nt, a + chunk);
        if (a < b) th.emplace_back(work, a, b);
    }
    for (auto& x : th) x.join();
}

// =============================================================================
// Device-side SG16 decoders (for DMTP-5 proxy pack/rescore & scalar fallback)
// =============================================================================
inline uint16_t iq_d_rd16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
inline uint32_t iq_d_rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline float iq_d_fp16(uint16_t b) { return static_cast<float>(sycl::bit_cast<sycl::half>(b)); }
inline uint32_t iq_ksigns_7bit(uint32_t s) {
    uint32_t p = s ^ (s >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    return s | ((p & 1u) << 7);
}
inline float iq4nl_val(int nib) {
    static constexpr int8_t kLut[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return static_cast<float>(kLut[nib & 15]);
}

inline float iq3s_r4_val(uint32_t nib) {
    const float mag = static_cast<float>(1u + 2u * (nib & 7u));
    return (nib & 8u) ? -mag : mag;
}

// Decode 32 weights of subblock `ib` (0..7) of row `tok` from SOA-16/R4 lm_head (used by DMTP-5 proxy pack!)
inline void iq_soa16_dec32_lm(int code, const uint8_t* W, int K, int tok, int ib_tot, float out32[32],
                              const uint32_t* iq3s_grid = nullptr) {
    const int nsb = K >> 8;
    const int sb = ib_tot >> 3;
    const int ib = ib_tot & 7;
    const int tile = tok >> 4;
    const int r = tok & 15;
    if (code == C_R4_IQ3S) {
        const uint8_t* tp = W + (static_cast<size_t>(tile) * nsb + sb) * 2240u;
        const float d_sup = reinterpret_cast<const float*>(tp)[r];
        const uint32_t scw = reinterpret_cast<const uint32_t*>(tp + (ib < 4 ? 64u : 128u))[r];
        const float dl = d_sup * static_cast<float>((scw >> ((ib & 3) * 8)) & 0xFFu);
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(tp + 192u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = qs[(ib * 4 + j) * 16 + r];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t bt = (u >> (8 * b)) & 0xFFu;
                out32[j * 4 + b]      = dl * iq3s_r4_val(bt & 0x0Fu);
                out32[16 + j * 4 + b] = dl * iq3s_r4_val(bt >> 4);
            }
        }
    } else if (code == C_SOA_IQ3_S) {
        const uint8_t* tp = W + (static_cast<size_t>(tile) * nsb + sb) * 1760u;
        const float d = iq_d_fp16(reinterpret_cast<const uint16_t*>(tp)[r]);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tp + 32u);
        const uint32_t scw = w32[26 * 16 + r];
        const uint32_t scb = (scw >> ((ib >> 1) * 8)) & 0xFFu;
        const uint32_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
        const float dl = d * static_cast<float>(1u + 2u * sc4);
        const uint32_t qhw = w32[(16 + (ib >> 2)) * 16 + r];
        const uint32_t hb = (qhw >> ((ib & 3) * 8)) & 0xFFu;
        const uint32_t q0 = w32[(2 * ib + 0) * 16 + r];
        const uint32_t q1 = w32[(2 * ib + 1) * 16 + r];
        const uint32_t sword = w32[(18 + ib) * 16 + r];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw2 = (l < 2) ? q0 : q1;
            const int bsh = (l & 1) * 16;
            const uint32_t i0 = ((qw2 >> bsh) & 0xFFu) | ((hb << (8 - 2 * l)) & 256u);
            const uint32_t i1 = ((qw2 >> (bsh + 8)) & 0xFFu) | ((hb << (7 - 2 * l)) & 256u);
            const uint32_t g0 = iq3s_grid[i0];
            const uint32_t g1 = iq3s_grid[i1];
            const uint32_t sgn = (sword >> (8 * l)) & 0xFFu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float m0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                out32[l * 8 + j]     = dl * ((sgn & (1u << j)) ? -m0 : m0);
                out32[l * 8 + j + 4] = dl * ((sgn & (1u << (j + 4))) ? -m1 : m1);
            }
        }
    } else if (code == C_SOA_IQ4_XS) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(W + (static_cast<size_t>(tile) * nsb + sb) * 2176u);
        const uint32_t dh = w32[0 * 16 + r];
        const uint32_t sl = w32[1 * 16 + r];
        const float d = iq_d_fp16(static_cast<uint16_t>(dh & 0xFFFFu));
        const uint32_t ls = ((sl >> (4 * ib)) & 0x0Fu) | (((dh >> (16 + 2 * ib)) & 3u) << 4);
        const float dl = d * static_cast<float>(static_cast<int>(ls) - 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = w32[(2 + ib * 4 + j) * 16 + r];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t bt = (u >> (8 * b)) & 0xFFu;
                out32[j * 4 + b]      = dl * iq4nl_val(static_cast<int>(bt & 0x0Fu));
                out32[16 + j * 4 + b] = dl * iq4nl_val(static_cast<int>(bt >> 4));
            }
        }
    } else if (code == C_SOA_Q4_K) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(W + (static_cast<size_t>(tile) * nsb + sb) * 2304u);
        const uint32_t dm  = w32[0 * 16 + r];
        const uint32_t sc0 = w32[1 * 16 + r];
        const uint32_t sc1 = w32[2 * 16 + r];
        const uint32_t sc2 = w32[3 * 16 + r];
        const float d = iq_d_fp16(static_cast<uint16_t>(dm & 0xFFFFu));
        const float dmin = iq_d_fp16(static_cast<uint16_t>(dm >> 16));
        uint32_t sc = 0, mn = 0;
        if (ib < 4) {
            sc = (sc0 >> (ib * 8)) & 63u;
            mn = (sc1 >> (ib * 8)) & 63u;
        } else {
            const int k = ib - 4;
            sc = ((sc2 >> (k * 8)) & 0x0Fu) | (((sc0 >> (k * 8 + 6)) & 3u) << 4);
            mn = ((sc2 >> (k * 8 + 4)) & 0x0Fu) | (((sc1 >> (k * 8 + 6)) & 3u) << 4);
        }
        const float dl = d * static_cast<float>(sc);
        const float ml = dmin * static_cast<float>(mn);
        const int g = ib >> 1;
        const int hi = ib & 1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t u = w32[(4 + g * 8 + j) * 16 + r];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t bt = (u >> (8 * b)) & 0xFFu;
                const uint32_t q = hi ? (bt >> 4) : (bt & 0x0Fu);
                out32[j * 4 + b] = dl * static_cast<float>(q) - ml;
            }
        }
    } else if (code == C_SOA_Q8_0) {
        const uint8_t* st = W + (static_cast<size_t>(tile) * nsb + sb) * 4352u + static_cast<size_t>(ib) * 544u;
        const float d = iq_d_fp16(reinterpret_cast<const uint16_t*>(st)[r]);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(st + 32u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t u = w32[j * 16 + r];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                out32[j * 4 + b] = d * static_cast<float>(static_cast<int8_t>((u >> (8 * b)) & 0xFFu));
            }
        }
    }
}

// SG16 lane-16 dot product over one 256-weight superblock of SOA-16/R4 lm_head (used by DMTP-5 rescore!)
inline float iq_soa16_lane_dot_sb(int code, const uint8_t* W, int K, int tok, int sb, int l, const float* sx_sb,
                                  const uint32_t* iq3s_grid = nullptr) {
    const int nsb = K >> 8;
    const int tile = tok >> 4;
    const int r = tok & 15;
    const int ib = l >> 1;
    const int half = l & 1;
    if (code == C_R4_IQ3S) {
        const uint8_t* tp = W + (static_cast<size_t>(tile) * nsb + sb) * 2240u;
        const float d_sup = reinterpret_cast<const float*>(tp)[r];
        const uint32_t scw = reinterpret_cast<const uint32_t*>(tp + (ib < 4 ? 64u : 128u))[r];
        const float dl = d_sup * static_cast<float>((scw >> ((ib & 3) * 8)) & 0xFFu);
        const uint32_t* qs = reinterpret_cast<const uint32_t*>(tp + 192u);
        const float* xp = sx_sb + l * 16;
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = qs[(ib * 4 + j) * 16 + r];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t bt = (u >> (8 * b)) & 0xFFu;
                const uint32_t nib = half ? (bt >> 4) : (bt & 0x0Fu);
                acc += iq3s_r4_val(nib) * xp[j * 4 + b];
            }
        }
        return acc * dl;
    } else if (code == C_SOA_IQ3_S) {
        const uint8_t* tp = W + (static_cast<size_t>(tile) * nsb + sb) * 1760u;
        const float d = iq_d_fp16(reinterpret_cast<const uint16_t*>(tp)[r]);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(tp + 32u);
        const uint32_t scw = w32[26 * 16 + r];
        const uint32_t scb = (scw >> ((ib >> 1) * 8)) & 0xFFu;
        const uint32_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0x0Fu);
        const float dl = d * static_cast<float>(1u + 2u * sc4);
        const uint32_t qhw = w32[(16 + (ib >> 2)) * 16 + r];
        const uint32_t hb = (qhw >> ((ib & 3) * 8)) & 0xFFu;
        const uint32_t qw = w32[(2 * ib + half) * 16 + r];
        const uint32_t sword = w32[(18 + ib) * 16 + r];
        const float* xp = sx_sb + l * 16;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int ls = half * 2 + k;
            const int bsh = k * 16;
            const uint32_t i0 = ((qw >> bsh) & 0xFFu) | ((hb << (8 - 2 * ls)) & 256u);
            const uint32_t i1 = ((qw >> (bsh + 8)) & 0xFFu) | ((hb << (7 - 2 * ls)) & 256u);
            const uint32_t g0 = iq3s_grid[i0];
            const uint32_t g1 = iq3s_grid[i1];
            const uint32_t sgn = (sword >> (8 * ls)) & 0xFFu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float m0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                acc += ((sgn & (1u << j)) ? -m0 : m0) * xp[k * 8 + j];
                acc += ((sgn & (1u << (j + 4))) ? -m1 : m1) * xp[k * 8 + j + 4];
            }
        }
        return acc * dl;
    } else if (code == C_SOA_IQ4_XS) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(W + (static_cast<size_t>(tile) * nsb + sb) * 2176u);
        const uint32_t dh = w32[0 * 16 + r];
        const uint32_t sl = w32[1 * 16 + r];
        const float d = iq_d_fp16(static_cast<uint16_t>(dh & 0xFFFFu));
        const uint32_t ls = ((sl >> (4 * ib)) & 0x0Fu) | (((dh >> (16 + 2 * ib)) & 3u) << 4);
        const float dl = d * static_cast<float>(static_cast<int>(ls) - 32);
        const float* xp = sx_sb + l * 16;
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = w32[(2 + ib * 4 + j) * 16 + r];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t bt = (u >> (8 * b)) & 0xFFu;
                const int nib = half ? static_cast<int>(bt >> 4) : static_cast<int>(bt & 0x0Fu);
                acc += iq4nl_val(nib) * xp[j * 4 + b];
            }
        }
        return acc * dl;
    } else if (code == C_SOA_Q4_K) {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(W + (static_cast<size_t>(tile) * nsb + sb) * 2304u);
        const uint32_t dm  = w32[0 * 16 + r];
        const uint32_t sc0 = w32[1 * 16 + r];
        const uint32_t sc1 = w32[2 * 16 + r];
        const uint32_t sc2 = w32[3 * 16 + r];
        const float d = iq_d_fp16(static_cast<uint16_t>(dm & 0xFFFFu));
        const float dmin = iq_d_fp16(static_cast<uint16_t>(dm >> 16));
        uint32_t sc = 0, mn = 0;
        if (ib < 4) {
            sc = (sc0 >> (ib * 8)) & 63u;
            mn = (sc1 >> (ib * 8)) & 63u;
        } else {
            const int k = ib - 4;
            sc = ((sc2 >> (k * 8)) & 0x0Fu) | (((sc0 >> (k * 8 + 6)) & 3u) << 4);
            mn = ((sc2 >> (k * 8 + 4)) & 0x0Fu) | (((sc1 >> (k * 8 + 6)) & 3u) << 4);
        }
        const float dl = d * static_cast<float>(sc);
        const float ml = dmin * static_cast<float>(mn);
        const int g = ib >> 1;
        const int hi = ib & 1;
        const float* xp = sx_sb + l * 16;
        float acc = 0.f, xsum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = w32[(4 + g * 8 + half * 4 + j) * 16 + r];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t bt = (u >> (8 * b)) & 0xFFu;
                const uint32_t q = hi ? (bt >> 4) : (bt & 0x0Fu);
                const float xv = xp[j * 4 + b];
                acc += static_cast<float>(q) * xv;
                xsum += xv;
            }
        }
        return acc * dl - ml * xsum;
    } else if (code == C_SOA_Q8_0) {
        const uint8_t* st = W + (static_cast<size_t>(tile) * nsb + sb) * 4352u + static_cast<size_t>(ib) * 544u;
        const float d = iq_d_fp16(reinterpret_cast<const uint16_t*>(st)[r]);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(st + 32u);
        const float* xp = sx_sb + l * 16;
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = w32[(half * 4 + j) * 16 + r];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                acc += static_cast<float>(static_cast<int8_t>((u >> (8 * b)) & 0xFFu)) * xp[j * 4 + b];
            }
        }
        return acc * d;
    }
    return 0.f;
}

}  // namespace ncsy
