#pragma once
// iq_sm120.cuh — matrix-vector and small-batch products (M = 1..8) for codebook-quantised weights on NVIDIA Blackwell:
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS, one matrix or a whole expert group per launch.
//
// USAGE
//   1. Once, at load time:      iq::Book book;  iq::register_book(iq::Format::kIQ2_XXS, mag, 256, 8, unit, &book);
//                               (IQ4_XS: iq::register_levels(levels, &book))
//   2. Per shape:               iq::Config cfg = iq::default_config(card, book, M, N, K, experts, sum, fp32);
//   3. Per launch:              cudaError_t e = iq::launch(gemv, cfg, stream, pdl);       gemv: GroupedGemv<ActQ81> or <ActF32>
//                               iq::launch_as<iq::Format::kIQ2_XXS>(...) is the same and compiles the kernels of one format only
//
// CONTRACT
//   Weights   N rows of K / 256 blocks without padding. The matrix starts at a multiple of 16 bytes, and memory is readable up to the
//             next multiple of 16 bytes after its end. K is a multiple of 256. launch() checks the address of `dense`; it cannot check the
//             pointers in an expert list.
//   x         FP32 activations must be finite: a NaN can disappear, and the result looks like a normal number.
//   PDL       With pdl = true the kernel may start before its predecessor has finished. It reads x, gate, the expert list and every
//             expert's weights only after griddepcontrol.wait. Only `dense` weights and the codebook are read earlier, so the
//             predecessor must not write those two.
//   Results   All arithmetic on weights is exact in integers and the float additions follow one fixed order: M, the kernel path, the
//             configuration, the card and PDL do not change a single bit of a row's result.
//
// HOW IT WORKS
//   cp.async copies raw blocks to shared memory ahead of use, so the loads in flight cost no registers. Codebook entries hold PRMT selectors
//   (IQ2) or magnitudes (IQ3); signs come from a small table.
//   kRows, kWide  One launch covers all rows of all experts. Every warp takes its rows in turn and has its own ring of copies, so no barrier
//                 holds it up. A lane decodes 32 weights and multiplies them with all M activation rows (dp4a). kRows: a warp works on four
//                 rows, eight lanes each. kWide: on one row, four blocks at a time. default_config() picks one of these two almost everywhere.
//   kDot, kMma    A CTA works through "items", ranges of rows of one expert, with barriers in between. kMma decodes tiles of 8 rows x 128
//                 weights and multiplies them on the INT8 tensor core, with the activations as the 16-row operand.
//   Triggers      Only the last warp of a CTA runs wait, fence, trigger: the fence makes its warp wait for all loads it has under way.
//   Memory        If a configuration needs more shared memory than a CTA may have, launch() uses fewer buffers, then kMma or kDot, then fewer
//                 rows of x per kernel. It returns cudaErrorInvalidValue if that does not help either.
//   FP32 activations are turned into 22-bit fixed point per 32 elements inside the kernel (error 2^-22 of the block maximum) and
//   multiplied as three byte planes.

#include "sm120_common.cuh"

#include <vector>

namespace strata::cuda::sm120_v3::iq {

// ============================================================================
// Codebooks
// ============================================================================
enum class Format : std::uint8_t { kIQ2_XXS, kIQ2_XS, kIQ2_S, kIQ3_XXS, kIQ3_S, kIQ4_XS };

constexpr int block_bytes(Format f) {
    return f == Format::kIQ2_XXS ? 66 : f == Format::kIQ2_XS ? 74 : f == Format::kIQ2_S ? 82 : f == Format::kIQ3_XXS ? 98 : f == Format::kIQ3_S ? 110 : 136;
}

// Small host-side handle; copy it freely. `table` is device memory owned by the handle that register_book() filled.
struct Book {
    Format format = Format::kIQ2_XXS;
    float unit = 1.0f;
    std::uint32_t* table = nullptr;
    std::uint32_t level[4] = {0, 0, 0, 0};  // IQ2: the four magnitudes and their negatives; IQ4_XS: the 16 levels
};

// mag: codes x weights magnitudes, one byte each, as the loader has them. Fails if the codebook does not have the properties that the
// kernels rely on: every magnitude in 1..63 and, for the IQ2 formats, at most four different ones.
inline cudaError_t register_book(Format f, const std::uint8_t* mag, int codes, int weights, float unit, Book* out) {
    const bool iq2 = f == Format::kIQ2_XXS || f == Format::kIQ2_XS || f == Format::kIQ2_S, iq3 = f == Format::kIQ3_XXS || f == Format::kIQ3_S;
    const int want = f == Format::kIQ2_S ? 1024 : f == Format::kIQ2_XS || f == Format::kIQ3_S ? 512 : 256;
    if ((!iq2 && !iq3) || codes != want || weights != (iq2 ? 8 : 4) || !mag || !out) return cudaErrorInvalidValue;
    const bool plain_sign = f == Format::kIQ2_S || f == Format::kIQ3_S;  // 8 stored sign bits; otherwise 7, and the eighth is their XOR
    const int signs = plain_sign ? 256 : 128;
    Book b;
    b.format = f;
    b.unit = unit;
    std::vector<std::uint32_t> t;
    std::uint8_t level[4] = {0, 0, 0, 0};
    int levels = 0;
    for (int s = 0; s < signs; ++s) {
        unsigned bits = static_cast<unsigned>(s), x = bits;
        if (!plain_sign) {
            x ^= x >> 4;
            x ^= x >> 2;
            x ^= x >> 1;
            bits |= (x & 1u) << 7;
        }
        std::uint32_t select = 0, mask[2] = {0, 0};
        for (int j = 0; j < 8; ++j) {
            if ((bits >> j) & 1u) {
                select |= 4u << (4 * j);
                mask[j >> 2] |= 0xFFu << (8 * (j & 3));
            }
        }
        if (iq2) t.push_back(select);
        else t.insert(t.end(), {mask[0], mask[1]});
    }
    for (int c = 0; c < codes; ++c) {
        std::uint32_t entry = 0;
        for (int j = 0; j < weights; ++j) {
            const std::uint8_t m = mag[c * weights + j];
            if (m < 1 || m > 63) return cudaErrorInvalidValue;
            if (iq3) {
                entry |= static_cast<std::uint32_t>(m) << (8 * j);
                continue;
            }
            int i = 0;
            while (i < levels && level[i] != m) ++i;
            if (i == 4) return cudaErrorInvalidValue;
            if (i == levels) level[levels++] = m;
            entry |= static_cast<std::uint32_t>(i) << (4 * j);
        }
        t.push_back(entry);
    }
    for (int i = 0; i < 4; ++i) {
        b.level[0] |= static_cast<std::uint32_t>(level[i]) << (8 * i);
        b.level[1] |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(-level[i])) << (8 * i);
    }
    cudaError_t e = cudaMalloc(&b.table, t.size() * 4);
    if (e != cudaSuccess) return e;
    e = cudaMemcpy(b.table, t.data(), t.size() * 4, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        cudaFree(b.table);
        return e;
    }
    *out = b;
    return cudaSuccess;
}

// IQ4_XS: the signed level of each nibble, within [-127, 127].
inline cudaError_t register_levels(const std::int8_t level[16], Book* out) {
    Book b;
    b.format = Format::kIQ4_XS;
    for (int i = 0; i < 16; ++i) {
        if (level[i] == -128) return cudaErrorInvalidValue;
        b.level[i >> 2] |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(level[i])) << (8 * (i & 3));
    }
    *out = b;
    return cudaSuccess;
}

inline cudaError_t release_book(Book* b) {
    const cudaError_t e = b->table ? cudaFree(b->table) : cudaSuccess;
    b->table = nullptr;
    return e;
}

// ============================================================================
// Decoding: 32 weights ("group" q = 0..7 of a block) from raw bytes in shared memory to signed bytes
// ============================================================================
namespace detail {

struct Decoded {
    std::uint32_t w[8];  // weights 4i .. 4i+3 in word i
    int k0, k1;          // integer scales of weights 0-15 and 16-31; formats with one scale per 32 weights use k0 only
};

template <typename T>
__device__ __forceinline__ T at(const std::uint8_t* base, int offset) { return *reinterpret_cast<const T*>(base + offset); }

// n words that start 2 bytes after the 4-byte boundary (blk & 2 = 0) or on the next one (blk & 2 = 2), from n + 1 aligned loads.
struct Words {
    const std::uint8_t* mem;
    int blk, odd;
    __device__ __forceinline__ Words(const std::uint8_t* m, int b) : mem(m), blk(b), odd(b & 2) {}
    __device__ __forceinline__ std::uint32_t one(int field) const {  // field: offset in the block, = 2 mod 4
        const int a = blk - odd + field - 2;
        return __funnelshift_rc(at<std::uint32_t>(mem, a), at<std::uint32_t>(mem, a + 4), 16 + 8 * odd);
    }
    __device__ __forceinline__ void two(int field, std::uint32_t& x, std::uint32_t& y) const {
        const int a = blk - odd + field - 2;
        const std::uint32_t mid = at<std::uint32_t>(mem, a + 4);
        x = __funnelshift_rc(at<std::uint32_t>(mem, a), mid, 16 + 8 * odd);
        y = __funnelshift_rc(mid, at<std::uint32_t>(mem, a + 8), 16 + 8 * odd);
    }
};

// 8 weights from a selector word: bits 0-1 of each nibble pick the magnitude, bit 2 the sign.
__device__ __forceinline__ void pick8(std::uint32_t* w, std::uint32_t select, const std::uint32_t* level) {
    w[0] = __byte_perm(level[0], level[1], select);
    w[1] = __byte_perm(level[0], level[1], select >> 16);
}
// Four magnitudes m in 1..63 with a byte mask of the negative ones: 0x01010100 - m holds the four negated bytes, without borrow.
__device__ __forceinline__ std::uint32_t negate4(std::uint32_t m, std::uint32_t mask) { return (m & ~mask) | ((0x01010100u - m) & mask); }

struct IQ2_XXS {
    static constexpr int kBytes = 66, kTable = 4 * (128 + 256);
    static constexpr bool kTwoScales = false;
    static __device__ __forceinline__ Decoded decode(const std::uint8_t* mem, int blk, int q, const std::uint32_t* level) {
        const std::uint32_t* tab = reinterpret_cast<const std::uint32_t*>(mem);
        std::uint32_t code, sign;
        Words(mem, blk).two(2 + 8 * q, code, sign);
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) pick8(d.w + 2 * c, tab[128 + ((code >> (8 * c)) & 255u)] ^ tab[(sign >> (7 * c)) & 127u], level);
        d.k0 = d.k1 = static_cast<int>(2 * (sign >> 28) + 1);
        return d;
    }
};

struct IQ2_XS {
    static constexpr int kBytes = 74, kTable = 4 * (128 + 512);
    static constexpr bool kTwoScales = true;
    static __device__ __forceinline__ Decoded decode(const std::uint8_t* mem, int blk, int q, const std::uint32_t* level) {
        const std::uint32_t* tab = reinterpret_cast<const std::uint32_t*>(mem);
        std::uint32_t v[2];
        Words(mem, blk).two(2 + 8 * q, v[0], v[1]);
        const std::uint32_t s = at<std::uint8_t>(mem, blk + 66 + q);
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t x = v[c >> 1] >> (16 * (c & 1));
            pick8(d.w + 2 * c, tab[128 + (x & 511u)] ^ tab[(x >> 9) & 127u], level);
        }
        d.k0 = static_cast<int>(2 * (s & 15u) + 1);
        d.k1 = static_cast<int>(2 * (s >> 4) + 1);
        return d;
    }
};

struct IQ2_S {
    static constexpr int kBytes = 82, kTable = 4 * (256 + 1024);
    static constexpr bool kTwoScales = true;
    static __device__ __forceinline__ Decoded decode(const std::uint8_t* mem, int blk, int q, const std::uint32_t* level) {
        const std::uint32_t* tab = reinterpret_cast<const std::uint32_t*>(mem);
        const Words r(mem, blk);
        const std::uint32_t code = r.one(2 + 4 * q), sign = r.one(34 + 4 * q);
        const std::uint32_t high = at<std::uint8_t>(mem, blk + 66 + q), s = at<std::uint8_t>(mem, blk + 74 + q);
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t x = ((code >> (8 * c)) & 255u) | ((high << (8 - 2 * c)) & 0x300u);
            pick8(d.w + 2 * c, tab[256 + x] ^ tab[(sign >> (8 * c)) & 255u], level);
        }
        d.k0 = static_cast<int>(2 * (s & 15u) + 1);
        d.k1 = static_cast<int>(2 * (s >> 4) + 1);
        return d;
    }
};

struct IQ3_XXS {
    static constexpr int kBytes = 98, kTable = 4 * (2 * 128 + 256);
    static constexpr bool kTwoScales = false;
    static __device__ __forceinline__ Decoded decode(const std::uint8_t* mem, int blk, int q, const std::uint32_t*) {
        const std::uint32_t* tab = reinterpret_cast<const std::uint32_t*>(mem);
        const Words r(mem, blk);
        std::uint32_t code[2];
        r.two(2 + 8 * q, code[0], code[1]);
        const std::uint32_t sign = r.one(66 + 4 * q);
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 mask = reinterpret_cast<const uint2*>(tab)[(sign >> (7 * c)) & 127u];
            const std::uint32_t x = code[c >> 1] >> (16 * (c & 1));
            d.w[2 * c] = negate4(tab[256 + (x & 255u)], mask.x);
            d.w[2 * c + 1] = negate4(tab[256 + ((x >> 8) & 255u)], mask.y);
        }
        d.k0 = d.k1 = static_cast<int>(2 * (sign >> 28) + 1);
        return d;
    }
};

struct IQ3_S {
    static constexpr int kBytes = 110, kTable = 4 * (2 * 256 + 512);
    static constexpr bool kTwoScales = false;
    static __device__ __forceinline__ Decoded decode(const std::uint8_t* mem, int blk, int q, const std::uint32_t*) {
        const std::uint32_t* tab = reinterpret_cast<const std::uint32_t*>(mem);
        const Words r(mem, blk);
        std::uint32_t code[2];
        r.two(2 + 8 * q, code[0], code[1]);
        const std::uint32_t sign = r.one(74 + 4 * q), high = at<std::uint8_t>(mem, blk + 66 + q);
        const std::uint32_t s = at<std::uint8_t>(mem, blk + 106 + (q >> 1)) >> (4 * (q & 1));
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 mask = reinterpret_cast<const uint2*>(tab)[(sign >> (8 * c)) & 255u];
            const std::uint32_t x = code[c >> 1] >> (16 * (c & 1));
            d.w[2 * c] = negate4(tab[512 + ((x & 255u) | ((high << (8 - 2 * c)) & 256u))], mask.x);
            d.w[2 * c + 1] = negate4(tab[512 + (((x >> 8) & 255u) | ((high << (7 - 2 * c)) & 256u))], mask.y);
        }
        d.k0 = d.k1 = static_cast<int>(2 * (s & 15u) + 1);
        return d;
    }
};

// PRMT with the full selector: bit 3 of a selector nibble repeats the sign bit of the chosen byte. __byte_perm() ignores that bit.
__device__ __forceinline__ std::uint32_t prmt(std::uint32_t a, std::uint32_t b, std::uint32_t select) {
    std::uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(select));
    return r;
}

struct IQ4_XS {
    static constexpr int kBytes = 136, kTable = 0;
    static constexpr bool kTwoScales = false;
    static __device__ __forceinline__ Decoded decode(const std::uint8_t* mem, int blk, int q, const std::uint32_t* level) {
        const uint2 a = at<uint2>(mem, blk + 8 + 16 * q), b = at<uint2>(mem, blk + 16 + 16 * q);
        const std::uint32_t raw[4] = {a.x, a.y, b.x, b.y};
        const std::uint32_t high = at<std::uint16_t>(mem, blk + 2) >> (2 * q), low = at<std::uint8_t>(mem, blk + 4 + (q >> 1)) >> (4 * (q & 1));
        Decoded d;
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // byte j: weight j in the low nibble, weight j + 16 in the high one
            const std::uint32_t v = raw[i], s = v & 0x77777777u, up = v << 4;
            std::uint32_t p[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const std::uint32_t mask = prmt(up, v, h ? 0xFBEAu : 0xD9C8u);  // 0xFF where bit 3 of the nibble is set
                p[h] = (__byte_perm(level[0], level[1], s >> (16 * h)) & ~mask) | (__byte_perm(level[2], level[3], s >> (16 * h)) & mask);
            }
            d.w[i] = __byte_perm(p[0], p[1], 0x6420);
            d.w[i + 4] = __byte_perm(p[0], p[1], 0x7531);
        }
        d.k0 = d.k1 = static_cast<int>((low & 15u) | ((high & 3u) << 4)) - 32;
        return d;
    }
};

// ============================================================================
// Small device helpers
// ============================================================================
// No cache policy: with nvcc 12.8.93 every cp.async that carries .L2::cache_hint stops with "illegal instruction" on these cards.
__device__ __forceinline__ void copy16(std::uint8_t* smem, const std::uint8_t* global) {
    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                 :: "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(smem))), "l"(global) : "memory");
}
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void copy_wait(int pending) {  // until at most `pending` of the committed groups are in flight
    if (pending >= 3) asm volatile("cp.async.wait_group 3;" ::: "memory");
    else if (pending == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if (pending == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ void mma_s8s8(int c[4], const std::uint32_t a[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(0));
}
__device__ __forceinline__ void mma_u8s8(int c[4], const std::uint32_t a[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(0));
}

// x / d for x >= 0 and x * d < 2^32 with inv = divider(d) from the host. An integer division would compile to F2I.
__device__ __forceinline__ int div_by(int x, std::uint32_t inv) { return inv ? static_cast<int>(__umulhi(static_cast<std::uint32_t>(x), inv)) : x; }
// The same for every x >= 0: the product is at most one too large.
__device__ __forceinline__ int div_any(int x, std::uint32_t inv, int d) {
    const int quotient = div_by(x, inv);
    return quotient - (static_cast<std::uint32_t>(quotient) * static_cast<std::uint32_t>(d) > static_cast<std::uint32_t>(x) ? 1 : 0);
}
inline std::uint32_t divider(int d) { return d == 1 ? 0u : static_cast<std::uint32_t>((0x100000000ull + static_cast<std::uint32_t>(d) - 1) / static_cast<std::uint32_t>(d)); }

// ============================================================================
// Kernels
// ============================================================================
struct Params {
    const std::uint8_t* const* ptr;
    const std::int32_t* ids;
    const std::uint8_t* dense;
    const void* x;
    const Q81Meta* meta;
    const float* gate;
    float* y;
    const std::uint32_t* table;
    std::uint32_t level[4];
    float unit;
    int M, N, K, nb, experts;
    int slot_rows;                   // activation rows per expert slot in x, gate and y; more than M if a launch was split
    int m_shift;                     // block sums are stored with a pitch of 1 << m_shift >= M
    int parts, row_unit, lo, rem;    // rows are cut into `parts` ranges of lo or lo + 1 units of row_unit rows
    int step_e, step_part;           // separate results: distance between two items of a CTA
    int step_r, step_b;              // rows and blocks between two passes of a warp
    std::uint32_t inv_parts, inv_nb;
    int depth, stage_bytes, sums;    // raw buffers, bytes of one, floats in one set of block sums
    int row_pitch;                   // rows per block in the block sums
    int off_list, off_sums, off_tile, off_x, off_stage;
    std::uint32_t inv_ctas, inv_n, inv_rows[2];  // row streams: divisions by the grid, N, and lo or lo + 1 rows
    int piece, run_bytes, ring_bytes;  // row streams: steps in one slot of a warp's ring, bytes that eight lanes copy there, bytes of a slot
    bool shared_x, sum, list_ready;
    std::uint8_t trigger;
};

constexpr int kSector = 32;  // row streams: copies start at a sector of the L2

// The only place where these kernels wait. A trigger before it is opt-in (Trigger::kStart). Only the last warp triggers: a fence makes its warp
// wait for all of its loads under way, and one trigger per block is enough. The last warp therefore takes no part in copy_table().
__device__ __forceinline__ void wait_for_input(const Params& p) {
    if (p.trigger == 0 && threadIdx.x + 32 >= blockDim.x) pdl_wait_fence_trigger();
    else pdl_wait();
}
struct Item {
    int e, part;  // position in the list of live experts, row range
};

constexpr int kTileBytes = 4 * 8 * 32 + 4 * 8 * 8;  // per warp: decoded bytes [q][row][8 words], scales [q][row][2]

// Activations of one launch as three signed or unsigned byte planes in shared memory (FP32), or read from global memory (Q8_1).
template <class Act> struct Input;

template <> struct Input<ActQ81> {
    static constexpr bool kStaged = false;
    const std::int8_t* q;
    const Q81Meta* meta;

    // scale * (k0 * sum over weights 0-15 + k1 * sum over weights 16-31) for the 32 weights at element k of activation row `row`
    template <class F>
    __device__ __forceinline__ float dot(const Decoded& d, int row, int K, int k) const {
        const std::int8_t* p = q + static_cast<std::size_t>(row) * K + k;
        const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 16);
        const float s = meta[static_cast<std::size_t>(row) * (K >> 5) + (k >> 5)].scale;
        const int i0 = dp4a_ss(d.w[3], a.w, dp4a_ss(d.w[2], a.z, dp4a_ss(d.w[1], a.y, dp4a_ss(d.w[0], a.x, 0))));
        const int i1 = dp4a_ss(d.w[7], b.w, dp4a_ss(d.w[6], b.z, dp4a_ss(d.w[5], b.y, dp4a_ss(d.w[4], b.x, F::kTwoScales ? 0 : i0))));
        const int v = F::kTwoScales ? d.k0 * i0 + d.k1 * i1 : d.k0 * i1;
        return __fmul_rn(s, static_cast<float>(v));
    }

    // One tensor-core step for 32 weights of 8 rows: v[0], v[1] = the same value for rows 2t and 2t + 1. Lane = 4 * activation row + t.
    template <class F>
    __device__ __forceinline__ void mma(float v[2], uint2 w, const int4& k, bool live, int row, int K, int col, int t) const {
        uint2 x = make_uint2(0, 0);
        float s = 0.0f;
        if (live) {
            x = *reinterpret_cast<const uint2*>(q + static_cast<std::size_t>(row) * K + col + 8 * t);
            s = meta[static_cast<std::size_t>(row) * (K >> 5) + (col >> 5)].scale;
        }
        int c[4];
        if (F::kTwoScales) {  // rows 0-7 of the operand hold the first 16 columns, rows 8-15 the other 16
            const std::uint32_t a[4] = {t < 2 ? x.x : 0u, t < 2 ? 0u : x.x, t < 2 ? x.y : 0u, t < 2 ? 0u : x.y};
            mma_s8s8(c, a, w);
            v[0] = __fmul_rn(s, static_cast<float>(k.x * c[0] + k.y * c[2]));
            v[1] = __fmul_rn(s, static_cast<float>(k.z * c[1] + k.w * c[3]));
        } else {
            const std::uint32_t a[4] = {x.x, 0u, x.y, 0u};
            mma_s8s8(c, a, w);
            v[0] = __fmul_rn(s, static_cast<float>(k.x * c[0]));
            v[1] = __fmul_rn(s, static_cast<float>(k.z * c[1]));
        }
    }
};

template <> struct Input<ActF32> {
    static constexpr bool kStaged = true;
    const std::uint8_t* mem;  // planes [3][M][K]: high (signed), middle, low byte; then scales [M][K / 32]
    int plane, scales;

    static __device__ __forceinline__ float value(float s, int high, int low) { return __fmul_rn(s, __fmaf_rn(static_cast<float>(high), 256.0f, static_cast<float>(low))); }

    template <class F>
    __device__ __forceinline__ float dot(const Decoded& d, int m, int K, int k) const {
        const int at0 = m * K + k;
        int s0[3], s1[3];
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            s0[p] = s1[p] = 0;
#pragma unroll
            for (int h = 0; h < 4; ++h) {  // two words per load: four would need more registers than there are
                const uint2 x = at<uint2>(mem, p * plane + at0 + 8 * h);
                int& acc = F::kTwoScales && h >= 2 ? s1[p] : s0[p];
                acc = p == 0 ? dp4a_ss(x.x, d.w[2 * h], acc) : dp4a_us(x.x, d.w[2 * h], acc);
                acc = p == 0 ? dp4a_ss(x.y, d.w[2 * h + 1], acc) : dp4a_us(x.y, d.w[2 * h + 1], acc);
            }
        }
        int high = d.k0 * (s0[0] * 256 + s0[1]), low = d.k0 * s0[2];
        if (F::kTwoScales) {
            high += d.k1 * (s1[0] * 256 + s1[1]);
            low += d.k1 * s1[2];
        }
        return value(at<float>(mem, scales + 4 * (at0 >> 5)), high, low);
    }

    template <class F>
    __device__ __forceinline__ void mma(float v[2], uint2 w, const int4& k, bool live, int m, int K, int col, int t) const {
        uint2 x[3] = {make_uint2(0, 0), make_uint2(0, 0), make_uint2(0, 0)};
        float s = 0.0f;
        if (live) {
            const int at0 = m * K + col;
#pragma unroll
            for (int p = 0; p < 3; ++p) x[p] = at<uint2>(mem, p * plane + at0 + 8 * t);
            s = at<float>(mem, scales + 4 * (at0 >> 5));
        }
        int c[4], high[2], low[2];
        if (F::kTwoScales) {
            int part[3][2];
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                const std::uint32_t a[4] = {t < 2 ? x[p].x : 0u, t < 2 ? 0u : x[p].x, t < 2 ? x[p].y : 0u, t < 2 ? 0u : x[p].y};
                if (p == 0) mma_s8s8(c, a, w);
                else mma_u8s8(c, a, w);
                part[p][0] = k.x * c[0] + k.y * c[2];
                part[p][1] = k.z * c[1] + k.w * c[3];
            }
            for (int j = 0; j < 2; ++j) {
                high[j] = part[0][j] * 256 + part[1][j];
                low[j] = part[2][j];
            }
        } else {
            const std::uint32_t a[4] = {x[0].x, 0u, x[0].y, 0u}, b[4] = {x[1].x, x[2].x, x[1].y, x[2].y};
            int h[4];
            mma_s8s8(h, a, w);
            mma_u8s8(c, b, w);
            high[0] = k.x * (h[0] * 256 + c[0]);
            high[1] = k.z * (h[1] * 256 + c[1]);
            low[0] = k.x * c[2];
            low[1] = k.z * c[3];
        }
        v[0] = value(s, high[0], low[0]);
        v[1] = value(s, high[1], low[1]);
    }

    // Fixed point for `rows` activation rows: i = round(x * 2^k) with |i| <= 2^21, one k per 32 elements. Eight lanes share a block.
    __device__ __forceinline__ void stage(std::uint8_t* out, const float* x, int count) const {
        const int lane8 = threadIdx.x & 7;
#pragma unroll 1
        for (int first = (threadIdx.x >> 5) * 4; first < count >> 5; first += blockDim.x >> 3) {  // per warp: every lane takes part in the shuffles
            const int b = first + ((threadIdx.x & 31) >> 3);
            const bool live = b < count >> 5;
            const float4 v = live ? *reinterpret_cast<const float4*>(x + 32 * b + 4 * lane8) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float top = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
            top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
            top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 4));
            const std::uint32_t e = max(__float_as_uint(top) >> 23, 21u);
            const float mul = __uint_as_float((274u - e) << 23);
            const std::uint32_t i0 = __float_as_uint(__fmaf_rn(v.x, mul, kRoundBias)), i1 = __float_as_uint(__fmaf_rn(v.y, mul, kRoundBias));
            const std::uint32_t i2 = __float_as_uint(__fmaf_rn(v.z, mul, kRoundBias)), i3 = __float_as_uint(__fmaf_rn(v.w, mul, kRoundBias));
            const std::uint32_t p = __byte_perm(i0, i1, 0x5140), q = __byte_perm(i2, i3, 0x5140);
            std::uint32_t high = __byte_perm(__byte_perm(i0, i1, 0x0062), __byte_perm(i2, i3, 0x6200), 0x7610);  // 0x40 + signed byte
            high = ((high | 0x80808080u) - 0x40404040u) ^ 0x80808080u;
            if (!live) continue;
            const int o = 32 * b + 4 * lane8;
            *reinterpret_cast<std::uint32_t*>(out + o) = high;
            *reinterpret_cast<std::uint32_t*>(out + plane + o) = __byte_perm(p, q, 0x7632);
            *reinterpret_cast<std::uint32_t*>(out + 2 * plane + o) = __byte_perm(p, q, 0x5410);
            if (lane8 == 0) *reinterpret_cast<float*>(out + scales + 4 * b) = __uint_as_float(e == 255u ? 0x7FC00000u : (e - 20u) << 23);
        }
    }
};

// The codebook never changes, so its copy starts before the wait for the input. It is the first group of copies of every thread: it has arrived
// when no more groups are pending than were committed after it, and a barrier has passed.
template <class F>
__device__ __forceinline__ void copy_table(std::uint8_t* s_mem, const std::uint32_t* table) {
    const int threads = blockDim.x > 32 ? blockDim.x - 32 : 32;  // not the last warp, see wait_for_input()
#pragma unroll 1  // unrolling a loop with a runtime stride makes the compiler divide, and that is an F2I
    for (int i = static_cast<int>(threadIdx.x) < threads ? 16 * threadIdx.x : F::kTable; i < F::kTable; i += 16 * threads) copy16(s_mem + i, reinterpret_cast<const std::uint8_t*>(table) + i);
    copy_commit();
}

template <class F, class Act, bool kMma>
__global__ void iq_gemv(const Params p) {
    extern __shared__ __align__(16) std::uint8_t s_mem[];
    if (p.trigger == 1) pdl_trigger();
    copy_table<F>(s_mem, p.table);
    const int tid = threadIdx.x, threads = blockDim.x, lane = tid & 31, warp = tid >> 5, warps = threads >> 5;
    const int cta = blockIdx.x, ctas = gridDim.x, M = p.M, K = p.K, nb = p.nb;
    const int row_bytes = nb * F::kBytes;

    // The live experts: count, then slot numbers, then pointers.
    int experts = 1;
    bool waited = false;
    int* s_slot = reinterpret_cast<int*>(s_mem + p.off_list) + 4;
    const std::uint8_t** s_ptr = reinterpret_cast<const std::uint8_t**>(s_slot + ((p.experts + 3) & ~3));
    if (!p.dense) {
        if (!p.list_ready) {
            wait_for_input(p);
            waited = true;
        }
        if (warp == 0) {
            int n = 0;
            for (int e = lane; e - lane < p.experts; e += 32) {
                const int id = e >= p.experts ? -1 : p.ids ? p.ids[e] : e;
                const unsigned live = __ballot_sync(0xFFFFFFFFu, id >= 0);
                if (id >= 0) {
                    const int to = n + __popc(live & ((1u << lane) - 1u));
                    s_slot[to] = e;
                    s_ptr[to] = p.ptr[id];
                }
                n += __popc(live);
            }
            if (lane == 0) s_slot[-4] = n;
        }
        __syncthreads();
        experts = s_slot[-4];
    }

    auto first_row = [&](int part) { return p.row_unit * (part * p.lo + min(part, p.rem)); };
    auto row_count = [&](int part) { return min(p.row_unit * (p.lo + (part < p.rem ? 1 : 0)), p.N - first_row(part)); };
    auto advance = [&](Item& i) {
        if (p.sum) {
            if (++i.e == experts) {
                i.e = 0;
                i.part += ctas;
            }
        } else {
            i.e += p.step_e;
            i.part += p.step_part;
            if (i.part >= p.parts) {
                i.part -= p.parts;
                ++i.e;
            }
        }
    };
    auto exists = [&](const Item& i) { return i.e < experts && i.part < p.parts; };
    auto slot_of = [&](const Item& i) { return p.dense ? 0 : s_slot[i.e]; };

    // Raw blocks: 16-byte pieces that cover the rows of an item, with the same offset from a 16-byte boundary as in global memory.
    auto fetch = [&](const Item& i, int stage) {
        if (exists(i)) {
            const std::uint8_t* w = p.dense ? p.dense : s_ptr[i.e];
            const std::size_t start = static_cast<std::size_t>(first_row(i.part)) * row_bytes;
            const int bytes = static_cast<int>(start & 15u) + row_count(i.part) * row_bytes;
            w += start & ~static_cast<std::size_t>(15u);
#pragma unroll 1
            for (int o = 16 * tid; o < bytes; o += 16 * threads) copy16(s_mem + p.off_stage + stage * p.stage_bytes + o, w + o);
        }
        copy_commit();
    };
    auto stage_start = [&](const Item& i, int stage) {
        return p.off_stage + stage * p.stage_bytes + static_cast<int>((static_cast<std::uint32_t>(first_row(i.part)) * static_cast<std::uint32_t>(row_bytes)) & 15u);
    };

    // Sums over one block of 256 weights: [set][block][row][m].
    float* s_sums = reinterpret_cast<float*>(s_mem + p.off_sums);
    auto sum_at = [&](int set, int b, int r, int m) -> float& { return s_sums[set * p.sums + (((b * p.row_pitch + r) << p.m_shift) | m)]; };

    Input<Act> in;
    if constexpr (Input<Act>::kStaged) {
        in.mem = s_mem + p.off_x;
        in.plane = M * K;
        in.scales = 3 * M * K;
    } else {
        in.q = static_cast<const std::int8_t*>(p.x);
        in.meta = p.meta;
    }

    // ---- multiply one item ----
    const int dot_blk = 4 * warp + (lane >> 3), dot_r = div_by(dot_blk, p.inv_nb), dot_b = dot_blk - dot_r * nb;
    const int mma_tile = div_by(warp, p.inv_nb), mma_b = warp - mma_tile * nb;
    std::uint32_t level[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) level[i] = p.level[i];

    auto multiply = [&](const Item& item, int stage, int set) {
        const int rows = row_count(item.part), base = stage_start(item, stage);
        const int xrow = Input<Act>::kStaged || p.shared_x ? 0 : slot_of(item) * p.slot_rows;
        if constexpr (!kMma) {
            const int q = lane & 7, blocks = rows * nb;
            int blk = dot_blk, r = dot_r, b = dot_b;
#pragma unroll 1
            for (int first = 4 * warp; first < blocks; first += 4 * warps) {
                const bool live = blk < blocks;
                Decoded d;
                float scale = 0.0f;
                if (live) {
                    d = F::decode(s_mem, base + blk * F::kBytes, q, level);
                    if (q == 0) scale = __fmul_rn(__half2float(at<__half>(s_mem, base + blk * F::kBytes)), p.unit);
                }
#pragma unroll 1
                for (int m = 0; m < M; ++m) {
                    float t = live ? in.template dot<F>(d, xrow + m, K, 256 * b + 32 * q) : 0.0f;
                    t = __fadd_rn(t, __shfl_xor_sync(0xFFFFFFFFu, t, 1));
                    t = __fadd_rn(t, __shfl_xor_sync(0xFFFFFFFFu, t, 2));
                    t = __fadd_rn(t, __shfl_xor_sync(0xFFFFFFFFu, t, 4));
                    if (live && q == 0) sum_at(set, b, r, m) = __fmul_rn(t, scale);
                }
                blk += 4 * warps;
                r += p.step_r;
                b += p.step_b;
                if (b >= nb) {
                    b -= nb;
                    ++r;
                }
            }
        } else {
            const int m = lane >> 2, t = lane & 3;
            const int tile = p.off_tile + warp * kTileBytes, tile_k = tile + 4 * 8 * 32;
            int r0 = 8 * mma_tile, b = mma_b;
            while (r0 < rows) {
                const int blk = base + (r0 * nb + b) * F::kBytes, mine = r0 + (lane & 7), pair = r0 + 2 * t;
                float total[2] = {0.0f, 0.0f};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    if (mine < rows) {  // decode: lane = row + 8 * group
                        const Decoded d = F::decode(s_mem, blk + (lane & 7) * row_bytes, 4 * half + (lane >> 3), level);
                        uint4* to = reinterpret_cast<uint4*>(s_mem + tile + 32 * lane);
                        to[0] = make_uint4(d.w[0], d.w[1], d.w[2], d.w[3]);
                        to[1] = make_uint4(d.w[4], d.w[5], d.w[6], d.w[7]);
                        *reinterpret_cast<int2*>(s_mem + tile_k + 8 * lane) = make_int2(d.k0, d.k1);
                    }
                    __syncwarp();
                    float v[4][2];
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const uint2 w = at<uint2>(s_mem, tile + 256 * h + 8 * lane);
                        const int4 k = at<int4>(s_mem, tile_k + 64 * h + 16 * t);
                        in.template mma<F>(v[h], w, k, m < M, xrow + m, K, 256 * b + 128 * half + 32 * h, t);
                        if (h == 1 || h == 3) {
#pragma unroll
                            for (int j = 0; j < 2; ++j) v[h - 1][j] = __fadd_rn(v[h - 1][j], v[h][j]);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 2; ++j) total[j] = half == 0 ? __fadd_rn(v[0][j], v[2][j]) : __fadd_rn(total[j], __fadd_rn(v[0][j], v[2][j]));
                    __syncwarp();
                }
                if (m < M) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        if (pair + j < rows)
                            sum_at(set, b, pair + j, m) = __fmul_rn(total[j], __fmul_rn(__half2float(at<__half>(s_mem, blk + (2 * t + j) * row_bytes)), p.unit));
                    }
                }
                r0 += p.step_r;
                b += p.step_b;
                if (b >= nb) {
                    b -= nb;
                    r0 += 8;
                }
            }
        }
    };

    // ---- add the block sums of an item in block order, and the experts in list order ----
    const int out_r = tid >> p.m_shift, out_m = tid & ((1 << p.m_shift) - 1);
    float acc = 0.0f;
    auto finish = [&](const Item& item, int set) {
        if (out_m >= M || out_r >= row_count(item.part)) return;
        float v = 0.0f;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) v = __fadd_rn(v, sum_at(set, b, out_r, out_m));
        const int slot = slot_of(item), row = first_row(item.part) + out_r;
        if (!p.sum) {
            p.y[static_cast<std::size_t>(slot * p.slot_rows + out_m) * p.N + row] = v;
            return;
        }
        acc = __fmaf_rn(p.gate ? p.gate[slot * p.slot_rows + out_m] : 1.0f, v, item.e == 0 ? 0.0f : acc);
        if (item.e == experts - 1) p.y[static_cast<std::size_t>(out_m) * p.N + row] = acc;
    };

    // ---- pipeline: item i is multiplied while items i + 1 .. i + depth - 1 are being copied ----
    Item next{0, cta};
    if (!p.sum) {
        next.e = div_by(cta, p.inv_parts);
        next.part = cta - next.e * p.parts;
    }
    Item run = next, prev = next;
    for (int s = 0; s < p.depth; ++s) {
        fetch(next, s);
        advance(next);
    }
    int stage = 0, prev_stage = 0, set = 0;
    bool started = false, x_staged = false;
    while (true) {
        const bool more = exists(run);
        if (more) copy_wait(started ? p.depth - 2 : p.depth - 1);
        __syncthreads();
        if (started) {
            if (more) fetch(next, prev_stage);
            advance(next);
            finish(prev, set ^ 1);
        }
        if (!more) break;
        if (!waited) {
            wait_for_input(p);
            waited = true;
        }
        if constexpr (Input<Act>::kStaged) {
            if (!x_staged || !p.shared_x) {
                in.stage(s_mem + p.off_x, static_cast<const float*>(p.x) + static_cast<std::size_t>(p.shared_x ? 0 : slot_of(run) * p.slot_rows) * K, M * K);
                x_staged = true;
                __syncthreads();
            }
        }
        multiply(run, stage, set);
        prev = run;
        prev_stage = stage;
        started = true;
        advance(run);
        stage = stage + 1 == p.depth ? 0 : stage + 1;
        set ^= 1;
    }
    if (!waited) wait_for_input(p);
    if (p.sum && experts == 0 && out_m < M) {  // every slot is empty: the sum is zero
#pragma unroll 1
        for (int part = cta; part < p.parts; part += ctas) {
            if (out_r < row_count(part)) p.y[static_cast<std::size_t>(out_m) * p.N + first_row(part) + out_r] = 0.0f;
        }
    }
}

// Sums v[0 .. R-1] over eight neighbouring lanes by exchanging halves: R = 8 costs 7 shuffles instead of 24. Afterwards every lane holds the
// total of column column_of<R>(q) in v[0]. The tree is the same for every R, so the bits are too.
template <int R> __device__ __forceinline__ int column_of(int q) { return R == 1 ? 0 : R == 4 ? ((q & 1) << 1) | ((q >> 1) & 1) : ((q & 1) << 2) | (q & 2) | ((q >> 2) & 1); }
template <int R>
__device__ __forceinline__ void add_lanes(float* v, int q) {
    int o = 1;
#pragma unroll
    for (int half = R / 2; half > 0; half >>= 1) {
        const bool up = (q & o) != 0;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float keep = up ? v[half + i] : v[i], give = up ? v[i] : v[half + i];
            v[i] = __fadd_rn(keep, __shfl_xor_sync(0xFFFFFFFFu, give, o));
        }
        o <<= 1;
    }
#pragma unroll
    for (int p = R; p < 8; p <<= 1) v[0] = __fadd_rn(v[0], __shfl_xor_sync(0xFFFFFFFFu, v[0], p));
}

// The live experts, and the tasks of this CTA. A task is one row of one expert. Sum: the CTA's rows for every expert. Separate results: a share
// of all rows of all live experts. These numbers are needed once per task: they stay in shared memory.
struct Head {
    int experts, first, units, count;  // live experts, first unit or task, units per expert (sum), tasks
};
struct Task {
    int e, unit;
    bool live;
};
__device__ __forceinline__ Head head_of(const Params& p, int experts) {
    Head h;
    const int cta = blockIdx.x;
    h.experts = experts;
    if (p.sum) {
        h.first = cta * p.lo + min(cta, p.rem);
        h.units = p.lo + (cta < p.rem ? 1 : 0);
        h.count = h.units * experts;
    } else {
        const int ctas = gridDim.x, all = p.N * experts, lo = div_any(all, p.inv_ctas, ctas), rem = all - lo * ctas;
        h.first = cta * lo + min(cta, rem);
        h.units = 0;
        h.count = lo + (cta < rem ? 1 : 0);
    }
    return h;
}
// Returns true if it has waited for the input. s_head is complete with `share`; otherwise it holds the number of experts, unless p.dense.
__device__ __forceinline__ bool prepare_tasks(const Params& p, Head* s_head, int* s_slot, const std::uint8_t** s_ptr, bool share) {
    const int lane = threadIdx.x & 31;
    const bool wait = !p.dense && !p.list_ready;
    if (wait) wait_for_input(p);
    if (threadIdx.x < 32) {
        int n = p.dense ? 1 : 0;
        if (!p.dense) {
            for (int e = lane; e - lane < p.experts; e += 32) {
                const int id = e >= p.experts ? -1 : p.ids ? p.ids[e] : e;
                const unsigned live = __ballot_sync(0xFFFFFFFFu, id >= 0);
                if (id >= 0) {
                    const int to = n + __popc(live & ((1u << lane) - 1u));
                    s_slot[to] = e;
                    s_ptr[to] = p.ptr[id];
                }
                n += __popc(live);
            }
        }
        if (lane == 0 && share) *s_head = head_of(p, n);
        else if (lane == 0) s_head->experts = n;
    }
    if (share || !p.dense) __syncthreads();
    return wait;
}
__device__ __forceinline__ Task find_task(const Params& p, const Head* s_head, int i) {
    Task t;
    t.live = i < s_head->count;
    if (p.sum) {
        t.e = div_by(i, p.inv_rows[static_cast<int>(blockIdx.x) < p.rem ? 1 : 0]);
        t.unit = s_head->first + i - t.e * s_head->units;
    } else {
        t.e = p.dense ? 0 : div_any(s_head->first + i, p.inv_n, p.N);
        t.unit = s_head->first + i - t.e * p.N;
    }
    return t;
}

// ---- kRows and kWide: every warp works on its own, there is no barrier between rows ----
// A CTA's rows are numbered as tasks. kRows: eight lanes own a row and walk along its blocks, so a warp works on four rows and no lane idles
// whatever K is. kWide: a warp owns one row and decodes four neighbouring blocks at once, which finishes sooner if there are few rows per SM.
// A block is decoded once and multiplied with all M activation rows (M <= R; R = 1, 4 or 8). Each warp has a ring of `depth` slots that
// cp.async fills ahead of use; a slot holds `piece` steps of the warp. Tasks go to the warps in turn, and the time is that of the warp with the
// most tasks: the number of warps should make a CTA's rows an (almost) whole number of steps.
// __launch_bounds__(1024) limits the kernel to 64 registers per thread.
template <class F, class Act, int R, bool kWideRows>
__global__ void __launch_bounds__(1024) iq_rows(const Params p) {
    extern __shared__ __align__(16) std::uint8_t s_mem[];
    if (p.trigger == 1) pdl_trigger();
    copy_table<F>(s_mem, p.table);
    const int tid = threadIdx.x, threads = blockDim.x, lane = tid & 31, warp = tid >> 5, warps = threads >> 5, s = lane >> 3, q = lane & 7;
    const int nb = p.nb;

    Head* s_head = reinterpret_cast<Head*>(s_mem + p.off_list);
    int* s_slot = reinterpret_cast<int*>(s_head + 1);
    const std::uint8_t** s_ptr = reinterpret_cast<const std::uint8_t**>(s_slot + ((p.experts + 3) & ~3));
    constexpr bool kOwnHead = R == 1 && !Input<Act>::kStaged;  // only here are registers left for the task numbers
    const bool waited = prepare_tasks(p, s_head, s_slot, s_ptr, !kOwnHead);
    Head own{};
    if (kOwnHead) own = head_of(p, p.dense ? 1 : s_head->experts);
    const Head* head = kOwnHead ? &own : s_head;
    constexpr bool wide = kWideRows;
    constexpr int across = wide ? 4 : 1;
    const int slot_blocks = p.piece * across;
    auto more_steps = [&](int step) { return (wide ? step : 4 * step) < head->count; };
    auto task_of = [&](int step) { return find_task(p, head, wide ? step : 4 * step + s); };
    auto weights_of = [&](const Task& t) {
        const std::uint8_t* w = p.dense ? p.dense : s_ptr[t.e];
        return w + static_cast<std::size_t>(t.unit) * static_cast<std::size_t>(nb * F::kBytes);
    };

    const int ring = p.off_stage + warp * p.depth * p.ring_bytes, mine = wide ? 0 : s * p.run_bytes;
    int f_step = warp, f_b = 0;
    auto fetch = [&](int slot) {
        if (more_steps(f_step)) {
            const Task t = task_of(f_step);
            if (t.live) {
                const std::uint8_t* from = weights_of(t) + f_b * F::kBytes;
                std::uint8_t* to = s_mem + ring + slot * p.ring_bytes + mine;
                const int shift = static_cast<int>(reinterpret_cast<std::uintptr_t>(from) & (kSector - 1)), bytes = shift + min(slot_blocks, nb - f_b) * F::kBytes;
                from -= shift;
#pragma unroll 1
                for (int o = 16 * (wide ? lane : q); o < bytes; o += 128 * across) {
                    if (o + 16 > shift) copy16(to + o, from + o);
                }
            }
            f_b += slot_blocks;
            if (f_b >= nb) {
                f_b = 0;
                f_step += warps;
            }
        }
        copy_commit();
    };
#pragma unroll 1
    for (int i = 0; i < p.depth; ++i) fetch(i);
    if (!waited) wait_for_input(p);

    Input<Act> in;
    if constexpr (Input<Act>::kStaged) {
        in.mem = s_mem + p.off_x;
        in.plane = p.M * p.K;
        in.scales = 3 * p.M * p.K;
        in.stage(s_mem + p.off_x, static_cast<const float*>(p.x), p.M * p.K);
    } else {
        in.q = static_cast<const std::int8_t*>(p.x);
        in.meta = p.meta;
    }
    copy_wait(p.depth);
    __syncthreads();  // the table and the staged activations are complete
    std::uint32_t level[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) level[i] = p.level[i];
    float* s_rows = reinterpret_cast<float*>(s_mem + p.off_sums);  // sum: results per expert, row of this CTA and column

    const int column = column_of<R>(q);
    const bool writes = q < R && (!wide || s == 0) && column < p.M;
    int slot = 0;
#pragma unroll 1
    for (int step = warp; more_steps(step); step += warps) {
        const Task t = task_of(step);
        int start = 0, expert_slot = 0;  // low bits of the row's address
        if (t.live) {
            start = static_cast<int>(reinterpret_cast<std::uintptr_t>(weights_of(t)));
            expert_slot = p.dense ? 0 : s_slot[t.e];
        }
        const int x_row = p.shared_x ? 0 : expert_slot * p.slot_rows;
        float acc = 0.0f;
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += slot_blocks) {
            copy_wait(p.depth - 1);  // the slots behind this one may still be filling
            __syncwarp();
            int raw = ring + slot * p.ring_bytes + mine + ((start + b0 * F::kBytes) & (kSector - 1)) + (wide ? s * F::kBytes : 0);
            const int end = min(b0 + slot_blocks, nb);
#pragma unroll 1
            for (int at0 = b0; at0 < end; at0 += across) {
                const int b = wide ? at0 + s : at0;
                float v[R], scale = 0.0f;
#pragma unroll
                for (int m = 0; m < R; ++m) v[m] = 0.0f;
                if (t.live && (!wide || b < nb)) {
                    const Decoded d = F::decode(s_mem, raw, q, level);
                    scale = __fmul_rn(__half2float(at<__half>(s_mem, raw)), p.unit);
#pragma unroll
                    for (int m = 0; m < R; ++m) {
                        if (R == 1 || m < p.M) v[m] = in.template dot<F>(d, x_row + m, p.K, 256 * b + 32 * q);
                    }
                }
                add_lanes<R>(v, q);
                const float sum = __fmul_rn(v[0], scale);
                acc = __fadd_rn(acc, sum);
                if (wide) {  // the first eight lanes add the next three blocks as well, 0 where there is none
#pragma unroll
                    for (int k = 1; k < 4; ++k) acc = __fadd_rn(acc, __shfl_down_sync(0xFFFFFFFFu, sum, 8 * k));
                }
                raw += across * F::kBytes;
            }
            __syncwarp();
            fetch(slot);
            slot = slot + 1 == p.depth ? 0 : slot + 1;
        }
        if (t.live && writes) {
            if (p.sum) s_rows[(t.e * (p.lo + 1) + t.unit - head->first) * R + column] = acc;
            else p.y[static_cast<std::size_t>(expert_slot * p.slot_rows + column) * p.N + t.unit] = acc;
        }
    }

    if (p.sum) {  // the experts in list order, so that the result does not depend on who computed what
        __syncthreads();
        const int first = head->first, rows = head->units, experts = head->experts;
#pragma unroll 1
        for (int i = tid; i < rows * R; i += threads) {
            const int m = i & (R - 1), r = R == 1 ? i : R == 4 ? i >> 2 : i >> 3;
            if (m >= p.M) continue;
            float acc = 0.0f;
#pragma unroll 1
            for (int e = 0; e < experts; ++e)
                acc = __fmaf_rn(p.gate ? p.gate[(p.dense ? 0 : s_slot[e]) * p.slot_rows + m] : 1.0f, s_rows[(e * (p.lo + 1) + r) * R + m], acc);
            p.y[static_cast<std::size_t>(m) * p.N + first + r] = acc;
        }
    }
}
}  // namespace detail

// ============================================================================
// Configuration and launch
// ============================================================================
// kRows: best for groups and large matrices. kWide: the same kernel with one row per warp, for few rows per SM. launch() uses kDot where
// both do not apply (FP32 activations with own rows per expert). kMma: M >= 3 on the tensor core.
// kWide takes Q8_1 activations only; with FP32 it becomes kRows.
enum class Path : std::uint8_t { kDot, kMma, kRows, kWide };
// When the next kernel of a PDL chain may start.
//   kAfterWait  the default: wait, fence, trigger. Safe for every chain, also if later kernels read the same x and trigger before they wait.
//   kStart      before the wait. Only if every later kernel that reads an output of the kernel in front of this one waits before it reads:
//               otherwise it can see old data. Measured with these kernels on an RTX 5090 and an RTX 5060 Ti: up to 25 of 25 runs, and
//               0 of 25 in others, so a test that passes proves nothing. Within a layer whose last kernel uses kAfterWait it is safe.
//               launch() triggers here by itself when pdl = false, because nothing waits then.
//   kEnd        not at all: the next kernel starts when this one has completed and its results are visible. There is no explicit trigger,
//               because the first warp that gives one speaks for its whole CTA while others may still be storing results.
enum class Trigger : std::uint8_t { kAfterWait, kStart, kEnd };

struct Config {
    Book book;
    Path path = Path::kDot;
    int warps = 8;          // per CTA
    int ctas = 0;           // grid size: a multiple of the SM count spreads evenly
    int items = 4;          // kDot, kMma: row ranges a CTA works through (sum = false; with sum = true it walks over all experts instead).
                            // kRows: blocks of a row that are copied together; kWide: the same in units of four blocks
    int depth = 4;          // raw buffers per CTA (kRows: per warp), 2..4
    int smem_floor = 0;     // bytes of shared memory a CTA asks for at least; keeps CTAs of overlapping kernels from piling up on one SM
    Trigger trigger = Trigger::kAfterWait;
    bool list_ready = false;  // the expert list and all its weights are complete before the kernel in front of this one may start
    bool exact_shape = false;  // information from default_config(): these settings were measured for this shape. launch() does not read it
};

using KernelFn = void (*)(detail::Params);

namespace detail {
template <Format F> struct DecoderOf;
template <> struct DecoderOf<Format::kIQ2_XXS> { using type = IQ2_XXS; };
template <> struct DecoderOf<Format::kIQ2_XS> { using type = IQ2_XS; };
template <> struct DecoderOf<Format::kIQ2_S> { using type = IQ2_S; };
template <> struct DecoderOf<Format::kIQ3_XXS> { using type = IQ3_XXS; };
template <> struct DecoderOf<Format::kIQ3_S> { using type = IQ3_S; };
template <> struct DecoderOf<Format::kIQ4_XS> { using type = IQ4_XS; };
}  // namespace detail

template <Format F, class Act>
inline KernelFn kernel_as(Path path, int M) {
    using D = typename detail::DecoderOf<F>::type;
    if constexpr (!detail::Input<Act>::kStaged) {  // make_plan() never asks for kWide with FP32 activations
        if (path == Path::kWide) return M == 1 ? detail::iq_rows<D, Act, 1, true> : M <= 4 ? detail::iq_rows<D, Act, 4, true> : detail::iq_rows<D, Act, 8, true>;
    }
    if (path == Path::kRows) return M == 1 ? detail::iq_rows<D, Act, 1, false> : M <= 4 ? detail::iq_rows<D, Act, 4, false> : detail::iq_rows<D, Act, 8, false>;
    return path == Path::kMma ? detail::iq_gemv<D, Act, true> : detail::iq_gemv<D, Act, false>;
}
template <class Act>
inline KernelFn kernel_for(Format f, Path path, int M) {
    switch (f) {
        case Format::kIQ2_XXS: return kernel_as<Format::kIQ2_XXS, Act>(path, M);
        case Format::kIQ2_XS: return kernel_as<Format::kIQ2_XS, Act>(path, M);
        case Format::kIQ2_S: return kernel_as<Format::kIQ2_S, Act>(path, M);
        case Format::kIQ3_XXS: return kernel_as<Format::kIQ3_XXS, Act>(path, M);
        case Format::kIQ3_S: return kernel_as<Format::kIQ3_S, Act>(path, M);
        default: return kernel_as<Format::kIQ4_XS, Act>(path, M);
    }
}
namespace detail {

// Bytes of shared memory one CTA can get; the same on every card of this architecture, so one query per process is enough.
inline int max_smem() {
    static const int bytes = [] {
        int device = 0, v = 0;
        const bool ok = cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess;
        return ok ? v : 48 * 1024;
    }();
    return bytes;
}
struct Plan {
    Params p;
    int grid, threads;
    std::size_t smem;
    Path path;
};

inline int table_bytes(Format f) {
    return f == Format::kIQ2_XXS ? IQ2_XXS::kTable : f == Format::kIQ2_XS ? IQ2_XS::kTable : f == Format::kIQ2_S ? IQ2_S::kTable
         : f == Format::kIQ3_XXS ? IQ3_XXS::kTable : f == Format::kIQ3_S ? IQ3_S::kTable : IQ4_XS::kTable;
}
constexpr int align16(int v) { return (v + 15) & ~15; }
constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }
constexpr int columns_for(int M) { return M == 1 ? 1 : M <= 4 ? 4 : 8; }  // R of the row kernels

// Turns a request and a configuration into kernel arguments. Lowers the depth, then the rows per item, until a CTA's shared memory fits.
template <class Act>
inline cudaError_t make_plan(const GroupedGemv<Act>& g, const Config& c, Plan* out) {
    const int E = g.dense ? 1 : g.experts.count, threads = 32 * c.warps;
    if (g.M < 1 || g.M > 8 || g.N < 1 || g.K < 256 || g.K % 256 != 0 || E < 1 || c.warps < 1 || c.warps > 32 || c.ctas < 1 || c.items < 1) return cudaErrorInvalidValue;
    if ((!g.dense && !g.experts.ptr) || reinterpret_cast<std::uintptr_t>(g.dense) % 16 != 0 || !g.y || (c.book.format != Format::kIQ4_XS && !c.book.table)) return cudaErrorInvalidValue;
    Params p{};
    p.ptr = g.experts.ptr;
    p.ids = g.experts.ids;
    p.dense = g.dense;
    if constexpr (Input<Act>::kStaged) {
        p.x = g.x.x;
    } else {
        p.x = g.x.q;
        p.meta = g.x.meta;
    }
    p.gate = g.gate;
    p.y = g.y;
    p.table = c.book.table;
    for (int i = 0; i < 4; ++i) p.level[i] = c.book.level[i];
    p.unit = c.book.unit;
    p.M = g.M;
    p.slot_rows = g.M;
    p.N = g.N;
    p.K = g.K;
    p.nb = g.K / 256;
    p.experts = E;
    p.shared_x = g.shared_x;
    p.sum = g.sum;
    p.list_ready = c.list_ready;
    p.trigger = static_cast<std::uint8_t>(c.trigger);
    p.m_shift = g.M == 1 ? 0 : g.M == 2 ? 1 : g.M <= 4 ? 2 : 3;

    if (c.path != Path::kDot && c.path != Path::kMma && (g.shared_x || !Input<Act>::kStaged)) {
        const bool wide = c.path == Path::kWide && !Input<Act>::kStaged;
        const long long tasks = static_cast<long long>(g.N) * (g.sum ? 1 : E);
        const int ctas = static_cast<int>(min(static_cast<long long>(c.ctas), tasks));
        if (static_cast<long long>(g.N) * E >= 1ll << 30) return cudaErrorInvalidValue;  // row numbers are ints
        p.lo = g.N / ctas;  // used by the sum only
        p.rem = g.N % ctas;
        p.inv_ctas = divider(ctas);
        p.inv_n = divider(g.N);
        p.inv_rows[0] = divider(max(p.lo, 1));
        p.inv_rows[1] = divider(p.lo + 1);
        p.off_list = table_bytes(c.book.format);
        p.off_sums = p.off_list + align16(16 + (g.dense ? 0 : 4 * ((E + 3) & ~3) + 8 * E));
        p.off_x = p.off_sums + (g.sum ? align16(4 * E * (p.lo + 1) * columns_for(g.M)) : 0);
        p.off_stage = align16(p.off_x + (Input<Act>::kStaged ? 3 * g.M * g.K + g.M * (g.K / 32) * 4 : 0));
        const long long room = max_smem() - p.off_stage;
        p.piece = max(1, min(wide ? ceil_div(p.nb, 4) : p.nb, c.items));
        p.depth = max(2, min(4, c.depth));
        long long ring = 0;
        while (true) {  // fewer slots, then fewer blocks in each, until the rings fit
            const int bytes = p.piece * block_bytes(c.book.format);
            p.run_bytes = align16(bytes + kSector - 1);
            p.ring_bytes = wide ? align16(4 * bytes + kSector - 1) : 4 * p.run_bytes;
            ring = static_cast<long long>(c.warps) * p.depth * p.ring_bytes;
            if (ring <= room) break;
            if (p.depth > 2) --p.depth;
            else if (p.piece > 1) --p.piece;
            else return cudaErrorInvalidValue;
        }
        const std::size_t need = static_cast<std::size_t>(p.off_stage + ring);
        out->p = p;
        out->grid = ctas;
        out->threads = threads;
        out->smem = max(need, min(static_cast<std::size_t>(max(c.smem_floor, 0)), static_cast<std::size_t>(max_smem())));
        out->path = wide ? Path::kWide : Path::kRows;
        return cudaSuccess;
    }
    const bool mma = c.path == Path::kMma;
    out->path = mma ? Path::kMma : Path::kDot;
    p.row_unit = mma ? 8 : 1;
    const int units = ceil_div(g.N, p.row_unit), cap = (threads >> p.m_shift) / p.row_unit;  // one thread adds up one result
    if (cap < 1) return cudaErrorInvalidValue;
    const int ctas = min(c.ctas, g.sum ? units : units * E);
    p.parts = g.sum ? min(units, ctas * ceil_div(units, ctas * cap)) : min(units, max(ceil_div(units, cap), (2 * ctas * c.items + E) / (2 * E)));
    const int row_bytes = p.nb * block_bytes(c.book.format);
    const std::size_t limit = static_cast<std::size_t>(max_smem());
    std::size_t smem = 0;
    while (true) {
        p.lo = units / p.parts;
        p.rem = units % p.parts;
        p.row_pitch = p.row_unit * (p.lo + (p.rem ? 1 : 0));
        p.sums = (p.nb * p.row_pitch) << p.m_shift;
        p.stage_bytes = align16(p.row_pitch * row_bytes + 15);
        const int most = g.sum ? ceil_div(p.parts, ctas) * E : ceil_div(p.parts * E, ctas);  // items of the busiest CTA
        p.off_list = table_bytes(c.book.format);
        p.off_sums = p.off_list + (g.dense ? 0 : align16(16 + 4 * ((E + 3) & ~3) + 8 * E));
        p.off_tile = align16(p.off_sums + 2 * 4 * p.sums);
        p.off_x = p.off_tile + (mma ? c.warps * kTileBytes : 0);
        p.off_stage = align16(p.off_x + (Input<Act>::kStaged ? 3 * g.M * g.K + g.M * (g.K / 32) * 4 : 0));
        p.depth = most == 1 ? 1 : max(2, min(4, min(c.depth, most)));
        auto need = [&] { return static_cast<std::size_t>(p.off_stage) + static_cast<std::size_t>(p.depth) * p.stage_bytes; };
        while (p.depth > 2 && need() > limit) --p.depth;
        smem = need();
        if (smem <= limit) break;
        if (p.parts == units) return cudaErrorInvalidValue;
        p.parts = min(units, 2 * p.parts);
    }
    p.step_e = ctas / p.parts;
    p.step_part = ctas % p.parts;
    p.inv_parts = divider(p.parts);
    p.inv_nb = divider(p.nb);
    p.step_r = mma ? 8 * (c.warps / p.nb) : 4 * c.warps / p.nb;
    p.step_b = mma ? c.warps % p.nb : 4 * c.warps % p.nb;
    out->p = p;
    out->grid = ctas;
    out->threads = threads;
    out->smem = max(smem, min(static_cast<std::size_t>(max(c.smem_floor, 0)), limit));
    return cudaSuccess;
}

// The plan for all M rows of g in one kernel: with the caller's settings or, if they need too much shared memory, on the item paths. kRows and
// kWide keep a sum's results of every expert, which does not fit for long lists; the item paths never keep more than those of two items.
// 16 warps did best with sums among the settings of the item paths. The bits of the result are the same.
template <class Act>
inline cudaError_t fit_plan(const GroupedGemv<Act>& g, Config c, Plan* out) {
    cudaError_t e = make_plan(g, c, out);
    if (e == cudaSuccess || c.path == Path::kDot || c.path == Path::kMma) return e;
    c.warps = 16;
    c.items = 1;
    c.depth = 4;
    if (g.M > 2) {
        c.path = Path::kMma;
        e = make_plan(g, c, out);
        if (e == cudaSuccess) return e;
    }
    c.path = Path::kDot;
    return make_plan(g, c, out);
}

}  // namespace detail

// Settings for a card and shape: measured ones for the production shapes, otherwise the setting that did best on average over them. The trigger
// order is always the safe one. sum: as in the launch, it changes how the rows are divided among the CTAs. fp32: the launch has FP32 activations.
// Source: all settings of a grid, timed with Q8_1 activations on RTX 5090, PRO 6000, 5080, 5070 Ti, 5070, 5060 Ti and 5060. For the production
// shapes the time with the setting chosen here was within 5% of the best one in 586 of 592 cases with expert groups (worst: 11%) and in 186 of
// 228 cases with a single matrix (worst: 21%). The last 48 entries (M = 4 and 8, expert groups) come from a later search with PDL on the same cards
// without the RTX 5060: within 5% of the best setting in 128 of 132 cases, worst 10.0%. Any other shape: up to 12% off on average, up to 55% for
// single matrices on small cards.
// FP32: 16 to 128 list entries on RTX 5090, 5080 and 5060 Ti, M = 1, within 7%.
// Config::exact_shape tells which of the two a caller got. It is true only if N, K, M (1, 4 or 8), the kind of launch (group or single matrix, sum
// or not), the block size (up to 82 bytes, or 98 and more) and the class of cards (30 to 48, 70 to 84, 170 and more SMs) were measured, with Q8_1
// activations. For entries with from_sms it is false on cards with fewer SMs. The number of experts is not compared: 6 to 16 were measured.
namespace detail {
struct Setting {
    std::uint8_t cards, M;  // 0: 120 SMs and more, 1: 60 to 119, 2: fewer; M = 1, 4 (2 to 4) or 8 (5 to 8)
    int N, K;
    bool dense, sum, big;  // one matrix instead of a group; as in the launch; blocks of 90 bytes and more (IQ3, IQ4)
    Path path;
    std::uint8_t warps, per_sm, items;
    std::uint8_t from_sms = 0;  // measured only on cards with at least this many SMs; smaller cards of the class use the setting too
};
}  // namespace detail
inline Config default_config(const Card& card, const Book& book, int M, int N, int K, int experts, bool sum = false, bool fp32 = false) {
    using detail::Setting;
    static const Setting measured[] = {
        {0, 1, 768, 4096, true, false, true, Path::kWide, 19, 1, 2}, {0, 1, 768, 4096, false, true, false, Path::kWide, 25, 1, 1},
        {0, 1, 768, 4096, false, true, true, Path::kWide, 25, 1, 1}, {0, 1, 1024, 2048, false, false, false, Path::kWide, 25, 1, 1},
        {0, 1, 1024, 2048, false, false, true, Path::kWide, 25, 1, 1}, {0, 1, 1536, 1536, true, false, true, Path::kWide, 16, 1, 2},
        {0, 1, 1536, 1536, false, false, false, Path::kRows, 19, 1, 2}, {0, 1, 1536, 1536, false, true, false, Path::kRows, 22, 1, 2},
        {0, 1, 1536, 1536, false, true, true, Path::kRows, 22, 1, 1}, {0, 1, 2048, 512, false, true, false, Path::kRows, 28, 1, 2},
        {0, 1, 2048, 512, false, true, true, Path::kRows, 28, 1, 1}, {0, 1, 2304, 5120, true, false, false, Path::kWide, 19, 1, 1},
        {0, 1, 2304, 5120, false, false, false, Path::kRows, 16, 2, 2}, {0, 1, 2304, 5120, false, false, true, Path::kWide, 28, 1, 1},
        {0, 1, 3072, 1536, true, false, false, Path::kWide, 19, 1, 2}, {0, 1, 3072, 1536, false, false, false, Path::kRows, 25, 1, 2},
        {0, 1, 3072, 1536, false, false, true, Path::kRows, 25, 1, 1}, {0, 1, 3072, 3072, true, false, false, Path::kWide, 19, 1, 1},
        {0, 1, 3072, 3072, true, false, true, Path::kWide, 12, 2, 2}, {0, 1, 4096, 768, true, false, false, Path::kWide, 25, 1, 3},
        {0, 1, 4096, 768, false, false, false, Path::kRows, 32, 1, 1}, {0, 1, 4096, 768, false, false, true, Path::kRows, 16, 2, 1},
        {0, 1, 4608, 3072, true, false, false, Path::kWide, 28, 1, 1}, {0, 1, 4608, 3072, true, false, true, Path::kWide, 14, 2, 1},
        {0, 1, 4608, 5120, false, false, false, Path::kWide, 12, 2, 3}, {0, 1, 4608, 5120, false, false, true, Path::kRows, 25, 1, 2},
        {0, 1, 5120, 2304, true, false, true, Path::kDot, 16, 1, 1}, {0, 1, 5120, 2304, false, true, false, Path::kRows, 14, 2, 2},
        {0, 1, 5120, 2304, false, true, true, Path::kRows, 12, 2, 1}, {0, 1, 9216, 3072, true, false, false, Path::kWide, 14, 2, 1},
        {0, 1, 9216, 3072, true, false, true, Path::kWide, 14, 2, 1}, {0, 4, 768, 4096, false, true, true, Path::kWide, 25, 1, 1},
        {0, 4, 1024, 2048, false, false, false, Path::kWide, 25, 1, 1}, {0, 4, 1536, 1536, false, false, false, Path::kRows, 19, 1, 2},
        {0, 4, 1536, 1536, false, true, true, Path::kRows, 22, 1, 1}, {0, 4, 2304, 5120, false, false, false, Path::kWide, 22, 1, 3},
        {0, 4, 3072, 1536, false, false, false, Path::kRows, 25, 1, 2}, {0, 4, 3072, 1536, false, false, true, Path::kRows, 25, 1, 1},
        {0, 4, 3072, 3072, true, false, false, Path::kWide, 19, 1, 1}, {0, 4, 3072, 3072, true, false, true, Path::kWide, 12, 2, 1},
        {0, 4, 4096, 768, false, false, false, Path::kRows, 16, 2, 1}, {0, 4, 4608, 3072, true, false, false, Path::kWide, 28, 1, 1},
        {0, 4, 4608, 3072, true, false, true, Path::kWide, 32, 1, 1}, {0, 4, 4608, 5120, false, false, false, Path::kWide, 28, 1, 3},
        {0, 4, 4608, 5120, false, false, true, Path::kWide, 28, 1, 1}, {0, 4, 5120, 2304, false, true, true, Path::kRows, 12, 2, 1},
        {0, 4, 9216, 3072, true, false, false, Path::kWide, 14, 2, 1}, {0, 4, 9216, 3072, true, false, true, Path::kWide, 28, 1, 1},
        {0, 8, 768, 4096, false, true, true, Path::kWide, 28, 1, 1}, {0, 8, 1024, 2048, false, false, false, Path::kWide, 32, 1, 1},
        {0, 8, 1536, 1536, false, false, false, Path::kMma, 8, 4, 1}, {0, 8, 1536, 1536, false, true, true, Path::kRows, 22, 1, 1},
        {0, 8, 2304, 5120, false, false, false, Path::kWide, 14, 2, 1}, {0, 8, 3072, 1536, false, false, false, Path::kMma, 16, 1, 1},
        {0, 8, 3072, 1536, false, false, true, Path::kRows, 25, 1, 1}, {0, 8, 3072, 3072, true, false, false, Path::kMma, 8, 4, 1},
        {0, 8, 3072, 3072, true, false, true, Path::kMma, 8, 4, 1}, {0, 8, 4096, 768, false, false, false, Path::kRows, 16, 2, 1},
        {0, 8, 4608, 3072, true, false, false, Path::kMma, 8, 2, 1}, {0, 8, 4608, 3072, true, false, true, Path::kMma, 8, 2, 1},
        {0, 8, 4608, 5120, false, false, false, Path::kWide, 28, 1, 3}, {0, 8, 4608, 5120, false, false, true, Path::kWide, 28, 1, 1},
        {0, 8, 5120, 2304, false, true, true, Path::kRows, 12, 2, 1}, {0, 8, 9216, 3072, true, false, false, Path::kWide, 32, 1, 1},
        {0, 8, 9216, 3072, true, false, true, Path::kWide, 28, 1, 1}, {1, 1, 768, 4096, true, false, true, Path::kWide, 14, 2, 2},
        {1, 1, 768, 4096, false, true, false, Path::kRows, 28, 1, 2}, {1, 1, 768, 4096, false, true, true, Path::kRows, 28, 1, 1},
        {1, 1, 1024, 2048, false, false, false, Path::kRows, 16, 2, 2}, {1, 1, 1024, 2048, false, false, true, Path::kRows, 32, 1, 1},
        {1, 1, 1536, 1536, true, false, true, Path::kWide, 12, 2, 1}, {1, 1, 1536, 1536, false, false, false, Path::kRows, 19, 1, 3},
        {1, 1, 1536, 1536, false, true, false, Path::kRows, 16, 2, 2}, {1, 1, 1536, 1536, false, true, true, Path::kRows, 32, 1, 1},
        {1, 1, 2048, 512, false, true, false, Path::kRows, 16, 2, 1}, {1, 1, 2048, 512, false, true, true, Path::kRows, 16, 2, 1},
        {1, 1, 2304, 5120, true, false, false, Path::kWide, 8, 4, 1}, {1, 1, 2304, 5120, false, false, false, Path::kWide, 25, 1, 3},
        {1, 1, 2304, 5120, false, false, true, Path::kWide, 14, 2, 1}, {1, 1, 3072, 1536, true, false, false, Path::kRows, 14, 2, 3},
        {1, 1, 3072, 1536, false, false, false, Path::kRows, 32, 1, 2}, {1, 1, 3072, 1536, false, false, true, Path::kRows, 32, 1, 1},
        {1, 1, 3072, 3072, true, false, false, Path::kWide, 12, 2, 1}, {1, 1, 3072, 3072, true, false, true, Path::kWide, 12, 2, 1},
        {1, 1, 4096, 768, true, false, false, Path::kRows, 14, 2, 2}, {1, 1, 4096, 768, false, false, false, Path::kRows, 19, 1, 3},
        {1, 1, 4096, 768, false, false, true, Path::kRows, 32, 1, 1}, {1, 1, 4608, 3072, true, false, false, Path::kWide, 14, 2, 1},
        {1, 1, 4608, 3072, true, false, true, Path::kWide, 8, 4, 1}, {1, 1, 4608, 5120, false, false, false, Path::kWide, 28, 1, 3},
        {1, 1, 4608, 5120, false, false, true, Path::kWide, 14, 2, 1}, {1, 1, 5120, 2304, true, false, true, Path::kRows, 14, 2, 1},
        {1, 1, 5120, 2304, false, true, false, Path::kRows, 16, 2, 3}, {1, 1, 5120, 2304, false, true, true, Path::kRows, 32, 1, 1},
        {1, 1, 9216, 3072, true, false, false, Path::kWide, 14, 2, 2}, {1, 1, 9216, 3072, true, false, true, Path::kWide, 14, 2, 2},
        {1, 4, 768, 4096, false, true, true, Path::kRows, 32, 1, 1}, {1, 4, 1024, 2048, false, false, false, Path::kWide, 8, 4, 1},
        {1, 4, 1536, 1536, false, false, false, Path::kRows, 19, 1, 3}, {1, 4, 1536, 1536, false, true, true, Path::kRows, 16, 2, 1},
        {1, 4, 2304, 5120, false, false, false, Path::kWide, 22, 1, 3}, {1, 4, 3072, 1536, false, false, false, Path::kRows, 22, 1, 3},
        {1, 4, 3072, 1536, false, false, true, Path::kRows, 22, 1, 2}, {1, 4, 3072, 3072, true, false, false, Path::kWide, 12, 2, 1},
        {1, 4, 3072, 3072, true, false, true, Path::kWide, 12, 2, 1}, {1, 4, 4096, 768, false, false, false, Path::kRows, 25, 1, 2},
        {1, 4, 4608, 3072, true, false, false, Path::kWide, 14, 2, 1}, {1, 4, 4608, 3072, true, false, true, Path::kWide, 8, 4, 1},
        {1, 4, 4608, 5120, false, false, false, Path::kWide, 28, 1, 3}, {1, 4, 4608, 5120, false, false, true, Path::kWide, 28, 1, 2},
        {1, 4, 5120, 2304, false, true, true, Path::kRows, 16, 2, 1}, {1, 4, 9216, 3072, true, false, false, Path::kWide, 14, 2, 1},
        {1, 4, 9216, 3072, true, false, true, Path::kWide, 14, 2, 1}, {1, 8, 768, 4096, false, true, true, Path::kRows, 28, 1, 1},
        {1, 8, 1024, 2048, false, false, false, Path::kWide, 25, 1, 3}, {1, 8, 1536, 1536, false, false, false, Path::kMma, 16, 1, 1},
        {1, 8, 1536, 1536, false, true, true, Path::kRows, 16, 2, 1}, {1, 8, 2304, 5120, false, false, false, Path::kWide, 25, 1, 3},
        {1, 8, 3072, 1536, false, false, false, Path::kMma, 16, 1, 1}, {1, 8, 3072, 1536, false, false, true, Path::kMma, 16, 1, 1},
        {1, 8, 3072, 3072, true, false, false, Path::kMma, 16, 1, 1}, {1, 8, 3072, 3072, true, false, true, Path::kMma, 8, 4, 1},
        {1, 8, 4096, 768, false, false, false, Path::kRows, 25, 1, 2}, {1, 8, 4608, 3072, true, false, false, Path::kMma, 16, 2, 1},
        {1, 8, 4608, 3072, true, false, true, Path::kWide, 22, 1, 1}, {1, 8, 4608, 5120, false, false, false, Path::kWide, 28, 1, 3},
        {1, 8, 4608, 5120, false, false, true, Path::kWide, 32, 1, 1}, {1, 8, 5120, 2304, false, true, true, Path::kRows, 16, 2, 1},
        {1, 8, 9216, 3072, true, false, false, Path::kWide, 22, 1, 2}, {1, 8, 9216, 3072, true, false, true, Path::kWide, 22, 1, 1},
        {2, 1, 768, 4096, true, false, true, Path::kWide, 14, 2, 1}, {2, 1, 768, 4096, false, true, false, Path::kWide, 28, 1, 3},
        {2, 1, 768, 4096, false, true, true, Path::kWide, 28, 1, 2}, {2, 1, 1024, 2048, false, false, false, Path::kRows, 25, 1, 2},
        {2, 1, 1024, 2048, false, false, true, Path::kWide, 25, 1, 2}, {2, 1, 1536, 1536, true, false, true, Path::kRows, 8, 4, 2},
        {2, 1, 1536, 1536, false, false, false, Path::kRows, 22, 1, 3}, {2, 1, 1536, 1536, false, true, false, Path::kRows, 32, 1, 2},
        {2, 1, 1536, 1536, false, true, true, Path::kRows, 32, 1, 2}, {2, 1, 2048, 512, false, true, false, Path::kRows, 14, 2, 3},
        {2, 1, 2048, 512, false, true, true, Path::kRows, 14, 2, 1}, {2, 1, 2304, 5120, true, false, false, Path::kWide, 16, 2, 2},
        {2, 1, 2304, 5120, false, false, false, Path::kWide, 32, 1, 3}, {2, 1, 2304, 5120, false, false, true, Path::kWide, 32, 1, 2},
        {2, 1, 3072, 1536, true, false, false, Path::kRows, 8, 4, 2}, {2, 1, 3072, 1536, false, false, false, Path::kRows, 32, 1, 3},
        {2, 1, 3072, 1536, false, false, true, Path::kRows, 32, 1, 2}, {2, 1, 3072, 3072, true, false, false, Path::kRows, 16, 2, 2},
        {2, 1, 3072, 3072, true, false, true, Path::kWide, 8, 4, 1}, {2, 1, 4096, 768, true, false, false, Path::kRows, 8, 2, 3},
        {2, 1, 4096, 768, false, false, false, Path::kRows, 22, 1, 3}, {2, 1, 4096, 768, false, false, true, Path::kRows, 22, 1, 3},
        {2, 1, 4608, 3072, true, false, false, Path::kWide, 8, 4, 2}, {2, 1, 4608, 3072, true, false, true, Path::kWide, 8, 4, 2},
        {2, 1, 4608, 5120, false, false, false, Path::kWide, 32, 1, 3}, {2, 1, 4608, 5120, false, false, true, Path::kWide, 32, 1, 2},
        {2, 1, 5120, 2304, true, false, true, Path::kRows, 28, 1, 1}, {2, 1, 5120, 2304, false, true, false, Path::kRows, 16, 2, 3},
        {2, 1, 5120, 2304, false, true, true, Path::kRows, 14, 2, 3}, {2, 1, 9216, 3072, true, false, false, Path::kWide, 14, 2, 3},
        {2, 1, 9216, 3072, true, false, true, Path::kWide, 14, 2, 2}, {2, 4, 768, 4096, false, true, true, Path::kWide, 28, 1, 2},
        {2, 4, 1024, 2048, false, false, false, Path::kWide, 14, 2, 2}, {2, 4, 1536, 1536, false, false, false, Path::kRows, 22, 1, 3},
        {2, 4, 1536, 1536, false, true, true, Path::kRows, 16, 2, 2}, {2, 4, 2304, 5120, false, false, false, Path::kWide, 32, 1, 3},
        {2, 4, 3072, 1536, false, false, false, Path::kRows, 32, 1, 3}, {2, 4, 3072, 1536, false, false, true, Path::kRows, 32, 1, 2},
        {2, 4, 3072, 3072, true, false, false, Path::kWide, 16, 2, 2}, {2, 4, 3072, 3072, true, false, true, Path::kWide, 16, 2, 1},
        {2, 4, 4096, 768, false, false, false, Path::kRows, 22, 1, 3}, {2, 4, 4608, 3072, true, false, false, Path::kWide, 16, 2, 2},
        {2, 4, 4608, 3072, true, false, true, Path::kWide, 16, 2, 2}, {2, 4, 4608, 5120, false, false, false, Path::kWide, 28, 1, 3},
        {2, 4, 4608, 5120, false, false, true, Path::kWide, 32, 1, 2}, {2, 4, 5120, 2304, false, true, true, Path::kRows, 16, 2, 2},
        {2, 4, 9216, 3072, true, false, false, Path::kWide, 8, 4, 3}, {2, 4, 9216, 3072, true, false, true, Path::kWide, 16, 2, 2},
        {2, 8, 768, 4096, false, true, true, Path::kWide, 32, 1, 1}, {2, 8, 1024, 2048, false, false, false, Path::kMma, 16, 1, 1},
        {2, 8, 1536, 1536, false, false, false, Path::kMma, 16, 1, 1}, {2, 8, 1536, 1536, false, true, true, Path::kRows, 16, 2, 2},
        {2, 8, 2304, 5120, false, false, false, Path::kWide, 32, 1, 3}, {2, 8, 3072, 1536, false, false, false, Path::kMma, 16, 1, 1},
        {2, 8, 3072, 1536, false, false, true, Path::kMma, 16, 1, 1}, {2, 8, 3072, 3072, true, false, false, Path::kWide, 12, 2, 1},
        {2, 8, 3072, 3072, true, false, true, Path::kWide, 22, 1, 1}, {2, 8, 4096, 768, false, false, false, Path::kMma, 16, 1, 1},
        {2, 8, 4608, 3072, true, false, false, Path::kWide, 32, 1, 1}, {2, 8, 4608, 3072, true, false, true, Path::kWide, 32, 1, 1},
        {2, 8, 4608, 5120, false, false, false, Path::kWide, 32, 1, 2}, {2, 8, 4608, 5120, false, false, true, Path::kWide, 32, 1, 2},
        {2, 8, 5120, 2304, false, true, true, Path::kRows, 32, 1, 1}, {2, 8, 9216, 3072, true, false, false, Path::kWide, 32, 1, 2},
        {2, 8, 9216, 3072, true, false, true, Path::kWide, 32, 1, 1},
        {0, 4, 768, 4096, false, true, false, Path::kWide, 25, 1, 1}, {0, 4, 1024, 2048, false, false, true, Path::kWide, 14, 2, 1},
        {0, 4, 1536, 1536, false, true, false, Path::kWide, 32, 1, 3}, {0, 4, 2048, 512, false, true, false, Path::kRows, 28, 1, 3},
        {0, 4, 2048, 512, false, true, true, Path::kRows, 28, 1, 1}, {0, 4, 2304, 5120, false, false, true, Path::kWide, 28, 1, 1},
        {0, 4, 4096, 768, false, false, true, Path::kRows, 16, 2, 1}, {0, 4, 5120, 2304, false, true, false, Path::kRows, 12, 2, 1},
        {0, 8, 768, 4096, false, true, false, Path::kWide, 28, 1, 1}, {0, 8, 1024, 2048, false, false, true, Path::kWide, 32, 1, 1},
        {0, 8, 1536, 1536, false, true, false, Path::kWide, 16, 2, 2}, {0, 8, 2048, 512, false, true, false, Path::kRows, 28, 1, 2},
        {0, 8, 2048, 512, false, true, true, Path::kRows, 28, 1, 1}, {0, 8, 2304, 5120, false, false, true, Path::kWide, 28, 1, 1},
        {0, 8, 4096, 768, false, false, true, Path::kRows, 16, 2, 1}, {0, 8, 5120, 2304, false, true, false, Path::kRows, 12, 2, 1},
        {1, 4, 768, 4096, false, true, false, Path::kRows, 16, 2, 2}, {1, 4, 1024, 2048, false, false, true, Path::kWide, 25, 1, 1},
        {1, 4, 1536, 1536, false, true, false, Path::kRows, 28, 1, 2}, {1, 4, 2048, 512, false, true, false, Path::kRows, 16, 2, 1},
        {1, 4, 2048, 512, false, true, true, Path::kRows, 16, 2, 1}, {1, 4, 2304, 5120, false, false, true, Path::kWide, 25, 1, 1},
        {1, 4, 4096, 768, false, false, true, Path::kRows, 25, 1, 1}, {1, 4, 5120, 2304, false, true, false, Path::kRows, 19, 1, 3},
        {1, 8, 768, 4096, false, true, false, Path::kRows, 16, 2, 2}, {1, 8, 1024, 2048, false, false, true, Path::kWide, 25, 1, 1},
        {1, 8, 1536, 1536, false, true, false, Path::kRows, 16, 2, 2}, {1, 8, 2048, 512, false, true, false, Path::kRows, 16, 2, 1},
        {1, 8, 2048, 512, false, true, true, Path::kRows, 16, 2, 1}, {1, 8, 2304, 5120, false, false, true, Path::kWide, 22, 1, 1},
        {1, 8, 4096, 768, false, false, true, Path::kRows, 32, 1, 1}, {1, 8, 5120, 2304, false, true, false, Path::kRows, 19, 1, 3},
        {2, 4, 768, 4096, false, true, false, Path::kWide, 28, 1, 2, 36}, {2, 4, 1024, 2048, false, false, true, Path::kWide, 22, 1, 2, 36},
        {2, 4, 1536, 1536, false, true, false, Path::kRows, 25, 1, 2, 36}, {2, 4, 2048, 512, false, true, false, Path::kRows, 16, 2, 1, 36},
        {2, 4, 2048, 512, false, true, true, Path::kRows, 16, 2, 1, 36}, {2, 4, 2304, 5120, false, false, true, Path::kWide, 32, 1, 2, 36},
        {2, 4, 4096, 768, false, false, true, Path::kRows, 32, 1, 1, 36}, {2, 4, 5120, 2304, false, true, false, Path::kRows, 14, 2, 3, 36},
        {2, 8, 768, 4096, false, true, false, Path::kMma, 16, 1, 1, 36}, {2, 8, 1024, 2048, false, false, true, Path::kWide, 19, 1, 2, 36},
        {2, 8, 1536, 1536, false, true, false, Path::kRows, 8, 4, 2, 36}, {2, 8, 2048, 512, false, true, false, Path::kRows, 16, 2, 1, 36},
        {2, 8, 2048, 512, false, true, true, Path::kRows, 16, 2, 1, 36}, {2, 8, 2304, 5120, false, false, true, Path::kWide, 32, 1, 1, 36},
        {2, 8, 4096, 768, false, false, true, Path::kMma, 16, 1, 1, 36}, {2, 8, 5120, 2304, false, true, false, Path::kMma, 16, 1, 1, 36},
    };
    static const Setting general[3][3][2] = {  // [cards][M][dense]
        {{{0, 1, 0, 0, false, false, false, Path::kRows, 14, 2, 2}, {0, 1, 0, 0, true, false, false, Path::kWide, 32, 1, 2}},
         {{0, 4, 0, 0, false, false, false, Path::kWide, 32, 1, 1}, {0, 4, 0, 0, true, false, false, Path::kWide, 28, 1, 1}},
         {{0, 8, 0, 0, false, false, false, Path::kWide, 25, 1, 2}, {0, 8, 0, 0, true, false, false, Path::kWide, 28, 1, 1}}},
        {{{1, 1, 0, 0, false, false, false, Path::kRows, 16, 2, 2}, {1, 1, 0, 0, true, false, false, Path::kWide, 16, 2, 1}},
         {{1, 4, 0, 0, false, false, false, Path::kWide, 32, 1, 2}, {1, 4, 0, 0, true, false, false, Path::kWide, 14, 2, 1}},
         {{1, 8, 0, 0, false, false, false, Path::kRows, 32, 1, 1}, {1, 8, 0, 0, true, false, false, Path::kWide, 22, 1, 1}}},
        {{{2, 1, 0, 0, false, false, false, Path::kRows, 22, 1, 3}, {2, 1, 0, 0, true, false, false, Path::kWide, 8, 4, 2}},
         {{2, 4, 0, 0, false, false, false, Path::kRows, 28, 1, 2}, {2, 4, 0, 0, true, false, false, Path::kWide, 16, 2, 2}},
         {{2, 8, 0, 0, false, false, false, Path::kRows, 28, 1, 2}, {2, 8, 0, 0, true, false, false, Path::kWide, 32, 1, 1}}}};
    static const Setting staged[3][2] = {  // FP32 activations, M = 1, expert groups: [cards][sum]
        {{0, 1, 0, 0, false, false, false, Path::kRows, 25, 1, 2}, {0, 1, 0, 0, false, true, false, Path::kRows, 22, 1, 2}},
        {{1, 1, 0, 0, false, false, false, Path::kRows, 25, 1, 2}, {1, 1, 0, 0, false, true, false, Path::kRows, 16, 2, 2}},
        {{2, 1, 0, 0, false, false, false, Path::kRows, 25, 1, 3}, {2, 1, 0, 0, false, true, false, Path::kRows, 12, 2, 2}}};
    const int sms = max(card.sm_count, 1), cards = sms >= 120 ? 0 : sms >= 60 ? 1 : 2, m = M == 1 ? 1 : M <= 4 ? 4 : 8;
    const bool dense = experts <= 1, big = block_bytes(book.format) >= 90;
    const Setting* s = &general[cards][m == 1 ? 0 : m == 4 ? 1 : 2][dense];
    bool exact = false, found = false;
    for (const Setting& e : measured) {  // the same block size if it was measured, else the other one
        if (found || e.cards != cards || e.M != m || e.N != N || e.K != K || e.dense != dense || e.sum != sum) continue;
        found = e.big == big;
        exact = found && sms >= e.from_sms;
        s = &e;
    }
    if (fp32 && m == 1 && !dense) s = &staged[cards][sum];
    Config c;
    c.book = book;
    c.path = s->path;
    c.warps = s->warps;
    c.ctas = s->per_sm * sms;
    c.items = s->items;
    c.depth = s->path == Path::kDot || s->path == Path::kMma ? 4 : 2;
    c.exact_shape = exact && !fp32 && M == m;
    return c;
}namespace detail {
template <class Act, class Pick>
inline cudaError_t launch_with(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl, const Pick& kernel_of) {
    if (g.M < 1 || g.M > 8) return cudaErrorInvalidValue;
    Plan plan;
    int rows = g.M;
    GroupedGemv<Act> part = g;
    cudaError_t e = fit_plan(part, c, &plan);
    while (e != cudaSuccess && rows > 1) {
        rows = (rows + 1) / 2;
        part.M = rows;
        e = fit_plan(part, c, &plan);
    }
    for (int m = 0; m < g.M && e == cudaSuccess; m += rows) {
        part = g;
        part.M = g.M - m < rows ? g.M - m : rows;
        if constexpr (Input<Act>::kStaged) {
            part.x.x = g.x.x + static_cast<std::size_t>(m) * g.K;
        } else {
            part.x.q = g.x.q + static_cast<std::size_t>(m) * g.K;
            part.x.meta = g.x.meta + static_cast<std::size_t>(m) * (g.K / 32);
        }
        part.gate = g.gate ? g.gate + m : nullptr;
        part.y = g.y + static_cast<std::size_t>(m) * g.N;
        e = fit_plan(part, c, &plan);
        if (e != cudaSuccess) break;
        plan.p.slot_rows = g.M;
        // Without the PDL attribute everything in front has completed: a trigger at the start is safe and needs no fence.
        if (!pdl && c.trigger == Trigger::kAfterWait) plan.p.trigger = static_cast<std::uint8_t>(Trigger::kStart);
        e = sm120_v3::launch(kernel_of(plan.path, part.M), dim3(static_cast<unsigned>(plan.grid)), dim3(static_cast<unsigned>(plan.threads)), plan.smem, stream, pdl, plan.p);
    }
    return e;
}
}  // namespace detail

// Normally one kernel. Only if the activations of all M rows do not fit in a CTA's shared memory (FP32, M * K above about 25000), the rows are
// split over 2, 4 or 8 kernels, each of which reads the weights again. Sums over long expert lists stay in one kernel, but on a slower path if the
// results per expert do not fit (see detail::fit_plan). The results are the same bits.
template <class Act>
inline cudaError_t launch(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    return detail::launch_with(g, c, stream, pdl, [&](Path path, int M) { return kernel_for<Act>(c.book.format, path, M); });
}

// The same for one format known at compile time: only its three kernels are compiled. Fails if the codebook belongs to another format.
template <Format F, class Act>
inline cudaError_t launch_as(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    if (c.book.format != F) return cudaErrorInvalidValue;
    return detail::launch_with(g, c, stream, pdl, [](Path path, int M) { return kernel_as<F, Act>(path, M); });
}
}  // namespace strata::cuda::sm120_v3::iq