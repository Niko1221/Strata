#pragma once
// iq_group_sm120.cuh — a group of experts (or one dense matrix) in IQ2_XXS, IQ2_S, IQ3_XXS or IQ3_S times Q8_1 activations, M = 1.
//
//   iqg::Codebook book = {mag, unit};      // device copy of the format's magnitudes, one byte per weight, 1..63, 16-byte aligned
//   iqg::Config cfg = iqg::default_config(card, fmt, 1, N, K, experts);
//   cudaError_t e = iqg::launch(gemv, fmt, book, cfg, stream, pdl);      // gemv: GroupedGemv<ActQ81>, M = 1, sum = false or true
//
// Weights: N rows of K / 256 blocks (layouts in wave2_formats.cuh), 2-byte aligned. No byte past the end is read. Slots with ids[e] < 0 are
// skipped; with sum = true and no live slot the result is zero. sum = true adds gate[e] * (W_e x) in slot order with one FMA each, so its bits
// equal those of separate results added in that order.
// Under PDL (pdl = true) everything is read after the wait, and the next kernel is let go only then. So a later kernel may read the same
// activations without a wait of its own.
//
// A lane decodes 32 weights per block and multiplies them with dp4a; the next blocks are loaded before the current ones are used, and the
// codebook is read through L1. A warp owns only about 2 KB of weights, so there are many small CTAs. That is what makes this kernel hold its
// speed next to other kernels: a slow SM simply gets fewer of them.
#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::iqg {

enum class Fmt { kIQ2XXS, kIQ2S, kIQ3XXS, kIQ3S };

struct Codebook {
    const std::uint32_t* mag;
    float unit;
};

__device__ __forceinline__ std::uint32_t ld16(const std::uint8_t* p) { return __ldcs(reinterpret_cast<const unsigned short*>(p)); }
__device__ __forceinline__ std::uint32_t ld8(const std::uint8_t* p) { return __ldcs(reinterpret_cast<const unsigned char*>(p)); }

// 32 consecutive weights: codebook indices, sign bits (bit i set = weight i negative), 2 s + 1 of both halves, block scale.
struct Group {
    std::uint32_t idx[8];
    std::uint32_t sign;
    int s0, s1;
    float d;
};

__device__ __forceinline__ float half_to_float(std::uint32_t h) { return __half2float(__ushort_as_half(static_cast<unsigned short>(h))); }

// Four 7-bit sign fields to four bytes; the eighth bit is the XOR of the seven.
__device__ __forceinline__ std::uint32_t spread_signs(std::uint32_t v) {
    const std::uint32_t w = (v & 0x7Fu) | ((v << 1) & 0x7F00u) | ((v << 2) & 0x7F0000u) | ((v << 3) & 0x7F000000u);
    const std::uint32_t a = w ^ (w << 1), b = a ^ (a << 2);
    return w | ((b ^ (b << 4)) & 0x80808080u);
}

struct IQ2XXS {
    static constexpr int kBytes = 66, kCodes = 256, kPerCode = 8;
    static constexpr bool kTwoScales = false;
    struct Raw { std::uint32_t d, a, b, c, e; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* blk, int q) {
        const std::uint8_t* g = blk + 2 + 8 * q;
        return {ld16(blk), ld16(g), ld16(g + 2), ld16(g + 4), ld16(g + 6)};
    }
    static __device__ __forceinline__ Group expand(const Raw& r) {
        Group o;
        const std::uint32_t lo = r.a | r.b << 16, v = r.c | r.e << 16;
        for (int c = 0; c < 4; ++c) o.idx[c] = (lo >> (8 * c)) & 255u;
        o.sign = spread_signs(v);
        o.s0 = o.s1 = static_cast<int>(2u * (v >> 28) + 1u);
        o.d = half_to_float(r.d);
        return o;
    }
};

struct IQ2S {
    static constexpr int kBytes = 82, kCodes = 1024, kPerCode = 8;
    static constexpr bool kTwoScales = true;
    struct Raw { std::uint32_t d, a, b, s0, s1, hi, sc; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* blk, int q) {
        const std::uint8_t *l = blk + 2 + 4 * q, *s = blk + 34 + 4 * q;
        return {ld16(blk), ld16(l), ld16(l + 2), ld16(s), ld16(s + 2), ld8(blk + 66 + q), ld8(blk + 74 + q)};
    }
    static __device__ __forceinline__ Group expand(const Raw& r) {
        Group o;
        const std::uint32_t lo = r.a | r.b << 16;
        for (int c = 0; c < 4; ++c) o.idx[c] = ((lo >> (8 * c)) & 255u) | ((r.hi >> (2 * c)) & 3u) << 8;
        o.sign = r.s0 | r.s1 << 16;
        o.s0 = static_cast<int>(2u * (r.sc & 15u) + 1u);
        o.s1 = static_cast<int>(2u * (r.sc >> 4) + 1u);
        o.d = half_to_float(r.d);
        return o;
    }
};

struct IQ3XXS {
    static constexpr int kBytes = 98, kCodes = 256, kPerCode = 4;
    static constexpr bool kTwoScales = false;
    struct Raw { std::uint32_t d, a, b, c, e, v0, v1; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* blk, int q) {
        const std::uint8_t *g = blk + 2 + 8 * q, *v = blk + 66 + 4 * q;
        return {ld16(blk), ld16(g), ld16(g + 2), ld16(g + 4), ld16(g + 6), ld16(v), ld16(v + 2)};
    }
    static __device__ __forceinline__ Group expand(const Raw& r) {
        Group o;
        const std::uint32_t lo = r.a | r.b << 16, hi = r.c | r.e << 16, v = r.v0 | r.v1 << 16;
        for (int c = 0; c < 4; ++c) {
            o.idx[c] = (lo >> (8 * c)) & 255u;
            o.idx[c + 4] = (hi >> (8 * c)) & 255u;
        }
        o.sign = spread_signs(v);
        o.s0 = o.s1 = static_cast<int>(2u * (v >> 28) + 1u);
        o.d = half_to_float(r.d);
        return o;
    }
};

struct IQ3S {
    static constexpr int kBytes = 110, kCodes = 512, kPerCode = 4;
    static constexpr bool kTwoScales = false;
    struct Raw { std::uint32_t d, a, b, c, e, hi, s0, s1, sc; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* blk, int q) {
        const std::uint8_t *g = blk + 2 + 8 * q, *s = blk + 74 + 4 * q;
        return {ld16(blk), ld16(g), ld16(g + 2), ld16(g + 4), ld16(g + 6), ld8(blk + 66 + q), ld16(s), ld16(s + 2), ld8(blk + 106 + (q >> 1)) >> (4 * (q & 1))};
    }
    static __device__ __forceinline__ Group expand(const Raw& r) {
        Group o;
        const std::uint32_t lo = r.a | r.b << 16, hi = r.c | r.e << 16;
        for (int c = 0; c < 4; ++c) {
            o.idx[c] = ((lo >> (8 * c)) & 255u) | ((r.hi >> c) & 1u) << 8;
            o.idx[c + 4] = ((hi >> (8 * c)) & 255u) | ((r.hi >> (c + 4)) & 1u) << 8;
        }
        o.sign = r.s0 | r.s1 << 16;
        o.s0 = o.s1 = static_cast<int>(2u * (r.sc & 15u) + 1u);
        o.d = half_to_float(r.d);
        return o;
    }
};

// 0xFF in byte j where bit 4 * (k & 1) + j of byte k >> 1 of `sign` is set, else 0.
__device__ __forceinline__ std::uint32_t negative_mask(std::uint32_t sign, int k) {
    std::uint32_t rep, m;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(rep) : "r"(sign), "r"(0x1111u * (k >> 1)));
    const std::uint32_t t = (rep & ((k & 1) ? 0x80402010u : 0x08040201u)) + 0x7F7F7F7Fu;  // bit 7 of a byte = its sign bit was set; no carries
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(m) : "r"(t));
    return m;
}

// PDL prologue. pdl: this launch has the PDL attribute. The next kernel starts only when every block has triggered, so one warp of one block that
// waits, fences and then triggers covers the inputs of the whole grid, but not what this kernel writes; a fence in every block cost up to 7%. The other warps of that block must not trigger,
// because the first trigger of a block counts. Without the attribute everything in front has completed, and the next kernel may start at once.
__device__ __forceinline__ void enter(bool pdl) {
    if (!pdl) {
        pdl_trigger();
        pdl_wait();
    } else if (blockIdx.x == 0 && blockIdx.y == 0) {
        if (threadIdx.x < 32) pdl_wait_fence_trigger();
        else pdl_wait();
    } else {
        pdl_wait();
        pdl_trigger();
    }
}

template <class F, bool SUM>
__global__ void iq_group_gemv(GroupedGemv<ActQ81> g, Codebook book, int rows, bool pdl) {
    enter(pdl);  // ids and ptr may come from the kernel in front, so nothing can be fetched earlier
    const int lane = threadIdx.x & 31, unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int nb = g.K >> 8, batches = (nb + 3) >> 2, lane_nb = nb - (lane >> 3), end = min((unit + 1) * rows, g.N);
    const int slots = g.dense ? 1 : g.experts.count;
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * F::kBytes;
    const auto live = [&](int e) { return g.dense || !g.experts.ids || g.experts.ids[e] >= 0; };
    const auto live_from = [&](int e) {
        while (e < slots && !live(e)) ++e;
        return e;
    };
    // This lane's first block in a row of slot e.
    const auto place = [&](int e, int row) {
        const std::uint8_t* W = g.dense ? g.dense : g.experts.ptr[g.experts.ids ? g.experts.ids[e] : e];
        return W + row * row_bytes + (lane >> 3) * F::kBytes;
    };
    const int first = SUM ? live_from(0) : static_cast<int>(blockIdx.y);
    int row = unit * rows, slot = first, b = 0;
    if (SUM ? first == slots : !live(first)) {
        for (; SUM && row < end; ++row)
            if (lane == 0) g.y[row] = 0.0f;
        return;
    }
    if (row >= end) return;

    const std::uint8_t* p = place(slot, row);
    const std::int8_t* xq = g.x.q + (g.shared_x ? 0 : static_cast<std::size_t>(slot) * g.K);
    const Q81Meta* xm = g.x.meta + (g.shared_x ? 0 : static_cast<std::size_t>(slot) * (g.K >> 5));
    float* y = g.y + (SUM ? 0 : static_cast<std::size_t>(slot) * g.N);
    typename F::Raw cur{}, next{};
    if (0 < lane_nb) cur = F::load(p, lane & 7);
    float acc = 0.0f, total = 0.0f;
    while (row < end) {
        int nrow = row, nslot = slot, nbatch = b + 1;
        if (nbatch == batches) {
            nbatch = 0;
            if constexpr (SUM) {
                nslot = live_from(slot + 1);
                if (nslot == slots) {
                    nslot = first;
                    ++nrow;
                }
                if (nrow < end) p = place(nslot, nrow);
            } else {
                ++nrow;
                p += row_bytes;
            }
        }
        if (nrow < end && 4 * nbatch < lane_nb) next = F::load(p + 4 * nbatch * F::kBytes, lane & 7);
        if (4 * b < lane_nb) {
            const Group w = F::expand(cur);
            const int at = 32 * b + lane;
            const uint4 x0 = reinterpret_cast<const uint4*>(xq + 32 * at)[0], x1 = reinterpret_cast<const uint4*>(xq + 32 * at)[1];
            const std::uint32_t x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            int sum[2] = {0, 0};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                std::uint32_t m;
                if constexpr (F::kPerCode == 8) m = book.mag[2 * w.idx[k >> 1] + (k & 1)];
                else m = book.mag[w.idx[k]];
                const std::uint32_t neg = negative_mask(w.sign, k);
                m = (m ^ neg) + (neg & 0x01010101u);
                int& s = sum[F::kTwoScales ? k >> 2 : 0];
                s = dp4a_ss(m, x[k], s);
            }
            float t = static_cast<float>(sum[0]) * static_cast<float>(w.s0);
            if constexpr (F::kTwoScales) t += static_cast<float>(sum[1]) * static_cast<float>(w.s1);
            acc += t * (w.d * xm[at].scale);
        }
        if (nbatch == 0) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
            const float v = __fmul_rn(acc, book.unit);
            if constexpr (SUM) {
                total = fmaf(g.gate ? g.gate[slot] : 1.0f, v, total);
                if (nrow != row) {
                    if (lane == 0) y[row] = total;
                    total = 0.0f;
                }
            } else {
                if (lane == 0) y[row] = v;
            }
            acc = 0.0f;
            if constexpr (SUM) {
                if (!g.shared_x) {
                    xq = g.x.q + static_cast<std::size_t>(nslot) * g.K;
                    xm = g.x.meta + static_cast<std::size_t>(nslot) * (g.K >> 5);
                }
            }
        }
        cur = next;
        row = nrow;
        slot = nslot;
        b = nbatch;
    }
}

struct Config {
    int warps = 8;  // per CTA
    int rows = 4;   // per warp
};

using Kernel = void (*)(GroupedGemv<ActQ81>, Codebook, int, bool);
inline Kernel pick(Fmt f, bool sum) {
    switch (f) {
        case Fmt::kIQ2XXS: return sum ? iq_group_gemv<IQ2XXS, true> : iq_group_gemv<IQ2XXS, false>;
        case Fmt::kIQ2S: return sum ? iq_group_gemv<IQ2S, true> : iq_group_gemv<IQ2S, false>;
        case Fmt::kIQ3XXS: return sum ? iq_group_gemv<IQ3XXS, true> : iq_group_gemv<IQ3XXS, false>;
        default: return sum ? iq_group_gemv<IQ3S, true> : iq_group_gemv<IQ3S, false>;
    }
}
constexpr int block_bytes(Fmt f) { return f == Fmt::kIQ2XXS ? 66 : f == Fmt::kIQ2S ? 82 : f == Fmt::kIQ3XXS ? 98 : 110; }

// By SM count, with the limits of classify_card() but without its memory rule: a small GPU with 32 GB is still a small GPU. From 13 settings timed in an all-resident layer (16, 10 or 6 experts, and 40) of Hy4.1-Flash, NemoChonk 95B and DeepSeek V4.1 Flash.
// Worst loss against the best setting of each case:
//   BW_BIG   8 warps, up to 4 rows and 3.6 KB per warp   1.7% (RTX 5090; the PRO 6000 was not timed)
//   BW_MID   4 warps, 4 rows                             1.7% (RTX 5080, RTX 5070 Ti)
//   BW_SMALL 8 warps, up to 4 rows and 2.4 KB per warp   1.9% (RTX 5070, RTX 5060 Ti)
// The BW_SMALL values lose up to 6.0% on the RTX 5090 and 3.6% on the RTX 5080 (NemoChonk, 10 experts).
inline Config default_config(const Card& card, Fmt f, int, int, int K, int) {
    struct Values { int warps, rows, bytes; };  // bytes: at most this much of the weights per warp; 0 = no limit
    constexpr Values big = {8, 4, 3600}, mid = {4, 4, 0}, small = {8, 4, 2400};
    const Values v = card.sm_count >= 140 ? big : card.sm_count >= 64 ? mid : small;
    Config c;
    c.warps = v.warps;
    c.rows = v.rows;
    while (v.bytes && c.rows > 1 && c.rows * (K / 256) * block_bytes(f) > v.bytes) c.rows /= 2;
    return c;
}

inline cudaError_t launch(const GroupedGemv<ActQ81>& g, Fmt f, const Codebook& book, const Config& c, cudaStream_t s, bool pdl) {
    const int slots = g.dense ? 1 : g.experts.count, per_cta = c.warps * c.rows;
    if (g.M != 1 || g.N < 1 || g.K < 256 || g.K % 256 != 0 || slots < 1 || c.warps < 1 || c.warps > 32 || c.rows < 1 || !book.mag || !g.y || (!g.dense && !g.experts.ptr)) return cudaErrorInvalidValue;
    return sm120_v3::launch(pick(f, g.sum), dim3((g.N + per_cta - 1) / per_cta, g.sum ? 1 : slots), dim3(32 * c.warps), 0, s, pdl, g, book, c.rows, pdl);
}

}  // namespace strata::cuda::sm120_v3::iqg