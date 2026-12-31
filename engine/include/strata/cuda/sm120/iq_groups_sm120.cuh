#pragma once
// iq_groups_sm120.cuh — a group of experts, or their weighted sum, in one launch for M = 8 (and 4) on the INT8 tensor core: IQ2_XXS, IQ2_XS, IQ2_S,
// IQ3_XXS and IQ3_S with Q8_1 activations on NVIDIA Blackwell. A companion of iq_sm120.cuh, not a replacement: which of the two is faster depends on
// the card, the format, the shape and M. Choose by the measured rows (tier tables, HANDOFF_REPORT.md). At M = 4 iq_sm120.cuh is nearly always faster.
//
// USAGE
//   1. Once, at load time:  single::register_book(iq::Format::kIQ3_XXS, mag, 256, 4, unit, &book);       (the handle of iq_single_sm120.cuh)
//   2. Per shape:           groups::Config cfg = groups::default_config(card, book, M, N, K, experts, sum);
//   3. Per launch:          cudaError_t e = groups::launch(gemv, cfg, stream, pdl);
//
// CONTRACT
//   Launch    GroupedGemv<ActQ81> as in sm120_common.cuh: `dense` or an expert list with or without ids, shared or own x, separate results or a sum
//             with or without gate. ids[e] < 0 is an empty slot: its rows stay as they are, and it adds nothing to a sum. All slots empty: sum 0.
//   Weights   Block order of wave2_formats.cuh, N rows of K / 256 blocks without padding, 2-byte alignment. K is a multiple of 256, at most 16384.
//   Codebook  Every level from 1 to 127 is exact, odd or even.
//   x, gate   q and meta start at multiples of 16 bytes; scales and gates must be finite.
//   PDL       With pdl = true the kernel may start before its predecessor has finished. Before griddepcontrol.wait it reads only the codebook. The list,
//             the weights, x and gate are read after the wait.
//   Trigger   kAfterWait (default): an extra warp per CTA waits, fences and triggers. kStart: before the wait, with the rule that iq_sm120.cuh gives for
//             it. kEnd is refused.
//   Results   The same bits for M = 4 and 8 and for every configuration of this header. The float additions follow another order than in iq_sm120.cuh, so
//             the two headers differ in the last bits (about 1e-7). Do not mix them where results have to be identical.
//   Sums      At most 32 list entries. They are plain float additions, so the rounding error grows with the list: 32 equal experts stay within 5e-7,
//             256 equal experts gave 1.95e-6 and are refused.
//   Registers More than 64 per thread (HANDOFF_REPORT.md).
//   Anything else (another M, a wrong address, a sum over more than 32 slots, more shared memory than a CTA has) returns cudaErrorInvalidValue, and
//   nothing is launched.
//
// HOW IT WORKS
//   The loop of iq_single_sm120.cuh: a warp decodes 16 rows x 512 weights into shared memory and multiplies them on the tensor core. Without a sum the
//   grid is (tiles, experts). With a sum every CTA goes through all experts for its rows and adds them in the order of the list.
#include "iq_single_sm120.cuh"

namespace strata::cuda::sm120::groups {

using iq::Format;
using iq::Trigger;
using single::Book;

constexpr int kMaxWarps = 6;    // per CTA, without the extra warp
constexpr int kMaxList = 32;    // list entries of a sum
constexpr int kTileRows = single::kMmaRows;
constexpr std::size_t kMaxShared = 101376;  // bytes per CTA

namespace detail {
using namespace single::detail;
struct GroupParams {
    const std::uint8_t* const* ptr;
    const std::int32_t* ids;
    const std::uint8_t* dense;
    const std::uint32_t* cb;
    const std::int8_t* q;
    const Q81Meta* meta;
    const float* gate;
    float* y;
    float unit;
    int experts, N, nb, split, warps, units;  // units = warps / split
    unsigned inv_split;                       // unit of a warp = warp * inv_split >> 16
    bool shared_x, guard;                     // guard: the last warp waits, fences and triggers; otherwise every warp triggers at the start
};

// Dynamic shared memory: codebook, one MmaTile per warp, the addresses of the experts (sum), partial sums [unit][expert][batch][lane] (split > 1).
// sum = false: blockIdx.y is the expert. sum = true: every block goes through all experts for its rows.
template <class F, int M, bool SMEM, bool SUM>
__global__ void iq_group_mma(const GroupParams p) {
    const uint32_t* __restrict__ const cb = p.cb;
    const int N = p.N, nb = p.nb, split = p.split;
    extern __shared__ uint4 s_dyn[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = p.warps;
    if (!p.guard) pdl_trigger();
    if (warp == warps) {  // the extra warp
        pdl_wait_fence_trigger();
        if (SMEM || SUM) __syncthreads();
        if (split > 1) __syncthreads();
        return;
    }
    const int units = p.units, unit = static_cast<int>(static_cast<unsigned>(warp) * p.inv_split >> 16), part = warp - unit * split;
    const int row0 = (blockIdx.x * units + unit) * kTileRows, nbatch = (nb + 3) >> 2, K = nb * 256;
    const int e0 = SUM ? 0 : blockIdx.y, e1 = SUM ? p.experts : e0 + 1;
    const size_t row_bytes = static_cast<size_t>(nb) * F::kBytes;
    MmaTile* tiles = reinterpret_cast<MmaTile*>(s_dyn + (SMEM ? kCbVec<F> : 0));
    MmaTile& tile = tiles[warp];
    const uint8_t** s_w = reinterpret_cast<const uint8_t**>(tiles + warps);
    float4* s_v = reinterpret_cast<float4*>(s_w + (SUM ? (p.experts + 1) & ~1 : 0)) + unit * (e1 - e0) * nbatch * 32;

    // The router may still be writing the list, so nothing but the codebook is read before the wait.
    if constexpr (SMEM) copy_codebook<F>(s_dyn, cb, 32 * warps);
    pdl_wait();
    const uint8_t* mine = nullptr;
    const auto address = [&](int e) -> const uint8_t* {
        if (p.dense) return p.dense;
        const int id = p.ids ? p.ids[e] : e;
        return id < 0 ? nullptr : p.ptr[id];
    };
    if constexpr (SUM) {
#pragma unroll 1
        for (int i = threadIdx.x; i < p.experts; i += 32 * warps) s_w[i] = address(i);
    } else {
        mine = address(e0);
    }
    if (SMEM || SUM) __syncthreads();

    // Decode: lane -> group grp of the tile and rows {r, r+8} for r = 2i + hi, i = 0..3.
    const int grp = lane & 15, hi = lane >> 4;
    int e = row0 < N ? e0 : e1, b = part, h = 0;
    const auto settle = [&]() {  // moves (e, b) on to the next batch of this warp that exists
#pragma unroll 1
        while (e < e1) {
            if (b >= nbatch) {
                b -= nbatch;
                ++e;
                if constexpr (SUM) mine = e < e1 ? s_w[e] : nullptr;
            } else if (mine) {
                break;
            } else {
                b += split;
            }
        }
    };
    typename F::Raw raw[4][2];
    bool ok[4][2];
    const auto fetch = [&]() {
        const int first_blk = 4 * b + 2 * h;
        const uint8_t* p0 = mine + (row0 + hi) * row_bytes + (first_blk + (grp >> 3)) * F::kBytes;
        const bool blk_ok = first_blk + (grp >> 3) < nb;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = 2 * i + 8 * j;
                ok[i][j] = blk_ok && row0 + hi + r < N;
                if (ok[i][j]) raw[i][j] = F::load(p0 + r * row_bytes, grp & 7);
            }
    };
    // Multiply: lane -> rows g, g+8 and columns ma, mb; it supplies column g of B.
    const int g = lane >> 2, t = lane & 3, mx = g & (M - 1), ma = (2 * t) & (M - 1), mb = ma + 1;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sum[4] = {0.0f, 0.0f, 0.0f, 0.0f}, total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto add_expert = [&](int slot) {  // total += gate * acc, one expert after the other
        const float ga = p.gate ? p.gate[slot * M + ma] : 1.0f, gb = p.gate ? p.gate[slot * M + mb] : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            total[j] = __fmaf_rn(j & 1 ? gb : ga, acc[j], total[j]);
            acc[j] = 0.0f;
        }
    };

    if constexpr (SUM) mine = e < e1 ? s_w[e] : nullptr;
    settle();
    if (e < e1) fetch();
    while (e < e1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            Dec d[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if constexpr (SMEM) d[j] = decode<F>(raw[i][j], ok[i][j], reinterpret_cast<const uint32_t*>(s_dyn));
                else d[j] = decode<F>(raw[i][j], ok[i][j], cb);
            }
            const int r = 2 * i + hi;
#pragma unroll
            for (int k = 0; k < 4; ++k) tile.w[grp][4 * r + k] = make_uint4(d[0].w[2 * k], d[1].w[2 * k], d[0].w[2 * k + 1], d[1].w[2 * k + 1]);
            tile.ds[0][grp][r] = make_float2(d[0].ds0, d[1].ds0);
            if constexpr (F::kTwoScales) tile.ds[1][grp][r] = make_float2(d[0].ds1, d[1].ds1);
        }
        __syncwarp();
        const int slot = e, batch = b, blk0 = 4 * b + 2 * h;
        const bool last_half = h == 1 || blk0 + 2 >= nb;  // the second half of the last batch may not exist
        if (last_half) {
            b += split;
            h = 0;
            settle();
        } else {
            h = 1;
        }
        if (e < e1) fetch();

        const size_t xrow = p.shared_x ? 0 : static_cast<size_t>(slot) * M;
        float half[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int k = 0; k < 2 && blk0 + k < nb; ++k) {
            const uint2* xp = reinterpret_cast<const uint2*>(p.q + (xrow + mx) * K + 256 * (blk0 + k)) + t;
            const float4 *pa = reinterpret_cast<const float4*>(p.meta + (xrow + ma) * (K >> 5) + 8 * (blk0 + k)), *pb = reinterpret_cast<const float4*>(p.meta + (xrow + mb) * (K >> 5) + 8 * (blk0 + k));
            float sa[8], sb[8];  // {scale, sum, scale, sum} per vector
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 u = pa[i], v = pb[i];
                sa[2 * i] = u.x;
                sa[2 * i + 1] = u.z;
                sb[2 * i] = v.x;
                sb[2 * i + 1] = v.z;
            }
            float l1[4], l2[4], l3[4];  // pending left operands of the tree
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const uint2 x = xp[4 * q];
                const uint4 a = tile.w[8 * k + q][lane];
                const float2 d = tile.ds[0][8 * k + q][g];
                float v[4];
                int c[4];
                if constexpr (F::kTwoScales) {
                    const bool lo = t < 2;
                    const float2 d1 = tile.ds[1][8 * k + q][g];
                    int c1[4];
                    mma_s8(c, a, lo ? x.x : 0u, lo ? x.y : 0u);
                    mma_s8(c1, a, lo ? 0u : x.x, lo ? 0u : x.y);
                    v[0] = group_value<F>(d.x, d1.x, c[0], c1[0], sa[q]);
                    v[1] = group_value<F>(d.x, d1.x, c[1], c1[1], sb[q]);
                    v[2] = group_value<F>(d.y, d1.y, c[2], c1[2], sa[q]);
                    v[3] = group_value<F>(d.y, d1.y, c[3], c1[3], sb[q]);
                } else {
                    mma_s8(c, a, x.x, x.y);
                    v[0] = group_value<F>(d.x, 0.0f, c[0], 0, sa[q]);
                    v[1] = group_value<F>(d.x, 0.0f, c[1], 0, sb[q]);
                    v[2] = group_value<F>(d.y, 0.0f, c[2], 0, sa[q]);
                    v[3] = group_value<F>(d.y, 0.0f, c[3], 0, sb[q]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float u = v[j];
                    if ((q & 1) == 0) { l1[j] = u; continue; }
                    u = __fadd_rn(l1[j], u);
                    if ((q & 2) == 0) { l2[j] = u; continue; }
                    u = __fadd_rn(l2[j], u);
                    if ((q & 4) == 0) { l3[j] = u; continue; }
                    half[j] = __fadd_rn(half[j], __fadd_rn(l3[j], u));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] = __fadd_rn(sum[j], half[j]);
        if (last_half) {
            if (split > 1) s_v[((slot - e0) * nbatch + batch) * 32 + lane] = make_float4(sum[0], sum[1], sum[2], sum[3]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = __fadd_rn(acc[j], sum[j]);
                sum[j] = 0.0f;
            }
            if (SUM && split == 1 && batch == nbatch - 1) add_expert(slot);
        }
        __syncwarp();
    }
    if (split > 1) __syncthreads();
    if (part != 0 || row0 >= N || 2 * t >= M) return;
    if (split > 1) {
        acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
#pragma unroll 1
        for (int s = e0; s < e1; ++s) {
            if (SUM && !s_w[s]) continue;
#pragma unroll 1
            for (int i = 0; i < nbatch; ++i) {
                const float4 v = s_v[((s - e0) * nbatch + i) * 32 + lane];
                acc[0] = __fadd_rn(acc[0], v.x);
                acc[1] = __fadd_rn(acc[1], v.y);
                acc[2] = __fadd_rn(acc[2], v.z);
                acc[3] = __fadd_rn(acc[3], v.w);
            }
            if (SUM) add_expert(s);
        }
    }
    if constexpr (!SUM) {
        if (!address(e0)) return;  // the rows of an empty slot stay as they are
    }
    const size_t first = SUM ? 0 : static_cast<size_t>(e0) * M;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = row0 + g + (j & 2 ? 8 : 0);
        if (row < N) p.y[(first + (j & 1 ? mb : ma)) * N + row] = __fmul_rn(SUM ? total[j] : acc[j], p.unit);
    }
}
}  // namespace detail

struct Config {
    Book book;
    int warps = 3;      // per CTA, a multiple of split, without the extra warp
    int split = 1;      // warps that share the batches of the same 16 rows
    bool smem = true;   // codebook in shared memory, or read through L1
    Trigger trigger = Trigger::kAfterWait;
    bool exact_shape = false;  // information from default_config(): these settings were measured for this shape. launch() does not read it
};

using KernelFn = void (*)(detail::GroupParams);
template <class F, int M>
inline KernelFn kernel_m(bool smem, bool sum) {
    using namespace detail;
    if (sum) return smem ? iq_group_mma<F, M, true, true> : iq_group_mma<F, M, false, true>;
    return smem ? iq_group_mma<F, M, true, false> : iq_group_mma<F, M, false, false>;
}
template <class F>
inline KernelFn kernel_of(const Config& c, int M, bool sum) {
    return M == 4 ? kernel_m<F, 4>(c.smem, sum) : kernel_m<F, 8>(c.smem, sum);
}

namespace detail {
struct Setting {
    std::uint8_t cards, M;  // 0: 120 SMs and more, 1: 60 to 119, 2: 40 to 59, 3: fewer
    int N, K;
    bool sum;
    Format format;
    std::uint8_t warps, split;
    bool smem;
};
// Dynamic shared memory of one CTA.
inline std::size_t shared_bytes(Format f, int warps, int split, bool smem, int K, int experts, bool sum) {
    const std::size_t table = single::with_format(f, [](auto x) { return static_cast<std::size_t>(16 * kCbVec<decltype(x)>); });
    return (smem ? table : 0) + warps * sizeof(MmaTile) + (sum ? 8u * ((experts + 1) & ~1) : 0) +
           (split > 1 ? static_cast<std::size_t>(warps / split) * (sum ? experts : 1) * ((K + 1023) / 1024) * 32 * sizeof(float4) : 0);
}
}  // namespace detail

// Settings by the number of SMs and the shape: the best on average over the cards of a class, timed with PDL and the
// safe trigger on RTX 5090, RTX PRO 6000, RTX 5080, RTX 5070 Ti, RTX 5070 and RTX 5060 Ti. Other shapes get what did best on average over these shapes.
// Config::exact_shape is true only if this format, M, N, K and sum were measured on cards of this class. On cards with fewer than 36 SMs it is
// always false: they were not measured. The number of experts is not compared: 6 to 16 were measured.
inline Config default_config(const Card& card, const Book& book, int M, int N, int K, int experts, bool sum) {
    static const detail::Setting measured[] = {
        {0, 4, 3072, 1536, false, Format::kIQ3_XXS, 3, 1, false}, {0, 4, 4096, 768, false, Format::kIQ3_XXS, 4, 1, true}, {0, 8, 768, 4096, true, Format::kIQ2_S, 4, 4, true},
        {0, 8, 768, 4096, true, Format::kIQ2_XS, 5, 5, true}, {0, 8, 768, 4096, true, Format::kIQ2_XXS, 5, 5, true}, {0, 8, 768, 4096, true, Format::kIQ3_S, 5, 5, true},
        {0, 8, 768, 4096, true, Format::kIQ3_XXS, 4, 4, true}, {0, 8, 1024, 2048, false, Format::kIQ2_S, 4, 2, false}, {0, 8, 1024, 2048, false, Format::kIQ3_S, 4, 2, true},
        {0, 8, 1536, 1536, false, Format::kIQ2_XXS, 3, 1, false}, {0, 8, 1536, 1536, true, Format::kIQ2_S, 5, 5, true}, {0, 8, 1536, 1536, true, Format::kIQ3_S, 5, 5, true},
        {0, 8, 1536, 1536, true, Format::kIQ3_XXS, 5, 5, true}, {0, 8, 2048, 512, true, Format::kIQ2_S, 4, 4, true}, {0, 8, 2048, 512, true, Format::kIQ3_S, 5, 5, true},
        {0, 8, 2304, 5120, false, Format::kIQ2_S, 3, 1, true}, {0, 8, 2304, 5120, false, Format::kIQ2_XXS, 3, 1, true}, {0, 8, 2304, 5120, false, Format::kIQ3_S, 3, 1, true},
        {0, 8, 3072, 1536, false, Format::kIQ2_S, 3, 1, true}, {0, 8, 3072, 1536, false, Format::kIQ2_XXS, 3, 1, false}, {0, 8, 3072, 1536, false, Format::kIQ3_S, 3, 1, false},
        {0, 8, 3072, 1536, false, Format::kIQ3_XXS, 3, 1, false}, {0, 8, 4096, 768, false, Format::kIQ2_S, 4, 1, false}, {0, 8, 4096, 768, false, Format::kIQ2_XS, 4, 1, true},
        {0, 8, 4096, 768, false, Format::kIQ2_XXS, 4, 1, true}, {0, 8, 4096, 768, false, Format::kIQ3_S, 4, 1, true}, {0, 8, 4096, 768, false, Format::kIQ3_XXS, 4, 1, true},
        {0, 8, 4608, 5120, false, Format::kIQ2_S, 3, 1, true}, {0, 8, 4608, 5120, false, Format::kIQ2_XXS, 4, 2, true}, {0, 8, 4608, 5120, false, Format::kIQ3_S, 4, 2, true},
        {0, 8, 5120, 2304, true, Format::kIQ2_S, 4, 2, true}, {0, 8, 5120, 2304, true, Format::kIQ2_XXS, 6, 3, true}, {0, 8, 5120, 2304, true, Format::kIQ3_S, 3, 3, true},
        {1, 4, 3072, 1536, false, Format::kIQ3_XXS, 3, 1, false}, {1, 4, 4096, 768, false, Format::kIQ3_XXS, 3, 1, false}, {1, 8, 768, 4096, true, Format::kIQ2_S, 4, 4, true},
        {1, 8, 768, 4096, true, Format::kIQ2_XS, 5, 5, true}, {1, 8, 768, 4096, true, Format::kIQ2_XXS, 5, 5, true}, {1, 8, 768, 4096, true, Format::kIQ3_S, 5, 5, true},
        {1, 8, 768, 4096, true, Format::kIQ3_XXS, 4, 4, true}, {1, 8, 1024, 2048, false, Format::kIQ2_S, 4, 1, false}, {1, 8, 1024, 2048, false, Format::kIQ3_S, 2, 1, true},
        {1, 8, 1536, 1536, false, Format::kIQ2_XXS, 4, 1, true}, {1, 8, 1536, 1536, true, Format::kIQ2_S, 6, 3, false}, {1, 8, 1536, 1536, true, Format::kIQ3_S, 6, 3, true},
        {1, 8, 1536, 1536, true, Format::kIQ3_XXS, 3, 3, true}, {1, 8, 2048, 512, true, Format::kIQ2_S, 3, 3, true}, {1, 8, 2048, 512, true, Format::kIQ3_S, 4, 4, true},
        {1, 8, 2304, 5120, false, Format::kIQ2_S, 2, 1, true}, {1, 8, 2304, 5120, false, Format::kIQ2_XXS, 4, 1, true}, {1, 8, 2304, 5120, false, Format::kIQ3_S, 4, 1, true},
        {1, 8, 3072, 1536, false, Format::kIQ2_S, 4, 1, false}, {1, 8, 3072, 1536, false, Format::kIQ2_XXS, 3, 1, false}, {1, 8, 3072, 1536, false, Format::kIQ3_S, 3, 1, false},
        {1, 8, 3072, 1536, false, Format::kIQ3_XXS, 4, 1, true}, {1, 8, 4096, 768, false, Format::kIQ2_S, 4, 1, false}, {1, 8, 4096, 768, false, Format::kIQ2_XS, 4, 1, true},
        {1, 8, 4096, 768, false, Format::kIQ2_XXS, 4, 1, true}, {1, 8, 4096, 768, false, Format::kIQ3_S, 4, 1, true}, {1, 8, 4096, 768, false, Format::kIQ3_XXS, 3, 1, false},
        {1, 8, 4608, 5120, false, Format::kIQ2_S, 3, 1, true}, {1, 8, 4608, 5120, false, Format::kIQ2_XXS, 3, 1, false}, {1, 8, 4608, 5120, false, Format::kIQ3_S, 3, 1, false},
        {1, 8, 5120, 2304, true, Format::kIQ2_S, 3, 3, true}, {1, 8, 5120, 2304, true, Format::kIQ2_XXS, 4, 1, true}, {1, 8, 5120, 2304, true, Format::kIQ3_S, 4, 1, true},
        {2, 4, 3072, 1536, false, Format::kIQ3_XXS, 3, 1, false}, {2, 4, 4096, 768, false, Format::kIQ3_XXS, 3, 1, false}, {2, 8, 768, 4096, true, Format::kIQ2_S, 4, 4, true},
        {2, 8, 768, 4096, true, Format::kIQ2_XS, 5, 5, true}, {2, 8, 768, 4096, true, Format::kIQ2_XXS, 5, 5, true}, {2, 8, 768, 4096, true, Format::kIQ3_S, 5, 5, true},
        {2, 8, 768, 4096, true, Format::kIQ3_XXS, 4, 4, true}, {2, 8, 1024, 2048, false, Format::kIQ2_S, 2, 2, false}, {2, 8, 1024, 2048, false, Format::kIQ3_S, 4, 2, true},
        {2, 8, 1536, 1536, false, Format::kIQ2_XXS, 4, 1, true}, {2, 8, 1536, 1536, true, Format::kIQ2_S, 6, 3, false}, {2, 8, 1536, 1536, true, Format::kIQ3_S, 6, 3, true},
        {2, 8, 1536, 1536, true, Format::kIQ3_XXS, 3, 3, true}, {2, 8, 2048, 512, true, Format::kIQ2_S, 2, 2, false}, {2, 8, 2048, 512, true, Format::kIQ3_S, 2, 2, true},
        {2, 8, 2304, 5120, false, Format::kIQ2_S, 3, 1, false}, {2, 8, 2304, 5120, false, Format::kIQ2_XXS, 3, 1, false}, {2, 8, 2304, 5120, false, Format::kIQ3_S, 3, 1, false},
        {2, 8, 3072, 1536, false, Format::kIQ2_S, 3, 1, false}, {2, 8, 3072, 1536, false, Format::kIQ2_XXS, 3, 1, false}, {2, 8, 3072, 1536, false, Format::kIQ3_S, 3, 1, false},
        {2, 8, 3072, 1536, false, Format::kIQ3_XXS, 3, 1, false}, {2, 8, 4096, 768, false, Format::kIQ2_S, 3, 1, false}, {2, 8, 4096, 768, false, Format::kIQ2_XS, 3, 1, false},
        {2, 8, 4096, 768, false, Format::kIQ2_XXS, 3, 1, false}, {2, 8, 4096, 768, false, Format::kIQ3_S, 3, 1, false}, {2, 8, 4096, 768, false, Format::kIQ3_XXS, 3, 1, false},
        {2, 8, 4608, 5120, false, Format::kIQ2_S, 3, 1, false}, {2, 8, 4608, 5120, false, Format::kIQ2_XXS, 3, 1, false}, {2, 8, 4608, 5120, false, Format::kIQ3_S, 3, 1, false},
        {2, 8, 5120, 2304, true, Format::kIQ2_S, 4, 1, false}, {2, 8, 5120, 2304, true, Format::kIQ2_XXS, 4, 1, true}, {2, 8, 5120, 2304, true, Format::kIQ3_S, 2, 1, true},
        {3, 4, 3072, 1536, false, Format::kIQ3_XXS, 3, 1, false}, {3, 4, 4096, 768, false, Format::kIQ3_XXS, 3, 1, false}, {3, 8, 768, 4096, true, Format::kIQ2_S, 4, 2, true},
        {3, 8, 768, 4096, true, Format::kIQ2_XS, 5, 5, true}, {3, 8, 768, 4096, true, Format::kIQ2_XXS, 5, 5, true}, {3, 8, 768, 4096, true, Format::kIQ3_S, 5, 5, true},
        {3, 8, 768, 4096, true, Format::kIQ3_XXS, 4, 2, true}, {3, 8, 1024, 2048, false, Format::kIQ2_S, 2, 1, false}, {3, 8, 1024, 2048, false, Format::kIQ3_S, 4, 1, true},
        {3, 8, 1536, 1536, false, Format::kIQ2_XXS, 3, 1, false}, {3, 8, 1536, 1536, true, Format::kIQ2_S, 3, 3, false}, {3, 8, 1536, 1536, true, Format::kIQ3_S, 6, 3, true},
        {3, 8, 1536, 1536, true, Format::kIQ3_XXS, 3, 3, true}, {3, 8, 2048, 512, true, Format::kIQ2_S, 4, 1, true}, {3, 8, 2048, 512, true, Format::kIQ3_S, 4, 4, true},
        {3, 8, 2304, 5120, false, Format::kIQ2_S, 2, 1, false}, {3, 8, 2304, 5120, false, Format::kIQ2_XXS, 4, 1, true}, {3, 8, 2304, 5120, false, Format::kIQ3_S, 2, 1, true},
        {3, 8, 3072, 1536, false, Format::kIQ2_S, 3, 1, false}, {3, 8, 3072, 1536, false, Format::kIQ2_XXS, 3, 1, false}, {3, 8, 3072, 1536, false, Format::kIQ3_S, 3, 1, false},
        {3, 8, 3072, 1536, false, Format::kIQ3_XXS, 3, 1, false}, {3, 8, 4096, 768, false, Format::kIQ2_S, 3, 1, false}, {3, 8, 4096, 768, false, Format::kIQ2_XS, 3, 1, false},
        {3, 8, 4096, 768, false, Format::kIQ2_XXS, 3, 1, false}, {3, 8, 4096, 768, false, Format::kIQ3_S, 3, 1, false}, {3, 8, 4096, 768, false, Format::kIQ3_XXS, 3, 1, false},
        {3, 8, 4608, 5120, false, Format::kIQ2_S, 2, 1, false}, {3, 8, 4608, 5120, false, Format::kIQ2_XXS, 4, 1, true}, {3, 8, 4608, 5120, false, Format::kIQ3_S, 2, 1, true},
        {3, 8, 5120, 2304, true, Format::kIQ2_S, 3, 1, false}, {3, 8, 5120, 2304, true, Format::kIQ2_XXS, 3, 1, false}, {3, 8, 5120, 2304, true, Format::kIQ3_S, 3, 1, false},
    };
    const int sms = card.sm_count, cards = sms >= 120 ? 0 : sms >= 60 ? 1 : sms >= 40 ? 2 : 3;
    Config c;
    c.book = book;
    c.warps = sum ? 5 : cards == 0 ? 2 : 3;
    c.split = sum ? 5 : 1;
    c.smem = sum || cards == 0;
    for (const detail::Setting& s : measured) {
        if (s.cards != cards || s.M != M || s.N != N || s.K != K || s.sum != sum || s.format != book.format) continue;
        c.warps = s.warps;
        c.split = s.split;
        c.smem = s.smem;
        c.exact_shape = sms >= 36;
        break;
    }
    if (detail::shared_bytes(book.format, c.warps, c.split, c.smem, K, experts, sum) > kMaxShared) {  // a long list: no room for the partial sums
        c.warps = 3;
        c.split = 1;
        c.exact_shape = false;
    }
    return c;
}
inline cudaError_t launch(const GroupedGemv<ActQ81>& g, const Config& c, cudaStream_t stream, bool pdl) {
    const auto bad = [](const void* p, std::size_t n) { return !p || reinterpret_cast<std::uintptr_t>(p) % n != 0; };
    const int E = g.dense ? 1 : g.experts.count;
    if ((g.dense ? bad(g.dense, 2) : bad(g.experts.ptr, 8)) || (g.experts.ids && bad(g.experts.ids, 4)) || bad(c.book.table, 16) || bad(g.x.q, 16) || bad(g.x.meta, 16) || bad(g.y, 4) || (g.gate && bad(g.gate, 4)) ||
        c.book.format == Format::kIQ4_XS || c.trigger == Trigger::kEnd || E < 1 || E > (g.sum ? kMaxList : 65535) || g.N < 1 || g.K < 256 || g.K % 256 != 0 || g.K > 1024 * single::kMaxBatches || (g.M != 4 && g.M != 8) || c.split < 1 ||
        c.warps < c.split || c.warps > kMaxWarps || c.warps % c.split != 0)
        return cudaErrorInvalidValue;
    const int units = c.warps / c.split, rows = units * kTileRows;
    const std::size_t dyn = detail::shared_bytes(c.book.format, c.warps, c.split, c.smem, g.K, E, g.sum);
    if (dyn > kMaxShared) return cudaErrorInvalidValue;
    const bool guard = pdl && c.trigger != Trigger::kStart;
    const detail::GroupParams p{g.dense ? nullptr : g.experts.ptr, g.dense ? nullptr : g.experts.ids, g.dense, c.book.table, g.x.q, g.x.meta, g.gate, g.y, c.book.unit, E, g.N, g.K / 256, c.split, c.warps, units,
                                65535u / static_cast<unsigned>(c.split) + 1u, g.shared_x, guard};
    const KernelFn kernel = single::with_format(c.book.format, [&](auto f) { return kernel_of<decltype(f)>(c, g.M, g.sum); });
    return sm120::launch(kernel, dim3((g.N + rows - 1) / rows, g.sum ? 1 : E), dim3(32 * (c.warps + guard)), dyn, stream, pdl, p);
}

}  // namespace strata::cuda::sm120::groups