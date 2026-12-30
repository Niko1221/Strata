#pragma once
// dense_m_sm120.cuh — one dense matrix times M = 2, 3, 4 or 8 activation rows on Blackwell: Q8_0 (x in 16 bits or Q8_1), BF16, F32 (x in FP32),
// and Q6_K (x in 16 bits or Q8_1) with M = 4 and 8.
// dense_sm120.cuh has kernels for M = 1, 4 and 8. For M = 2 and 3 this header takes its loads, decoders and products and adds a kernel frame of its own. For M = 4 and 8 it launches
// the kernel of dense_sm120.cuh, with settings measured for the matrices of the real models: the defaults of dense_sm120.cuh are up to 1.67x slower there.
//
//   dense_m::Config c = dense_m::default_config<ActQ16>(card, dense::Fmt::Q8_0, 2, N, K);
//   GroupedGemv<ActQ16> g{};  g.dense = weights;  g.x = {q, meta};  g.y = y;  g.M = 2;  g.N = N;  g.K = K;
//   cudaError_t e = dense_m::launch_as<dense::Fmt::Q8_0, 2>(g, c, stream, /*pdl=*/true);
//
// Weights as in dense_sm120.cuh: rows without padding, at most 4 GiB, K a multiple of 256; weights, x and meta start at multiples of 16 bytes, and the weights are readable up
// to the next multiple of 16 bytes after the end.
// PDL: weights are read before the wait, so no kernel of the chain may write them; x is read and y written after it. The trigger comes after wait and fence, which is safe for
// every reader that sm120_common.cuh allows.
// early_trigger (off by default) triggers before the own wait. It is allowed only if every later kernel executes its own wait before it reads anything that the chain has
// written since the last checkpoint. A checkpoint is a kernel that triggers after its own wait: when the next kernel starts, everything in front of the checkpoint is complete.
//
// The sum over the lanes halves the number of values that a lane holds at every step, so a weight row has a power of two of sums: with M = 3 the fourth one stays 0.
#include "dense_sm120.cuh"

namespace strata::cuda::sm120_v3::dense_m {

using dense::Fmt;

namespace detail {
struct Args {
    const std::uint8_t* weights;
    dense::Args mac;  // what the products of dense_sm120.cuh read: x, meta, K, units, levels
    float* y;
    std::uint32_t row_bytes;
    int N, K, units, tiles;
    std::uint8_t split_log2, lanes_log2;
    bool trigger_first;
};

template <class P, int M, int FR, int AHEAD, bool kLean>
__device__ __forceinline__ void dense_m_body(const Args& a) {
    constexpr int kSlots = M == 3 ? 4 : M, NV = FR * kSlots, kKeep = NV > 8 ? NV / 8 : 1;  // kKeep: most sums that one lane holds after the reduction
    extern __shared__ float part[];  // [warp][group][value], only with split > 1
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int lanes = 1 << a.lanes_log2, col = lane & (lanes - 1), group = lane >> a.lanes_log2, groups = 32 >> a.lanes_log2;
    const int split = 1 << a.split_log2, member = warp & (split - 1), team = warp >> a.split_log2, teams = (blockDim.x >> 5) >> a.split_log2;
    const int stride = split << a.lanes_log2;
    const bool triggers = !a.trigger_first && warp == 0;
    if (a.trigger_first) pdl_trigger();
    if (triggers) pdl_wait_fence_trigger();  // before this warp has a load under way

    const int tile = blockIdx.x * teams + team, n0 = (tile * groups + group) * FR;
    const bool has_work = tile < a.tiles;
    float acc[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) acc[i] = 0.0f;
    if (has_work) {
        std::uint32_t row[FR];  // byte offsets
#pragma unroll
        for (int r = 0; r < FR; ++r) row[r] = static_cast<std::uint32_t>(min(n0 + r, a.N - 1)) * a.row_bytes;
        int s = member << a.lanes_log2, u = s + col;
        typename P::W w[AHEAD][FR];
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            if (u + i * stride < a.units) {
#pragma unroll
                for (int r = 0; r < FR; ++r) P::load(w[i][r], a.weights, row[r], static_cast<std::uint32_t>(u + i * stride));
            }
        }
        if (!triggers) pdl_wait();
        while (s < a.units) {
#pragma unroll
            for (int i = 0; i < AHEAD; ++i) {
                if (s < a.units) {
                    if (P::kAllLanes || u < a.units) {
                        float sums[FR * M];
#pragma unroll
                        for (int k = 0; k < FR * M; ++k) sums[k] = acc[k / M * kSlots + k % M];
                        P::template mac<M, FR, kLean>(sums, w[i], row, a.mac, 0u, dense::opaque(static_cast<std::uint32_t>(u)));
#pragma unroll
                        for (int k = 0; k < FR * M; ++k) acc[k / M * kSlots + k % M] = sums[k];
                    }
                    if (u + AHEAD * stride < a.units) {
                        const std::uint32_t next = dense::opaque(static_cast<std::uint32_t>(u + AHEAD * stride));
#pragma unroll
                        for (int r = 0; r < FR; ++r) P::load(w[i][r], a.weights, row[r], next);
                    }
                    s += stride;
                    u += stride;
                }
            }
        }
        if (lanes == 32) dense::reduce_scatter<NV, 16>(acc, lane);
        else if (lanes == 16) dense::reduce_scatter<NV, 8>(acc, lane);
        else dense::reduce_scatter<NV, 4>(acc, lane);
    } else if (!triggers) {
        pdl_wait();
    }

    int base;
    bool owner;
    dense::result_place(NV, lanes, static_cast<int>(dense::opaque(threadIdx.x)) & 31, base, owner);
    const int keep = max(1, NV >> dense::opaque(a.lanes_log2));
    if (split > 1) {
        float* mine = part + (warp * groups + group) * NV + base;
        if (owner) {
#pragma unroll
            for (int i = 0; i < kKeep; ++i)
                if (i < keep) mine[i] = acc[i];
        }
        __syncthreads();
        if (member == 0 && owner) {
#pragma unroll
            for (int i = 0; i < kKeep; ++i) {
                if (i < keep) {
#pragma unroll 1
                    for (int k = 1; k < split; ++k) acc[i] += mine[k * groups * NV + i];
                }
            }
        }
    }
    if (member == 0 && owner && has_work) {
#pragma unroll
        for (int i = 0; i < kKeep; ++i) {
            const int r = n0 + (base + i) / kSlots, m = (base + i) & (kSlots - 1);
            if (i < keep && m < M && r < a.N) a.y[static_cast<std::size_t>(m) * a.N + r] = acc[i];
        }
    }
}
template <class P, int M, int FR, int AHEAD>
__global__ void dense_m_rows(const Args a) { dense_m_body<P, M, FR, AHEAD, false>(a); }
// At most 64 registers, for cards with few SMs: one matrix row per group of lanes, the activation rows one or two at a time.
template <class P, int M>
__global__ __maxnreg__(64) void dense_m_small(const Args a) { dense_m_body<P, M, 1, 1, (M >= 4)>(a); }
}  // namespace detail

struct Config {
    int warps = 4;      // per block, 1 to 16
    int split = 1;      // warps that share the rows of a tile: a power of two that divides `warps`
    int fat_rows = 1;   // rows per lane: 1, 2, 4
    int lane_rows = 1;  // groups of lanes with rows of their own in a warp: 1, 2, 4. A tile has fat_rows * lane_rows rows
    int ahead = 1;      // steps whose weights are under way: 1, 2
    bool plain = false; // the plain loop of dense_sm120.cuh, with lane_rows = 1: only M = 4, for BF16 and for Q8_0 with x in Q8_1
    int max_ctas = 0;   // only with plain, see dense::Config
    bool small = false; // the build with at most 64 registers per thread: fat_rows = 1, ahead = 1, not plain. Anything else is refused, never replaced by a larger build
    bool early_trigger = false;  // only with the rule for later kernels at the top
    bool exact_shape = false;    // set by default_config(): measured for this shape
};
using Kernel = void (*)(detail::Args);

// The compiled instances, nullptr for the others: fat_rows 4 with ahead 2 does not fit into the registers next to the blocks of an integer format.
template <Fmt F, int M, class Act>
inline Kernel kernel_as(int fat_rows, int ahead) {
    using P = dense::PolicyOf<F, Act>;
    if (ahead == 1) return fat_rows == 1 ? detail::dense_m_rows<P, M, 1, 1> : fat_rows == 2 ? detail::dense_m_rows<P, M, 2, 1> : fat_rows == 4 ? detail::dense_m_rows<P, M, 4, 1> : nullptr;
    if (ahead != 2) return nullptr;
    if constexpr (!P::kInteger) {
        if (fat_rows == 4) return detail::dense_m_rows<P, M, 4, 2>;
    }
    return fat_rows == 1 ? detail::dense_m_rows<P, M, 1, 2> : fat_rows == 2 ? detail::dense_m_rows<P, M, 2, 2> : nullptr;
}

// M = 4 and 8: the kernel of dense_sm120.cuh behind a configuration, or nullptr.
template <Fmt F, class Act, int M = 4>
inline dense::Kernel kernel_4(const Config& c) {
    dense::Config d;
    d.fat_rows = c.fat_rows;
    d.ahead = c.ahead;
    if (!c.plain) return dense::pick_rows<dense::PolicyOf<F, Act>, M>(c.fat_rows, c.ahead);
    if constexpr (F == Fmt::BF16) return dense::pick_plain_rows<dense::PlainBf16, M>(d);
    else if constexpr (F == Fmt::Q8_0 && std::is_same<Act, ActQ81>::value) return dense::pick_plain_rows<dense::PlainQ80Q81, M>(d);
    else return nullptr;
}

// Returns an error, and launches nothing, for anything but one matrix with this M, and for a bad configuration or alignment.
template <Fmt F, int M, class Act>
inline cudaError_t launch_as(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    static_assert(M == 2 || M == 3 || M == 4 || M == 8, "M is 2, 3, 4 or 8; M = 1: dense_sm120.cuh");
    static_assert(F != Fmt::Q6_K || M >= 4, "Q6_K: M is 4 or 8");
    static_assert(F == Fmt::Q8_0 || F == Fmt::Q6_K ? !std::is_same<Act, ActF32>::value : (F == Fmt::BF16 || F == Fmt::F32) && std::is_same<Act, ActF32>::value, "Q8_0 and Q6_K: ActQ16 or ActQ81; BF16 and F32: ActF32");
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    if (M >= 4 && !c.small) {
      if constexpr (M >= 4) {
        if (g.M != M || g.sum || bad(g.dense) || !g.y) return cudaErrorInvalidValue;
        dense::Config d;
        d.fmt = F;
        d.warps = c.warps;
        d.split = c.split;
        d.fat_rows = c.fat_rows;
        d.lane_rows = c.lane_rows;
        d.ahead = c.ahead;
        d.plain = c.plain;
        d.max_ctas = c.max_ctas;
        if (c.early_trigger) d.order = dense::Order::kSolo;
        GroupedGemv<Act> one = g;
        one.experts.count = 1;
        return dense::launch_instance(kernel_4<F, Act, M>(c), one, d, stream, pdl);
      }
    }
    if (c.plain || (c.small && (c.fat_rows != 1 || c.ahead != 1))) return cudaErrorInvalidValue;
    const int split_log2 = dense::log2_of(c.split), group_log2 = c.lane_rows >= 1 && c.lane_rows <= 4 ? dense::log2_of(c.lane_rows) : -1;
    Kernel kernel = nullptr;
    if (c.small) kernel = detail::dense_m_small<dense::PolicyOf<F, Act>, M>;
    else if constexpr (M < 4) kernel = kernel_as<F, M, Act>(c.fat_rows, c.ahead);
    if (!kernel || split_log2 < 0 || group_log2 < 0 || c.warps < 1 || c.warps > 16 || c.warps % c.split != 0) return cudaErrorInvalidValue;
    if (g.M != M || g.sum || bad(g.dense) || !g.y || g.N < 1 || g.K < 256 || g.K % 256 != 0 || dense::row_bytes(F, g.K) * static_cast<std::size_t>(g.N) >= (static_cast<std::size_t>(1) << 32)) return cudaErrorInvalidValue;
    detail::Args a{};
    a.weights = g.dense;
    if constexpr (std::is_same<Act, ActF32>::value) {
        a.mac.x = g.x.x;
    } else {
        a.mac.x = g.x.q;
        a.mac.meta = g.x.meta;
        if (bad(g.x.meta)) return cudaErrorInvalidValue;
    }
    if (bad(a.mac.x)) return cudaErrorInvalidValue;
    a.y = g.y;
    a.row_bytes = static_cast<std::uint32_t>(dense::row_bytes(F, g.K));
    a.N = g.N;
    a.K = a.mac.K = g.K;
    a.units = a.mac.units = g.K / (dense::is_float(F) ? 8 : 32);
    const int tile_rows = c.lane_rows * c.fat_rows, teams = c.warps / c.split;
    a.tiles = (g.N + tile_rows - 1) / tile_rows;
    a.split_log2 = static_cast<std::uint8_t>(split_log2);
    a.lanes_log2 = static_cast<std::uint8_t>(5 - group_log2);
    a.trigger_first = c.early_trigger || !pdl;
    const std::size_t smem = c.split > 1 ? sizeof(float) * static_cast<std::size_t>(c.warps) * tile_rows * (M == 3 ? 4 : M) : 0;
    return sm120_v3::launch(kernel, dim3(static_cast<unsigned>((a.tiles + teams - 1) / teams)), dim3(static_cast<unsigned>(32 * c.warps)), smem, stream, pdl, a);
}

// Measured on an RTX 5090 (170 SMs) and an RTX 5070 (48 SMs), linked launches, safe trigger (test_bench_dense_m.cu). exact_shape is true for these shapes on cards with these
// SM counts. Everything else starts from the measured shape with the most similar number of weights, from the RTX 5090 for 100 SMs and more, else from the RTX 5070; then the
// split follows the number of rows, so that a small matrix still gives every SM something to do. For BF16 and F32 with M = 4 dense_sm120.cuh has good defaults of its own
// (within 10% of the best setting for all measured shapes): they serve what is not measured here.
enum class X : std::uint8_t { kF32, kQ81, kQ16 };
struct Measured {
    Fmt format;
    X x;
    bool big;  // RTX 5090 or RTX 5070
    int M, N, K;
    unsigned char warps, split, fat_rows, lane_rows, ahead;
    bool plain;
};
inline constexpr Measured kMeasured[] = {
    // ---- written by make_defaults.py: dense_m ----
    {Fmt::BF16, X::kF32, true, 2, 1024, 3072, 16, 8, 1, 2, 2, false},
    {Fmt::BF16, X::kF32, true, 2, 576, 3072, 16, 8, 2, 2, 2, false},
    {Fmt::BF16, X::kF32, true, 2, 512, 3072, 16, 4, 2, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 2, 256, 3072, 16, 8, 1, 2, 2, false},
    {Fmt::BF16, X::kF32, true, 2, 128, 3072, 16, 4, 1, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 2, 96, 3072, 8, 4, 1, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 2, 72, 3072, 8, 4, 1, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 2, 24, 3072, 8, 4, 1, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 3, 1024, 3072, 16, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 3, 576, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 3, 512, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 3, 256, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 3, 128, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 3, 96, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 3, 72, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 3, 24, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 4, 120832, 3072, 4, 1, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, true, 4, 16384, 1024, 4, 1, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, true, 4, 8192, 1024, 4, 1, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, true, 4, 1536, 3072, 8, 4, 2, 1, 2, false},
    {Fmt::BF16, X::kF32, true, 4, 3072, 1536, 4, 4, 4, 1, 1, false},
    {Fmt::BF16, X::kF32, true, 4, 1024, 3072, 8, 8, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, true, 4, 2048, 1024, 8, 2, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, true, 4, 576, 3072, 8, 4, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, true, 4, 512, 3072, 8, 4, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, true, 4, 256, 3072, 8, 4, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, true, 4, 128, 3072, 8, 8, 4, 1, 1, true},
    {Fmt::BF16, X::kF32, true, 4, 96, 3072, 8, 8, 4, 1, 1, true},
    {Fmt::BF16, X::kF32, false, 2, 1024, 3072, 4, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 2, 576, 3072, 16, 4, 2, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 2, 512, 3072, 16, 4, 2, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 2, 256, 3072, 16, 4, 1, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 2, 128, 3072, 16, 4, 1, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 2, 96, 3072, 16, 4, 1, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 2, 72, 3072, 8, 4, 1, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 2, 24, 3072, 8, 4, 1, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 3, 1024, 3072, 4, 4, 4, 1, 1, false},
    {Fmt::BF16, X::kF32, false, 3, 576, 3072, 8, 4, 2, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 3, 512, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 3, 256, 3072, 16, 8, 4, 2, 2, false},
    {Fmt::BF16, X::kF32, false, 3, 128, 3072, 8, 8, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 3, 96, 3072, 8, 8, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 3, 72, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 3, 24, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 4, 120832, 3072, 16, 4, 2, 1, 1, true},
    {Fmt::BF16, X::kF32, false, 4, 16384, 1024, 4, 1, 2, 1, 1, true},
    {Fmt::BF16, X::kF32, false, 4, 8192, 1024, 16, 1, 2, 1, 1, true},
    {Fmt::BF16, X::kF32, false, 4, 1536, 3072, 4, 2, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, false, 4, 3072, 1536, 16, 1, 2, 1, 1, true},
    {Fmt::BF16, X::kF32, false, 4, 1024, 3072, 4, 2, 2, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 4, 2048, 1024, 8, 1, 2, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 4, 576, 3072, 4, 4, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, false, 4, 512, 3072, 4, 4, 2, 1, 2, false},
    {Fmt::BF16, X::kF32, false, 4, 256, 3072, 8, 8, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, false, 4, 128, 3072, 8, 8, 4, 1, 2, true},
    {Fmt::BF16, X::kF32, false, 4, 96, 3072, 8, 8, 4, 1, 2, true},
    {Fmt::F32, X::kF32, true, 2, 512, 3072, 16, 8, 2, 2, 2, false},
    {Fmt::F32, X::kF32, true, 3, 512, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::F32, X::kF32, true, 4, 512, 3072, 16, 8, 4, 1, 2, false},
    {Fmt::F32, X::kF32, false, 2, 512, 3072, 8, 4, 1, 1, 1, false},
    {Fmt::F32, X::kF32, false, 3, 512, 3072, 16, 4, 4, 1, 2, false},
    {Fmt::F32, X::kF32, false, 4, 512, 3072, 8, 4, 4, 1, 2, false},
    {Fmt::Q8_0, X::kQ16, true, 2, 12288, 3072, 2, 2, 2, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 2, 3072, 12288, 4, 4, 2, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 2, 4096, 3072, 4, 2, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 2, 3072, 4096, 4, 4, 2, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 2, 768, 3072, 8, 4, 2, 1, 2, false},
    {Fmt::Q8_0, X::kQ16, true, 2, 3072, 768, 16, 1, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 3, 12288, 3072, 2, 2, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 3, 3072, 12288, 4, 4, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 3, 4096, 3072, 8, 1, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 3, 3072, 4096, 4, 4, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 3, 768, 3072, 8, 8, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 3, 3072, 768, 8, 1, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 16384, 3072, 4, 2, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 3072, 16384, 4, 4, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 12288, 3072, 4, 1, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 3072, 12288, 4, 4, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 8192, 3072, 8, 1, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 3072, 8192, 4, 4, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 4096, 3072, 8, 1, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 3072, 4096, 4, 4, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 768, 3072, 16, 8, 2, 2, 2, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 3072, 768, 8, 1, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 260, 8192, 16, 16, 2, 2, 2, false},
    {Fmt::Q8_0, X::kQ16, true, 4, 8192, 256, 8, 1, 4, 4, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 2, 12288, 3072, 16, 2, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 2, 3072, 12288, 16, 4, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 2, 4096, 3072, 4, 2, 2, 4, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 2, 3072, 4096, 2, 2, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 2, 768, 3072, 4, 2, 1, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 2, 3072, 768, 4, 2, 1, 4, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 3, 12288, 3072, 4, 1, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 3, 3072, 12288, 2, 2, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 3, 4096, 3072, 4, 1, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 3, 3072, 4096, 8, 1, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 3, 768, 3072, 8, 2, 2, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 3, 3072, 768, 4, 1, 2, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 16384, 3072, 4, 1, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 3072, 16384, 4, 2, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 12288, 3072, 4, 1, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 3072, 12288, 4, 4, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 8192, 3072, 4, 1, 4, 4, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 3072, 8192, 4, 2, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 3072, 4096, 8, 1, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 4096, 3072, 4, 1, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 768, 3072, 4, 2, 2, 1, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 3072, 768, 4, 1, 2, 2, 1, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 260, 8192, 8, 4, 2, 1, 2, false},
    {Fmt::Q8_0, X::kQ16, false, 4, 8192, 256, 2, 1, 4, 4, 1, false},
    {Fmt::Q8_0, X::kQ81, true, 2, 12288, 3072, 4, 4, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ81, true, 2, 3072, 12288, 8, 4, 2, 1, 1, false},
    {Fmt::Q8_0, X::kQ81, true, 2, 4096, 3072, 2, 2, 1, 2, 2, false},
    {Fmt::Q8_0, X::kQ81, true, 2, 3072, 4096, 4, 4, 2, 2, 1, false},
    {Fmt::Q8_0, X::kQ81, true, 3, 12288, 3072, 2, 2, 2, 1, 2, false},
    {Fmt::Q8_0, X::kQ81, true, 3, 3072, 12288, 8, 4, 2, 1, 1, false},
    {Fmt::Q8_0, X::kQ81, true, 3, 4096, 3072, 4, 4, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ81, true, 3, 3072, 4096, 4, 4, 2, 2, 1, false},
    {Fmt::Q8_0, X::kQ81, true, 4, 260, 8192, 16, 16, 4, 1, 1, true},
    {Fmt::Q8_0, X::kQ81, true, 4, 8192, 256, 8, 1, 4, 4, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 2, 12288, 3072, 4, 1, 1, 1, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 2, 3072, 12288, 8, 4, 1, 1, 2, false},
    {Fmt::Q8_0, X::kQ81, false, 2, 4096, 3072, 8, 4, 2, 4, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 2, 3072, 4096, 8, 1, 4, 1, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 2, 768, 3072, 4, 2, 1, 1, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 2, 3072, 768, 8, 1, 1, 2, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 3, 12288, 3072, 8, 4, 1, 4, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 3, 3072, 12288, 16, 8, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 3, 4096, 3072, 8, 4, 2, 4, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 3, 3072, 4096, 2, 2, 4, 2, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 3, 768, 3072, 4, 2, 1, 1, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 3, 3072, 768, 4, 2, 1, 4, 1, false},
    {Fmt::Q8_0, X::kQ81, false, 4, 260, 8192, 4, 4, 2, 1, 2, false},
    {Fmt::Q8_0, X::kQ81, false, 4, 8192, 256, 2, 1, 4, 4, 1, false},
    // ---- end: dense_m ----
};
// The best setting with at most 64 registers per thread, measured on the RTX 5070 in the same run as the best larger one. wins: the larger one is less than 2% faster, and
// the setting in kMeasured needs more than 64; then default_config() returns this one on cards with fewer than 60 SMs.
struct Small {
    Fmt format;
    X x;
    int M, N, K;
    unsigned char warps, split, fat_rows, lane_rows, ahead;
    bool plain, small;
    bool wins;
};
inline constexpr Small kSmall[] = {
    // ---- written by make_defaults.py: dense_m small ----
    {Fmt::BF16, X::kF32, 2, 512, 3072, 16, 4, 2, 1, 2, false, false, false},
    {Fmt::BF16, X::kF32, 2, 256, 3072, 16, 4, 1, 1, 2, false, false, false},
    {Fmt::BF16, X::kF32, 3, 512, 3072, 8, 4, 2, 1, 2, false, false, false},
    {Fmt::BF16, X::kF32, 3, 256, 3072, 4, 4, 2, 1, 2, false, false, false},
    {Fmt::BF16, X::kF32, 4, 120832, 3072, 8, 4, 2, 1, 1, true, false, false},
    {Fmt::BF16, X::kF32, 4, 16384, 1024, 4, 1, 2, 1, 1, true, false, false},
    {Fmt::F32, X::kF32, 2, 512, 3072, 8, 4, 1, 1, 1, false, false, false},
    {Fmt::F32, X::kF32, 3, 512, 3072, 16, 4, 2, 1, 2, false, false, false},
    {Fmt::Q6_K, X::kQ16, 4, 248320, 2048, 4, 1, 1, 4, 1, false, true, false},
    {Fmt::Q6_K, X::kQ16, 4, 2048, 4096, 8, 4, 1, 2, 1, false, true, false},
    {Fmt::Q6_K, X::kQ16, 8, 248320, 2048, 4, 1, 1, 4, 1, false, true, false},
    {Fmt::Q6_K, X::kQ16, 8, 2048, 4096, 4, 4, 1, 2, 1, false, true, false},
    {Fmt::Q6_K, X::kQ81, 4, 248320, 2048, 4, 1, 1, 1, 1, false, true, true},
    {Fmt::Q6_K, X::kQ81, 4, 2048, 4096, 4, 1, 1, 2, 1, false, true, false},
    {Fmt::Q6_K, X::kQ81, 8, 248320, 2048, 4, 1, 1, 4, 1, false, true, false},
    {Fmt::Q6_K, X::kQ81, 8, 2048, 4096, 8, 4, 1, 2, 1, false, true, false},
    {Fmt::Q8_0, X::kQ16, 2, 12288, 3072, 8, 1, 1, 4, 1, false, false, true},
    {Fmt::Q8_0, X::kQ16, 2, 3072, 12288, 4, 4, 1, 1, 1, false, false, true},
    {Fmt::Q8_0, X::kQ16, 2, 3072, 4096, 8, 2, 1, 4, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 2, 4096, 3072, 8, 1, 1, 1, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 2, 768, 3072, 4, 2, 1, 1, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 2, 3072, 768, 4, 2, 1, 4, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 3, 12288, 3072, 16, 1, 1, 4, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 3, 3072, 12288, 8, 2, 1, 2, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 3, 3072, 4096, 2, 2, 1, 4, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 3, 4096, 3072, 2, 1, 1, 1, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 3, 768, 3072, 2, 2, 1, 1, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 3, 3072, 768, 2, 1, 1, 2, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 16384, 3072, 2, 1, 1, 2, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 3072, 16384, 16, 2, 1, 2, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 12288, 3072, 16, 1, 1, 4, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 3072, 12288, 16, 2, 1, 2, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 8192, 3072, 8, 1, 1, 2, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 3072, 8192, 16, 2, 1, 2, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 3072, 4096, 16, 1, 1, 2, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 4096, 3072, 8, 1, 1, 1, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 768, 3072, 4, 2, 1, 1, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 3072, 768, 2, 1, 1, 2, 1, false, false, false},
    {Fmt::Q8_0, X::kQ16, 4, 260, 8192, 16, 4, 1, 1, 1, false, true, false},
    {Fmt::Q8_0, X::kQ16, 8, 260, 8192, 4, 4, 1, 2, 1, false, true, false},
    {Fmt::Q8_0, X::kQ81, 4, 260, 8192, 8, 8, 2, 1, 1, true, false, true},
    {Fmt::Q8_0, X::kQ81, 8, 260, 8192, 8, 4, 1, 1, 2, true, false, false},
    // ---- end: dense_m small ----
};
namespace detail {
template <class Act> constexpr X x_of() { return std::is_same<Act, ActF32>::value ? X::kF32 : std::is_same<Act, ActQ81>::value ? X::kQ81 : X::kQ16; }
inline const Small* small_entry(Fmt f, X x, int M, int N, int K) {
    const Small* best = nullptr;
    double off = 0.0;
    for (const Small& m : kSmall) {
        if (m.format != f || m.x != x || m.M != M) continue;
        const double a = static_cast<double>(m.N) * m.K, b = static_cast<double>(N) * K, d = (a > b ? a / b : b / a) + (m.K == K ? 0.0 : 0.25);
        if (!best || d < off) { best = &m; off = d; }
    }
    return best;
}
}  // namespace detail
// At most 64 registers per thread, for any card; meant for cards with few SMs. For a shape that was not measured the split follows the number of rows.
// small = false in the result: a build without the limit that needs at most 64 registers anyway was the fastest.
template <class Act>
inline Config small_config(const Card& card, Fmt f, int M, int N, int K) {
    const int sms = card.sm_count > 0 ? card.sm_count : 1;
    const Small* s = detail::small_entry(f, detail::x_of<Act>(), M, N, K);
    Config c;
    c.small = true;
    c.warps = 8;
    if (s) {
        c.warps = s->warps;
        c.split = s->split;
        c.fat_rows = s->fat_rows;
        c.lane_rows = s->lane_rows;
        c.ahead = s->ahead;
        c.plain = s->plain;
        c.small = s->small;
        c.exact_shape = s->N == N && s->K == K && sms == 48;
    }
    if (!c.exact_shape) {
        const int steps = K / (dense::is_float(f) ? 8 : 32) * c.lane_rows / 32, tile = c.lane_rows * c.fat_rows;
        const auto working = [&] { return static_cast<long long>((N + tile - 1) / tile) * c.split; };
        while (c.split < (c.plain ? 8 : 16) && 2 * c.split <= steps && working() < 8 * sms) c.split *= 2;
        while (c.split > 1 && (working() >= 32 * sms || c.split > steps)) c.split /= 2;
        if (c.warps < c.split) c.warps = c.split;
    }
    return c;
}
// exact_shape = false in what default_config() returns means: this shape was not measured, search a setting before you rely on it.
// measured = false: as if this shape had not been measured (for tests of the rule).
template <class Act>
inline Config default_config(const Card& card, Fmt f, int M, int N, int K, bool measured = true) {
    constexpr X x = std::is_same<Act, ActF32>::value ? X::kF32 : std::is_same<Act, ActQ81>::value ? X::kQ81 : X::kQ16;
    const int sms = card.sm_count > 0 ? card.sm_count : 1;
    const Small* few = detail::small_entry(f, x, M, N, K);
    if (measured && sms < 60 && few && few->wins && few->N == N && few->K == K) return small_config<Act>(card, f, M, N, K);
    const bool may_be_plain = M >= 4 && (f == Fmt::BF16 || (f == Fmt::Q8_0 && x == X::kQ81));
    const Measured* best = nullptr;
    double off = 0.0;
    for (int pass = 0; pass < 2 && !best; ++pass) {  // first this format, activation type and M, then any
        for (const Measured& m : kMeasured) {
            if (m.big != (sms >= 100) || (pass == 0 && (m.format != f || m.x != x || m.M != M)) || (m.plain && !may_be_plain) || (!measured && m.N == N && m.K == K)) continue;
            const double a = static_cast<double>(m.N) * m.K, b = static_cast<double>(N) * K, d = (a > b ? a / b : b / a) + (m.K == K ? 0.0 : 0.25);
            if (!best || d < off) { best = &m; off = d; }
        }
    }
    Config c;
    if (!best) return c;
    c.warps = best->warps;
    c.split = best->split;
    c.fat_rows = best->fat_rows;
    c.lane_rows = best->lane_rows;
    c.ahead = !dense::is_float(f) && best->fat_rows == 4 ? 1 : best->ahead;
    c.plain = best->plain;
    c.exact_shape = best->format == f && best->x == x && best->M == M && best->N == N && best->K == K && (sms == 170 || sms == 48);
    if (!c.exact_shape && M >= 4 && dense::is_float(f)) {
        if constexpr (std::is_same<Act, ActF32>::value) {
            const dense::Config d = dense::default_config<ActF32>(card, f, M, N, K);
            c.warps = d.warps;
            c.split = d.split;
            c.fat_rows = d.fat_rows;
            c.lane_rows = d.lane_rows;
            c.ahead = d.ahead;
            c.plain = d.plain;
            c.max_ctas = d.max_ctas;
        }
    } else if (!c.exact_shape) {
        const int steps = K / (dense::is_float(f) ? 8 : 32) * c.lane_rows / 32;  // no more warps than this can share a tile
        const auto working = [&] { return static_cast<long long>((N + c.lane_rows * c.fat_rows - 1) / (c.lane_rows * c.fat_rows)) * c.split; };  // warps with work
        const int top = !dense::is_float(f) && c.fat_rows > 1 ? 8 : 16;  // these builds need up to 168 registers: 16 warps of them do not fit on an SM
        while (c.split < top && 2 * c.split <= steps && working() < 4 * sms) c.split *= 2;
        while (c.fat_rows > 1 && working() < 2 * sms) c.fat_rows /= 2;
        while (c.split > 1 && working() >= 16 * sms) c.split /= 2;
        if (c.warps < c.split) c.warps = c.split;
        if (c.warps > top) c.warps = c.split = top < c.split ? top : c.split;
    }
    return c;
}

}  // namespace strata::cuda::sm120_v3::dense_m