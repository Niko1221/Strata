#pragma once
// q4_sm120.cuh — Q4_K and Q4_0 matrix times activation rows on Blackwell: dense or a list of experts, M = 1, 4, 8.
//
//   using namespace strata::cuda::sm120_v3;
//   Card card; query_card(&card);                                                        // once
//   GroupedGemv<ActQ81> g{};  g.dense = weights;  g.x = {q8, meta};  g.y = y;  g.M = 1;  g.N = 2304;  g.K = 5120;
//   const q4::Config c = q4::default_config(card, q4::Format::Q4_K, 1, 2304, 5120, 1, /*pdl=*/true);   // once per shape
//   cudaError_t e = q4::launch(g, c, stream, /*pdl=*/true);
//
// Activations: ActQ81 (integer dot products, the fast path), ActF32 (FP32 arithmetic throughout, for chains that must follow an FP32
// reference) and ActF32ToQ81 (M = 1: takes FP32 rows and quantises them inside the kernel, with the same result as
// act::launch_quantize() followed by the ActQ81 product, but without a second launch).
//
// Weight layout: the Q4_K and Q4_0 blocks of the lab's format contract. K is a multiple of 256, so every row starts on a 16-byte
// boundary; weights, activations and meta must be 16-byte aligned.
//
// Expert lists: a slot with ids[e] < 0 is empty. Its pointer is not read, its rows of y stay as they are (sum = false) and it adds nothing
// (sum = true; if every slot is empty, y = 0). The work of the remaining slots is spread evenly over the same grid.
//
// PDL. Dense weights are read before the wait, so the kernel in front must not write them. ids, ptr, gate and activations are read, and y is
// written, after it. Linked launches trigger after wait and fence, which is safe for every reader that sm120_common.cuh allows; one warp per block
// does it, because a fence makes its warp wait for all its loads. Launches without PDL trigger first: everything in front of them is complete.
// early_trigger triggers first in linked launches too and makes small ones faster. It is allowed only if every later kernel that reads what the
// kernel in front of this one wrote (such as shared activations) does so after its own wait. A "later reader" as described in sm120_common.cuh,
// which reads before its wait, then gets old data. pdl_order_test.cu shows it on an RTX 5090, and on an RTX 5060 Ti in one run but not
// in another: a clean test proves nothing here.
//
// Kernels. q4_rows_kernel: integer activations, dense matrices and lists of up to 32 slots; its loop comes from the lab's Wave 1 kernel (Task 05).
// q4_mma_kernel: INT8 tensor cores, dense, M = 4, 8. q4_gemv_kernel: ActF32, longer lists, and lists with ActF32ToQ81. default_config() chooses.
#include "act_quant_sm120.cuh"
#include "sm120_common.cuh"

#include <type_traits>

namespace strata::cuda::sm120_v3::q4 {

enum class Format : unsigned char { Q4_0, Q4_K };

// Like act::launch_quantize(), this needs finite activations: a NaN would disappear in the maximum of its block and leave a wrong result.
struct ActF32ToQ81 {
    const float* x;
};

constexpr int kMaxExperts = 128;  // slots of one launch
constexpr int kMaxWarps = 32;     // per block

// ============================================================================
// Weight formats
// ============================================================================
// A lane owns 32 weights: 16 bytes of nibbles. The low nibbles are half A, the high ones half B; each half meets 16 consecutive activations.
// Within a half, w = scale * nibble - off. b counts these units along a row.
//
// Both formats fill 144 bytes, nine 16-byte vectors, with 256 weights. Lane b & 7 of eight needs vector (b & 7) + 1, which no other lane loads:
// its body. It also needs a head: vector 0 in Q4_K, vector b & 7 in Q4_0. A head always shares its 32-byte sector with a body of the same
// chunk, so once the bodies have come from the memory, the heads are in the L2.
struct Raw {
    uint4 h, q;
};
__device__ __forceinline__ int body_at(int b) { return 144 * (b >> 3) + 16 * (b & 7) + 16; }
struct Unit {
    std::uint32_t q[4];
    float scale_a, scale_b, off_a, off_b;
};

__device__ __forceinline__ float half_bits(std::uint32_t v) { return __half2float(__ushort_as_half(static_cast<unsigned short>(v))); }

struct Q4K {
    static constexpr bool kTwoScales = true;   // half A and half B belong to different sub-blocks
    static __device__ __forceinline__ int first_a(int b) { return 256 * (b >> 3) + 32 * (b & 6) + 16 * (b & 1); }
    static constexpr int kHalfB = 32;  // half B starts this many activations after half A
    static __device__ __forceinline__ int head_at(int b) { return 144 * (b >> 3); }
    static __device__ __forceinline__ Unit decode(const Raw& r, int b) {
        // Sub-blocks 2 p and 2 p + 1, p = 0..3, two 6-bit fields at a time in bytes 0 and 1.
        const int shift = 8 * (b & 2);
        const std::uint32_t s = r.h.y >> shift, m = r.h.z >> shift, low = r.h.w >> shift;
        const bool upper = b & 4;
        const std::uint32_t scale = upper ? (low & 0x0F0Fu) | ((s >> 2) & 0x3030u) : s & 0x3F3Fu;
        const std::uint32_t min = upper ? ((low >> 4) & 0x0F0Fu) | ((m >> 2) & 0x3030u) : m & 0x3F3Fu;
        const float d = half_bits(r.h.x & 0xFFFFu), dmin = half_bits(r.h.x >> 16);
        return {{r.q.x, r.q.y, r.q.z, r.q.w},
                d * small_int_to_float(static_cast<int>(scale & 0xFFu)), d * small_int_to_float(static_cast<int>(scale >> 8 & 0xFFu)),
                dmin * small_int_to_float(static_cast<int>(min & 0xFFu)), dmin * small_int_to_float(static_cast<int>(min >> 8 & 0xFFu))};
    }
};

// The same blocks for M > 1. Lanes 2 i and 2 i + 1 hold the two halves of sub-blocks 2 p (low nibbles) and 2 p + 1 (high nibbles). They exchange
// 8 bytes, and each has one whole sub-block: one scale, one sum and one conversion per 32 weights and activation row instead of two.
struct Q4KPair {
    static constexpr bool kTwoScales = false;
    static __device__ __forceinline__ int first_a(int b) { return 32 * b; }
    static constexpr int kHalfB = 16;
    static __device__ __forceinline__ int head_at(int b) { return 144 * (b >> 3); }
    static __device__ __forceinline__ Unit decode(const Raw& r, int b) {
        constexpr std::uint32_t kLow = 0x0F0F0F0Fu;
        const bool odd = threadIdx.x & 1;
        const std::uint32_t w[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
        Unit u;
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
            const std::uint32_t send = odd ? (w[i] & kLow) | (w[i + 1] & kLow) << 4 : (w[i] >> 4 & kLow) | (w[i + 1] & ~kLow);
            const std::uint32_t got = __shfl_xor_sync(0xFFFFFFFFu, send, 1);
            u.q[i] = odd ? (got & kLow) | (w[i] & ~kLow) : (w[i] & kLow) | (got & kLow) << 4;
            u.q[i + 1] = odd ? (got >> 4 & kLow) | (w[i + 1] & ~kLow) : (w[i + 1] & kLow) | (got & ~kLow);
        }
        const int shift = 8 * (b & 3);
        const std::uint32_t s = r.h.y >> shift, m = r.h.z >> shift, low = r.h.w >> shift;
        const std::uint32_t scale = b & 4 ? (low & 15u) | (s >> 2 & 48u) : s & 63u, min = b & 4 ? (low >> 4 & 15u) | (m >> 2 & 48u) : m & 63u;
        u.scale_a = u.scale_b = half_bits(r.h.x & 0xFFFFu) * small_int_to_float(static_cast<int>(scale));
        u.off_a = u.off_b = half_bits(r.h.x >> 16) * small_int_to_float(static_cast<int>(min));
        return u;
    }
};

struct Q40 {    static constexpr bool kTwoScales = false;
    static __device__ __forceinline__ int first_a(int b) { return 32 * b; }
    static constexpr int kHalfB = 16;
    // Eight 18-byte blocks fill nine 16-byte vectors; block s of the eight starts 2 s bytes into vector s and ends in vector s + 1.
    static __device__ __forceinline__ int head_at(int b) { return 144 * (b >> 3) + 16 * (b & 7); }
    static __device__ __forceinline__ Unit decode(const Raw& r, int b) {
        const int s = b & 7, first = s + 1;  // the nibbles start at this 16-bit word of the 32 bytes
        const std::uint32_t dw = s & 4 ? (s & 2 ? r.h.w : r.h.z) : (s & 2 ? r.h.y : r.h.x);
        const float d = half_bits(s & 1 ? dw >> 16 : dw & 0xFFFFu);
        std::uint32_t w[8] = {r.h.x, r.h.y, r.h.z, r.h.w, r.q.x, r.q.y, r.q.z, r.q.w};
        if (first & 8) { w[0] = w[4]; w[1] = w[5]; w[2] = w[6]; w[3] = w[7]; }
        if (first & 4) { w[0] = w[2]; w[1] = w[3]; w[2] = w[4]; w[3] = w[5]; w[4] = w[6]; w[5] = w[7]; }
        if (first & 2) { w[0] = w[1]; w[1] = w[2]; w[2] = w[3]; w[3] = w[4]; w[4] = w[5]; }
        const int shift = 16 * (first & 1);
        return {{__funnelshift_rc(w[0], w[1], shift), __funnelshift_rc(w[1], w[2], shift), __funnelshift_rc(w[2], w[3], shift), __funnelshift_rc(w[3], w[4], shift)},
                d, d, 8.0f * d, 8.0f * d};
    }
};

// ============================================================================
// Small helpers
// ============================================================================
// a / b for 0 <= a < 2^22, 0 < b. The integer division of the language would compile to a conversion from float (F2I).
__device__ __forceinline__ int small_div(int a, int b) {
    int q = round_to_int(small_int_to_float(a) / small_int_to_float(b));
    return q * b > a ? q - 1 : q;
}

// acc + (32 weights) * (32 activations). a, b: the activations of the two halves; t: their Q81Metas; xs_a, xs_b: their scales, times a gate if
// there is one.
template <class F>
__device__ __forceinline__ float add_unit(const Unit& u, const uint4& a, const uint4& b, const uint4& t, float xs_a, float xs_b, int unit, float acc) {
    constexpr std::uint32_t kLow = 0x0F0F0F0Fu;
    const std::uint32_t(&w)[4] = u.q;
    const int da = dp4a_ss(w[3] & kLow, a.w, dp4a_ss(w[2] & kLow, a.z, dp4a_ss(w[1] & kLow, a.y, dp4a_ss(w[0] & kLow, a.x, 0))));
    const int db = dp4a_ss(w[3] >> 4 & kLow, b.w, dp4a_ss(w[2] >> 4 & kLow, b.z, dp4a_ss(w[1] >> 4 & kLow, b.y, dp4a_ss(w[0] >> 4 & kLow, b.x, F::kTwoScales ? 0 : da))));
    if constexpr (F::kTwoScales) {
        // A sum covers 32 activations, which two lanes share: only the first of the two subtracts the offset.
        const float first = unit & 1 ? 0.0f : 1.0f;
        const float fa = u.scale_a * small_int_to_float(da) - first * u.off_a * small_int_to_float(static_cast<int>(t.y));
        const float fb = u.scale_b * small_int_to_float(db) - first * u.off_b * small_int_to_float(static_cast<int>(t.w));
        return fmaf(xs_b, fb, fmaf(xs_a, fa, acc));
    } else if constexpr (std::is_same<F, Q40>::value) {
        return fmaf(xs_a, u.scale_a * small_int_to_float(db - 8 * static_cast<int>(t.y)), acc);
    } else {
        return fmaf(xs_a, u.scale_a * small_int_to_float(db) - u.off_a * small_int_to_float(static_cast<int>(t.y)), acc);
    }
}

// The end of the PDL prologue. If the trigger was not given first, one warp gives it after the wait: one per block is enough, and a fence
// makes its warp wait for every load under way.
__device__ __forceinline__ void wait_and_trigger(bool trigger_first, int warp) {
    pdl_wait();
    if (!trigger_first && warp == 0) {
        __threadfence();
        pdl_trigger();
    }
}

// The whole block quantises K floats: q at out, the Q81Metas at out + K. Needs a barrier afterwards. Lanes 2 i and 2 i + 1 hold one block of 32
// between them, so a lane needs registers for 16 values only.
__device__ __forceinline__ void quantise_row(const float4* src, char* out, int K) {
    const int lane = threadIdx.x & 31, count = K >> 4;
#pragma unroll 1
    for (int first = static_cast<int>(threadIdx.x) - lane; first < count; first += static_cast<int>(blockDim.x)) {
        const int at = first + lane;
        const bool live = at < count;  // idle lanes of the last warp still take part in the shuffles
        float4 v[4];
        float amax = 0.0f, inverse;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = live ? src[4 * at + i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            amax = fmaxf(amax, act::absmax4(v[i]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        Q81Meta meta{act::block_scale<std::int8_t>(amax, inverse), 0};
        std::uint32_t word[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) word[i] = act::quantize4<std::int8_t>(v[i], inverse, meta.sum);
        meta.sum += __shfl_xor_sync(0xFFFFFFFFu, meta.sum, 1);
        if (live) {
            reinterpret_cast<uint4*>(out)[at] = make_uint4(word[0], word[1], word[2], word[3]);
            if (!(lane & 1)) reinterpret_cast<Q81Meta*>(out + K)[at >> 1] = meta;
        }
    }
}

// Adds n values over groups of `lanes` neighbouring lanes, halving the number of values each lane keeps at every step. Afterwards lane i
// holds results fold_first() .. + max(1, n / lanes) - 1; if n < lanes, the lanes below n hold them all.
template <int n, int lanes>
__device__ __forceinline__ void fold(float (&v)[n], int lane) {
    int keep = n;
#pragma unroll
    for (int bit = 1; bit < lanes; bit <<= 1) {
        const bool up = lane & bit;
        if (keep > 1) {
            keep >>= 1;
#pragma unroll
            for (int i = 0; i < n / 2; ++i) {
                if (i < keep) {
                    const float mine = up ? v[i + keep] : v[i], other = up ? v[i] : v[i + keep];
                    v[i] = mine + __shfl_xor_sync(0xFFFFFFFFu, other, bit);
                }
            }
        } else {
            v[0] += __shfl_xor_sync(0xFFFFFFFFu, v[0], bit);
        }
    }
}
template <int n, int lanes>
__device__ __forceinline__ int fold_first(int lane) {
    int first = 0, keep = n;
#pragma unroll
    for (int bit = 1; bit < lanes; bit <<= 1) {
        if (keep > 1) {
            keep >>= 1;
            if (lane & bit) first += keep;
        }
    }
    return first;
}

// Moves the first kStep of the M values of each row behind the others. After M / kStep calls everything is back in place.
template <int M, int R, int kStep>
__device__ __forceinline__ void rotate(float (&v)[R * M]) {
    if constexpr (kStep < M) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float done[kStep];
#pragma unroll
            for (int i = 0; i < kStep; ++i) done[i] = v[r * M + i];
#pragma unroll
            for (int i = 0; i < M - kStep; ++i) v[r * M + i] = v[r * M + i + kStep];
#pragma unroll
            for (int i = 0; i < kStep; ++i) v[r * M + M - kStep + i] = done[i];
        }
    }
}

template <typename Act> struct GemvArgs {
    ExpertList experts;
    const std::uint8_t* dense;
    Act x;
    const float* gate;
    float* y;
    int N, K, units;         // units: K / 32
    int chunks;              // steps of one warp along a row
    int groups;              // row groups per matrix
    std::uint32_t grid_inv;  // 2^32 / grid, rounded up
    int log2_warps;
    bool shared_x, trigger_first;
};

struct ExpertRef {
    const std::uint8_t* weights;
    int slot;
};

// ============================================================================
// One kernel for all cases
// ============================================================================
// A warp works on kSpread * R rows at a time: its lanes form kSpread groups with one row each, and every lane holds R rows. The rows of a
// group share the activation loads (kSpread: the hardware merges them; R: they stay in registers). A chunk is 1024 / kSpread weights per row.
//
// Every block gets an even share of all row groups, and every warp an even share of its block's chunks, so the grid can be any multiple of
// the SM count. A row group that is cut between warps is put together in shared memory in a fixed order, so results are reproducible.
template <class F, class Act, int M, int R, int kSpread, bool kSum, int kRegs>
__global__ __maxnreg__(kRegs) void q4_gemv_kernel(const GemvArgs<Act> a) {
    constexpr bool kQuantise = std::is_same<Act, ActF32ToQ81>::value, kFloat = std::is_same<Act, ActF32>::value;
    constexpr int kLanes = 32 / kSpread, kOut = R * M, kRows = kSpread * R;
    constexpr int kDepth = M == 1 ? 2 : 1;  // chunks whose weights a warp has loaded or under way; more than two did not pay
    extern __shared__ uint4 q4_smem_x[];  // ActF32ToQ81: q, then meta, for each activation row this block needs
    __shared__ float part[2][kMaxWarps][kSpread * kOut];
    __shared__ ExpertRef list[kMaxExperts];
    __shared__ std::uint32_t masks[kMaxExperts / 32];
    __shared__ int active_again;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sub = lane & (kLanes - 1), spread = lane / kLanes;
    const bool dense = a.dense != nullptr;
    if (a.trigger_first) pdl_trigger();

    int active = 1;           // experts with work
    int lo = 0, hi = 0;       // row groups of this block, counted over all active experts unless kSum
    int per_group = 0;        // chunks per row group
    int p0 = 0, p1 = 0;       // chunks of this warp, counted from the start of row group lo
    const auto warp_start = [&](int w) { return static_cast<int>(static_cast<std::uint32_t>(w * ((hi - lo) * per_group)) >> a.log2_warps); };
    const auto split = [&] {
        const int total = kSum ? a.groups : active * a.groups;
        const auto bound = [&](std::uint32_t i) { return i == gridDim.x ? total : static_cast<int>(__umulhi(i * static_cast<std::uint32_t>(total), a.grid_inv)); };
        lo = bound(blockIdx.x);
        hi = bound(blockIdx.x + 1);
        per_group = kSum ? active * a.chunks : a.chunks;
        p0 = warp_start(warp);
        p1 = warp_start(warp + 1);
    };

    // Where a warp is: chunk c of row group g of active expert k.
    struct Pos { int k, g, c; };
    const auto position = [&](int p) {
        const int j = small_div(p, per_group), rest = p - j * per_group;
        Pos s{0, lo + j, rest};
        if (kSum) {
            s.k = small_div(rest, a.chunks);
            s.c = rest - s.k * a.chunks;
        } else if (!dense) {
            s.k = small_div(lo + j, a.groups);
            s.g = lo + j - s.k * a.groups;
        }
        return s;
    };
    const auto advance = [&](Pos& s) {
        if (++s.c < a.chunks) return;
        s.c = 0;
        if constexpr (kSum) {
            if (++s.k == active) { s.k = 0; ++s.g; }
        } else {
            if (++s.g == a.groups) { s.g = 0; ++s.k; }
        }
    };
    const auto unit_of = [&](const Pos& s, bool& live) {  // lanes past the end of a row read unit 0 again and count it with weight 0
        const int b = kLanes * s.c + sub;
        live = b < a.units;
        return live ? b : 0;
    };
    const auto stage = [&](uint4 (&to)[R], const Pos& s, auto offset) {
        const std::uint8_t* base = dense ? a.dense : list[s.k].weights;
        bool live;
        const int at = offset(unit_of(s, live));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(s.g * kRows + spread + kSpread * r, a.N - 1);
            to[r] = load_stream16(base + static_cast<std::size_t>(row) * static_cast<std::size_t>((a.units >> 3) * 144) + at);
        }
    };
    const auto stage_head = [&](uint4 (&to)[R], const Pos& s) { stage(to, s, [](int b) { return F::head_at(b); }); };
    const auto stage_body = [&](uint4 (&to)[R], const Pos& s) { stage(to, s, [](int b) { return body_at(b); }); };

    // The bodies of kDepth chunks and the heads of up to two are loaded or on their way.
    uint4 body[kDepth][R], head[kDepth > 1 ? 2 : 1][R];
    const auto stage_first = [&] {
        if (p0 >= p1) return;
        Pos s = position(p0);
        stage_head(head[0], s);
#pragma unroll
        for (int d = 0; d < kDepth; ++d) {
            if (p0 + d < p1) stage_body(body[d], s);
            advance(s);
        }
    };
    if (dense) {
        split();
        stage_first();  // on its way while the kernel in front finishes
    }
    wait_and_trigger(a.trigger_first, warp);
    if (!dense) {
        // The slots that are not empty, in slot order.
        const int count = a.experts.count;
#pragma unroll 1
        for (int first = 0; first < count; first += static_cast<int>(blockDim.x)) {
            const int e = first + static_cast<int>(threadIdx.x);
            const int id = e < count ? a.experts.ids[e] : -1;
            const std::uint32_t mask = __ballot_sync(0xFFFFFFFFu, id >= 0);
            if (lane == 0 && e < kMaxExperts) masks[e >> 5] = mask;
            if (id >= 0) list[e] = {a.experts.ptr[id], e};
        }
        __syncthreads();
        active = 0;
#pragma unroll 1
        for (int w = 0; w < (count + 31) >> 5; ++w) active += __popc(masks[w]);
        if (active < count) {  // close the gaps; a slot only ever moves down, so nobody overwrites what a later round still has to read
#pragma unroll 1
            for (int first = 0; first < count; first += static_cast<int>(blockDim.x)) {
                const int e = first + static_cast<int>(threadIdx.x);
                const bool live = e < count && (masks[e >> 5] >> (e & 31) & 1u);
                const ExpertRef mine = live ? list[e] : ExpertRef{nullptr, 0};
                __syncthreads();
                if (live) {
                    int to = __popc(masks[e >> 5] & ((1u << (e & 31)) - 1u));
#pragma unroll 1
                    for (int w = 0; w < e >> 5; ++w) to += __popc(masks[w]);
                    list[to] = mine;
                }
                __syncthreads();
            }
        }
        split();
        stage_first();
        if (kSum && active == 0) {
#pragma unroll 1
            for (int i = static_cast<int>(threadIdx.x); i < (hi - lo) * kRows * M; i += static_cast<int>(blockDim.x)) {
                const int row = lo * kRows + i / M;
                if (row < a.N) a.y[static_cast<std::size_t>(i % M) * a.N + row] = 0.0f;
            }
        }
    }

    // First activation row held in shared memory, in units of active experts.
    const int x_first = !kQuantise || a.shared_x || dense || kSum || hi <= lo ? 0 : small_div(lo, a.groups);
    const int x_bytes = a.K + (a.K >> 2);
    if constexpr (kQuantise) {
        const int rows = hi <= lo ? 0 : a.shared_x || dense ? 1 : kSum ? active : small_div(hi - 1, a.groups) - x_first + 1;
#pragma unroll 1
        for (int row = 0; row < rows; ++row) {
            const int slot = a.shared_x || dense ? 0 : list[x_first + row].slot;
            const float4* src = reinterpret_cast<const float4*>(a.x.x + static_cast<std::size_t>(slot) * a.K);
            char* out = reinterpret_cast<char*>(q4_smem_x) + row * x_bytes;
            quantise_row(src, out, a.K);
        }
        __syncthreads();
    }

    // acc += this chunk
    float acc[kOut];
    const auto accumulate = [&](const Pos& s) {
        bool live;
        const int b = unit_of(s, live), xa = F::first_a(b);
        const int slot = dense ? 0 : list[s.k].slot, x_row = a.shared_x ? 0 : slot * M;
        Unit u[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            u[r] = F::decode({head[0][r], body[0][r]}, b);
            if (!live) u[r].scale_a = u[r].scale_b = u[r].off_a = u[r].off_b = 0.0f;
        }
        // Offsets from the uniform base pointers are 32 bits wide: one register per address instead of two.
        const std::uint32_t x_at = static_cast<std::uint32_t>(x_row) * static_cast<std::uint32_t>(a.K) + static_cast<std::uint32_t>(xa);
        if constexpr (kFloat) {
            constexpr int kStep = M == 8 && kSum ? 4 : M;    // activation rows at a time, as below
            constexpr int kUnroll = M == 1 ? 8 : 1;  // a real loop for M > 1, so that only kStep loads are under way at a time
#pragma unroll 1
            for (int m0 = 0; m0 < M; m0 += kStep) {
            float sum[R * kStep];  // this chunk only if a gate still has to be applied, else everything so far
#pragma unroll
            for (int i = 0; i < R * kStep; ++i) sum[i] = kSum ? 0.0f : acc[i];
#pragma unroll kUnroll
            for (int j = 0; j < 8; ++j) {
                float w[R][4];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    std::uint32_t(&q)[4] = u[r].q;
                    const std::uint32_t n = q[0] & 0x0F0F0F0Fu, swapped = (q[0] >> 4 & 0x0F0F0F0Fu) | n << 4;
                    q[0] = q[1]; q[1] = q[2]; q[2] = q[3]; q[3] = swapped;  // the high nibbles follow after four steps; after eight all is as before
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float f = __uint_as_float(__byte_perm(n, kRoundBiasBits, 0x7650u + static_cast<unsigned>(i))) - kRoundBias;
                        w[r][i] = fmaf(f, j < 4 ? u[r].scale_a : u[r].scale_b, j < 4 ? -u[r].off_a : -u[r].off_b);
                    }
                }
                const std::uint32_t at = x_at + static_cast<std::uint32_t>(4 * j + (j < 4 ? 0 : F::kHalfB - 16));
#pragma unroll
                for (int k = 0; k < kStep; ++k) {
                    const float4 v = *reinterpret_cast<const float4*>(reinterpret_cast<const char*>(a.x.x) + static_cast<std::size_t>(4u * (at + static_cast<std::uint32_t>((m0 + k) * a.K))));
#pragma unroll
                    for (int r = 0; r < R; ++r) sum[r * kStep + k] = fmaf(w[r][3], v.w, fmaf(w[r][2], v.z, fmaf(w[r][1], v.y, fmaf(w[r][0], v.x, sum[r * kStep + k]))));
                }
            }
#pragma unroll
            for (int k = 0; k < kStep; ++k) {
                const float gate = kSum && a.gate ? a.gate[slot * M + m0 + k] : 1.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r * M + k] = kSum ? fmaf(gate, sum[r * kStep + k], acc[r * M + k]) : sum[r * kStep + k];
            }
            rotate<M, R, kStep>(acc);
            }
        } else {
            // Up to four activation rows at a time, or their loads would need more registers than there are. The accumulators rotate, so
            // that a step always works on the first kStep of each weight row.
            constexpr int kStep = M == 1 ? 1 : M == 4 && kSum ? 2 : 4;
            const std::uint32_t meta_at = static_cast<std::uint32_t>(x_row * a.units + (F::kTwoScales ? 8 * (b >> 3) + (b & 6) : b));
#pragma unroll 1
            for (int m0 = 0; m0 < M; m0 += kStep) {
#pragma unroll
                for (int k = 0; k < kStep; ++k) {
                    const int m = m0 + k;
                    const char *q, *meta;
                    if constexpr (kQuantise) {
                        q = reinterpret_cast<const char*>(q4_smem_x) + (a.shared_x || dense ? 0 : s.k - x_first) * x_bytes;
                        meta = q + a.K + 8 * (F::kTwoScales ? 8 * (b >> 3) + (b & 6) : b);
                        q += xa;
                    } else {
                        q = reinterpret_cast<const char*>(a.x.q) + static_cast<std::size_t>(x_at + static_cast<std::uint32_t>(m * a.K));
                        meta = reinterpret_cast<const char*>(a.x.meta) + static_cast<std::size_t>(8u * (meta_at + static_cast<std::uint32_t>(m * a.units)));
                    }
                    const uint4 va = *reinterpret_cast<const uint4*>(q), vb = *reinterpret_cast<const uint4*>(q + F::kHalfB);
                    uint4 t;
                    if constexpr (F::kTwoScales) {
                        t = *reinterpret_cast<const uint4*>(meta);
                    } else {
                        const uint2 one = *reinterpret_cast<const uint2*>(meta);
                        t = make_uint4(one.x, one.y, one.x, one.y);
                    }
                    float xs_a = __uint_as_float(t.x), xs_b = __uint_as_float(t.z);
                    if (kSum && a.gate) {
                        const float gate = a.gate[slot * M + m];
                        xs_a *= gate;
                        xs_b *= gate;
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc[r * M + k] = add_unit<F>(u[r], va, vb, t, xs_a, xs_b, b, acc[r * M + k]);
                    }
                }
                rotate<M, R, kStep>(acc);
            }
        }
    };

    const int first_out = fold_first<kOut, kLanes>(sub);
    constexpr int kHeld = kOut > kLanes ? kOut / kLanes : 1;
    const bool holds = kOut >= kLanes || sub < kOut;
    const auto store = [&](int k, int g, int i, float v) {  // result i of this lane's row
        const int row = g * kRows + spread + kSpread * (i / M), m = i % M;
        const int y_row = kSum || dense ? m : list[k].slot * M + m;
        if (row < a.N) a.y[static_cast<std::size_t>(y_row) * a.N + row] = v;
    };

    if (threadIdx.x == 0) active_again = active;
    if (p0 < p1) {
        Pos s = position(p0);
        bool whole = kSum ? s.c == 0 && s.k == 0 : s.c == 0;  // false: the first row group began in an earlier warp
        int left = p1 - p0;
        Pos lead = position(p0 + kDepth);  // the next chunk whose bodies are loaded
#pragma unroll
        for (int i = 0; i < kOut; ++i) acc[i] = 0.0f;
#pragma unroll 1
        for (;;) {
            Pos next = s;
            advance(next);
            const bool more = --left > 0, ends = kSum ? s.c == a.chunks - 1 && s.k == active - 1 : s.c == a.chunks - 1;
            if constexpr (kDepth > 1) {
                if (more) stage_head(head[1], next);
            }
            accumulate(s);
            if (ends || !more) {
                fold<kOut, kLanes>(acc, sub);
                if (holds) {
#pragma unroll
                    for (int i = 0; i < kHeld; ++i) {
                        if (whole && ends) store(s.k, s.g, first_out + i, acc[i]);
                        else part[whole ? 1 : 0][warp][spread * kOut + first_out + i] = acc[i];
                    }
                }
                whole = true;
#pragma unroll
                for (int i = 0; i < kOut; ++i) acc[i] = 0.0f;
            }
            if (!more) break;
            if constexpr (kDepth > 1) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    head[0][r] = head[1][r];
#pragma unroll
                    for (int d = 1; d < kDepth; ++d) body[d - 1][r] = body[d][r];
                }
                if (left >= kDepth) {
                    stage_body(body[kDepth - 1], lead);
                    advance(lead);
                }
            } else {
                stage_head(head[0], next);
                stage_body(body[0], next);
            }
            s = next;
        }
    }
    __syncthreads();
    active = active_again;  // computing the shares again is cheaper than keeping them in registers during the loop
    split();
    const int j0 = p0 < p1 ? small_div(p0, per_group) : 0;
    if (p0 < p1 && p0 != j0 * per_group && holds && p1 >= (j0 + 1) * per_group) {  // a cut row group ends here: add what the earlier warps have
        const Pos s = position(j0 * per_group);
#pragma unroll
        for (int i = 0; i < kHeld; ++i) {
            const int at = spread * kOut + first_out + i;
            float v = part[0][warp][at];
#pragma unroll 1
            for (int w = warp - 1; w >= 0; --w) {
                const int from = warp_start(w);
                if (from == warp_start(w + 1)) continue;
                const bool start = from <= j0 * per_group;
                v += part[start ? 1 : 0][w][at];
                if (start) break;
            }
            store(s.k, s.g, first_out + i, v);
        }
    }
}

// ============================================================================
// Whole rows, integer activations
// ============================================================================
// The loop of the lab's Wave 1 kernel (Task 05), here with other weight layouts, expert lists, sums and a quantiser. A warp owns R neighbouring
// rows from end to end or, with kSplit, one of 2^log2_split slices of them along K. It fetches kBatch chunks of 1024 weights per row at a time
// and always has the next batch on its way. Blocks are small and there are more of them than fit, so the SMs take new ones as they finish.
enum class Set : unsigned char { dense, list, sum };
constexpr int kMaxListed = 32;  // slots of a list: every lane of a warp holds one pointer
constexpr int kMaxHeld = 64;    // results that a warp keeps in shared memory with kSplit

struct RowsArgs {
    ExpertList experts;
    const std::uint8_t* weights;  // dense
    ActQ81 x;
    const float* x_f32;           // instead of x: every block quantises this row for itself
    const float* gate;            // only for sums
    float* y;
    int N, K, units, chunks;
    int groups;                   // row groups that a warp works on one after the other
    int owners;                   // warps (with kSplit: teams of warps) per matrix
    int split, log2_split;
    bool shared_x, trigger_first;
};

__device__ __forceinline__ const std::uint8_t* from_lane(const std::uint8_t* p, int lane) {
    const std::uintptr_t v = reinterpret_cast<std::uintptr_t>(p);
    const std::uint32_t lo = __shfl_sync(0xFFFFFFFFu, static_cast<std::uint32_t>(v), lane), hi = __shfl_sync(0xFFFFFFFFu, static_cast<std::uint32_t>(v >> 32), lane);
    return reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(hi) << 32 | lo);
}

template <class F, int M, int R, int kBatch, bool kSplit, Set kSet, bool kQuantise>
__global__ __launch_bounds__(256) void q4_rows_kernel(const RowsArgs a) {
    constexpr int kOut = R * M;
    extern __shared__ uint4 q4_smem_x[];
    __shared__ float held[kSplit ? 8 : 1][kSplit ? kMaxHeld : 1];
    if (a.trigger_first) pdl_trigger();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int index = blockIdx.x * (blockDim.x >> 5) + warp;
    const int owner = kSplit ? index >> a.log2_split : index, slice = kSplit ? index & ((1 << a.log2_split) - 1) : 0;
    const int c_lo = kSplit ? a.chunks * slice >> a.log2_split : 0, c_hi = kSplit ? a.chunks * (slice + 1) >> a.log2_split : a.chunks;
    const std::size_t row_bytes = static_cast<std::size_t>((a.units >> 3) * 144);
    int first_row = owner * a.groups * R, slot = 0;
    bool busy = first_row < a.N;
    const std::uint8_t *weights = a.weights, *mine = nullptr;
    std::uint32_t slots = 1;  // bit e: slot e has work

    // Lanes past the end of a row or slice read unit 0 again and count it with weight 0.
    const auto unit_of = [&](int c, bool& live) {
        const int b = 32 * c + lane;
        live = c < c_hi && b < a.units;
        return live ? b : 0;
    };
    const auto stage = [&](Raw (&to)[R][kBatch], const std::uint8_t* from, int row0, int c) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const std::uint8_t* row = from + static_cast<std::size_t>(min(row0 + r, a.N - 1)) * row_bytes;
#pragma unroll
            for (int i = 0; i < kBatch; ++i) {
                bool live;
                const int b = unit_of(c + i, live);
                to[r][i] = {load_stream16(row + F::head_at(b)), load_stream16(row + body_at(b))};
            }
        }
    };
    const auto store = [&](int o, float v) {  // result o of this warp's rows, counted from first_row
        const int row = first_row + o / M, m = o % M;
        if (kSet == Set::dense && a.gate) v *= a.gate[m];
        if (row < a.N) a.y[static_cast<std::size_t>(kSet == Set::list ? slot * M + m : m) * a.N + row] = v;
    };

    Raw now[R][kBatch], ahead[R][kBatch];
    if (kSet == Set::dense && busy) stage(now, weights, first_row, c_lo);  // on its way while the kernel in front finishes
    wait_and_trigger(a.trigger_first, warp);
    if constexpr (kSet != Set::dense) {
        const int id = lane < a.experts.count ? a.experts.ids[lane] : -1;
        slots = __ballot_sync(0xFFFFFFFFu, id >= 0);
        if (id >= 0) mine = a.experts.ptr[id];
        std::uint32_t rest = slots;
        if constexpr (kSet == Set::list) {  // the slots with work share the first warps of the grid; the others have nothing to do
            int nth = small_div(owner, a.owners);
            first_row = (owner - nth * a.owners) * a.groups * R;
            busy = first_row < a.N && nth < __popc(slots);
#pragma unroll 1
            for (; nth > 0; --nth) rest &= rest - 1u;
        } else if (slots == 0) {
            if (busy && slice == 0) {
#pragma unroll 1
                for (int o = lane; o < a.groups * kOut; o += 32) store(o, 0.0f);
            }
            busy = false;
        }
        if (busy) {
            slot = __ffs(rest) - 1;
            weights = from_lane(mine, slot);
            stage(now, weights, first_row, c_lo);
        }
    }
    if constexpr (kQuantise) {
        quantise_row(reinterpret_cast<const float4*>(a.x_f32), reinterpret_cast<char*>(q4_smem_x), a.K);
        __syncthreads();
    }

    if (busy) {
        float acc[kOut];
#pragma unroll
        for (int i = 0; i < kOut; ++i) acc[i] = 0.0f;
        int g = 0, c = c_lo;
#pragma unroll 1
        for (;;) {
            int next_c = c + kBatch, next_g = g, next_slot = slot;
            bool done = false;  // the row group is complete after this batch
            if (next_c >= c_hi) {
                next_c = c_lo;
                done = true;
                if constexpr (kSet == Set::sum) {
                    const std::uint32_t later = slots & 0xFFFFFFFEu << slot;
                    done = later == 0;
                    next_slot = __ffs(done ? slots : later) - 1;
                }
                if (done) ++next_g;
            }
            const bool more = next_g < a.groups && first_row + next_g * R < a.N;
            if (more) {
                if (kSet == Set::sum && next_slot != slot) weights = from_lane(mine, next_slot);
                stage(ahead, weights, first_row + next_g * R, next_c);
            }
            const int x_row = kSet == Set::dense || kQuantise || a.shared_x ? 0 : slot * M;
#pragma unroll
            for (int i = 0; i < kBatch; ++i) {
                bool live;
                const int b = unit_of(c + i, live), xa = F::first_a(b), at = F::kTwoScales ? 8 * (b >> 3) + (b & 6) : b;
                uint4 va[M], vb[M], meta[M];
                float xs_a[M], xs_b[M];
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const char *q, *p;
                    if constexpr (kQuantise) {
                        q = reinterpret_cast<const char*>(q4_smem_x) + xa;
                        p = reinterpret_cast<const char*>(q4_smem_x) + a.K + 8 * at;
                    } else {
                        q = reinterpret_cast<const char*>(a.x.q) + static_cast<std::size_t>(static_cast<std::uint32_t>((x_row + m) * a.K + xa));
                        p = reinterpret_cast<const char*>(a.x.meta) + static_cast<std::size_t>(8u * static_cast<std::uint32_t>((x_row + m) * a.units + at));
                    }
                    va[m] = *reinterpret_cast<const uint4*>(q);
                    vb[m] = *reinterpret_cast<const uint4*>(q + F::kHalfB);
                    if constexpr (F::kTwoScales) {
                        meta[m] = *reinterpret_cast<const uint4*>(p);
                    } else {
                        const uint2 one = *reinterpret_cast<const uint2*>(p);
                        meta[m] = make_uint4(one.x, one.y, one.x, one.y);
                    }
                    xs_a[m] = __uint_as_float(meta[m].x);
                    xs_b[m] = __uint_as_float(meta[m].z);
                    if (kSet == Set::sum && a.gate) {
                        const float gate = a.gate[slot * M + m];
                        xs_a[m] *= gate;
                        xs_b[m] *= gate;
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    Unit u = F::decode(now[r][i], b);
                    if (!live) u.scale_a = u.scale_b = u.off_a = u.off_b = 0.0f;
#pragma unroll
                    for (int m = 0; m < M; ++m) acc[r * M + m] = add_unit<F>(u, va[m], vb[m], meta[m], xs_a[m], xs_b[m], b, acc[r * M + m]);
                }
            }
            if (done) {
                fold<kOut, 32>(acc, lane);
                if (lane < kOut) {
                    const int o = g * kOut + fold_first<kOut, 32>(lane);
                    if constexpr (kSplit) held[warp][o] = acc[0];
                    else store(o, acc[0]);
                }
#pragma unroll
                for (int i = 0; i < kOut; ++i) acc[i] = 0.0f;
            }
            if (!more) break;
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int i = 0; i < kBatch; ++i) now[r][i] = ahead[r][i];
            c = next_c;
            g = next_g;
            slot = next_slot;
        }
    }
    if constexpr (kSplit) {
        __syncthreads();
        if (slice == 0 && (kSet == Set::dense ? first_row < a.N : busy)) {
#pragma unroll 1
            for (int o = lane; o < a.groups * kOut; o += 32) {
                if (first_row + o / M >= a.N) break;
                float v = 0.0f;
#pragma unroll 1
                for (int s = 0; s < 1 << a.log2_split; ++s) v += held[warp + s][o];
                store(o, v);
            }
        }
    }
}

// ============================================================================
// INT8 tensor cores: dense, ActQ81, M = 4, 8
// ============================================================================
// Also after Wave 1's kernel. mma.m16n8k32 multiplies 32 weights of 16 rows by 8 activation columns; `split` warps share the rows. Lane 4 g + t
// needs words t and t + 4 of every sub-block of rows g and g + 8. Lanes load whole 16-byte vectors and transpose them in groups of four. In Q4_K,
// 32 bytes hold two sub-blocks, one in the low nibbles and one in the high ones, so the two words serve both; in Q4_0 both words of a block are
// the two nibbles of one word.
template <class F, int M>
__global__ __launch_bounds__(256) void q4_mma_kernel(const RowsArgs a) {
    __shared__ float4 held[8][32];
    if (a.trigger_first) pdl_trigger();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, grp = lane >> 2, t = lane & 3;
    const int index = blockIdx.x * (blockDim.x >> 5) + warp, tile = small_div(index, a.split), slice = index - tile * a.split;
    const int blocks = a.units >> 3, lo = small_div(blocks * slice, a.split), hi = small_div(blocks * (slice + 1), a.split);
    const int row[2] = {16 * tile + grp, 16 * tile + grp + 8};
    const std::uint8_t* from[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) from[j] = a.weights + static_cast<std::size_t>(min(row[j], a.N - 1)) * static_cast<std::size_t>(blocks * 144);
    const std::uint32_t* xq = reinterpret_cast<const std::uint32_t*>(a.x.q + static_cast<std::size_t>(grp % M) * a.K);
    const Q81Meta* xm[2] = {a.x.meta + (2 * t) % M * a.units, a.x.meta + (2 * t + 1) % M * a.units};
    const bool busy = 16 * tile < a.N && lo < hi;

    struct Batch { Raw raw[2][2]; };
    const auto stage = [&](Batch& to, int block) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if constexpr (F::kTwoScales) {
                const std::uint8_t* p = from[j] + 144 * block;
                to.raw[j][0].h = to.raw[j][1].h = load_stream16(p);
                to.raw[j][0].q = load_stream16(p + 16 + 32 * t);
                to.raw[j][1].q = load_stream16(p + 32 + 32 * t);
            } else {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int b = 8 * block + 4 * h + t;
                    to.raw[j][h] = {load_stream16(from[j] + F::head_at(b)), load_stream16(from[j] + body_at(b))};
                }
            }
        }
    };
    Batch now, ahead;
    if (busy) stage(now, lo);
    wait_and_trigger(a.trigger_first, warp);
    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    if (busy) {
#pragma unroll 1
        for (int block = lo; block < hi; ++block) {
            const bool more = block + 1 < hi;
            if (more) stage(ahead, block + 1);
            std::uint32_t x[8][2];
            uint4 meta[2][4];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                x[s][0] = xq[8 * (8 * block + s) + t];
                x[s][1] = xq[8 * (8 * block + s) + t + 4];
                if (s < 4) {
                    meta[0][s] = *reinterpret_cast<const uint4*>(xm[0] + 8 * block + 2 * s);
                    meta[1][s] = *reinterpret_cast<const uint4*>(xm[1] + 8 * block + 2 * s);
                }
            }
            std::uint32_t w[2][2][4];
            float sc[2][8], off[2][8];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const Unit u = F::decode(now.raw[j][h], 4 * h + t);
                    std::uint32_t got[4];
                    float scale[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {  // send word t ^ r, receive word t of what lane t ^ r loaded
                        const int k = t ^ r;
                        const std::uint32_t send = k & 2 ? (k & 1 ? u.q[3] : u.q[2]) : (k & 1 ? u.q[1] : u.q[0]);
                        got[r] = r ? __shfl_xor_sync(0xFFFFFFFFu, send, r) : send;
                        if constexpr (!F::kTwoScales) scale[r] = r ? __shfl_xor_sync(0xFFFFFFFFu, u.scale_a, r) : u.scale_a;
                    }
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int r = p ^ t;
                        w[j][h][p] = r & 2 ? (r & 1 ? got[3] : got[2]) : (r & 1 ? got[1] : got[0]);
                        if constexpr (!F::kTwoScales) {
                            sc[j][4 * h + p] = r & 2 ? (r & 1 ? scale[3] : scale[2]) : (r & 1 ? scale[1] : scale[0]);
                            off[j][4 * h + p] = 8.0f * sc[j][4 * h + p];
                        }
                    }
                }
                if constexpr (F::kTwoScales) {
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const Unit u = F::decode(now.raw[j][0], 2 * p);
                        sc[j][2 * p] = u.scale_a; sc[j][2 * p + 1] = u.scale_b;
                        off[j][2 * p] = u.off_a; off[j][2 * p + 1] = u.off_b;
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                std::uint32_t first[2], second[2];  // weights 4 t .. and 4 t + 16 .. of the sub-block
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    first[j] = (F::kTwoScales ? w[j][0][s >> 1] >> 4 * (s & 1) : w[j][s >> 2][s & 3]) & 0x0F0F0F0Fu;
                    second[j] = (F::kTwoScales ? w[j][1][s >> 1] >> 4 * (s & 1) : w[j][s >> 2][s & 3] >> 4) & 0x0F0F0F0Fu;
                }
                int d[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                    : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                    : "r"(first[0]), "r"(first[1]), "r"(second[0]), "r"(second[1]), "r"(x[s][0]), "r"(x[s][1]), "r"(0), "r"(0), "r"(0), "r"(0));
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const uint4 e = meta[k][s >> 1];
                    const float xs = __uint_as_float(s & 1 ? e.z : e.x), sum = small_int_to_float(static_cast<int>(s & 1 ? e.w : e.y));
#pragma unroll
                    for (int j = 0; j < 2; ++j) acc[j][k] = fmaf(xs, sc[j][s] * small_int_to_float(d[2 * j + k]) - off[j][s] * sum, acc[j][k]);
                }
            }
            if (more) now = ahead;
        }
    }
    held[warp][lane] = make_float4(acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
    __syncthreads();
    if (slice == 0 && 16 * tile < a.N && 2 * t < M) {
        float4 v = held[warp][lane];
#pragma unroll 1
        for (int s = 1; s < a.split; ++s) {
            const float4 o = held[warp + s][lane];
            v.x += o.x; v.y += o.y; v.z += o.z; v.w += o.w;
        }
        if (a.gate) {
            const float g0 = a.gate[2 * t], g1 = a.gate[2 * t + 1];
            v.x *= g0; v.z *= g0; v.y *= g1; v.w *= g1;
        }
        float *y0 = a.y + static_cast<std::size_t>(2 * t) * a.N, *y1 = y0 + a.N;
        if (row[0] < a.N) { y0[row[0]] = v.x; y1[row[0]] = v.y; }
        if (row[1] < a.N) { y0[row[1]] = v.z; y1[row[1]] = v.w; }
    }
}
// ============================================================================
// Host side
// ============================================================================
struct Config {
    Format format = Format::Q4_K;
    int rows = 1;                // R: rows a lane holds, 1, 2, 4
    int spread = 4;              // rows side by side in a warp: 1, 2, 4
    int warps = 8;               // per block: 1, 2, 4, 8, 16, 32 (the two kernels below: 1 to 8)
    int blocks_per_sm = 4;
    int sm_count = 0;            // of the card
    bool early_trigger = false;  // see the comment at the top
    // Integer activations have two more kernels, which take as many blocks as the rows need: spread, blocks_per_sm and sm_count do not matter.
    int batch = 0;               // > 0: the whole-row kernel, with this many chunks of 1024 weights fetched together (1, 2, 3)
    int groups = 1;              //      row groups (of `rows` rows) per warp
    int split = 1;               //      warps that share a row group: 1, 2, 4, 8, at most `warps`. Tensor cores: any divisor of `warps`
    bool exact_shape = false;    // set by default_config(). true: this activation type, format, M, N, K, number of slots and sum were measured on a
                                 // card with this many SMs. false: chosen by a rule
    bool mma = false;            // tensor cores (dense, M = 4, 8); batch, rows and groups do not matter
};

template <class Act> using KernelFn = void (*)(GemvArgs<Act>);

// The compiled variants (rows, spread) of q4_gemv_kernel. Registers per thread: at most 64 with rows = 1, at most 128 with rows = 2.
//   ActQ81       M = 1: (1, 2)                             M = 4, 8: (1, 1), (2, 2)
//   ActF32       M = 1: (1, 1), (1, 4)                     M = 4, 8: (1, 4), (2, 4)
//   ActF32ToQ81  M = 1: (1, 2)
constexpr bool has_variant(bool from_f32, bool quantises, int M, int rows, int spread) {
    if (quantises) return M == 1 && rows == 1 && spread == 2;
    if (from_f32) return M == 1 ? rows == 1 && (spread == 1 || spread == 4) : (rows == 1 || rows == 2) && spread == 4;
    return M > 1 ? rows == spread && rows <= 2 : rows == 1 && spread == 2;
}
template <class F, class Act, int M, int R, int kSpread, bool kSum>
inline KernelFn<Act> the_kernel() {
    constexpr bool kFloat = std::is_same<Act, ActF32>::value, kQuantise = std::is_same<Act, ActF32ToQ81>::value;
    if constexpr (has_variant(kFloat, kQuantise, M, R, kSpread)) {
        return q4_gemv_kernel<F, Act, M, R, kSpread, kSum, R == 1 ? 64 : 128>;
    } else {
        return nullptr;
    }
}
template <class F, class Act, int M, bool kSum, int R>
inline KernelFn<Act> pick_spread(int spread) {
    return spread == 1 ? the_kernel<F, Act, M, R, 1, kSum>() : spread == 2 ? the_kernel<F, Act, M, R, 2, kSum>() : spread == 4 ? the_kernel<F, Act, M, R, 4, kSum>() : nullptr;
}
template <class F, class Act, int M, bool kSum>
inline KernelFn<Act> pick_variant(int rows, int spread) {
    return rows == 1 ? pick_spread<F, Act, M, kSum, 1>(spread) : rows == 2 ? pick_spread<F, Act, M, kSum, 2>(spread) : rows == 4 ? pick_spread<F, Act, M, kSum, 4>(spread) : nullptr;
}
template <class F, class Act>
inline KernelFn<Act> pick_kernel_as(int M, bool sum, const Config& c) {
    if (M == 1) return sum ? pick_variant<F, Act, 1, true>(c.rows, c.spread) : pick_variant<F, Act, 1, false>(c.rows, c.spread);
    if constexpr (!std::is_same<Act, ActF32ToQ81>::value) {
        if (M == 4) return sum ? pick_variant<F, Act, 4, true>(c.rows, c.spread) : pick_variant<F, Act, 4, false>(c.rows, c.spread);
        if (M == 8) return sum ? pick_variant<F, Act, 8, true>(c.rows, c.spread) : pick_variant<F, Act, 8, false>(c.rows, c.spread);
    }
    return nullptr;
}
template <class Act>
inline KernelFn<Act> pick_kernel(int M, bool sum, const Config& c) {
    return c.format == Format::Q4_K ? pick_kernel_as<Q4K, Act>(M, sum, c) : pick_kernel_as<Q40, Act>(M, sum, c);
}

// ---- Default configurations ----
// Dense matrices: the fastest configuration measured for the shapes and orders below on each of seven cards: RTX 5060, RTX 5060 Ti, RTX 5070,
// RTX 5070 Ti, RTX 5080, RTX 5090 and RTX PRO 6000. A card counts as measured if its number of SMs and its tier agree with one of them. No column is used
// for another card. With M = 1, cards of the small tier get at most 64 registers per thread.
struct MeasuredCard {
    int sm_count;
    Tier tier;
};
inline constexpr MeasuredCard kCards[] = {{30, Tier::BW_SMALL}, {36, Tier::BW_SMALL}, {48, Tier::BW_SMALL}, {70, Tier::BW_MID}, {84, Tier::BW_MID}, {170, Tier::BW_BIG}, {188, Tier::BW_BIG}};
constexpr int kCardCount = sizeof(kCards) / sizeof(kCards[0]);
constexpr int card_column(const Card& card) {  // -1: not measured
    for (int i = 0; i < kCardCount; ++i) {
        if (kCards[i].sm_count == card.sm_count && kCards[i].tier == card.tier) return i;
    }
    return -1;
}
struct Pick {
    unsigned char rows, batch, groups, split, warps;  // rows = 0: tensor cores. batch = 0: q4_gemv_kernel with {rows, 0, spread, blocks per SM, warps}
};
struct ShapePicks {
    Format format;
    int N, K;
    Pick p[4][3][kCardCount];  // [M = 1, 4, 8 with ActQ81, M = 1 with ActF32ToQ81][no PDL, linked, linked with early trigger][card]
};inline constexpr ShapePicks kPicks[] = {
    {Format::Q4_K, 12288, 3072,
     {
      {{{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}},
       {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 1, 4}, {4, 1, 1, 1, 2}, {4, 1, 1, 1, 2}},
       {{1, 1, 1, 2, 4}, {1, 1, 1, 2, 4}, {2, 1, 1, 1, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 1, 2}, {4, 1, 1, 1, 2}, {4, 1, 1, 1, 2}}},
      {{{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}},
       {{2, 1, 2, 1, 2}, {4, 1, 4, 1, 2}, {2, 1, 2, 1, 2}, {4, 1, 2, 1, 2}, {4, 1, 2, 1, 2}, {4, 1, 2, 1, 4}, {2, 0, 2, 1, 16}},
       {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {4, 1, 2, 1, 2}, {2, 1, 1, 1, 2}, {4, 1, 2, 1, 2}, {4, 1, 2, 1, 2}}},
      {{{0, 1, 1, 6, 6}, {4, 1, 1, 1, 2}, {0, 1, 1, 6, 6}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}},
       {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {4, 1, 4, 1, 2}, {0, 1, 1, 1, 2}, {0, 1, 1, 1, 6}, {0, 1, 1, 2, 6}, {0, 1, 1, 2, 6}},
       {{0, 1, 1, 6, 6}, {0, 1, 1, 6, 6}, {0, 1, 1, 6, 6}, {0, 1, 1, 1, 2}, {0, 1, 1, 1, 2}, {0, 1, 1, 2, 2}, {0, 1, 1, 2, 6}}},
      {{{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}},
       {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 2, 8}, {1, 1, 1, 1, 8}, {1, 0, 2, 2, 16}},
       {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 2, 2, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 2, 1, 8}, {4, 1, 2, 1, 8}}}}},
    {Format::Q4_K, 5120, 2304,
     {
      {{{1, 1, 2, 1, 2}, {1, 2, 1, 2, 4}, {1, 2, 1, 2, 4}, {1, 3, 4, 1, 8}, {1, 2, 1, 2, 4}, {2, 1, 1, 1, 8}, {1, 3, 1, 1, 4}},
       {{2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}, {1, 0, 2, 8, 4}, {1, 2, 4, 2, 8}, {1, 3, 2, 1, 8}, {1, 3, 2, 1, 2}},
       {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 2}, {1, 0, 2, 8, 4}, {1, 2, 4, 2, 8}, {2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}}},
      {{{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 1, 2, 2, 8}, {2, 0, 2, 1, 8}},
       {{2, 0, 2, 1, 16}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}},
       {{2, 0, 2, 1, 16}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}}},
      {{{0, 1, 1, 1, 6}, {2, 0, 2, 1, 16}, {0, 1, 1, 1, 7}, {0, 1, 1, 2, 2}, {0, 1, 1, 2, 4}, {0, 1, 1, 3, 3}, {0, 1, 1, 3, 3}},
       {{0, 1, 1, 1, 6}, {0, 1, 1, 1, 6}, {0, 1, 1, 1, 7}, {0, 1, 1, 2, 2}, {0, 1, 1, 3, 3}, {4, 1, 1, 1, 4}, {4, 1, 1, 1, 4}},
       {{0, 1, 1, 1, 6}, {0, 1, 1, 1, 5}, {0, 1, 1, 1, 7}, {0, 1, 1, 2, 4}, {0, 1, 1, 3, 3}, {4, 1, 1, 1, 2}, {4, 1, 1, 1, 2}}},
      {{{1, 2, 4, 2, 8}, {1, 2, 2, 2, 8}, {1, 2, 4, 2, 8}, {1, 1, 2, 1, 8}, {1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}},
       {{1, 0, 2, 2, 16}, {1, 1, 2, 1, 8}, {1, 0, 2, 2, 16}, {1, 1, 1, 1, 8}, {2, 3, 2, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}},
       {{1, 0, 2, 2, 16}, {1, 1, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}, {2, 3, 2, 1, 8}, {1, 2, 2, 2, 8}, {2, 3, 1, 1, 8}}}}},
    {Format::Q4_K, 2304, 5120,
     {
      {{{1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 2, 4}, {2, 1, 2, 4, 8}, {2, 1, 1, 2, 4}, {2, 1, 1, 2, 8}},
       {{1, 1, 1, 2, 4}, {2, 1, 1, 1, 8}, {1, 1, 1, 2, 4}, {1, 1, 1, 2, 4}, {1, 0, 2, 4, 8}, {1, 2, 2, 4, 8}, {1, 2, 1, 2, 8}},
       {{1, 1, 1, 1, 8}, {2, 1, 1, 2, 4}, {1, 1, 1, 2, 8}, {1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}, {2, 1, 1, 4, 4}, {2, 1, 1, 4, 8}}},
      {{{2, 0, 2, 1, 16}, {2, 1, 2, 1, 4}, {4, 1, 1, 1, 2}, {2, 0, 2, 1, 16}, {2, 0, 2, 4, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 2, 4}},
       {{4, 1, 2, 1, 2}, {2, 1, 2, 1, 2}, {4, 1, 1, 1, 4}, {2, 0, 2, 1, 16}, {2, 1, 2, 2, 4}, {2, 1, 1, 2, 8}, {2, 1, 1, 2, 2}},
       {{4, 1, 2, 1, 4}, {2, 1, 1, 1, 4}, {4, 1, 1, 1, 2}, {2, 0, 2, 1, 16}, {2, 1, 2, 2, 4}, {2, 1, 1, 2, 4}, {2, 1, 1, 2, 4}}},
      {{{0, 1, 1, 2, 2}, {4, 1, 2, 1, 2}, {2, 1, 2, 1, 2}, {2, 0, 2, 1, 16}, {0, 1, 1, 4, 4}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}},
       {{0, 1, 1, 2, 6}, {4, 1, 2, 1, 4}, {0, 1, 1, 4, 4}, {0, 1, 1, 4, 4}, {4, 1, 1, 1, 2}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}},
       {{0, 1, 1, 2, 6}, {4, 1, 2, 1, 2}, {0, 1, 1, 4, 4}, {0, 1, 1, 4, 4}, {0, 1, 1, 5, 5}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}},
      {{{1, 1, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}},
       {{1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {4, 1, 1, 2, 8}, {2, 3, 2, 2, 8}, {4, 1, 1, 4, 8}},
       {{1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {4, 1, 1, 2, 8}, {2, 3, 1, 1, 8}, {2, 3, 2, 2, 8}}}}},
    {Format::Q4_K, 3072, 12288,
     {
      {{{2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {1, 1, 1, 4, 4}, {1, 1, 1, 4, 4}, {1, 1, 1, 4, 4}, {1, 1, 1, 4, 4}},
       {{1, 1, 1, 4, 8}, {1, 1, 1, 4, 8}, {1, 1, 1, 4, 8}, {1, 1, 2, 4, 8}, {1, 1, 2, 4, 8}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}},
       {{1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}, {1, 1, 2, 4, 8}, {1, 1, 2, 4, 8}, {4, 1, 2, 4, 4}, {1, 1, 2, 4, 4}}},
      {{{2, 1, 1, 2, 2}, {2, 1, 1, 1, 4}, {2, 1, 1, 2, 2}, {4, 1, 1, 1, 4}, {4, 1, 1, 1, 2}, {2, 1, 4, 4, 4}, {4, 1, 2, 4, 4}},
       {{2, 1, 4, 1, 4}, {4, 1, 1, 1, 2}, {2, 1, 4, 4, 4}, {4, 1, 4, 4, 4}, {4, 1, 4, 4, 4}, {4, 1, 2, 4, 4}, {4, 1, 2, 4, 4}},
       {{2, 1, 1, 2, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 2, 2}, {4, 1, 1, 1, 2}, {4, 1, 4, 4, 4}, {4, 1, 2, 4, 4}, {4, 1, 2, 4, 4}}},
      {{{4, 1, 1, 2, 2}, {4, 1, 1, 1, 2}, {4, 1, 2, 2, 2}, {2, 1, 1, 1, 2}, {2, 1, 2, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}},
       {{4, 1, 1, 1, 2}, {4, 1, 1, 1, 4}, {0, 1, 1, 6, 6}, {0, 1, 1, 4, 4}, {0, 1, 1, 4, 4}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}},
       {{4, 1, 1, 2, 2}, {4, 1, 1, 1, 2}, {0, 1, 1, 3, 3}, {0, 1, 1, 4, 4}, {0, 1, 1, 4, 4}, {2, 1, 1, 1, 2}, {0, 1, 1, 6, 6}}},
      {{{1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}, {1, 2, 1, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {2, 3, 4, 2, 8}, {1, 2, 1, 1, 8}},
       {{1, 2, 2, 1, 8}, {1, 0, 2, 1, 32}, {1, 0, 2, 1, 32}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {2, 3, 4, 2, 8}, {2, 3, 4, 2, 8}},
       {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 0, 2, 1, 32}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {2, 3, 4, 2, 8}, {2, 3, 4, 2, 8}}}}},
    {Format::Q4_K, 4096, 3072,
     {
      {{{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}, {1, 1, 1, 1, 2}},
       {{1, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {2, 1, 2, 2, 8}, {4, 1, 2, 2, 2}, {2, 1, 1, 2, 4}, {2, 1, 1, 2, 4}},
       {{1, 1, 1, 2, 4}, {2, 1, 1, 1, 4}, {1, 1, 1, 2, 4}, {4, 1, 2, 2, 2}, {4, 1, 2, 2, 4}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}}},
      {{{2, 0, 2, 1, 16}, {2, 1, 2, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 2, 1, 2}, {2, 1, 2, 1, 2}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}},
       {{2, 0, 2, 1, 16}, {2, 1, 2, 1, 2}, {4, 1, 2, 1, 2}, {2, 1, 2, 1, 8}, {2, 1, 2, 1, 8}, {2, 1, 1, 1, 8}, {0, 1, 1, 6, 6}},
       {{4, 1, 1, 1, 2}, {2, 1, 2, 1, 2}, {4, 1, 2, 1, 2}, {2, 1, 2, 1, 8}, {2, 1, 2, 1, 8}, {2, 1, 1, 1, 4}, {4, 1, 1, 2, 4}}},
      {{{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {0, 1, 1, 2, 6}, {4, 1, 2, 1, 2}, {4, 1, 2, 1, 2}, {4, 1, 1, 1, 4}, {2, 1, 1, 1, 2}},
       {{0, 1, 1, 1, 5}, {4, 1, 4, 1, 2}, {0, 1, 1, 2, 6}, {4, 1, 2, 1, 4}, {0, 1, 1, 3, 3}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}},
       {{0, 1, 1, 1, 5}, {4, 1, 4, 1, 2}, {0, 1, 1, 2, 2}, {0, 1, 1, 3, 3}, {0, 1, 1, 3, 3}, {4, 1, 1, 1, 2}, {2, 1, 1, 1, 4}}},
      {{{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 2, 2, 8}, {1, 1, 1, 1, 8}, {1, 1, 2, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 1, 1, 8}},
       {{1, 2, 2, 2, 8}, {1, 1, 1, 1, 8}, {1, 0, 2, 2, 16}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}},
       {{1, 1, 4, 1, 8}, {1, 2, 4, 2, 8}, {1, 2, 2, 2, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {2, 3, 1, 1, 8}, {2, 3, 1, 1, 8}}}}},
    {Format::Q4_K, 3072, 4096,
     {
      {{{2, 1, 1, 1, 8}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 2, 4}, {1, 1, 2, 4, 4}},
       {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {1, 2, 2, 1, 8}, {1, 1, 2, 2, 8}, {1, 0, 2, 4, 8}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}},
       {{2, 1, 1, 1, 8}, {1, 1, 1, 2, 4}, {2, 1, 1, 1, 8}, {1, 1, 2, 2, 8}, {1, 0, 2, 4, 8}, {1, 3, 1, 1, 2}, {1, 3, 1, 1, 2}}},
      {{{2, 0, 2, 1, 16}, {2, 1, 1, 1, 2}, {2, 1, 2, 1, 2}, {2, 1, 2, 1, 4}, {2, 1, 2, 1, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}},
       {{2, 0, 2, 1, 16}, {4, 1, 1, 1, 2}, {2, 1, 4, 2, 4}, {4, 1, 1, 1, 4}, {4, 1, 2, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}},
       {{4, 1, 1, 2, 4}, {4, 1, 1, 1, 2}, {2, 1, 2, 1, 2}, {4, 1, 1, 1, 2}, {4, 1, 1, 1, 2}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}},
      {{{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {0, 1, 1, 2, 4}, {2, 1, 2, 1, 4}, {2, 1, 2, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}},
       {{2, 0, 2, 1, 16}, {0, 1, 1, 2, 4}, {0, 1, 1, 3, 3}, {0, 1, 1, 4, 4}, {0, 1, 1, 4, 4}, {2, 1, 1, 1, 4}, {2, 1, 2, 2, 4}},
       {{2, 0, 2, 1, 16}, {0, 1, 1, 2, 2}, {0, 1, 1, 3, 3}, {2, 1, 2, 1, 2}, {0, 1, 1, 4, 4}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}}},
      {{{1, 1, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}},
       {{1, 2, 2, 1, 8}, {1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}, {4, 1, 1, 1, 8}, {1, 0, 2, 2, 16}, {2, 3, 2, 2, 4}, {2, 3, 2, 2, 4}},
       {{1, 2, 2, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {2, 3, 2, 2, 4}, {4, 1, 1, 2, 8}}}}},
    {Format::Q4_K, 8192, 2048,
     {
      {{{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {2, 1, 2, 1, 4}, {2, 1, 2, 1, 2}, {2, 1, 1, 1, 8}},
       {{2, 1, 1, 1, 2}, {2, 1, 2, 1, 4}, {1, 1, 2, 1, 8}, {4, 1, 4, 2, 8}, {4, 1, 2, 1, 8}, {4, 1, 1, 1, 4}, {2, 1, 1, 1, 2}},
       {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {4, 1, 4, 2, 8}, {4, 1, 4, 2, 8}, {2, 1, 2, 2, 8}, {1, 1, 1, 1, 8}}},
      {{{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 2, 1, 4}, {2, 1, 1, 1, 2}},
       {{4, 1, 2, 1, 4}, {2, 1, 1, 1, 4}, {4, 1, 4, 1, 2}, {2, 1, 4, 1, 8}, {2, 0, 2, 2, 8}, {0, 1, 1, 3, 3}, {4, 1, 1, 1, 4}},
       {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 2, 1, 4}, {4, 1, 2, 2, 2}}},
      {{{0, 1, 1, 4, 4}, {4, 1, 1, 1, 2}, {0, 1, 1, 1, 6}, {4, 1, 4, 1, 4}, {2, 0, 2, 2, 8}, {4, 1, 2, 1, 8}, {2, 1, 2, 1, 2}},
       {{0, 1, 1, 2, 4}, {2, 0, 2, 1, 16}, {0, 1, 1, 1, 4}, {4, 1, 4, 1, 2}, {0, 1, 1, 1, 7}, {0, 1, 1, 3, 3}, {0, 1, 1, 3, 6}},
       {{0, 1, 1, 4, 4}, {0, 1, 1, 4, 4}, {0, 1, 1, 1, 3}, {4, 1, 4, 1, 2}, {0, 1, 1, 1, 7}, {0, 1, 1, 3, 3}, {2, 1, 2, 1, 2}}},
      {{{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 2, 1, 4}, {1, 2, 2, 1, 4}},
       {{1, 1, 1, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {4, 1, 2, 1, 8}, {4, 1, 2, 1, 8}, {4, 1, 1, 1, 8}, {1, 0, 2, 2, 16}},
       {{1, 1, 1, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {4, 1, 2, 1, 8}, {4, 1, 2, 1, 8}, {4, 1, 1, 1, 8}, {2, 3, 2, 1, 8}}}}},
    {Format::Q4_K, 2048, 4096,
     {
      {{{1, 1, 1, 2, 4}, {2, 1, 1, 1, 2}, {1, 1, 1, 2, 4}, {1, 1, 1, 1, 4}, {2, 1, 1, 2, 4}, {1, 1, 1, 2, 2}, {1, 1, 1, 2, 8}},
       {{2, 1, 1, 1, 4}, {2, 1, 1, 1, 8}, {1, 0, 2, 4, 8}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {1, 2, 1, 1, 8}, {4, 1, 1, 2, 4}},
       {{2, 1, 1, 1, 4}, {2, 1, 2, 2, 8}, {1, 1, 2, 2, 8}, {4, 1, 2, 4, 4}, {2, 1, 1, 2, 4}, {4, 1, 1, 4, 8}, {4, 1, 1, 4, 8}}},
      {{{2, 0, 2, 2, 8}, {2, 1, 2, 1, 2}, {4, 1, 1, 1, 4}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 1, 1, 2, 2}, {2, 1, 1, 2, 4}},
       {{2, 0, 2, 2, 8}, {2, 1, 2, 1, 4}, {4, 1, 1, 1, 2}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}},
       {{2, 0, 2, 2, 8}, {2, 1, 2, 1, 2}, {4, 1, 1, 1, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 2, 4}, {2, 1, 1, 2, 4}}},
      {{{2, 0, 2, 1, 16}, {0, 1, 1, 2, 4}, {0, 1, 1, 4, 4}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {2, 0, 2, 6, 4}, {2, 0, 2, 6, 4}},
       {{2, 0, 2, 1, 16}, {0, 1, 1, 3, 3}, {0, 1, 1, 4, 4}, {4, 1, 1, 1, 2}, {0, 1, 1, 6, 6}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}},
       {{2, 0, 2, 1, 16}, {0, 1, 1, 3, 3}, {0, 1, 1, 4, 4}, {4, 1, 1, 1, 4}, {4, 1, 1, 1, 2}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}},
      {{{1, 1, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 2, 8}, {1, 2, 1, 1, 8}},
       {{1, 1, 2, 1, 8}, {1, 2, 1, 1, 8}, {1, 0, 2, 2, 16}, {2, 3, 1, 1, 8}, {2, 3, 1, 1, 8}, {4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}},
       {{1, 1, 2, 1, 8}, {1, 2, 1, 1, 8}, {1, 0, 2, 2, 16}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 4, 8}, {4, 1, 1, 4, 8}}}}},
    {Format::Q4_K, 3072, 1536,
     {
      {{{1, 1, 1, 2, 4}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 4}, {1, 1, 1, 2, 4}, {1, 1, 1, 2, 4}},
       {{2, 1, 4, 2, 8}, {1, 0, 2, 8, 4}, {2, 1, 1, 1, 2}, {1, 1, 2, 2, 8}, {1, 2, 2, 1, 8}, {2, 1, 1, 1, 8}, {4, 1, 1, 1, 8}},
       {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}},
      {{{2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 3, 4}, {2, 1, 2, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 4}},
       {{2, 0, 2, 2, 8}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {0, 1, 1, 3, 3}, {4, 1, 1, 1, 4}, {4, 1, 1, 1, 8}, {2, 1, 1, 1, 4}},
       {{2, 0, 2, 2, 8}, {0, 1, 1, 2, 2}, {2, 0, 2, 4, 4}, {4, 1, 1, 1, 2}, {4, 1, 1, 1, 2}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 4}}},
      {{{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {0, 1, 1, 2, 2}, {2, 0, 2, 2, 8}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 4}},
       {{0, 1, 1, 1, 7}, {0, 1, 1, 2, 2}, {2, 0, 2, 2, 8}, {0, 1, 1, 3, 3}, {0, 1, 1, 4, 4}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}},
       {{0, 1, 1, 1, 7}, {0, 1, 1, 2, 4}, {2, 0, 2, 2, 8}, {0, 1, 1, 3, 3}, {0, 1, 1, 4, 4}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}}},
      {{{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 4}, {1, 1, 2, 1, 4}, {1, 1, 1, 1, 4}, {1, 2, 2, 1, 4}},
       {{1, 2, 4, 1, 8}, {1, 0, 2, 2, 16}, {1, 2, 2, 1, 8}, {4, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}},
       {{1, 2, 4, 1, 8}, {1, 2, 4, 1, 8}, {1, 2, 2, 1, 8}, {4, 1, 1, 1, 4}, {1, 1, 1, 1, 8}, {4, 1, 1, 2, 8}, {1, 1, 1, 2, 8}}}}},
    {Format::Q4_K, 1536, 1536,
     {
      {{{1, 1, 1, 2, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 2, 2}, {1, 1, 1, 2, 2}, {1, 1, 1, 2, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 4}},
       {{2, 1, 1, 1, 8}, {1, 2, 2, 1, 4}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}},
       {{2, 1, 1, 1, 8}, {1, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}}},
      {{{2, 0, 2, 4, 4}, {2, 0, 2, 3, 4}, {2, 0, 2, 4, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}},
       {{0, 1, 1, 3, 3}, {4, 1, 1, 1, 2}, {4, 1, 1, 1, 4}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}},
       {{0, 1, 1, 3, 6}, {4, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {0, 1, 1, 6, 6}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}},
      {{{0, 1, 1, 2, 4}, {0, 1, 1, 4, 4}, {2, 0, 2, 2, 8}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}},
       {{0, 1, 1, 3, 3}, {0, 1, 1, 4, 4}, {0, 1, 1, 4, 4}, {0, 1, 1, 6, 6}, {0, 1, 1, 6, 6}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 8}},
       {{0, 1, 1, 3, 3}, {0, 1, 1, 4, 4}, {0, 1, 1, 4, 4}, {2, 1, 1, 1, 4}, {0, 1, 1, 6, 6}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}},
      {{{1, 2, 2, 1, 4}, {1, 1, 2, 1, 8}, {1, 2, 2, 1, 4}, {1, 2, 2, 1, 4}, {1, 2, 2, 1, 8}, {1, 1, 1, 2, 8}, {1, 1, 1, 1, 8}},
       {{1, 2, 2, 1, 8}, {1, 0, 2, 3, 8}, {1, 2, 1, 1, 4}, {1, 2, 1, 1, 4}, {4, 1, 1, 2, 8}, {1, 1, 1, 2, 8}, {1, 2, 1, 1, 8}},
       {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 1, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}}}},
    {Format::Q4_0, 12288, 3072,
     {
      {{{1, 1, 2, 1, 8}, {1, 1, 2, 1, 4}, {1, 1, 2, 1, 4}, {1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}},
       {{1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 2, 1, 4}, {4, 1, 1, 1, 4}, {4, 1, 1, 1, 4}},
       {{1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}, {4, 1, 2, 2, 4}, {4, 1, 1, 1, 4}, {4, 1, 1, 1, 4}, {4, 1, 1, 1, 2}}},
      {{{4, 1, 2, 2, 4}, {4, 1, 4, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 4}, {2, 1, 2, 1, 2}, {4, 1, 4, 2, 4}},
       {{4, 1, 2, 2, 4}, {4, 1, 4, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 4}, {2, 1, 2, 1, 8}, {2, 1, 2, 1, 8}, {2, 0, 2, 1, 16}},
       {{4, 1, 2, 2, 4}, {4, 1, 4, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 2, 1, 2}, {2, 0, 2, 1, 16}}},
      {{{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}},
       {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}},
       {{2, 0, 2, 1, 16}, {4, 1, 2, 2, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 1, 16}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}},
      {{{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}},
       {{1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}, {2, 3, 2, 1, 8}, {2, 3, 2, 1, 8}, {1, 0, 2, 2, 16}, {1, 0, 2, 1, 32}},
       {{1, 2, 2, 2, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 2, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 2, 8}, {2, 3, 4, 1, 8}, {2, 3, 4, 1, 8}}}}},
    {Format::Q4_0, 5120, 2304,
     {
      {{{1, 2, 1, 2, 4}, {1, 2, 1, 2, 4}, {1, 2, 1, 2, 4}, {2, 1, 1, 1, 2}, {1, 2, 1, 2, 4}, {2, 1, 1, 1, 8}, {1, 3, 2, 1, 4}},
       {{1, 1, 2, 1, 2}, {1, 0, 2, 8, 4}, {1, 0, 2, 8, 4}, {4, 1, 1, 1, 2}, {1, 2, 4, 2, 8}, {1, 3, 2, 1, 2}, {1, 2, 2, 2, 8}},
       {{1, 1, 2, 1, 2}, {1, 0, 2, 8, 4}, {1, 0, 2, 8, 4}, {4, 1, 1, 1, 2}, {1, 2, 4, 2, 8}, {1, 2, 2, 2, 8}, {1, 2, 2, 2, 4}}},
      {{{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 8}, {2, 0, 2, 1, 8}},
       {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}},
       {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {4, 1, 4, 2, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}}},
      {{{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}, {2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}},
       {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {0, 1, 1, 2, 2}, {0, 1, 1, 3, 3}, {0, 1, 1, 3, 3}},
       {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {0, 1, 1, 1, 7}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}},
      {{{1, 2, 4, 2, 8}, {1, 2, 2, 2, 8}, {1, 2, 4, 2, 8}, {1, 1, 2, 1, 8}, {1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}},
       {{1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}, {4, 1, 1, 1, 4}, {4, 1, 1, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}},
       {{1, 2, 2, 1, 8}, {1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}, {4, 1, 1, 1, 4}, {2, 3, 2, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}}}},
    {Format::Q4_0, 2304, 5120,
     {
      {{{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {2, 1, 1, 2, 4}, {1, 2, 1, 1, 8}, {2, 1, 1, 2, 8}},
       {{1, 1, 1, 1, 8}, {2, 1, 2, 2, 8}, {1, 1, 1, 1, 8}, {1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}, {1, 3, 2, 2, 4}, {1, 3, 2, 2, 4}},
       {{1, 1, 1, 1, 8}, {2, 1, 1, 2, 8}, {1, 1, 1, 1, 8}, {1, 2, 2, 4, 4}, {1, 0, 2, 4, 8}, {4, 1, 1, 4, 8}, {4, 1, 1, 4, 8}}},
      {{{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}, {4, 1, 2, 2, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 6, 4}, {2, 0, 2, 4, 4}},
       {{2, 0, 2, 2, 8}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 4}, {2, 0, 2, 1, 16}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}},
       {{4, 1, 4, 2, 8}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 4}, {2, 0, 2, 1, 16}, {4, 1, 1, 2, 4}, {4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}}},
      {{{2, 0, 2, 1, 16}, {4, 1, 1, 2, 4}, {4, 1, 2, 2, 4}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}},
       {{4, 1, 2, 2, 4}, {0, 1, 1, 2, 2}, {4, 1, 2, 2, 4}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}, {4, 1, 1, 2, 8}, {2, 0, 2, 2, 8}},
       {{4, 1, 2, 2, 4}, {0, 1, 1, 2, 2}, {4, 1, 2, 2, 4}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}},
      {{{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 1, 2, 2, 8}, {4, 1, 1, 2, 8}, {1, 2, 2, 4, 8}, {1, 1, 1, 2, 8}},
       {{1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {4, 1, 1, 2, 8}, {4, 1, 1, 4, 8}, {4, 1, 1, 4, 8}},
       {{1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {4, 1, 1, 2, 8}, {4, 1, 1, 4, 8}, {2, 3, 1, 2, 8}}}}},
    {Format::Q4_0, 3072, 12288,
     {
      {{{1, 1, 2, 4, 4}, {1, 1, 2, 4, 4}, {1, 1, 2, 4, 4}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 4, 4}, {2, 1, 2, 4, 8}},
       {{2, 1, 1, 4, 8}, {2, 1, 2, 4, 8}, {1, 1, 2, 4, 8}, {1, 3, 2, 2, 8}, {1, 3, 2, 2, 8}, {1, 1, 2, 4, 8}, {1, 1, 1, 4, 8}},
       {{2, 1, 1, 4, 8}, {1, 2, 2, 2, 8}, {1, 1, 2, 4, 8}, {1, 1, 2, 4, 8}, {1, 1, 2, 4, 8}, {1, 1, 2, 4, 8}, {1, 1, 2, 4, 8}}},
      {{{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {4, 1, 4, 4, 4}, {4, 1, 4, 4, 4}, {2, 0, 2, 2, 8}, {4, 1, 2, 4, 4}, {4, 1, 2, 4, 4}},
       {{4, 1, 1, 4, 8}, {4, 1, 2, 4, 8}, {4, 1, 4, 4, 8}, {4, 1, 4, 4, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}},
       {{4, 1, 1, 4, 4}, {2, 0, 2, 1, 16}, {4, 1, 4, 4, 4}, {4, 1, 4, 4, 4}, {4, 1, 4, 4, 4}, {4, 1, 2, 4, 4}, {4, 1, 2, 4, 4}}},
      {{{4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {4, 1, 2, 4, 4}, {4, 1, 1, 4, 4}, {4, 1, 2, 4, 4}, {4, 1, 2, 4, 4}},
       {{4, 1, 1, 2, 4}, {4, 1, 2, 4, 4}, {4, 1, 2, 4, 4}, {4, 1, 2, 2, 2}, {4, 1, 2, 2, 2}, {4, 1, 2, 4, 4}, {4, 1, 2, 4, 4}},
       {{4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 4, 4}, {4, 1, 2, 4, 4}}},
      {{{1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}, {1, 2, 2, 1, 8}, {4, 1, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}},
       {{1, 2, 2, 1, 8}, {1, 0, 2, 1, 32}, {1, 0, 2, 1, 32}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 2, 4, 8}, {1, 0, 2, 1, 32}},
       {{1, 2, 2, 1, 8}, {1, 0, 2, 1, 32}, {1, 0, 2, 1, 32}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 2, 4, 8}, {2, 3, 1, 1, 8}}}}},
    {Format::Q4_0, 4096, 3072,
     {
      {{{1, 1, 2, 1, 2}, {1, 1, 2, 1, 2}, {1, 1, 2, 1, 2}, {1, 2, 1, 2, 2}, {1, 2, 1, 1, 2}, {2, 1, 1, 1, 4}, {1, 1, 1, 1, 2}},
       {{1, 1, 2, 2, 4}, {1, 2, 2, 1, 8}, {1, 1, 1, 1, 4}, {4, 1, 2, 2, 4}, {4, 1, 1, 1, 8}, {1, 2, 1, 1, 2}, {1, 3, 2, 1, 8}},
       {{1, 1, 1, 1, 8}, {1, 2, 2, 1, 2}, {1, 1, 1, 1, 8}, {4, 1, 2, 2, 2}, {4, 1, 2, 2, 2}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}},
      {{{2, 1, 1, 1, 2}, {2, 0, 2, 1, 16}, {2, 1, 1, 1, 2}, {4, 1, 2, 2, 8}, {4, 1, 2, 2, 4}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}},
       {{2, 0, 2, 2, 8}, {4, 1, 2, 2, 4}, {2, 1, 2, 1, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}},
       {{2, 1, 1, 1, 2}, {4, 1, 2, 2, 4}, {2, 1, 2, 1, 8}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 4}}},
      {{{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}},
       {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 4, 4}, {4, 1, 1, 2, 4}},
       {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {0, 1, 1, 3, 3}, {4, 1, 1, 2, 4}}},
      {{{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 2, 2, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 1, 1, 8}},
       {{1, 2, 2, 2, 8}, {1, 1, 1, 1, 8}, {1, 0, 2, 2, 16}, {4, 1, 2, 2, 8}, {4, 1, 2, 2, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}},
       {{1, 1, 4, 1, 8}, {1, 2, 2, 1, 8}, {1, 0, 2, 2, 16}, {4, 1, 2, 2, 8}, {4, 1, 2, 2, 8}, {2, 3, 1, 1, 8}, {2, 3, 1, 1, 8}}}}},
    {Format::Q4_0, 3072, 4096,
     {
      {{{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 2, 4}, {1, 1, 2, 4, 4}},
       {{1, 2, 4, 2, 8}, {1, 1, 1, 1, 2}, {1, 2, 4, 2, 8}, {1, 1, 1, 1, 4}, {1, 0, 2, 4, 8}, {1, 3, 2, 2, 4}, {4, 1, 1, 2, 2}},
       {{1, 2, 4, 2, 8}, {1, 1, 1, 1, 8}, {1, 2, 4, 2, 8}, {1, 1, 1, 1, 8}, {1, 0, 2, 4, 8}, {1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}}},
      {{{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {4, 1, 2, 2, 4}, {2, 0, 2, 2, 8}, {4, 1, 2, 2, 4}, {2, 1, 1, 1, 2}},
       {{4, 1, 2, 2, 4}, {2, 0, 2, 1, 16}, {4, 1, 2, 2, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}},
       {{4, 1, 2, 2, 4}, {4, 1, 1, 2, 2}, {4, 1, 2, 2, 4}, {2, 1, 2, 2, 8}, {2, 1, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}},
      {{{4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}},
       {{2, 0, 2, 1, 16}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}, {4, 1, 2, 2, 2}, {4, 1, 2, 2, 2}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}},
       {{4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}},
      {{{1, 2, 2, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 4, 2, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 2, 8}, {1, 1, 2, 4, 8}},
       {{1, 2, 2, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {4, 1, 1, 1, 8}, {1, 0, 2, 2, 16}, {4, 1, 1, 2, 8}, {4, 1, 1, 4, 4}},
       {{1, 2, 4, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 2, 4, 8}, {4, 1, 1, 2, 8}}}}},
    {Format::Q4_0, 8192, 2048,
     {
      {{{1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {2, 1, 1, 1, 4}, {2, 1, 1, 2, 2}},
       {{1, 1, 2, 1, 8}, {1, 1, 2, 1, 4}, {1, 1, 2, 1, 8}, {4, 1, 2, 1, 8}, {1, 0, 2, 4, 8}, {2, 1, 1, 1, 8}, {1, 2, 2, 1, 4}},
       {{1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}, {4, 1, 4, 2, 8}, {4, 1, 4, 2, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}}},
      {{{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 4, 1, 8}, {2, 1, 4, 1, 4}, {2, 1, 2, 1, 2}, {2, 0, 2, 4, 4}},
       {{2, 1, 2, 1, 8}, {4, 1, 2, 1, 4}, {2, 1, 2, 1, 8}, {4, 1, 4, 2, 4}, {4, 1, 4, 2, 4}, {4, 1, 2, 2, 8}, {4, 1, 2, 2, 8}},
       {{4, 1, 1, 1, 4}, {4, 1, 4, 2, 4}, {4, 1, 1, 1, 4}, {4, 1, 4, 2, 4}, {4, 1, 4, 2, 8}, {4, 1, 1, 1, 4}, {4, 1, 1, 1, 8}}},
      {{{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 1, 2, 2}},
       {{4, 1, 2, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {4, 1, 1, 1, 2}, {2, 0, 2, 1, 16}},
       {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 8}, {4, 1, 2, 2, 4}}},
      {{{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 2, 1, 4}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 2, 1, 4}, {1, 2, 2, 1, 4}},
       {{1, 1, 1, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}},
       {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 2, 1, 8}, {4, 1, 4, 2, 8}, {4, 1, 4, 2, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}}}}},
    {Format::Q4_0, 2048, 4096,
     {
      {{{1, 1, 1, 1, 4}, {2, 1, 2, 4, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {2, 1, 1, 2, 4}, {1, 1, 2, 2, 2}, {1, 1, 1, 2, 8}},
       {{1, 1, 1, 1, 4}, {1, 2, 2, 1, 8}, {1, 1, 2, 2, 8}, {1, 0, 2, 4, 8}, {2, 1, 1, 2, 4}, {1, 2, 1, 1, 8}, {4, 1, 1, 2, 8}},
       {{2, 1, 1, 1, 4}, {1, 2, 2, 1, 8}, {1, 1, 2, 2, 8}, {4, 1, 2, 4, 8}, {4, 1, 1, 2, 2}, {4, 1, 1, 4, 8}, {1, 1, 2, 4, 8}}},
      {{{2, 0, 2, 3, 4}, {2, 1, 2, 1, 2}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 0, 2, 4, 4}, {4, 1, 1, 4, 4}},
       {{2, 0, 2, 2, 8}, {4, 1, 2, 2, 4}, {2, 1, 1, 1, 2}, {4, 1, 1, 2, 4}, {4, 1, 2, 4, 8}, {2, 0, 2, 4, 4}, {4, 1, 1, 2, 8}},
       {{2, 0, 2, 2, 8}, {4, 1, 2, 2, 4}, {2, 1, 1, 1, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 4, 8}, {4, 1, 1, 4, 8}}},
      {{{4, 1, 1, 2, 2}, {4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {4, 1, 2, 2, 2}, {4, 1, 2, 2, 2}, {2, 0, 2, 6, 4}, {4, 1, 1, 4, 4}},
       {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 8}, {4, 1, 2, 2, 8}, {2, 0, 2, 2, 8}, {4, 1, 1, 4, 4}},
       {{4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {4, 1, 2, 2, 4}, {4, 1, 2, 2, 8}, {4, 1, 2, 2, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 4, 4}}},
      {{{1, 1, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}},
       {{1, 1, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {2, 3, 1, 1, 4}, {2, 3, 1, 1, 8}, {2, 3, 1, 2, 4}, {4, 1, 1, 4, 8}},
       {{1, 2, 4, 1, 8}, {1, 2, 2, 1, 8}, {1, 0, 2, 2, 16}, {2, 3, 1, 1, 8}, {2, 3, 1, 1, 8}, {4, 1, 1, 4, 8}, {4, 1, 1, 4, 8}}}}},
    {Format::Q4_0, 3072, 1536,
     {
      {{{2, 1, 2, 2, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 2}, {1, 1, 2, 1, 4}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}},
       {{1, 2, 4, 1, 8}, {1, 1, 2, 1, 8}, {1, 2, 2, 1, 4}, {2, 1, 2, 2, 4}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {4, 1, 1, 1, 8}},
       {{2, 1, 2, 2, 4}, {1, 1, 2, 1, 2}, {2, 1, 2, 2, 8}, {4, 1, 1, 1, 8}, {1, 1, 1, 1, 4}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}},
      {{{2, 0, 2, 1, 16}, {2, 1, 2, 1, 2}, {2, 1, 2, 1, 4}, {2, 0, 2, 3, 4}, {2, 1, 1, 1, 2}, {4, 1, 1, 1, 8}, {2, 1, 1, 1, 8}},
       {{2, 0, 2, 2, 8}, {2, 1, 2, 1, 2}, {2, 0, 2, 4, 4}, {4, 1, 1, 1, 2}, {2, 0, 2, 2, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}},
       {{2, 0, 2, 4, 4}, {2, 1, 2, 1, 2}, {2, 0, 2, 4, 4}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}},
      {{{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 3, 4}, {2, 0, 2, 1, 16}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 4}},
       {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {4, 1, 2, 2, 4}, {2, 0, 2, 2, 8}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}},
       {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {4, 1, 2, 2, 2}, {2, 0, 2, 2, 8}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}},
      {{{1, 2, 2, 1, 4}, {1, 2, 2, 1, 4}, {1, 2, 2, 1, 4}, {1, 2, 2, 1, 8}, {1, 1, 2, 2, 4}, {1, 2, 2, 1, 4}, {1, 2, 2, 1, 4}},
       {{1, 2, 4, 1, 8}, {1, 0, 2, 2, 16}, {1, 2, 2, 1, 8}, {4, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}},
       {{1, 2, 4, 1, 8}, {1, 0, 2, 4, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 4}, {1, 1, 1, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}}}},
    {Format::Q4_0, 1536, 1536,
     {
      {{{2, 1, 1, 1, 2}, {1, 1, 4, 2, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 2, 2, 4}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}},
       {{2, 1, 2, 2, 2}, {1, 2, 2, 1, 4}, {1, 2, 2, 1, 4}, {1, 2, 2, 1, 2}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}},
       {{1, 2, 2, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 8}, {2, 1, 1, 2, 8}, {1, 2, 1, 1, 8}, {4, 1, 1, 2, 8}}},
      {{{2, 0, 2, 4, 4}, {2, 0, 2, 3, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 2}, {2, 0, 2, 1, 16}},
       {{4, 1, 1, 1, 4}, {4, 1, 1, 1, 4}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {4, 1, 1, 1, 8}, {2, 0, 2, 4, 4}, {2, 0, 2, 3, 4}},
       {{4, 1, 1, 1, 2}, {2, 1, 1, 1, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}},
      {{{2, 0, 2, 1, 16}, {4, 1, 2, 2, 2}, {2, 0, 2, 2, 8}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}},
       {{2, 0, 2, 2, 8}, {4, 1, 2, 2, 2}, {2, 0, 2, 4, 4}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}},
       {{4, 1, 1, 2, 2}, {4, 1, 2, 2, 2}, {2, 0, 2, 4, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}},
      {{{1, 2, 2, 1, 4}, {1, 1, 2, 1, 8}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 2, 2, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 2, 2, 8}},
       {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}, {1, 1, 1, 2, 8}, {1, 2, 1, 1, 8}},
       {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}, {2, 3, 1, 1, 8}, {1, 2, 1, 1, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}}}},
};
constexpr const ShapePicks* measured_shape(Format format, int N, int K) {
    for (const ShapePicks& s : kPicks) {
        if (s.format == format && s.N == N && s.K == K) return &s;
    }
    return nullptr;
}
// ActF32 always takes q4_gemv_kernel; only the shape of its grid was measured.
struct FloatPick {
    unsigned char warps, blocks;  // per block, per SM
};
struct FloatPicks {
    Format format;
    int N, K;
    FloatPick p[3][3][kCardCount];  // [M = 1, 4, 8][no PDL, linked, linked with early trigger][card]
};
inline constexpr FloatPicks kFloatPicks[] = {
    {Format::Q4_K, 12288, 3072,
     {{{{16, 2}, {16, 2}, {32, 1}, {8, 3}, {8, 3}, {16, 2}, {16, 2}}, {{16, 2}, {32, 1}, {32, 1}, {16, 2}, {16, 2}, {8, 4}, {8, 4}}, {{32, 1}, {32, 1}, {32, 1}, {16, 2}, {16, 2}, {16, 1}, {8, 4}}},
      {{{16, 1}, {16, 1}, {8, 3}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {16, 1}, {8, 3}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {16, 1}, {8, 3}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_K, 5120, 2304,
     {{{{8, 3}, {8, 3}, {8, 3}, {16, 1}, {8, 3}, {4, 4}, {16, 1}}, {{16, 2}, {16, 2}, {16, 2}, {8, 4}, {8, 4}, {4, 8}, {4, 8}}, {{16, 2}, {16, 2}, {16, 2}, {16, 1}, {8, 2}, {8, 2}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {4, 8}, {4, 8}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {4, 4}, {4, 4}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 2}, {8, 2}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 2}, {8, 2}}}}},
    {Format::Q4_K, 2304, 5120,
     {{{{16, 1}, {16, 1}, {8, 3}, {16, 1}, {4, 4}, {4, 4}, {16, 1}}, {{16, 2}, {16, 2}, {16, 2}, {16, 2}, {16, 2}, {8, 3}, {8, 3}}, {{16, 2}, {16, 2}, {16, 2}, {8, 2}, {8, 2}, {4, 4}, {8, 3}}},
      {{{16, 1}, {16, 1}, {16, 1}, {4, 6}, {16, 1}, {8, 2}, {8, 4}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 2}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 2}, {16, 1}, {8, 3}}}}},
    {Format::Q4_K, 3072, 12288,
     {{{{16, 2}, {32, 1}, {16, 2}, {32, 1}, {16, 2}, {16, 1}, {16, 1}}, {{16, 2}, {16, 2}, {32, 1}, {16, 2}, {32, 1}, {8, 4}, {32, 1}}, {{16, 2}, {16, 2}, {16, 2}, {16, 2}, {16, 2}, {8, 4}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 2}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 2}, {16, 1}, {16, 1}, {8, 3}, {8, 3}}, {{16, 1}, {16, 1}, {16, 2}, {16, 1}, {16, 1}, {8, 4}, {8, 4}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_K, 4096, 3072,
     {{{{8, 3}, {8, 3}, {8, 3}, {16, 1}, {16, 1}, {8, 2}, {8, 2}}, {{16, 2}, {16, 2}, {16, 2}, {8, 4}, {8, 4}, {8, 3}, {8, 3}}, {{16, 2}, {16, 2}, {16, 2}, {8, 2}, {16, 1}, {8, 2}, {4, 4}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {4, 4}, {4, 4}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 3}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 3}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {4, 8}, {4, 8}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 2}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 2}, {16, 1}}}}},
    {Format::Q4_K, 3072, 4096,
     {{{{8, 3}, {8, 3}, {8, 3}, {16, 1}, {16, 1}, {8, 2}, {8, 2}}, {{16, 2}, {16, 2}, {16, 2}, {8, 4}, {4, 8}, {4, 6}, {4, 6}}, {{16, 2}, {16, 2}, {16, 2}, {16, 1}, {16, 1}, {4, 4}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 4}, {8, 3}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 3}, {8, 3}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_K, 8192, 2048,
     {{{{16, 2}, {16, 2}, {8, 3}, {8, 3}, {4, 6}, {4, 4}, {4, 4}}, {{16, 2}, {16, 2}, {16, 2}, {16, 2}, {16, 2}, {8, 3}, {8, 3}}, {{16, 2}, {16, 2}, {16, 2}, {8, 2}, {8, 2}, {4, 4}, {4, 4}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_K, 2048, 4096,
     {{{{8, 3}, {8, 3}, {8, 3}, {8, 2}, {8, 2}, {4, 3}, {4, 3}}, {{16, 2}, {16, 2}, {8, 4}, {8, 4}, {16, 2}, {8, 3}, {8, 3}}, {{16, 2}, {16, 2}, {8, 2}, {8, 2}, {8, 2}, {8, 3}, {4, 6}}},
      {{{16, 1}, {8, 3}, {16, 1}, {4, 4}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {8, 2}, {8, 2}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {8, 2}, {8, 2}, {16, 1}, {16, 1}}}}},
    {Format::Q4_K, 3072, 1536,
     {{{{8, 2}, {8, 2}, {4, 4}, {16, 1}, {16, 1}, {32, 1}, {32, 1}}, {{16, 2}, {16, 2}, {16, 2}, {8, 4}, {8, 3}, {8, 3}, {8, 3}}, {{8, 2}, {8, 2}, {8, 2}, {8, 2}, {8, 2}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {4, 3}, {16, 1}, {4, 6}, {8, 4}}, {{16, 1}, {16, 1}, {16, 1}, {8, 3}, {16, 1}, {8, 3}, {8, 4}}, {{16, 1}, {16, 1}, {16, 1}, {8, 3}, {16, 1}, {8, 3}, {8, 4}}},
      {{{16, 1}, {16, 1}, {16, 1}, {4, 3}, {16, 1}, {4, 6}, {4, 6}}, {{16, 1}, {16, 1}, {8, 2}, {8, 2}, {16, 1}, {16, 1}, {8, 2}}, {{16, 1}, {16, 1}, {8, 2}, {8, 2}, {16, 1}, {16, 1}, {8, 2}}}}},
    {Format::Q4_K, 1536, 1536,
     {{{{16, 1}, {8, 2}, {8, 4}, {8, 3}, {16, 1}, {8, 4}, {8, 4}}, {{16, 1}, {8, 4}, {4, 8}, {8, 3}, {16, 1}, {8, 3}, {8, 3}}, {{16, 1}, {16, 1}, {8, 2}, {8, 2}, {16, 1}, {8, 4}, {8, 2}}},
      {{{16, 1}, {4, 3}, {8, 2}, {8, 3}, {8, 4}, {16, 1}, {8, 3}}, {{16, 1}, {8, 3}, {16, 1}, {8, 3}, {8, 3}, {16, 1}, {16, 1}}, {{16, 1}, {8, 3}, {16, 1}, {8, 4}, {8, 4}, {16, 1}, {16, 1}}},
      {{{16, 1}, {4, 3}, {16, 1}, {4, 3}, {4, 6}, {16, 1}, {16, 1}}, {{16, 1}, {8, 2}, {8, 2}, {16, 1}, {16, 1}, {8, 2}, {8, 2}}, {{16, 1}, {8, 2}, {8, 2}, {16, 1}, {16, 1}, {16, 1}, {8, 3}}}}},
    {Format::Q4_0, 12288, 3072,
     {{{{8, 3}, {8, 3}, {8, 3}, {8, 3}, {8, 3}, {8, 2}, {8, 2}}, {{16, 2}, {16, 2}, {8, 3}, {8, 4}, {8, 4}, {16, 2}, {16, 2}}, {{16, 2}, {16, 2}, {8, 3}, {8, 4}, {16, 2}, {8, 2}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_0, 5120, 2304,
     {{{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 2}, {8, 1}}, {{16, 2}, {16, 2}, {16, 2}, {16, 1}, {16, 2}, {8, 4}, {8, 4}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {4, 4}, {4, 8}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_0, 2304, 5120,
     {{{{8, 2}, {16, 1}, {16, 1}, {4, 3}, {4, 4}, {4, 3}, {16, 1}}, {{16, 2}, {16, 2}, {16, 2}, {16, 2}, {16, 2}, {16, 1}, {4, 8}}, {{16, 2}, {16, 2}, {16, 2}, {8, 2}, {8, 2}, {4, 4}, {4, 8}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {8, 2}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_0, 3072, 12288,
     {{{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 2}, {16, 2}, {16, 2}, {16, 2}, {16, 2}, {8, 4}, {16, 1}}, {{16, 2}, {16, 2}, {16, 1}, {16, 1}, {16, 1}, {16, 2}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_0, 4096, 3072,
     {{{{8, 3}, {8, 3}, {8, 3}, {16, 1}, {16, 1}, {16, 1}, {4, 3}}, {{16, 2}, {16, 2}, {16, 2}, {8, 4}, {8, 4}, {16, 1}, {4, 8}}, {{16, 2}, {16, 2}, {16, 2}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {4, 4}, {4, 6}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_0, 3072, 4096,
     {{{{8, 2}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 1}}, {{16, 2}, {16, 2}, {16, 2}, {8, 4}, {8, 4}, {16, 1}, {16, 1}}, {{16, 2}, {16, 2}, {16, 2}, {16, 1}, {8, 2}, {4, 4}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {4, 8}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_0, 8192, 2048,
     {{{{8, 3}, {8, 3}, {8, 3}, {8, 3}, {8, 3}, {4, 3}, {4, 3}}, {{16, 2}, {16, 2}, {16, 2}, {16, 2}, {16, 2}, {16, 1}, {16, 1}}, {{16, 2}, {16, 2}, {16, 2}, {16, 2}, {16, 2}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 3}, {8, 3}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_0, 2048, 4096,
     {{{{16, 1}, {16, 1}, {8, 3}, {16, 1}, {16, 1}, {8, 1}, {4, 3}}, {{16, 2}, {16, 2}, {16, 2}, {8, 2}, {16, 1}, {4, 8}, {4, 8}}, {{16, 1}, {8, 2}, {8, 2}, {16, 1}, {8, 2}, {4, 8}, {8, 4}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {8, 4}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {4, 4}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {4, 4}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_0, 3072, 1536,
     {{{{16, 1}, {16, 1}, {16, 1}, {8, 1}, {8, 1}, {8, 1}, {8, 1}}, {{16, 2}, {8, 2}, {8, 2}, {8, 4}, {8, 4}, {16, 2}, {8, 4}}, {{8, 2}, {8, 2}, {8, 2}, {8, 2}, {8, 2}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {4, 3}, {16, 1}, {4, 6}, {4, 6}}, {{16, 1}, {16, 1}, {16, 1}, {8, 3}, {16, 1}, {8, 4}, {8, 4}}, {{16, 1}, {16, 1}, {16, 1}, {8, 3}, {16, 1}, {8, 4}, {8, 4}}},
      {{{16, 1}, {16, 1}, {16, 1}, {4, 3}, {16, 1}, {4, 6}, {4, 6}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}, {16, 1}}}}},
    {Format::Q4_0, 1536, 1536,
     {{{{8, 1}, {8, 1}, {4, 4}, {4, 3}, {8, 1}, {8, 4}, {8, 4}}, {{8, 1}, {8, 4}, {8, 4}, {16, 2}, {16, 1}, {8, 3}, {8, 4}}, {{16, 1}, {16, 1}, {16, 1}, {8, 2}, {16, 1}, {32, 1}, {8, 3}}},
      {{{16, 1}, {4, 3}, {16, 1}, {4, 6}, {4, 8}, {16, 1}, {16, 1}}, {{16, 1}, {8, 3}, {16, 1}, {8, 3}, {4, 3}, {16, 1}, {16, 1}}, {{16, 1}, {8, 3}, {8, 1}, {8, 4}, {8, 4}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}, {4, 6}, {4, 3}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {8, 2}, {16, 1}, {16, 1}, {8, 4}, {8, 4}}, {{16, 1}, {16, 1}, {8, 2}, {16, 1}, {16, 1}, {8, 2}, {8, 4}}}}},
};
constexpr const FloatPicks* measured_float(Format format, int N, int K) {
    for (const FloatPicks& s : kFloatPicks) {
        if (s.format == format && s.N == N && s.K == K) return &s;
    }
    return nullptr;
}
// Every other shape, and every card with another number of SMs: a rule by tier, by rows per SM (N / sm_count) and by K, fitted to the sweeps behind the
// tables; cases near the middle of a cell count most, those of other tiers less (ActF32: the same). With one shape left out of the fit at a time, its choice was 3.9%
// slower than the best configuration in the median, 14% at the 90th percentile and 35% at worst; with one card left out 3.6%, 13% and 37%
// (ActF32: 90th percentile 4% and 3%, at worst 18% and 17%). A shape that matters should be measured and added to the tables.
constexpr int kRowsPerSm[] = {11, 16, 23, 32, 45, 64, 91, 128, 181};  // limits between the steps
constexpr int kRuleSteps = 10;
constexpr int rule_column(int K) { return (K > 2048) + (K > 3072); }
inline constexpr Pick kRule[4][3][3][kRuleSteps][3] = {  // [as kPicks][as kPicks][tier][rows per SM][rule_column(K)]
    {{{{{1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 2, 8}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 2, 8}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 2}}, {{1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}}, {{2, 1, 1, 1, 4}, {2, 1, 1, 1, 2}, {1, 1, 1, 1, 4}}, {{2, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}, {{1, 1, 2, 1, 2}, {1, 1, 2, 1, 2}, {1, 1, 2, 1, 2}}},
      {{{1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 2, 8}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 2, 8}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 4}}, {{1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 4}}, {{1, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}, {{2, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}, {{1, 1, 2, 1, 2}, {1, 1, 2, 1, 2}, {1, 1, 2, 1, 2}}},
      {{{1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 2, 8}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 2, 8}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 4}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {1, 1, 1, 1, 4}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 4}}, {{2, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}, {{2, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}, {{1, 1, 2, 1, 2}, {1, 1, 2, 1, 2}, {1, 1, 2, 1, 2}}}},
     {{{{1, 2, 2, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 2, 4, 8}}, {{1, 0, 2, 2, 16}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 0, 2, 2, 16}, {1, 2, 2, 2, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 2, 2, 8}, {1, 2, 2, 2, 8}, {2, 1, 1, 2, 8}}, {{1, 0, 2, 3, 8}, {1, 0, 2, 3, 8}, {1, 0, 2, 4, 8}}, {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {1, 0, 2, 4, 8}}, {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 4}, {1, 0, 2, 4, 8}}, {{1, 0, 2, 8, 4}, {1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}}, {{1, 0, 2, 4, 8}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}}, {{1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}}},
      {{{1, 2, 2, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 2, 4, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 1, 1, 4}, {1, 2, 1, 1, 8}}, {{1, 2, 2, 1, 2}, {1, 2, 2, 2, 8}, {2, 1, 1, 2, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 0, 2, 4, 8}}, {{2, 1, 2, 4, 8}, {1, 1, 1, 1, 8}, {1, 0, 2, 4, 8}}, {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {1, 0, 2, 4, 8}}, {{2, 1, 1, 1, 8}, {1, 0, 2, 8, 4}, {1, 0, 2, 4, 8}}, {{1, 0, 2, 8, 4}, {1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}}, {{2, 1, 1, 1, 4}, {1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}}},
      {{{1, 2, 2, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 2, 4, 8}}, {{1, 0, 2, 2, 16}, {1, 2, 1, 1, 4}, {1, 2, 1, 1, 8}}, {{1, 2, 2, 1, 2}, {1, 2, 2, 2, 8}, {1, 2, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {2, 1, 1, 2, 8}}, {{2, 1, 2, 4, 8}, {1, 1, 1, 1, 8}, {1, 0, 2, 4, 8}}, {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {1, 0, 2, 4, 8}}, {{1, 0, 2, 8, 4}, {1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}}, {{1, 0, 2, 8, 4}, {1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}}, {{1, 0, 2, 4, 8}, {2, 1, 1, 1, 4}, {2, 1, 1, 1, 4}}, {{1, 1, 2, 1, 4}, {1, 1, 2, 1, 8}, {2, 1, 1, 1, 4}}}},
     {{{{2, 1, 1, 4, 8}, {2, 1, 1, 4, 8}, {2, 1, 1, 4, 8}}, {{2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}, {2, 1, 1, 4, 4}}, {{2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}, {2, 1, 1, 2, 4}}, {{2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}}, {{1, 1, 1, 1, 4}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 4}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {1, 1, 1, 2, 4}}, {{2, 1, 1, 1, 2}, {1, 0, 2, 4, 8}, {1, 1, 1, 1, 2}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}}, {{1, 1, 1, 1, 2}, {1, 1, 2, 1, 8}, {1, 1, 1, 1, 8}}},
      {{{2, 1, 1, 4, 8}, {2, 1, 1, 4, 8}, {2, 1, 1, 4, 8}}, {{2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}, {2, 1, 1, 4, 4}}, {{2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}, {2, 1, 1, 2, 4}}, {{1, 1, 1, 1, 4}, {2, 1, 1, 2, 8}, {1, 0, 2, 4, 8}}, {{1, 1, 1, 1, 4}, {1, 1, 1, 1, 8}, {1, 0, 2, 4, 8}}, {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 2}}, {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 8}, {2, 1, 1, 1, 2}}, {{1, 0, 2, 8, 4}, {1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}}, {{2, 1, 1, 1, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 2, 1, 8}, {1, 1, 2, 1, 8}}},
      {{{2, 1, 1, 4, 8}, {2, 1, 1, 4, 8}, {2, 1, 1, 4, 8}}, {{2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}, {2, 1, 1, 4, 4}}, {{2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}, {2, 1, 1, 2, 4}}, {{1, 1, 1, 1, 8}, {2, 1, 1, 2, 8}, {2, 1, 1, 2, 8}}, {{1, 1, 1, 1, 4}, {1, 1, 1, 1, 4}, {1, 1, 1, 1, 8}}, {{2, 1, 1, 1, 8}, {2, 1, 1, 1, 2}, {1, 1, 1, 2, 4}}, {{2, 1, 1, 1, 8}, {1, 1, 1, 1, 2}, {1, 1, 1, 2, 4}}, {{1, 0, 2, 8, 4}, {1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}}}},
    {{{{{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 0, 2, 4, 4}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 8}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}}, {{2, 1, 1, 1, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 1, 1, 1, 2}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}},
      {{{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 0, 2, 4, 4}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 8}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}}, {{2, 1, 1, 1, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}}, {{2, 0, 2, 3, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 8, 4}}},
      {{{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 0, 2, 4, 4}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 8}}, {{2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}}, {{2, 1, 1, 1, 4}, {2, 1, 1, 1, 2}, {2, 1, 1, 1, 2}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}}},
     {{{{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 1, 8}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 1, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 8, 4}}},
      {{{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 1, 8}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 1, 8}, {2, 1, 1, 1, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 8, 4}}},
      {{{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 1, 8}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 1, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}}},
     {{{{4, 1, 1, 4, 4}, {4, 1, 1, 4, 8}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 8, 4}}},
      {{{4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 8, 4}, {4, 1, 1, 1, 2}}},
      {{{4, 1, 1, 4, 4}, {4, 1, 1, 4, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 8, 4}}}}},
    {{{{{4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 4}}, {{4, 1, 1, 2, 2}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}, {{4, 1, 1, 4, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}},
      {{{4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 4}}, {{4, 1, 1, 2, 2}, {4, 1, 1, 2, 2}, {4, 1, 1, 2, 4}}, {{2, 0, 2, 3, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}},
      {{{4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 4}}, {{4, 1, 1, 2, 2}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}, {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}}},
     {{{{2, 0, 2, 4, 4}, {4, 1, 1, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}},
      {{{2, 0, 2, 4, 4}, {4, 1, 1, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}},
      {{{2, 0, 2, 4, 4}, {4, 1, 1, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 4, 4}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}}},
     {{{{4, 1, 1, 2, 4}, {4, 1, 1, 2, 8}, {4, 1, 1, 2, 8}}, {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}},
      {{{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 8}}, {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}},
      {{{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 8}}, {{4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}, {4, 1, 1, 2, 4}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 2, 8}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}, {{2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}, {2, 0, 2, 1, 16}}}}},
    {{{{{1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}}, {{1, 1, 2, 4, 8}, {1, 1, 2, 4, 8}, {1, 1, 1, 2, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}},
      {{{1, 1, 1, 1, 8}, {1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}}, {{1, 2, 2, 1, 4}, {1, 1, 2, 4, 8}, {1, 1, 1, 2, 8}}, {{1, 2, 2, 1, 4}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}}, {{1, 1, 2, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}},
      {{{1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}, {1, 1, 1, 2, 8}}, {{1, 1, 2, 4, 8}, {1, 1, 2, 4, 8}, {1, 1, 1, 2, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}}},
     {{{{1, 2, 1, 1, 8}, {1, 2, 1, 2, 8}, {1, 2, 1, 2, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 2, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 0, 2, 3, 8}, {1, 0, 2, 3, 8}, {1, 0, 2, 2, 16}}, {{1, 2, 2, 1, 8}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}}, {{1, 2, 2, 1, 8}, {1, 0, 2, 2, 16}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}}},
      {{{1, 2, 1, 1, 8}, {1, 2, 1, 2, 8}, {1, 2, 1, 2, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 2, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 0, 2, 3, 8}, {1, 2, 1, 1, 8}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 3, 8}, {1, 0, 2, 3, 8}, {1, 0, 2, 2, 16}}, {{1, 2, 2, 1, 8}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 2, 16}, {1, 1, 1, 1, 8}, {1, 0, 2, 2, 16}}, {{1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}}},
      {{{1, 2, 1, 1, 8}, {1, 2, 1, 2, 8}, {1, 2, 1, 2, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 2, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 1, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 0, 2, 2, 16}}, {{1, 1, 1, 1, 8}, {1, 0, 2, 3, 8}, {1, 0, 2, 2, 16}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 4, 8}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}}}},
     {{{{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 2, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 1, 1, 8}, {1, 0, 2, 3, 8}, {1, 0, 2, 3, 8}}, {{1, 2, 2, 1, 8}, {1, 1, 2, 1, 8}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}, {1, 0, 2, 2, 16}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}}},
      {{{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 2, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}}, {{1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 4, 8}, {1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 1, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}}},
      {{{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 2, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}, {1, 2, 1, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 0, 2, 2, 16}}, {{1, 2, 2, 1, 8}, {1, 0, 2, 2, 16}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}, {1, 0, 2, 2, 16}}, {{1, 0, 2, 4, 8}, {1, 0, 2, 4, 8}, {1, 2, 2, 1, 8}}, {{1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}, {1, 2, 2, 1, 8}}}}}};
inline constexpr FloatPick kFloatRule[3][3][3][kRuleSteps][3] = {
    {{{{{8, 3}, {16, 1}, {4, 3}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {8, 3}, {8, 3}}, {{8, 3}, {8, 3}, {8, 3}}},
      {{{8, 3}, {16, 1}, {4, 3}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {8, 3}, {8, 3}}, {{8, 3}, {8, 3}, {8, 3}}},
      {{{8, 3}, {16, 1}, {4, 3}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {8, 3}, {8, 3}}, {{8, 3}, {8, 3}, {8, 3}}}},
     {{{{8, 4}, {8, 3}, {4, 8}}, {{8, 4}, {8, 4}, {4, 8}}, {{8, 4}, {8, 4}, {8, 4}}, {{8, 4}, {8, 4}, {8, 4}}, {{8, 4}, {8, 4}, {8, 4}}, {{8, 4}, {8, 4}, {16, 2}}, {{8, 4}, {8, 4}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}},
      {{{8, 4}, {8, 3}, {4, 8}}, {{8, 4}, {8, 4}, {4, 8}}, {{8, 4}, {8, 4}, {8, 4}}, {{8, 4}, {8, 4}, {8, 4}}, {{8, 4}, {8, 4}, {8, 4}}, {{8, 4}, {8, 4}, {16, 2}}, {{8, 4}, {8, 4}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}},
      {{{8, 4}, {8, 3}, {4, 8}}, {{8, 4}, {8, 4}, {4, 8}}, {{8, 4}, {8, 4}, {8, 4}}, {{8, 4}, {8, 4}, {8, 4}}, {{8, 4}, {8, 4}, {8, 4}}, {{8, 4}, {8, 4}, {16, 2}}, {{8, 4}, {8, 4}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}}},
     {{{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {4, 4}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {8, 2}}, {{8, 2}, {8, 2}, {8, 2}}, {{16, 1}, {16, 1}, {8, 2}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {4, 4}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {8, 2}}, {{8, 2}, {8, 2}, {8, 2}}, {{16, 1}, {16, 1}, {8, 2}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {4, 4}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {8, 2}}, {{8, 2}, {8, 2}, {8, 2}}, {{16, 1}, {16, 1}, {8, 2}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}, {{16, 2}, {16, 2}, {16, 2}}}}},
    {{{{{16, 1}, {16, 1}, {16, 1}}, {{4, 6}, {16, 1}, {16, 1}}, {{4, 8}, {4, 8}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{4, 6}, {16, 1}, {16, 1}}, {{4, 8}, {4, 8}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{4, 6}, {16, 1}, {16, 1}}, {{4, 8}, {4, 8}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}}},
     {{{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}}},
     {{{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{8, 3}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}}}},
    {{{{{16, 1}, {16, 1}, {16, 1}}, {{4, 6}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{4, 6}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{4, 6}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}}},
     {{{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}}},
     {{{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}},
      {{{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}, {{16, 1}, {16, 1}, {16, 1}}}}}};
constexpr int pick_use(int M, bool quantises) { return quantises ? 3 : M == 1 ? 0 : M == 4 ? 1 : 2; }

struct Variant {
    int rows, spread;
};
// q4_gemv_kernel: the variant that default_config() takes.
template <class Act>
constexpr Variant general_variant(int M, int K) {
    if (std::is_same<Act, ActF32>::value) return M > 1 ? Variant{2, 4} : Variant{1, K % 1024 == 0 ? 1 : 4};
    return M > 1 ? Variant{2, 2} : Variant{1, 2};
}

// c with the values of a table entry. A row of K weights can only be cut into so many slices.
inline Config with_pick(Config c, const Pick& p, int K) {
    c.mma = p.rows == 0;
    c.warps = p.warps;
    if (!c.mma && p.batch == 0) {
        c.rows = p.rows;
        c.spread = p.groups;
        c.blocks_per_sm = p.split;
        return c;
    }
    c.rows = c.mma ? 1 : p.rows;
    c.batch = c.mma ? 0 : p.batch;
    c.groups = p.groups;
    c.split = p.split;
    const int most = c.mma ? K / 256 : (K / 32 + 31) / 32;
    while (c.split > most) {
        c.split = c.mma ? most : c.split / 2;
        if (c.mma) c.warps = c.split;
    }
    return c;
}

// A configuration for this card and shape. Call it once per shape. Act: activation type of the launch; pdl: will it be linked to the kernel in
// front? early_trigger: see the comment at the top; only the caller knows whether it is allowed. sum: as in GroupedGemv; it matters for lists with
// M = 1 on BW_SMALL, where the fastest kernel for sums would need more than 64 registers. list: experts = 1 means a dense matrix; set this if it is
// a list with one slot.
// Config::exact_shape tells whether exactly this case was measured on a card with this many SMs.
template <typename Act = ActQ81>
inline Config default_config(const Card& card, Format format, int M, int N, int K, int experts, bool pdl = true, bool early_trigger = false, bool sum = false, bool list = false) {
    constexpr bool kFloat = std::is_same<Act, ActF32>::value, kQuantise = std::is_same<Act, ActF32ToQ81>::value;
    const bool small_card = card.tier == Tier::BW_SMALL;
    Config c;
    c.format = format;
    c.sm_count = card.sm_count;
    c.early_trigger = early_trigger;
    if ((M != 1 && (kQuantise || (M != 4 && M != 8))) || N < 1 || K < 256 || K % 256 || experts < 1 || card.sm_count < 1) return c;  // launch() refuses these
    const auto shape = [&c](int warps, int blocks) { c.warps = warps; c.blocks_per_sm = blocks; };
    const int column = card_column(card), use = pick_use(M, kQuantise), order = !pdl ? 0 : early_trigger ? 2 : 1, tier = static_cast<int>(card.tier);
    const bool dense = experts == 1 && !list;
    int step = 0;
    while (step + 1 < kRuleSteps && N >= kRowsPerSm[step] * card.sm_count) ++step;
    if (kFloat && dense) {
        const FloatPicks* measured = column < 0 ? nullptr : measured_float(format, N, K);
        const FloatPick p = measured ? measured->p[use][order][column] : kFloatRule[use][order][tier][step][rule_column(K)];
        const Variant v = general_variant<Act>(M, K);
        c.rows = v.rows;
        c.spread = v.spread;
        shape(p.warps, p.blocks);
        c.exact_shape = measured && !sum;
        return c;
    }
    if (dense) {
        const ShapePicks* measured = column < 0 ? nullptr : measured_shape(format, N, K);
        const Pick p = measured ? measured->p[use][order][column] : kRule[use][order][tier][step][rule_column(K)];
        c.exact_shape = measured && !sum;
        return with_pick(c, p, K);
    }
    if (std::is_same<Act, ActQ81>::value && format == Format::Q4_K && M == 1 && column >= 0) {  // the lists that were measured
        constexpr int kLists[][4] = {{2304, 5120, 6, 0}, {5120, 2304, 6, 0}, {5120, 2304, 6, 1}, {3072, 1536, 16, 0}, {1536, 1536, 16, 0}, {1536, 1536, 16, 1}};  // N, K, slots, sum
        for (const auto& l : kLists) c.exact_shape |= N == l[0] && K == l[1] && experts == l[2] && sum == (l[3] != 0);
    }
    if (!kFloat && !kQuantise && experts <= kMaxListed && !(sum && M == 1 && small_card)) {
        c.rows = 2;
        c.batch = 1;
        c.warps = 4;
        c.split = K > 1024 && N < 24 * card.sm_count ? 2 : 1;  // few rows: more warps by cutting them
        return c;
    }
    const Variant v = general_variant<Act>(M, K);
    c.rows = v.rows;
    c.spread = v.spread;
    const double bytes_per_sm = static_cast<double>(N) * K / 256.0 * 144.0 * experts / card.sm_count;
    const bool small = bytes_per_sm < 65536.0;
    // Row groups of the busiest block over those of the mean block. Small launches wait for the busiest one.
    const auto uneven = [&](int blocks) {
        const int total = (N + v.rows * v.spread - 1) / (v.rows * v.spread) * experts, grid = total < card.sm_count * blocks ? total : card.sm_count * blocks;
        return static_cast<double>((total + grid - 1) / grid) * grid / total;
    };
    const bool mid = kFloat && card.tier == Tier::BW_MID;  // own values where the ones below were more than 3% behind on an RTX 5080 or RTX 5070 Ti
    if (mid && M == 1 && !(small && pdl)) pdl ? shape(16, 2) : small ? shape(4, 8) : shape(8, v.spread == 1 ? 2 : 3);
    else if (mid && M > 1 && small && !(M == 8 && pdl)) M == 8 ? shape(4, 4) : pdl ? shape(8, 4) : shape(4, 3);
    else if (kQuantise) shape(16, small && !pdl ? 1 : 2);  // every block quantises its own copy of x: few large ones
    else if (M > 1) kFloat || (M == 8 && !small) ? shape(16, 1) : shape(8, 2);
    else if (!kFloat) sum && small_card ? shape(8, 4) : pdl || small_card ? shape(16, 2) : shape(32, 1);
    else if (v.spread == 1) small ? shape(pdl ? 8 : 4, 3) : shape(16, 2);
    else if (small) pdl ? shape(8, uneven(3) < uneven(4) ? 3 : 4) : shape(16, 1);
    else small_card ? shape(16, 2) : shape(32, 1);
    return c;
}
inline const void* act_pointer(const ActQ81& x) { return reinterpret_cast<std::uintptr_t>(x.meta) & 15u ? nullptr : x.q; }
inline const void* act_pointer(const ActF32& x) { return x.x; }
inline const void* act_pointer(const ActF32ToQ81& x) { return x.x; }

template <typename Act>
inline cudaError_t launch_instance(KernelFn<Act> kernel, const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    const bool dense = g.dense != nullptr;
    const int E = dense ? 1 : g.experts.count;
    if (g.N < 1 || g.K < 256 || g.K % 256 != 0 || E < 1 || E > kMaxExperts || g.y == nullptr || bad(act_pointer(g.x)) || (dense ? bad(g.dense) : !g.experts.ptr || !g.experts.ids) ||
        c.sm_count < 1 || c.blocks_per_sm < 1 || c.warps < 1 || c.warps > kMaxWarps || (c.warps & (c.warps - 1)) != 0) {
        return cudaErrorInvalidValue;
    }
    if (kernel == nullptr || (c.rows > 1 && c.warps > 16)) return cudaErrorInvalidValue;  // 32 warps have at most 64 registers per thread
    GemvArgs<Act> a{};
    a.experts = g.experts;
    a.dense = g.dense;
    a.x = g.x;
    a.gate = g.gate;
    a.y = g.y;
    a.N = g.N;
    a.K = g.K;
    a.units = g.K / 32;
    a.chunks = (a.units * c.spread + 31) / 32;
    a.groups = (g.N + c.rows * c.spread - 1) / (c.rows * c.spread);
    const int total = g.sum ? a.groups : a.groups * E;
    int grid = c.sm_count * c.blocks_per_sm;
    if (grid > total) grid = total;
    if (static_cast<std::uint64_t>(grid) * static_cast<std::uint64_t>(total) >> 32) return cudaErrorInvalidValue;
    a.grid_inv = grid == 1 ? 0xFFFFFFFFu : static_cast<std::uint32_t>(((std::uint64_t{1} << 32) + static_cast<unsigned>(grid) - 1) / static_cast<unsigned>(grid));
    while ((1 << a.log2_warps) < c.warps) ++a.log2_warps;
    a.shared_x = g.shared_x || dense;
    a.trigger_first = c.early_trigger || !pdl;
    std::size_t smem = 0;
    if (std::is_same<Act, ActF32ToQ81>::value) {
        const int per_block = total / grid + 1, span = a.shared_x ? 1 : g.sum ? E : (per_block + a.groups - 1) / a.groups + 1;
        smem = static_cast<std::size_t>(span < E ? span : E) * static_cast<std::size_t>(g.K + g.K / 4);
        if (smem > 80 * 1024) return cudaErrorInvalidValue;
    }
    return sm120_v3::launch(kernel, dim3(static_cast<unsigned>(grid)), dim3(static_cast<unsigned>(32 * c.warps)), smem, stream, pdl, a);
}

using RowsFn = void (*)(RowsArgs);
// The compiled variants (rows, batch) of the whole-row kernel, each with and without split. Registers per thread, ActQ81: (1, 1) 40, (1, 2) and
// (2, 1) 64, (1, 3) 80, (4, 1) 106 for M = 1; up to 162 for (2, 1) and 222 for (4, 1) with M = 4, 8. Tensor cores: 163.
constexpr bool has_rows_variant(bool quantises, int M, int rows, int batch, Set set) {
    if (set != Set::dense) return !quantises && rows == 2 && batch == 1;
    if (M > 1) return !quantises && (rows == 2 || rows == 4) && batch == 1;
    if (quantises) return (rows == 1 && (batch == 1 || batch == 2)) || (rows == 2 && batch == 3) || (rows == 4 && batch == 1);
    return (rows == 1 && batch >= 1 && batch <= 3) || ((rows == 2 || rows == 4) && batch == 1);
}
template <class F, int M, int R, int kBatch, bool kSplit, Set kSet, bool kQuantise>
inline RowsFn the_rows_kernel() {
    using Layout = std::conditional_t<std::is_same<F, Q4K>::value && (M > 1), Q4KPair, F>;
    if constexpr (has_rows_variant(kQuantise, M, R, kBatch, kSet)) return q4_rows_kernel<Layout, M, R, kBatch, kSplit, kSet, kQuantise>;
    else return nullptr;
}
template <class F, int M, int R, int kBatch, bool kQuantise>
inline RowsFn pick_rows_set(Set set, bool split) {
    if (set == Set::dense) return split ? the_rows_kernel<F, M, R, kBatch, true, Set::dense, kQuantise>() : the_rows_kernel<F, M, R, kBatch, false, Set::dense, kQuantise>();
    if (set == Set::list) return split ? the_rows_kernel<F, M, R, kBatch, true, Set::list, kQuantise>() : the_rows_kernel<F, M, R, kBatch, false, Set::list, kQuantise>();
    return split ? the_rows_kernel<F, M, R, kBatch, true, Set::sum, kQuantise>() : the_rows_kernel<F, M, R, kBatch, false, Set::sum, kQuantise>();
}
template <class F, int M, int R, bool kQuantise>
inline RowsFn pick_rows_batch(int batch, Set set, bool split) {
    return batch == 1 ? pick_rows_set<F, M, R, 1, kQuantise>(set, split) : batch == 2 ? pick_rows_set<F, M, R, 2, kQuantise>(set, split) : batch == 3 ? pick_rows_set<F, M, R, 3, kQuantise>(set, split) : nullptr;
}
template <class F, int M, bool kQuantise>
inline RowsFn pick_rows(const Config& c, Set set) {
    if (c.mma) {
        if constexpr (M > 1 && !kQuantise) return set == Set::dense ? q4_mma_kernel<F, M> : nullptr;
        else return nullptr;
    }
    const bool split = c.split > 1;
    return c.rows == 1 ? pick_rows_batch<F, M, 1, kQuantise>(c.batch, set, split) : c.rows == 2 ? pick_rows_batch<F, M, 2, kQuantise>(c.batch, set, split) : c.rows == 4 ? pick_rows_batch<F, M, 4, kQuantise>(c.batch, set, split) : nullptr;
}
template <class F, class Act>
inline RowsFn pick_rows_kernel(int M, const Config& c, Set set) {
    if constexpr (std::is_same<Act, ActF32ToQ81>::value) return M == 1 ? pick_rows<F, 1, true>(c, set) : nullptr;
    else if constexpr (std::is_same<Act, ActQ81>::value) return M == 1 ? pick_rows<F, 1, false>(c, set) : M == 4 ? pick_rows<F, 4, false>(c, set) : M == 8 ? pick_rows<F, 8, false>(c, set) : nullptr;
    else return nullptr;
}
inline Set set_of(bool dense, bool sum) { return dense ? Set::dense : sum ? Set::sum : Set::list; }

template <class Act>
inline cudaError_t launch_rows(RowsFn kernel, const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    constexpr bool kQuantise = std::is_same<Act, ActF32ToQ81>::value;
    const bool dense = g.dense != nullptr;
    const int E = dense ? 1 : g.experts.count;
    if (kernel == nullptr || g.N < 1 || g.K < 256 || g.K % 256 != 0 || E < 1 || E > kMaxListed || (kQuantise && E > 1) || g.y == nullptr || bad(act_pointer(g.x)) ||
        (dense ? bad(g.dense) : !g.experts.ptr || !g.experts.ids) || c.warps < 1 || c.warps > 8 || c.groups < 1 || c.split < 1 || c.warps % c.split != 0) {
        return cudaErrorInvalidValue;
    }
    RowsArgs a{};
    a.experts = g.experts;
    a.weights = g.dense;
    if constexpr (kQuantise) a.x_f32 = g.x.x;
    if constexpr (std::is_same<Act, ActQ81>::value) a.x = g.x;
    a.gate = g.sum ? g.gate : nullptr;
    a.y = g.y;
    a.N = g.N;
    a.K = g.K;
    a.units = g.K / 32;
    a.chunks = (a.units + 31) / 32;
    a.groups = c.groups;
    a.split = c.split;
    a.shared_x = g.shared_x;
    a.trigger_first = c.early_trigger || !pdl;
    if (c.mma) {
        if (c.split > g.K / 256) return cudaErrorInvalidValue;
        a.owners = (g.N + 15) / 16;
    } else {
        while ((1 << a.log2_split) < c.split) ++a.log2_split;
        if ((1 << a.log2_split) != c.split || c.split > a.chunks || (c.split > 1 && c.groups * c.rows * g.M > kMaxHeld)) return cudaErrorInvalidValue;
        a.owners = (g.N + c.rows * c.groups - 1) / (c.rows * c.groups);
    }
    const long long warps = static_cast<long long>(a.owners) * (dense || g.sum ? 1 : E) * c.split;
    if (warps >= 1 << 22) return cudaErrorInvalidValue;  // small_div()
    return sm120_v3::launch(kernel, dim3(static_cast<unsigned>((warps + c.warps - 1) / c.warps)), dim3(static_cast<unsigned>(32 * c.warps)), kQuantise ? g.K + g.K / 4 : 0, stream, pdl, a);
}
// Lists have fewer variants than dense matrices, and default_config() cannot know whether a launch with one expert is a list.
template <class Act>
inline Config config_for(const GroupedGemv<Act>& g, Config c) {
    if (g.dense != nullptr || (c.batch == 0 && !c.mma)) return c;
    if (std::is_same<Act, ActQ81>::value && g.experts.count <= kMaxListed) {
        if (c.mma || c.rows != 2 || c.batch != 1) { c.warps = 4; c.groups = c.split = 1; }
        c.rows = 2;
        c.batch = 1;
    } else {
        const Variant v = general_variant<Act>(g.M, g.K);
        c.rows = v.rows;
        c.spread = v.spread;
        c.batch = 0;
        c.warps = 16;
        c.blocks_per_sm = 2;
    }
    c.mma = false;
    return c;
}
template <class F, class Act>
inline cudaError_t launch_any(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    if (c.batch > 0 || c.mma) return launch_rows(pick_rows_kernel<F, Act>(g.M, c, set_of(g.dense != nullptr, g.sum)), g, c, stream, pdl);
    return launch_instance(pick_kernel_as<F, Act>(g.M, g.sum, c), g, c, stream, pdl);
}

// All three return cudaErrorInvalidValue, and launch nothing, for an unsupported shape, configuration or alignment. launch() compiles
// every kernel that Act allows, launch_as<format>() those of one format.
template <typename Act>
inline cudaError_t launch(const GroupedGemv<Act>& g, const Config& config, cudaStream_t stream, bool pdl) {
    const Config c = config_for(g, config);
    return c.format == Format::Q4_K ? launch_any<Q4K>(g, c, stream, pdl) : launch_any<Q40>(g, c, stream, pdl);
}
template <Format kFormat, typename Act>
inline cudaError_t launch_as(const GroupedGemv<Act>& g, const Config& config, cudaStream_t stream, bool pdl) {
    if (config.format != kFormat) return cudaErrorInvalidValue;
    return launch_any<std::conditional_t<kFormat == Format::Q4_K, Q4K, Q40>>(g, config_for(g, config), stream, pdl);
}

// Compiles only the kernels that default_config() can choose for one shape, on any card and with or without PDL:
//   q4::launch_shape<q4::Format::Q4_K, 1, 2304, 5120, /*experts=*/1, /*sum=*/false>(g, q4::default_config(card, ...), stream, pdl);
// g has to agree with the template arguments; kExperts is the number of slots.
constexpr bool shape_uses(Format format, bool quantises, int M, int N, int K, int rows, int batch) {
    const ShapePicks* s = measured_shape(format, N, K);
    const int use = pick_use(M, quantises);
    const auto same = [&](const Pick& p) { return p.rows == rows && (rows == 0 || p.batch == batch); };
    for (int order = 0; order < 3; ++order) {
        for (int i = 0; s && i < kCardCount; ++i) if (same(s->p[use][order][i])) return true;
        for (int tier = 0; tier < 3; ++tier) for (int i = 0; i < kRuleSteps; ++i) if (same(kRule[use][order][tier][i][rule_column(K)])) return true;  // cards that were not measured
    }
    return false;
}
template <Format kFormat, class Act, int M, int N, int K, int R, int kBatch>
inline void offer_kernel(const Config& c, RowsFn& kernel) {
    constexpr bool kQuantise = std::is_same<Act, ActF32ToQ81>::value;
    using F = std::conditional_t<kFormat == Format::Q4_K, Q4K, Q40>;
    if constexpr (shape_uses(kFormat, kQuantise, M, N, K, R, kBatch)) {
        if constexpr (R == 0) {
            if (c.mma) kernel = q4_mma_kernel<F, M>;
        } else {
            if (!c.mma && c.rows == R && c.batch == kBatch) kernel = c.split > 1 ? the_rows_kernel<F, M, R, kBatch, true, Set::dense, kQuantise>() : the_rows_kernel<F, M, R, kBatch, false, Set::dense, kQuantise>();
        }
    }
}
template <Format kFormat, int M, int N, int K, int kExperts, bool kSum, typename Act>
inline cudaError_t launch_shape(const GroupedGemv<Act>& g, const Config& config, cudaStream_t stream, bool pdl) {
    static_assert(M == 1 || ((M == 4 || M == 8) && !std::is_same<Act, ActF32ToQ81>::value), "M is 1, 4 or 8; ActF32ToQ81 needs M = 1");
    using F = std::conditional_t<kFormat == Format::Q4_K, Q4K, Q40>;
    constexpr bool kFloat = std::is_same<Act, ActF32>::value, kInt = std::is_same<Act, ActQ81>::value;
    const bool dense = g.dense != nullptr;
    if (config.format != kFormat || g.M != M || g.N != N || g.K != K || g.sum != kSum || (dense ? 1 : g.experts.count) != kExperts) return cudaErrorInvalidValue;
    const Config c = config_for(g, config);
    if (c.batch > 0 || c.mma) {
        RowsFn kernel = nullptr;
        if constexpr (!kFloat && kExperts == 1) {
            if (dense) {
                offer_kernel<kFormat, Act, M, N, K, 0, 0>(c, kernel);
                offer_kernel<kFormat, Act, M, N, K, 1, 1>(c, kernel);
                offer_kernel<kFormat, Act, M, N, K, 1, 2>(c, kernel);
                offer_kernel<kFormat, Act, M, N, K, 1, 3>(c, kernel);
                offer_kernel<kFormat, Act, M, N, K, 2, 1>(c, kernel);
                offer_kernel<kFormat, Act, M, N, K, 2, 3>(c, kernel);
                offer_kernel<kFormat, Act, M, N, K, 4, 1>(c, kernel);
            }
        }
        if constexpr (kInt && kExperts <= kMaxListed) {
            constexpr Set kSet = kSum ? Set::sum : Set::list;
            if (!dense) kernel = c.split > 1 ? the_rows_kernel<F, M, 2, 1, true, kSet, false>() : the_rows_kernel<F, M, 2, 1, false, kSet, false>();
        }
        return launch_rows(kernel, g, c, stream, pdl);
    }
    constexpr Variant v = general_variant<Act>(M, K);
    if constexpr (!kInt || kExperts > kMaxListed || (kSum && M == 1) || (kExperts == 1 && shape_uses(kFormat, false, M, N, K, v.rows, 0))) {
        if (c.rows != v.rows || c.spread != v.spread) return cudaErrorInvalidValue;
        return launch_instance(the_kernel<F, Act, M, v.rows, v.spread, kSum>(), g, c, stream, pdl);
    } else {
        return cudaErrorInvalidValue;
    }
}
}  // namespace strata::cuda::sm120_v3::q4
