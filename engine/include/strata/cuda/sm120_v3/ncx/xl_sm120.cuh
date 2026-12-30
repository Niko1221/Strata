#pragma once
// xl_sm120.cuh — lists of expert matrices in codebook formats times activation rows on Blackwell, with direct loads:
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS; ActQ16 (main path) or ActQ81, or one of them with the activation function computed inside (Activated).
//
// WORKSPACE of a launch with sum = true (Config::work): work_bytes(N, entries) bytes, zeroed ONCE. Its layout does not depend on the launch: launches with other
// N, entries, tokens or formats may use the same workspace one after the other, if it is large enough for the largest of them (set Config::work_size and the launch
// refuses one that is too small). Two launches that may overlap (linked ones that follow each other, parallel branches) need two workspaces.
//
// USAGE
//   iqd::Book book = iqd::book_of(...);                                  // codebooks as in iqd_sm120.cuh
//   xl::Config c = xl::default_config<ActQ16>(card, format, N, K, entries, sum);
//   c.work = workspace;                                                  // only for sum = true, see above
//   cudaError_t e = xl::launch_as<iqd::Format::kIQ3_XXS>(gemv, book, c, stream, /*pdl=*/true);        gemv: GroupedGemv<ActQ16>, M = 1
//
//   Several tokens in one launch: c.tokens = M, experts.count = M * k entries in token order (ids and gates [M][k] as a router writes them), GroupedGemv::M = 1.
//     shared_x = true: x has M rows and the entries of token m read row m; y[(m * k + j) * N + n].     shared_x = false: x and y have one row per entry.
//     sum = true: y[m * N + n] (or m * c.y_stride) adds up the k entries of token m, in their order. The same matrix may occur several times in the list.
//
//   Activation inside the down launch: GroupedGemv<xl::Activated<ActQ16, xl::SwiGlu>> with x = {in, limit}, own rows. in holds the FP32 results of gate and up as
//     they leave the launch in front: [entry][Fn::kInputs * K], gate rows before up rows. Every block computes the activation of the entries it works on and
//     quantises it to the base type, bit for bit like glue::launch_swiglu(); no launch of its own is needed. list_ready then asks that the gate + up launch in
//     front triggers after its own wait, because the list is written by the kernel before that one.
//
// CONTRACT
//   Weights   N rows of K / 256 blocks per entry without padding, start at a multiple of 16 bytes, readable up to the next multiple of 16 bytes.
//   List      ids[e] < 0 or a null pointer is an empty entry. A halved expert is two entries of its own.
//   PDL       x, gate, list and weights are read after the wait, unless Config::list_ready says that list and weights are complete before the kernel in
//             front of this one may start: then the weights are on their way while the kernel in front finishes. y and work are touched after the wait.
//             Do not copy the pointer table before the wait: tried, the whole Qwen4 step became 80 us slower on the RTX 5090 (17 on the RTX 5070).
//   Bits      The same launch with the same setting gives the same bits. Two settings may round differently, because a row of more than 32 L weights is cut
//             between warps at other places: at most 1e-6 of the RMS of the output in the tests. So compare variants bit by bit only at equal rows, warps and ctas.
//   Rows      sum = false with own rows (shared_x = false) writes y[entry * N + n], one row per place of the list and nothing for an empty place, so that the launch behind
//             can add them up. Ask default_config() with sum = true for this form too.
//   work      See WORKSPACE at the top. A launch leaves its counters at zero for the next one.
//
// HOW IT WORKS
//   The rows of all live entries form one long list, and every block takes an equal share of it. Rows come in groups of R; a warp works on 32 / L groups at
//   once with L lanes each and moves along K in steps of 32 L weights. The steps of a block's share are cut evenly over its warps, also in the middle of a
//   row; the pieces of such a row meet in shared memory at the end. Every lane loads the words of its own 32 weights into registers, one step ahead.
//   Sum: every block stores its rows and adds their number to a counter per 64 output rows; the block that completes a counter adds up the experts.
#include "iqd_sm120.cuh"

namespace strata::cuda::sm120_v3::xl {

using iqd::Book;
using iqd::Format;

// Activation functions for Activated. limit <= 0: no clamp.
struct SwiGlu {  // min(g, limit) * sigmoid(min(g, limit)) * clamp(u, -limit, limit)
    static constexpr int kInputs = 2;
    __device__ __forceinline__ static float apply(float g, float u, float limit) {
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fmaxf(fminf(u, limit), -limit);
        }
        return __fmul_rn(__fmul_rn(g, __fdiv_rn(1.0f, 1.0f + expf(-g))), u);
    }
};
struct SoftSquare {  // max(0, limit * tanh(x / limit))^2
    static constexpr int kInputs = 1;
    __device__ __forceinline__ static float apply(float x, float, float limit) {
        const float v = x > 0.0f ? (limit > 0.0f ? __fmul_rn(limit, tanhf(__fdiv_rn(x, limit))) : x) : 0.0f;
        return __fmul_rn(v, v);
    }
};
template <class Base, class Fn> struct Activated {
    const float* in;  // [entry][Fn::kInputs * K], 16-byte aligned
    float limit;
};

namespace detail {
template <class Act> struct Inline { static constexpr bool value = false; using Base = Act; };
template <class Base_, class Fn_> struct Inline<Activated<Base_, Fn_>> {
    static constexpr bool value = true;
    using Base = Base_;
    using Fn = Fn_;
};
template <class Act> inline const void* x_of(const Act& x) { return iqd::detail::x_pointer(x); }
template <class Base, class Fn> inline const void* x_of(const Activated<Base, Fn>& x) { return x.in; }

using iq::detail::div_any;
using iq::detail::divider;
using iqd::detail::Decoded;

constexpr int kPartRows = 64;      // output rows per counter of a sum
constexpr int kCounterStride = 8;  // ints from one counter to the next: a sector each
constexpr int kCounters = 4096;    // room at the start of every workspace, the same for all launches: tokens * (N / kPartRows) of them at most

template <class Act> struct Args {
    const std::uint8_t* const* ptr;
    const std::int32_t* ids;
    const std::uint8_t* dense;
    Act x;
    const std::uint32_t* table;
    const float* gate;
    float* y;
    float* rows;  // sum: [live entry][N]
    int* done;    // sum: finished row groups per token and part
    std::uint32_t level[4];
    float unit;
    int N, K, entries;
    int groups;  // row groups per entry
    int steps;   // per row
    int parts;   // per entry, sum
    int tokens, k;  // k entries per token
    int y_stride;   // sum: from the result of one token to the next
    std::uint32_t inv_ctas, inv_warps, inv_groups, inv_steps, inv_parts, inv_k;
    int off_ptr, off_gate, off_first, off_piece, off_flag, off_x, x_bytes;
    bool shared_x, sum, trigger_first, list_ready;
};

__device__ __forceinline__ float load_l2(const float* p) {  // not from the L1, which may hold an older value
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

// The 32 activations that a lane needs, and their product with 32 decoded weights.
template <class Act> struct Reader;
template <> struct Reader<ActQ16> {
    std::uint32_t x[16];
    float s;
    __device__ __forceinline__ void load(const ActQ16& a, std::size_t row, int K, int b) {
        const std::int16_t* p = a.q + row * K + 32 * b;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = *reinterpret_cast<const uint4*>(p + 8 * i);
            x[4 * i] = v.x; x[4 * i + 1] = v.y; x[4 * i + 2] = v.z; x[4 * i + 3] = v.w;
        }
        s = a.meta[row * (K >> 5) + b].scale;
    }
    template <class F> __device__ __forceinline__ float dot(const Decoded& d) const {
        int v[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i >> 2] = dp2a_hi_ss(x[2 * i + 1], d.w[i], dp2a_lo_ss(x[2 * i], d.w[i], v[i >> 2]));
        if constexpr (std::is_same<F, iqd::detail::IQ4_XS>::value) return small_int_to_float(d.k0) * static_cast<float>(v[0] + v[1]);  // no 32-bit integer holds the product
        else return static_cast<float>(F::kTwoScales ? d.k0 * v[0] + d.k1 * v[1] : d.k0 * (v[0] + v[1]));
    }
};
template <> struct Reader<ActQ81> {
    std::uint32_t x[8];
    float s;
    __device__ __forceinline__ void load(const ActQ81& a, std::size_t row, int K, int b) {
        const std::int8_t* p = a.q + row * K + 32 * b;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 v = *reinterpret_cast<const uint4*>(p + 16 * i);
            x[4 * i] = v.x; x[4 * i + 1] = v.y; x[4 * i + 2] = v.z; x[4 * i + 3] = v.w;
        }
        s = a.meta[row * (K >> 5) + b].scale;
    }
    template <class F> __device__ __forceinline__ float dot(const Decoded& d) const {
        int v[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i >> 2] = dp4a_ss(d.w[i], x[i], v[i >> 2]);
        return static_cast<float>(F::kTwoScales ? d.k0 * v[0] + d.k1 * v[1] : d.k0 * (v[0] + v[1]));
    }
};

// The same from shared memory (values, then Q81Metas), where the block has put the activations that it computed itself.
template <class Fn> struct Reader<Activated<ActQ16, Fn>> : Reader<ActQ16> {
    using Q = std::int16_t;
    __device__ __forceinline__ void load(const std::uint8_t* row, int K, int b) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = *reinterpret_cast<const uint4*>(row + 64 * b + 16 * i);
            this->x[4 * i] = v.x; this->x[4 * i + 1] = v.y; this->x[4 * i + 2] = v.z; this->x[4 * i + 3] = v.w;
        }
        this->s = *reinterpret_cast<const float*>(row + 2 * K + 8 * b);
    }
};
template <class Fn> struct Reader<Activated<ActQ81, Fn>> : Reader<ActQ81> {
    using Q = std::int8_t;
    __device__ __forceinline__ void load(const std::uint8_t* row, int K, int b) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 v = *reinterpret_cast<const uint4*>(row + 32 * b + 16 * i);
            this->x[4 * i] = v.x; this->x[4 * i + 1] = v.y; this->x[4 * i + 2] = v.z; this->x[4 * i + 3] = v.w;
        }
        this->s = *reinterpret_cast<const float*>(row + K + 8 * b);
    }
};
__device__ __forceinline__ float4 load4_l2(const float* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}

// Threads per block that a kernel is compiled for: 1024 limits it to 64 registers. Two rows of IQ3_S do not fit into that together with 16-bit activations.
template <class F, int R> constexpr int kMaxThreads = R >= 4 ? 512 : R == 2 && sizeof(typename F::Raw) > 24 ? 768 : 1024;

// Numbers of the block, in shared memory so that they cost no registers in the loop.
struct Share { int live, first, count, all_groups; };

template <class F, class Act, int R, int L>
__global__ __launch_bounds__(kMaxThreads<F, R>) void xl_rows(const Args<Act> a) {
    extern __shared__ __align__(16) std::uint8_t s_mem[];
    constexpr int Z = 32 / L;
    using Raw = typename F::Raw;
    if (a.trigger_first) pdl_trigger();
    const int tid = threadIdx.x, threads = blockDim.x, lane = tid & 31, warp = tid >> 5, warps = threads >> 5, sub = lane / L, inl = lane & (L - 1);
    const std::uint32_t* s_table = reinterpret_cast<const std::uint32_t*>(s_mem);
    volatile Share* s_share = reinterpret_cast<volatile Share*>(s_mem + F::kTable);
    int* s_slot = reinterpret_cast<int*>(s_mem + F::kTable + sizeof(Share));
    const std::uint8_t** s_ptr = reinterpret_cast<const std::uint8_t**>(s_mem + a.off_ptr);
    float* s_gate = reinterpret_cast<float*>(s_mem + a.off_gate);
    float* s_piece = reinterpret_cast<float*>(s_mem + a.off_piece);  // [warp][head, tail][sub * R + row]
    int* s_first = reinterpret_cast<int*>(s_mem + a.off_first);
    unsigned* s_mask = reinterpret_cast<unsigned*>(s_first + 20);  // live entries, 32 per word
    // The last warp waits, fences and triggers as its first action: the fence waits for the loads of its own warp, and until the trigger the next kernel
    // cannot start. The others get the codebook and the list meanwhile, and pass a barrier without that warp.
    const bool early = a.dense || a.list_ready, triggers = warp == warps - 1;
    const int others = threads - 32;
    if (triggers) {
        if (a.trigger_first) pdl_wait();
        else pdl_wait_fence_trigger();
    } else {
#pragma unroll 1
        for (int i = tid; i < F::kTable / 16; i += others) reinterpret_cast<uint4*>(s_mem)[i] = reinterpret_cast<const uint4*>(a.table)[i];
        if (!early) pdl_wait();
        if (warp == 0) {  // the live entries: slot numbers and pointers
            int n = a.dense ? 1 : 0;
            if (a.dense) {
                if (lane == 0) { s_slot[0] = 0; s_ptr[0] = a.dense; }
            } else {
#pragma unroll 1
                for (int e = lane; e - lane < a.entries; e += 32) {
                    const int id = e >= a.entries ? -1 : a.ids ? a.ids[e] : e;
                    const std::uint8_t* w = id >= 0 ? a.ptr[id] : nullptr;
                    const unsigned live = __ballot_sync(0xFFFFFFFFu, w != nullptr);
                    if (w != nullptr) {
                        const int to = n + __popc(live & ((1u << lane) - 1u));
                        s_slot[to] = e;
                        s_ptr[to] = w;
                    }
                    n += __popc(live);
                    if (a.tokens > 1 && lane == 0) s_mask[e >> 5] = live;
                }
            }
            if (a.sum) {  // s_first[m]: live entries in front of token m
                int before = lane == 0 ? 0 : n;
                if (a.tokens > 1) {
                    before = 0;
                    __syncwarp();
#pragma unroll 1
                    for (int i = 0; 32 * i < a.entries; ++i) {
                        const int bits = min(max(lane * a.k - 32 * i, 0), 32);
                        before += __popc(bits == 32 ? s_mask[i] : s_mask[i] & ((1u << bits) - 1u));
                    }
                }
                if (lane <= a.tokens) s_first[lane] = before;
            }
            if (lane == 0) {  // this block's share: passes (32 / L row groups each) first .. first + count - 1
                const int groups = n * a.groups, passes = (groups + Z - 1) / Z, cta = blockIdx.x, ctas = gridDim.x;
                const int lo = div_any(passes, a.inv_ctas, ctas), rem = passes - lo * ctas;
                s_share->live = n;
                s_share->first = cta * lo + min(cta, rem);
                s_share->count = lo + (cta < rem ? 1 : 0);
                s_share->all_groups = groups;
            }
        }
        asm volatile("barrier.cta.sync 1, %0;" :: "r"(others) : "memory");
        asm volatile("barrier.cta.arrive 2, %0;" :: "r"(threads) : "memory");
    }
    if (triggers) asm volatile("barrier.cta.sync 2, %0;" :: "r"(threads) : "memory");
    // This warp's share: whole passes from .. to - 1 of the block's passes (never cuts a row across warps,
    // guaranteeing 0-ULP bit-exact row invariance between T=1 plain decode and T=2..8 speculative verify).
    const auto start_of = [&](int w) { return div_any(s_share->count * w, a.inv_warps, warps) * a.steps; };
    const int from = start_of(warp), to = start_of(warp + 1);
    const int row_bytes = (a.K >> 8) * F::kBytes;

    struct Place { int e, n; bool live; };  // entry in the live list, first row
    const auto place_of = [&](int pass, int s) {
        const int g = (s_share->first + pass) * Z + s;
        Place p;
        p.live = g < s_share->all_groups;
        p.e = p.live ? div_any(g, a.inv_groups, a.groups) : 0;
        p.n = p.live ? (g - p.e * a.groups) * R : 0;
        return p;
    };
    const auto weights_of = [&](const Place& p) { return s_ptr[p.e] + static_cast<std::size_t>(p.n) * static_cast<std::size_t>(row_bytes); };
    const auto odd_of = [&](const std::uint8_t* w, int r, int b) {
        return static_cast<int>((static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(w)) + static_cast<std::uint32_t>(r * row_bytes + (b >> 3) * F::kBytes) + 2u) & 2u);
    };
    const auto stage = [&](Raw (&raw)[R], const std::uint8_t* w, int step) {
        const int b = step * L + inl;
        const std::uint8_t* p = w + (b >> 3) * F::kBytes;
#pragma unroll
        for (int r = 0; r < R; ++r) raw[r] = F::load(p + r * row_bytes, b & 7, odd_of(w, r, b));
    };
    int e_first = 0;  // Activated: the entry whose activations are the first in shared memory
    const auto x_row_of = [&](int e) {
        if constexpr (Inline<Act>::value) return max(e - e_first, 0); return !a.shared_x ? s_slot[e] : a.tokens > 1 ? div_any(s_slot[e], a.inv_k, a.k) : 0; };
    const auto deliver = [&](int pass, int s, int o, float v) {
        const Place p = place_of(pass, s);
        if (!p.live || p.n + o >= a.N) return;
        if (a.sum) a.rows[static_cast<std::size_t>(p.e) * a.N + p.n + o] = v;
        else a.y[static_cast<std::size_t>(s_slot[p.e]) * a.N + p.n + o] = v;
    };

    int pass = div_any(from, a.inv_steps, a.steps), step = from - pass * a.steps;
    const bool busy = from < to;
    bool head = step > 0;  // the pass began in another warp
    Raw now[R], ahead[R];
    Place at{0, 0, false};
    const std::uint8_t *w = nullptr, *w_next = nullptr;
    if (busy) {
        at = place_of(pass, sub);
        w = weights_of(at);
        stage(now, w, step);
    }
    if (early && !triggers) pdl_wait();
    // Activation of the entries that this block works on, 128 values per warp at a time, quantised in blocks of 32.
    if constexpr (Inline<Act>::value) {
        using Fn = typename Inline<Act>::Fn;
        using Q = typename Reader<Act>::Q;
        const int g0 = s_share->first * Z, g1 = min((s_share->first + s_share->count) * Z, s_share->all_groups), pieces = a.K >> 7;
        if (g0 < g1) {
            e_first = div_any(g0, a.inv_groups, a.groups);
            const int entries = div_any(g1 - 1, a.inv_groups, a.groups) - e_first + 1;
#pragma unroll 1
            for (int u = warp; u < entries * pieces; u += warps) {
                int r = 0, piece = u;
#pragma unroll 1
                while (piece >= pieces) { piece -= pieces; ++r; }
                const float* in = a.x.in + (static_cast<std::size_t>(s_slot[e_first + r]) * Fn::kInputs) * a.K + 128 * piece + 4 * lane;
                const float4 g = load4_l2(in);
                float4 v = g;
                if constexpr (Fn::kInputs == 2) v = load4_l2(in + a.K);
                v = make_float4(Fn::apply(g.x, v.x, a.x.limit), Fn::apply(g.y, v.y, a.x.limit), Fn::apply(g.z, v.z, a.x.limit), Fn::apply(g.w, v.w, a.x.limit));
                float top = act::absmax4(v), inverse;
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
                const float scale = act::block_scale<Q>(top, inverse);
                std::int32_t sum = 0;
                std::uint8_t* row = s_mem + a.off_x + r * a.x_bytes;
                reinterpret_cast<typename act::QuantTraits<Q>::Word*>(row)[32 * piece + lane] = act::quantize4<Q>(v, inverse, sum);
                if ((lane & 7) == 0) *reinterpret_cast<float*>(row + a.K * static_cast<int>(sizeof(Q)) + 8 * (4 * piece + (lane >> 3))) = scale;
            }
        }
        __syncthreads();
    }

    const std::uint32_t level[4] = {a.level[0], a.level[1], a.level[2], a.level[3]};
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    if (busy) {
        int x_row = x_row_of(at.e);
#pragma unroll 1
        for (int left = to - from - 1;; --left) {
            const bool ends = step + 1 == a.steps;
            const int next = ends ? 0 : step + 1;
            Place at_next = at;
            w_next = w;
            if (left > 0) {
                if (ends) {
                    at_next = place_of(pass + 1, sub);
                    w_next = weights_of(at_next);
                }
                stage(ahead, w_next, next);
            }
            const int b = step * L + inl;
            Reader<Act> x;
            if constexpr (Inline<Act>::value) x.load(s_mem + a.off_x + x_row * a.x_bytes, a.K, b);
            else x.load(a.x, static_cast<std::size_t>(x_row), a.K, b);
            const float xs = at.live ? x.s * a.unit : 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const Decoded d = F::decode(now[r], b & 7, odd_of(w, r, b), s_table, level);
                acc[r] = fmaf(xs * q4::half_bits(F::half(now[r])), x.template dot<F>(d), acc[r]);
            }
            if (ends || left == 0) {
                q4::fold<R, L>(acc, inl);
                if (inl < R) {
                    const int o = q4::fold_first<R, L>(inl);
                    if (ends && !head) deliver(pass, sub, o, acc[0]);
                    else s_piece[(2 * warp + (head ? 0 : 1)) * (Z * R) + sub * R + o] = acc[0];
                }
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r] = 0.0f;
                if (left == 0) break;
                head = false;
                ++pass;
                at = at_next;
                x_row = x_row_of(at.e);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) now[r] = ahead[r];
            w = w_next;
            step = next;
        }
    }

    // Rows that were cut between warps: the warp with the last piece adds them in order.
    __syncthreads();
    {
        const int s0 = start_of(warp), s1 = start_of(warp + 1);  // computed again: kept through the loop they would cost two registers
        const int p = div_any(s0, a.inv_steps, a.steps), begin = p * a.steps;
        if (s0 < s1 && begin < s0 && begin + a.steps <= s1 && lane < Z * R) {
            int w0 = warp;
#pragma unroll 1
            do --w0; while (start_of(w0) > begin);
            float v = s_piece[(2 * w0 + 1) * (Z * R) + lane];
#pragma unroll 1
            for (int i = w0 + 1; i <= warp; ++i) {
                if (start_of(i) < start_of(i + 1)) v += s_piece[2 * i * (Z * R) + lane];  // with fewer steps than warps some warps have no piece
            }
            deliver(p, lane / R, lane & (R - 1), v);
        }
    }
    if (!a.sum) return;

    // Sum over the experts. A counter per kPartRows output rows; whoever completes it adds up.
    constexpr int kGroups = kPartRows / R;
    int* s_flag = reinterpret_cast<int*>(s_mem + a.off_flag);
    __threadfence();
    __syncthreads();
    const int live = s_share->live, first = s_share->first, count = s_share->count, all_groups = s_share->all_groups, cta = blockIdx.x, ctas = gridDim.x;
#pragma unroll 1
    for (int m = 0; m < a.tokens; ++m) {  // a token without any expert gets zeros
        if (s_first[m] != s_first[m + 1]) continue;
#pragma unroll 1
        for (int n = cta * threads + tid; n < a.N; n += ctas * threads) a.y[static_cast<std::size_t>(m) * a.y_stride + n] = 0.0f;
    }
    if (count == 0) return;
    const int g0 = first * Z, g1 = min((first + count) * Z, all_groups);
    const auto piece_of = [&](int g) {
        const int e = div_any(g, a.inv_groups, a.groups);
        return e * a.parts + (g - e * a.groups) / kGroups;
    };
    const int k0 = piece_of(g0), pieces = piece_of(g1 - 1) - k0 + 1;
    if (tid < pieces) {
        const int k = k0 + tid, e = div_any(k, a.inv_parts, a.parts), part = k - e * a.parts;
        const int size = min(kGroups, a.groups - part * kGroups), begin = e * a.groups + part * kGroups;
        const int mine = min(begin + size, g1) - max(begin, g0);
        const int m = div_any(s_slot[e], a.inv_k, a.k);
        int* counter = a.done + (m * a.parts + part) * kCounterStride;
        const bool last = atomicAdd(counter, mine) + mine == (s_first[m + 1] - s_first[m]) * size;
        if (last) *counter = 0;
        s_flag[2 * tid] = last ? part : -1;
        s_flag[2 * tid + 1] = m;
        __threadfence();
    }
#pragma unroll 1
    for (int e = tid; e < live; e += threads) s_gate[e] = a.gate ? a.gate[s_slot[e]] : 1.0f;
    __syncthreads();
#pragma unroll 1
    for (int i = tid / kPartRows; i < pieces; i += threads / kPartRows) {
        const int part = s_flag[2 * i], m = s_flag[2 * i + 1], n = part * kPartRows + (tid & (kPartRows - 1));
        if (part < 0 || n >= a.N) continue;
        const int e0 = s_first[m], end = s_first[m + 1];
        float v = 0.0f;
        const float* p = a.rows + static_cast<std::size_t>(e0) * a.N + n;
#pragma unroll 1
        for (int e = e0; e < end; e += 8) {
            float t[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) t[j] = e + j < end ? load_l2(p + static_cast<std::size_t>(j) * a.N) : 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) if (e + j < end) v = fmaf(s_gate[e + j], t[j], v);
            p += static_cast<std::size_t>(8) * a.N;
        }
        a.y[static_cast<std::size_t>(m) * a.y_stride + n] = v;
    }
}
}  // namespace detail

struct Config {
    int rows = 2;    // R: rows a lane works on at the same time: 1, 2, 4. N has to be a multiple of it
    int lanes = 0;   // L: lanes per row: 8, 16, 32; 0: the largest that divides K / 32
    int warps = 16;  // per block; with sum a multiple of 2, and few large blocks need enough of them: the launch refuses a setting with too few threads
    int ctas = 0;    // grid size, a multiple of the SM count
    int tokens = 1;  // 1 .. 16: the entries belong to so many tokens in turn, count / tokens each
    int y_stride = 0;  // sum: values from the result of one token to that of the next, y[m * y_stride + n]; 0: N. What lies between them stays as it is
    bool early_trigger = false;
    // The expert list and all its weights are complete before this kernel starts, so the weights may be loaded before the wait. This holds if a kernel that
    // triggers AFTER its own wait (a checkpoint) lies between the one that writes the list and this one. With safe triggers any kernel in between is one. A
    // kernel with an early trigger is not: the writer of the list may still be running then, and wrong weights are read (tested, see the report).
    bool list_ready = false;
    void* work = nullptr;        // sum: at least work_bytes(N, entries) bytes, zeroed once; see WORKSPACE at the top
    std::size_t work_size = 0;   // bytes of work; > 0: checked by the launch
};
template <class Act> using KernelFn = void (*)(detail::Args<Act>);

inline int lanes_for(int K) { return K % 1024 == 0 ? 32 : K % 512 == 0 ? 16 : 8; }
// entries: of all tokens together. The number of tokens does not matter; the parameter is only there for older calls.
inline std::size_t work_bytes(int N, int entries, int /*tokens*/ = 1) {
    return (static_cast<std::size_t>(detail::kCounters) * detail::kCounterStride * 4 + static_cast<std::size_t>(N) * static_cast<std::size_t>(entries) * 4 + 127) / 128 * 128;
}

template <Format F> inline int max_threads(int rows) {
    using D = typename iqd::DecoderOf<F>::type;
    return rows >= 4 ? detail::kMaxThreads<D, 4> : rows == 2 ? detail::kMaxThreads<D, 2> : detail::kMaxThreads<D, 1>;
}
template <Format F, class Act>
inline KernelFn<Act> kernel_as(int rows, int lanes) {
    using D = typename iqd::DecoderOf<F>::type;
    using namespace detail;
    if (rows == 1) return lanes == 32 ? xl_rows<D, Act, 1, 32> : lanes == 16 ? xl_rows<D, Act, 1, 16> : lanes == 8 ? xl_rows<D, Act, 1, 8> : nullptr;
    if (rows == 2) return lanes == 32 ? xl_rows<D, Act, 2, 32> : lanes == 16 ? xl_rows<D, Act, 2, 16> : lanes == 8 ? xl_rows<D, Act, 2, 8> : nullptr;
    if (rows == 4) return lanes == 32 ? xl_rows<D, Act, 4, 32> : lanes == 16 ? xl_rows<D, Act, 4, 16> : lanes == 8 ? xl_rows<D, Act, 4, 8> : nullptr;
    return nullptr;
}

template <Format F, class Act>
inline cudaError_t launch_as(const GroupedGemv<Act>& g, const Book& book, const Config& c, cudaStream_t stream, bool pdl) {
    using namespace detail;
    using D = typename iqd::DecoderOf<F>::type;
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    const int lanes = c.lanes ? c.lanes : lanes_for(g.K), entries = g.dense ? 1 : g.experts.count;
    const KernelFn<Act> kernel = kernel_as<F, Act>(c.rows, lanes);
    if (!kernel || g.M != 1 || g.N < 1 || g.N % c.rows != 0 || g.K < 256 || g.K % 256 != 0 || g.K % (32 * lanes) != 0 || entries < 1 || entries > 256 || c.warps < 2 || c.ctas < 1 ||
        c.warps * 32 > max_threads<F>(c.rows) || bad(x_of(g.x)) || (Inline<Act>::value && (g.shared_x || g.K % 128 != 0)) || !g.y || (g.dense ? bad(g.dense) : !g.experts.ptr) || (D::kTable > 0 && !book.table) ||
        (g.sum && (!c.work || c.warps % 2 != 0)) || c.y_stride < 0 || (c.y_stride > 0 && c.y_stride < g.N) || c.tokens < 1 || c.tokens > 16 || entries % c.tokens != 0) {
        return cudaErrorInvalidValue;
    }
    Args<Act> a{};
    a.ptr = g.experts.ptr;
    a.ids = g.experts.ids;
    a.dense = g.dense;
    a.x = g.x;
    a.table = book.table;
    a.gate = g.gate;
    a.y = g.y;
    for (int i = 0; i < 4; ++i) a.level[i] = book.level[i];
    a.unit = book.unit;
    a.N = g.N;
    a.K = g.K;
    a.entries = entries;
    a.groups = g.N / c.rows;
    a.steps = g.K / (32 * lanes);
    a.parts = (g.N + kPartRows - 1) / kPartRows;
    if (g.sum) {
        a.done = static_cast<int*>(c.work);
        a.rows = reinterpret_cast<float*>(a.done + kCounters * kCounterStride);
        if (c.tokens * a.parts > kCounters || (c.work_size > 0 && c.work_size < work_bytes(g.N, entries))) return cudaErrorInvalidValue;
    }
    a.y_stride = c.y_stride > 0 ? c.y_stride : g.N;
    a.tokens = c.tokens;
    a.k = entries / c.tokens;
    a.inv_k = divider(a.k);
    const int most = (a.groups * entries * lanes + 31) / 32, ctas = c.ctas < most ? c.ctas : most;
    a.inv_ctas = divider(ctas);
    a.inv_warps = divider(c.warps);
    a.inv_groups = divider(a.groups);
    a.inv_steps = divider(a.steps);
    a.inv_parts = divider(a.parts);
    a.off_ptr = D::kTable + 16 + 4 * ((entries + 3) & ~3);
    a.off_gate = a.off_ptr + ((8 * entries + 15) & ~15);
    a.off_first = a.off_gate + 4 * ((entries + 3) & ~3);
    a.off_piece = a.off_first + 4 * 28;
    a.off_flag = a.off_piece + 4 * 2 * c.warps * (32 / lanes) * c.rows;
    const int share = (a.groups * entries + ctas - 1) / ctas + 32 / lanes, flags = share / (kPartRows / c.rows) + entries / 8 + 4;
    // Sum: a thread each for the pieces of 64 output rows that a block touches. With fewer threads some flags would be read that nobody has written.
    if (g.sum && share / (kPartRows / c.rows) + share / a.groups + 3 > 32 * c.warps) return cudaErrorInvalidValue;
    int smem = a.off_flag + (g.sum ? 8 * (flags + 2 * entries) : 0);
    if constexpr (Inline<Act>::value) {
        const int touched = (share - 1) / a.groups + 2;  // entries that the row groups of a block can lie in
        a.off_x = (smem + 15) & ~15;
        a.x_bytes = g.K * static_cast<int>(sizeof(typename Reader<Act>::Q)) + g.K / 4;
        smem = a.off_x + a.x_bytes * (touched < entries ? touched : entries);
        if (smem > iq::detail::max_smem()) return cudaErrorInvalidValue;
    }
    if (smem > iq::detail::max_smem()) return cudaErrorInvalidValue;
    a.shared_x = g.shared_x;
    a.sum = g.sum;
    a.trigger_first = c.early_trigger || !pdl;
    a.list_ready = c.list_ready || !pdl;
    return sm120_v3::launch(kernel, dim3(static_cast<unsigned>(ctas)), dim3(static_cast<unsigned>(32 * c.warps)), static_cast<std::size_t>(smem), stream, pdl, a);
}

// Where the settings come from: an RTX 5090 (170 SMs) and an RTX 5070 (48 SMs).
//   16 bits, whole decode steps (Tasks 26b, 26d, 26e): Qwen4 with 1 and 4 tokens; NemoChonk (IQ2_XXS build) with 1 to 3 tokens on the RTX 5070 and 3 on the RTX 5090; Hy4.1 with 1 to 4
//   tokens on the RTX 5070, 2 and 3 on the RTX 5090. All the rest, among it everything with 8 bits, in chains of the expert launches alone, where other settings can win: some percent
//   may be left. DeepSeek's shapes take the rule of the nearest shape.
//   Cards with 60 to 139 SMs and with fewer than 40 are not measured.
// Registers: many settings use more than 64, up to 128. at_most_64 = true gives the best known setting within 64 registers instead.
namespace detail {
struct Setting { std::uint8_t rows, warps, per_sm; };
// RTX 5070, 16 bits: four rows per lane need 112 to 128 registers, and one block of 512 threads or two of 256 fill an SM. Whole steps got 0.5 to 8% faster with them. Smaller cards have
// the same SM but less memory speed for each: not measured, so they do not get these. narrow: the setting with two rows, which stays where four rows did not win.
inline Setting four_rows_small(Format f, int K, bool sum, int tokens, Setting narrow) {
    constexpr Setting one{4, 16, 1}, two{4, 8, 2};
    const bool iq1 = f == Format::kIQ1_M || f == Format::kIQ1_S, several = tokens > 1;
    if (K == 2048 && !sum) return !several || iq1 ? narrow : f == Format::kIQ3_S || f == Format::kIQ3_XXS ? two : one;
    if (K <= 512 && sum) return f == Format::kIQ3_S || (several && f == Format::kIQ3_XXS) ? two : several && f == Format::kIQ2_S ? one : narrow;
    if (K == 1536) return several || sum ? one : two;
    if (K == 768 && !sum) return f == Format::kIQ3_XXS ? narrow : two;
    if (K == 4096 && sum) return several && f == Format::kIQ2_XXS ? one : two;
    return narrow;
}
// IQ3_S and IQ2_S keep within 64 registers only with one row, the others with two.
inline Setting within_64(Format f, int K, bool sum, int tokens, Setting s) {
    if (s.rows > 1 && (f == Format::kIQ3_S || f == Format::kIQ2_S)) return sum ? Setting{1, 16, 2} : tokens > 1 && K != 2048 ? Setting{1, 24, 1} : Setting{1, 20, 1};
    if (s.rows < 4) return s;
    return sum && K <= 512 && tokens <= 4 ? Setting{2, 16, 2} : tokens > 1 ? Setting{2, 32, 1} : Setting{2, 20, 1};
}
}
// Several tokens: entries = tokens * k. The setting does not depend on the number of entries.
template <class Act>
inline Config default_config(const Card& card, Format f, int N, int K, int /*entries*/, bool sum, int tokens = 1, bool at_most_64 = false) {
    using detail::Setting;
    // [16 bits, 8 bits][gate + up, down][IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S]
    static constexpr Setting big[2][2][6] = {{{{4, 4, 3}, {4, 4, 3}, {4, 4, 3}, {4, 4, 3}, {4, 4, 3}, {4, 4, 3}}, {{4, 4, 3}, {4, 4, 3}, {4, 4, 3}, {4, 4, 3}, {4, 4, 3}, {4, 4, 3}}},
                                             {{{2, 12, 2}, {1, 12, 2}, {1, 12, 2}, {4, 4, 3}, {1, 12, 2}, {1, 12, 2}}, {{2, 8, 3}, {2, 8, 3}, {2, 8, 3}, {4, 4, 3}, {4, 4, 3}, {4, 4, 3}}}};
    static constexpr Setting mid[2][2][6] = {{{{2, 8, 4}, {2, 8, 4}, {2, 8, 4}, {1, 12, 2}, {1, 12, 2}, {1, 12, 2}}, {{2, 14, 1}, {2, 8, 2}, {2, 8, 3}, {1, 10, 3}, {2, 6, 4}, {1, 8, 4}}},
                                             {{{2, 8, 4}, {2, 8, 4}, {2, 8, 4}, {1, 12, 2}, {1, 12, 2}, {1, 12, 2}}, {{2, 8, 3}, {2, 8, 3}, {2, 8, 3}, {1, 8, 4}, {2, 4, 6}, {1, 6, 4}}}};
    static constexpr Setting low[2][2][6] = {{{{2, 12, 2}, {2, 12, 2}, {2, 12, 2}, {2, 12, 2}, {2, 12, 2}, {2, 12, 2}}, {{2, 10, 3}, {2, 8, 4}, {2, 10, 3}, {2, 12, 2}, {2, 10, 3}, {2, 12, 2}}},
                                             {{{2, 12, 2}, {2, 12, 2}, {2, 12, 2}, {2, 12, 2}, {2, 12, 2}, {2, 12, 2}}, {{2, 16, 2}, {2, 8, 4}, {2, 10, 3}, {2, 12, 2}, {2, 8, 4}, {1, 10, 3}}}};
    const int at = f == Format::kIQ1_M || f == Format::kIQ1_S ? 0 : f == Format::kIQ2_XXS ? 1 : f == Format::kIQ2_XS ? 2 : f == Format::kIQ2_S ? 3 : f == Format::kIQ3_XXS ? 4 : 5;
    const int sms = card.sm_count > 0 ? card.sm_count : 1, q = std::is_same<typename detail::Inline<Act>::Base, ActQ81>::value ? 1 : 0;
    Setting s = (sms >= 140 ? big : sms >= 60 ? mid : low)[q][sum ? 1 : 0][at];
    // Everything but one token of Qwen4: NemoChonk's w1 (4096 x 768) and w2 (768 x 4096), Hy4.1's matrices (1536 x 1536), 1 and 4 tokens, and Qwen4 at 4 and 8.
    // Other shapes take the rule of the nearest of these.
    const bool heavy = f == Format::kIQ3_S || f == Format::kIQ2_S;  // two rows need 74 to 80 registers with 16 bits, so at most 24 warps
    const bool light = q == 1 && (f == Format::kIQ1_M || f == Format::kIQ2_XXS || (sum && f == Format::kIQ1_S));  // four rows fit into 74 to 78 registers with 8 bits
    const bool xxs3 = f == Format::kIQ3_XXS;
    // IQ1_S with 8 bits at these row lengths: four rows need 85 to 88 registers, so that two blocks of 384 threads do not fit on an SM at once.
    const bool one_block = q == 1 && sum && f == Format::kIQ1_S && (K == 4096 || K == 2304);
    if (tokens > 1) {
        if (sms >= 140) s = one_block ? Setting{4, 12, 1} : light ? (sum || K >= 1536 ? Setting{4, 12, 2} : f == Format::kIQ1_M ? Setting{4, 16, 1} : Setting{2, 12, 2}) : (sum ? K >= 1536 : K < 2048) ? Setting{4, 12, 1} : q == 1 && f == Format::kIQ3_S && tokens <= 4 ? Setting{2, 8, 3} : q == 0 && !sum && K == 2048 && tokens <= 4 ? Setting{4, 6, 2} : Setting{4, 8, 2};
        else if (sms >= 60) s = heavy ? Setting{2, 8, 3} : Setting{2, 8, 4};  // the fourth block of IQ3_S and IQ2_S would not fit into the registers of an SM
        else if (one_block && sms >= 40) s = {4, 16, 1};  // with fewer SMs one block has too few threads for very long lists
        else if (light) s = !sum && K < 1536 ? Setting{2, 32, 1} : Setting{4, 12, 2};  // four rows: 72 to 78 registers, 3 to 12% faster than the best setting within 64
        else if (sum) s = K >= 1536 ? Setting{2, 24, 1} : heavy ? Setting{2, 12, 2} : Setting{2, 16, 2};
        else s = heavy || K < 2048 ? Setting{2, 24, 1} : Setting{2, 32, 1};
    } else if (!(sum ? K <= 512 : K == 2048) && sms >= 140) {
        if (sum && K >= 4096) s = f == Format::kIQ1_M ? Setting{4, 12, 1} : q == 1 && f == Format::kIQ2_XXS ? Setting{2, 8, 3} : q == 1 && f == Format::kIQ1_S ? Setting{2, 16, 1} : q == 0 && xxs3 ? Setting{4, 4, 4} : q == 0 && f != Format::kIQ1_S ? Setting{4, 8, 1} : Setting{4, 4, 3};
        else if (sum) s = q == 1 && f == Format::kIQ2_XXS ? Setting{1, 12, 2} : q == 0 ? Setting{4, 8, 1} : Setting{4, 4, 4};
        else if (q == 0) s = xxs3 && K < 1536 ? Setting{2, 4, 3} : f == Format::kIQ2_S || f == Format::kIQ2_XS || f == Format::kIQ2_XXS ? Setting{4, 6, 2} : Setting{4, 12, 1};
        else s = xxs3 ? Setting{1, 12, 2} : f == Format::kIQ2_S ? Setting{1, 20, 1} : f == Format::kIQ2_XXS ? (K < 1536 ? Setting{2, 4, 4} : Setting{2, 12, 2}) : Setting{2, 16, 1};
    } else if (!(sum ? K <= 512 : K == 2048) && sms < 60) {
        if (sum) s = heavy ? (q == 0 ? Setting{2, 12, 2} : Setting{1, 16, 2}) : q == 1 && f != Format::kIQ1_M && f != Format::kIQ1_S ? Setting{2, 8, 4} : q == 1 ? Setting{2, 16, 2} : K < 4096 ? Setting{2, 20, 1} : xxs3 ? Setting{2, 16, 1} : Setting{2, 16, 2};
        else s = q == 1 ? (heavy ? Setting{2, 12, 2} : Setting{2, 16, 2}) : Setting{2, 20, 1};
    }
    if (sms < 60 && q == 1 && f == Format::kIQ3_S && !sum && tokens == 1) s = {1, 16, 2};  // two rows need 80 registers and gain 1% or lose
    if (detail::Inline<Act>::value) {
        // The activation inside. Every block computes the rows of x that it needs, so long rows want few large blocks. Against an activation launch of its own (ABBA,
        // both forms at their best, 16 bits): Qwen4, 512 values, 1.10 to 1.20x on the RTX 5090, 1.00 to 1.03x on the RTX 5070; Hy4.1, 1536 values, no clear winner.
        // NemoChonk, 4096 values: do NOT use it there. In its whole step it is 145 us per token slower than the joint launch on the RTX 5090 and 20 us slower than the
        // activation beside the streams on the RTX 5070.
        const bool four = q == 0 && (f == Format::kIQ2_XXS || f == Format::kIQ1_M);  // four rows fit into 80 registers
        if (sms >= 140) s = K <= 512 ? Setting{4, 8, 2} : K < 4096 ? Setting{4, 12, 1} : tokens == 1 || (q == 1 && f == Format::kIQ2_XS) ? Setting{2, 24, 1} : Setting{4, 16, 1};
        else if (sms < 60 && K >= 4096) s = four ? (tokens > 1 ? Setting{4, 12, 2} : Setting{4, 16, 1}) : heavy ? Setting{2, 24, 1} : Setting{2, 32, 1};
        else if (sms < 60 && K >= 1536) s = tokens > 1 ? (q == 1 && !heavy ? Setting{2, 32, 1} : Setting{2, 24, 1}) : q == 1 ? Setting{2, 16, 2} : Setting{2, 20, 1};
    }
    if (sms >= 140 && q == 0 && K == 1536) {  // Hy4.1 in its whole step (one token: found by Task 26e)
        if (tokens == 2) s = {4, 6, 2};
        else if (tokens == 3) s = sum ? Setting{4, 8, 2} : Setting{4, 4, 4};
        else if (tokens == 1 && sum) s = {4, 8, 2};
    }
    if (sms >= 40 && sms < 60 && q == 0 && !at_most_64 && !(detail::Inline<Act>::value && K >= 4096)) s = detail::four_rows_small(f, K, sum || detail::Inline<Act>::value, tokens, s);
    if (at_most_64) s = detail::within_64(f, K, sum || detail::Inline<Act>::value, tokens, s);
    if (N % s.rows != 0) s = {1, 12, 2};
    Config c;
    c.rows = s.rows;
    c.warps = s.warps;
    c.ctas = s.per_sm * sms;
    c.tokens = tokens;
    return c;
}
inline Config default_config(const Card& card, Format f, int N, int K, int entries) { return default_config<ActQ16>(card, f, N, K, entries, K < N); }
}  // namespace strata::cuda::sm120_v3::xl
