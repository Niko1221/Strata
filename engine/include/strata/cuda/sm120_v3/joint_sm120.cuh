#pragma once
// joint_sm120.cuh — several different matrices in ONE launch, for NVIDIA Blackwell (sm_120 / sm_120a), M = 1 to 4 activation rows.
//
// Matrices of 1 to 6 MB reach only 50 to 75% of the read speed on an RTX 5090 when each has a launch of its own: starting and running out cost about as much
// time as the rows. Matrices whose inputs are ready at the same time share these costs here. Examples from NemoChonk: q, k, v and the output gate of the
// linear attention with the router and the projection to the experts' space; or the output matrix together with ten experts.
//
//   joint::Part<ActQ16> part[3];
//   part[0] = joint::dense_part<ActQ16>(iqd::Format::kIQ3_S, w_q, {q, meta}, y_q, 3072, 3072, iqd::book_of(book));     // codebook format
//   part[1] = joint::dense_part<ActQ16>(joint::Dense::kQ8_0, w_down, {q, meta}, y_down, 768, 3072);
//   part[2] = joint::float_part<ActQ16>(joint::Dense::kF32, w_router, x_fp32, y_router, 512, 3072);                    // BF16 and F32 take FP32 activations
//   joint::Config c = joint::default_config(card, part, 3);
//   cudaError_t e = joint::launch(part, 3, c, stream, /*pdl=*/true);
//
// PARTS may differ in format, N, K, x and y; at most kMaxParts, with at most kMaxTables different codebooks.
//   Weights: N rows without padding, 16-byte aligned, readable up to the next multiple of 16 bytes; K a multiple of 256. Q8_0: 34 bytes per 32 weights.
//   x and meta 16-byte aligned. y[n] for each part.
// A LIST OF EXPERTS is one part as well (list_part): matrix e is ptr[ids[e]], both read from device memory after the wait.
//   sum = false: y[e * N + n]; an empty entry (ids[e] < 0 or a null pointer) leaves its rows as they are.  sum = true: y[n] = sum over e of gate[e] * row n of e,
//   added in the order of the list. An empty entry is left out, whatever its gate holds. Needs a Workspace of work_bytes(N, entries) bytes, zeroed once.
//   ZERO IT AGAIN after every fault and after a chain that was stopped half-way: its counters have to be 0 between two launches, and nothing else puts them back.
//   Launches of any N, entries and tokens may use one workspace one after the other, if it is large enough for each. Two launches that may overlap need two.
//   xl_sm120.cuh has a layout of its own: never share a workspace with it.
//   shared_x = false: entry e reads x row e.
//
// SEVERAL TOKENS: launch<M>() with M = 2, 3 or 4, for ActQ16 and ActQ81 (FP32 would need more registers than there are), default_config(card, part, parts, M). Row t of x
//   starts t * K values (and t * K / 32 metas) behind row 0, row t of y t * N values behind row 0.
//   Lists hold the pairs of all tokens, those of token 0 first: entries = M * k, tokens = M, ids and gates [M][k] as a router writes them. shared_x = true: the
//   entries of token t read row t of x; y[e * N + n]. sum = true: y[t * N + n] adds up the k entries of token t; work_bytes(N, entries).
//   Every row of the result has the bits that launch<1>() gives for it.
//
// HOW IT WORKS. Every warp works on rows of one part only: 32, 16 or 8 lanes per row, the most that K fills completely, so 1, 2 or 4 row groups at once. It takes
// one chunk of them after the other, with the next chunk already on its way. The host gives each part a number of warps so that the warp with the most work has as little
// as possible. The first weights of a warp are loaded before the wait, as plain words whatever the format: that keeps the one barrier of a block (for the codebooks in shared memory) outside every branch. The codebook formats use the decoders of
// iqd_sm120.cuh. BITS: a codebook part gives the bits of iqd_sm120.cuh with split = 1 if K is 256, 512 or a multiple of 1024. For other K fewer lanes share a row, the
// additions run in another order and the last bits differ (rel_l2 against FP64 below 1e-6 either way). Against other single kernels (dense, xl) the bits differ in
// general. They do not depend on the grid, the warps, the trigger or the other parts.
//
// Sums: every warp stores its rows per expert and adds their number to a counter per 64 output rows; the warp that completes a counter adds the experts up and
// sets the counter back to zero.
//
// PDL. One warp more than needed has no loads of its own: its first action is wait, fence, trigger. The others read weights and codebooks before their wait, x,
// ids, pointers and gates after it, and write y after it. That is safe in front of any kernel.
//   early_trigger   trigger before the wait: allowed only if every later kernel waits before it reads anything that was written in front of this one.
//   list_ready      ids and pointers are complete before the kernel in FRONT of this one may start: there has to be a kernel with a safe trigger between their writer and
//                   this one. Then the experts' weights are loaded before the wait as well. Without that kernel every result is wrong (tested both ways).

#include "iqd_sm120.cuh"

namespace strata::cuda::sm120_v3::joint {

constexpr int kMaxParts = 10, kMaxTables = 4;

enum class Dense : std::uint8_t { kQ8_0 = 16, kBF16, kF32 };
struct Workspace {  // for a sum of experts: at least work_bytes(N, entries) bytes; launch() refuses a smaller one
    void* p = nullptr;
    std::size_t bytes = 0;
    constexpr Workspace() = default;
    constexpr Workspace(std::nullptr_t) {}
    constexpr Workspace(void* p_, std::size_t bytes_) : p(p_), bytes(bytes_) {}
};
struct Format {  // iqd::Format or Dense
    std::uint8_t id = 0;
    constexpr Format() = default;
    constexpr Format(iqd::Format f) : id(static_cast<std::uint8_t>(f)) {}
    constexpr Format(Dense f) : id(static_cast<std::uint8_t>(f)) {}
};

template <class Act>
struct Part {
    Format fmt;
    const std::uint8_t* weights = nullptr;
    Act x{};
    float* y = nullptr;
    int N = 0, K = 0;
    iqd::Book book{};
    const float* xf = nullptr;  // BF16 and F32: their activations
    // A list of experts: ptr is set, weights is not.
    const std::uint8_t* const* ptr = nullptr;
    const std::int32_t* ids = nullptr;  // nullptr: entry e is matrix e
    const float* gate = nullptr;        // sum only; nullptr: ones
    int entries = 1, tokens = 1;        // tokens: M of the launch
    bool shared_x = true, sum = false;
    Workspace work{};                   // sum only
};
template <class Act>
inline Part<Act> dense_part(Format f, const std::uint8_t* weights, Act x, float* y, int N, int K, const iqd::Book& book = {}) {
    Part<Act> p;
    p.fmt = f;
    p.weights = weights;
    p.x = x;
    p.y = y;
    p.N = N;
    p.K = K;
    p.book = book;
    return p;
}
template <class Act>
inline Part<Act> float_part(Dense f, const std::uint8_t* weights, const float* x, float* y, int N, int K) {
    Part<Act> p = dense_part<Act>(f, weights, Act{}, y, N, K);
    p.xf = x;
    return p;
}
template <class Act>
inline Part<Act> list_part(Format f, const std::uint8_t* const* ptr, const std::int32_t* ids, int entries, Act x, bool shared_x, const float* gate, Workspace work, float* y, int N, int K, const iqd::Book& book, int tokens = 1) {  // work: nullptr = no sum
    Part<Act> p = dense_part<Act>(f, nullptr, x, y, N, K, book);
    p.ptr = ptr;
    p.ids = ids;
    p.entries = entries;
    p.tokens = tokens;
    p.shared_x = shared_x;
    p.gate = gate;
    p.work = work;
    p.sum = work.p != nullptr;
    return p;
}

struct Config {
    int warps = 8;         // per block, 1 to 16
    int ctas = 0;          // grid size
    int rows = 2;          // rows that a warp works on at the same time, 2 or 4 (F32 matrices: half as many). 4: at most 8 warps, more registers, fewer reads of x
    int dense_cost = 100;  // time of a chunk of Q8_0, BF16 or F32 in percent of a chunk in a codebook format: how the host shares the warps out
    bool early_trigger = false, list_ready = false;
    int row_cost = 40;     // M > 1: time that each further row adds to a chunk of a dense matrix, in percent. Lists work on one row per entry.
                           // 0 or more: launch() does NOT check it, and a negative value can break share_out(), which divides by the cost that comes out
    bool exact_shape = false;  // set by default_config(): this group was measured on this card with this M. false: a guess, tune it
};

// What a sum stores as the rows of an empty entry. Arithmetic on the card gives only one NaN, 0x7FFFFFFF, so this one marks nothing else.
constexpr std::uint32_t kEmptyRow = 0xFFFFFFFFu;
constexpr int kSumRows = 64, kCounters = 256;  // output rows per counter; counters in a workspace, 32 bytes each, the rows stand behind them
inline std::size_t work_bytes(int N, int entries) {  // entries: of all tokens together
    return (static_cast<std::size_t>(kCounters) * 32 + static_cast<std::size_t>(N) * static_cast<std::size_t>(entries) * 4 + 127) / 128 * 128;
}

namespace detail {

namespace dec = iqd::detail;
using iq::detail::div_any;
using iq::detail::divider;

template <class Act>
struct Mat {
    const std::uint8_t* weights;
    const std::uint8_t* const* ptr;
    const std::int32_t* ids;
    const float* gate;
    const float* xf;
    Act x;
    float* y;             // y[e * N + n]; with a sum the rows in the workspace. Dense: y[t * N + n]
    float* total;         // sum: the result, [t * N + n]
    int* done;            // sum: a counter per kSumRows output rows of a token, 32 bytes apart
    int slice_log2;       // sum: tasks per counter and matrix
    std::uint32_t level[4];
    float unit;
    int N, K, row_bytes, group_bytes;
    int lanes_log2;       // lanes per row: 8, 16 or 32
    int rows;             // rows of a task: those that a warp works on at the same time
    int groups, entries;  // tasks per matrix, matrices
    int tasks, per;       // tasks of all matrices, and how many of them one warp takes
    int first;            // number of its first warp in the grid
    int table;            // word where its codebook starts in shared memory
    int each;             // lists: entries per token
    std::uint32_t inv_groups, inv_each;
    std::uint8_t fmt;
    bool shared_x, sum;
};
template <class Act>
struct Args {
    Mat<Act> m[kMaxParts];
    const std::uint32_t* table[kMaxTables];
    int table_end[kMaxTables];  // words
    int parts, tables;
    bool trigger_first, list_ready;
};

__device__ __forceinline__ void touch(const void* p) {  // brings a sector into the L1; nobody waits for the value
    asm volatile("{ .reg .b32 unused; ld.global.u32 unused, [%0]; }" :: "l"(p) : "memory");
}
__device__ __forceinline__ const void* values_of(const ActF32& x) { return x.x; }
__device__ __forceinline__ const void* values_of(const ActQ81& x) { return x.q; }
__device__ __forceinline__ const void* values_of(const ActQ16& x) { return x.q; }
template <class Act> constexpr int kValueBytes = std::is_same<Act, ActF32>::value ? 4 : std::is_same<Act, ActQ16>::value ? 2 : 1;
// `values` activations of `size` bytes each, unit b
__device__ __forceinline__ void touch_unit(const void* x, int values, int size, int b) {
    const std::uint8_t* p = static_cast<const std::uint8_t*>(x) + b * values * size;
#pragma unroll
    for (int i = 0; i < values * size; i += 32) touch(p + i);
}

template <class Act> __device__ __forceinline__ Act row_of(const Act& x, std::size_t values);
template <> __device__ __forceinline__ ActF32 row_of(const ActF32& x, std::size_t v) { return {x.x + v}; }
template <> __device__ __forceinline__ ActQ81 row_of(const ActQ81& x, std::size_t v) { return {x.q + v, x.meta + (v >> 5)}; }
template <> __device__ __forceinline__ ActQ16 row_of(const ActQ16& x, std::size_t v) { return {x.q + v, x.meta + (v >> 5)}; }
template <int M> constexpr int kPadded = M == 3 ? 4 : M;  // sums per matrix row: the fold over the lanes wants a power of two

// Every format: S = 1 or 2 for Config::rows = 2 or 4; kRows rows at a time, kPer weights of each per lane and chunk. load() fetches the weights of unit b of the row that starts at `row`; add() adds
// their products with x to acc. add_rows() does it for M rows of x, acc[r * kPadded<M> + t]: every weight is decoded once, one or two rows of x are held at a time, and the
// sums rotate so that the current ones stand in front.
template <class D, int S>
struct Codes {
    static constexpr int kRows = 2 * S, kPer = 32, kTable = D::kTable;
    using Raw = typename D::Raw;
    static constexpr int row_bytes(int K) { return K / 256 * D::kBytes; }
    template <class Act> static __device__ __forceinline__ void touch_x(const dec::Args<Act>& v, const float*, int b) { touch_unit(values_of(v.x), kPer, kValueBytes<Act>, b); }
    // Blocks start at even addresses; words are joined from aligned ones. shift(): address & 2 of the data of unit b.
    static __device__ __forceinline__ int shift(const std::uint8_t* row, int b) { return static_cast<int>((static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(row)) + static_cast<std::uint32_t>((b >> 3) * D::kBytes) + 2u) & 2u); }
    static __device__ __forceinline__ Raw load(const std::uint8_t* row, int b, int& odd) {
        odd = shift(row, b);
        return D::load(row + (b >> 3) * D::kBytes, b & 7, odd);
    }
    template <class Act>
    static __device__ __forceinline__ void add(const dec::Args<Act>& v, const float*, const Raw (&raw)[kRows], const int (&odd)[kRows], int b, const std::uint32_t* tab, const std::uint32_t* level, float (&acc)[kRows]) {
        dec::add_chunk<D, Act, kRows>(v, raw, odd, b, true, tab, level, acc);
    }
    template <int M, class Act>
    static __device__ __forceinline__ void add_rows(const dec::Args<Act>& v, const float*, int K, const Raw (&raw)[kRows], const int (&odd)[kRows], int b, const std::uint32_t* tab, const std::uint32_t* level, float (&acc)[kRows * kPadded<M>]) {
        constexpr int A = kPadded<M>;
        constexpr bool k16 = std::is_same<Act, ActQ16>::value;
        dec::Decoded d[kRows];
        float scale[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            d[r] = D::decode(raw[r], b & 7, odd[r], tab, level);
            scale[r] = q4::half_bits(D::half(raw[r]));
        }
#pragma unroll 1
        for (int t = 0; t < M; ++t) {
            std::uint32_t x[k16 ? 16 : 8];
#pragma unroll
            for (int i = 0; i < (k16 ? 4 : 2); ++i) {
                const uint4 u = reinterpret_cast<const uint4*>(v.x.q + static_cast<std::size_t>(t) * K + 32 * b)[i];
                x[4 * i] = u.x; x[4 * i + 1] = u.y; x[4 * i + 2] = u.z; x[4 * i + 3] = u.w;
            }
            const float xs = v.x.meta[static_cast<std::size_t>(t) * (K >> 5) + b].scale * v.unit;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                int s[2] = {0, 0};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if constexpr (k16) s[i >> 2] = dp2a_hi_ss(x[2 * i + 1], d[r].w[i], dp2a_lo_ss(x[2 * i], d[r].w[i], s[i >> 2]));
                    else s[i >> 2] = dp4a_ss(d[r].w[i], x[i], s[i >> 2]);
                }
                float f;  // see dec::add_chunk()
                if constexpr (k16 && std::is_same<D, dec::IQ4_XS>::value) f = small_int_to_float(d[r].k0) * static_cast<float>(s[0] + s[1]);
                else f = static_cast<float>(D::kTwoScales ? d[r].k0 * s[0] + d[r].k1 * s[1] : d[r].k0 * (s[0] + s[1]));
                acc[r * A] = fmaf(xs * scale[r], f, acc[r * A]);
            }
            q4::rotate<A, kRows, 1>(acc);
        }
        if constexpr (A > M) q4::rotate<A, kRows, A - M>(acc);
    }
};
template <int S>
struct Q8_0 {
    static constexpr int kRows = 2 * S, kPer = 16, kTable = 0;
    struct Raw { std::uint32_t w[5], d; };
    static constexpr int row_bytes(int K) { return K / 32 * 34; }
    template <class Act> static __device__ __forceinline__ void touch_x(const dec::Args<Act>& v, const float*, int b) { touch_unit(values_of(v.x), kPer, kValueBytes<Act>, b); }
    static __device__ __forceinline__ int shift(const std::uint8_t* row, int b) { return static_cast<int>((static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(row)) + static_cast<std::uint32_t>((b >> 1) * 34) + 2u) & 2u); }
    static __device__ __forceinline__ Raw load(const std::uint8_t* row, int b, int& odd) {
        const std::uint8_t *block = row + (b >> 1) * 34, *p = block + 2 + 16 * (b & 1);
        odd = shift(row, b);
        Raw r;
#pragma unroll
        for (int i = 0; i < 4; ++i) r.w[i] = dec::load32(p - odd + 4 * i);
        r.w[4] = dec::load32(p + 12 + odd);  // the last word only if the weights reach into it
        r.d = dec::load16(block);
        return r;
    }
    template <class Act>
    static __device__ __forceinline__ void add(const dec::Args<Act>& v, const float*, const Raw (&raw)[kRows], const int (&odd)[kRows], int b, const std::uint32_t*, const std::uint32_t*, float (&acc)[kRows]) {
        if constexpr (std::is_same<Act, ActF32>::value) {
            float4 x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = reinterpret_cast<const float4*>(v.x.x)[4 * b + i];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const float s = q4::half_bits(raw[r].d);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const std::uint32_t u = dec::join(raw[r].w[i], raw[r].w[i + 1], odd[r]) ^ 0x80808080u;
                    float w[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) w[j] = (__uint_as_float(__byte_perm(u, kRoundBiasBits, 0x7650u + static_cast<unsigned>(j))) - (kRoundBias + 128.0f)) * s;
                    acc[r] = fmaf(w[3], x[i].w, fmaf(w[2], x[i].z, fmaf(w[1], x[i].y, fmaf(w[0], x[i].x, acc[r]))));
                }
            }
        } else {
            constexpr bool k16 = std::is_same<Act, ActQ16>::value;
            std::uint32_t x[k16 ? 8 : 4];
#pragma unroll
            for (int i = 0; i < (k16 ? 2 : 1); ++i) {
                const uint4 u = reinterpret_cast<const uint4*>(v.x.q)[(k16 ? 2 : 1) * b + i];
                x[4 * i] = u.x; x[4 * i + 1] = u.y; x[4 * i + 2] = u.z; x[4 * i + 3] = u.w;
            }
            const float xs = v.x.meta[b >> 1].scale;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                int s = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const std::uint32_t w = dec::join(raw[r].w[i], raw[r].w[i + 1], odd[r]);
                    if constexpr (k16) s = dp2a_hi_ss(x[2 * i + 1], w, dp2a_lo_ss(x[2 * i], w, s));
                    else s = dp4a_ss(w, x[i], s);
                }
                acc[r] = fmaf(xs * q4::half_bits(raw[r].d), static_cast<float>(s), acc[r]);
            }
        }
    }
    template <int M, class Act>
    static __device__ __forceinline__ void add_rows(const dec::Args<Act>& v, const float* xf, int K, const Raw (&raw)[kRows], const int (&odd)[kRows], int b, const std::uint32_t* tab, const std::uint32_t* level, float (&acc)[kRows * kPadded<M>]) {
        constexpr int A = kPadded<M>;
#pragma unroll 1
        for (int t = 0; t < M; ++t) {
            float s[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) s[r] = acc[r * A];
            dec::Args<Act> one = v;
            one.x = row_of(v.x, static_cast<std::size_t>(t) * static_cast<std::size_t>(K));
            add<Act>(one, xf + static_cast<std::size_t>(t) * static_cast<std::size_t>(K), raw, odd, b, tab, level, s);
#pragma unroll
            for (int r = 0; r < kRows; ++r) acc[r * A] = s[r];
            q4::rotate<A, kRows, 1>(acc);
        }
        if constexpr (A > M) q4::rotate<A, kRows, A - M>(acc);
    }
};
template <int S>
struct Bf16 {
    static constexpr int kRows = 2 * S, kPer = 16, kTable = 0;
    struct Raw { uint4 v[2]; };
    static constexpr int row_bytes(int K) { return 2 * K; }
    template <class Act> static __device__ __forceinline__ void touch_x(const dec::Args<Act>&, const float* xf, int b) { touch_unit(xf, kPer, 4, b); }
    static __device__ __forceinline__ int shift(const std::uint8_t*, int) { return 0; }
    static __device__ __forceinline__ Raw load(const std::uint8_t* row, int b, int&) {
        const uint4* p = reinterpret_cast<const uint4*>(row + 32 * b);
        return {{__ldcs(p), __ldcs(p + 1)}};
    }
    template <class Act>
    static __device__ __forceinline__ void add(const dec::Args<Act>&, const float* xf, const Raw (&raw)[kRows], const int (&)[kRows], int b, const std::uint32_t*, const std::uint32_t*, float (&acc)[kRows]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float4 x0 = reinterpret_cast<const float4*>(xf)[4 * b + 2 * i], x1 = reinterpret_cast<const float4*>(xf)[4 * b + 2 * i + 1];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const uint4 v = raw[r].v[i];
                const auto pair = [&](std::uint32_t w, float a, float c, float s) { return fmaf(__uint_as_float(w & 0xFFFF0000u), c, fmaf(__uint_as_float(w << 16), a, s)); };
                acc[r] = pair(v.w, x1.z, x1.w, pair(v.z, x1.x, x1.y, pair(v.y, x0.z, x0.w, pair(v.x, x0.x, x0.y, acc[r]))));
            }
        }
    }
    template <int M, class Act>
    static __device__ __forceinline__ void add_rows(const dec::Args<Act>& v, const float* xf, int K, const Raw (&raw)[kRows], const int (&odd)[kRows], int b, const std::uint32_t* tab, const std::uint32_t* level, float (&acc)[kRows * kPadded<M>]) {
        constexpr int A = kPadded<M>;
#pragma unroll 1
        for (int t = 0; t < M; ++t) {
            float s[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) s[r] = acc[r * A];
            dec::Args<Act> one = v;
            one.x = row_of(v.x, static_cast<std::size_t>(t) * static_cast<std::size_t>(K));
            add<Act>(one, xf + static_cast<std::size_t>(t) * static_cast<std::size_t>(K), raw, odd, b, tab, level, s);
#pragma unroll
            for (int r = 0; r < kRows; ++r) acc[r * A] = s[r];
            q4::rotate<A, kRows, 1>(acc);
        }
        if constexpr (A > M) q4::rotate<A, kRows, A - M>(acc);
    }
};
template <int S>
struct F32 {  // half the rows, but as many bytes per lane
    static constexpr int kRows = S, kPer = 16, kTable = 0;
    struct Raw { uint4 v[4]; };
    static constexpr int row_bytes(int K) { return 4 * K; }
    template <class Act> static __device__ __forceinline__ void touch_x(const dec::Args<Act>&, const float* xf, int b) { touch_unit(xf, kPer, 4, b); }
    static __device__ __forceinline__ int shift(const std::uint8_t*, int) { return 0; }
    static __device__ __forceinline__ Raw load(const std::uint8_t* row, int b, int&) {
        const uint4* p = reinterpret_cast<const uint4*>(row + 64 * b);
        return {{__ldcs(p), __ldcs(p + 1), __ldcs(p + 2), __ldcs(p + 3)}};
    }
    template <class Act>
    static __device__ __forceinline__ void add(const dec::Args<Act>&, const float* xf, const Raw (&raw)[kRows], const int (&)[kRows], int b, const std::uint32_t*, const std::uint32_t*, float (&acc)[kRows]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 x = reinterpret_cast<const float4*>(xf)[4 * b + i];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const uint4 v = raw[r].v[i];
                acc[r] = fmaf(__uint_as_float(v.w), x.w, fmaf(__uint_as_float(v.z), x.z, fmaf(__uint_as_float(v.y), x.y, fmaf(__uint_as_float(v.x), x.x, acc[r]))));
            }
        }
    }
    template <int M, class Act>
    static __device__ __forceinline__ void add_rows(const dec::Args<Act>& v, const float* xf, int K, const Raw (&raw)[kRows], const int (&odd)[kRows], int b, const std::uint32_t* tab, const std::uint32_t* level, float (&acc)[kRows * kPadded<M>]) {
        constexpr int A = kPadded<M>;
#pragma unroll 1
        for (int t = 0; t < M; ++t) {
            float s[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) s[r] = acc[r * A];
            dec::Args<Act> one = v;
            one.x = row_of(v.x, static_cast<std::size_t>(t) * static_cast<std::size_t>(K));
            add<Act>(one, xf + static_cast<std::size_t>(t) * static_cast<std::size_t>(K), raw, odd, b, tab, level, s);
#pragma unroll
            for (int r = 0; r < kRows; ++r) acc[r * A] = s[r];
            q4::rotate<A, kRows, 1>(acc);
        }
        if constexpr (A > M) q4::rotate<A, kRows, A - M>(acc);
    }
};

// Calls f(format type).
template <int S, class Fn>
__device__ __forceinline__ void with_format(std::uint8_t id, Fn&& f) {
    switch (id) {
        case static_cast<std::uint8_t>(iqd::Format::kIQ1_S): f(Codes<dec::IQ1_S, S>{}); break;
        case static_cast<std::uint8_t>(iqd::Format::kIQ1_M): f(Codes<dec::IQ1_M, S>{}); break;
        case static_cast<std::uint8_t>(iqd::Format::kIQ2_XXS): f(Codes<dec::IQ2_XXS, S>{}); break;
        case static_cast<std::uint8_t>(iqd::Format::kIQ2_XS): f(Codes<dec::IQ2_XS, S>{}); break;
        case static_cast<std::uint8_t>(iqd::Format::kIQ2_S): f(Codes<dec::IQ2_S, S>{}); break;
        case static_cast<std::uint8_t>(iqd::Format::kIQ3_XXS): f(Codes<dec::IQ3_XXS, S>{}); break;
        case static_cast<std::uint8_t>(iqd::Format::kIQ3_S): f(Codes<dec::IQ3_S, S>{}); break;
        case static_cast<std::uint8_t>(iqd::Format::kIQ4_XS): f(Codes<dec::IQ4_XS, S>{}); break;
        case static_cast<std::uint8_t>(Dense::kQ8_0): f(Q8_0<S>{}); break;
        case static_cast<std::uint8_t>(Dense::kBF16): f(Bf16<S>{}); break;
        case static_cast<std::uint8_t>(Dense::kF32): f(F32<S>{}); break;
        default: break;
    }
}


template <int S> struct alignas(16) Held { std::uint32_t w[16 * S]; };  // the first chunk of a warp, whatever its format

// Where a warp stands: chunk c of task g of matrix e, whose first row starts at w (nullptr: empty entry).
struct At { const std::uint8_t* w; int e, g, c; };

// The rows of one lane within its task: first + 0 .. kRows - 1. Behind the end of the matrix the last row is taken again and not stored.
template <class F, class Act>
__device__ __forceinline__ const std::uint8_t* row_at(const Mat<Act>& m, const At& t, int lane, int r) { return t.w + min((lane >> m.lanes_log2) * F::kRows + r, m.N - 1 - t.g * m.rows) * m.row_bytes; }
template <class Act>
__device__ __forceinline__ int unit_of(const Mat<Act>& m, int c, int lane) { return (c << m.lanes_log2) + (lane & ((1 << m.lanes_log2) - 1)); }
template <class F, class Act>
__device__ __forceinline__ void load_chunk(const Mat<Act>& m, const At& t, int lane, typename F::Raw (&raw)[F::kRows], int (&odd)[F::kRows]) {
#pragma unroll
    for (int r = 0; r < F::kRows; ++r) raw[r] = F::load(row_at<F>(m, t, lane, r), unit_of(m, t.c, lane), odd[r]);
}
// The end of a warp of a sum: tasks first .. first + count - 1 (task g of matrix e is number e * groups + g) are stored.
template <bool kTokens, class Act>
__device__ __forceinline__ void add_up(const Mat<Act>& m, int first, int count, int lane) {
    __threadfence();  // every lane for the rows that it stored
    __syncwarp();
    const int slice = 1 << m.slice_log2;  // tasks per counter and matrix
    int e = div_any(first, m.inv_groups, m.groups), g = first - e * m.groups;
#pragma unroll 1
    while (count > 0) {
        const int part = g >> m.slice_log2, end = min((part + 1) * slice, m.groups), mine = min(end - g, count);
        const int token = kTokens ? div_any(e, m.inv_each, m.each) : 0;
        int* counter = m.done + 8 * (token * ((m.N + kSumRows - 1) / kSumRows) + part);
        const float *rows = m.y + static_cast<std::size_t>(token * m.each) * static_cast<std::size_t>(m.N), *gates = m.gate ? m.gate + token * m.each : nullptr;
        int before = 0;
        if (lane == 0) before = atomicAdd(counter, mine);
        before = __shfl_sync(0xFFFFFFFFu, before, 0);
        if (before + mine == (end - part * slice) * m.each) {  // the last one: nobody else touches these rows any more
            __threadfence();
            if (lane == 0) *counter = 0;
#pragma unroll 1
            for (int n = part * kSumRows + lane; n < min((part + 1) * kSumRows, m.N); n += 32) {
                float v = 0.0f;
#pragma unroll 1
                for (int k = 0; k < m.each; k += 8) {  // eight loads under way at a time: one after the other they would cost ten times the latency of the L2
                    float value[8], gate[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const bool there = k + i < m.each;
                        value[i] = there ? __ldcg(rows + static_cast<std::size_t>(k + i) * static_cast<std::size_t>(m.N) + n) : 0.0f;
                        gate[i] = there && gates ? gates[k + i] : 1.0f;
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) if (k + i < m.each && __float_as_uint(value[i]) != kEmptyRow) v = fmaf(gate[i], value[i], v);
                }
                m.total[static_cast<std::size_t>(token) * static_cast<std::size_t>(m.N) + n] = v;
            }
        }
        count -= mine;
        g += mine;
        if (g == m.groups) {
            g = 0;
            ++e;
        }
    }
}

template <class Act, bool kLists, int S, int M>
__global__ __launch_bounds__(S == 1 ? 544 : 288) void joint_rows(const Args<Act> a) {
    extern __shared__ std::uint32_t s_table[];
    const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>(threadIdx.x >> 5), warps = static_cast<int>(blockDim.x >> 5) - 1;
    const bool gives = warp == warps;  // the extra warp
    if (a.trigger_first) pdl_trigger();
    else if (gives) pdl_wait_fence_trigger();

    const int w = static_cast<int>(blockIdx.x) * warps + warp;
    int i = 0;
#pragma unroll 1
    while (i + 1 < a.parts && w >= a.m[i + 1].first) ++i;
    const Mat<Act>& m = a.m[i];
    const int task = (w - m.first) * m.per;
    const bool busy = !gives && task < m.tasks, list = kLists && m.ptr != nullptr, late = list && !a.list_ready;

    const auto row_group = [&](int e, int g) -> const std::uint8_t* {
        const std::uint8_t* base = m.weights;
        if (list) {
            const int id = m.ids ? m.ids[e] : e;
            base = id < 0 ? nullptr : m.ptr[id];
            if (base == nullptr) return nullptr;
        }
        return base + static_cast<std::size_t>(g) * static_cast<std::size_t>(m.group_bytes);
    };
    At at{nullptr, 0, task, 0};
    if (kLists && m.entries > 1) {
        at.e = div_any(task, m.inv_groups, m.groups);
        at.g = task - at.e * m.groups;
    }

    Held<S> held;
    if (busy && !late) {
        at.w = row_group(at.e, at.g);
        if (at.w != nullptr) {
            with_format<S>(m.fmt, [&](auto f) {
                using F = decltype(f);
                typename F::Raw raw[F::kRows];
                int odd[F::kRows];
                load_chunk<F>(m, at, lane, raw, odd);
#pragma unroll
                for (int r = 0; r < F::kRows; ++r) *reinterpret_cast<typename F::Raw*>(&held.w[16 * S / F::kRows * r]) = raw[r];
            });
        }
    }
    // The codebooks, one behind the other.
    int k = 0;
#pragma unroll 1
    for (int o = gives ? kMaxTables * 1024 : static_cast<int>(threadIdx.x); o < a.table_end[a.tables - 1] / 4; o += 32 * warps) {
#pragma unroll 1
        while (4 * o >= a.table_end[k]) ++k;
        reinterpret_cast<uint4*>(s_table)[o] = reinterpret_cast<const uint4*>(a.table[k])[o - (k ? a.table_end[k - 1] / 4 : 0)];
    }
    __syncthreads();
    if (!busy) {
        if (!gives) pdl_wait();
        return;
    }
    pdl_wait();
    if (late) at.w = row_group(at.e, at.g);

    with_format<S>(m.fmt, [&](auto f) {
        using F = decltype(f);
        using Raw = typename F::Raw;
        constexpr int R = F::kRows;
        static_assert(sizeof(Raw) * R <= sizeof(Held<S>));
        const std::uint32_t* tab = s_table + m.table;
        const std::uint32_t level[4] = {m.level[0], m.level[1], m.level[2], m.level[3]};
        const int chunks = (m.K / F::kPer) >> m.lanes_log2, inl = lane & ((1 << m.lanes_log2) - 1);
        dec::Args<Act> view{};  // add() reads x and unit
        const auto x_of = [&](int e) { return row_of(m.x, static_cast<std::size_t>(M > 1 && m.shared_x ? div_any(e, m.inv_each, m.each) : e) * static_cast<std::size_t>(m.K)); };  // entry e of a list
        const bool own_rows = kLists && (!m.shared_x || (M > 1 && list));
        view.x = own_rows ? x_of(at.e) : m.x;
        view.unit = m.unit;
        Raw now[R], ahead[R];
        int odd[R], odd_ahead[R];
        if (late) {
            if (at.w != nullptr) load_chunk<F>(m, at, lane, now, odd);
        } else {
#pragma unroll
            for (int r = 0; r < R; ++r) now[r] = *reinterpret_cast<const Raw*>(&held.w[16 * S / F::kRows * r]);
#pragma unroll
            for (int r = 0; r < R; ++r) odd[r] = F::shift(row_at<F>(m, at, lane, r), inl);
        }
        const int count = min(m.per, m.tasks - task);
        // W: rows of x that every matrix row is multiplied with.
        const auto products = [&](auto width) {
            constexpr int W = decltype(width)::value, A = kPadded<W>, V = R * A, kKeep = V > 8 ? V / 8 : 1;
            float acc[V];
#pragma unroll
            for (int v = 0; v < V; ++v) acc[v] = 0.0f;
            // The chunks of x behind the first one are on their way while the first weights are worked on.
#pragma unroll 1
            for (int t = 0; t < W; ++t) {
                dec::Args<Act> row = view;
                row.x = row_of(view.x, static_cast<std::size_t>(t) * static_cast<std::size_t>(m.K));
#pragma unroll 1
                for (int c = 1; c < chunks; ++c) F::template touch_x<Act>(row, m.xf + static_cast<std::size_t>(t) * static_cast<std::size_t>(m.K), unit_of(m, c, lane));
            }
            int left = count;
#pragma unroll 1
            for (;;) {
                At next = at;
                const bool ends = ++next.c == chunks;
                bool more = true;
                if (ends) {
                    next.c = 0;
                    ++next.g;
                    if (kLists && next.g == m.groups) {
                        next.g = 0;
                        ++next.e;
                    }
                    more = --left > 0;
                    if (more) next.w = row_group(next.e, next.g);
                }
                if (more && (!kLists || next.w != nullptr)) load_chunk<F>(m, next, lane, ahead, odd_ahead);
                if (!kLists || at.w != nullptr) {
                    if constexpr (W == 1) F::template add<Act>(view, m.xf, now, odd, unit_of(m, at.c, lane), tab, level, acc);
                    else F::template add_rows<W, Act>(view, m.xf, m.K, now, odd, unit_of(m, at.c, lane), tab, level, acc);
                }
                if (ends) {
                    q4::fold<V, 8>(acc, lane & 7);
#pragma unroll
                    for (int v = 0; v < kKeep; ++v) {
                        if (m.lanes_log2 > 3) acc[v] += __shfl_xor_sync(0xFFFFFFFFu, acc[v], 8);
                        if (m.lanes_log2 > 4) acc[v] += __shfl_xor_sync(0xFFFFFFFFu, acc[v], 16);
                    }
                    if (inl < (V < 8 ? V : 8)) {
                        const int first = q4::fold_first<V, 8>(inl);
#pragma unroll
                        for (int v = 0; v < kKeep; ++v) {
                            const int t = (first + v) & (A - 1), row = at.g * m.rows + (lane >> m.lanes_log2) * R + (first + v) / A;
                            // An empty entry has nothing to store, but a sum has to know that.
                            if (t < W && row < m.N && (!kLists || at.w != nullptr || m.sum)) m.y[(kLists ? static_cast<std::size_t>(at.e) * static_cast<std::size_t>(m.N) : 0) + static_cast<std::size_t>(t) * static_cast<std::size_t>(m.N) + row] = !kLists || at.w != nullptr ? acc[v] : __uint_as_float(kEmptyRow);
                        }
                    }
#pragma unroll
                    for (int v = 0; v < V; ++v) acc[v] = 0.0f;
                    if (own_rows && next.e != at.e) view.x = x_of(next.e);
                }
                if (!more) break;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    now[r] = ahead[r];
                    odd[r] = odd_ahead[r];
                }
                at = next;
            }
        };
        if constexpr (M > 1) {
            if (list) products(std::integral_constant<int, 1>{});
            else products(std::integral_constant<int, M>{});
        } else {
            products(std::integral_constant<int, 1>{});
        }
        if (kLists && m.sum) add_up<(M > 1)>(m, task, count, lane);
    });
}
struct Facts { int rows, per, row_bytes, table; };  // of a format, for a row of K weights
template <class F> inline Facts facts_as(int K) { return {F::kRows, F::kPer, F::row_bytes(K), F::kTable / 4}; }
inline Facts facts_of(Format f, int K) {  // with Config::rows = 2
    switch (f.id) {
        case static_cast<std::uint8_t>(iqd::Format::kIQ1_S): return facts_as<Codes<dec::IQ1_S, 1>>(K);
        case static_cast<std::uint8_t>(iqd::Format::kIQ1_M): return facts_as<Codes<dec::IQ1_M, 1>>(K);
        case static_cast<std::uint8_t>(iqd::Format::kIQ2_XXS): return facts_as<Codes<dec::IQ2_XXS, 1>>(K);
        case static_cast<std::uint8_t>(iqd::Format::kIQ2_XS): return facts_as<Codes<dec::IQ2_XS, 1>>(K);
        case static_cast<std::uint8_t>(iqd::Format::kIQ2_S): return facts_as<Codes<dec::IQ2_S, 1>>(K);
        case static_cast<std::uint8_t>(iqd::Format::kIQ3_XXS): return facts_as<Codes<dec::IQ3_XXS, 1>>(K);
        case static_cast<std::uint8_t>(iqd::Format::kIQ3_S): return facts_as<Codes<dec::IQ3_S, 1>>(K);
        case static_cast<std::uint8_t>(iqd::Format::kIQ4_XS): return facts_as<Codes<dec::IQ4_XS, 1>>(K);
        case static_cast<std::uint8_t>(Dense::kQ8_0): return facts_as<Q8_0<1>>(K);
        case static_cast<std::uint8_t>(Dense::kBF16): return facts_as<Bf16<1>>(K);
        case static_cast<std::uint8_t>(Dense::kF32): return facts_as<F32<1>>(K);
        default: return {};
    }
}
// Shares `warps` warps out among the parts: per[i] tasks for each warp of part i, so that the longest work of a warp is as short as possible. cost[i]: time of a
// task of part i in any unit. Returns the number of warps with work.
inline int share_out(const int* tasks, const int* cost, int parts, int warps, int* per) {
    int budget = 0;
    for (int i = 0; i < parts; ++i) budget = budget > cost[i] ? budget : cost[i];  // at least one task each
    for (;; budget += budget / 64 + 1) {
        int need = 0;
        for (int i = 0; i < parts; ++i) {
            const int take = budget / cost[i];
            per[i] = take < tasks[i] ? take : tasks[i];
            need += (tasks[i] + per[i] - 1) / per[i];
        }
        if (need <= warps) return need;
    }
}

}  // namespace detail

template <class Act> using KernelFn = void (*)(detail::Args<Act>);
template <class Act, int M = 1>
inline KernelFn<Act> kernel_for(bool lists, int rows) {
    if (rows == 4) return lists ? detail::joint_rows<Act, true, 2, M> : detail::joint_rows<Act, false, 2, M>;
    return lists ? detail::joint_rows<Act, true, 1, M> : detail::joint_rows<Act, false, 1, M>;
}

template <int M = 1, class Act>
inline cudaError_t launch(const Part<Act>* part, int parts, const Config& c, cudaStream_t stream, bool pdl) {
    static_assert(M == 1 || (M >= 2 && M <= 4 && !std::is_same<Act, ActF32>::value), "1 to 4 rows; with FP32 activations only one");
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    if (parts < 1 || parts > kMaxParts || (c.rows != 2 && c.rows != 4) || c.warps < 1 || c.warps > (c.rows == 2 ? 16 : 8) || c.ctas < 1 || c.dense_cost < 1 || parts > c.ctas * c.warps) return cudaErrorInvalidValue;
    detail::Args<Act> a{};
    a.parts = parts;
    int words = 0, tasks[kMaxParts], cost[kMaxParts], per[kMaxParts];
    bool lists = false;
    for (int i = 0; i < parts; ++i) {
        const Part<Act>& p = part[i];
        const detail::Facts f = detail::facts_of(p.fmt, p.K);
        const bool list = p.ptr != nullptr, floats = p.fmt.id == Format(Dense::kBF16).id || p.fmt.id == Format(Dense::kF32).id;
        if (f.rows == 0 || p.N < 1 || p.K < 256 || p.K % 256 != 0 || !p.y || (floats ? bad(p.xf) : bad(iqd::detail::x_pointer(p.x))) || (f.table > 0 && bad(p.book.table)) ||
            (list ? p.weights != nullptr || floats || p.entries < 1 || p.entries > 256 || p.tokens != M || p.entries % M != 0 : bad(p.weights) || p.entries != 1 || p.sum || !p.shared_x)) {
            return cudaErrorInvalidValue;
        }
        lists = lists || list;
        detail::Mat<Act>& m = a.m[i];
        m.weights = p.weights;
        m.ptr = p.ptr;
        m.ids = p.ids;
        m.gate = p.gate;
        m.xf = p.xf;
        m.x = p.x;
        m.y = p.y;
        for (int k = 0; k < 4; ++k) m.level[k] = p.book.level[k];
        m.unit = p.book.unit;
        m.N = p.N;
        m.K = p.K;
        m.row_bytes = f.row_bytes;
        const int units = p.K / f.per;  // a multiple of 8, because K is one of 256
        m.lanes_log2 = units % 32 == 0 ? 5 : units % 16 == 0 ? 4 : 3;
        const int rows = m.rows = (f.rows * c.rows / 2) << (5 - m.lanes_log2);
        m.group_bytes = f.row_bytes * rows;
        m.groups = (p.N + rows - 1) / rows;
        m.entries = p.entries;
        m.inv_groups = detail::divider(m.groups);
        m.each = p.entries / (list ? M : 1);
        m.inv_each = detail::divider(m.each);
        m.fmt = p.fmt.id;
        m.shared_x = p.shared_x;
        m.sum = p.sum;
        tasks[i] = m.tasks = m.groups * p.entries;
        if (p.sum) {
            if (!p.work.p || (reinterpret_cast<std::uintptr_t>(p.work.p) & 31u) != 0 || p.work.bytes < work_bytes(p.N, p.entries) || kSumRows % rows != 0 || M * ((p.N + kSumRows - 1) / kSumRows) > kCounters) return cudaErrorInvalidValue;
            m.total = p.y;
            while ((rows << m.slice_log2) < kSumRows) ++m.slice_log2;
            m.done = static_cast<int*>(p.work.p);
            m.y = reinterpret_cast<float*>(m.done + 8 * kCounters);
        }
        cost[i] = (units >> m.lanes_log2) * (f.per == 32 ? 100 : c.dense_cost) * (list ? 100 : 100 + c.row_cost * (M - 1)) / 100;
        if (f.table == 0) continue;
        int k = 0;
        while (k < a.tables && a.table[k] != p.book.table) ++k;
        if (k == a.tables) {
            if (k == kMaxTables) return cudaErrorInvalidValue;  // too many different codebooks
            a.table[k] = p.book.table;
            words += f.table;
            a.table_end[k] = words;
            ++a.tables;
        }
        m.table = a.table_end[k] - f.table;
    }
    if (a.tables == 0) a.tables = 1;  // nothing to copy
    const int used = detail::share_out(tasks, cost, parts, c.ctas * c.warps, per);
    for (int i = 0, first = 0; i < parts; ++i) {
        a.m[i].per = per[i];
        a.m[i].first = first;
        first += (tasks[i] + per[i] - 1) / per[i];
    }
    const int grid = (used + c.warps - 1) / c.warps;
    a.trigger_first = c.early_trigger || !pdl;
    a.list_ready = c.list_ready || !pdl;
    const KernelFn<Act> kernel = kernel_for<Act, M>(lists, c.rows);
    return sm120_v3::launch(kernel, dim3(static_cast<unsigned>(grid)), dim3(static_cast<unsigned>(32 * c.warps + 32)), static_cast<std::size_t>(words > 4 ? words : 4) * 4, stream, pdl, a);
}

// ============================================================================
// Settings. A group is known by the shapes of its parts, in any order.
// ============================================================================
namespace detail {
struct Shape { int N, K, entries; bool sum, codes; };  // entries: of one token, 0 = no list. codes: a codebook format (NemoChonk: IQ2_XXS to IQ3_S, mixed)
struct Setting { std::uint8_t rows, warps, per_sm, dense_cost, row_cost; bool gain; };  // gain: faster than the best single launches
struct Known {
    Shape part[8];
    Setting big[4], small[4];  // RTX 5090 (170 SMs) and RTX 5070 (48 SMs), M = 1 to 4
};
// ActQ16. Gains measured in the complete NemoChonk step of Task 26d with synthetic weights: both graphs captured anew and swapped in every round, the decoder's memory put back,
// controls within 5 us of 0 (tasks/26a_side_by_side/decoder_gains). The two output groups were switched together, and so were the first three: for a single one of them "gain" can
// be wrong, see worth_it(). Task 30b's table of settings per card and step comes after this one and decides.
inline constexpr Known kKnown[] = {
    // q, k, v and gate of the linear attention, router, projection to the experts' space
    {{{3072, 3072, 0, false, true}, {9216, 3072, 0, false, true}, {4608, 3072, 0, false, true}, {1536, 3072, 0, false, true}, {512, 3072, 0, false, false}, {768, 3072, 0, false, false}},
     {{2, 14, 1, 80, 0, true}, {4, 7, 1, 80, 60, true}, {4, 7, 1, 80, 25, true}, {4, 7, 1, 80, 60, true}}, {{4, 5, 2, 80, 0, true}, {4, 8, 1, 80, 60, true}, {4, 8, 1, 80, 25, true}, {4, 8, 1, 80, 25, true}}},
    // the same without experts
    {{{3072, 3072, 0, false, true}, {9216, 3072, 0, false, true}, {4608, 3072, 0, false, true}, {1536, 3072, 0, false, true}},
     {{2, 14, 1, 80, 0, true}, {4, 7, 1, 80, 60, true}, {4, 7, 1, 80, 25, true}, {4, 7, 1, 80, 60, true}}, {{4, 5, 2, 80, 0, true}, {4, 8, 1, 80, 60, true}, {4, 8, 1, 80, 25, true}, {4, 8, 1, 80, 25, true}}},
    // sparse block: q, the matrix with k, v and the index keys, index weight, index q, router, projection
    {{{4096, 3072, 0, false, false}, {640, 3072, 0, false, false}, {4, 3072, 0, false, false}, {512, 3072, 0, false, false}, {512, 3072, 0, false, false}, {768, 3072, 0, false, false}},
     {{2, 12, 2, 80, 0, true}, {2, 12, 2, 80, 25, true}, {2, 12, 2, 80, 60, true}, {2, 12, 2, 80, 25, true}}, {{4, 5, 2, 80, 0, true}, {2, 8, 2, 80, 25, true}, {2, 10, 2, 80, 60, true}, {4, 8, 1, 80, 25, true}}},
    // output matrix, experts w1
    {{{3072, 1536, 0, false, true}, {4096, 768, 10, false, true}},
     {{4, 5, 2, 80, 0, true}, {4, 7, 1, 80, 60, true}, {4, 5, 2, 80, 25, true}, {4, 5, 2, 80, 25, false}}, {{4, 4, 4, 80, 0, true}, {4, 5, 2, 80, 60, false}, {4, 5, 2, 80, 60, false}, {4, 5, 2, 80, 60, false}}},
    // the same in a sparse block
    {{{3072, 4096, 0, false, false}, {4096, 768, 10, false, true}},
     {{2, 14, 1, 80, 0, true}, {4, 7, 1, 80, 60, true}, {4, 5, 2, 80, 25, true}, {4, 5, 2, 80, 25, false}}, {{4, 5, 2, 80, 0, true}, {4, 5, 2, 80, 60, false}, {4, 5, 2, 80, 60, false}, {4, 5, 2, 80, 60, false}}},
    // shared expert up, experts w2
    {{{4096, 3072, 0, false, true}, {768, 4096, 10, true, true}},
     {{4, 8, 1, 80, 0, true}, {4, 8, 1, 80, 60, true}, {4, 8, 1, 80, 25, false}, {4, 8, 1, 80, 25, false}}, {{4, 4, 4, 80, 0, false}, {4, 8, 1, 80, 60, false}, {4, 8, 1, 80, 60, false}, {4, 8, 1, 80, 60, false}}},
    // shared expert down, projection back
    {{{3072, 4096, 0, false, true}, {3072, 768, 0, false, false}},
     {{4, 7, 2, 80, 0, true}, {4, 4, 2, 80, 60, true}, {4, 7, 1, 80, 25, true}, {4, 7, 1, 80, 25, true}}, {{2, 10, 2, 80, 0, true}, {4, 5, 2, 80, 25, true}, {4, 5, 2, 80, 25, false}, {4, 5, 2, 80, 25, false}}},
};
template <class Act>
inline const Setting* known(const Card& card, const Part<Act>* part, int parts, int M) {  // nullptr: not measured
    if constexpr (std::is_same<Act, ActQ16>::value) {
        const bool big = card.sm_count == 170;
        if ((!big && card.sm_count != 48) || M < 1 || M > 4) return nullptr;
        for (const Known& k : kKnown) {
            int shapes = 0, found = 0;
            unsigned used = 0;
            while (shapes < 8 && k.part[shapes].N > 0) ++shapes;
            for (int i = 0; i < parts; ++i) {
                const Part<Act>& p = part[i];
                for (int j = 0; j < shapes; ++j) {
                    const Shape& s = k.part[j];
                    if ((used >> j & 1u) != 0 || s.N != p.N || s.K != p.K || s.entries * M != (p.ptr ? p.entries : 0) || s.sum != p.sum || s.codes != (p.fmt.id < Format(Dense::kQ8_0).id)) continue;
                    used |= 1u << j;
                    ++found;
                    break;
                }
            }
            if (found == parts && found == shapes) return &(big ? k.big : k.small)[M - 1];
        }
    }
    return nullptr;
}
}  // namespace detail

// The measured setting for the groups above (exact_shape = true). For every other group, card or type of activations a GUESS from the most similar group (exact_shape = false):
// Hy4.1's groups are up to 45% slower with it than with their own setting, and one warp more or less can cost 40%, because the rows then divide among the warps in
// another way. Tune such a group in the chain in which it will run: a setting that looked 5% better in a rebuilt single block lost 68 us per token in the whole step.
//
// GRID. The settings with 4 rows need so many registers (up to 168 per thread) that only one block of 7 or 8 warps fits on an SM at a time, and two of 4 or 5. The further blocks of
// {4, 7, 2} (rows, warps, blocks per SM) and {4, 4, 4} start when others end.
template <class Act>
inline Config default_config(const Card& card, const Part<Act>* part, int parts, int M = 1) {
    double bytes = 0;
    bool lists = false, sums = false, codes = false;
    for (int i = 0; i < parts; ++i) {
        bytes += static_cast<double>(detail::facts_of(part[i].fmt, part[i].K).row_bytes) * part[i].N * part[i].entries;
        lists = lists || part[i].ptr != nullptr;
        sums = sums || part[i].sum;
        codes = codes || part[i].fmt.id < Format(Dense::kQ8_0).id;
    }
    const int sms = card.sm_count > 0 ? card.sm_count : 1;
    const bool large = bytes >= 16.0e6, wide = sms >= 100;
    struct Guess { int rows, warps, per_sm; } g;
    if (M > 1) {
        if (wide) g = sums ? Guess{4, 8, 1} : large && !codes ? Guess{2, 12, 2} : Guess{4, 7, 1};
        else g = large ? (codes ? Guess{4, 8, 1} : Guess{2, 8, 2}) : sums ? Guess{4, 8, 1} : Guess{4, 5, 2};
    } else if (wide) {
        if (std::is_same<Act, ActF32>::value) g = {2, 14, 1};
        else if (sums) g = {4, 8, 1};
        else if (!large) g = lists ? Guess{4, 5, 2} : Guess{4, 7, 2};
        else if (!codes) g = {2, 12, 2};
        else g = std::is_same<Act, ActQ81>::value && !lists ? Guess{2, 10, 2} : Guess{2, 14, 1};
    } else {
        if (std::is_same<Act, ActF32>::value) g = {2, 8, 2};
        else if (large) g = std::is_same<Act, ActQ81>::value && !lists ? Guess{2, 12, 2} : Guess{4, 5, 2};
        else g = lists ? Guess{4, 4, 4} : Guess{2, 10, 2};
    }
    Config c;
    c.rows = g.rows;
    c.warps = g.warps;
    c.ctas = g.per_sm * sms;
    c.dense_cost = 80;
    c.row_cost = M == 2 ? 60 : 25;
    if (const detail::Setting* s = detail::known(card, part, parts, M)) {
        c.rows = s->rows;
        c.warps = s->warps;
        c.ctas = s->per_sm * sms;
        c.dense_cost = s->dense_cost;
        c.row_cost = s->row_cost;
        c.exact_shape = true;
    }
    return c;
}

// true: measured on this card and with this M inside the complete NemoChonk step, and faster there than single launches. false: measured without a gain, OR NOT MEASURED
// (default_config().exact_shape tells which): then single launches are the safe choice until somebody has measured the group.
// CAUTION: groups that share a switch in Task 26d's decoder were measured together, so for one group alone the flag can be wrong. Known cases: RTX 5070, inputs without experts
// with M = 3 and 4 and inputs of sparse blocks with M = 3 (true, but they lose), output + experts up in linear blocks with M = 3 (false, but it gains); RTX 5090, output +
// experts up in sparse blocks with M = 4 (false, but it gains). The table per group in the complete step is in HANDOFF_REPORT.md. The decoders of Tasks 26d and 26e do not ask
// this function.
template <class Act>
inline bool worth_it(const Card& card, const Part<Act>* part, int parts, int M = 1) {
    const detail::Setting* s = detail::known(card, part, parts, M);
    return s != nullptr && s->gain;
}
}  // namespace strata::cuda::sm120_v3::joint
