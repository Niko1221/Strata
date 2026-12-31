#pragma once
// iq1_sm120.cuh — IQ1_S and IQ1_M matrix times activation rows on Blackwell: one matrix or a list of experts, M = 1..8, ActQ81 or ActF32.
//
// USAGE
//   1. Once, at load time:  iq1::Book book;  iq1::register_book(grid, 0.125f, &book);      grid: 2048 x 8 values of -1, 0, +1. Both formats share it.
//   2. Per shape:           iq1::Config cfg = iq1::default_config(card, book, iq1::Format::kIQ1_M, M, N, K, experts, sum);
//   3. Per launch:          cudaError_t e = iq1::launch(gemv, cfg, stream, pdl);           gemv: GroupedGemv<ActQ81> or <ActF32>
//                           iq1::launch_as<iq1::Format::kIQ1_M>(...) compiles the kernels of one format only.
//
// CONTRACT
//   Weights   N rows of K / 256 blocks (IQ1_S 50 bytes, IQ1_M 56 bytes) without padding. The matrix starts at a multiple of 16 bytes, and memory is
//             readable up to the next multiple of 16 bytes after its end. launch() checks the address of `dense`, not those in an expert list.
//   PDL       The kernel reads x, gate, the expert list and every expert's weights after its wait. Only `dense` weights and the codebook are read
//             earlier, so the kernel in front must not write those two. The default trigger comes after wait and fence and is safe for every reader.
//   Results   A row's result does not depend on M, the configuration, the card or PDL, bit by bit.
//
// HOW IT WORKS
//   With 1 / shift = n (8), a weight is d * (2 s + 1) * shift * (n * g +- 1) with g in {-1, 0, 1}: the bracket is a signed byte. A table entry holds
//   eight PRMT selectors, so one look-up and two PRMTs give eight weights, and a XOR of the selectors switches to the palette with the other shift.
//   The row streams are those of iq_sm120.cuh: every warp takes its rows in turn and has its own ring of copies in shared memory, so the loads under way
//   cost no registers and no barrier holds a warp up.
#include "iq_sm120.cuh"

namespace strata::cuda::sm120_v3::iq1 {

enum class Format : std::uint8_t { kIQ1_S, kIQ1_M };
using iq::Trigger;
constexpr int kCodes = 2048;

struct Book {  // copy it freely; `table` is device memory owned by the handle that register_book() filled
    std::uint32_t* table = nullptr;
    std::uint32_t level[2] = {0, 0};  // the bytes for g = -1, 0, 1 with a positive and with a negative shift
    float unit = 0.125f;
};
inline cudaError_t register_book(const std::int8_t* grid, float shift, Book* out) {
    if (!grid || !out || !(shift > 0.0f)) return cudaErrorInvalidValue;
    const int n = static_cast<int>(1.0f / shift + 0.5f);
    if (n < 1 || n > 126 || static_cast<float>(n) * shift != 1.0f) return cudaErrorInvalidValue;
    Book b;
    b.unit = shift;
    for (int g = 0; g < 3; ++g) {
        b.level[0] |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(n * (g - 1) + 1)) << (8 * g);
        b.level[1] |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(n * (g - 1) - 1)) << (8 * g);
    }
    std::vector<std::uint32_t> t(kCodes, 0);
    for (int c = 0; c < kCodes; ++c) {
        for (int j = 0; j < 8; ++j) {
            const int g = grid[8 * c + j];
            if (g < -1 || g > 1) return cudaErrorInvalidValue;
            t[static_cast<std::size_t>(c)] |= static_cast<std::uint32_t>(g + 1) << (4 * j);
        }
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
inline cudaError_t release_book(Book* b) {
    const cudaError_t e = b->table ? cudaFree(b->table) : cudaSuccess;
    b->table = nullptr;
    return e;
}

namespace detail {
using iq::detail::add_lanes;
using iq::detail::at;
using iq::detail::column_of;
using iq::detail::Decoded;
using iq::detail::find_task;
using iq::detail::Head;
using iq::detail::head_of;
using iq::detail::Params;
using iq::detail::pick8;
using iq::detail::Task;

constexpr std::uint32_t kOther = 0x44444444u;  // moves all eight selectors to the second palette

// decode(): 32 weights, group q = 0..7 of the block at mem + blk. scale(): the block's d.
struct IQ1_S {
    static constexpr int kBytes = 50, kTable = 4 * kCodes;
    static constexpr bool kTwoScales = false;
    static __device__ __forceinline__ Decoded decode(const std::uint8_t* mem, int blk, int q, const std::uint32_t* level) {
        const std::uint32_t* tab = reinterpret_cast<const std::uint32_t*>(mem);
        const std::uint32_t code = iq::detail::Words(mem, blk).one(2 + 4 * q), h = at<std::uint16_t>(mem, blk + 34 + 2 * q);
        const std::uint32_t flip = h >> 15 ? kOther : 0u;
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) pick8(d.w + 2 * c, tab[(code >> (8 * c) & 255u) | (h >> (3 * c) & 7u) << 8] ^ flip, level);
        d.k0 = d.k1 = static_cast<int>(2 * (h >> 12 & 7u) + 1);
        return d;
    }
    static __device__ __forceinline__ float scale(const std::uint8_t* mem, int blk) { return __half2float(at<__half>(mem, blk)); }
};
struct IQ1_M {
    static constexpr int kBytes = 56, kTable = 4 * kCodes;
    static constexpr bool kTwoScales = true;
    static __device__ __forceinline__ Decoded decode(const std::uint8_t* mem, int blk, int q, const std::uint32_t* level) {
        const std::uint32_t* tab = reinterpret_cast<const std::uint32_t*>(mem);
        const std::uint32_t code = at<std::uint32_t>(mem, blk + 4 * q), n = at<std::uint16_t>(mem, blk + 32 + 2 * q);
        const std::uint32_t u = at<std::uint16_t>(mem, blk + 48 + 2 * (q >> 1)) >> (6 * (q & 1));
        Decoded d;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::uint32_t v = n >> (4 * c);
            pick8(d.w + 2 * c, tab[(code >> (8 * c) & 255u) | (v & 7u) << 8] ^ (v & 8u ? kOther : 0u), level);
        }
        d.k0 = static_cast<int>(2 * (u & 7u) + 1);
        d.k1 = static_cast<int>(2 * (u >> 3 & 7u) + 1);
        return d;
    }
    static __device__ __forceinline__ float scale(const std::uint8_t* mem, int blk) {  // spread over the top nibbles of the four scale words
        const std::uint32_t a = at<std::uint32_t>(mem, blk + 48), b = at<std::uint32_t>(mem, blk + 52);
        const std::uint32_t bits = (a >> 12 & 0xFu) | (a >> 24 & 0xF0u) | (b >> 4 & 0xF00u) | (b >> 16 & 0xF000u);
        return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
    }
};

// Activations are read where they are, through the L1.
template <class Act> struct Input;
template <> struct Input<ActQ81> : iq::detail::Input<ActQ81> {
    __device__ __forceinline__ explicit Input(const Params& p) {
        q = static_cast<const std::int8_t*>(p.x);
        meta = p.meta;
    }
    template <class F, int R>
    __device__ __forceinline__ void dots(float (&v)[R], const Decoded& d, int x_row, int M, int K, int k) const {
#pragma unroll
        for (int m = 0; m < R; ++m) {
            if (R == 1 || m < M) v[m] = dot<F>(d, x_row + m, K, k);
        }
    }
};
template <> struct Input<ActF32> {
    const float* x;
    __device__ __forceinline__ explicit Input(const Params& p) : x(static_cast<const float*>(p.x)) {}
    template <class F, int R>
    __device__ __forceinline__ void dots(float (&v)[R], Decoded d, int x_row, int M, int K, int k) const {
        constexpr float kOffset = kRoundBias + 128.0f;
        constexpr int kUnroll = R == 1 ? 8 : 1;  // a real loop for several rows, so that only the loads of one step are under way
        const float k0 = small_int_to_float(d.k0), k1 = small_int_to_float(d.k1);
#pragma unroll kUnroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t u = d.w[0] ^ 0x80808080u;  // the signed bytes plus 128; the words rotate, because registers cannot be indexed
#pragma unroll
            for (int j = 0; j < 7; ++j) d.w[j] = d.w[j + 1];
            float w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) w[j] = (__uint_as_float(__byte_perm(u, kRoundBiasBits, 0x7650u + static_cast<unsigned>(j))) - kOffset) * (i < 4 ? k0 : k1);
            constexpr int kStep = R == 8 ? 4 : R;  // rows at a time; the accumulators rotate, so a step always works on the first kStep
#pragma unroll 1
            for (int m0 = 0; m0 < R; m0 += kStep) {
#pragma unroll
                for (int m = 0; m < kStep; ++m) {
                    if (R > 1 && m0 + m >= M) continue;
                    const float4 a = *reinterpret_cast<const float4*>(x + static_cast<std::size_t>(x_row + m0 + m) * K + k + 4 * i);
                    v[m] = __fmaf_rn(w[3], a.w, __fmaf_rn(w[2], a.z, __fmaf_rn(w[1], a.y, __fmaf_rn(w[0], a.x, v[m]))));
                }
                if constexpr (kStep < R) {
#pragma unroll
                    for (int m = 0; m < kStep; ++m) {
                        const float t = v[m];
                        v[m] = v[m + kStep];
                        v[m + kStep] = t;
                    }
                }
            }
        }
    }
};

// The row streams of iq_sm120.cuh (iq_rows) for decoders with their own scale(). kWideRows = false: eight lanes own a row and walk along its blocks,
// four rows per warp. true: a warp owns one row and decodes four neighbouring blocks at once. __launch_bounds__(1024): at most 64 registers per thread.
template <class F, class Act, int R, bool kWideRows>
__global__ void __launch_bounds__(1024) iq1_rows(const Params p) {
    extern __shared__ __align__(16) std::uint8_t s_mem[];
    if (p.trigger == 1) pdl_trigger();
    iq::detail::copy_table<F>(s_mem, p.table);
    const int tid = threadIdx.x, threads = blockDim.x, lane = tid & 31, warp = tid >> 5, warps = threads >> 5, s = lane >> 3, q = lane & 7;
    const int nb = p.nb;

    Head* s_head = reinterpret_cast<Head*>(s_mem + p.off_list);
    int* s_slot = reinterpret_cast<int*>(s_head + 1);
    const std::uint8_t** s_ptr = reinterpret_cast<const std::uint8_t**>(s_slot + ((p.experts + 3) & ~3));
    constexpr bool kOwnHead = R == 1;  // only here are registers left for the task numbers
    const bool waited = iq::detail::prepare_tasks(p, s_head, s_slot, s_ptr, !kOwnHead);
    Head own{};
    if (kOwnHead) own = head_of(p, p.dense ? 1 : s_head->experts);
    const Head* head = kOwnHead ? &own : s_head;
    constexpr int across = kWideRows ? 4 : 1;
    const int slot_blocks = p.piece * across;
    auto more_steps = [&](int step) { return (kWideRows ? step : 4 * step) < head->count; };
    auto task_of = [&](int step) { return find_task(p, head, kWideRows ? step : 4 * step + s); };
    auto weights_of = [&](const Task& t) {
        const std::uint8_t* w = p.dense ? p.dense : s_ptr[t.e];
        return w + static_cast<std::size_t>(t.unit) * static_cast<std::size_t>(nb * F::kBytes);
    };

    const int ring = p.off_stage + warp * p.depth * p.ring_bytes, mine = kWideRows ? 0 : s * p.run_bytes;
    int f_step = warp, f_b = 0;
    auto fetch = [&](int slot) {
        if (more_steps(f_step)) {
            const Task t = task_of(f_step);
            if (t.live) {
                const std::uint8_t* from = weights_of(t) + f_b * F::kBytes;
                std::uint8_t* to = s_mem + ring + slot * p.ring_bytes + mine;
                const int skip = static_cast<int>(reinterpret_cast<std::uintptr_t>(from) & (iq::detail::kSector - 1)), bytes = skip + min(slot_blocks, nb - f_b) * F::kBytes;
                from -= skip;
#pragma unroll 1
                for (int o = 16 * (kWideRows ? lane : q); o < bytes; o += 128 * across) {
                    if (o + 16 > skip) iq::detail::copy16(to + o, from + o);
                }
            }
            f_b += slot_blocks;
            if (f_b >= nb) {
                f_b = 0;
                f_step += warps;
            }
        }
        iq::detail::copy_commit();
    };
#pragma unroll 1
    for (int i = 0; i < p.depth; ++i) fetch(i);
    if (!waited) iq::detail::wait_for_input(p);
    const Input<Act> in(p);
    iq::detail::copy_wait(p.depth);
    __syncthreads();  // the table is complete
    const std::uint32_t level[2] = {p.level[0], p.level[1]};
    float* s_rows = reinterpret_cast<float*>(s_mem + p.off_sums);  // sum: results per expert, row of this CTA and column

    const int column = column_of<R>(q);
    const bool writes = q < R && (!kWideRows || s == 0) && column < p.M;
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
            iq::detail::copy_wait(p.depth - 1);  // the slots behind this one may still be filling
            __syncwarp();
            int raw = ring + slot * p.ring_bytes + mine + ((start + b0 * F::kBytes) & (iq::detail::kSector - 1)) + (kWideRows ? s * F::kBytes : 0);
            const int end = min(b0 + slot_blocks, nb);
#pragma unroll 1
            for (int at0 = b0; at0 < end; at0 += across) {
                const int b = kWideRows ? at0 + s : at0;
                float v[R], scale = 0.0f;
#pragma unroll
                for (int m = 0; m < R; ++m) v[m] = 0.0f;
                if (t.live && (!kWideRows || b < nb)) {
                    const Decoded d = F::decode(s_mem, raw, q, level);
                    scale = __fmul_rn(F::scale(s_mem, raw), p.unit);
                    in.template dots<F, R>(v, d, x_row, p.M, p.K, 256 * b + 32 * q);
                }
                add_lanes<R>(v, q);
                const float sum = __fmul_rn(v[0], scale);
                acc = __fadd_rn(acc, sum);
                if (kWideRows) {  // the first eight lanes add the next three blocks as well, 0 where there is none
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
struct Config {
    Book book;
    Format format = Format::kIQ1_M;
    bool wide = false;       // one row per warp, four blocks at a time: for few rows per SM
    int warps = 8;           // per CTA, 1..32
    int ctas = 0;            // grid size: a multiple of the SM count spreads evenly
    int items = 4;           // blocks of a row that are copied together; wide: in units of four blocks
    int depth = 2;           // slots of copies per warp, 2..4
    Trigger trigger = Trigger::kAfterWait;
    bool list_ready = false;   // the expert list and all its weights are complete before the kernel in front of this one may start
    bool exact_shape = false;  // set by default_config(): these settings were measured for this shape
};
using KernelFn = void (*)(detail::Params);

template <Format F> using DecoderOf = std::conditional_t<F == Format::kIQ1_S, detail::IQ1_S, detail::IQ1_M>;
constexpr int block_bytes(Format f) { return f == Format::kIQ1_S ? 50 : 56; }

template <Format F, class Act>
inline KernelFn kernel_as(bool wide, int M) {
    using D = DecoderOf<F>;
    if (wide) return M == 1 ? detail::iq1_rows<D, Act, 1, true> : M <= 4 ? detail::iq1_rows<D, Act, 4, true> : detail::iq1_rows<D, Act, 8, true>;
    return M == 1 ? detail::iq1_rows<D, Act, 1, false> : M <= 4 ? detail::iq1_rows<D, Act, 4, false> : detail::iq1_rows<D, Act, 8, false>;
}
template <class Act> inline KernelFn kernel_for(Format f, bool wide, int M) { return f == Format::kIQ1_S ? kernel_as<Format::kIQ1_S, Act>(wide, M) : kernel_as<Format::kIQ1_M, Act>(wide, M); }

namespace detail {
struct Plan {
    Params p;
    int grid, threads;
    std::size_t smem;
};
inline void set_x(Params& p, const ActQ81& x) { p.x = x.q; p.meta = x.meta; }
inline void set_x(Params& p, const ActF32& x) { p.x = x.x; }

// Uses fewer slots, then fewer blocks in each, then more CTAs, until a CTA's shared memory fits.
template <class Act>
inline cudaError_t make_plan(const GroupedGemv<Act>& g, const Config& c, Plan* out) {
    using iq::detail::align16;
    using iq::detail::ceil_div;
    const int E = g.dense ? 1 : g.experts.count;
    if (g.M < 1 || g.M > 8 || g.N < 1 || g.K < 256 || g.K % 256 != 0 || E < 1 || c.warps < 1 || c.warps > 32 || c.ctas < 1 || c.items < 1) return cudaErrorInvalidValue;
    if ((!g.dense && !g.experts.ptr) || reinterpret_cast<std::uintptr_t>(g.dense) % 16 != 0 || !g.y || !c.book.table || static_cast<long long>(g.N) * E >= 1ll << 30) return cudaErrorInvalidValue;
    Params p{};
    p.ptr = g.experts.ptr;
    p.ids = g.experts.ids;
    p.dense = g.dense;
    set_x(p, g.x);
    if (!p.x || reinterpret_cast<std::uintptr_t>(p.x) % 16 != 0) return cudaErrorInvalidValue;
    p.gate = g.sum ? g.gate : nullptr;
    p.y = g.y;
    p.table = c.book.table;
    p.level[0] = c.book.level[0];
    p.level[1] = c.book.level[1];
    p.unit = c.book.unit;
    p.M = p.slot_rows = g.M;
    p.N = g.N;
    p.K = g.K;
    p.nb = g.K / 256;
    p.experts = E;
    p.shared_x = g.shared_x;
    p.sum = g.sum;
    p.list_ready = c.list_ready;
    p.trigger = static_cast<std::uint8_t>(c.trigger);
    const int tasks = g.N * (g.sum ? 1 : E), R = iq::detail::columns_for(g.M);
    for (int ctas = min(c.ctas, tasks);; ctas = min(2 * ctas, tasks)) {
        p.lo = g.N / ctas;  // used by the sum only
        p.rem = g.N % ctas;
        p.inv_ctas = iq::detail::divider(ctas);
        p.inv_n = iq::detail::divider(g.N);
        p.inv_rows[0] = iq::detail::divider(max(p.lo, 1));
        p.inv_rows[1] = iq::detail::divider(p.lo + 1);
        p.off_list = 4 * kCodes;
        p.off_sums = p.off_list + align16(16 + (g.dense ? 0 : 4 * ((E + 3) & ~3) + 8 * E));
        const long long after = p.off_sums + (g.sum ? 4ll * E * (p.lo + 1) * R + 15 : 0ll), limit = iq::detail::max_smem();
        p.piece = max(1, min(c.wide ? ceil_div(p.nb, 4) : p.nb, c.items));
        p.depth = max(2, min(4, c.depth));
        while (after < limit) {
            p.off_stage = align16(static_cast<int>(after));
            const int bytes = p.piece * block_bytes(c.format);
            p.run_bytes = align16(bytes + iq::detail::kSector - 1);
            p.ring_bytes = c.wide ? align16(4 * bytes + iq::detail::kSector - 1) : 4 * p.run_bytes;
            const long long need = p.off_stage + static_cast<long long>(c.warps) * p.depth * p.ring_bytes;
            if (need <= limit) {
                *out = {p, ctas, 32 * c.warps, static_cast<std::size_t>(need)};
                return cudaSuccess;
            }
            if (p.depth > 2) --p.depth;
            else if (p.piece > 1) --p.piece;
            else break;
        }
        if (ctas == tasks) return cudaErrorInvalidValue;
    }
}
template <class Act>
inline cudaError_t launch_with(KernelFn kernel, const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    Plan plan;
    const cudaError_t e = make_plan(g, c, &plan);
    if (e != cudaSuccess) return e;
    if (!pdl && c.trigger == Trigger::kAfterWait) plan.p.trigger = static_cast<std::uint8_t>(Trigger::kStart);  // everything in front has completed
    return sm120_v3::launch(kernel, dim3(static_cast<unsigned>(plan.grid)), dim3(static_cast<unsigned>(plan.threads)), plan.smem, stream, pdl, plan.p);
}
}  // namespace detail

template <class Act>
inline cudaError_t launch(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    return detail::launch_with(kernel_for<Act>(c.format, c.wide, g.M), g, c, stream, pdl);
}
template <Format F, class Act>
inline cudaError_t launch_as(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    if (c.format != F) return cudaErrorInvalidValue;
    return detail::launch_with(kernel_as<F, Act>(c.wide, g.M), g, c, stream, pdl);
}

// First rule, to be replaced by measured settings.
inline Config default_config(const Card& card, const Book& book, Format format, int M, int N, int K, int experts = 1, bool sum = false) {
    Config c;
    c.book = book;
    c.format = format;
    const int sms = card.sm_count > 0 ? card.sm_count : 1;
    const long long rows = static_cast<long long>(N) * experts;  // of all experts, also for a sum
    c.wide = (K >= 2048 && rows < 64ll * sms) || (K >= 4096 && sum);
    c.warps = 16;
    c.ctas = 2 * sms;
    c.items = c.wide && K < 4096 ? 1 : 2;
    (void)M;
    return c;
}

}  // namespace strata::cuda::sm120_v3::iq1
