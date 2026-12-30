#pragma once
// q5k_sm120.cuh — Q5_K matrix times activation rows on Blackwell: dense or a list of experts, M = 1, 4, 8, ActQ81, ActQ16 or ActF32.
// The same for Q4_K with ActQ16, which q4_sm120.cuh does not take: launch_q4k().
//
//   using namespace strata::cuda::sm120_v3;
//   Card card; query_card(&card);
//   GroupedGemv<ActQ81> g{};  g.dense = weights;  g.x = {q8, meta};  g.y = y;  g.M = 1;  g.N = 12288;  g.K = 2048;
//   cudaError_t e = q5k::launch(g, q5k::default_config(card, 1, 12288, 2048), stream, /*pdl=*/true);
//   Q4_K:           q5k::launch_q4k(g, q5k::default_config(card, 1, 12288, 2048), stream, true);          g: GroupedGemv<ActQ16>
//
// Weights: 176-byte blocks of 256 weights (half d, half dmin, 12 bytes of 6-bit scales and minima as in Q4_K, 32 bytes with the fifth bits, 128 bytes
// of nibbles as in Q4_K); Q4_K: 144 bytes, the same without the fifth bits. K is a multiple of 256, so a row starts on a 16-byte boundary; weights, activations and meta must be 16-byte aligned.
//
// Expert lists, empty slots, sums and gates: as described for GroupedGemv in sm120_common.cuh, at most 32 slots.
//
// PDL: dense weights are read before the wait, so no kernel of the chain may write them. ids, ptr, gate and activations are read, and y is written,
// after it. Linked launches trigger after wait and fence, which is safe for every reader that sm120_common.cuh allows.
// early_trigger (off by default) triggers before the own wait. It is allowed only if every later kernel executes its own wait before it reads
// anything that the chain has written since the last checkpoint. A checkpoint is a kernel that triggers after its own wait: when the next kernel starts,
// everything in front of the checkpoint is complete. Behind an early trigger that is not so, not even for kernels further back than the one in front.
// Constant data (weights, codebooks) may always be read before the wait.
#include "q4_sm120.cuh"

namespace strata::cuda::sm120_v3::q5k {

using q4::fold;
using q4::fold_first;
using q4::from_lane;
using q4::half_bits;
using q4::Set;
using q4::small_div;

enum class Format : std::uint8_t { kQ5_K, kQ4_K };
constexpr int kMaxListed = 32;    // slots of a list: every lane of a warp holds one pointer
constexpr int kMaxHeld = 64;      // results that a warp keeps in shared memory if warps share a row

// Lane b & 7 of eight works on 32 weights: 16 consecutive columns of sub-block 2 p (low nibbles) and the same 16 of sub-block 2 p + 1 (high nibbles).
// Byte j of its nibble vector and byte j of its vector of fifth bits belong to the same column, so a rotation brings both together.
__device__ __forceinline__ int first_column(int b) { return 256 * (b >> 3) + 32 * (b & 6) + 16 * (b & 1); }

struct Scales {
    float scale_a, scale_b, off_a, off_b;
};
__device__ __forceinline__ Scales decode_scales(const uint4& h, int b, bool live) {
    const int shift = 8 * (b & 2);  // sub-blocks 2 p and 2 p + 1: two 6-bit fields at a time in bytes 0 and 1
    const std::uint32_t s = h.y >> shift, m = h.z >> shift, low = h.w >> shift;
    const bool upper = b & 4;
    const std::uint32_t scale = upper ? (low & 0x0F0Fu) | (s >> 2 & 0x3030u) : s & 0x3F3Fu;
    const std::uint32_t min = upper ? (low >> 4 & 0x0F0Fu) | (m >> 2 & 0x3030u) : m & 0x3F3Fu;
    const float d = live ? half_bits(h.x & 0xFFFFu) : 0.0f, dmin = live ? half_bits(h.x >> 16) : 0.0f;
    return {d * small_int_to_float(static_cast<int>(scale & 0xFFu)), d * small_int_to_float(static_cast<int>(scale >> 8 & 0xFFu)),
            dmin * small_int_to_float(static_cast<int>(min & 0xFFu)), dmin * small_int_to_float(static_cast<int>(min >> 8 & 0xFFu))};
}
// Four 5-bit weights. f rotated left by `turn` has the wanted bit of every byte at position 4.
__device__ __forceinline__ std::uint32_t merge5(std::uint32_t nibbles, std::uint32_t f, int turn) {
    return (nibbles & 0x0F0F0F0Fu) | (__funnelshift_l(f, f, turn) & 0x10101010u);
}
__device__ __forceinline__ std::uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// load(): what a lane needs of its unit b. low(), high(): weights 4 j .. 4 j + 3 of half A and of half B.
struct Q5K {
    static constexpr int kBlockBytes = 176;  // 11 vectors of 16 bytes for 256 weights
    struct Raw { uint4 h, f, q; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* row, int b) {
        const std::uint8_t* block = row + kBlockBytes * (b >> 3);
        return {load_stream16(block), load_stream16(block + 16 + 16 * (b & 1)), load_stream16(block + 48 + 16 * (b & 7))};
    }
    static __device__ __forceinline__ std::uint32_t low(const Raw& r, int j, int b) { return merge5(word(r.q, j), word(r.f, j), 4 - (b & 6)); }  // rotations are taken modulo 32
    static __device__ __forceinline__ std::uint32_t high(const Raw& r, int j, int b) { return merge5(word(r.q, j) >> 4, word(r.f, j), 3 - (b & 6)); }
};
struct Q4K {
    static constexpr int kBlockBytes = 144;
    struct Raw { uint4 h, q; };
    static __device__ __forceinline__ Raw load(const std::uint8_t* row, int b) {
        const std::uint8_t* block = row + kBlockBytes * (b >> 3);
        return {load_stream16(block), load_stream16(block + 16 + 16 * (b & 7))};
    }
    static __device__ __forceinline__ std::uint32_t low(const Raw& r, int j, int) { return word(r.q, j) & 0x0F0F0F0Fu; }
    static __device__ __forceinline__ std::uint32_t high(const Raw& r, int j, int) { return word(r.q, j) >> 4 & 0x0F0F0F0Fu; }
};

inline const void* x_pointer(const ActF32& x) { return x.x; }
inline const void* x_pointer(const ActQ81& x) { return reinterpret_cast<std::uintptr_t>(x.meta) & 15u ? nullptr : x.q; }
inline const void* x_pointer(const ActQ16& x) { return reinterpret_cast<std::uintptr_t>(x.meta) & 15u ? nullptr : x.q; }

template <class Act> struct RowsArgs {
    ExpertList experts;
    const std::uint8_t* weights;  // dense
    Act x;
    const float* gate;            // only for sums
    float* y;
    int N, K, units, chunks;
    int groups;                   // row groups that a warp works on one after the other
    int owners;                   // warps (with kSplit: teams of warps) per matrix
    int log2_split;
    bool shared_x, trigger_first;
};

// Whole rows. A warp owns R neighbouring rows from end to end or, with kSplit, one of 2^log2_split slices of them along K. It fetches kBatch chunks
// of 1024 weights per row at a time and always has the next batch on its way. Blocks are small and there are more of them than fit, so the SMs take new
// ones as they finish. The structure is that of q4_rows_kernel.
// kSmall: one activation row at a time, for the builds with at most 64 registers.
template <class F, class Act, int M, int R, int kBatch, bool kSplit, Set kSet, bool kSmall = false>
__device__ __forceinline__ void rows_body(const RowsArgs<Act>& a) {
    using Raw = typename F::Raw;
    constexpr bool kFloat = std::is_same<Act, ActF32>::value, kQ16 = std::is_same<Act, ActQ16>::value;
    constexpr int kOut = R * M;
    __shared__ float held[kSplit ? 8 : 1][kSplit ? kMaxHeld : 1];
    if (a.trigger_first) pdl_trigger();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int index = blockIdx.x * (blockDim.x >> 5) + warp;
    const int owner = kSplit ? index >> a.log2_split : index, slice = kSplit ? index & ((1 << a.log2_split) - 1) : 0;
    const int c_lo = kSplit ? a.chunks * slice >> a.log2_split : 0, c_hi = kSplit ? a.chunks * (slice + 1) >> a.log2_split : a.chunks;
    const std::size_t row_bytes = static_cast<std::size_t>((a.units >> 3) * F::kBlockBytes);
    int first_row = owner * a.groups * R, slot = 0;
    bool busy = first_row < a.N;
    const std::uint8_t *weights = a.weights, *mine = nullptr;
    std::uint32_t slots = 1;  // bit e: slot e has work

    const auto unit_of = [&](int c, bool& live) {  // lanes past the end of a row or slice read unit 0 again and count it with weight 0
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
                to[r][i] = F::load(row, b);
            }
        }
    };
    const auto store = [&](int o, float v) {  // result o of this warp's rows, counted from first_row
        const int row = first_row + o / M, m = o % M;
        if (row < a.N) a.y[static_cast<std::size_t>(kSet == Set::list ? slot * M + m : m) * a.N + row] = v;
    };

    Raw now[R][kBatch], ahead[R][kBatch];
    // On its way while the kernel in front finishes; but the warp that gives the trigger loads afterwards, because its fence would wait for the loads.
    const bool triggers = !a.trigger_first && warp == 0;
    if (kSet == Set::dense && busy && !triggers) stage(now, weights, first_row, c_lo);
    q4::wait_and_trigger(a.trigger_first, warp);
    if (kSet == Set::dense && busy && triggers) stage(now, weights, first_row, c_lo);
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
            const int x_row = kSet == Set::dense || a.shared_x ? 0 : slot * M;
#pragma unroll
            for (int i = 0; i < kBatch; ++i) {
                bool live;
                const int b = unit_of(c + i, live), xa = first_column(b);
                if constexpr (kFloat) {
                    Scales u[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) u[r] = decode_scales(now[r][i].h, b, live);
                    std::uint32_t words[R][8];  // four words of half A, four of half B
#pragma unroll
                    for (int r = 0; r < R; ++r) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            words[r][j] = F::low(now[r][i], j, b);
                            words[r][j + 4] = F::high(now[r][i], j, b);
                        }
                    }
                    constexpr int kStep = M == 8 ? 4 : M;   // activation rows at a time; the accumulators rotate
                    constexpr int kUnroll = M == 1 ? 8 : 1;  // a real loop for several rows, so that only the loads of one step are under way
#pragma unroll 1
                    for (int m0 = 0; m0 < M; m0 += kStep) {
                        const float* x0 = a.x.x + static_cast<std::size_t>(x_row + m0) * a.K + xa;
                        float gate[kStep];
#pragma unroll
                        for (int k = 0; k < kStep; ++k) gate[k] = kSet == Set::sum && a.gate ? a.gate[slot * M + m0 + k] : 1.0f;
#pragma unroll kUnroll
                        for (int j = 0; j < 8; ++j) {  // four weights of half A (j < 4) or B
                            float w[R][4];
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const std::uint32_t v = words[r][0];  // the words rotate, because registers cannot be indexed; after eight steps all is as before
#pragma unroll
                                for (int k = 0; k < 7; ++k) words[r][k] = words[r][k + 1];
                                words[r][7] = v;
#pragma unroll
                                for (int k = 0; k < 4; ++k) {
                                    const float q = __uint_as_float(__byte_perm(v, kRoundBiasBits, 0x7650u + static_cast<unsigned>(k))) - kRoundBias;
                                    w[r][k] = fmaf(q, j < 4 ? u[r].scale_a : u[r].scale_b, j < 4 ? -u[r].off_a : -u[r].off_b);
                                }
                            }
#pragma unroll
                            for (int k = 0; k < kStep; ++k) {
                                float4 x = *reinterpret_cast<const float4*>(x0 + static_cast<std::size_t>(k) * a.K + 4 * j + (j < 4 ? 0 : 16));
                                if (kSet == Set::sum) { x.x *= gate[k]; x.y *= gate[k]; x.z *= gate[k]; x.w *= gate[k]; }
#pragma unroll
                                for (int r = 0; r < R; ++r) acc[r * M + k] = fmaf(w[r][3], x.w, fmaf(w[r][2], x.z, fmaf(w[r][1], x.y, fmaf(w[r][0], x.x, acc[r * M + k]))));
                            }
                        }
                        q4::rotate<M, R, kStep>(acc);
                    }
                } else if constexpr (kQ16) {
                    Scales u[R];
                    std::uint32_t w[R][8];  // four words of half A, four of half B
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        u[r] = decode_scales(now[r][i].h, b, live);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            w[r][j] = F::low(now[r][i], j, b);
                            w[r][j + 4] = F::high(now[r][i], j, b);
                        }
                    }
                    const float first = b & 1 ? 0.0f : 1.0f;  // as below
                    constexpr int kStep = M == 1 || kSmall ? 1 : 2;  // activation rows whose values are held at a time; the accumulators rotate
#pragma unroll 1
                    for (int m0 = 0; m0 < M; m0 += kStep) {
#pragma unroll
                        for (int k = 0; k < kStep; ++k) {
                            const std::int16_t* q = a.x.q + static_cast<std::size_t>(x_row + m0 + k) * a.K + xa;
                            const uint4 x[4] = {*reinterpret_cast<const uint4*>(q), *reinterpret_cast<const uint4*>(q + 8), *reinterpret_cast<const uint4*>(q + 32), *reinterpret_cast<const uint4*>(q + 40)};
                            const uint4 t = *reinterpret_cast<const uint4*>(a.x.meta + static_cast<std::size_t>(x_row + m0 + k) * a.units + 8 * (b >> 3) + (b & 6));
                            const float gate = kSet == Set::sum && a.gate ? a.gate[slot * M + m0 + k] : 1.0f;
#pragma unroll
                            for (int r = 0; r < R; ++r) {
                                int s[2] = {0, 0};  // at most 16 * 31 * 32767 each: too much for small_int_to_float()
#pragma unroll
                                for (int j = 0; j < 8; ++j) s[j >> 2] = dp2a_hi_ss(word(x[j >> 1], 2 * (j & 1) + 1), w[r][j], dp2a_lo_ss(word(x[j >> 1], 2 * (j & 1)), w[r][j], s[j >> 2]));
                                const float fa = u[r].scale_a * static_cast<float>(s[0]) - first * u[r].off_a * small_int_to_float(static_cast<int>(t.y));
                                const float fb = u[r].scale_b * static_cast<float>(s[1]) - first * u[r].off_b * small_int_to_float(static_cast<int>(t.w));
                                acc[r * M + k] = fmaf(__uint_as_float(t.z) * gate, fb, fmaf(__uint_as_float(t.x) * gate, fa, acc[r * M + k]));
                            }
                        }
                        q4::rotate<M, R, kStep>(acc);
                    }
                } else if constexpr (kSmall) {
                    static_assert(R == 1 && kSet == Set::dense, "small builds: one row per warp, one matrix");
                    const Scales u = decode_scales(now[0][i].h, b, live);
                    std::uint32_t w[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w[j] = F::low(now[0][i], j, b);
                        w[j + 4] = F::high(now[0][i], j, b);
                    }
                    const float first = b & 1 ? 0.0f : 1.0f;  // as below
#pragma unroll 1
                    for (int m = 0; m < M; ++m) {
                        const char* q = reinterpret_cast<const char*>(a.x.q) + static_cast<std::size_t>(m) * a.K + xa;
                        const uint4 x[2] = {*reinterpret_cast<const uint4*>(q), *reinterpret_cast<const uint4*>(q + 32)};
                        const uint4 t = *reinterpret_cast<const uint4*>(a.x.meta + static_cast<std::size_t>(m) * a.units + 8 * (b >> 3) + (b & 6));
                        int s[2] = {0, 0};
#pragma unroll
                        for (int j = 0; j < 8; ++j) s[j >> 2] = dp4a_ss(w[j], word(x[j >> 2], j & 3), s[j >> 2]);
                        const float fa = u.scale_a * small_int_to_float(s[0]) - first * u.off_a * small_int_to_float(static_cast<int>(t.y));
                        const float fb = u.scale_b * small_int_to_float(s[1]) - first * u.off_b * small_int_to_float(static_cast<int>(t.w));
                        acc[0] = fmaf(__uint_as_float(t.z), fb, fmaf(__uint_as_float(t.x), fa, acc[0]));
                        q4::rotate<M, 1, 1>(acc);
                    }
                } else {
                    uint4 va[M], vb[M], meta[M];
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const char* q = reinterpret_cast<const char*>(a.x.q) + static_cast<std::size_t>(static_cast<std::uint32_t>((x_row + m) * a.K + xa));
                        va[m] = *reinterpret_cast<const uint4*>(q);
                        vb[m] = *reinterpret_cast<const uint4*>(q + 32);
                        meta[m] = *reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(a.x.meta) + static_cast<std::size_t>(8u * static_cast<std::uint32_t>((x_row + m) * a.units + 8 * (b >> 3) + (b & 6))));
                        if (kSet == Set::sum && a.gate) {
                            const float gate = a.gate[slot * M + m];
                            meta[m].x = __float_as_uint(__uint_as_float(meta[m].x) * gate);
                            meta[m].z = __float_as_uint(__uint_as_float(meta[m].z) * gate);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const Scales u = decode_scales(now[r][i].h, b, live);
                        int da[M], db[M];
#pragma unroll
                        for (int m = 0; m < M; ++m) da[m] = db[m] = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const std::uint32_t wa = F::low(now[r][i], j, b), wb = F::high(now[r][i], j, b);
#pragma unroll
                            for (int m = 0; m < M; ++m) {
                                da[m] = dp4a_ss(wa, word(va[m], j), da[m]);
                                db[m] = dp4a_ss(wb, word(vb[m], j), db[m]);
                            }
                        }
                        const float first = b & 1 ? 0.0f : 1.0f;  // a sum covers 32 activations, which two lanes share: only the first subtracts the offset
#pragma unroll
                        for (int m = 0; m < M; ++m) {
                            const float fa = u.scale_a * small_int_to_float(da[m]) - first * u.off_a * small_int_to_float(static_cast<int>(meta[m].y));
                            const float fb = u.scale_b * small_int_to_float(db[m]) - first * u.off_b * small_int_to_float(static_cast<int>(meta[m].w));
                            acc[r * M + m] = fmaf(__uint_as_float(meta[m].z), fb, fmaf(__uint_as_float(meta[m].x), fa, acc[r * M + m]));
                        }
                    }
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
        if (slice == 0 && busy) {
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

template <class F, class Act, int M, int R, int kBatch, bool kSplit, Set kSet>
__global__ __launch_bounds__(256) void q5k_rows_kernel(const RowsArgs<Act> a) { rows_body<F, Act, M, R, kBatch, kSplit, kSet>(a); }
// The same with an explicit limit, for variants that the compiler otherwise squeezes into 64 or 128 registers by spilling a few bytes.
template <class F, class Act, int M, int R, int kBatch, bool kSplit, Set kSet, int kRegs>
__global__ __maxnreg__(kRegs) void q5k_rows_kernel_regs(const RowsArgs<Act> a) { rows_body<F, Act, M, R, kBatch, kSplit, kSet>(a); }
// For cards with few SMs: twice as many warps fit.
template <class F, class Act, int M, bool kSplit>
__global__ __maxnreg__(64) void q5k_rows_kernel_small(const RowsArgs<Act> a) { rows_body<F, Act, M, 1, 1, kSplit, Set::dense, true>(a); }

// ============================================================================
// Host side
// ============================================================================
struct Config {
    int rows = 1;                // R: rows that a warp works on at the same time: 1, 2, 4
    int batch = 1;               // chunks of 1024 weights fetched together: 1, 2
    int groups = 1;              // row groups (of `rows` rows) per warp
    int split = 1;               // warps that share a row group: 1, 2, 4, 8, at most `warps`
    int warps = 4;               // per block: 1 to 8
    bool small = false;          // the build with at most 64 registers per thread: one matrix, integer x, rows = 1, batch = 1. Anything else is refused, never replaced by a larger build
    bool early_trigger = false;  // see the comment at the top
    bool exact_shape = false;    // set by default_config(): this M, N, K was measured on a card with this many SMs
};

template <class Act> using RowsFn = void (*)(RowsArgs<Act>);

constexpr bool has_variant(int M, int rows, int batch, Set set) {
    if (set != Set::dense) return rows == 2 && batch == 1;
    return M == 1 ? (rows <= 2 && (batch == 1 || batch == 2)) || (rows == 4 && batch == 1) : (rows == 1 || rows == 2) && batch == 1;
}
template <class F, class Act, int M, int R, int kBatch, bool kSplit, Set kSet>
inline RowsFn<Act> the_kernel() {
    constexpr bool kQ16 = std::is_same<Act, ActQ16>::value;
    constexpr int kRegs = kQ16 && M > 1 && R == 1 ? 80 : 0;
    if constexpr (kRegs > 0) return q5k_rows_kernel_regs<F, Act, M, R, kBatch, kSplit, kSet, kRegs>;
    else return q5k_rows_kernel<F, Act, M, R, kBatch, kSplit, kSet>;
}
template <class F, class Act, int M, int R, int kBatch>
inline RowsFn<Act> pick_set(Set set, bool split) {
    RowsFn<Act> f = nullptr;
    if constexpr (has_variant(M, R, kBatch, Set::dense)) {
        if (set == Set::dense) f = split ? the_kernel<F, Act, M, R, kBatch, true, Set::dense>() : the_kernel<F, Act, M, R, kBatch, false, Set::dense>();
    }
    if constexpr (has_variant(M, R, kBatch, Set::list)) {
        if (set == Set::list) f = split ? the_kernel<F, Act, M, R, kBatch, true, Set::list>() : the_kernel<F, Act, M, R, kBatch, false, Set::list>();
        if (set == Set::sum) f = split ? the_kernel<F, Act, M, R, kBatch, true, Set::sum>() : the_kernel<F, Act, M, R, kBatch, false, Set::sum>();
    }
    return f;
}
template <class Act, int M, Format kFormat = Format::kQ5_K>
inline RowsFn<Act> pick_kernel(const Config& c, Set set) {
    using F = std::conditional_t<kFormat == Format::kQ5_K, Q5K, Q4K>;
    const bool split = c.split > 1;
    if (c.small) {
        if constexpr (!std::is_same<Act, ActF32>::value) return set != Set::dense || c.rows != 1 || c.batch != 1 ? nullptr : split ? q5k_rows_kernel_small<F, Act, M, true> : q5k_rows_kernel_small<F, Act, M, false>;
        else return nullptr;
    }
    if (c.rows == 1) return c.batch == 1 ? pick_set<F, Act, M, 1, 1>(set, split) : c.batch == 2 ? pick_set<F, Act, M, 1, 2>(set, split) : nullptr;
    if (c.rows == 2) return c.batch == 1 ? pick_set<F, Act, M, 2, 1>(set, split) : c.batch == 2 ? pick_set<F, Act, M, 2, 2>(set, split) : nullptr;
    return c.rows == 4 && c.batch == 1 ? pick_set<F, Act, M, 4, 1>(set, split) : nullptr;
}

// Compiles the kernels of one M only. Returns cudaErrorInvalidValue, and launches nothing, for an unsupported shape, configuration or alignment.
template <int M, Format kFormat = Format::kQ5_K, class Act>
inline cudaError_t launch_m(const GroupedGemv<Act>& g, Config c, cudaStream_t stream, bool pdl) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    const bool dense = g.dense != nullptr;
    const int E = dense ? 1 : g.experts.count;
    if (g.M != M || g.N < 1 || g.K < 256 || g.K % 256 != 0 || E < 1 || E > kMaxListed || g.y == nullptr || bad(x_pointer(g.x)) ||
        (dense ? bad(g.dense) || g.sum : !g.experts.ptr || !g.experts.ids) || c.warps < 1 || c.warps > 8 || c.groups < 1 || c.split < 1 || c.warps % c.split != 0) {
        return cudaErrorInvalidValue;
    }
    if (!dense && (c.rows != 2 || c.batch != 1)) { c.rows = 2; c.batch = 1; }
    const RowsFn<Act> kernel = pick_kernel<Act, M, kFormat>(c, q4::set_of(dense, g.sum));
    if (kernel == nullptr) return cudaErrorInvalidValue;
    RowsArgs<Act> a{};
    a.experts = g.experts;
    a.weights = g.dense;
    a.x = g.x;
    a.gate = g.sum ? g.gate : nullptr;
    a.y = g.y;
    a.N = g.N;
    a.K = g.K;
    a.units = g.K / 32;
    a.chunks = (a.units + 31) / 32;
    a.groups = c.groups;
    a.shared_x = g.shared_x;
    a.trigger_first = c.early_trigger || !pdl;
    while ((1 << a.log2_split) < c.split) ++a.log2_split;
    if ((1 << a.log2_split) != c.split || c.split > a.chunks || (c.split > 1 && c.groups * c.rows * M > kMaxHeld)) return cudaErrorInvalidValue;
    a.owners = (g.N + c.rows * c.groups - 1) / (c.rows * c.groups);
    const long long warps = static_cast<long long>(a.owners) * (dense || g.sum ? 1 : E) * c.split;
    if (warps >= 1 << 22) return cudaErrorInvalidValue;  // small_div()
    return sm120_v3::launch(kernel, dim3(static_cast<unsigned>((warps + c.warps - 1) / c.warps)), dim3(static_cast<unsigned>(32 * c.warps)), 0, stream, pdl, a);
}
template <class Act>
inline cudaError_t launch(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    return g.M == 1 ? launch_m<1>(g, c, stream, pdl) : g.M == 4 ? launch_m<4>(g, c, stream, pdl) : g.M == 8 ? launch_m<8>(g, c, stream, pdl) : cudaErrorInvalidValue;
}

// A template, so that including this header compiles none of them. launch_m<M, Format::kQ4_K>() compiles one M only.
template <class Act>
inline cudaError_t launch_q4k(const GroupedGemv<Act>& g, const Config& c, cudaStream_t stream, bool pdl) {
    static_assert(std::is_same<Act, ActQ16>::value, "Q4_K with other activations: q4_sm120.cuh");
    constexpr Format kQ4 = Format::kQ4_K;
    return g.M == 1 ? launch_m<1, kQ4>(g, c, stream, pdl) : g.M == 4 ? launch_m<4, kQ4>(g, c, stream, pdl) : g.M == 8 ? launch_m<8, kQ4>(g, c, stream, pdl) : cudaErrorInvalidValue;
}

// Measured on an RTX 5090 (170 SMs) and an RTX 5070 (48 SMs), linked launches, safe trigger (test_bench.cu). exact_shape is true for these shapes on cards with these SM
// counts. Everything else gets the setting of the measured shape with the most similar number of weights, from the RTX 5090 for 100 SMs and more, else from the RTX 5070.
struct Measured {
    Format format;
    bool q16, big;  // ActQ16 or ActQ81 (also used for ActF32); RTX 5090 or RTX 5070
    int M, N, K;
    unsigned char rows, batch, groups, split, warps;
};
inline constexpr Measured kMeasured[] = {
    // ---- written by make_defaults.py: q5k ----
    {Format::kQ4_K, true, true, 1, 12288, 2048, 4, 1, 1, 1, 2},
    {Format::kQ4_K, true, true, 1, 2048, 4096, 2, 1, 1, 4, 4},
    {Format::kQ4_K, true, true, 4, 2048, 4096, 2, 1, 2, 4, 8},
    {Format::kQ4_K, true, false, 1, 12288, 2048, 4, 1, 4, 1, 8},
    {Format::kQ4_K, true, false, 1, 2048, 4096, 4, 1, 1, 2, 2},
    {Format::kQ5_K, true, true, 1, 248320, 2048, 2, 1, 1, 1, 4},
    {Format::kQ5_K, true, true, 1, 5120, 8192, 4, 1, 1, 2, 4},
    {Format::kQ5_K, true, true, 1, 12288, 2048, 2, 1, 4, 2, 8},
    {Format::kQ5_K, true, true, 1, 8192, 2048, 2, 1, 1, 1, 4},
    {Format::kQ5_K, true, true, 1, 2304, 5120, 4, 1, 1, 4, 4},
    {Format::kQ5_K, true, true, 1, 5120, 2304, 4, 1, 1, 2, 2},
    {Format::kQ5_K, true, true, 1, 2048, 4096, 4, 1, 1, 4, 8},
    {Format::kQ5_K, true, true, 4, 2048, 4096, 2, 1, 2, 4, 4},
    {Format::kQ5_K, true, false, 1, 248320, 2048, 1, 1, 1, 1, 8},
    {Format::kQ5_K, true, false, 1, 5120, 8192, 1, 1, 1, 4, 4},
    {Format::kQ5_K, true, false, 1, 12288, 2048, 1, 1, 1, 1, 4},
    {Format::kQ5_K, true, false, 1, 8192, 2048, 1, 1, 1, 1, 4},
    {Format::kQ5_K, true, false, 1, 2304, 5120, 2, 1, 2, 2, 8},
    {Format::kQ5_K, true, false, 1, 5120, 2304, 2, 1, 2, 1, 4},
    {Format::kQ5_K, true, false, 1, 2048, 4096, 2, 1, 2, 2, 8},
    {Format::kQ5_K, false, true, 1, 248320, 2048, 4, 1, 1, 1, 4},
    {Format::kQ5_K, false, true, 1, 5120, 8192, 2, 1, 2, 2, 8},
    {Format::kQ5_K, false, true, 1, 12288, 2048, 4, 1, 1, 1, 2},
    {Format::kQ5_K, false, true, 1, 8192, 2048, 4, 1, 1, 1, 8},
    {Format::kQ5_K, false, true, 1, 2304, 5120, 2, 1, 1, 2, 8},
    {Format::kQ5_K, false, true, 1, 5120, 2304, 2, 1, 2, 2, 8},
    {Format::kQ5_K, false, true, 1, 2048, 4096, 2, 1, 1, 2, 8},
    {Format::kQ5_K, false, true, 4, 12288, 2048, 2, 1, 1, 1, 2},
    {Format::kQ5_K, false, true, 4, 8192, 2048, 2, 1, 1, 1, 4},
    {Format::kQ5_K, false, true, 4, 2048, 4096, 2, 1, 1, 2, 8},
    {Format::kQ5_K, false, true, 8, 2048, 4096, 2, 1, 1, 1, 8},
    {Format::kQ5_K, false, false, 1, 248320, 2048, 1, 1, 1, 2, 2},
    {Format::kQ5_K, false, false, 1, 5120, 8192, 1, 1, 1, 4, 4},
    {Format::kQ5_K, false, false, 1, 12288, 2048, 1, 1, 1, 1, 2},
    {Format::kQ5_K, false, false, 1, 8192, 2048, 1, 1, 1, 1, 2},
    {Format::kQ5_K, false, false, 1, 2304, 5120, 2, 1, 1, 1, 4},
    {Format::kQ5_K, false, false, 1, 5120, 2304, 1, 1, 1, 2, 2},
    {Format::kQ5_K, false, false, 1, 2048, 4096, 1, 2, 2, 1, 8},
    {Format::kQ5_K, false, false, 4, 12288, 2048, 1, 1, 4, 1, 8},
    {Format::kQ5_K, false, false, 4, 8192, 2048, 1, 1, 2, 1, 4},
    {Format::kQ5_K, false, false, 4, 2048, 4096, 2, 1, 2, 1, 8},
    // ---- end: q5k ----
};
// The best setting with at most 64 registers per thread, measured on the RTX 5070 in the same run as the best larger one. wins: the larger one is less than 2% faster, and
// the setting in kMeasured needs more than 64; then default_config() returns this one on cards with fewer than 60 SMs.
struct Small {
    Format format;
    bool q16;
    int M, N, K;
    unsigned char rows, batch, groups, split, warps;
    bool small;
    bool wins;
};
inline constexpr Small kSmall[] = {
    // ---- written by make_defaults.py: q5k small ----
    {Format::kQ4_K, true, 1, 12288, 2048, 2, 1, 1, 1, 2, false, true},
    {Format::kQ4_K, true, 1, 2048, 4096, 2, 1, 1, 1, 8, false, false},
    {Format::kQ4_K, true, 4, 2048, 4096, 1, 1, 1, 1, 8, true, false},
    {Format::kQ4_K, true, 8, 2048, 4096, 1, 1, 2, 4, 8, true, false},
    {Format::kQ4_K, false, 4, 12288, 2048, 1, 1, 4, 1, 8, false, true},
    {Format::kQ4_K, false, 4, 2048, 4096, 1, 1, 4, 4, 8, true, false},
    {Format::kQ4_K, false, 8, 2048, 4096, 1, 1, 4, 4, 8, false, false},
    {Format::kQ5_K, true, 1, 248320, 2048, 1, 1, 1, 1, 8, false, false},
    {Format::kQ5_K, true, 1, 5120, 8192, 1, 1, 1, 4, 4, false, false},
    {Format::kQ5_K, true, 1, 12288, 2048, 1, 1, 1, 1, 4, false, false},
    {Format::kQ5_K, true, 1, 8192, 2048, 1, 1, 1, 1, 4, false, false},
    {Format::kQ5_K, true, 1, 2304, 5120, 1, 1, 1, 2, 8, false, false},
    {Format::kQ5_K, true, 1, 5120, 2304, 1, 1, 1, 1, 4, false, false},
    {Format::kQ5_K, true, 1, 2048, 4096, 1, 1, 1, 2, 4, false, false},
    {Format::kQ5_K, true, 4, 2048, 4096, 1, 1, 1, 1, 8, true, false},
    {Format::kQ5_K, true, 8, 2048, 4096, 1, 1, 1, 2, 4, true, false},
    {Format::kQ5_K, false, 1, 248320, 2048, 1, 1, 1, 2, 2, false, false},
    {Format::kQ5_K, false, 1, 5120, 8192, 1, 1, 1, 4, 4, false, false},
    {Format::kQ5_K, false, 1, 12288, 2048, 1, 1, 1, 1, 2, false, false},
    {Format::kQ5_K, false, 1, 8192, 2048, 1, 1, 1, 1, 2, false, false},
    {Format::kQ5_K, false, 1, 2304, 5120, 1, 1, 1, 2, 8, false, false},
    {Format::kQ5_K, false, 1, 5120, 2304, 1, 1, 1, 2, 2, false, false},
    {Format::kQ5_K, false, 1, 2048, 4096, 1, 1, 2, 4, 4, false, false},
    {Format::kQ5_K, false, 4, 12288, 2048, 1, 1, 4, 1, 8, false, false},
    {Format::kQ5_K, false, 4, 2048, 4096, 1, 1, 2, 1, 8, true, true},
    {Format::kQ5_K, false, 8, 2048, 4096, 1, 1, 2, 1, 8, false, false},
    // ---- end: q5k small ----
};
namespace detail {
inline const Small* small_entry(Format f, bool q16, int M, int N, int K) {
    const Small* best = nullptr;
    double off = 0.0;
    for (int pass = 0; pass < 2 && !best; ++pass) {
        for (const Small& m : kSmall) {
            if (pass == 0 && (m.format != f || m.q16 != q16 || m.M != M)) continue;
            const double a = static_cast<double>(m.N) * m.K, b = static_cast<double>(N) * K, d = (a > b ? a / b : b / a) + (m.K == K ? 0.0 : 0.25);
            if (!best || d < off) { best = &m; off = d; }
        }
    }
    return best;
}
}  // namespace detail
// At most 64 registers per thread, for any card; meant for cards with few SMs. One matrix, x in 16 bits or Q8_1, M = 1, 4, 8.
// small = false in the result: a build without the limit that needs at most 64 registers anyway was the fastest.
inline Config small_config(const Card& card, int M, int N, int K, bool q16, Format f = Format::kQ5_K) {
    const Small* s = detail::small_entry(f, q16, M, N, K);
    Config c;
    c.small = true;
    c.warps = 8;
    if (!s) return c;
    if (s->M == M) {  // an entry for another M helps with the split only: the builds differ
        c.rows = s->rows;
        c.batch = s->batch;
        c.small = s->small;
    }
    c.groups = s->groups;
    c.split = s->split <= (K + 1023) / 1024 ? s->split : 1;
    c.warps = s->warps;
    if (c.split > 1 && c.groups * c.rows * M > kMaxHeld) c.groups = 1;
    c.exact_shape = s->format == f && s->q16 == q16 && s->M == M && s->N == N && s->K == K && card.sm_count == 48;
    return c;
}
// exact_shape = false in what default_config() returns means: this shape was not measured, search a setting before you rely on it.
inline Config default_config(const Card& card, int M, int N, int K, int experts = 1, bool pdl = true, bool q16 = false, Format f = Format::kQ5_K) {
    (void)pdl;
    const int sms = card.sm_count > 0 ? card.sm_count : 1;
    const Small* few = detail::small_entry(f, q16, M, N, K);
    if (sms < 60 && experts == 1 && few && few->wins && few->format == f && few->q16 == q16 && few->M == M && few->N == N && few->K == K) return small_config(card, M, N, K, q16, f);
    const bool big = sms >= 100;
    const Measured* best = nullptr;
    double off = 0.0;
    for (int pass = 0; pass < 2 && !best; ++pass) {  // first this format, activation type and M, then any with this M
        for (const Measured& m : kMeasured) {
            if (m.big != big || m.M != M || (pass == 0 && (m.format != f || m.q16 != q16))) continue;
            const double a = static_cast<double>(m.N) * m.K, b = static_cast<double>(N) * K, d = (a > b ? a / b : b / a) + (m.K == K ? 0.0 : 0.25);
            if (!best || d < off) { best = &m; off = d; }
        }
    }
    Config c;
    if (best) {
        c.rows = best->rows;
        c.batch = best->batch;
        c.groups = best->groups;
        c.warps = best->warps;
        c.split = best->split <= (K + 1023) / 1024 ? best->split : 1;
        c.exact_shape = best->format == f && best->q16 == q16 && best->N == N && best->K == K && experts == 1 && (sms == 170 || sms == 48);
    }
    if (experts > 1) { c.rows = 2; c.batch = 1; }  // lists have this variant only
    if (c.split > 1 && c.groups * c.rows * M > kMaxHeld) c.groups = 1;
    return c;
}

}  // namespace strata::cuda::sm120_v3::q5k
