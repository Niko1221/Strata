#include "qwen4_gdn_mixer.hpp"
#include "../qwen4_bmg.hpp"
#include "strata/kprof.hpp"

#include <cstdlib>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

namespace strata::prefill::qwen4_gdn_mixer {
namespace {
using namespace sycl::ext::intel::esimd;
using Bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kChunk = 16;
constexpr int kHeadSize = 128;
constexpr int kKeyHeads = 16;
constexpr int kValueHeads = 32;
constexpr int kValueWidth = kValueHeads * kHeadSize;
constexpr int kQkvWidth = 2 * kKeyHeads * kHeadSize + kValueWidth;
constexpr int kValuesPerThread = 4;
constexpr int kValueWorkers = kHeadSize / kValuesPerThread;
constexpr int kValueTile = kValuesPerThread * kChunk;
constexpr int kStateTiles = kHeadSize / kChunk;
constexpr int kWorkItems = 64;
static_assert(kValueWorkers == 32 && kWorkItems == 64);

constexpr uint32_t kFloatRow = kChunk * sizeof(float);
constexpr uint32_t kFloatMatrix = kHeadSize * kFloatRow;
constexpr uint32_t kSquare = kChunk * kFloatRow;
constexpr uint32_t kPackedTile = kSquare;
constexpr uint32_t kPackedMatrix = kStateTiles * kPackedTile;
constexpr uint32_t kQ = 0;
constexpr uint32_t kK = kQ + kFloatMatrix;
constexpr uint32_t kV = kK + kFloatMatrix;
constexpr uint32_t kQSquares = kV + kFloatMatrix;
constexpr uint32_t kKSquares = kQSquares + kSquare;
constexpr uint32_t kQNorm = kKSquares + kSquare;
constexpr uint32_t kKNorm = kQNorm + kFloatRow;
constexpr uint32_t kLogDecay = kKNorm + kFloatRow;
constexpr uint32_t kBeta = kLogDecay + kFloatRow;
constexpr uint32_t kTriangle = kBeta + kFloatRow;
constexpr uint32_t kProjectionK = kTriangle + kSquare;
constexpr uint32_t kProjectionQ = kProjectionK + kPackedMatrix;
constexpr uint32_t kUpdateK = kProjectionQ + kPackedMatrix;
constexpr uint32_t kPackedAttention = kUpdateK + kPackedMatrix;
constexpr uint32_t kResult = kPackedAttention + kPackedTile;
constexpr uint32_t kLocalBytes = kResult + kFloatMatrix;
static_assert(kLocalBytes <= 64 * 1024);

template<int N>
ESIMD_INLINE simd<uint16_t, N> bf16_bits(simd<float, N> x) {
    auto v = convert<Bf16>(x);
    return v.template bit_cast_view<uint16_t>();
}

template<int N>
ESIMD_INLINE void split(simd<float, N> x, simd<uint16_t, N>& hi, simd<uint16_t, N>& lo) {
    hi = bf16_bits(x);
    const simd<Bf16, N> rounded = hi.template bit_cast_view<Bf16>();
    lo = bf16_bits(simd<float, N>(x - convert<float>(rounded)));
}

ESIMD_INLINE void pack_rhs(simd<float, 256> matrix, uint32_t offset) {
    simd<uint16_t, 256> hi, lo;
    split(matrix, hi, lo);
    simd<uint16_t, 256> interleaved_hi, interleaved_lo;
#pragma unroll
    for (int row = 0; row < kChunk; ++row) {
        const int base = (row / 2) * (2 * kChunk) + row % 2;
        interleaved_hi.template select<16, 2>(base) = hi.template select<16, 1>(row * kChunk);
        interleaved_lo.template select<16, 2>(base) = lo.template select<16, 1>(row * kChunk);
    }
    slm_block_store<uint16_t, 256>(offset, interleaved_hi);
    slm_block_store<uint16_t, 256>(offset + kSquare / 2, interleaved_lo);
}

ESIMD_INLINE simd<float, kValueTile> product(simd<float, kValueTile> acc, simd<uint16_t, kValueTile> hi,
                                      simd<uint16_t, kValueTile> lo, uint32_t offset) {
    simd<uint16_t, 256> bits_hi = slm_block_load<uint16_t, 256>(offset);
    simd<uint16_t, 256> bits_lo = slm_block_load<uint16_t, 256>(offset + kSquare / 2);
    const simd<Bf16, 256> b_hi = bits_hi.template bit_cast_view<Bf16>();
    const simd<Bf16, 256> b_lo = bits_lo.template bit_cast_view<Bf16>();
    const simd<Bf16, kValueTile> a_hi = hi.template bit_cast_view<Bf16>();
    const simd<Bf16, kValueTile> a_lo = lo.template bit_cast_view<Bf16>();
    acc = xmx::dpas<8, kValuesPerThread, float, float, Bf16, Bf16>(acc, b_hi, a_hi);
    acc = xmx::dpas<8, kValuesPerThread, float, float, Bf16, Bf16>(acc, b_lo, a_hi);
    return xmx::dpas<8, kValuesPerThread, float, float, Bf16, Bf16>(acc, b_hi, a_lo);
}

// Each worker always sees the same eight channels. Keep their filter
// coefficients and three previous input values across consecutive blocks.
struct Taps {
    simd<float, 32> past = 0, weights = 0;
};

ESIMD_INLINE void convolution(const Inputs& p, int first, int active, int worker, int head, Taps& filter) {
    const int kind = worker / 16;
    const int group = worker % 16;
    const int key_head = head % kKeyHeads;
    const int first_channel = kind == 0 ? key_head * kHeadSize :
        kind == 1 ? (kKeyHeads + key_head) * kHeadSize :
        2 * kKeyHeads * kHeadSize + head * kHeadSize;
    const uint32_t dst = kind == 0 ? kQ : kind == 1 ? kK : kV;
    const simd<uint32_t, 16> lane(0, 1);
    const int index = first_channel + group * 8;
    if (first == 0) filter.weights = block_load<float, 32>(p.conv + index * 4);
    const sycl::ext::oneapi::experimental::properties hints{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    prefetch_2d<float, 8, kChunk, 1>(p.qkv, kQkvWidth * 4 - 1, p.tokens - 1, kQkvWidth * 4 - 1, index, first + kChunk, hints);
    // Each helper owns eight adjacent channels. A transposed block load
    // gives each channel all 16 time steps, zero-padded at the tail.
    auto x = load_2d<float, 8, kChunk, 1, true, false>(p.qkv, kQkvWidth * 4 - 1, p.tokens - 1, kQkvWidth * 4 - 1, index, first);
    auto& h = filter.past;
    if (first == 0) {
        h.template select<16, 1>(0) = block_load<float, 16>(p.history + index * 3);
        h.template select<8, 1>(16) = block_load<float, 8>(p.history + index * 3 + 16);
    }
    simd<float, 16> squares = 0;
    simd<float, 128> conv;
#pragma unroll
    for (int channel = 0; channel < 8; ++channel) {
        auto weights = filter.weights.template select<4, 1>(channel * 4);
        simd<float, 32> taps = 0;
        taps.template select<16, 1>(16) = x.template select<16, 1>(16 * channel);
        taps.template select<3, 1>(13) = h.template select<3, 1>(3 * channel);
        h.template select<3, 1>(3 * channel) = taps.template select<3, 1>(29);
        simd<float, 16> value = taps.template select<16, 1>(13) * weights[0] +
            taps.template select<16, 1>(14) * weights[1] +
            taps.template select<16, 1>(15) * weights[2] +
            taps.template select<16, 1>(16) * weights[3];
        value = value / (1.f + exp(-value));
        value.merge(0.f, lane >= (uint32_t) active);
        conv.template select<16, 1>(16 * channel) = value;
        if (kind < 2) squares += value * value;
    }
    slm_block_store<float, 128>(dst + group * 8 * kFloatRow, conv);
    if (kind < 2) slm_block_store<float, 16>((kind == 0 ? kQSquares : kKSquares) + group * kFloatRow, squares);
}

ESIMD_INLINE void prepare_gate(const Inputs& p, int head, int first, int active,
                               simd<float, 16>& logs, simd<float, 16>& beta) {
    const simd<uint32_t, 16> lane(0, 1);
    simd<uint32_t, 16> tokens = lane + first;
    tokens.merge(first + active - 1, lane >= (uint32_t) active);
    const auto offsets = tokens * (uint32_t) (2 * kValueHeads * sizeof(float));
    const auto a = gather<float, 16>(p.alpha_beta + head, offsets) + p.dt[head];
    const auto x = exp(-abs(a));
    auto softplus = log(1.f + x);
    softplus.merge(x, a < -10.f);
    softplus += max(a, 0.f);
    auto gate = softplus * p.rate[head];
    beta = 1.f / (1.f + exp(-gather<float, 16>(p.alpha_beta + kValueHeads + head, offsets)));
    gate.merge(0.f, lane >= (uint32_t) active);
    beta.merge(0.f, lane >= (uint32_t) active);
    float decay = 0;
#pragma unroll
    for (int t = 0; t < kChunk; ++t) {
        decay += gate[t];
        logs[t] = decay;
    }
}

ESIMD_INLINE void gram_rows(int row, simd<float, 16>& kk, simd<float, 16>& qk) {
    kk = 0.f;
    qk = 0.f;
    const simd<uint32_t, 16> positions(row * sizeof(float), kFloatRow);
#pragma unroll 2
    for (int tile = 0; tile < kStateTiles; ++tile) {
        const uint32_t off = tile * kSquare;
        const auto qrow = slm_gather<float, 16>(positions + (kQ + off));
        const auto krow = slm_gather<float, 16>(positions + (kK + off));
        auto mat = slm_block_load<float, 256>(kK + off);
#pragma unroll
        for (int i = 0; i < kChunk; ++i) {
            simd<float, 16> k = mat.template select<16, 1>(i * kChunk);
            kk += k * (float) krow[i];
            qk += k * (float) qrow[i];
        }
    }
}

ESIMD_INLINE void build_gram(int row, simd<float, 16> kk, simd<float, 16> qk) {
    const simd<uint32_t, 16> cols(0, 1);
    const auto g = slm_block_load<float, 16>(kLogDecay);
    const auto qn = slm_block_load<float, 16>(kQNorm);
    const auto kn = slm_block_load<float, 16>(kKNorm);
    const auto beta = slm_block_load<float, 16>(kBeta);
    const auto scale = exp(simd<float, 16>(g[row]) - g) * kn;
    kk *= scale * (float) kn[row] * (float) beta[row];
    qk *= scale * (float) qn[row];
    kk.merge(0.f, cols >= (uint32_t) row);
    qk.merge(0.f, cols > (uint32_t) row);
    slm_scatter<float, 16>(simd<uint32_t, 16>(kTriangle + row * 4, kFloatRow), kk);
    simd<uint16_t, 16> hi, lo;
    split(qk, hi, lo);
    // Store the transposed column directly in VNNI pairs for the
    // output product. Rows write disjoint halfwords.
    const simd<uint32_t, 16> address(kPackedAttention + row * 4, 0);
    const auto offset = address + (cols >> 1) * kFloatRow + (cols & 1u) * 2u;
    slm_scatter<uint16_t, 16>(offset, hi);
    slm_scatter<uint16_t, 16>(offset + (kSquare / 2), lo);
}

ESIMD_INLINE void build_state_operand(int id) {
    const int tile = id % kStateTiles;
    const int type = id / kStateTiles;
    const auto g = slm_block_load<float, 16>(kLogDecay);
    const bool query = type == 1;
    const auto norm = slm_block_load<float, 16>(query ? kQNorm : kKNorm);
    const auto beta = slm_block_load<float, 16>(kBeta);
    const auto scale = type == 0 ? -norm * beta * exp(g) : query ? norm * exp(g)
        : norm * exp(simd<float, 16>(g[15]) - g);
    simd<float, 256> matrix;
    const uint32_t src = query ? kQ : kK;
    auto block = slm_block_load<float, 256>(src + tile * kPackedTile);
#pragma unroll
    for (int key = 0; key < kChunk; ++key)
        block.template select<16, 1>(key * kChunk) *= scale;
    if (type == 2) {
#pragma unroll
        for (int row = 0; row < kChunk; ++row)
            matrix.template select<16, 1>(row * kChunk) = block.template select<16, 16>(row);
    } else matrix = block;
    pack_rhs(matrix, kProjectionK + id * kPackedTile);
}

struct StateTiles {
    simd<float, kValueTile> key[kStateTiles];
};

struct Projected {
    simd<float, kValueTile> delta, output;
    float decay;
};

ESIMD_INLINE void project_state(StateTiles& state, int lane, Projected& block) {
    const auto logs = slm_block_load<float, 16>(kLogDecay);
    block.decay = exp(simd<float, 1>(logs[15]))[0];
    const int value = lane * kValuesPerThread;
    const auto beta = slm_block_load<float, 16>(kBeta);
    auto& d = block.delta;
    auto& output = block.output;
    output = 0;
#pragma unroll
    for (int i = 0; i < kValuesPerThread; ++i)
        d.template select<16, 1>(i * kChunk) = slm_block_load<float, 16>(kV + (value + i) * kFloatRow) * beta;
#pragma unroll
    for (int tile = 0; tile < kStateTiles; ++tile) {
        simd<uint16_t, kValueTile> hi, lo;
        split(state.key[tile], hi, lo);
        d = product(d, hi, lo, kProjectionK + tile * kPackedTile);
        output = product(output, hi, lo, kProjectionQ + tile * kPackedTile);
    }
}

ESIMD_INLINE void update_state(StateTiles& state, int lane, Projected& block) {
    const int value = lane * kValuesPerThread;
    auto& d = block.delta;
    auto& output = block.output;
#pragma unroll
    for (int prev = 0; prev < kChunk - 1; ++prev) {
        // The diagonal and upper triangle are zero. Apply one solved
        // value to every later token, preserving the forward solve order.
        const auto column = slm_block_load<float, 16>(kTriangle + prev * kFloatRow);
#pragma unroll
        for (int i = 0; i < kValuesPerThread; ++i) {
            auto row = d.template select<16, 1>(i * kChunk);
            row -= column * (float) row[prev];
        }
    }
    simd<uint16_t, kValueTile> hi, lo;
    split(d, hi, lo);
    output = product(output, hi, lo, kPackedAttention);
    slm_block_store<float, kValueTile>(kResult + value * kFloatRow, output);
    const float decay = block.decay;
#pragma unroll
    for (int tile = 0; tile < kStateTiles; ++tile) {
        auto& tile_state = state.key[tile];
        tile_state = product(simd<float, kValueTile>(tile_state * decay), hi, lo, kUpdateK + tile * kPackedTile);
    }
}

struct Qwen4GdnGates;
struct Qwen4GdnMixerC16;

}  // namespace

// A group owns 16 tokens and both 32-column projections. Each worker
// transposes 16 columns of the original BF16 weights as it loads them.
// The output is already interleaved in the mixer's [token, alpha | beta] layout.
bool project_gates(sycl::queue& q, const uint16_t* input, const uint16_t* alpha, const uint16_t* beta, float* output, int rows) {
    constexpr int width = 2 * kValueHeads, inner = 2048;
    if (rows < 512 || !q.is_in_order() || !qwen4_bmg::supported(q.get_device()) ||
        !input || !alpha || !beta || !output ||
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(alpha) | reinterpret_cast<uintptr_t>(beta) |
          reinterpret_cast<uintptr_t>(output)) & 63))
        return false;
    const size_t groups = (size_t(rows) + 15) / 16;
    const auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<Qwen4GdnGates>(sycl::nd_range<1>(groups * 4, 4), props, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const int row = item.get_group(0) * 16, col = item.get_local_id(0) * 16;
            const auto* weights = col < kValueHeads ? alpha : beta;
            simd<float, 128> acc[2] = {0.f, 0.f};
#pragma unroll 4
            for (int k = 0; k < inner; k += 16) {
                auto x = load_2d<uint32_t, 8, 16>(reinterpret_cast<const uint32_t*>(input), inner * 2 - 1,
                                                  rows - 1, inner * 2 - 1, k / 2, row);
                auto w = load_2d<uint32_t, 8, 16, 1, true>(reinterpret_cast<const uint32_t*>(weights),
                    inner * 2 - 1, kValueHeads - 1, inner * 2 - 1, k / 2, col % kValueHeads);
                simd<Bf16, 256> rhs = w.bit_cast_view<Bf16>();
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    simd<uint32_t, 64> r = x.select<64, 1>(i * 64);
                    simd<Bf16, 128> lhs = r.bit_cast_view<Bf16>();
                    acc[i] = xmx::dpas<8, 8, float, float, Bf16, Bf16>(acc[i], rhs, lhs);
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
                store_2d<float, 16, 8>(output, width * 4 - 1, rows - 1, width * 4 - 1, col, row + 8 * i, acc[i]);
        });
    });
    return true;
}

bool run(sycl::queue& queue, const Inputs& p) {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_GDN_C16");
        return value && value[0] == '1';
    }();
    if (!enabled || p.tokens < 2 || (reinterpret_cast<uintptr_t>(p.qkv) & 63) ||
        !qwen4_bmg::supported(queue.get_device())) return false;

    auto profiled = strata::kprof::kp(queue, __FILE__, "qwen4_gdn_mixer_c16", __LINE__);
    const auto properties = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    profiled->submit([&](sycl::handler& handler) {
        handler.parallel_for<Qwen4GdnMixerC16>(
        sycl::nd_range<1>(kValueHeads * kWorkItems, kWorkItems), properties,
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            slm_init<kLocalBytes>();
            const int lane = item.get_local_id(0), head = item.get_group(0);
            const int base = head * kHeadSize + lane * kValuesPerThread;
            StateTiles state;
            if (lane < kValueWorkers) {
                // The engine stores [key][head][value]. Each DPAS consumer
                // keeps its value channels in value-major registers.
#pragma unroll
                for (int tile = 0; tile < kStateTiles; ++tile) {
#pragma unroll
                    for (int key = 0; key < kChunk; ++key) {
                        const auto v = block_load<float, kValuesPerThread>(p.state + (tile * kChunk + key) * kValueWidth + base);
                        state.key[tile].template select<kValuesPerThread, 16>(key) = v;
                    }
                }
            }
            // Drain one final block after reading the last input. Q/K for
            // block i never alias the packed operands or result of i-1.
            // The three barriers separate the following phases for all lanes.
            Taps qk_filter, v_filter;
            const int helper = lane - kValueWorkers;
            for (int first = 0; first < p.tokens + kChunk; first += kChunk) {
                const int active = p.tokens - first >= kChunk ? kChunk : p.tokens - first;
                const int previous = first - kChunk;
                // Project the previous block while helpers convolve Q/K.
                // Publish the next gates only once every consumer has read
                // the old beta and decay. Keep the projected rows in registers.
                simd<float, 16> logs, beta;
                if (lane == 50 && active > 0) prepare_gate(p, head, first, active, logs, beta);
                Projected block;
                if (lane < kValueWorkers && previous >= 0) project_state(state, lane, block);
                if (helper >= 0 && active > 0) convolution(p, first, active, helper, head, qk_filter);
                barrier();

                // The old triangle and packed operands remain live until
                // the solve and update finish. Compute the new Gram rows
                // and prepare V in parallel, in disjoint storage.
                if (lane < kValueWorkers && previous >= 0) update_state(state, lane, block);
                simd<float, 16> kk, qk;
                if (active > 0) {
                    if (lane >= 32 && lane < 48) gram_rows(lane - 32, kk, qk);
                    if (lane >= 48 && lane < 50) {
                        simd<float, 16> sum = 0;
                        const uint32_t src = lane == 48 ? kQSquares : kKSquares;
#pragma unroll
                        for (int k = 0; k < 16; ++k) sum += slm_block_load<float, 16>(src + k * kFloatRow);
                        slm_block_store<float, 16>(lane == 48 ? kQNorm : kKNorm, rsqrt(sum + p.eps));
                    }
                    if (lane == 50) {
                        slm_block_store<float, 16>(kLogDecay, logs);
                        slm_block_store<float, 16>(kBeta, beta);
                    }
                    if (lane >= 48) convolution(p, first, active, lane - 16, head, v_filter);
                }
                barrier();

                // Pack the next operands while finishing the previous output.
                if (active > 0) {
                    if (lane >= 32 && lane < 48) build_gram(lane - 32, kk, qk);
                    if (lane >= 8 && lane < 32) build_state_operand(lane - 8);
                }
                const int token = lane - 48;
                if (token >= 0 && previous >= 0 && previous + token < p.tokens) {
                    const size_t offset = (size_t) (previous + token) * kValueWidth + head * kHeadSize;
                    const auto z = block_load<float, 128>(p.z + offset);
                    const auto gamma = block_load<float, 128>(p.norm);
                    simd<uint32_t, 128> values(0, kFloatRow);
                    const auto offsets = values + kResult + token * sizeof(float);
                    const auto raw = slm_gather<float, 128>(offsets);
                    constexpr float qscale = 0.08838834764831845f;
                    const auto o = raw * qscale;
                    const float scale = rsqrt(simd<float, 1>(reduce<float>(o * o, sycl::plus<>()) / kHeadSize + p.eps))[0];
                    const auto output = o * scale * gamma / (1.f + exp(-z));
                    simd<sycl::half, 128> half = convert<sycl::half>(output);
                    block_store<uint16_t, 128>(p.output + (size_t) (previous + token) * p.output_stride + head * kHeadSize,
                                                half.template bit_cast_view<uint16_t>());
                }
                barrier();
            }
            if (lane < kValueWorkers) {
#pragma unroll
                for (int tile = 0; tile < kStateTiles; ++tile) {
#pragma unroll
                    for (int key = 0; key < kChunk; ++key)
                        block_store<float, kValuesPerThread>(p.state + (tile * kChunk + key) * kValueWidth + base,
                                              state.key[tile].template select<kValuesPerThread, 16>(key));
                }
            }
        });
    });

    // Q and K channels are shared by two value heads. Keep the old history
    // immutable until the mixer has finished reading it in all groups.
    profiled->parallel_for(sycl::range<1>(kQkvWidth), [=](sycl::id<1> id) {
        const size_t channel = id[0];
        // A two-token continuation keeps the newest previous sample.
        for (int t = 0; t < 3; ++t) {
            const int token = p.tokens - 3 + t;
            p.history[channel * 3 + t] = token < 0 ? p.history[channel * 3 + 2]
                                                  : p.qkv[(size_t) token * kQkvWidth + channel];
        }
    });
    return true;
}

}  // namespace strata::prefill::qwen4_gdn_mixer
