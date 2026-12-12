#include "qwen4_gdn_mixer.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"

#include <sycl/ext/intel/esimd.hpp>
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
constexpr uint32_t kAttention = kTriangle + kSquare;
constexpr uint32_t kProjectionK = kAttention + kSquare;
constexpr uint32_t kProjectionQ = kProjectionK + kPackedMatrix;
constexpr uint32_t kUpdateK = kProjectionQ + kPackedMatrix;
constexpr uint32_t kPackedAttention = kUpdateK + kPackedMatrix;
// Q is dead once both state products and the Gram matrix are packed.
constexpr uint32_t kResult = kQ;
constexpr uint32_t kLocalBytes = kPackedAttention + kPackedTile;

template<int N>
ESIMD_INLINE simd<uint16_t, N> bf16_bits(simd<float, N> x) {
    simd<uint32_t, N> bits = x.template bit_cast_view<uint32_t>();
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return bits.template bit_cast_view<uint16_t>().template select<N, 2>(1);
}

template<int N>
ESIMD_INLINE void split(simd<float, N> x, simd<uint16_t, N>& hi, simd<uint16_t, N>& lo) {
    hi = bf16_bits(x);
    simd<uint32_t, N> hi_float = simd<uint32_t, N>(hi) << 16;
    lo = bf16_bits(simd<float, N>(x - hi_float.template bit_cast_view<float>()));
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

ESIMD_INLINE void convolution(const Inputs& p, int first, int active, int worker, int head) {
    const int kind = worker / 16;
    const int group = worker % 16;
    const int key_head = head % kKeyHeads;
    const int first_channel = kind == 0 ? key_head * kHeadSize :
        kind == 1 ? (kKeyHeads + key_head) * kHeadSize :
        2 * kKeyHeads * kHeadSize + head * kHeadSize;
    const uint32_t dst = kind == 0 ? kQ : kind == 1 ? kK : kV;
    const simd<uint32_t, 16> lane(0, 1);
    simd<uint32_t, 16> tokens = lane + first;
    tokens.merge(first + active - 1, lane >= (uint32_t) active);
    const simd<uint32_t, 16> offsets = tokens * (uint32_t) (kQkvWidth * sizeof(float));
    simd<float, 16> squares = 0;
#pragma unroll
    for (int channel = 0; channel < 8; ++channel) {
        const int local = group * 8 + channel;
        const int index = first_channel + local;
        const auto weights = block_load<float, 4>(p.conv + index * 4);
        const auto input = gather<float, 16>(p.qkv + index, offsets);
        simd<float, 32> taps = 0;
        taps.template select<16, 1>(16) = input;
#pragma unroll
        for (int i = 0; i < 3; ++i)
            taps[13 + i] = first > 0 ? p.qkv[(size_t) (first - 3 + i) * kQkvWidth + index]
                                      : p.history[index * 3 + i];
        simd<float, 16> value = taps.template select<16, 1>(13) * weights[0] +
            taps.template select<16, 1>(14) * weights[1] +
            taps.template select<16, 1>(15) * weights[2] +
            taps.template select<16, 1>(16) * weights[3];
        value = value / (1.f + exp(-value));
        value.merge(0.f, lane >= (uint32_t) active);
        slm_block_store<float, 16>(dst + local * kFloatRow, value);
        if (kind < 2) squares += value * value;
    }
    if (kind < 2) slm_block_store<float, 16>((kind == 0 ? kQSquares : kKSquares) + group * kFloatRow, squares);
}

ESIMD_INLINE void prepare_gate(const Inputs& p, int head, int first, int active) {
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
    auto beta = 1.f / (1.f + exp(-gather<float, 16>(p.alpha_beta + kValueHeads + head, offsets)));
    gate.merge(0.f, lane >= (uint32_t) active);
    beta.merge(0.f, lane >= (uint32_t) active);
    simd<float, 16> logs;
    float decay = 0;
#pragma unroll
    for (int t = 0; t < kChunk; ++t) {
        decay += gate[t];
        logs[t] = decay;
    }
    slm_block_store<float, 16>(kLogDecay, logs);
    slm_block_store<float, 16>(kBeta, beta);
}

ESIMD_INLINE void build_gram(int row) {
    const simd<uint32_t, 16> cols(0, 1);
    const auto g = slm_block_load<float, 16>(kLogDecay);
    const auto qn = slm_block_load<float, 16>(kQNorm);
    const auto kn = slm_block_load<float, 16>(kKNorm);
    const auto beta = slm_block_load<float, 16>(kBeta);
    simd<float, 16> kk = 0, qk = 0;
#pragma unroll 4
    for (int d = 0; d < kHeadSize; ++d) {
        const auto k = slm_block_load<float, 16>(kK + d * kFloatRow);
        const float q = slm_gather<float, 1>(kQ + d * kFloatRow + row * sizeof(float))[0];
        kk += k * (float) k[row];
        qk += k * q;
    }
    const auto scale = exp(simd<float, 16>(g[row]) - g) * kn;
    kk *= scale * (float) kn[row] * (float) beta[row];
    qk *= scale * (float) qn[row];
    kk.merge(0.f, cols >= (uint32_t) row);
    qk.merge(0.f, cols > (uint32_t) row);
    slm_block_store<float, 16>(kTriangle + row * kFloatRow, kk);
    slm_block_store<float, 16>(kAttention + row * kFloatRow, qk);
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
    if (type < 2) {
#pragma unroll
        for (int key = 0; key < kChunk; ++key)
            matrix.template select<16, 1>(key * kChunk) =
                slm_block_load<float, 16>(src + (tile * kChunk + key) * kFloatRow) * scale;
    } else {
        simd<float, 256> untransposed;
#pragma unroll
        for (int key = 0; key < kChunk; ++key)
            untransposed.template select<16, 1>(key * kChunk) =
                slm_block_load<float, 16>(kK + (tile * kChunk + key) * kFloatRow) * scale;
#pragma unroll
        for (int row = 0; row < kChunk; ++row)
            matrix.template select<16, 1>(row * kChunk) = untransposed.template select<16, 16>(row);
    }
    const uint32_t bases[3] = {kProjectionK, kProjectionQ, kUpdateK};
    pack_rhs(matrix, bases[type] + tile * kPackedTile);
}

struct StateTiles {
    simd<float, kValueTile> key[kStateTiles];
};

ESIMD_INLINE void consume(StateTiles& state, int lane) {
    const int value = lane * kValuesPerThread;
    const auto beta = slm_block_load<float, 16>(kBeta);
    simd<float, kValueTile> d, output = 0;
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
#pragma unroll
    for (int t = 1; t < kChunk; ++t) {
        const auto row = slm_block_load<float, 16>(kTriangle + t * kFloatRow);
        auto delta = simd<float, kValuesPerThread>(d.template select<kValuesPerThread, 16>(t));
#pragma unroll
        for (int prev = 0; prev < t; ++prev)
            delta -= simd<float, kValuesPerThread>(d.template select<kValuesPerThread, 16>(prev)) * (float) row[prev];
        d.template select<kValuesPerThread, 16>(t) = delta;
    }
    simd<uint16_t, kValueTile> hi, lo;
    split(d, hi, lo);
    output = product(output, hi, lo, kPackedAttention);
    slm_block_store<float, kValueTile>(kResult + value * kFloatRow, output);
    const auto logs = slm_block_load<float, 16>(kLogDecay);
    const float decay = exp(simd<float, 1>(logs[15]))[0];
#pragma unroll
    for (int tile = 0; tile < kStateTiles; ++tile) {
        auto& tile_state = state.key[tile];
        tile_state = product(simd<float, kValueTile>(tile_state * decay), hi, lo, kUpdateK + tile * kPackedTile);
    }
}

struct Qwen4GdnMixerC16;

}  // namespace

bool supports(const sycl::device& device) {
    return strata::intel_gpu_gen(device) == strata::IntelGpuGen::Battlemage && !strata::intel_gpu_xe3(device);
}

void run(sycl::queue& queue, const Inputs& p) {
    auto profiled = strata::kprof::kp(queue, __FILE__, "qwen4_gdn_mixer_c16", __LINE__);
    profiled->submit([&](sycl::handler& handler) {
        handler.parallel_for<Qwen4GdnMixerC16>(
        sycl::nd_range<1>(kValueHeads * kWorkItems, kWorkItems),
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
            for (int first = 0; first < p.tokens; first += kChunk) {
                const int active = p.tokens - first >= kChunk ? kChunk : p.tokens - first;
                const int helper = lane - kValueWorkers;
                if (helper >= 0) {
                    for (int task = helper; task < 48; task += kWorkItems - kValueWorkers)
                        convolution(p, first, active, task, head);
                }
                if (lane == 0) prepare_gate(p, head, first, active);
                barrier();
                if (lane < 2) {
                    simd<float, 16> sum = 0;
                    const uint32_t src = lane == 0 ? kQSquares : kKSquares;
#pragma unroll
                    for (int k = 0; k < 16; ++k) sum += slm_block_load<float, 16>(src + k * kFloatRow);
                    slm_block_store<float, 16>(lane == 0 ? kQNorm : kKNorm, rsqrt(sum + p.eps));
                }
                barrier();
                if (helper >= 0 && helper < 16) build_gram(helper);
                if (helper >= 16)
                    for (int id = helper - 16; id < 24; id += kWorkItems - kValueWorkers - 16)
                        build_state_operand(id);
                barrier();
                if (helper == 0) {
                    simd<float, 256> transposed;
                    for (int row = 0; row < kChunk; ++row)
                        transposed.template select<16, 16>(row) = slm_block_load<float, 16>(kAttention + row * kFloatRow);
                    pack_rhs(transposed, kPackedAttention);
                }
                barrier();
                if (lane < kValueWorkers) consume(state, lane);
                barrier();
                const int token = helper;
                if (token >= 0 && token < active) {
                    simd<uint32_t, 128> values(0, kFloatRow);
                    const auto offsets = values + kResult + token * sizeof(float);
                    const auto raw = slm_gather<float, 128>(offsets);
                    constexpr float qscale = 0.08838834764831845f;
                    const auto o = raw * qscale;
                    const float scale = rsqrt(simd<float, 1>(reduce<float>(o * o, sycl::plus<>()) / kHeadSize + p.eps))[0];
                    const size_t offset = (size_t) (first + token) * kValueWidth + head * kHeadSize;
                    const auto z = block_load<float, 128>(p.z + offset);
                    const auto gamma = block_load<float, 128>(p.norm);
                    const auto output = o * scale * gamma / (1.f + exp(-z));
                    simd<sycl::half, 128> half = convert<sycl::half>(output);
                    block_store<uint16_t, 128>(p.output + (size_t) (first + token) * p.output_stride + head * kHeadSize,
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
        float* history = p.history + channel * 3;
        for (int t = 0; t < 3; ++t) {
            const int row = p.tokens - 3 + t;
            history[t] = row >= 0 ? p.qkv[(size_t) row * kQkvWidth + channel] : history[row + 3];
        }
    });
}

}  // namespace strata::prefill::qwen4_gdn_mixer
