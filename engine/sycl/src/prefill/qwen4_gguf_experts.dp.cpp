// Decode one tile of each resident GGUF expert directly into a DPAS operand.
// The packed model, the expert cache and the decode layout are unchanged.
#include "bmg_direct_experts.hpp"
#include "strata/kprof.hpp"
#include <cstdint>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
namespace strata::prefill::bmg_direct {
namespace {
using namespace sycl::ext::intel::esimd;
using half = sycl::half;
using Words = simd<uint32_t, 16>;
using Floats = simd<float, 16>;
using Raw = simd<uint32_t, 128>;
using Weight = simd<half, 256>;
template <int Type> constexpr int bytes = Type == 12 ? 144 : Type == 13 ? 176 : Type == 14 ? 210 : 136;
ESIMD_INLINE Floats to_float(Words word) {
    auto b = convert<uint16_t>(word);
    return convert<float>(simd<half, 16>(b.bit_cast_view<half>()));
}
ESIMD_INLINE Raw read_words(const uint32_t* base, Words offsets) { return gather<uint32_t, 128, 8>(base, offsets); }
// A Q6_K block is 210 bytes. Its neighbour starts two bytes into
// a dword. Gather eight aligned words and one carry per channel, then
// align each pair in registers. Call only for the code bytes (0..191).
ESIMD_INLINE Raw read_high(const uint32_t* base, Words offsets, int shift) {
    auto d = read_words(base, offsets);
    Words extra = gather<uint32_t, 16>(base, offsets + 32u);
    Raw out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        Words lo = d.select<16, 1>(16 * i);
        Words hi = extra;
        if (i != 7) hi = d.select<16, 1>(16 * (i + 1));
        out.select<16, 1>(16 * i) = (lo >> shift) | ((hi << 16) << (16 - shift));
    }
    return out;
}
// Evaluate the 16-entry IQ4_XS table in the FP32 pipes. The minimax
// polynomial on codes 0..15 stays < 0.434 away from each integer entry.
// Round before applying the scale, so every dequantized value is unchanged.
template <class T> constexpr auto iq4_curve(T x) {
    return (((0.00158604282f * x + 0.0310864393f) * x - 1.37192704f) * x + 24.1738303f) * x - 126.567010f;
}
static_assert([] {
    constexpr int table[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int i = 0; i < 16; ++i) {
        const float delta = iq4_curve(float(i)) - table[i];
        if (!(delta > -0.434f && delta < 0.434f)) return false;
    }
    return true;
}());
ESIMD_INLINE simd<float, 32> iq4_values(simd<uint8_t, 32> indices) {
    return rnde<float>(iq4_curve(convert<float>(indices)));
}

// Each dword holds four adjacent codes for one output column. Reorder
// into eight K pairs across 16 columns. Round only the final weight to FP16.
template <int Type> ESIMD_INLINE Weight decode(simd<uint32_t, 64> words, Floats d, Floats bias) {
    Weight w;
    // The two bytes of each pair have a common scale and minimum. Expand
    // each column once, then build contiguous VNNI pairs without strided stores.
    simd<float, 32> scales, minima;
    scales.select<16, 2>(0) = d;
    scales.select<16, 2>(1) = d;
    minima.select<16, 2>(0) = bias;
    minima.select<16, 2>(1) = bias;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        Words word = words.select<16, 1>(j * 16);
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            simd<uint16_t, 16> packed = word.bit_cast_view<uint16_t>().select<16, 2>(pair);
            simd<float, 32> q;
            if constexpr (Type == 23)
                q = iq4_values(simd<uint8_t, 32>(packed.bit_cast_view<uint8_t>()));
            else
                q = convert<float>(simd<uint8_t, 32>(packed.bit_cast_view<uint8_t>()));
            if constexpr (Type == 14) q -= 32.f;
            auto value = q * scales;
            if constexpr (Type != 14) value -= minima;
            w.select<32, 1>(64 * j + pair * 32) = convert<half>(value);
        }
    }
    return w;
}
template <int Rows> struct Product {
    simd<float, 128> accum[Rows / 8];
    ESIMD_INLINE void zero() {
#pragma unroll
        for (int i = 0; i < Rows / 8; ++i)
            accum[i] = 0.f;
    }
    template <int K> ESIMD_INLINE void multiply(const uint16_t* x, int valid, int k, Weight rhs) {
        constexpr int stride = 2 * K - 1, block = Rows < 32 ? Rows : 32;
#pragma unroll
        for (int r = 0; r < Rows; r += block) {
            auto cols = load_2d<uint32_t, 8, block, 1, false, false>(reinterpret_cast<const uint32_t*>(x), stride, valid - 1,
                                                                     stride, k / 2, r);
#pragma unroll
            for (int i = 0; i < block / 8; ++i) {
                simd<uint32_t, 64> t = cols.template select<64, 1>(64 * i);
                simd<half, 128> a = t.template bit_cast_view<half>();
                auto& c = accum[r / 8 + i];
                c = xmx::dpas<8, 8, float, float, half, half>(c, rhs, a);
            }
        }
    }

    template <int Type, int K> ESIMD_INLINE void dot(const uint16_t* x, const uint8_t* w, int valid, int paired_offset = 0) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(w);
        constexpr uint32_t pitch = K / 256 * bytes<Type>;
        Words off(0, pitch);
        // Gate and up share one activation load. Columns 0..7 hold gate,
        // columns 8..15 address the same features of the up projection.
        if constexpr (K == 2048) off.select<8, 1>(8) += paired_offset - 8 * pitch;
        zero();
#pragma unroll 1
        for (int sb = 0; sb < K / 256; ++sb) {
            Words base = off + sb * bytes<Type>;
            if constexpr (Type == 12 || Type == 13) {
                auto h = gather<uint32_t, 64, 4>(p, base);
                Words dm = h.select<16, 1>(0);
                Floats ds = to_float(dm), ms = to_float(dm >> 16);
                Words b0 = h.select<16, 1>(16), b1 = h.select<16, 1>(32), b2 = h.select<16, 1>(48);
                Raw high;
                if constexpr (Type == 13) high = read_words(p, base + 16u);
#pragma unroll 1
                for (int pair = 0; pair < 4; ++pair) {
                    Raw codes = read_words(p, base + (Type == 12 ? 16u : 48u) + pair * 32u);
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int band = 2 * pair + n;
                        const int bit = (band & 3) * 8;
                        Words sc = (b0 >> bit) & 63, mn = (b1 >> bit) & 63;
                        if (pair >= 2) {
                            sc = ((b2 >> bit) & 15) | (((b0 >> bit) & 192) >> 2);
                            mn = ((b2 >> (bit + 4)) & 15) | (((b1 >> bit) & 192) >> 2);
                        }
                        Floats d = ds * convert<float>(sc), m = ms * convert<float>(mn);
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            simd<uint32_t, 64> u = (codes.select<64, 1>(64 * j) >> (4 * n)) & 0x0f0f0f0fu;
                            if constexpr (Type == 13) u |= ((high.select<64, 1>(64 * j) >> band) & 0x01010101u) << 4;
                            multiply<K>(x, valid, sb * 256 + band * 32 + j * 16, decode<Type>(u, d, m));
                        }
                    }
                }
            } else if constexpr (Type == 23) {
                auto header = gather<uint32_t, 32, 2>(p, base);
                Words dh = header.select<16, 1>(0), sl = header.select<16, 1>(16);
                Floats block = to_float(dh);
                // Each 256-value block carries eight 16-byte bands. Load two
                // adjacent bands per gather and use their own signed scales.
#pragma unroll 1
                for (int pair = 0; pair < 4; ++pair) {
                    Raw codes = read_words(p, base + 8u + 32u * pair);
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int band = 2 * pair + n;
                        Words ls = ((sl >> (band * 4)) & 15u) | (((dh >> (16 + 2 * band)) & 3u) << 4);
                        Floats scale = block * (convert<float>(ls) - 32.f);
                        simd<uint32_t, 64> words = codes.select<64, 1>(n * 64);
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            simd<uint32_t, 64> u = (words >> (4 * j)) & 0x0f0f0f0fu;
                            multiply<K>(x, valid, sb * 256 + band * 32 + j * 16, decode<Type>(u, scale, 0.f));
                        }
                    }
                }
            } else if constexpr (Type == 14) {
                // A row has two 210-byte blocks. Read their signed scales
                // and FP16 multiplier as five aligned words per column.
                // The last word of block 0 also includes the start of
                // block 1. The last word of block 1 ends at the row edge.
                static_assert(K == 512);
                Words aligned = base & ~3u;
                const int shift = 16 * sb;
                auto words = gather<uint32_t, 64, 4>(p, aligned + 192u);
                Words tail = gather<uint32_t, 16>(p, aligned + 208u);
                Floats d = to_float(tail >> shift);
                simd<uint32_t, 64> scale_words;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    Words lo = words.select<16, 1>(i * 16);
                    Words hi = tail;
                    if (i != 3) hi = words.select<16, 1>((i + 1) * 16);
                    scale_words.select<16, 1>(i * 16) = (lo >> shift) | ((hi << 16) << (16 - shift));
                }
#pragma unroll 1
                for (int g = 0; g < 2; ++g) {
                    Raw hi = read_high(p, aligned + 128u + g * 32u, shift);
                    // The same two groups of low bits carry both nibbles.
                    Raw first = read_high(p, aligned + 64u * g, shift);
                    Raw second = read_high(p, aligned + 64u * g + 32u, shift);
#pragma unroll
                    for (int part = 0; part < 4; ++part) {
                        Raw lo = (part & 1) ? second : first;
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            simd<uint32_t, 64> u = (lo.select<64, 1>(64 * j) >> ((part / 2) * 4)) & 0x0f0f0f0fu;
                            u |= ((hi.select<64, 1>(64 * j) >> (2 * part)) & 0x03030303u) << 4;
                            int k = g * 128 + part * 32 + j * 16;
                            Words sw = scale_words.select<16, 1>(16 * (2 * g + part / 2));
                            simd<int8_t, 16> scales = sw.bit_cast_view<int8_t>().select<16, 4>(2 * (part & 1) + j);
                            multiply<K>(x, valid, sb * 256 + k, decode<Type>(u, d * convert<float>(scales), 0.f));
                        }
                    }
                }
            }
        }
    }
};

template <int Type, int Rows, bool Gate, bool HalfDown>
ESIMD_INLINE void project_block(const Expert& e, int row, int valid, int col) {
    constexpr int width = Gate ? 512 : 2048, k = Gate ? 2048 : 512;
    const uint8_t* weights = (Gate ? e.gate : e.down) + col * (k / 256 * bytes<Type>);
    Product<Rows> p;
    p.template dot<Type, k>((Gate ? e.x : e.hidden) + row * k, weights, valid, Gate ? int(e.up - e.gate) : 0);
#pragma unroll
    for (int r = 0; r < Rows / 8; ++r) {
        auto z = p.accum[r];
        if constexpr (Gate) {
            auto matrix = z.template bit_cast_view<float, 8, 16>();
            simd<float, 64> gate = matrix.template select<8, 1, 8, 1>(0, 0).template bit_cast_view<float>();
            simd<float, 64> up = matrix.template select<8, 1, 8, 1>(0, 8).template bit_cast_view<float>();
            auto value = gate / (1.f + exp(-gate)) * up;
            value.merge(65504.f, value > 65504.f);
            value.merge(-65504.f, value < -65504.f);
            auto h = convert<half>(value);
            simd<uint16_t, 64> bits = h.template bit_cast_view<uint16_t>();
            store_2d<uint16_t, 8, 8>(e.hidden + row * width, width * 2 - 1, valid - 1, width * 2 - 1, col, r * 8, bits);
        } else if constexpr (HalfDown) {
            z.merge(65504.f, z > 65504.f);
            z.merge(-65504.f, z < -65504.f);
            auto h = convert<half>(z);
            simd<uint16_t, 128> bits = h.template bit_cast_view<uint16_t>();
            store_2d<uint16_t, 16, 8>(reinterpret_cast<uint16_t*>(e.output) + row * width, width * 2 - 1,
                                      valid - 1, width * 2 - 1, col, r * 8, bits);
        } else
            store_2d<float, 16, 8>(e.output + row * width, width * 4 - 1, valid - 1, width * 4 - 1, col, r * 8, z);
    }
}

template <int Type, bool Gate, bool HalfDown> class Qwen4GGUFProjection;

template <int Type, bool Gate, bool HalfDown = false>
void project(sycl::queue& q, const DeviceBatch& plan) {
    constexpr int step = Gate ? 8 : 16, cols = (Gate ? 512 : 2048) / step, group = 8;
    static_assert(cols % group == 0);
    const size_t items = size_t(plan.capacity) * cols;
    constexpr auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    strata::kprof::kp(q, __FILE__, Gate ? "gguf_gate_up" : "gguf_down", __LINE__)->submit([&](sycl::handler& h) {
        using Kernel = Qwen4GGUFProjection<Type, Gate, HalfDown>;
        h.parallel_for<Kernel>(sycl::nd_range<1>(items, group), props, [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
            const int id = item.get_global_id(0), col = (id % cols) * step;
            const int tile = id / cols;
            if (tile >= *plan.tile_count) return;
            const auto work = plan.tiles[tile];
            const auto e = plan.experts[work.expert];
            const int left = e.rows - work.row;
            const int valid = left < plan.tile_rows ? left : plan.tile_rows;
            // Each work-group handles columns of one expert. Shorten the last
            // tile without regrouping the rows or launching another kernel.
            if (valid <= 16) project_block<Type, 16, Gate, HalfDown>(e, work.row, valid, col);
            else if (valid <= 32) project_block<Type, 32, Gate, HalfDown>(e, work.row, valid, col);
            else project_block<Type, 64, Gate, HalfDown>(e, work.row, valid, col);
        });
    });
}

} // namespace

void gate_qwen4_esimd(sycl::queue& q, const DeviceBatch& plan, int type) {
    if (type == 23)
        project<23, true>(q, plan);
    else if (type == 12)
        project<12, true>(q, plan);
    else
        project<13, true>(q, plan);
}

void down_qwen4_esimd(sycl::queue& q, const DeviceBatch& plan, int type) {
    if (plan.half_down) {
        if (type == 12) project<12, false, true>(q, plan);
        else if (type == 13) project<13, false, true>(q, plan);
        else project<14, false, true>(q, plan);
    } else {
        if (type == 12) project<12, false>(q, plan);
        else if (type == 13) project<13, false>(q, plan);
        else project<14, false>(q, plan);
    }
}
} // namespace strata::prefill::bmg_direct
