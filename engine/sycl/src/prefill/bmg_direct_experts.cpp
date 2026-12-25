#include <cstdio>
#include <cstdlib>
#include <mutex>
#include "bmg_direct_experts.hpp"
#include "bmg_expert_rows.hpp"
#include "strata/kprof.hpp"
#include "strata/kernels/iq4_lut.hpp"
#include <cute/layout.hpp>
#include <cute/numeric/numeric_types.hpp>
#include <cute/util/type_traits.hpp>
#include <algorithm>
#include <optional>
#include <string_view>
#include <utility>
#include <type_traits>
#include <cute/arch/mma_xe_legacy.hpp>
#ifdef __SYCL_DEVICE_ONLY__
#include <cute/arch/copy_xe_legacy_builtin.hpp>
#endif
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

namespace strata::prefill::bmg_direct {
namespace {
using Half8 = sycl::vec<sycl::half, 8>;
// Decode the eight adjacent FP16 weights owned by one lane.
template <int Type, bool Table> inline Half8 values8(const uint8_t *block, int run) {
    const unsigned ib = run / 4, il = run % 4;
    Half8 out;
    if constexpr (Type == 29) {
        const auto *sc = reinterpret_cast<const uint16_t *>(block + 48);
        uint16_t raw = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000);
        const auto *high = block + 32;
        unsigned idx = run / 2;
        float scale = float(sycl::bit_cast<sycl::half>(raw)) * (2 * ((sc[idx / 4] >> (3 * (idx % 4))) & 7) + 1);
        unsigned nib = (high[idx] >> (4 * (run % 2))) & 15;
        float delta = (nib & 8) ? -.125f : .125f;
        auto g = sycl::bit_cast<sycl::vec<int8_t, 8>>(iq1s_grid[block[run] | ((nib & 7) << 8)]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = sycl::half(scale * (float(g[j]) + delta));
    } else {
        float d = float(sycl::bit_cast<sycl::half>(*reinterpret_cast<const uint16_t *>(block)));
        const auto *codes = block + 2;
        uint64_t grid;
        unsigned sign;
        float scale;
        if constexpr (Type == 16) {
            codes += ib * 8;
            const uint16_t *halfwords = reinterpret_cast<const uint16_t *>(codes + 4);
            const unsigned aux = unsigned(halfwords[0]) | (unsigned(halfwords[1]) << 16);
            grid = iq2xxs_grid[codes[il]];
            sign = ksigns_iq2xs[(aux >> (7 * il)) & 127];
            scale = d * (.5f + float(aux >> 28)) * .25f;
        } else {
            grid = iq2s_grid[codes[run] | ((codes[64 + ib] << (8 - 2 * il)) & 0x300)];
            sign = codes[32 + run];
            scale = d * (.5f + float((codes[72 + ib] >> (4 * (il / 2))) & 15)) * .25f;
        }
        auto g = sycl::bit_cast<sycl::vec<uint8_t, 8>>(grid);
        if constexpr (Table) {
            const uint16_t a = sycl::bit_cast<uint16_t>(sycl::half(scale * 8.f));
            const uint16_t b = sycl::bit_cast<uint16_t>(sycl::half(scale * 25.f));
            const uint16_t c = sycl::bit_cast<uint16_t>(sycl::half(scale * 43.f));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint16_t v = g[j] == 8 ? a : (g[j] == 25 ? b : c);
                out[j] = sycl::bit_cast<sycl::half>(uint16_t(v ^ (((sign >> j) & 1) << 15)));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                out[j] = sycl::half(scale * float(g[j]) * ((sign >> j) & 1 ? -1.f : 1.f));
        }
    }
    return out;
}
struct Q4Scale { float d, m; };

inline Q4Scale q4_scale(const uint8_t* header, int band) {
    const auto* s = header + 4;
    const auto* dm = reinterpret_cast<const uint16_t*>(header);
    const unsigned scale = band < 4 ? (s[band] & 63) : ((s[band + 4] & 15) | ((s[band - 4] >> 6) << 4));
    const unsigned minval = band < 4 ? (s[band + 4] & 63) : ((s[band + 4] >> 4) | ((s[band] >> 6) << 4));
    return {float(sycl::bit_cast<sycl::half>(dm[0])) * scale,
            float(sycl::bit_cast<sycl::half>(dm[1])) * minval};
}

inline Q4Scale q4_scale(const block_q4_K& block, int band) {
    return q4_scale(reinterpret_cast<const uint8_t*>(&block), band);
}

template <int Type, bool Table> inline sycl::int8 weights(const uint8_t *row, int k) {
    sycl::vec<sycl::half, 16> v;
    if constexpr (Type == 12) {
        const auto& block = reinterpret_cast<const block_q4_K*>(row)[k / 256];
        const int band = (k % 256) / 32;
        const auto [d, m] = q4_scale(block, band);
        const uint8_t* codes = block.qs + 32 * (band / 2) + k % 32;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            v[j] = sycl::half(d * ((codes[j] >> (4 * (band % 2))) & 15) - m);
    } else if constexpr (Type == 13) {
        const auto& block = reinterpret_cast<const block_q5_K*>(row)[k / 256];
        const int band = k % 256 / 32, col = k % 32;
        const auto [d, m] = q4_scale(reinterpret_cast<const uint8_t*>(&block), band);
        const auto* low = block.qs;
        const auto* high = block.qh;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int lo = (low[32 * (band / 2) + col + j] >> (4 * (band % 2))) & 15;
            const int hi = (high[col + j] >> band) & 1;
            v[j] = sycl::half(d * (lo + 16 * hi) - m);
        }
    } else if constexpr (Type == 14) {
        const auto& block = reinterpret_cast<const block_q6_K*>(row)[k / 256];
        const int band = k % 256 / 32, col = k % 32;
        const auto* low = block.ql;
        const auto* high = block.qh;
        const float d = float(sycl::bit_cast<sycl::half>(block.d)) * block.scales[2 * band + col / 16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int lo = (low[(band / 4) * 64 + (band % 2) * 32 + col + j] >> ((band & 2) * 2)) & 15;
            const int hi = (high[(band / 4) * 32 + col + j] >> (2 * (band % 4))) & 3;
            v[j] = sycl::half(d * ((lo + 16 * hi) - 32));
        }
    } else if constexpr (Type == 42) {
        const uint8_t *block = row + (k / 64) * 18;
        const auto sc = sycl::bit_cast<sycl::half>(*reinterpret_cast<const uint16_t *>(block));
        const uint8_t *codes = block + 2 + (k % 64) / 4;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            v[j] = sycl::half(float(sc) * float(int((codes[j / 4] >> (2 * (j % 4))) & 3) - 1));
    } else {
        constexpr int bytes = Type == 16 ? 66 : Type == 22 ? 82 : 56;
        const auto *block = row + (k / 256) * bytes;
        auto lo = values8<Type, Table>(block, (k % 256) / 8);
        auto hi = values8<Type, Table>(block, (k % 256) / 8 + 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = lo[j];
            v[j + 8] = hi[j];
        }
    }
    return sycl::bit_cast<sycl::int8>(v);
}
inline void iq4_operands(const sycl::uint4& words, float d, sycl::int8& lo, sycl::int8& hi) {
    // Decode four independent bytes at a time with the same bit-select tree
    // as IQ4_XS decode. Multiply in FP32 before converting each XMX operand.
    sycl::uint4 low_codes, high_codes;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        low_codes[j] = strata::kernels::iq4_decode::bit_select(words[j]);
        high_codes[j] = strata::kernels::iq4_decode::bit_select(words[j] >> 4);
    }
    const auto unpack = [d](const sycl::uint4& codes) {
        const auto values = sycl::bit_cast<sycl::vec<int8_t, 16>>(codes);
        return (values.convert<float>() * d).convert<sycl::half>();
    };
    lo = sycl::bit_cast<sycl::int8>(unpack(low_codes));
    hi = sycl::bit_cast<sycl::int8>(unpack(high_codes));
}
// A 32-value IQ4_XS band shares one scale and one load of 16 packed bytes.
inline void iq4_band(const uint8_t* row, int k, sycl::int8& lo, sycl::int8& hi) {
    const auto& block = reinterpret_cast<const block_iq4_xs*>(row)[k / 256];
    const int band = (k % 256) / 32;
    const int scale = ((block.scales_l[band / 2] >> (4 * (band % 2))) & 15) |
                      (((block.scales_h >> (2 * band)) & 3) << 4);
    const float d = float(sycl::bit_cast<sycl::half>(block.d)) * (scale - 32);
    sycl::uchar16 codes;
    codes.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                  sycl::access::decorated::no>(block.qs + 16 * band));
    iq4_operands(sycl::bit_cast<sycl::uint4>(codes), d, lo, hi);
}

#ifdef __SYCL_DEVICE_ONLY__
// Neighboring subgroups project the same sixteen output features from gate and
// up. A transposed read gives each lane two IQ4_XS bands from its own GGUF row.
template<int Tiles>
inline void iq4_gate_block(const Expert& e, const uint8_t* matrix, int feature, int lane,
                           int token, int k, cute::intel::float8 (&acc)[Tiles]) {
    using namespace cute::intel;
    constexpr int inner = 2048, stride = inner / 256 * sizeof(block_iq4_xs);
    const uint8_t* hdr = matrix + size_t(feature) * stride + (k / 256) * sizeof(block_iq4_xs);
    const auto mh=*reinterpret_cast<const sycl::uint2*>(hdr);
    const float base=float(sycl::bit_cast<sycl::half>(uint16_t(mh[0])));
    const unsigned high=mh[0]>>16,low=mh[1];
    for (int band = 0; band < 8; band += 2) {
        coord_t wc{};
        wc[0] = (k / 256 * sizeof(block_iq4_xs) + offsetof(block_iq4_xs, qs) + 16 * band) / 4;
        wc[1] = feature - lane;
        uint8 raw;
        cute::detail::XeSubgroup2DBlockLoadTranspose<4, 8, 16, 1>{}(
            matrix, stride, 512, stride, wc, reinterpret_cast<uint32_t*>(&raw));
        const auto words = sycl::bit_cast<sycl::uint8>(raw);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int index = band + i;
            const int scale = int(((low >> (4 * index)) & 15) | (((high >> (2 * index)) & 3) << 4)) - 32;
            sycl::int8 lo, hi;
            const sycl::uint4 codes(words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
            const float d = base * scale;
            iq4_operands(codes, d, lo, hi);
            coord_t ac{};
            ac[0] = k + 32 * index;
            // A 2D load covers at most 32 prompt rows. Reuse these two
            // weight operands over up to two input tiles before moving on.
            auto project = [&]<int Count>(int begin) {
                ac[1] = token + begin * 8;
                short8 x[2][Count];
                cute::detail::XeSubgroup2DBlockLoad<2, 16, 8 * Count, 2>{}(
                    e.x, inner * 2, e.rows, inner * 2, ac, reinterpret_cast<uint16_t*>(x));
#pragma unroll
                for (int j = 0; j < Count; ++j) {
                    auto& output = acc[begin + j];
                    using Dot = cute::XE_8x16x16_F32F16F16F32_TT;
                    Dot::fma(output, x[0][j], sycl::bit_cast<int8>(lo), output);
                    Dot::fma(output, x[1][j], sycl::bit_cast<int8>(hi), output);
                }
            };
            if constexpr (Tiles <= 4) project.template operator()<Tiles>(0);
            else {
                project.template operator()<4>(0);
                project.template operator()<Tiles - 4>(4);
            }
        }
    }
}

// A subgroup projects 16 adjacent features. Each lane needs one 256-value
// block. Reuse both Q2_K planes four times and the Q3_K sign plane eight
// times, without first materializing the expanded FP16 matrices.
template<int Type, int Tiles>
inline void k_gate_block(const Expert& e, const uint8_t* matrix, int feature, int token, int k,
                         cute::intel::float8 (&acc)[Tiles]) {
    using namespace cute::intel;
    static_assert(Type == 10 || Type == 11);
    constexpr bool q3 = Type == 11;
    constexpr int bytes = q3 ? 110 : 84;
    const auto* block = matrix + (feature * 8 + k / 256) * bytes;
    const auto* scales = block + (q3 ? 96 : 0);
    const auto read_half = [](const uint8_t* p) {
        return float(sycl::bit_cast<sycl::half>(*reinterpret_cast<const uint16_t*>(p)));
    };
    const float base = read_half(block + (q3 ? 108 : 80));
    const float minimum = q3 ? 0.f : read_half(block + 82);
    // Q3_K has a two-byte block alignment, even in a fully aligned expert.
    auto plane = [](const uint8_t* src) {
        sycl::ushort16 data;
        data.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                  sycl::access::decorated::no>(reinterpret_cast<const uint16_t*>(src)));
        return sycl::bit_cast<sycl::uint8>(data);
    };
    sycl::uint8 sign;
    if constexpr (q3) sign = plane(block);
    for (int bank = 0; bank < 2; ++bank) {
        const auto bits = plane(block + (q3 ? 32 : 16) + 32 * bank);
#pragma unroll
        for (int level = 0; level < 4; ++level) {
            const int pair = bank * 4 + level;
            auto unpack = (bits >> (level * 2)) & 0x03030303u;
            if constexpr (q3) unpack |= ((sign >> pair) & 0x01010101u) << 2;
            int8 operand[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int band = 2 * pair + j;
                const int pos = j * 4;
                const sycl::uint4 words(unpack[pos], unpack[pos + 1], unpack[pos + 2], unpack[pos + 3]);
                const auto vals = sycl::bit_cast<sycl::uchar16>(words).convert<float>();
                if constexpr (q3) {
                    const int lo = (scales[band % 8] >> (4 * bank)) & 15;
                    const int hi = (scales[8 + (band % 4)] >> (2 * (band / 4))) & 3;
                    const float d = base * (lo + 16 * hi - 32);
                    operand[j] = sycl::bit_cast<int8>((d * (vals - 4.f)).convert<sycl::half>());
                } else {
                    const float d = base * (scales[band] & 15);
                    const float m = minimum * (scales[band] >> 4);
                    operand[j] = sycl::bit_cast<int8>((d * vals - m).convert<sycl::half>());
                }
            }
            auto project = [&]<int Count>(int first) {
                coord_t ac{};
                ac[0] = k + 32 * pair;
                ac[1] = token + first * 8;
                short8 x[2][Count];
                cute::detail::XeSubgroup2DBlockLoad<2, 16, 8 * Count, 2>{}(
                    e.x, 4096, e.rows, 4096, ac, reinterpret_cast<uint16_t*>(x));
                using Dot = cute::XE_8x16x16_F32F16F16F32_TT;
#pragma unroll
                for (int j = 0; j < Count; ++j) {
                    auto& out = acc[first + j];
                    Dot::fma(out, x[0][j], operand[0], out);
                    Dot::fma(out, x[1][j], operand[1], out);
                }
            };
            if constexpr (Tiles <= 4) project.template operator()<Tiles>(0);
            else {
                project.template operator()<4>(0);
                project.template operator()<Tiles - 4>(4);
            }
        }
    }
}

// Two adjacent 32-value Q4_K bands occupy the low and high nibbles of
// the same bytes. Load them once and preserve all four ordered DPAS steps.
template<int Tiles>
inline void q4_down_pair(const Expert& e, int feature, int lane, int token, int k,
                         cute::intel::float8 (&acc)[Tiles]) {
    using namespace cute::intel;
    constexpr int inner = 512, stride = inner / 256 * sizeof(block_q4_K);
    const int band = (k % 256) / 32;
    const auto* prefix = e.down + size_t(feature) * stride + (k / 256) * sizeof(block_q4_K);

    coord_t coord{};
    coord[0] = (k / 256 * sizeof(block_q4_K) + offsetof(block_q4_K, qs) + band / 2 * 32) / 4;
    coord[1] = feature - lane;
    uint8 data;
    cute::detail::XeSubgroup2DBlockLoadTranspose<4, 8, 16, 1>{}(
        e.down, stride, 2048, stride, coord, reinterpret_cast<uint32_t*>(&data));
    const auto* codes = reinterpret_cast<const uint8_t*>(&data);
#pragma unroll
    for (int nibble = 0; nibble < 2; ++nibble) {
        const auto [d, m] = q4_scale(prefix, band + nibble);
        coord_t input_coord{};
        input_coord[0] = k + nibble * 32;
        input_coord[1] = token;
        short8 input[2][Tiles];
        cute::detail::XeSubgroup2DBlockLoad<2, 16, 8 * Tiles, 2>{}(
            e.hidden, inner * 2, e.rows, inner * 2, input_coord, reinterpret_cast<uint16_t*>(input));
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            sycl::vec<sycl::half, 16> weight;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                weight[j] = sycl::half(d * ((codes[half * 16 + j] >> (nibble * 4)) & 15) - m);
            const auto operand = sycl::bit_cast<int8>(weight);
#pragma unroll
            for (int j = 0; j < Tiles; ++j)
                cute::XE_8x16x16_F32F16F16F32_TT::fma(acc[j], input[half][j], operand, acc[j]);
        }
    }
}

// Each lane receives the two FP16 bases and twelve scale bytes for one output row.
inline sycl::uint4 q4_down_header(const Expert& e, int first_feature, int k) {
    constexpr int stride = 2 * sizeof(block_q4_K);
    cute::intel::coord_t coord{};
    coord[0] = (k / 256) * sizeof(block_q4_K) / sizeof(uint32_t);
    coord[1] = first_feature;
    sycl::uint4 header;
    cute::detail::XeSubgroup2DBlockLoadTranspose<4, 4, 16, 1>{}(
        e.down, stride, 2048, stride, coord, reinterpret_cast<uint32_t*>(&header));
    return header;
}

template<int Tiles>
inline void q4_down_project(const Expert& e, int first_feature, int token, int k, const sycl::uint4& header,
                            cute::intel::float8 (&acc)[Tiles]) {
    using namespace cute::intel;
    constexpr int inner = 512, stride = inner / 256 * sizeof(block_q4_K);
    const int pair = (k % 256) / 64;
    coord_t coord{};
    coord[0] = (k / 256 * sizeof(block_q4_K) + offsetof(block_q4_K, qs) + pair * 32) / sizeof(uint32_t);
    coord[1] = first_feature;
    uint8 data;
    cute::detail::XeSubgroup2DBlockLoadTranspose<4, 8, 16, 1>{}(
        e.down, stride, 2048, stride, coord, reinterpret_cast<uint32_t*>(&data));
    const auto codes = sycl::bit_cast<sycl::uint8>(data);

    // The first four scale/min pairs store six bits directly. The remaining
    // four use four packed bits and the upper two bits of the earlier bytes.
    const auto bases = sycl::bit_cast<sycl::half2>(header[0]).convert<float>();
    const int shift = (pair % 2) * 16;
    const unsigned low = header[1] >> shift;
    const unsigned high = header[2] >> shift;
    const unsigned packed = header[3] >> shift;
    const unsigned scales = pair < 2 ? low & 0x3f3f : (packed & 0x0f0f) | ((low >> 2) & 0x3030);
    const unsigned minima = pair < 2 ? high & 0x3f3f : ((packed >> 4) & 0x0f0f) | ((high >> 2) & 0x3030);
#pragma unroll
    for (int nibble = 0; nibble < 2; ++nibble) {
        const float d = bases[0] * ((scales >> (8 * nibble)) & 63);
        const float m = bases[1] * ((minima >> (8 * nibble)) & 63);
        int8 operand[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const sycl::uint4 words(codes[half * 4], codes[half * 4 + 1], codes[half * 4 + 2], codes[half * 4 + 3]);
            const auto nibbles = (words >> (nibble * 4)) & 0x0f0f0f0fu;
            const auto values = sycl::bit_cast<sycl::vec<uint8_t, 16>>(nibbles).convert<float>();
            operand[half] = sycl::bit_cast<int8>((d * values - m).convert<sycl::half>());
        }
        coord_t input_coord{};
        input_coord[0] = k + nibble * 32;
        auto project = [&]<int Count>(int begin) {
            input_coord[1] = token + begin * 8;
            short8 input[2][Count];
            cute::detail::XeSubgroup2DBlockLoad<2, 16, 8 * Count, 2>{}(
                e.hidden, inner * 2, e.rows, inner * 2, input_coord, reinterpret_cast<uint16_t*>(input));
            using Dot = cute::XE_8x16x16_F32F16F16F32_TT;
#pragma unroll
            for (int j = 0; j < Count; ++j) {
                auto& out = acc[begin + j];
                Dot::fma(out, input[0][j], operand[0], out);
                Dot::fma(out, input[1][j], operand[1], out);
            }
        };
        if constexpr (Tiles <= 4) {
            project.template operator()<Tiles>(0);
        } else {
            // Each 2D read can cover 32 input rows.
            project.template operator()<4>(0);
            project.template operator()<Tiles - 4>(4);
        }
    }
}
#endif

// Only the packed Q2_K and Q3_K route selects this descriptor access.
struct PanelBatch : Batch {};

// A run-time subscript on either captured array materializes a private
// copy of the entire descriptor table. Use fixed indices at each of the
// four decisions and only return the one expert that owns this row tile.
template<int Begin = 0, int End = 16>
inline Expert panel_expert(const Batch& b, const int (&starts)[16], int& tile) {
    if constexpr (End - Begin == 1) {
        tile -= starts[Begin];
        return b.experts[Begin];
    } else {
        constexpr int mid = (Begin + End) / 2;
        if (b.count <= mid || tile < starts[mid])
            return panel_expert<Begin, mid>(b, starts, tile);
        return panel_expert<mid, End>(b, starts, tile);
    }
}

// Each lane projects one compressed weight row. Gate and up pair across
// adjacent lanes or subgroups, retaining the reference GEMM's K partials and FP32 addition order.
template <int Type, int Tiles, bool Parallel, bool Table, int Parts = 0, bool BlockRead = false, typename Work = Batch, bool Gate = (Type != 42 && Type != 12), bool KPair = false>
void multiply(sycl::queue &q, const Work &batch) {
    constexpr bool block_gate = BlockRead && (Type == 23 || Type == 10 || Type == 11);
    constexpr bool lite = Type == 10 || Type == 11 || Type == 23 || Type == 12 || Type == 13 || Type == 14;
    constexpr bool gu = Gate;
    constexpr int embd = lite ? 2048 : 2560, hidden = lite ? 512 : 640;
    constexpr int inner = gu ? embd : hidden, width = gu ? 2 * hidden : embd;
    constexpr int parts = Parts ? Parts : lite ? (gu ? 8 : 4) : (gu ? 4 : 1);
    constexpr int rowbytes = Type == 10 ? inner / 256 * 84 :
                             Type == 11 ? inner / 256 * 110 :
                             Type == 23 ? inner / 256 * sizeof(block_iq4_xs) :
                             Type == 12 ? inner / 256 * sizeof(block_q4_K) :
                             Type == 13 ? inner / 256 * sizeof(block_q5_K) :
                             Type == 14 ? inner / 256 * sizeof(block_q6_K) :
                             Type == 16 ? 660 : Type == 22 ? 820 : Type == 29 ? 560 : 180;
    constexpr int subgroups = Parallel && lite ? parts : 4;
    int off[16]{}, count = 0;
    if constexpr (std::is_same_v<Work, DeviceBatch>) {
        static_assert((Tiles == 4 || Tiles == 8) && !Parallel);
        count = batch.capacity;
    } else {
        for (int i = 0; i < batch.count; ++i) {
            off[i] = count;
            count += (batch.experts[i].rows + Tiles * 8 - 1) / (Tiles * 8);
        }
    }
    int tiles = (width / 16) * count;
    size_t groups = Parallel ? tiles : (tiles + subgroups - 1) / subgroups;
    strata::kprof::kp(q, __FILE__, gu ? "expert_gate_up" : "expert_down", __LINE__)->submit([&](sycl::handler &cgh) {
        static_assert(!block_gate || (!Parallel && (width / 16) % subgroups == 0));
        constexpr int scratch = block_gate ? subgroups / 2 * Tiles * 128 : Parallel ? (parts - 1) * Tiles * 128 : 1;
        sycl::local_accessor<float, 1> partial(scratch, cgh);
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
        cgh.parallel_for(sycl::nd_range<1>{groups * subgroups * 16, subgroups * 16}, props,
                         [partial, batch, off, tiles](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
#ifdef __SYCL_DEVICE_ONLY__
                             using namespace cute::intel;
                             using Dot = cute::XE_8x16x16_F32F16F16F32_TT;
                             const auto sg = it.get_sub_group();
                             int sid = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
                             const int start_tile = Parallel ? int(it.get_group(0)) : int(it.get_group(0)) * subgroups + sid;
                             auto run_tile = [&](int tile) {
                             const int ft = tile % (width / 16);
                             int tt = tile / (width / 16), token;
                             if constexpr (std::is_same_v<Work, DeviceBatch>) {
                                 if (tt >= *batch.tile_count) return;
                             }
                             constexpr bool fixed = std::is_same_v<Work, PanelBatch>;
                             using SelectedExpert = std::conditional_t<BlockRead || fixed, const Expert, const Expert&>;
                             SelectedExpert e = [&]() -> SelectedExpert {
                                 if constexpr (std::is_same_v<Work, DeviceBatch>) {
                                     const auto work = batch.tiles[tt];
                                     token = work.row;
                                     return batch.experts[work.expert];
                                 } else if constexpr (fixed) {
                                     const Expert selected = panel_expert(batch, off, tt);
                                     token = tt * 8 * Tiles;
                                     return selected;
                                 } else {
                                     int ei = 0;
                                     while (ei + 1 < batch.count && off[ei + 1] <= tt) ++ei;
                                     token = (tt - off[ei]) * 8 * Tiles;
                                     return batch.experts[ei];
                                 }
                             }();
                             int feature = ft * 16 + lane;
                             const bool up = block_gate ? (ft & 1) : (feature & 1);
                             const int output = block_gate ? ft / 2 * 16 + lane : feature / 2;
                             const uint8_t* matrix = gu ? (up ? e.up : e.gate) : e.down;
                             const uint8_t* row = matrix + (gu ? output : feature) * rowbytes;
                             const auto load_weight = [&](int k) {
                                 return sycl::bit_cast<int8>(weights<Type, Table>(row, k));
                             };
                             const uint16_t *input = gu ? e.x : e.hidden;
                             int partitions = parts, span = inner / parts;
                             float8 total[Tiles]{};
                             for (int pass = 0; pass < (Parallel ? 1 : partitions); ++pass) {
                                 const int part = Parallel ? sid : pass;
                                 float8 acc[Tiles]{};
                                 auto accumulate = [&](int k, int8 b) {
                                     if constexpr (!BlockRead) {
                                         short8 a[Tiles];
                                         coord_t ac{};
                                         ac[0] = k;
                                         ac[1] = token;
                                         constexpr int rows = Tiles == 8 ? 32 : 8 * Tiles;
                                         cute::detail::XeSubgroup2DBlockLoad<2, 16, rows, 1>{}(
                                             input, inner * 2, e.rows, inner * 2, ac, reinterpret_cast<uint16_t *>(a));
                                         if constexpr (Tiles == 8) {
                                             ac[1] += 32;
                                             cute::detail::XeSubgroup2DBlockLoad<2, 16, 32, 1>{}(
                                                 input, inner * 2, e.rows, inner * 2, ac, reinterpret_cast<uint16_t *>(a + 4));
                                         }
#pragma unroll
                                         for (int j = 0; j < Tiles; ++j)
                                             Dot::fma(acc[j], a[j], b, acc[j]);
                                     }
                                 };
                                 constexpr int step = block_gate ? 256 : BlockRead ? 64 : (Type == 23 || KPair) ? 32 : 16;
                                 static_assert(!BlockRead || (inner / parts) % step == 0);
                                 if constexpr (BlockRead && Type == 12 && Tiles == 8) {
                                     static_assert(parts == 1);
                                     // Reuse the header across all four band pairs and the weights
                                     // across both input tiles. Each row keeps the original K order.
                                     for (int start = part * span; start < (part + 1) * span; start += 256) {
                                         const auto header = q4_down_header(e, ft * 16, start);
                                         for (int k = start; k < sycl::min(start + 256, (part + 1) * span); k += 64)
                                             q4_down_project<Tiles>(e, ft * 16, token, k, header, acc);
                                     }
                                 } else {
                                     for (int k = part * span; k < (part + 1) * span; k += step) {
                                         if constexpr (block_gate && (Type == 10 || Type == 11)) {
                                             k_gate_block<Type>(e, matrix, output, token, k, acc);
                                         } else if constexpr (block_gate) {
                                             iq4_gate_block<Tiles>(e, matrix, output, lane, token, k, acc);
                                         } else if constexpr (BlockRead) {
                                             static_assert(Type == 12);
                                             if constexpr (parts > 1)
                                                 q4_down_project(e, ft * 16, token, k, q4_down_header(e, ft * 16, k), acc);
                                             else
                                                 q4_down_pair(e, feature, lane, token, k, acc);
                                         } else if constexpr (Type == 23) {
                                             sycl::int8 lo, hi;
                                             iq4_band(row, k, lo, hi);
                                             accumulate(k, sycl::bit_cast<int8>(lo));
                                             accumulate(k + 16, sycl::bit_cast<int8>(hi));
                                         } else if constexpr (KPair) {
                                             const auto lo = load_weight(k);
                                             const auto hi = load_weight(k + 16);
                                             // Load two adjacent K operands in one message, keeping
                                             // the original order of the two DPAS accumulations.
                                             auto project = [&]<int Count>(int first) {
                                                 short8 a[2][Count];
                                                 coord_t ac{};
                                                 ac[0] = k;
                                                 ac[1] = token + first * 8;
                                                 cute::detail::XeSubgroup2DBlockLoad<2, 16, 8 * Count, 2>{}(
                                                     input, inner * 2, e.rows, inner * 2, ac,
                                                     reinterpret_cast<uint16_t *>(a));
#pragma unroll
                                                 for (int j = 0; j < Count; ++j) {
                                                     auto& dst = acc[first + j];
                                                     Dot::fma(dst, a[0][j], lo, dst);
                                                     Dot::fma(dst, a[1][j], hi, dst);
                                                 }
                                             };
                                             if constexpr (Tiles <= 4) project.template operator()<Tiles>(0);
                                             else {
                                                 project.template operator()<4>(0);
                                                 project.template operator()<Tiles - 4>(4);
                                             }
                                         } else {
                                             accumulate(k, load_weight(k));
                                         }
                                     }
                                 }
#pragma unroll
                                 for (int j = 0; j < Tiles; ++j) {
                                     if (!pass)
                                         total[j] = acc[j];
                                     else
                                         total[j] += acc[j];
                                 }
                             }
                             if constexpr (Parallel) {
                                 if (sid)
#pragma unroll
                                     for (int j = 0; j < Tiles; ++j)
#pragma unroll
                                         for (int i = 0; i < 8; ++i)
                                             partial[(((sid - 1) * Tiles + j) * 8 + i) * 16 + lane] = total[j][i];
                                 it.barrier(sycl::access::fence_space::local_space);
                                 if (sid)
                                     return;
#pragma unroll
                                 for (int p = 1; p < parts; ++p)
#pragma unroll
                                     for (int j = 0; j < Tiles; ++j)
#pragma unroll
                                         for (int i = 0; i < 8; ++i)
                                             total[j][i] += partial[(((p - 1) * Tiles + j) * 8 + i) * 16 + lane];
                             }
                             if constexpr (block_gate) {
                                 if (up)
#pragma unroll
                                     for (int j = 0; j < Tiles; ++j)
#pragma unroll
                                         for (int i = 0; i < 8; ++i)
                                             partial[((sid / 2 * Tiles + j) * 8 + i) * 16 + lane] = total[j][i];
                                 it.barrier(sycl::access::fence_space::local_space);
                                 if (up) return;
                             }
#pragma unroll
                             for (int j = 0; j < Tiles; ++j) {
                                 const int row = token + j * 8;
                                 if constexpr (BlockRead && Type == 12) {
                                     // The complete tile maps to eight adjacent FP32 output rows.
                                     if (row + 8 <= e.rows && (reinterpret_cast<uintptr_t>(e.output) & 63) == 0) {
                                         coord_t coord{};
                                         coord[0] = ft * 16;
                                         coord[1] = row;
                                         cute::detail::XeSubgroup2DBlockStore<4, 16, 8, 1>{}(
                                             e.output, width * 4, e.rows, width * 4, coord,
                                             reinterpret_cast<uint32_t*>(&total[j]));
                                         continue;
                                     }
                                 }
#pragma unroll
                                 for (int i = 0; i < 8; ++i) {
                                     const int r = row + i;
                                     if (r >= e.rows)
                                         continue;
                                     float g = total[j][i];
                                     if constexpr (gu) {
                                         const float u = block_gate ? partial[((sid / 2 * Tiles + j) * 8 + i) * 16 + lane]
                                                                    : sycl::select_from_group(sg, g, lane ^ 1);
                                         if (block_gate || !(lane & 1)) {
                                             float v = g / (1.f + sycl::native::exp(-g)) * u;
                                             e.hidden[r * hidden + output] = sycl::bit_cast<uint16_t>(sycl::half(
                                                 sycl::isnan(v) ? v : sycl::clamp(v, -65504.f, 65504.f)));
                                         }
                                     } else {
                                         e.output[r * width + feature] = g;
                                     }
                                 }
                             }
                             };
                             if (start_tile < tiles) run_tile(start_tile);

#endif
                         });
    });
}
template <int Type> void gate_dispatch(sycl::queue &q, const Batch &b, int v) {
    if (v == 0)
        multiply<Type, 2, true, false>(q, b);
    else if (v == 1)
        multiply<Type, 4, true, false>(q, b);
    else
        multiply<Type, 4, false, true>(q, b);
}
} // namespace
int layout(int type, int count, int max_rows) {
    if (count < 2 || count > 16 || max_rows < 1 || max_rows > 32)
        return -1;
    if (type == 22) {
        if (count == 2)
            return 1;
        if (count >= 7 && count <= 10)
            return 3;
        if (max_rows > 8)
            return -1;
    } else if (type != 16 && type != 29)
        return -1;
    if (count <= 3)
        return max_rows <= 16 ? 0 : 1;
    return max_rows <= 16 && count != 8 ? 0 : 3;
}
void gate(sycl::queue &q, const Batch &b, int type, int v) {
    if (type == 16)
        gate_dispatch<16>(q, b, v);
    else if (type == 22)
        gate_dispatch<22>(q, b, v);
    else
        gate_dispatch<29>(q, b, v);
    static std::once_flag announced;
    std::call_once(announced, [] {
        if (std::getenv("STRATA_TRACE")) std::fputs("strata trace: TLA direct expert gate/up submitted\n", stderr);
    });
}
void down(sycl::queue &q, const Batch &b, int v) {
    if (v == 0)
        multiply<42, 2, false, false>(q, b);
    else
        multiply<42, 4, false, false>(q, b);
    static std::once_flag announced;
    std::call_once(announced, [] {
        if (std::getenv("STRATA_TRACE")) std::fputs("strata trace: TLA direct expert down submitted\n", stderr);
    });
}

static int qwen4_gate_tiles_per_wave(const sycl::device& device) {
    thread_local std::optional<std::pair<sycl::device, int>> cached;
    if (!cached || cached->first != device) {
        namespace intel_info = sycl::ext::intel::info::device;
        int tiles = 0;
        if (device.has(sycl::aspect::ext_intel_gpu_eu_count) &&
            device.has(sycl::aspect::ext_intel_gpu_hw_threads_per_eu)) {
            const auto eus = device.get_info<intel_info::gpu_eu_count>();
            const auto threads = device.get_info<intel_info::gpu_hw_threads_per_eu>();
            // Each token tile uses 64 SIMD16 subgroups across gate and up.
            // A 256-GRF subgroup occupies two hardware thread slots.
            tiles = int(eus * threads / (2 * 64));
        }
        cached.emplace(device, tiles);
    }
    return cached->second;
}

// The reference FP16 GEMM changes split-K at 32 and 64 expert rows. Keep
// uniform row classes in each submission and sum its FP32 partials in order.
template<int Type, bool BlockRead = false, class Work>
void multiply_qwen4(sycl::queue& q, const Work& b, int reference_rows) {
    constexpr int small_parts = Type == 23 ? 8 : 4;
    const int rows = reference_rows ? reference_rows : b.experts[0].rows;
    // Small gate/up batches leave much of the device idle. Give each of the
    // reference GEMM's K partitions a subgroup, then add the partials in order.
    if constexpr (Type == 23) {
        if (b.count <= 4) {
            int row_tiles = 0;
            for (int i = 0; i < b.count; ++i) row_tiles += (b.experts[i].rows + 31) / 32;
            if (row_tiles <= 4) {
                if (rows > 64) multiply<23, 4, true, false, 2>(q, b);
                else if (rows > 32) multiply<23, 4, true, false, 4>(q, b);
                else multiply<23, 4, true, false, 8>(q, b);
                return;
            }
        }
    }
    if constexpr (Type == 23 && BlockRead) {
        if (b.count >= 8 && rows > 32) {
            if (rows > 64) multiply<23, 8, false, false, 2, true>(q, b);
            else multiply<23, 6, false, false, 4, true>(q, b);
            return;
        }
        if (b.count >= 8) {
            const int per_wave = qwen4_gate_tiles_per_wave(q.get_device());
            if (per_wave > 0) {
                int tiles32 = 0, tiles48 = 0;
                for (int i = 0; i < b.count; ++i) {
                    tiles32 += (b.experts[i].rows + 31) / 32;
                    tiles48 += (b.experts[i].rows + 47) / 48;
                }
                const int waves32 = (tiles32 + per_wave - 1) / per_wave;
                const int waves48 = (tiles48 + per_wave - 1) / per_wave;
                // Use the wider tile only across the wave boundaries where
                // the larger workgroup workload paid off in device traces.
                if (waves48 < waves32 && waves32 <= 3) {
                    multiply<23, 6, false, false, 8, true>(q, b);
                    return;
                }
            }
        }
    }
    if constexpr (Type == 12 && BlockRead) {
        if (b.count >= 8 && rows > 64) {
            multiply<12, 8, false, false, 1, true>(q, b);
            return;
        }
    }
    if (rows > 64) multiply<Type, 4, false, false, small_parts / 4, BlockRead>(q, b);
    else if (rows > 32) multiply<Type, 4, false, false, small_parts / 2, BlockRead>(q, b);
    else if (b.count >= 8) multiply<Type, 4, false, false, 0, BlockRead>(q, b);
    else multiply<Type, 2, false, false, 0, BlockRead>(q, b);
}
void gate_qwen4(sycl::queue& q, const Batch& b, int reference_rows) {
    for (int i = 0; i < b.count; ++i) {
        const auto& e = b.experts[i];
        if ((reinterpret_cast<uintptr_t>(e.gate) | reinterpret_cast<uintptr_t>(e.up)) % 64 != 0) {
            multiply_qwen4<23>(q, b, reference_rows);
            return;
        }
    }
    multiply_qwen4<23, true>(q, b, reference_rows);
}
void gate_qwen4_wide(sycl::queue& q, const Batch& b) {
    int max_rows = 0;
    for (int i = 0; i < b.count; ++i)
        max_rows = std::max(max_rows, b.experts[i].rows);
    if (max_rows <= 144)
        multiply<23, 6, false, false, 1, true>(q, b);
    else
        multiply<23, 8, false, false, 1, true>(q, b);
}
void down_qwen4(sycl::queue &q, const Batch &b, int reference_rows) {
    for (int i = 0; i < b.count; ++i) {
        if (reinterpret_cast<uintptr_t>(b.experts[i].down) % 64 != 0) {
            multiply_qwen4<12>(q, b, reference_rows);
            return;
        }
    }
    multiply_qwen4<12, true>(q, b, reference_rows);
}

// The reference panel length controls partition count, even for merged
// panels. The 48-row gate tile keeps the descriptor in registers on Xe2.
template <int Type>
static void gate_panels(sycl::queue& q, const PanelBatch& b, int rows) {
    static_assert(Type == 10 || Type == 11);
    if (rows <= 32) multiply<Type, 4, false, false, 8, true>(q, b);
    else if (rows <= 64) multiply<Type, 6, false, false, 4, true>(q, b);
    else multiply<Type, 6, false, false, 2, true>(q, b);
}
void gate_kq(sycl::queue& q, const Batch& b, int type, int rows) {
    if (type == 10) gate_panels<10>(q, PanelBatch{b}, rows);
    else gate_panels<11>(q, PanelBatch{b}, rows);
}
void down_kq(sycl::queue& q, const Batch& b, int type, int rows) {
    const PanelBatch panels{b};
    if (type == 12) {
        for (int i = 0; i < b.count; ++i) {
            if (reinterpret_cast<uintptr_t>(b.experts[i].down) % 64 != 0)
                return multiply_qwen4<12>(q, panels, rows);
        }
        return multiply_qwen4<12, true>(q, panels, rows);
    }
    if (rows <= 32) multiply<23, 4, false, false, 4, false, PanelBatch, false>(q, panels);
    else if (rows <= 64) multiply<23, 4, false, false, 2, false, PanelBatch, false>(q, panels);
    else multiply<23, 8, false, false, 1, false, PanelBatch, false>(q, panels);
}
DeviceBatch group_qwen4(sycl::queue& q, const Qwen4Blobs& blobs, size_t up_offset, size_t down_offset,
                   const int32_t* ids, const uint16_t* input, uint16_t* sorted_input, uint16_t* hidden,
                   float* output, int32_t* slots, int tokens, void* workspace, size_t bytes, int64_t* resident_groups) {
    constexpr int experts = 256, k = 8, width = 2048, ff = 512;
    const int tile = tokens >= 2048 ? 64 : 32;
    const int entries = tokens * k;
    const int capacity = (entries + tile - 1) / tile + experts - 1;
    const size_t need = experts * sizeof(Expert) + capacity * sizeof(ExpertTile) + (experts + 1) * sizeof(int);
    if (!workspace || bytes < need) return {};
    auto* desc = static_cast<Expert*>(workspace);
    auto* tiles = reinterpret_cast<ExpertTile*>(desc + experts);
    auto* count = reinterpret_cast<int*>(tiles + capacity);
    auto* tile_count = count + experts;
    using Atomic = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>;
    q.memset(count, 0, experts * sizeof(int));
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->parallel_for(sycl::range<1>(entries), [=](sycl::id<1> i) {
        Atomic(count[ids[i]]).fetch_add(1);
    });
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->parallel_for(sycl::nd_range<1>{experts, experts}, [=](sycl::nd_item<1> it) {
        const int e = it.get_local_linear_id();
        const int rows = count[e], nt = (rows + tile - 1) / tile;
        const int begin = sycl::exclusive_scan_over_group(it.get_group(), rows, sycl::plus<int>());
        const int first = sycl::exclusive_scan_over_group(it.get_group(), nt, sycl::plus<int>());
        const auto* blob = blobs.cache + size_t(blobs.cache_lines[e]) * 64;
        desc[e] = {sorted_input + begin * width, blob, blob + up_offset, blob + down_offset,
                   hidden + begin * ff, output + size_t(begin) * width, rows};
        for (int j = 0; j < nt; ++j) tiles[first + j] = {e, j * tile};
        count[e] = begin;
        const int active = sycl::reduce_over_group(it.get_group(), int(rows != 0), sycl::plus<int>());
        if (e == experts - 1) {
            *tile_count = first + nt;
            *resident_groups += active;
        }
    });
    using Block = sycl::vec<uint32_t, 8>;
    constexpr size_t lanes = 128;
    static_assert(width / 16 == lanes);
    strata::kprof::kp(q, __FILE__, "expert_group_gather", __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> destinations(k, h);
        h.parallel_for(sycl::nd_range<1>{size_t(tokens) * lanes, lanes},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int token = it.get_group(0), lane = it.get_local_id(0);
                if (lane < k) {
                    const int entry = token * k + lane;
                    const int idx = ids[entry];
                    slots[entry] = destinations[lane] = Atomic(count[idx]).fetch_add(1);
                }
                it.barrier(sycl::access::fence_space::local_space);
                const Block value = reinterpret_cast<const Block*>(input)[token * lanes + lane];
                auto* out = reinterpret_cast<Block*>(sorted_input);
#pragma unroll
                for (int j = 0; j < k; ++j) out[destinations[j] * lanes + lane] = value;
            });
    });
    return {desc, tiles, tile_count, capacity, tile};
}
template<int Type, bool Gate>
void project_k_quant(sycl::queue& q, const DeviceBatch& plan) {
    if (plan.tile_rows == 64)
        multiply<Type, 8, false, false, 1, false, DeviceBatch, Gate, true>(q, plan);
    else
        multiply<Type, 4, false, false, 1, false, DeviceBatch, Gate, true>(q, plan);
}

void gate_qwen4_k(sycl::queue& q, const DeviceBatch& plan, int type) {
    if (type == 12) project_k_quant<12, true>(q, plan);
    else project_k_quant<13, true>(q, plan);
}
void down_qwen4_k(sycl::queue& q, const DeviceBatch& plan, int type) {
    if (type == 13) project_k_quant<13, false>(q, plan);
    else project_k_quant<14, false>(q, plan);
}
void gate_qwen4(sycl::queue& q, const DeviceBatch& plan) {
    if (plan.tile_rows == 64) multiply<23, 8, false, false, 1, true>(q, plan);
    else multiply<23, 4, false, false, 1, true>(q, plan);
}
void down_qwen4(sycl::queue& q, const DeviceBatch& plan) {
    if (plan.tile_rows == 64) multiply<12, 8, false, false, 1, true>(q, plan);
    else multiply<12, 4, false, false, 1, true>(q, plan);
}
} // namespace strata::prefill::bmg_direct
