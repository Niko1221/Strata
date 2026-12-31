#pragma once
// block_check_sm120.hpp — reads single weights out of one weight block, field by field, the way the kernels of this pack understand the formats.
//
// Plain C++17 for the host, no CUDA. Its purpose is the comparison with your own loader before the first use of a kernel:
//
//   namespace chk = strata::cuda::sm120::check;
//   const chk::Book book{magnitudes, unit, levels};               // the tables that are also given to iq::register_book() / register_levels()
//   int bad = chk::first_difference(chk::BlockFormat::IQ2_XXS, block_bytes, book, weights_from_your_loader);
//   // -1: all weights of the block agree. Otherwise: the index of the first weight that differs, so a field is stored in another order.
//
// Take a block whose fields differ from each other (any block of a real file will do), and one block of every format that you use.
//
// Every field is described by the number of its first bit in the block: bit 8 * b + i is bit i of byte b, least significant first.

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::cuda::sm120::check {

enum class BlockFormat : unsigned char { Q4_0, Q8_0, Q4_K, Q6_K, IQ4_XS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, MXFP4, BF16, F32 };

struct BlockInfo {
    const char* name;
    int bytes, weights;
    int codes, weights_per_code;  // codebook formats only
};

inline BlockInfo block_info(BlockFormat f) {
    switch (f) {
        case BlockFormat::Q4_0: return {"Q4_0", 18, 32, 0, 0};
        case BlockFormat::Q8_0: return {"Q8_0", 34, 32, 0, 0};
        case BlockFormat::Q4_K: return {"Q4_K", 144, 256, 0, 0};
        case BlockFormat::Q6_K: return {"Q6_K", 210, 256, 0, 0};
        case BlockFormat::IQ4_XS: return {"IQ4_XS", 136, 256, 0, 0};
        case BlockFormat::IQ2_XXS: return {"IQ2_XXS", 66, 256, 256, 8};
        case BlockFormat::IQ2_XS: return {"IQ2_XS", 74, 256, 512, 8};
        case BlockFormat::IQ2_S: return {"IQ2_S", 82, 256, 1024, 8};
        case BlockFormat::IQ3_XXS: return {"IQ3_XXS", 98, 256, 256, 4};
        case BlockFormat::IQ3_S: return {"IQ3_S", 110, 256, 512, 4};
        case BlockFormat::BF16: return {"BF16", 2, 1, 0, 0};
        case BlockFormat::F32: return {"F32", 4, 1, 0, 0};
        default: return {"MXFP4", 17, 32, 0, 0};
    }
}

// Runtime tables: magnitudes[code * weights_per_code + j] and the constant factor of the format; levels[16] for IQ4_XS.
struct Book {
    const std::uint8_t* magnitudes = nullptr;
    double unit = 1.0;
    const std::int8_t* levels = nullptr;
};

inline std::uint32_t read_bits(const std::uint8_t* block, int first, int count) {
    std::uint32_t v = 0;
    for (int i = 0; i < count; ++i) v |= static_cast<std::uint32_t>((block[(first + i) / 8] >> ((first + i) % 8)) & 1) << i;
    return v;
}
inline int read_int8(const std::uint8_t* block, int byte) {
    const int v = block[byte];
    return v < 128 ? v : v - 256;
}

// IEEE binary16 to double, all codes.
inline double half_value(std::uint32_t h) {
    const int e = static_cast<int>((h >> 10) & 31), m = static_cast<int>(h & 1023);
    const double a = e == 31 ? (m != 0 ? std::nan("") : HUGE_VAL) : e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25);
    return (h & 0x8000u) != 0 ? -a : a;
}
// E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
inline double fp4_code_value(std::uint32_t c) {
    const double table[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8u) != 0 ? -table[c & 7u] : table[c & 7u];
}

// The raw fields of weight i. scale and min are the integers stored for the weight's sub-block.
struct Fields {
    std::uint32_t code = 0;  // codebook index, or the weight's own integer code
    int j = 0;               // position inside the codebook entry
    bool negative = false;
    int scale = 0, min = 0;
};

inline Fields read_fields(BlockFormat f, const std::uint8_t* x, int i) {
    Fields r;
    // Seven stored signs, and an eighth that makes the number of negative weights in the group of eight even.
    const auto sign7 = [&](int first) {
        const int j = i % 8;
        if (j < 7) return read_bits(x, first + j, 1) != 0;
        int ones = 0;
        for (int b = 0; b < 7; ++b) ones += static_cast<int>(read_bits(x, first + b, 1));
        return ones % 2 != 0;
    };
    switch (f) {
        case BlockFormat::Q4_0: r.code = read_bits(x, 16 + 8 * (i % 16) + 4 * (i / 16), 4); break;
        case BlockFormat::MXFP4: r.code = read_bits(x, 8 + 8 * (i % 16) + 4 * (i / 16), 4); break;
        case BlockFormat::Q8_0: r.code = read_bits(x, 16 + 8 * i, 8); break;
        case BlockFormat::BF16: r.code = read_bits(x, 0, 16); break;
        case BlockFormat::F32: r.code = read_bits(x, 0, 32); break;
        case BlockFormat::Q4_K: {
            const int s = i / 32, t = s % 4;
            r.code = read_bits(x, 8 * (16 + 32 * (i / 64) + i % 32) + 4 * (s % 2), 4);
            if (s < 4) {
                r.scale = static_cast<int>(read_bits(x, 32 + 8 * t, 6));
                r.min = static_cast<int>(read_bits(x, 64 + 8 * t, 6));
            } else {
                r.scale = static_cast<int>(read_bits(x, 96 + 8 * t, 4) + 16 * read_bits(x, 38 + 8 * t, 2));
                r.min = static_cast<int>(read_bits(x, 100 + 8 * t, 4) + 16 * read_bits(x, 70 + 8 * t, 2));
            }
            break;
        }
        case BlockFormat::Q6_K: {
            const int half = i / 128, part = i % 128 / 32, k = i % 32;
            r.code = read_bits(x, 8 * (64 * half + 32 * (part % 2) + k) + 4 * (part / 2), 4) + 16 * read_bits(x, 8 * (128 + 32 * half + k) + 2 * part, 2);
            r.scale = read_int8(x, 192 + i / 16);
            break;
        }
        case BlockFormat::IQ4_XS: {
            const int s = i / 32, k = i % 32;
            r.code = read_bits(x, 8 * (8 + 16 * s + k % 16) + 4 * (k / 16), 4);
            r.scale = static_cast<int>(read_bits(x, 32 + 4 * s, 4) + 16 * read_bits(x, 16 + 2 * s, 2)) - 32;
            break;
        }
        case BlockFormat::IQ2_XXS: {
            const int group = 16 + 64 * (i / 32), k = i % 32 / 8;
            r.code = read_bits(x, group + 8 * k, 8);
            r.negative = sign7(group + 32 + 7 * k);
            r.scale = static_cast<int>(read_bits(x, group + 60, 4));
            r.j = i % 8;
            break;
        }
        case BlockFormat::IQ2_XS:
            r.code = read_bits(x, 16 + 16 * (i / 8), 9);
            r.negative = sign7(16 + 16 * (i / 8) + 9);
            r.scale = static_cast<int>(read_bits(x, 8 * 66 + 4 * (i / 16), 4));
            r.j = i % 8;
            break;
        case BlockFormat::IQ2_S:
            r.code = read_bits(x, 16 + 8 * (i / 8), 8) + 256 * read_bits(x, 8 * 66 + 2 * (i / 8), 2);
            r.negative = read_bits(x, 8 * 34 + i, 1) != 0;
            r.scale = static_cast<int>(read_bits(x, 8 * 74 + 4 * (i / 16), 4));
            r.j = i % 8;
            break;
        case BlockFormat::IQ3_XXS: {
            const int tail = 8 * 66 + 32 * (i / 32);
            r.code = read_bits(x, 16 + 8 * (i / 4), 8);
            r.negative = sign7(tail + 7 * (i % 32 / 8));
            r.scale = static_cast<int>(read_bits(x, tail + 28, 4));
            r.j = i % 4;
            break;
        }
        case BlockFormat::IQ3_S:
            r.code = read_bits(x, 16 + 8 * (i / 4), 8) + 256 * read_bits(x, 8 * 66 + i / 4, 1);
            r.negative = read_bits(x, 8 * 74 + i, 1) != 0;
            r.scale = static_cast<int>(read_bits(x, 8 * 106 + 4 * (i / 32), 4));
            r.j = i % 4;
            break;
    }
    return r;
}

struct Weight {
    double value;
    double size;  // |value|, except for Q4_K: the sum of the magnitudes of its two terms, to which rounding errors have to be compared
};

inline Weight read_weight(BlockFormat f, const std::uint8_t* x, const Book& book, int i) {
    const Fields r = read_fields(f, x, i);
    const auto single = [](double v) { return Weight{v, std::fabs(v)}; };
    switch (f) {
        case BlockFormat::Q4_0: return single(half_value(read_bits(x, 0, 16)) * (static_cast<int>(r.code) - 8));
        case BlockFormat::Q8_0: return single(half_value(read_bits(x, 0, 16)) * read_int8(x, 2 + i));
        case BlockFormat::Q4_K: {
            const double a = half_value(read_bits(x, 0, 16)) * r.scale * r.code, b = half_value(read_bits(x, 16, 16)) * r.min;
            return {a - b, std::fabs(a) + std::fabs(b)};
        }
        case BlockFormat::Q6_K: return single(half_value(read_bits(x, 8 * 208, 16)) * r.scale * (static_cast<int>(r.code) - 32));
        case BlockFormat::IQ4_XS: return single(half_value(read_bits(x, 0, 16)) * r.scale * book.levels[r.code]);
        case BlockFormat::BF16:
        case BlockFormat::F32: {
            const std::uint32_t bits = f == BlockFormat::BF16 ? r.code << 16 : r.code;
            float v;
            std::memcpy(&v, &bits, 4);
            return single(v);
        }
        case BlockFormat::MXFP4: return single(x[0] == 255 ? std::nan("") : std::ldexp(fp4_code_value(r.code), x[0] - 127));
        default: {
            const double m = book.magnitudes[static_cast<int>(r.code) * block_info(f).weights_per_code + r.j];
            const double v = half_value(read_bits(x, 0, 16)) * book.unit * (2 * r.scale + 1) * m;
            return single(r.negative ? -v : v);
        }
    }
}

// Compares one block with the weights that another decoder found. Returns -1 if all agree within `tolerance` relative to the weight.
inline int first_difference(BlockFormat f, const std::uint8_t* block, const Book& book, const float* weights, double tolerance = 1e-6) {
    for (int i = 0; i < block_info(f).weights; ++i) {
        const Weight w = read_weight(f, block, book, i);
        if (!(std::fabs(w.value - static_cast<double>(weights[i])) <= tolerance * w.size)) return i;
    }
    return -1;
}

}  // namespace strata::cuda::sm120::check
