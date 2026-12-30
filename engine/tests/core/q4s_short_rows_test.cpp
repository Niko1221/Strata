// Compare the short-row specialization with the general AVX2 implementation on identical data.
#include "q4_codec.hpp"
#include "q4s_cpu_kern.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    using namespace strata::q4lite;
    using strata::kernels::cpu::q4s::avx2_dot_rows;
    if (!strata::kernels::cpu::cpu_avx2_ok()) return 77;
    cpu::Rdna23Tables tables{};
    uint8_t book[2048]{};
    build_e8p_codebook(book);
    std::memcpy(tables.e8p_u64, book, sizeof(book));
    for (int i = 0; i < 256; ++i) tables.div255[i] = float(i) / 255;

    constexpr int stride = 2101, max_tokens = 16, blocks = 2048;
    alignas(64) float x[max_tokens][2048];
    const float* inputs[max_tokens];
    std::mt19937 rng(1592);
    std::vector<float> reference(stride * max_tokens), actual(reference.size());
    int cases = 0;
    for (int code : {3, 4, 5, 7}) {
        const int bytes = sb_bytes(code);
        for (int nb : {1, 2, 8}) {
            const int rows = blocks / nb;
            std::vector<uint8_t> weights(bytes * blocks + 5);
            auto* w = weights.data() + 5; // Deliberately unaligned.
            for (int i = 0; i < blocks; ++i) {
                auto* block = w + i * bytes;
                uint16_t scale = (i * 179) % 0x7bff;
                if (i % 211 == 0) scale = 0x8000;
                if (i % 131 == 0) scale = 0x7bff;
                std::memcpy(block, &scale, sizeof(scale));
                for (int p = 2; p < bytes; ++p) block[p] = uint8_t(i <= 2 ? (i ? 255 : 0) : rng());
                if (code == 7) {
                    for (int pair = 0; pair < 32; ++pair) {
                        const uint16_t value = i * 32 + pair;
                        std::memcpy(block + 6 + 2 * pair, &value, sizeof(value));
                    }
                }
            }
            // Activate one lane group at a time. Then cover signed zero, subnormals and offsets.
            for (int pattern = 0; pattern < 12; ++pattern) {
                for (int t = 0; t < max_tokens; ++t) {
                    inputs[t] = x[t];
                    for (int p = 0; p < 2048; ++p) {
                        if (pattern < 8)
                            x[t][p] = p % 256 / 32 == pattern ? std::ldexp(float((t + p) % 17 - 8), -(p % 8)) : 0.f;
                        else if (pattern == 8)
                            x[t][p] = (p + t) & 1 ? 0.f : -0.f;
                        else if (pattern == 9)
                            x[t][p] = std::ldexp(float(int(rng() % 129) - 64), -146);
                        else
                            x[t][p] = float(int(rng() % 65536) - 32768) / 16384.f;
                    }
                }
                for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
                    const int begin = pattern == 11 ? 7 : 0;
                    const int end = pattern == 11 ? rows - 3 : rows;
                    const int offset = pattern == 11 ? 5 : 0;
                    auto run = [&](std::vector<float>& out, bool short_rows) {
                        std::fill(out.begin(), out.end(), -133.25f);
                        avx2_dot_rows(code, bytes, sk_half(code), w, begin, end, nb, inputs, tokens, tables,
                                      book, out.data() + 3, stride, offset, short_rows);
                    };
                    run(reference, false);
                    run(actual, true);
                    if (std::memcmp(reference.data(), actual.data(), reference.size() * sizeof(float))) {
                        std::fprintf(stderr, "Mismatch code %d blocks %d pattern %d tokens %d\n",
                                     code, nb, pattern, tokens);
                        return 1;
                    }
                    ++cases;
                }
            }
        }
    }
    std::printf("PASS %d Q4S AVX2 short-row comparisons\n", cases);
}
