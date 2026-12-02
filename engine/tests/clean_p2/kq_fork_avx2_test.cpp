// Retained single-token kernels must agree with the upstream multi-token route.
// In particular, exercise the odd Q4_K row tail that calls kqd::q4k_dot.
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "../../src/kernels/cpu/kq_dots_avx2.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = strata::kernels::cpu;

int main() {
    std::mt19937 rng(777);
    int checked = 0;
    for (int type : {12, 8}) {
        const int elems = type == 12 ? 256 : 32;
        const int wb = type == 12 ? 144 : 34;
        const int ab = type == 12 ? 292 : 34;
        for (int nb : {1, 2, 7, 64, 65}) {
            for (int rows : {1, 2, 3, 5}) {
                const size_t row_bytes = size_t(nb) * wb;
                // Deliberately avoid SIMD alignment; block strides need only natural alignment.
                std::vector<uint8_t> weights(2 * rows * row_bytes + 4);
                std::vector<uint8_t> activation(size_t(nb) * ab + 4);
                uint8_t* w = weights.data() + 4;
                uint8_t* a = activation.data() + 4;
                for (auto& b : weights) b = uint8_t(rng());
                for (auto& b : activation) b = uint8_t(rng());
                for (int r = 0; r < 2 * rows; ++r) {
                    for (int b = 0; b < nb; ++b) {
                        uint8_t* block = w + size_t(r) * row_bytes + b * wb;
                        const uint16_t d = uint16_t(0x1800 + rng() % 0x400);
                        std::memcpy(block, &d, 2);
                        if (type == 12) {
                            const uint16_t dm = uint16_t(0x1000 + rng() % 0x400);
                            std::memcpy(block + 2, &dm, 2);
                        }
                    }
                }
                for (int b = 0; b < nb; ++b) {
                    uint8_t* block = a + b * ab;
                    if (type == 12) {
                        const float d = 0.0001f * float(1 + rng() % 16);
                        std::memcpy(block, &d, 4);
                        for (int g = 0; g < 16; ++g) {
                            int16_t sum = 0;
                            for (int i = 0; i < 16; ++i) sum += int8_t(block[4 + g * 16 + i]);
                            std::memcpy(block + 260 + g * 2, &sum, 2);
                        }
                    } else {
                        const uint16_t d = uint16_t(0x1800 + rng() % 0x400);
                        std::memcpy(block, &d, 2);
                    }
                }
                const void* ap[] = {a};
                for (int r0 : {0, 1}) {
                    if (r0 >= rows) continue;
                    std::vector<float> expected(rows, -123.f), actual(rows, -123.f);
                    float* ep[] = {expected.data()};
                    cpu::kq256_rows(type, w, row_bytes, nb * elems, ap, 1, ep, r0, rows);
                    if (type == 12)
                        cpu::kq256_down_t1_q4k(w, row_bytes, nb * elems, a, actual.data(), r0, rows);
                    else
                        cpu::kq256_down_t1_q8_0(w, row_bytes, nb * elems, a, actual.data(), r0, rows);
                    for (int r = 0; r < rows; ++r) {
                        ++checked;
                        if (std::memcmp(&expected[r], &actual[r], sizeof(float))) {
                            std::printf("FAIL down type=%d nb=%d rows=%d r0=%d row=%d %.9g != %.9g\n",
                                        type, nb, rows, r0, r, expected[r], actual[r]);
                            return 1;
                        }
                    }
                    if (type != 12) continue;
                    const size_t up_off = rows * row_bytes;
                    cpu::kq256_gu_rows(type, w, row_bytes, up_off, nb * elems, ap, 1, ep, r0, rows);
                    cpu::kq256_gu_t1_q4k(w, row_bytes, up_off, nb * elems, a, actual.data(), r0, rows,
                                        false, 4.f, 25.f);
                    for (int r = r0; r < rows; ++r) {
                        ++checked;
                        if (std::memcmp(&expected[r], &actual[r], sizeof(float))) {
                            std::printf("FAIL gate/up nb=%d rows=%d r0=%d row=%d %.9g != %.9g\n",
                                        nb, rows, r0, r, expected[r], actual[r]);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    std::printf("PASSED %d retained AVX2 results, including row tails and 65-block fallback\n", checked);
    return 0;
}
