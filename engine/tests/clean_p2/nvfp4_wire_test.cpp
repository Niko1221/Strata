// Independent E2M1 reference, including unaligned weights and Q8 activations.
#include "strata/kernels/cpu/nvfp4_avx2.hpp"
#include "strata/kernels/cpu/nvfp4_avx512.hpp"
#include <cstdio>
#include <initializer_list>

int main() {
    using namespace strata::kernels::cpu;
    constexpr float fp[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    constexpr int rows = 9, tokens = 9, blocks = 2;
    uint8_t weights[rows * blocks * 36 + 1]{}, acts[tokens][blocks * 68 + 1]{};
    const void* input[tokens];
    float result[tokens][rows]{}, expected[tokens][rows]{};
    float* output[tokens];
    for (int t = 0; t < tokens; ++t) {
        input[t] = acts[t] + 1;
        output[t] = result[t];
        for (int r = 0; r < rows; ++r) for (int b = 0; b < blocks; ++b) {
            auto w = weights + 1 + (r * blocks + b) * 36;
            for (int i = 0; i < 64; ++i) {
                auto y = acts[t] + 1 + b * 68 + (i / 32) * 34;
                y[1] = i < 32 ? 0x3c : 0x40; // half 1 or 2
                const int q = (i * 7 + t + b) % 31 - 15;
                y[2 + i % 32] = static_cast<uint8_t>(q);
                const int code = (i * 3 + r + b) % 16;
                w[i / 16] = 56 + 8 * (i / 16);
                w[4 + i / 16 * 8 + i % 8] |= code << ((i / 8 % 2) * 4);
                expected[t][r] += fp[code % 8] * (code < 8 ? q : -q) * (1 << (i / 16)) * (1 + i / 32);
            }
        }
    }
    for (int nt : {1, 2, 9}) {
#ifdef CHECK_AVX512
        nvfp4_512_rows(weights + 1, blocks * 36, blocks * 64, input, nt, output, 0, rows);
#else
        nvfp4_256_rows(weights + 1, blocks * 36, blocks * 64, input, nt, output, 0, rows);
#endif
        for (int t = 0; t < nt; ++t) for (int r = 0; r < rows; ++r) {
            if (result[t][r] != expected[t][r]) {
                std::printf("nt=%d t=%d r=%d got=%g expected=%g\n", nt,t,r,result[t][r],expected[t][r]);
                return 1;
            }
            result[t][r] = 0;
        }
    }
    std::puts("PASS NVFP4 wire rows");
}
