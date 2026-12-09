// A numeric fixture for Q6_K x Q8_1 and grouped CPU rows. No model files required.
#include "strata/kernels/cpu/native_expert.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = strata::kernels::cpu;

int main() {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma"))
        return 77;
    constexpr int hidden = 2048, ff = 512, tokens = 8, rows = 4;
    cpu::NativeFmt fmt;
    std::string error;
    if (!cpu::native_fmt(14, 14, hidden, ff, fmt, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    std::mt19937 rng(8341);
    std::vector<uint8_t> blob(fmt.bytes);
    // Dense Q6_K, 256 weights per 210 bytes. Random codes, finite half scale 2^-10.
    const uint16_t scale = 0x1400;
    for (size_t offset = 0; offset < blob.size(); offset += 210) {
        for (int i = 0; i < 208; ++i)
            blob[offset + i] = static_cast<uint8_t>(rng());
        std::memcpy(blob.data() + offset + 208, &scale, sizeof scale);
    }
    // The first down row has signed weight +1 everywhere. Each 32-value input
    // group is an exact multiple of 127, with a different scale in the same K block.
    for (size_t offset = fmt.down_off; offset < fmt.down_off + fmt.d_row; offset += 210) {
        auto* block = blob.data() + offset;
        std::memset(block, 0x11, 128);
        std::memset(block + 128, 0xaa, 64);
        std::memset(block + 192, 1, 16);
        const uint16_t one = 0x3c00;
        std::memcpy(block + 208, &one, sizeof one);
    }
    for (bool down : {false, true}) {
        const int width = down ? ff : hidden;
        const auto quantize = down ? cpu::native_quant_h : cpu::native_quant_act;
        const auto evaluate = down ? cpu::native_down_rows : cpu::native_gu_rows;
        std::array<std::vector<uint8_t>, tokens> packed;
        const void* inputs[tokens];
        float expected[tokens][rows], actual[tokens][rows];
        float* outputs[tokens];
        for (int t = 0; t < tokens; ++t) {
            std::vector<float> x(width);
            float sum = 0;
            for (int i = 0; i < width; ++i) {
                x[i] = std::ldexp((t % 2 ? -127.f : 127.f), -((i / 32 + t) % 8));
                sum += x[i];
            }
            packed[t].resize(down ? fmt.h_bytes : fmt.act_bytes);
            quantize(fmt, x.data(), packed[t].data());
            inputs[t] = packed[t].data();
            outputs[t] = actual[t];
            float* solo = expected[t];
            evaluate(fmt, blob.data(), inputs + t, 1, &solo, 0, rows);
            if (down && solo[0] != sum) {
                std::fprintf(stderr, "unit row: expected %g, got %g\n", sum, solo[0]);
                return 1;
            }
        }
        for (int n = 1; n <= tokens; ++n) {
            evaluate(fmt, blob.data(), inputs, n, outputs, 0, rows);
            if (std::memcmp(expected, actual, n * sizeof(actual[0])) != 0) {
                std::fprintf(stderr, "group differs from singleton: down=%d tokens=%d\n", down, n);
                return 1;
            }
        }
    }
    return 0;
}
