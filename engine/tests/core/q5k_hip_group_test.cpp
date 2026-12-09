// Generate dense Q5_K rows from known codes and compare gate/up with their decoded weights.
// Every 32-value input group is exactly representable by HIP's Q8_1 activation quantizer.
#include "strata/kernels/cpu/native_expert.hpp"

#include <array>
#include <cmath>
#include <cpuid.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace {
constexpr int hidden = 2048, ff = 512, tokens = 9, rows = 5;
using Weights = std::array<float, hidden>;

void make_row(uint8_t* packed, Weights& reference, std::mt19937& rng) {
    for (int offset = 0; offset < hidden; offset += 256, packed += 176) {
        const uint16_t d = 0x0800, dmin = 0x0c00; // 2^-13 and 2^-12
        std::memcpy(packed, &d, sizeof d);
        std::memcpy(packed + 2, &dmin, sizeof dmin);
        for (int group = 0; group < 8; ++group) {
            const int scale = rng() % 64, minimum = rng() % 64;
            if (group < 4) {
                packed[4 + group] = scale;
                packed[8 + group] = minimum;
            } else {
                packed[group] |= (scale >> 4) << 6;
                packed[4 + group] |= (minimum >> 4) << 6;
                packed[8 + group] = (scale & 15) | ((minimum & 15) << 4);
            }
            for (int lane = 0; lane < 32; ++lane) {
                const int code = rng() % 32;
                packed[16 + lane] |= (code >> 4) << group;
                packed[48 + (group / 2) * 32 + lane] |= (code & 15) << (4 * (group % 2));
                reference[offset + 32 * group + lane] = std::ldexp(float(code * scale - 2 * minimum), -13);
            }
        }
    }
}
} // namespace

int main() {
    unsigned eax, ebx, ecx, edx;
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") || !__get_cpuid(1, &eax, &ebx, &ecx, &edx) ||
        !(ecx & bit_F16C))
        return 77;
    cpu::NativeFmt fmt;
    std::string error;
    if (!cpu::native_fmt(13, 14, hidden, ff, fmt, error))
        return 1;
    std::mt19937 rng(61);
    std::vector<uint8_t> blob(fmt.bytes);
    Weights gate[rows], up[rows];
    for (int r = 0; r < rows; ++r) {
        make_row(blob.data() + r * fmt.gu_row, gate[r], rng);
        make_row(blob.data() + fmt.up_off + r * fmt.gu_row, up[r], rng);
    }
    std::array<std::vector<uint8_t>, tokens> packed;
    const void* inputs[tokens];
    float single[tokens][rows], actual[tokens][rows];
    float* outputs[tokens];
    for (int t = 0; t < tokens; ++t) {
        Weights x{};
        for (int g = 0; g < hidden / 32; ++g)
            x[32 * g + (g + t) % 32] = std::ldexp((g + t) % 3 ? 127.f : -127.f, -((g + t) % 5));
        packed[t].resize(fmt.act_bytes);
        cpu::native_quant_act(fmt, x.data(), packed[t].data());
        inputs[t] = packed[t].data();
        outputs[t] = actual[t];
        float* dst = single[t];
        cpu::native_gu_rows(fmt, blob.data(), inputs + t, 1, &dst, 0, rows);
        for (int r = 0; r < rows; ++r) {
            double g = 0, u = 0;
            for (int i = 0; i < hidden; ++i) {
                g += double(x[i]) * gate[r][i];
                u += double(x[i]) * up[r][i];
            }
            const double expected = g / (1 + std::exp(-g)) * u;
            if (!(std::abs(dst[r] - expected) <= 2e-5 * (1 + std::abs(expected)))) {
                std::fprintf(stderr, "token %d row %d: %.9g, expected %.9g\n", t, r, dst[r], expected);
                return 1;
            }
        }
    }
    for (int n = 1; n <= tokens; ++n) {
        cpu::native_gu_rows(fmt, blob.data(), inputs, n, outputs, 0, rows);
        if (std::memcmp(actual, single, n * sizeof(single[0])) != 0) {
            std::fprintf(stderr, "%d grouped tokens differ from their singleton results\n", n);
            return 1;
        }
    }
    return 0;
}
