// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_fv51_host.h"
#include "ink_fv51_codec.h"
#include "ink_host_avx2.h"

#include <bit>
#include <cmath>
#include <cstdint>

namespace ink2::fv51 {
namespace {

float bf16(float value) noexcept {
    return std::bit_cast<float>(round_bf16_bits(std::bit_cast<uint32_t>(value)));
}

template<int Rate>
bool project(std::span<const unsigned char> packed, std::span<const float> scales,
             std::span<const float> codebook, std::span<const float> input,
             std::span<float> output) {
    constexpr size_t tile_bytes = 18 * Rate;
    const size_t tiles_per_row = input.size() / columns_per_tile;
    const size_t bytes_per_row = tiles_per_row * tile_bytes;
    for (size_t row = 0; row < output.size(); ++row) {
        float accum[4]{};
        for (size_t t = 0; t < tiles_per_row; ++t) {
            const auto* tile = packed.data() + row * bytes_per_row + t * tile_bytes;
            const float* activation = input.data() + t * columns_per_tile;
            for (int i = 0; i < symbols_per_tile; ++i) {
                const float* values = codebook.data() + state<Rate>(tile, i) * 4u;
                for (int k = 0; k < 4; ++k) {
                    accum[k] = std::fma(bf16(values[k] * scales[row]), activation[i * 4 + k], accum[k]);
                }
            }
        }
        output[row] = (accum[0] + accum[1]) + (accum[2] + accum[3]);
    }
    return true;
}

} // namespace

bool project_host(std::span<const unsigned char> packed, std::span<const float> scales,
                  std::span<const float> codebook, std::span<const float> input,
                  std::span<float> output, unsigned rate) {
    if (input.empty() || input.size() % columns_per_tile || scales.size() != output.size() ||
        output.empty() || codebook.size() != 65536 * 4 || rate < 4 || rate > 8) return false;
    const size_t bytes_per_row = (input.size() / columns_per_tile) * 18 * rate;
    if (packed.size() % bytes_per_row || packed.size() / bytes_per_row != output.size()) return false;
    if (strata::ink::host_avx2::available()) {
        return strata::ink::host_avx2::project_fv51(packed.data(), scales.data(), codebook.data(),
                                                  input.data(), input.size(), output.data(), output.size(), rate);
    }
    switch (rate) {
        case 4: return project<4>(packed, scales, codebook, input, output);
        case 5: return project<5>(packed, scales, codebook, input, output);
        case 6: return project<6>(packed, scales, codebook, input, output);
        case 7: return project<7>(packed, scales, codebook, input, output);
        case 8: return project<8>(packed, scales, codebook, input, output);
        default: return false;
    }
}

} // namespace ink2::fv51
