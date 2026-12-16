#pragma once
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::qwen4_bmg {
// Preserve the GGUF block when present. A BF16-only pack is eligible if a
// single FP16 scale and 32 signed bytes reproduce every source word.
inline bool pack_hc_down_q8(const uint16_t *canonical, size_t elements,
                            const uint8_t *gguf, uint8_t *packed) {
  using namespace strata::kernels;
  if (!elements || elements % 8192 != 0 ||
      (elements / 8192 > 16 && elements / 8192 % 16 != 0))
    return false;
  for (size_t block = 0; block < elements / 32; ++block) {
    const uint16_t *src = canonical + 32 * block;
    uint16_t scale_bits;
    if (gguf) {
      std::memcpy(&scale_bits, gguf + 34 * block, 2);
    } else {
      uint16_t peak = 0;
      bool negative_zero = false;
      for (int j = 0; j < 32; ++j) {
        peak = std::max(peak, uint16_t(src[j] & 0x7fffu));
        negative_zero |= src[j] == 0x8000u;
      }
      if (peak >= 0x7f80u)
        return false;
      scale_bits = f16_from_f32(f32_from_bf16(peak) / 127.f);
      if (negative_zero && peak)
        scale_bits |= 0x8000u;
    }
    const float scale = f32_from_f16(scale_bits);
    if (!std::isfinite(scale))
      return false;
    const size_t row = block / 256, kblock = block % 256,
                 lanes = std::min<size_t>(elements / 8192, 16);
    const size_t tileblock = ((row / lanes) * 256 + kblock) * lanes;
    const size_t scaleslot = tileblock + row % lanes;
    std::memcpy(packed + elements + 2 * scaleslot, &scale_bits, 2);
    for (int j = 0; j < 32; ++j) {
      int value;
      if (gguf) {
        int8_t code;
        std::memcpy(&code, gguf + 34 * block + 2 + j, 1);
        value = code;
      } else if (scale != 0.f) {
        const float code = f32_from_bf16(src[j]) / scale;
        if (!std::isfinite(code) || std::fabs(code) > 128.5f)
          return false;
        value = int(std::nearbyint(code));
        if (value < -128 || value > 127)
          return false;
      } else {
        value = src[j] & 0x8000u ? -1 : 1;
      }
      if (bf16_from_f32(scale * float(value)) != src[j])
        return false;
      const size_t dst = tileblock * 32 +
                         (size_t(j / 4) * lanes + row % lanes) * 4 + j % 4;
      packed[dst] = uint8_t(value);
    }
  }
  return true;
}
} // namespace strata::qwen4_bmg
