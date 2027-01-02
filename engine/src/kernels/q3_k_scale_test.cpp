// src/kernels/q3_k_scale_test.cpp - `q3_k_scale.hpp` against the four-case Q3_K scale decode it replaced (CPU only).
//
// Scale `is` reads exactly two of the 12 scale bytes (the low-nibble byte is & 7 and the high-bits byte 8 + (is & 3)),
// so every `is` with every value of those two bytes - 16 x 65,536 = 1,048,576 inputs - is the whole input space.  The
// other ten bytes are filled with a pattern that would show up if either form read the wrong byte.
#include "strata/kernels/q3_k_scale.hpp"

#include <cstdint>
#include <cstdio>

namespace {

/// The decode iq_kernels.cu used before (one case per quarter of `is`).
int previous_scale(const uint8_t* scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)) :
                             ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

}  // namespace

int main() {
    unsigned long long checked = 0, bad = 0;
    for (int is = 0; is < 16; ++is) {
        for (int v = 0; v < 65536; ++v) {
            uint8_t scales[12];
            for (int i = 0; i < 12; ++i) scales[i] = (uint8_t) (0xA5 ^ (i * 0x1D));
            scales[is & 7] = (uint8_t) (v & 0xFF);
            scales[8 + (is & 3)] = (uint8_t) (v >> 8);
            const int want = previous_scale(scales, is);
            const int got = strata::kernels::q3_k_scale_at(scales, is);
            ++checked;
            if (got != want) {
                if (bad == 0)
                    std::printf("FAIL is=%d bytes=0x%02x,0x%02x: got %d want %d\n", is, v & 0xFF, v >> 8, got, want);
                ++bad;
            }
        }
    }
    std::printf("q3_k_scale_test: %llu inputs, %llu mismatches: %s\n", checked, bad, bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
