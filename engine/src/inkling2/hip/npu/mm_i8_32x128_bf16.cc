#include <aie_api/aie.hpp>
#include <cstdint>

// Single 16 KB int32 accumulation buffer (32x128 = 4096 int32s = 16 KB, fits 1 L1 bank).
// Total L1: 16 KB acc + 4 KB inA (depth=2) + 16 KB inB (depth=2) + 16 KB outC (depth=2) = 52 KB < 64 KB.
alignas(32) static int32_t g_acc[32 * 128];

extern "C" {

void zero_acc_32x128() {
    aie::vector<int32_t, 16> z = aie::zeros<int32_t, 16>();
    for (int i = 0; i < 32 * 128 / 16; ++i) {
        aie::store_v(g_acc + i * 16, z);
    }
}

// Tile: A is 32x64 int8 (4x8 blocks of 8x8), B is 64x128 int8 (8x16 blocks of 8x8).
// Uses 2x2 MMUL register blocking (4 MACs per 4 loads = 1.0 load/MAC) across K=8.
void mac_i8_32x128x64(const int8_t* __restrict pA,
                      const int8_t* __restrict pB) {
    using MMUL = aie::mmul<8, 8, 8, int8, int8, acc32>;
    constexpr int M = 4, K = 8, N = 16;

    for (int m = 0; m < M; m += 2) {
        const int8_t* __restrict a_row0 = pA + m * K * 64;
        const int8_t* __restrict a_row1 = a_row0 + K * 64;
        for (int n = 0; n < N; n += 2) {
            int32_t* __restrict c00 = g_acc + (m * N + n) * 64;
            int32_t* __restrict c01 = c00 + 64;
            int32_t* __restrict c10 = g_acc + ((m + 1) * N + n) * 64;
            int32_t* __restrict c11 = c10 + 64;

            MMUL C00(aie::load_v<64>(c00));
            MMUL C01(aie::load_v<64>(c01));
            MMUL C10(aie::load_v<64>(c10));
            MMUL C11(aie::load_v<64>(c11));

            const int8_t* __restrict ap0 = a_row0;
            const int8_t* __restrict ap1 = a_row1;
            const int8_t* __restrict bp  = pB + n * 64;

            #pragma clang loop unroll(full)
            for (int k = 0; k < K; ++k) {
                auto A0 = aie::load_v<64>(ap0);
                auto A1 = aie::load_v<64>(ap1);
                auto B0 = aie::load_v<64>(bp);
                auto B1 = aie::load_v<64>(bp + 64);
                C00.mac(A0, B0);
                C01.mac(A0, B1);
                C10.mac(A1, B0);
                C11.mac(A1, B1);
                ap0 += 64;
                ap1 += 64;
                bp  += N * 64;
            }

            aie::store_v(c00, C00.template to_vector<int32_t>());
            aie::store_v(c01, C01.template to_vector<int32_t>());
            aie::store_v(c10, C10.template to_vector<int32_t>());
            aie::store_v(c11, C11.template to_vector<int32_t>());
        }
    }
}

void finalize_bf16_32x128(bfloat16* __restrict pC) {
    for (int i = 0; i < 32 * 128; i += 16) {
        aie::vector<int32_t, 16> vi = aie::load_v<16>(g_acc + i);
        aie::vector<float, 16> vf = aie::to_float(vi);
        aie::vector<bfloat16, 16> vb = aie::to_vector<bfloat16>(aie::accum<accfloat, 16>(vf));
        aie::store_v(pC + i, vb);
    }
}

}
