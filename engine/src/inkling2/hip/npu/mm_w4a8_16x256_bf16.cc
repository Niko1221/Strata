#include <aie_api/aie.hpp>
#include <cstdint>

// Single 16 KB int32 accumulation buffer (16x256 = 4096 int32s = 16 KB).
// Layout: [M=4 (4-row blocks), N=16 (16-col blocks), 4*16 = 64 int32s].
alignas(32) static int32_t g_acc[16 * 256];

extern "C" {

void zero_acc_16x256() {
    aie::vector<int32_t, 16> z = aie::zeros<int32_t, 16>();
    for (int i = 0; i < 16 * 256 / 16; ++i) {
        aie::store_v(g_acc + i * 16, z);
    }
}

// Spill-free 2x1 register-blocked W4A8 tile for N=1024 (256 cols/core!):
//   pA: 16x64 int8  [M=4 (4-row), K=4 (16-col), 4x16 = 64 B] -> 1,024 B
//   pB: 64x256 int4 [K=4 (16-row), N=16 (16-col), 16x16 = 128 B] -> 8,192 B
void mac_w4a8_16x256x64(const int8_t* __restrict pA,
                        const uint8_t* __restrict pB_raw) {
    using MMUL = aie::mmul<4, 16, 16, int8, int4, acc32>;
    constexpr int M = 4, K = 4, N = 16;

    for (int m = 0; m < M; m += 2) {
        const int8_t* __restrict a_row0 = pA + m * K * 64;
        const int8_t* __restrict a_row1 = a_row0 + K * 64;
        for (int n = 0; n < N; ++n) {
            int32_t* __restrict c0 = g_acc + (m * N + n) * 64;
            int32_t* __restrict c1 = g_acc + ((m + 1) * N + n) * 64;

            MMUL C0(aie::load_v<64>(c0));
            MMUL C1(aie::load_v<64>(c1));

            const int8_t* __restrict ap0 = a_row0;
            const int8_t* __restrict ap1 = a_row1;
            const uint8_t* __restrict bp = pB_raw + n * 128;

            #pragma clang loop unroll(full)
            for (int k = 0; k < K; ++k) {
                auto A0 = aie::load_v<64>(ap0);
                auto A1 = aie::load_v<64>(ap1);
                auto B0 = aie::load_v<256>(reinterpret_cast<const int4*>(bp));
                C0.mac(A0, B0);
                C1.mac(A1, B0);
                ap0 += 64;
                ap1 += 64;
                bp  += N * 128;
            }

            aie::store_v(c0, C0.template to_vector<int32_t>());
            aie::store_v(c1, C1.template to_vector<int32_t>());
        }
    }
}

void finalize_bf16_16x256(bfloat16* __restrict pC) {
    for (int i = 0; i < 16 * 256; i += 16) {
        aie::vector<int32_t, 16> vi = aie::load_v<16>(g_acc + i);
        aie::vector<float, 16> vf = aie::to_float(vi);
        aie::vector<bfloat16, 16> vb = aie::to_vector<bfloat16>(aie::accum<accfloat, 16>(vf));
        aie::store_v(pC + i, vb);
    }
}

}
