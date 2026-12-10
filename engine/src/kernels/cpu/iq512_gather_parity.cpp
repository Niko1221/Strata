// iq512_gather_parity: the 512-bit i-quant rows (iq_avx512.cpp) against ggml-cpu's own dot.
//  (a) iq512x_rows, for 1..4 tokens, is ggml-cpu's single-token vec_dot bit for bit (IQ3_XXS, IQ3_S, IQ2_S), whatever the
//      grid lookup is (scalar loads or gathers: STRATA_IQ_GATHER=0 / 1, ctest runs both);
//  (b) iq512_rows (the engine's multi-token rows) agrees with it to float rounding (another summation order).
// Synthetic blocks (random bytes, a fixed f16 scale), so no quantizer and no imatrix are needed.  SKIP without AVX-512.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace cpu = strata::kernels::cpu;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    ggml_cpu_init();
    if (!cpu::cpu_avx512_ok()) {
        std::printf("iq512_gather_parity: SKIP (no AVX-512)\n");
        return 0;
    }
    std::printf("iq512_gather_parity: gather %d\n", (int) cpu::iq512_gather_on());
    constexpr int n = 2560, rows = 96, ntmax = 6;
    const ggml_type_traits_cpu* t8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    uint32_t seed = 987654321u;
    auto rnd = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<std::vector<uint8_t>> act(ntmax, std::vector<uint8_t>(ab));
    const void* ap[ntmax];
    for (int t = 0; t < ntmax; ++t) {
        std::vector<float> x(n);
        for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.f) * 0.001f * (1.f + (float) t);
        t8->from_float(x.data(), act[t].data(), n);
        ap[t] = act[t].data();
    }
    auto stamp_scales = [](uint8_t* w, int n_rows, size_t rb, size_t nb, size_t bb, int type) {
        for (int r = 0; r < n_rows; ++r)
            for (size_t k = 0; k < nb; ++k) {
                uint8_t* b = &w[(size_t) r * rb + k * bb];
                if (type == 29) {
                    uint16_t sc[4];
                    std::memcpy(sc, b + 48, 8);
                    const uint16_t d = 0x2e66;
                    sc[0] = (uint16_t) ((sc[0] & 0x0fffu) | ((d & 0x000fu) << 12));
                    sc[1] = (uint16_t) ((sc[1] & 0x0fffu) | ((d & 0x00f0u) << 8));
                    sc[2] = (uint16_t) ((sc[2] & 0x0fffu) | ((d & 0x0f00u) << 4));
                    sc[3] = (uint16_t) ((sc[3] & 0x0fffu) | (d & 0xf000u));
                    std::memcpy(b + 48, sc, 8);
                } else {
                    b[0] = 0x66;
                    b[1] = 0x2e;
                }
            }
    };
    for (int type : {16, 17, 18, 19, 21, 22, 29}) {
        const ggml_type_traits_cpu* tr = ggml_get_type_traits_cpu((ggml_type) type);
        CHECK(tr != nullptr && tr->vec_dot != nullptr);
        CHECK(cpu::iq512x_supported(type) && cpu::iq512f_supported(type));
        const bool has_mt = cpu::iq512_supported(type);
        const size_t rb = ggml_row_size((ggml_type) type, n), nb = (size_t) n / 256, bb = rb / nb;
        std::vector<uint8_t> w((size_t) 2 * rows * rb);
        for (auto& b : w) b = (uint8_t) rnd();
        stamp_scales(w.data(), 2 * rows, rb, nb, bb, type);
        std::vector<float> want((size_t) ntmax * rows), want_gu((size_t) ntmax * rows);
        std::vector<float> gx((size_t) ntmax * rows), ge((size_t) ntmax * rows), gf((size_t) ntmax * rows);
        for (int t = 0; t < ntmax; ++t)
            for (int r = 0; r < rows; ++r) {
                float gv = 0.f, uv = 0.f;
                tr->vec_dot(n, &gv, 0, w.data() + (size_t) r * rb, 0, act[t].data(), 0, 1);
                tr->vec_dot(n, &uv, 0, w.data() + (size_t) (rows + r) * rb, 0, act[t].data(), 0, 1);
                want[(size_t) t * rows + r] = gv;
                want_gu[(size_t) t * rows + r] = (gv / (1.f + std::exp(-gv))) * uv;
            }
        for (int nt = 1; nt <= ntmax; ++nt) {
            float* ox[ntmax];
            float* oe[ntmax];
            float* of[ntmax];
            for (int t = 0; t < ntmax; ++t) {
                ox[t] = &gx[(size_t) t * rows];
                oe[t] = &ge[(size_t) t * rows];
                of[t] = &gf[(size_t) t * rows];
            }
            cpu::iq512x_rows(type, w.data(), rb, n, ap, nt, ox, 0, rows);
            cpu::iq512_fused_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, nt, of, 0, rows);
            if (has_mt) cpu::iq512_rows(type, w.data(), rb, n, ap, nt, oe, 0, rows);
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < rows; ++r) {
                    const float want_v = want[(size_t) t * rows + r];
                    const float want_f = want_gu[(size_t) t * rows + r];
                    CHECK(std::memcmp(&gx[(size_t) t * rows + r], &want_v, 4) == 0);   // (a) bit for bit
                    CHECK(std::memcmp(&gf[(size_t) t * rows + r], &want_f, 4) == 0);   // (c) fused gate/up bit for bit
                    if (has_mt) {
                        const float e = ge[(size_t) t * rows + r];
                        CHECK(std::fabs(e - want_v) <= 1e-3f * std::fabs(want_v) + 1e-3f);   // (b) float-rounding agreement
                    }
                }
        }
        std::printf("  type %d: ok\n", type);
    }
    if (g_fail == 0) std::printf("iq512_gather_parity: OK\n");
    return g_fail == 0 ? 0 : 1;
}
