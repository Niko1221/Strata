// src/kernels/cpu/iq_avx512bw_parity.cpp - the AVX-512BW tier's i-quant rows (iq_avx512bw.cpp: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
// IQ1_M) against what they replace on a CPU with AVX-512 and no VNNI, BIT FOR BIT, for 1 to 11 tokens (the 256-bit rows up to four, the
// 512-bit ones from five, a group of more than eight as groups of eight) and a row range, on random blocks (real-quantized activations and
// raw random bytes):
//   - iq512bw_rows, and iq512bw_gu_rows in ggml's order, against the build's one-token dot, called once a token (the per-token path);
//   - iq512bw_gu_rows in the AVX-2 multi-token rows' order, against iq256_gu_rows for 1 to 8 tokens (what a verify window holds;
//     IQ1_M has no such rows).
// --bench: the speed of the rows against both, one thread, weights in L1 / L2.
//
//     iq_avx512bw_parity [--bench]     exits 77 (skipped) on a CPU that has neither the tier (STRATA_AVX512BW_TIER=1) nor a VNNI tier:
//                                      the kernels need AVX-512 F/DQ/BW/VL
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512bw.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace pq = strata::kernels::cpu::pq;

namespace {

uint32_t g_seed = 20261215u;
uint32_t rnd() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }

uint16_t half_bits(float f) {   // a normal f16 for f in [2^-14, 2^15]
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    return (uint16_t) (((u >> 16) & 0x8000) | ((uint32_t) e << 10) | ((u >> 13) & 0x3ff));
}

const char* tname(int t) {
    return t == 16 ? "IQ2_XXS" : t == 17 ? "IQ2_XS" : t == 18 ? "IQ3_XXS" : t == 21 ? "IQ3_S" : t == 22 ? "IQ2_S" : "IQ1_M";
}

// random weights of `rows` rows (n values): every byte random, the fp16 scale d set to a sane positive range.  IQ1_M keeps d in the top
// nibbles of its four scale words (iq_avx512bw.cpp, row_dot_iq1m), the others in the first two bytes of a block.
std::vector<uint8_t> make_weights(int type, int rows, int n, size_t& rb) {
    rb = pq::row_size_of(type, n);
    const size_t bb = pq::type_size_of(type), nb = rb / bb;
    std::vector<uint8_t> w((size_t) rows * rb);
    for (auto& b : w) b = (uint8_t) rnd();
    for (int r = 0; r < rows; ++r)
        for (size_t k = 0; k < nb; ++k) {
            uint8_t* d = &w[(size_t) r * rb + k * bb];
            const uint16_t h = half_bits(0.02f + (float) (rnd() % 1000) * 0.001f);
            if (type == 29) {
                uint16_t sc[4];
                std::memcpy(sc, d + 48, 8);
                sc[0] = (uint16_t) ((sc[0] & 0x0fff) | ((h & 0x000f) << 12));
                sc[1] = (uint16_t) ((sc[1] & 0x0fff) | ((h & 0x00f0) << 8));
                sc[2] = (uint16_t) ((sc[2] & 0x0fff) | ((h & 0x0f00) << 4));
                sc[3] = (uint16_t) ((sc[3] & 0x0fff) | (h & 0xf000));
                std::memcpy(d + 48, sc, 8);
            } else {
                std::memcpy(d, &h, 2);
            }
        }
    return w;
}

// the Q8_K activations of the type's dot: `real` = quantized from random floats by the build's quantizer, else raw random bytes with a sane
// scale d (block_q8_K: float d, int8 qs[256], int16 bsums[16])
std::vector<std::vector<uint8_t>> make_acts(int type, int n, int nt, bool real) {
    const int at = pq::traits(type).vec_dot_type;
    const size_t bb = pq::type_size_of(at), ab = pq::row_size_of(at, n), nb = (size_t) n / 256;
    const pq::Tr ta = pq::traits(at);
    std::vector<std::vector<uint8_t>> acts((size_t) nt, std::vector<uint8_t>(ab));
    for (int t = 0; t < nt; ++t) {
        uint8_t* a = acts[(size_t) t].data();
        if (real) {
            std::vector<float> x((size_t) n);
            const float scale = (t % 5 == 0) ? 8.f : 1.f;
            for (auto& v : x) v = (((float) (rnd() % 2001) - 1000.f) * 0.001f) * scale;
            ta.from_float(x.data(), a, n);
        } else {
            for (auto& b : acts[(size_t) t]) b = (uint8_t) rnd();
            for (size_t k = 0; k < nb; ++k) {
                uint8_t* d = a + k * bb;
                const float f = 0.001f + (float) (rnd() % 100) * 0.001f;
                std::memcpy(d, &f, 4);
                for (int i = 0; i < 16; ++i) {   // bsums as a quantizer writes them (the sums of 16 values)
                    int s = 0;
                    for (int j = 0; j < 16; ++j) s += (int8_t) d[4 + i * 16 + j];
                    const int16_t s16 = (int16_t) s;
                    std::memcpy(d + 260 + 2 * i, &s16, 2);
                }
            }
        }
    }
    return acts;
}

double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr int kTypes[] = {16, 17, 18, 21, 22, 29};

int check(int type, int n, int rows, int& cases) {
    int bad = 0;
    const pq::Tr tr = pq::traits(type);
    if (tr.vec_dot_type != pq::kTQ8_K || !tr.has_dot()) { std::printf("  FAIL %s: its dot does not take Q8_K activations\n", tname(type)); return 1; }
    size_t rb = 0;
    const std::vector<uint8_t> w = make_weights(type, 2 * rows, n, rb);   // the rows; gate rows then up rows for the gate/up legs
    const bool iq256 = cpu::iq256_supported(type);                        // the AVX-2 multi-token gate/up rows exist for the type
    for (const bool real : {true, false}) {
        constexpr int kT = 11;
        const auto acts = make_acts(type, n, kT, real);
        const void* ap[kT];
        for (int t = 0; t < kT; ++t) ap[t] = acts[(size_t) t].data();
        for (const int nt : {1, 2, 3, 4, 5, 6, 7, 8, 9, 11}) {
            std::vector<float> want((size_t) nt * rows);   // the one-token dot, once a token
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < rows; ++r) tr.dot(n, &want[(size_t) t * rows + r], w.data() + (size_t) r * rb, ap[t]);
            std::vector<float> got((size_t) nt * rows);
            std::vector<float*> gp((size_t) nt);
            for (int t = 0; t < nt; ++t) gp[(size_t) t] = &got[(size_t) t * rows];
            auto same = [&](int r0, int r1) {
                for (int t = 0; t < nt; ++t)
                    for (int r = r0; r < r1; ++r)
                        if (std::memcmp(&got[(size_t) t * rows + r], &want[(size_t) t * rows + r], 4) != 0) return false;
                return true;
            };
            cpu::iq512bw_rows(type, w.data(), rb, n, ap, nt, gp.data(), 0, rows);
            ++cases;
            if (!same(0, rows)) { ++bad; std::printf("  FAIL %s rows n=%d nt=%d %s\n", tname(type), n, nt, real ? "real activations" : "raw bytes"); }
            // a sub-range of rows (the pool hands a thread a row range)
            std::fill(got.begin(), got.end(), 0.f);
            cpu::iq512bw_rows(type, w.data(), rb, n, ap, nt, gp.data(), 3, rows - 2);
            ++cases;
            if (!same(3, rows - 2)) { ++bad; std::printf("  FAIL %s row range n=%d nt=%d\n", tname(type), n, nt); }
            // gate/up + SwiGLU in ggml's order: the one-token dot's bits
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < rows; ++r) {
                    float g = 0.f, u = 0.f;
                    tr.dot(n, &g, w.data() + (size_t) r * rb, ap[t]);
                    tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, ap[t]);
                    want[(size_t) t * rows + r] = (g / (1.f + std::exp(-g))) * u;
                }
            cpu::iq512bw_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, nt, gp.data(), 0, rows, true);
            ++cases;
            if (!same(0, rows)) { ++bad; std::printf("  FAIL %s gate/up, ggml order n=%d nt=%d %s\n", tname(type), n, nt, real ? "real activations" : "raw bytes"); }
            // gate/up in the AVX-2 multi-token rows' order (those rows take at most 8 tokens)
            if (iq256 && nt <= 8) {
                cpu::iq256_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, nt, gp.data(), 0, rows);
                std::memcpy(want.data(), got.data(), want.size() * sizeof(float));
                cpu::iq512bw_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap, nt, gp.data(), 0, rows, false);
                ++cases;
                if (!same(0, rows)) { ++bad; std::printf("  FAIL %s gate/up, AVX-2 multi-token order n=%d nt=%d %s\n", tname(type), n, nt, real ? "real activations" : "raw bytes"); }
            }
        }
    }
    return bad;
}

void bench(int type, int n, int rows) {
    const pq::Tr tr = pq::traits(type);
    size_t rb = 0;
    const std::vector<uint8_t> w = make_weights(type, 2 * rows, n, rb);
    std::printf("%s n=%d, %d rows (one thread, weights %.0f KB):\n", tname(type), n, rows, (double) 2 * rows * rb / 1024.0);
    for (const int nt : {1, 2, 3, 4, 5, 8}) {
        const auto acts = make_acts(type, n, nt, true);
        std::vector<const void*> ap((size_t) nt);
        for (int t = 0; t < nt; ++t) ap[(size_t) t] = acts[(size_t) t].data();
        std::vector<float> out((size_t) nt * rows);
        std::vector<float*> op((size_t) nt);
        for (int t = 0; t < nt; ++t) op[(size_t) t] = &out[(size_t) t * rows];
        const int it = std::max(3, 3000 / (nt * 4));
        auto bw_rows = [&] { cpu::iq512bw_rows(type, w.data(), rb, n, ap.data(), nt, op.data(), 0, rows); };
        auto dot = [&] {
            for (int r = 0; r < rows; ++r)
                for (int t = 0; t < nt; ++t) tr.dot(n, &op[(size_t) t][r], w.data() + (size_t) r * rb, ap[(size_t) t]);
        };
        auto bw_gu = [&] { cpu::iq512bw_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap.data(), nt, op.data(), 0, rows, true); };
        auto bw_gu256 = [&] { cpu::iq512bw_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap.data(), nt, op.data(), 0, rows, false); };
        auto dot_gu = [&] {
            for (int r = 0; r < rows; ++r)
                for (int t = 0; t < nt; ++t) {
                    float g = 0.f, u = 0.f;
                    tr.dot(n, &g, w.data() + (size_t) r * rb, ap[(size_t) t]);
                    tr.dot(n, &u, w.data() + (size_t) rows * rb + (size_t) r * rb, ap[(size_t) t]);
                    op[(size_t) t][r] = (g / (1.f + std::exp(-g))) * u;
                }
        };
        double best[6] = {1e30, 1e30, 1e30, 1e30, 1e30, 1e30};
        for (int rep = 0; rep < 5; ++rep) {
            double t0 = now_us();
            for (int i = 0; i < it; ++i) bw_rows();
            best[0] = std::min(best[0], (now_us() - t0) / it);
            t0 = now_us();
            for (int i = 0; i < it; ++i) dot();
            best[1] = std::min(best[1], (now_us() - t0) / it);
            t0 = now_us();
            for (int i = 0; i < it; ++i) bw_gu();
            best[2] = std::min(best[2], (now_us() - t0) / it);
            t0 = now_us();
            for (int i = 0; i < it; ++i) dot_gu();
            best[3] = std::min(best[3], (now_us() - t0) / it);
            if (cpu::iq256_supported(type)) {
                t0 = now_us();
                for (int i = 0; i < it; ++i) bw_gu256();
                best[4] = std::min(best[4], (now_us() - t0) / it);
                t0 = now_us();
                for (int i = 0; i < it; ++i) cpu::iq256_gu_rows(type, w.data(), rb, (size_t) rows * rb, n, ap.data(), nt, op.data(), 0, rows);
                best[5] = std::min(best[5], (now_us() - t0) / it);
            }
        }
        std::printf("  nt %2d: rows AVX-512BW %7.1f us, dot per token %7.1f us (%.2fx)   gate/up ggml order %7.1f us, dot %7.1f us (%.2fx)",
                    nt, best[0], best[1], best[1] / best[0], best[2], best[3], best[3] / best[2]);
        if (cpu::iq256_supported(type))
            std::printf("   gate/up multi-token order %7.1f us, AVX-2 %7.1f us (%.2fx)", best[4], best[5], best[5] / best[4]);
        std::printf("\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (!(cpu::cpu_avx512bw_ok() || cpu::cpu_vnni_ok())) {
        std::printf("iq_avx512bw_parity: SKIP, this CPU (%s) has no AVX-512 tier in use (STRATA_AVX512BW_TIER=1 on a CPU with AVX-512 F/DQ/BW/VL and no VNNI)\n",
                    cpu::cpu_name().c_str());
        return 77;
    }
    if (!pq::flavour_avx2() || pq::flavour_avx512()) {
        std::printf("iq_avx512bw_parity: SKIP, this build's one-token dot is not ggml-cpu's AVX2 flavour\n");
        return 77;
    }
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) do_bench = do_bench || std::string(argv[i]) == "--bench";
    std::printf("iq_avx512bw_parity: %s, tier %s\n", cpu::cpu_name().c_str(), cpu::cpu_avx512bw_ok() ? "on" : "off (a VNNI CPU: the rows are checked directly)");
    int bad = 0, cases = 0;
    for (const int type : kTypes) {
        // n_embd 2560 as Qwen3.8-Flash-Next has it and 2048 as Qwen4-35B-A3B (gate/up rows), n_ff 512 as Qwen4-35B-A3B (down rows), one block
        for (const int n : {256, 512, 2048, 2560}) bad += check(type, n, 24, cases);
    }
    std::printf("iq_avx512bw_parity: %d cases, %d differ: %s\n", cases, bad, bad == 0 ? "PASS" : "FAIL");
    if (do_bench)
        for (const int type : kTypes) {
            bench(type, 2048, 128);
            bench(type, 512, 128);
        }
    return bad == 0 ? 0 : 1;
}
