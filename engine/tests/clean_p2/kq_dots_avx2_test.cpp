// kq_dots_avx2_test: every token of the multi-token kernels (src/kernels/cpu/kq_dots_avx2.cpp) against the single-token Avx2 dot of the quant layer, bit for bit,
// for n = 1, 2, 5, 8 tokens (and 3, 4, 6, 7, 9, 13 for the two groupable kernels) and nb = 1, 2, 7, 12 blocks, random rows and activations
// (real quantiser output and raw random bytes, -128 included).
#ifdef STRATA_Q4_LITE
#include <algorithm>
#include <cmath>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../../src/kernels/cpu/kq_dots_avx2.hpp"
#include "probe_blocks.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"

using namespace strata::quant;
namespace kq = strata::kernels::cpu::kqd;

#ifdef STRATA_Q4_LITE
// A worker may split the gate/up rows anywhere. Compare a complete range with
// one row at a time, including the rows outside it, across the staging limits.
static bool gate_up_ranges() {
    std::mt19937_64 rng(256);
    constexpr int rows = 19, tokens = 4;
    for (int nb : {1, 8, 10, 16, 17}) {
        const size_t stride = nb * sizeof(block_q4_K), up = rows * stride;
        std::vector<uint8_t> weights(2 * up);
        for (auto& b : weights) b = uint8_t(rng());
        for (size_t i = 0; i < weights.size(); i += sizeof(block_q4_K)) {
            put_half(&weights[i], rand_half(rng, -12, -8));
            put_half(&weights[i + 2], rand_half(rng, -12, -8));
        }
        std::vector<uint8_t> act[tokens];
        const void* input[tokens];
        for (int t = 0; t < tokens; ++t) {
            std::vector<float> x(nb * 256);
            for (int i = 0; i < (int)x.size(); ++i)
                x[i] = i / 256 == t ? 0.f : float(int(rng() % 257) - 128) / 128.f;
            act[t].resize(nb * sizeof(block_q8_K), 0xa5);
            act_kernel(Type::Q8_K, Arith::Avx2)->fn(x.data(), act[t].data(), nb * 256);
            input[t] = act[t].data();
        }
        for (int nt : {1, 2, 3, 4}) for (int count : {7, 8, 17}) {
            float got[tokens][rows] = {}, ref[tokens][rows] = {};
            float* out[tokens] = {};
            float* one[tokens] = {};
            for (int t = 0; t < nt; ++t) { out[t] = got[t]; one[t] = ref[t]; }
            kq::q4k_gu_rows_zen3(weights.data(), stride, up, nb * 256, input, nt, out, 1, count + 1);
            for (int r = 1; r <= count; ++r)
                kq::q4k_gu_rows_zen3(weights.data(), stride, up, nb * 256, input, nt, one, r, r + 1);
            if (std::memcmp(got, ref, sizeof(got)) != 0) {
                std::printf("Q4_K gate/up mismatch for %d blocks, %d tokens, %d rows\n", nb, nt, count);
                return false;
            }
        }
    }
    return true;
}
#endif

int main(int argc, char** argv) {
    const long iters = argc > 1 ? atol(argv[1]) : 2000;
    std::mt19937_64 rng(777);
#ifdef STRATA_Q4_LITE
    int fail = gate_up_ranges() ? 0 : 1;
#else
    int fail = 0;
#endif
    struct K { const char* name; Type w; int wb, ab, elems; int maxnt; } ks[] = {
        {"q4_K x q8_K", Type::Q4_K, 144, 292, 256, 8},
        {"q6_K x q8_K", Type::Q6_K, 210, 292, 256, 8},
        {"q5_1 x q8_1", Type::Q5_1, 24, 36, 32, 13},
        {"q8_0 x q8_0", Type::Q8_0, 34, 34, 32, 13},
    };
    const int nts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 13};
    const int nbs[] = {1, 2, 7, 12};
#ifdef STRATA_Q4_LITE
    for (int threads : {-1, 0, 1, 2, 3, 4, 5, 8}) {
        if (!kq::zen3_single_down(12, threads) || kq::zen3_single_down(8, threads)) ++fail;
        if (kq::zen3_single_down(13, threads) != (threads > 0 && threads <= 4)) ++fail;
        if (kq::zen3_single_down(14, threads) != (threads > 0 && threads <= 2)) ++fail;
    }
    std::mt19937_64 q5_rng(5613);
    // Q5_K's two expert projections against the single-token AVX2 dot.
    const auto* q5 = dot_kernel(Type::Q5_K, Arith::Avx2, Isa::Avx2);
    for (int n : {512, 2048}) for (int nt : {1, 2, 3, 4, 5}) for (int rows : {7, 8, 17}) {
        const int nb = n / 256, stride = nb * 176 + 4;
        const size_t up = n == 2048 ? (rows + 2) * stride : 0;
        std::vector<uint8_t> w((rows + 2) * stride + up), acts(nt * nb * 292);
        for (auto& v : w) v = (uint8_t)q5_rng();
        for (size_t r = 0; r < w.size(); r += stride) for (int i = 0; i < nb; ++i) {
            put_half(&w[r + 176 * i], rand_half(q5_rng, -10, -5));
            put_half(&w[r + 176 * i + 2], rand_half(q5_rng, -10, -5));
        }
        std::vector<const void*> ap(nt);
        std::vector<float*> out(nt);
        std::vector<std::vector<float>> got(nt, std::vector<float>(rows + 2, -1.f)), ref = got;
        for (int t = 0; t < nt; ++t) {
            std::vector<float> x(n);
            for (auto& v : x) v = float(int(q5_rng() & 4095) - 2048) / 2048.f;
            if (!t) std::fill(x.begin(), x.begin() + 256, 0.f);
            auto* a = acts.data() + t * nb * 292;
            act_kernel(Type::Q8_K, Arith::Avx2)->fn(x.data(), a, n);
            ap[t] = a;
            out[t] = got[t].data();
        }
        const bool eligible = nt >= 1 && nt <= 4 && rows >= 8;
        const bool ran = kq::q5k_rows_zen3(w.data(), stride, up, n, ap.data(), nt, out.data(), 1, rows + 1);
        if (ran != eligible) ++fail;
        for (int t = 0; t < nt; ++t) {
            if (eligible) for (int r = 1; r <= rows; ++r) {
                float dot, other;
                q5->fn(n, &dot, &w[r * stride], ap[t]);
                if (up) {
                    q5->fn(n, &other, &w[up + r * stride], ap[t]);
                    dot = (dot / (1.f + std::exp(-dot))) * other;
                }
                ref[t][r] = dot;
            }
            if (std::memcmp(got[t].data(), ref[t].data(), (rows + 2) * sizeof(float))) {
                printf("Q5_K mismatch n=%d nt=%d rows=%d token=%d\n", n, nt, rows, t);
                ++fail;
            }
        }
    }
#endif
    for (const K& k : ks) {
        const DotKernel* single = dot_kernel(k.w, Arith::Avx2, Isa::Avx2);
        long bad = 0, total = 0;
        for (long it = 0; it < iters; ++it) {
            const int nt = nts[rng() % 10];
            if (nt > k.maxnt) continue;
            const int nb = nbs[rng() % 4];
            const int n = nb * k.elems;
            std::vector<uint8_t> w((size_t)nb * k.wb);
            for (auto& b : w) b = (uint8_t)rng();
            for (int b = 0; b < nb; ++b) {
                put_half(&w[(size_t)b * k.wb], rand_half(rng, -10, 4));
                if (k.w == Type::Q4_K) put_half(&w[(size_t)b * k.wb + 2], rand_half(rng, -10, 4));
                if (k.w == Type::Q5_1) put_half(&w[(size_t)b * k.wb + 2], rand_half(rng, -10, 4));
                if (k.w == Type::Q6_K) put_half(&w[(size_t)b * k.wb + 208], rand_half(rng, -10, 4));   // d lives at the block's end
            }
            std::vector<std::vector<uint8_t>> acts(nt, std::vector<uint8_t>((size_t)nb * k.ab));
            std::vector<const void*> ap(nt);
            for (int t = 0; t < nt; ++t) {
                if (it & 1) {
                    std::vector<float> x(n);
                    std::normal_distribution<float> nd(0.f, 1.f);
                    for (auto& v : x) v = nd(rng);
                    act_kernel((k.w == Type::Q4_K || k.w == Type::Q6_K) ? Type::Q8_K : (k.w == Type::Q5_1 ? Type::Q8_1 : Type::Q8_0), Arith::Avx2)->fn(x.data(), acts[t].data(), n);
                } else {
                    for (auto& b : acts[t]) b = (uint8_t)rng();
                    for (int b = 0; b < nb; ++b) {
                        uint8_t* p = &acts[t][(size_t)b * k.ab];
                        if (k.w == Type::Q4_K || k.w == Type::Q6_K) {
                            const float d = std::ldexp(0.5f + (float)(rng() % 1000) / 1000.f, (int)(rng() % 12) - 12);
                            std::memcpy(p, &d, 4);
                            for (int g = 0; g < 16; ++g) { int16_t s = 0; for (int i = 0; i < 16; ++i) s = (int16_t)(s + (int8_t)p[4 + 16 * g + i]); std::memcpy(p + 260 + 2 * g, &s, 2); }
                        } else {
                            put_half(p, rand_half(rng, -10, 4));
                            if (k.w == Type::Q5_1) put_half(p + 2, rand_half(rng, -10, 4));
                        }
                    }
                }
                ap[t] = acts[t].data();
            }
            std::vector<float> res(nt, 0.f);
            if (k.w == Type::Q4_K) kq::q4k_dot((const block_q4_K*)w.data(), nb, ap.data(), nt, res.data());
            else if (k.w == Type::Q6_K) kq::q6k_dot((const block_q6_K*)w.data(), nb, ap.data(), nt, res.data());
            else if (k.w == Type::Q5_1) kq::q5_1_dot_nt((const block_q5_1*)w.data(), nb, ap.data(), nt, res.data());
            else kq::q8_0_dot_nt((const block_q8_0*)w.data(), nb, ap.data(), nt, res.data());
#ifdef STRATA_Q4_LITE
            if (nt == 1 && nb == 2 && (k.w == Type::Q4_K || k.w == Type::Q6_K)) {
                // One worker range with padded rows and guards at either end.
                const size_t stride = w.size() + 4;
                std::vector<uint8_t> rows(10 * stride);
                for (int r = 1; r <= 8; ++r) {
                    std::memcpy(rows.data() + r * stride, w.data(), w.size());
                    rows[r * stride + 16] ^= uint8_t(r);
                }
                float out[10] = {}, expected[10] = {};
                float* ptr = out;
                const auto run_rows = k.w == Type::Q4_K ? kq::q4k_rows_zen3 : kq::q6k_rows_zen3;
                run_rows(rows.data(), stride, n, ap.data(), nt, &ptr, 1, 9);
                for (int r = 1; r <= 8; ++r) single->fn(n, expected + r, rows.data() + r * stride, ap[0]);
                if (std::memcmp(out, expected, sizeof(out))) ++bad;
            }
#endif
            for (int t = 0; t < nt; ++t) {
                float one = 0;
                single->fn(n, &one, w.data(), ap[t]);
                ++total;
                if (std::memcmp(&one, &res[t], 4) && !(one != one && res[t] != res[t])) {
                    if (++bad <= 3) printf("  %s MISMATCH nt=%d nb=%d token %d: single %.9g (%08x) multi %.9g (%08x)\n", k.name, nt, nb, t, one, *(uint32_t*)&one, res[t], *(uint32_t*)&res[t]);
                }
            }
        }
        printf("%s %-12s %ld token results: %ld mismatches\n", bad ? "FAIL" : "ok  ", k.name, total, bad);
        if (bad) ++fail;
    }
#ifdef STRATA_Q4_LITE
    // Include odd worker ranges, padded strides and the edges of the staged tile.
    for (int type : {7, 8}) {
        const auto* single = dot_kernel(type == 7 ? Type::Q5_1 : Type::Q8_0, Arith::Avx2, Isa::Avx2);
        const int wb = type == 7 ? 24 : 34, ab = type == 7 ? 36 : 34;
        for (int nb : {1, 16, 20, 32, 33}) for (int nt : {1, 2, 3, 4, 5}) for (int nr : {7, 8, 17}) {
            const int stride = nb * wb + 2;
            std::vector<uint8_t> w((nr + 2) * stride), act(nt * nb * ab);
            for (auto* bytes : {&w, &act}) for (auto& v : *bytes) v = (uint8_t)rng();
            for (int r = 1; r <= nr; ++r) for (int i = 0; i < nb; ++i) {
                auto* p = &w[r * stride + i * wb];
                put_half(p, rand_half(rng, -10, 4));
                if (type == 7) put_half(p + 2, rand_half(rng, -10, 4));
                else p[2] = 0x80;
            }
            std::vector<std::vector<float>> got(nt, std::vector<float>(nr + 2, -1.f)), ref = got;
            std::vector<float*> out(nt);
            std::vector<const void*> ap(nt);
            for (int t = 0; t < nt; ++t) {
                ap[t] = &act[t * nb * ab];
                out[t] = got[t].data();
                for (int i = 0; i < nb; ++i) {
                    auto* p = &act[(t * nb + i) * ab];
                    put_half(p, rand_half(rng, -10, 4));
                    if (type == 7) put_half(p + 2, rand_half(rng, -10, 4));
                    else p[2] = 0x80;
                }
            }
            const bool single_q51 = nt == 1 && type == 7 && nb == 16;
            const bool eligible = (single_q51 || (nt >= 2 && nt <= 4)) && nr >= 8 && nb <= 32;
            const bool ran = kq::short_down_rows_zen3(type, w.data(), stride, nb * 32, ap.data(), nt, out.data(), 1, nr + 1);
            if (ran != eligible) ++fail;
            for (int t = 0; t < nt; ++t) {
                if (eligible) for (int r = 1; r <= nr; ++r) single->fn(nb * 32, &ref[t][r], &w[r * stride], ap[t]);
                if (std::memcmp(ref[t].data(), got[t].data(), (nr + 2) * sizeof(float))) {
                    printf("short down mismatch type=%d blocks=%d nt=%d rows=%d t=%d\n", type, nb, nt, nr, t);
                    ++fail;
                }
            }
        }
    }
#endif
    printf("%s\n", fail ? "FAILED" : "PASSED");
    return fail ? 1 : 0;
}
