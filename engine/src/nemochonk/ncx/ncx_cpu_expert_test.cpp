// ncx_cpu_expert_test.cpp - accuracy + speed test of the CPU routed-expert path (ncx_cpu_expert.*) on real slabs of a
// .strata pack. Reference: plain double-precision scalar decode + math in this file. Optional --gpu: the same experts
// through launch_expert_pairs (ncx_kernels.cu).
//   ncx_cpu_expert_test <pack.strata> [--n-acc 60] [--n-bench 480] [--threads 1,8,16] [--iters 3] [--gpu] [--seed 1]
#include "ncx_cpu_expert.hpp"
#include "ncx_iq_codec.cuh"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int L = 768, I4 = 4096;

double half_d(const uint8_t* p) {
    const uint16_t h = (uint16_t)(p[0] | (p[1] << 8));
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0) v = std::ldexp((double)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(1.0 + m / 1024.0, e - 15);
    return s ? -v : v;
}

int sbb(int code) {
    switch (code) { case 7: return 70; case 3: return 102; case 4: return 134; case 6: return 198; case 8: return 262; default: return 0; }
}

// element t of a superblock, double (independent port of sb_dec)
double sb_ref(int code, const uint8_t* sb, int t, const uint8_t* e8p) {
    const double eff = half_d(sb) * ((double)sb[2 + (t >> 6)] / 255.0);
    switch (code) {
        case 8: return eff * (double)(int8_t)sb[6 + t];
        case 6: {
            const int q = ((sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF) | (((sb[134 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
            return eff * (q - 31.5);
        }
        case 4: return eff * (((sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF) - 7.5);
        case 3: {
            const int q = ((sb[6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((sb[70 + (t >> 3)] >> (t & 7)) & 1) << 2);
            return eff * (q - 3.5);
        }
        case 7: {
            const int b = t >> 3, k = t & 7;
            const double mag = e8p[sb[6 + 2 * b] * 8 + k];
            return eff * (((sb[7 + 2 * b] >> k) & 1) ? -mag : mag);
        }
    }
    return 0;
}
const double kE2M1d[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6};

double mat_ref(int code, const uint8_t* base, int rows, int cols, int r, int c, const uint8_t* e8p) {
    if (code == 9) {
        const uint8_t byte = base[(size_t)r * (cols / 2) + c / 2];
        const int nib = (c & 1) ? (byte >> 4) : (byte & 15);
        const int e = base[(size_t)rows * (cols / 2) + (size_t)r * (cols / 32) + c / 32];
        return kE2M1d[nib] * std::ldexp(1.0, e - 127);
    }
    const size_t el = (size_t)r * cols + c;
    return sb_ref(code, base + (el >> 8) * sbb(code), (int)(el & 255), e8p);
}

void fwht_d(double* s) {
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += 2 * len)
            for (int j = i; j < i + len; ++j) { const double a = s[j], b = s[j + len]; s[j] = a + b; s[j + len] = a - b; }
    for (int i = 0; i < 128; ++i) s[i] /= std::sqrt(128.0);
}

void ref_expert(const uint8_t* slab, uint32_t w2off, int c1, int c2, int flags, const float* z, const uint8_t* e8p, double* y) {
    std::vector<double> x(L), h(I4);
    for (int i = 0; i < L; ++i) x[i] = z[i];
    if (flags & 1) for (int b = 0; b < L; b += 128) fwht_d(x.data() + b);
    for (int r = 0; r < I4; ++r) {
        double acc = 0;
        if (c1 == 9) for (int c = 0; c < L; ++c) acc += mat_ref(9, slab, I4, L, r, c, e8p) * x[c];
        else {
            const uint8_t* rowp = slab + (size_t)r * (L / 256) * sbb(c1);
            for (int s = 0; s < L / 256; ++s)
                for (int t = 0; t < 256; ++t) acc += sb_ref(c1, rowp + (size_t)s * sbb(c1), t, e8p) * x[s * 256 + t];
        }
        const double cl = 16.0 * std::tanh(acc / 16.0);
        h[r] = cl > 0 ? cl * cl : 0.0;
    }
    if (flags & 2) for (int b = 0; b < I4; b += 128) fwht_d(h.data() + b);
    const uint8_t* w2 = slab + w2off;
    for (int r = 0; r < L; ++r) {
        double acc = 0;
        if (c2 == 9) for (int c = 0; c < I4; ++c) acc += mat_ref(9, w2, L, I4, r, c, e8p) * h[c];
        else {
            const uint8_t* rowp = w2 + (size_t)r * (I4 / 256) * sbb(c2);
            for (int s = 0; s < I4 / 256; ++s)
                for (int t = 0; t < 256; ++t) acc += sb_ref(c2, rowp + (size_t)s * sbb(c2), t, e8p) * h[s * 256 + t];
        }
        y[r] = acc;
    }
}

float bf16_round(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Err { double maxabs = 0, num = 0, den = 0; double maxrel_l2 = 0; };
void acc_err(Err& e, const float* y, const double* r) {
    double n = 0, d = 0;
    for (int i = 0; i < L; ++i) {
        const double df = (double)y[i] - r[i];
        e.maxabs = std::max(e.maxabs, std::fabs(df));
        n += df * df; d += r[i] * r[i];
    }
    e.num += n; e.den += d;
    e.maxrel_l2 = std::max(e.maxrel_l2, d > 0 ? std::sqrt(n / d) : 0.0);
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// "avx512q" = avx512 + int8 activations; "avxvnniq" = avx2 + AVX-VNNI int8 activations
bool select_isa(ncx::NcxCpuExpertPool& pool, const char* isa) {
    if (!std::strcmp(isa, "avx512q")) return pool.force_isa("avx512") && pool.set_int8(true);
    if (!std::strcmp(isa, "avxvnniq")) return pool.force_isa("avxvnni") && pool.set_int8(true);
    if (!std::strcmp(isa, "avx2q")) return pool.force_isa("avx2") && pool.set_int8(true);
    pool.set_int8(false);
    return pool.force_isa(isa);
}

static uint16_t f32_to_fp16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (u >> 13) & 0x3FFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}

static void fill_iq_matrix(int code, uint8_t* dst, int rows, int cols, std::mt19937_64& rng) {
    const int nsb = cols / 256;
    const int sbb = ncx::iq_sb_bytes(code);
    std::uniform_int_distribution<int> ub(0, 255);
    const float dmax = (code == ncx::DC_IQ4_XS) ? 0.0005f : (code == ncx::DC_Q8_0 || code == ncx::DC_IQ3_S) ? 0.002f : 0.008f;
    std::uniform_real_distribution<float> fd(-dmax, dmax);
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < nsb; ++s) {
            uint8_t* sb = dst + ((size_t)r * nsb + s) * (size_t)sbb;
            for (int k = 0; k < sbb; ++k) sb[k] = (uint8_t)ub(rng);
            uint16_t d16 = f32_to_fp16(fd(rng));
            if (code == ncx::DC_IQ1_M) {
                uint16_t scw[4];
                std::memcpy(scw, sb + 48, 8);
                scw[0] = (uint16_t)((scw[0] & 0x0FFFu) | ((d16 & 0x000Fu) << 12));
                scw[1] = (uint16_t)((scw[1] & 0x0FFFu) | ((d16 & 0x00F0u) << 8));
                scw[2] = (uint16_t)((scw[2] & 0x0FFFu) | ((d16 & 0x0F00u) << 4));
                scw[3] = (uint16_t)((scw[3] & 0x0FFFu) | (d16 & 0xF000u));
                std::memcpy(sb + 48, scw, 8);
            } else if (code == ncx::DC_Q4_K) {
                uint16_t dm16 = f32_to_fp16(std::fabs(fd(rng)) * 0.25f);
                std::memcpy(sb, &d16, 2);
                std::memcpy(sb + 2, &dm16, 2);
            } else if (code == ncx::DC_Q8_0) {
                for (int ib = 0; ib < 8; ++ib) {
                    uint16_t bd = f32_to_fp16(fd(rng));
                    std::memcpy(sb + ib * 34, &bd, 2);
                }
            } else {
                std::memcpy(sb, &d16, 2);
            }
        }
    }
}

static int run_iq_self_test(const std::vector<int>& thr, int iters, int seed) {
    struct Cfg { int code; const char* name; };
    const Cfg cfgs[] = {
        {ncx::DC_IQ1_S,   "IQ1_S"},
        {ncx::DC_IQ1_M,   "IQ1_M"},
        {ncx::DC_IQ2_XXS, "IQ2_XXS"},
        {ncx::DC_IQ2_XS,  "IQ2_XS"},
        {ncx::DC_IQ2_S,   "IQ2_S"},
        {ncx::DC_IQ3_XXS, "IQ3_XXS"},
        {ncx::DC_IQ3_S,   "IQ3_S"},
        {ncx::DC_IQ4_XS,  "IQ4_XS"},
        {ncx::DC_Q4_K,    "Q4_K"},
        {ncx::DC_Q8_0,    "Q8_0"},
    };
    uint8_t dummy_e8p[2048] = {};
    std::mt19937_64 rng((uint64_t)seed * 2654435761ull + 13u);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;

    std::printf("== synthetic GGUF IQ* / Q4_K / Q8_0 accuracy + bit-exact avxvnni vs avx2 ==\n");
    const int NE = 4, MT = 4;
    std::vector<float> z((size_t)MT * L);
    for (auto& v : z) v = bf16_round(nd(rng));

    ncx::NcxCpuExpertPool pool(std::min(10, std::max(1, (int)std::thread::hardware_concurrency())), dummy_e8p);
    std::printf("default ISA: %s\n", pool.isa());

    for (const auto& c : cfgs) {
        const size_t sbb = (size_t)ncx::iq_sb_bytes(c.code);
        const size_t w1b = (size_t)I4 * (L / 256) * sbb;
        const size_t w2b = (size_t)L * (I4 / 256) * sbb;
        const size_t stride = ((w1b + w2b) + 63u) & ~63ull;
        std::vector<uint8_t> slabs(stride * NE);
        for (int e = 0; e < NE; ++e) {
            fill_iq_matrix(c.code, slabs.data() + e * stride, I4, L, rng);
            fill_iq_matrix(c.code, slabs.data() + e * stride + w1b, L, I4, rng);
        }
        for (int M : {1, MT}) {
            const int NJ = NE * M;
            auto make = [&](float* out) {
                std::vector<ncx::NcxCpuExpertJob> js((size_t)NJ);
                for (int t = 0; t < M; ++t)
                    for (int e = 0; e < NE; ++e) {
                        int q = t * NE + e;
                        js[(size_t)q] = {slabs.data() + e * stride, (uint32_t)w1b, (uint8_t)c.code, (uint8_t)c.code, 0,
                                         z.data() + (size_t)t * L, nullptr, out + (size_t)q * L};
                    }
                return js;
            };
            std::vector<float> yref((size_t)NJ * L), y2((size_t)NJ * L), yv((size_t)NJ * L);
            pool.set_grouping(true);
            pool.set_w1_r4(false);
            select_isa(pool, "scalar");
            auto jref = make(yref.data());
            pool.run(jref.data(), NJ);
            std::vector<double> dref(yref.begin(), yref.end());

            if (select_isa(pool, "avx2")) {
                auto j2 = make(y2.data());
                pool.run(j2.data(), NJ);
                Err er;
                for (int q = 0; q < NJ; ++q) acc_err(er, y2.data() + (size_t)q * L, dref.data() + (size_t)q * L);
                double rl = std::sqrt(er.num / er.den);
                bool ok = std::isfinite(rl) && er.maxrel_l2 < 2.5e-2;
                std::printf("  %-8s M=%d avx2    relL2=%.4e max=%.4e %s\n", c.name, M, rl, er.maxrel_l2, ok ? "PASS" : "FAIL");
                if (!ok) ++fails;
            }
            if (select_isa(pool, "avxvnni")) {
                auto jv = make(yv.data());
                pool.run(jv.data(), NJ);
                size_t diff = 0;
                for (size_t i = 0; i < yv.size(); ++i) if (std::memcmp(&yv[i], &y2[i], 4) != 0) ++diff;
                bool ok = (diff == 0);
                std::printf("  %-8s M=%d avxvnni vs avx2 bit-exact: %zu / %zu differ %s\n", c.name, M, diff, yv.size(), ok ? "PASS" : "FAIL");
                if (!ok) ++fails;
            }
            if (c.code >= ncx::DC_IQ1_M && c.code <= ncx::DC_IQ3_S) {
                // Verify W1_R4 cache path: algebraically identical to IQ (relL2 < 1e-5, ~1 ULP sum order)
                // and bit-exact between avxvnni and avx2.
                pool.set_w1_r4(true, /*sync_build=*/true);
                std::vector<float> yr2((size_t)NJ * L), yrv((size_t)NJ * L);
                if (select_isa(pool, "avx2")) {
                    auto jr2 = make(yr2.data());
                    for (auto& j : jr2) j.flags |= ncx::NCX_CPUX_FLAG_IMMUTABLE_W1;
                    pool.run(jr2.data(), NJ);  // populate W1_R4 cache
                    pool.run(jr2.data(), NJ);  // exercise cached W1_R4 path
                    std::vector<double> dy2(y2.begin(), y2.end());
                    Err er;
                    for (int q = 0; q < NJ; ++q) acc_err(er, yr2.data() + (size_t)q * L, dy2.data() + (size_t)q * L);
                    double rl = std::sqrt(er.num / er.den);
                    // Exact integer W1 math (~1e-7 relL2); 5e-4 accommodates rare 1-ULP tie-flips in W2's Q8_K quantizer
                    bool ok = std::isfinite(rl) && er.maxrel_l2 < 5e-4;
                    std::printf("  %-8s M=%d W1_R4 vs IQ relL2=%.3e max_abs=%.3e %s\n", c.name, M, rl, er.maxabs, ok ? "PASS" : "FAIL");
                    if (!ok) ++fails;
                }
                if (select_isa(pool, "avxvnni")) {
                    auto jrv = make(yrv.data());
                    for (auto& j : jrv) j.flags |= ncx::NCX_CPUX_FLAG_IMMUTABLE_W1;
                    pool.run(jrv.data(), NJ);
                    size_t diff = 0;
                    for (size_t i = 0; i < yrv.size(); ++i) if (std::memcmp(&yrv[i], &yr2[i], 4) != 0) ++diff;
                    bool ok = (diff == 0);
                    std::printf("  %-8s M=%d W1_R4 avxvnni vs avx2 bit-exact: %zu / %zu differ %s\n", c.name, M, diff, yrv.size(), ok ? "PASS" : "FAIL");
                    if (!ok) ++fails;
                }
                if (M == 1 && c.code == ncx::DC_IQ3_S && select_isa(pool, "avx2")) {
                    // Verify mutable W1 buffer without NCX_CPUX_FLAG_IMMUTABLE_W1 bypasses R4 cache (no stale reuse)
                    std::vector<uint8_t> mut_slab(slabs.begin(), slabs.begin() + stride);
                    std::vector<float> ym1(L), ym2(L), ym2_ref(L);
                    ncx::NcxCpuExpertJob jm{};
                    jm.slab = mut_slab.data(); jm.w2off = (uint32_t)w1b; jm.c1 = (uint8_t)c.code; jm.c2 = (uint8_t)c.code;
                    jm.flags = 0; jm.z = z.data(); jm.y = ym1.data();
                    pool.run(&jm, 1);
                    for (size_t k = 0; k < w1b; ++k) mut_slab[k] ^= 0x5Au;
                    jm.y = ym2.data();
                    pool.run(&jm, 1);
                    pool.set_w1_r4(false);
                    jm.y = ym2_ref.data();
                    pool.run(&jm, 1);
                    size_t sdiff = 0;
                    for (int i = 0; i < L; ++i) if (std::memcmp(&ym2[i], &ym2_ref[i], 4) != 0) ++sdiff;
                    bool ok = (sdiff == 0);
                    std::printf("  %-8s W1_R4 mutable-slab bypass (no IMMUTABLE_W1 flag): %zu / %d differ %s\n", c.name, sdiff, L, ok ? "PASS" : "FAIL");
                    if (!ok) ++fails;
                }
                pool.set_w1_r4(false);
            }
        }
    }

    std::printf("\n== synthetic IQ* speed benchmark (64 cold experts x M=1 and 16 experts x M=4) ==\n");
    std::printf("%-8s %3s %-8s %2s %10s %10s %10s\n", "codec", "thr", "isa", "M", "ms/run", "experts/s", "GiB/s");
    for (const auto& c : cfgs) {
        const size_t sbb = (size_t)ncx::iq_sb_bytes(c.code);
        const size_t w1b = (size_t)I4 * (L / 256) * sbb;
        const size_t w2b = (size_t)L * (I4 / 256) * sbb;
        const size_t stride = ((w1b + w2b) + 63u) & ~63ull;
        const int NB = 64;
        std::vector<uint8_t> slabs(stride * NB);
        for (int e = 0; e < NB; ++e) {
            fill_iq_matrix(c.code, slabs.data() + e * stride, I4, L, rng);
            fill_iq_matrix(c.code, slabs.data() + e * stride + w1b, L, I4, rng);
        }
        std::vector<float> zb((size_t)NB * L), yb((size_t)NB * L);
        for (auto& v : zb) v = bf16_round(nd(rng));
        for (int T : thr) {
            ncx::NcxCpuExpertPool bpool(T, dummy_e8p);
            for (int M : {1, 4}) {
                const int E = M == 1 ? NB : NB / 4;
                const int NJ = E * M;
                std::vector<ncx::NcxCpuExpertJob> js((size_t)NJ);
                for (int t = 0; t < M; ++t)
                    for (int e = 0; e < E; ++e) {
                        int q = t * E + e;
                        js[(size_t)q] = {slabs.data() + e * stride, (uint32_t)w1b, (uint8_t)c.code, (uint8_t)c.code, 0,
                                         zb.data() + (size_t)t * L, nullptr, yb.data() + (size_t)q * L};
                    }
                const double bytes = (double)E * (double)(w1b + w2b);
                for (const char* isa : {"avx2", "avxvnni"}) {
                    if (!select_isa(bpool, isa)) continue;
                    bpool.set_grouping(true);
                    bpool.run(js.data(), NJ);  // warmup
                    double best = 1e30;
                    for (int it = 0; it < iters; ++it) {
                        const double a = now_s();
                        bpool.run(js.data(), NJ);
                        best = std::min(best, now_s() - a);
                    }
                    std::printf("%-8s %3d %-8s %2d %10.2f %10.0f %10.2f\n", c.name, T, isa, M, best * 1e3, NJ / best, bytes / best / 1073741824.0);
                }
            }
            if (T > 1) {
                // Realistic decode latency (row-split mode): n=1 and n=4 miss experts per call
                std::vector<ncx::NcxCpuExpertJob> js((size_t)NB);
                for (int e = 0; e < NB; ++e)
                    js[(size_t)e] = {slabs.data() + e * stride, (uint32_t)w1b, (uint8_t)c.code, (uint8_t)c.code, 0,
                                     zb.data() + (size_t)e * L, nullptr, yb.data() + (size_t)e * L};
                for (int nper : {1, 4}) {
                    const int runs = NB / nper;
                    for (const char* isa : {"avx2", "avxvnni"}) {
                        if (!select_isa(bpool, isa)) continue;
                        bpool.set_grouping(true);
                        bpool.run(js.data(), nper);
                        double best = 1e30;
                        for (int it = 0; it < iters; ++it) {
                            const double a = now_s();
                            for (int r = 0; r < runs; ++r) bpool.run(js.data() + (size_t)r * nper, nper);
                            best = std::min(best, (now_s() - a) / runs);
                        }
                        char m[16]; std::snprintf(m, sizeof m, "n%d", nper);
                        std::printf("%-8s %3d %-8s %2s %10.3f %10.0f %10.2f\n", c.name, T, isa, m, best * 1e3, nper / best, (double)nper * (double)(w1b + w2b) / best / 1073741824.0);
                    }
                }
            }
        }
    }
    std::printf("\nIQ SELF-TEST RESULT: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}

std::string pair_name(int c1, int c2) {
    auto n = [](int c) { return c == 7 ? std::string("E8P") : c == 3 ? std::string("S3K") : c == 9 ? std::string("MX4") : std::to_string(c); };
    return n(c1) + "/" + n(c2);
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && !std::strcmp(argv[1], "--iq-test")) {
        int iters = 5, seed = 1;
        std::vector<int> thr = {1, 10};
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
            if (a == "--iters") iters = std::atoi(nx());
            else if (a == "--seed") seed = std::atoi(nx());
            else if (a == "--threads") {
                thr.clear();
                std::string s = nx();
                size_t p = 0;
                while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); thr.push_back(std::atoi(s.substr(p, q - p).c_str())); p = q + 1; }
            }
        }
        return run_iq_self_test(thr, iters, seed);
    }
    if (argc < 2) { std::fprintf(stderr, "usage: %s <pack.strata|--iq-test> [--n-acc N] [--n-bench N] [--threads 1,8,16] [--iters N] [--gpu]\n", argv[0]); return 1; }
    std::string path = argv[1];
    int n_acc = 60, n_bench = 480, iters = 3, seed = 1;
    bool gpu = false, indep = false;
    int stress = 0;
    bool lat_only = false, use_mmap = false;
    std::vector<int> thr = {1, 8, 16};
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return i + 1 < argc ? argv[++i] : (char*)"0"; };
        if (a == "--n-acc") n_acc = std::atoi(nx());
        else if (a == "--n-bench") n_bench = std::atoi(nx());
        else if (a == "--iters") iters = std::atoi(nx());
        else if (a == "--seed") seed = std::atoi(nx());
        else if (a == "--gpu") gpu = true;
        else if (a == "--indep") indep = true;
        else if (a == "--stress") stress = std::atoi(nx());
        else if (a == "--lat-only") lat_only = true;
        else if (a == "--mmap") use_mmap = true;
        else if (a == "--threads") {
            thr.clear();
            std::string s = nx();
            size_t p = 0;
            while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); thr.push_back(std::atoi(s.substr(p, q - p).c_str())); p = q + 1; }
        }
    }
    ncx::Pack pk;
    std::string err;
    if (!pk.open(path, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    if (!pk.have_e8p) { std::fprintf(stderr, "no e8p table\n"); return 1; }
    int e8max = 0;
    for (int i = 0; i < 2048; ++i) e8max = std::max(e8max, (int)pk.e8p[i]);
    std::printf("pack %s: %zu experts, e8p max magnitude %d\n", path.c_str(), pk.experts.size(), e8max);

    // ---- codec pair census, then pick experts round-robin over the pairs, spread over the layers ----
    std::map<std::pair<int, int>, std::vector<size_t>> by_pair;
    for (size_t i = 0; i < pk.experts.size(); ++i) by_pair[{pk.experts[i].c1, pk.experts[i].c2}].push_back(i);
    for (auto& kv : by_pair) std::printf("  pair %-8s c1=%d c2=%d: %zu experts\n", pair_name(kv.first.first, kv.first.second).c_str(), kv.first.first, kv.first.second, kv.second.size());
    std::mt19937_64 rng((uint64_t)seed * 7919u + 17u);
    auto pick = [&](int n) {
        std::vector<size_t> out;
        std::vector<std::vector<size_t>> pools;
        for (auto& kv : by_pair) { auto v = kv.second; std::shuffle(v.begin(), v.end(), rng); pools.push_back(v); }
        std::vector<size_t> pos(pools.size(), 0);
        while ((int)out.size() < n) {
            bool any = false;
            for (size_t p = 0; p < pools.size() && (int)out.size() < n; ++p)
                if (pos[p] < pools[p].size()) { out.push_back(pools[p][pos[p]++]); any = true; }
            if (!any) break;
        }
        return out;
    };
    const std::vector<size_t> acc_ids = pick(n_acc);
    const std::vector<size_t> bench_ids = pick(n_bench);

    auto eff_flags = [](const ncx::Expert& x) {
        uint16_t fl = x.flags;
        if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    // slabs copied into plain host RAM (as in the engine's RAM tier)
    auto load = [&](const std::vector<size_t>& ids, std::vector<uint8_t*>& ptrs, uint64_t& total) {
        total = 0;
        for (size_t id : ids) total += (pk.experts[id].bytes + 63) & ~63ull;
#if defined(_WIN32)
        uint8_t* buf = (uint8_t*)_aligned_malloc((size_t)total, 64);
#else
        uint8_t* buf = (uint8_t*)std::aligned_alloc(64, (size_t)total);
#endif
        uint64_t o = 0;
        ptrs.clear();
        for (size_t id : ids) {
            const ncx::Expert& x = pk.experts[id];
            if (!pk.pread_all(buf + o, x.off, x.bytes)) { std::fprintf(stderr, "pread failed\n"); std::exit(1); }
            ptrs.push_back(buf + o);
            o += (x.bytes + 63) & ~63ull;
        }
        return buf;
    };
    std::vector<uint8_t*> acc_ptr, bench_ptr;  // (--mmap: the bench set points into the pack mapping instead)
    uint64_t acc_bytes = 0, bench_bytes = 0;
    double t0 = now_s();
    uint8_t* acc_buf = load(acc_ids, acc_ptr, acc_bytes);
    uint8_t* bench_buf = load(bench_ids, bench_ptr, bench_bytes);
    if (use_mmap) {  // compute straight from the page-cache mapping of the pack (first pass faults the pages in)
        for (size_t j = 0; j < bench_ids.size(); ++j) bench_ptr[j] = const_cast<uint8_t*>(pk.map) + pk.experts[bench_ids[j]].off;
        std::printf("bench set: slabs read from the pack mmap\n");
    }
    std::printf("loaded %zu acc experts (%.3f GiB) + %zu bench experts (%.3f GiB) in %.1f s\n", acc_ids.size(), acc_bytes / 1073741824.0,
                bench_ids.size(), bench_bytes / 1073741824.0, now_s() - t0);

    // ---- inputs: z ~ N(0,1), rounded to bf16 (what the engine's latent holds), one per expert ----
    std::normal_distribution<float> nd(0.f, 1.f);
    const int NA = (int)acc_ids.size();
    std::vector<float> zs((size_t)NA * L);
    for (auto& v : zs) v = bf16_round(nd(rng));

    // ---- double reference (threaded) ----
    t0 = now_s();
    std::vector<double> yref((size_t)NA * L);
    {
        std::vector<std::thread> th;
        const int nt = std::min(16, NA);
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&, t] {
                for (int j = t; j < NA; j += nt) {
                    const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
                    ref_expert(acc_ptr[(size_t)j], x.w2off, x.c1, x.c2, eff_flags(x), zs.data() + (size_t)j * L, pk.e8p, yref.data() + (size_t)j * L);
                }
            });
        for (auto& t : th) t.join();
    }
    std::printf("double reference: %.1f s\n", now_s() - t0);

    auto make_jobs = [&](const std::vector<size_t>& ids, const std::vector<uint8_t*>& ptrs, const float* z, int zstride, float* y) {
        std::vector<ncx::NcxCpuExpertJob> jobs(ids.size());
        for (size_t j = 0; j < ids.size(); ++j) {
            const ncx::Expert& x = pk.experts[ids[j]];
            jobs[j] = {ptrs[j], x.w2off, x.c1, x.c2, eff_flags(x), z + (size_t)j * zstride, nullptr, y + j * L};
        }
        return jobs;
    };

    // ---- accuracy per ISA ----
    int fails = 0;
    const char* isas[] = {"scalar", "avx1", "avx2", "avx512", "avx2q", "avxvnniq", "avx512q"};
    std::vector<float> ycpu((size_t)NA * L);
    std::vector<float> ybest, yavx2q;
    std::string best_isa;
    {
        ncx::NcxCpuExpertPool pool(std::min(16, std::max(1, (int)std::thread::hardware_concurrency())), pk.e8p);
        std::printf("default ISA: %s\n", pool.isa());
        if (pool.force_isa("avx2") && pool.set_int8(true)) {
            if (pool.force_isa("unsupported") || std::strcmp(pool.isa(), "avx2") || !pool.int8()) {
                std::fprintf(stderr, "failed ISA change lost the AVX2 int8 kernel\n");
                ++fails;
            }
            const bool switched = pool.force_isa("avx512");
            if (switched ? pool.int8() : (!pool.int8() || std::strcmp(pool.isa(), "avx2"))) {
                std::fprintf(stderr, "inconsistent int8 state after AVX-512 selection\n");
                ++fails;
            }
        }
        std::printf("\n== accuracy vs double reference (rel L2 = ||y-ref||/||ref|| pooled; max per expert) ==\n");
        std::printf("%-7s %-8s %4s %12s %12s %12s\n", "isa", "pair", "n", "max_abs", "relL2_pool", "relL2_max");
        for (const char* isa : isas) {
            if (!select_isa(pool, isa)) { std::printf("%-7s (not supported)\n", isa); continue; }
            const bool qmode = isa[std::strlen(isa) - 1] == 'q';
            std::fill(ycpu.begin(), ycpu.end(), NAN);
            auto jobs = make_jobs(acc_ids, acc_ptr, zs.data(), L, ycpu.data());
            pool.run(jobs.data(), (int)jobs.size());
            std::map<std::pair<int, int>, Err> pe;
            Err all;
            for (int j = 0; j < NA; ++j) {
                const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
                acc_err(pe[{x.c1, x.c2}], ycpu.data() + (size_t)j * L, yref.data() + (size_t)j * L);
                acc_err(all, ycpu.data() + (size_t)j * L, yref.data() + (size_t)j * L);
            }
            for (auto& kv : pe)
                std::printf("%-7s %-8s %4d %12.4e %12.4e %12.4e\n", isa, pair_name(kv.first.first, kv.first.second).c_str(),
                            (int)std::count_if(acc_ids.begin(), acc_ids.end(), [&](size_t id) { return pk.experts[id].c1 == kv.first.first && pk.experts[id].c2 == kv.first.second; }),
                            kv.second.maxabs, std::sqrt(kv.second.num / kv.second.den), kv.second.maxrel_l2);
            const double rl = std::sqrt(all.num / all.den);
            const bool ok = std::isfinite(rl) && all.maxrel_l2 < (qmode ? 2e-2 : 1e-4);
            std::printf("%-7s %-8s %4d %12.4e %12.4e %12.4e  %s\n", isa, "ALL", NA, all.maxabs, rl, all.maxrel_l2, ok ? "PASS" : "FAIL");
            if (!ok) ++fails;
            // the row-split layouts (few jobs per run) must give bit-identical results to the whole-expert layout
            {
                std::vector<float> y2((size_t)NA * L, NAN);
                auto j2 = make_jobs(acc_ids, acc_ptr, zs.data(), L, y2.data());
                int o = 0, g = 1;
                while (o < NA) { const int c = std::min(g, NA - o); if (g & 1) pool.run(j2.data() + o, c); else { pool.submit(j2.data() + o, c); volatile double spin = 0; for (int q = 0; q < 20000; ++q) spin = spin + q; pool.wait(); } o += c; g = g % 7 + 1; }
                size_t mism = 0;
                for (size_t i = 0; i < y2.size(); ++i) if (std::memcmp(&y2[i], &ycpu[i], 4) != 0) ++mism;
                std::printf("%-7s split-layout runs (n=1..7 per call, run + submit/wait) vs one batch: %zu / %zu floats differ  %s\n", isa, mism, y2.size(),
                            mism ? "FAIL" : "PASS");
                if (mism) ++fails;
            }
            if (!qmode) ybest = ycpu;
            if (!qmode) best_isa = isa;
            if (!std::strcmp(isa, "avx2q")) yavx2q = ycpu;
            if (!std::strcmp(isa, "avxvnniq") && !yavx2q.empty()) {
                size_t qdiff = 0;
                for (size_t i = 0; i < ycpu.size(); ++i) if (std::memcmp(&ycpu[i], &yavx2q[i], 4) != 0) ++qdiff;
                std::printf("%-8s bit-exact parity vs avx2q: %zu / %zu floats differ  %s\n", isa, qdiff, ycpu.size(),
                            qdiff ? "FAIL" : "PASS");
                if (qdiff) ++fails;
            }
        }
        // stress: many small runs with random job subsets (pool hand-over races would show as wrong or missing y)
        if (stress > 0 && select_isa(pool, best_isa.c_str())) {
            std::mt19937 r2(12345);
            size_t bad = 0;
            std::vector<float> y3((size_t)8 * L);
            for (int it = 0; it < stress; ++it) {
                const int c = 1 + (int)(r2() % 6);
                std::vector<ncx::NcxCpuExpertJob> js;
                std::vector<int> src;
                for (int k = 0; k < c; ++k) {
                    const int j = (int)(r2() % (unsigned)NA);
                    if (std::find(src.begin(), src.end(), j) != src.end()) continue;  // distinct experts: no grouping
                    const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
                    js.push_back({acc_ptr[(size_t)j], x.w2off, x.c1, x.c2, eff_flags(x), zs.data() + (size_t)j * L, nullptr, y3.data() + src.size() * L});
                    src.push_back(j);
                }
                std::fill(y3.begin(), y3.end(), NAN);
                const int cn = (int)js.size();
                if (it & 1) pool.run(js.data(), cn); else { pool.submit(js.data(), cn); pool.wait(); }
                for (int k = 0; k < cn; ++k)
                    if (std::memcmp(y3.data() + (size_t)k * L, ybest.data() + (size_t)src[(size_t)k] * L, sizeof(float) * L) != 0) ++bad;
            }
            std::printf("stress   %d runs of 1..6 random jobs (%s, %d threads): %zu wrong outputs  %s\n", stress, best_isa.c_str(), pool.threads(), bad,
                        bad ? "FAIL" : "PASS");
            if (bad) ++fails;
        }
    }

    // ---- GPU comparison ----
    if (gpu) {
        std::printf("\n== GPU (launch_expert_pairs) vs double reference and vs CPU %s ==\n", best_isa.c_str());
        uint8_t* d_slabs = nullptr;
        CK(cudaMalloc(&d_slabs, (size_t)acc_bytes));
        CK(cudaMemcpy(d_slabs, acc_buf, (size_t)acc_bytes, cudaMemcpyHostToDevice));
        std::vector<ncx::ExpDesc> tab((size_t)NA);
        std::vector<int> ids((size_t)NA);
        for (int j = 0; j < NA; ++j) {
            const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
            tab[(size_t)j] = {d_slabs + (acc_ptr[(size_t)j] - acc_buf), x.w2off, x.c1, x.c2, eff_flags(x)};
            ids[(size_t)j] = j;
        }
        std::vector<__nv_bfloat16> zb((size_t)NA * L);
        for (size_t i = 0; i < zb.size(); ++i) zb[i] = __float2bfloat16(zs[i]);
        ncx::ExpDesc* d_tab; int* d_ids; __nv_bfloat16* d_z; uint8_t* d_e8p;
        ncx::ExpertScratch sc;
        CK(cudaMalloc(&d_tab, tab.size() * sizeof(ncx::ExpDesc)));
        CK(cudaMalloc(&d_ids, ids.size() * 4));
        CK(cudaMalloc(&d_z, zb.size() * 2));
        CK(cudaMalloc(&d_e8p, 2048));
        CK(cudaMalloc(&sc.zp, (size_t)NA * L * 4));
        CK(cudaMalloc(&sc.zh, (size_t)NA * L * 4));
        CK(cudaMalloc(&sc.h, (size_t)NA * I4 * 4));
        CK(cudaMalloc(&sc.a, (size_t)NA * I4 * 4));
        CK(cudaMalloc(&sc.y, (size_t)NA * L * 4));
        CK(cudaMemcpy(d_tab, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_z, zb.data(), zb.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_e8p, pk.e8p, 2048, cudaMemcpyHostToDevice));
        ncx::launch_expert_prep(d_z, NA, sc, 0);
        ncx::launch_expert_pairs(d_tab, d_ids, nullptr, NA, 1, 16.0f, d_e8p, sc, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> yg((size_t)NA * L);
        CK(cudaMemcpy(yg.data(), sc.y, yg.size() * 4, cudaMemcpyDeviceToHost));
        std::map<std::pair<int, int>, Err> pg, pc;
        Err ag, ac;
        std::vector<double> ygd(yg.size());
        for (size_t i = 0; i < yg.size(); ++i) ygd[i] = yg[i];
        for (int j = 0; j < NA; ++j) {
            const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
            acc_err(pg[{x.c1, x.c2}], yg.data() + (size_t)j * L, yref.data() + (size_t)j * L);
            acc_err(ag, yg.data() + (size_t)j * L, yref.data() + (size_t)j * L);
            acc_err(pc[{x.c1, x.c2}], ybest.data() + (size_t)j * L, ygd.data() + (size_t)j * L);
            acc_err(ac, ybest.data() + (size_t)j * L, ygd.data() + (size_t)j * L);
        }
        std::printf("%-8s %12s %12s | %12s %12s %12s\n", "pair", "gpu_maxabs", "gpu_relL2", "cpu-gpu_abs", "cpu-gpu_relL2", "relL2_max");
        for (auto& kv : pg) {
            const Err& c = pc[kv.first];
            std::printf("%-8s %12.4e %12.4e | %12.4e %12.4e %12.4e\n", pair_name(kv.first.first, kv.first.second).c_str(), kv.second.maxabs,
                        std::sqrt(kv.second.num / kv.second.den), c.maxabs, std::sqrt(c.num / c.den), c.maxrel_l2);
        }
        const double rlc = std::sqrt(ac.num / ac.den);
        const bool ok = std::isfinite(rlc) && ac.maxrel_l2 < 1e-4;
        std::printf("%-8s %12.4e %12.4e | %12.4e %12.4e %12.4e  %s\n", "ALL", ag.maxabs, std::sqrt(ag.num / ag.den), ac.maxabs, rlc, ac.maxrel_l2, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
        cudaFree(d_slabs); cudaFree(d_tab); cudaFree(d_ids); cudaFree(d_z); cudaFree(d_e8p);
        cudaFree(sc.zp); cudaFree(sc.zh); cudaFree(sc.h); cudaFree(sc.a); cudaFree(sc.y);
    }

    // ---- multi-token: 8 tokens through each of 6 experts (one per codec pair), jobs in token-major order ----
    {
        const int MT = 8;
        std::vector<int> pick6;  // indices into acc_ids
        std::map<std::pair<int, int>, int> seen;
        for (int j = 0; j < NA; ++j) {
            const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
            if (!seen.count({x.c1, x.c2})) { seen[{x.c1, x.c2}] = j; pick6.push_back(j); }
        }
        const int NE = (int)pick6.size(), NJ = NE * MT;
        std::vector<float> zt((size_t)MT * L);
        for (auto& v : zt) v = bf16_round(nd(rng));
        std::vector<double> yr((size_t)NJ * L);
        std::vector<std::thread> th;
        for (int t = 0; t < std::min(16, NJ); ++t)
            th.emplace_back([&, t] {
                for (int q = t; q < NJ; q += std::min(16, NJ)) {
                    const int tok = q / NE, e = q % NE;
                    const ncx::Expert& x = pk.experts[acc_ids[(size_t)pick6[(size_t)e]]];
                    ref_expert(acc_ptr[(size_t)pick6[(size_t)e]], x.w2off, x.c1, x.c2, eff_flags(x), zt.data() + (size_t)tok * L, pk.e8p, yr.data() + (size_t)q * L);
                }
            });
        for (auto& t : th) t.join();
        std::printf("\n== multi-token grouping: %d experts x %d tokens (jobs token-major) ==\n", NE, MT);
        ncx::NcxCpuExpertPool pool(8, pk.e8p);
        for (const char* isa : {"avx512", "avx2", "avx1", "scalar"}) {
            for (int grp = 1; grp >= 0; --grp) {
                if (!select_isa(pool, isa)) continue;
                pool.set_grouping(grp != 0);
                std::vector<float> yt((size_t)NJ * L, NAN);
                std::vector<ncx::NcxCpuExpertJob> jobs((size_t)NJ);
                for (int q = 0; q < NJ; ++q) {
                    const int tok = q / NE, e = q % NE;
                    const ncx::Expert& x = pk.experts[acc_ids[(size_t)pick6[(size_t)e]]];
                    jobs[(size_t)q] = {acc_ptr[(size_t)pick6[(size_t)e]], x.w2off, x.c1, x.c2, eff_flags(x), zt.data() + (size_t)tok * L, nullptr, yt.data() + (size_t)q * L};
                }
                pool.run(jobs.data(), NJ);
                Err e;
                for (int q = 0; q < NJ; ++q) acc_err(e, yt.data() + (size_t)q * L, yr.data() + (size_t)q * L);
                const bool ok = std::isfinite(e.maxrel_l2) && e.maxrel_l2 < 1e-4;
                std::printf("%-7s grouping=%d  max_abs %.4e  relL2_pool %.4e  relL2_max %.4e  %s\n", isa, grp, e.maxabs, std::sqrt(e.num / e.den),
                            e.maxrel_l2, ok ? "PASS" : "FAIL");
                if (!ok) ++fails;
            }
        }
        pool.set_grouping(true);
    }

    // ---- col-major MXFP4 W2 zero-skip (W2_COL, AVX2): FP64 accuracy, n=1..7 split-layout invariance, M=8 grouping ----
    {
        std::vector<int> cm_idx;
        for (int j = 0; j < NA; ++j) { const auto& x = pk.experts[acc_ids[(size_t)j]]; if (x.c2 == 9 && !(eff_flags(x) & 2u)) cm_idx.push_back(j); }
        const int NC = (int)cm_idx.size();
        ncx::NcxCpuExpertPool cpool(8, pk.e8p);
        std::printf("\n== col-major MXFP4 W2 zero-skip (flags|=%u, %d experts) ==\n", (unsigned)ncx::NCX_CPUX_FLAG_W2_COL, NC);
        if (NC == 0 || !select_isa(cpool, "avx2")) {
            std::printf("avx2    col-major W2: SKIP (%s)\n", NC == 0 ? "no MXFP4 W2 experts" : "avx2 unavailable");
        } else {
            std::vector<std::vector<uint8_t>> cslabs((size_t)NC);
            std::vector<ncx::NcxCpuExpertJob> cjobs((size_t)NC);
            std::vector<float> cy((size_t)NC * L, NAN);
            for (int i = 0; i < NC; ++i) {
                const int j = cm_idx[(size_t)i]; const ncx::Expert& x = pk.experts[acc_ids[(size_t)j]];
                cslabs[(size_t)i].assign(acc_ptr[(size_t)j], acc_ptr[(size_t)j] + x.bytes);
                ncx::repack_mxfp4_w2_colmajor(cslabs[(size_t)i].data() + x.w2off);
                cjobs[(size_t)i] = {cslabs[(size_t)i].data(), x.w2off, x.c1, x.c2, (uint16_t)(eff_flags(x) | ncx::NCX_CPUX_FLAG_W2_COL), zs.data() + (size_t)j * L, nullptr, cy.data() + (size_t)i * L};
            }
            cpool.run(cjobs.data(), NC);
            Err e; for (int i = 0; i < NC; ++i) acc_err(e, cy.data() + (size_t)i * L, yref.data() + (size_t)cm_idx[(size_t)i] * L);
            const bool aok = std::isfinite(e.maxrel_l2) && e.maxrel_l2 < 1e-4;
            std::printf("avx2    col-major vs FP64  max_abs %.4e  relL2_pool %.4e  relL2_max %.4e  %s\n", e.maxabs, std::sqrt(e.num / e.den), e.maxrel_l2, aok ? "PASS" : "FAIL");
            if (!aok) ++fails;
            for (int nth : thr) {
                ncx::NcxCpuExpertPool tp(nth, pk.e8p);
                if (!select_isa(tp, "avx2")) continue;
                std::vector<float> yb((size_t)NC * L), ys((size_t)NC * L);
                std::vector<ncx::NcxCpuExpertJob> jb = cjobs, js = cjobs;
                for (int i = 0; i < NC; ++i) { jb[(size_t)i].y = yb.data() + (size_t)i * L; js[(size_t)i].y = ys.data() + (size_t)i * L; }
                tp.run(jb.data(), NC);
                for (int o = 0, s = 1; o < NC; o += s, s = (s % 7) + 1) tp.run(js.data() + o, std::min(s, NC - o));
                size_t bd = 0;
                for (size_t k = 0; k < yb.size(); ++k) if (std::memcmp(&yb[k], &ys[k], 4) != 0) ++bd;
                std::printf("avx2    thr=%-2d split-layout (n=1..7) vs batch: %zu / %zu floats differ  %s\n", nth, bd, yb.size(), bd == 0 ? "PASS" : "FAIL");
                if (bd != 0) ++fails;
            }
            const int MG = std::min(NC, 3), MT = 8;
            std::vector<float> zt((size_t)MT * L), yt((size_t)(MG * MT) * L);
            std::vector<double> yr((size_t)(MG * MT) * L);
            for (auto& v : zt) v = bf16_round(nd(rng));
            for (int q = 0; q < MG * MT; ++q) {
                const ncx::Expert& x = pk.experts[acc_ids[(size_t)cm_idx[(size_t)(q % MG)]]];
                ref_expert(acc_ptr[(size_t)cm_idx[(size_t)(q % MG)]], x.w2off, x.c1, x.c2, eff_flags(x), zt.data() + (size_t)(q / MG) * L, pk.e8p, yr.data() + (size_t)q * L);
            }
            for (int grp = 1; grp >= 0; --grp) {
                cpool.set_grouping(grp != 0);
                Err ge;
                for (int mt = 2; mt <= MT; ++mt) {
                    std::fill(yt.begin(), yt.begin() + (size_t)(MG * mt) * L, NAN);
                    std::vector<ncx::NcxCpuExpertJob> gj((size_t)(MG * mt));
                    for (int q = 0; q < MG * mt; ++q) {
                        const int i = q % MG; const ncx::Expert& x = pk.experts[acc_ids[(size_t)cm_idx[(size_t)i]]];
                        gj[(size_t)q] = {cslabs[(size_t)i].data(), x.w2off, x.c1, x.c2, (uint16_t)(eff_flags(x) | ncx::NCX_CPUX_FLAG_W2_COL), zt.data() + (size_t)(q / MG) * L, nullptr, yt.data() + (size_t)q * L};
                    }
                    cpool.run(gj.data(), MG * mt);
                    for (int q = 0; q < MG * mt; ++q) acc_err(ge, yt.data() + (size_t)q * L, yr.data() + (size_t)q * L);
                }
                const bool gok = std::isfinite(ge.maxrel_l2) && ge.maxrel_l2 < 1e-4;
                std::printf("avx2    col-major M=2..%d grouping=%d  max_abs %.4e  relL2_pool %.4e  relL2_max %.4e  %s\n", MT, grp, ge.maxabs, std::sqrt(ge.num / ge.den), ge.maxrel_l2, gok ? "PASS" : "FAIL");
                if (!gok) ++fails;
            }
            cpool.set_grouping(true);
        }
    }

    // ---- speed: batch throughput over the bench set (working set > L3), per thread count, ISA and codec pair ----
    const int NB = (int)bench_ids.size();
    std::vector<float> zb((size_t)NB * L), yb((size_t)NB * L);
    for (auto& v : zb) v = bf16_round(nd(rng));
    std::printf("\n== speed (bench set %d experts, %.3f GiB; GiB/s = slab bytes read / s) ==\n", NB, bench_bytes / 1073741824.0);
    std::printf("%-7s %3s %-10s %5s %10s %10s %10s\n", "isa", "thr", "mode", "n", "ms/run", "experts/s", "GiB/s");
    for (int T : thr) {
        ncx::NcxCpuExpertPool pool(T, pk.e8p);
        for (const char* isa : {"avx512q", "avx512", "avxvnniq", "avx2q", "avx2", "avx1"}) {
            if (!select_isa(pool, isa)) continue;
            // whole bench set in one run()
            auto jobs = make_jobs(bench_ids, bench_ptr, zb.data(), L, yb.data());
            {  // first pass over the set (with --mmap: page faults from the page cache / disk)
                const double a0 = now_s();
                pool.run(jobs.data(), NB);
                const double d0 = now_s() - a0;
                std::printf("%-7s %3d %-10s %5d %10.2f %10.0f %10.2f\n", isa, T, "first-run", NB, d0 * 1e3, NB / d0, bench_bytes / d0 / 1073741824.0);
            }
            double best = 1e30;
            for (int it = 0; it < (lat_only ? 0 : iters); ++it) { const double a = now_s(); pool.run(jobs.data(), NB); best = std::min(best, now_s() - a); }
            if (!lat_only) std::printf("%-7s %3d %-10s %5d %10.2f %10.0f %10.2f\n", isa, T, "batch-all", NB, best * 1e3, NB / best, bench_bytes / best / 1073741824.0);
            if (T > 1 && indep) {
                // scaling check without the shared pool: T plain threads, each with a 1-thread pool on its own slice
                std::vector<std::unique_ptr<ncx::NcxCpuExpertPool>> pp;
                for (int t = 0; t < T; ++t) {
                    pp.emplace_back(new ncx::NcxCpuExpertPool(1, pk.e8p));
                    select_isa(*pp.back(), isa);
                }
                double bi = 1e30;
                for (int it = 0; it < iters; ++it) {
                    const double a = now_s();
                    std::vector<std::thread> th;
                    for (int t = 0; t < T; ++t)
                        th.emplace_back([&, t] {
                            const int lo = NB * t / T, hi = NB * (t + 1) / T;
                            pp[(size_t)t]->run(jobs.data() + lo, hi - lo);
                        });
                    for (auto& x : th) x.join();
                    bi = std::min(bi, now_s() - a);
                }
                std::printf("%-7s %3d %-10s %5d %10.2f %10.0f %10.2f\n", isa, T, "indep-thr", NB, bi * 1e3, NB / bi, bench_bytes / bi / 1073741824.0);
            }
            // per codec pair
            std::map<std::pair<int, int>, std::vector<int>> pj;
            for (int j = 0; j < NB; ++j) pj[{jobs[(size_t)j].c1, jobs[(size_t)j].c2}].push_back(j);
            for (auto& kv : pj) {
                if (lat_only) break;
                std::vector<ncx::NcxCpuExpertJob> sub;
                uint64_t by = 0;
                for (int j : kv.second) { sub.push_back(jobs[(size_t)j]); by += pk.experts[bench_ids[(size_t)j]].bytes; }
                double b2 = 1e30;
                for (int it = 0; it < iters; ++it) { const double a = now_s(); pool.run(sub.data(), (int)sub.size()); b2 = std::min(b2, now_s() - a); }
                std::printf("%-7s %3d %-10s %5zu %10.2f %10.0f %10.2f\n", isa, T, pair_name(kv.first.first, kv.first.second).c_str(), sub.size(), b2 * 1e3,
                            sub.size() / b2, by / b2 / 1073741824.0);
            }
            // decode-like latency: runs of 1 and 4 experts, cycling over the bench set (cold in cache)
            for (int nper : {1, 2, 4, 10}) {
                const int runs = std::min(NB / nper, 96);
                uint64_t by = 0;
                const double a = now_s();
                for (int r = 0; r < runs; ++r) {
                    pool.run(jobs.data() + (size_t)r * nper, nper);
                    for (int k = 0; k < nper; ++k) by += pk.experts[bench_ids[(size_t)(r * nper + k)]].bytes;
                }
                const double dt = now_s() - a;
                char m[16];
                std::snprintf(m, sizeof m, "lat-n%d", nper);
                std::printf("%-7s %3d %-10s %5d %10.3f %10.0f %10.2f\n", isa, T, m, nper, dt / runs * 1e3, runs * nper / dt, by / dt / 1073741824.0);
            }
            // multi-token: E experts x M tokens per run (prefill / speculative batch); experts/s counts token-expert evals
            if (!lat_only && isa[std::strlen(isa) - 1] != 'q') {
                const int E = std::max(1, std::min(60, NB / 8));
                uint64_t by = 0;
                for (int e = 0; e < E; ++e) by += pk.experts[bench_ids[(size_t)e]].bytes;
                for (int M : {2, 4, 8}) {
                    if (M > NB / E) break;
                    std::vector<ncx::NcxCpuExpertJob> mj((size_t)E * M);
                    for (int t = 0; t < M; ++t)
                        for (int e = 0; e < E; ++e) {
                            ncx::NcxCpuExpertJob jb = jobs[(size_t)e];
                            jb.z = zb.data() + (size_t)t * L;
                            jb.y = yb.data() + ((size_t)t * E + e) * L;
                            mj[(size_t)t * E + e] = jb;
                        }
                    for (int grp = 1; grp >= 0; --grp) {
                        pool.set_grouping(grp != 0);
                        double b3 = 1e30;
                        for (int it = 0; it < iters; ++it) { const double a = now_s(); pool.run(mj.data(), (int)mj.size()); b3 = std::min(b3, now_s() - a); }
                        char m[16];
                        std::snprintf(m, sizeof m, "%s-m%d", grp ? "grp" : "nogrp", M);
                        std::printf("%-7s %3d %-10s %5zu %10.2f %10.0f %10.2f\n", isa, T, m, mj.size(), b3 * 1e3, mj.size() / b3,
                                    (grp ? by : by * M) / b3 / 1073741824.0);
                    }
                    pool.set_grouping(true);
                }
            }
        }
    }
#if defined(_WIN32)
    _aligned_free(acc_buf);
    _aligned_free(bench_buf);
#else
    std::free(acc_buf);
    std::free(bench_buf);
#endif
    std::printf("\nRESULT: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
