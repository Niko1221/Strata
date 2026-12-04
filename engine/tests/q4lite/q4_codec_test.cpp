// tests/q4lite/q4_codec_test.cpp - CPU-only: the Qwen4 expert codecs against the python golden, the file's own Section 5 vectors and Ling's CPU kernels.
//   q4_codec_test <golden_codec.bin> [Qwen4-35B-A3B-<tier>.strata]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "ling32_cpu_expert.hpp"
#include "q4_moe_cpu.hpp"
#include "q4_test_util.hpp"

using namespace strata::q4lite;
namespace cpu = strata::q4lite::cpu;

static int g_fail = 0;
static bool f16_to_f32_is_zero(uint16_t h) { return (h & 0x7FFF) == 0; }   // the golden decodes an E8P zero magnitude with its sign bit set to -0.0

static void test_e8p_table(const q4t::Golden& g) {
    uint8_t mine[2048];
    build_e8p_codebook(mine);
    Q4T_CHECK(std::memcmp(mine, g.e8p, 2048) == 0, "C++ E8P codebook builder != the python golden's codebook");
    std::printf("e8p codebook: builder == python golden: %s\n", std::memcmp(mine, g.e8p, 2048) == 0 ? "yes" : "NO");
}

static void test_golden_decode(const q4t::Golden& g) {
    for (const auto& c : g.codes) {
        std::vector<float> w(c.dec.size());
        cpu::decode_row(c.code, c.raw.data(), static_cast<int>(c.dec.size()), w.data());
        size_t bad = 0;
        for (size_t i = 0; i < w.size(); ++i)
            if (!q4t::same_f32(w[i], c.dec[i])) ++bad;
        for (size_t i = 0, shown = 0; i < w.size() && bad && shown < 6; ++i)
            if (!q4t::same_f32(w[i], c.dec[i])) {
                const int sb = static_cast<int>(i / 256), l = static_cast<int>((i % 256) / 8);
                const uint8_t* pl = c.raw.data() + static_cast<size_t>(sb) * sb_bytes(c.code) + 6;
                std::printf("  mismatch w %zu (sb %d lane %d j %d) mine %g golden %g  idx %d sg %d\n", i, sb, l, static_cast<int>(i % 8), w[i], c.dec[i], pl[2 * l], pl[2 * l + 1]);
                ++shown;
            }
        Q4T_CHECK(bad == 0, "code %d: CPU decode differs from the python golden in %zu of %zu weights", c.code, bad, w.size());
        std::printf("golden decode code %d (%d superblocks): %zu mismatches\n", c.code, c.n_sb, bad);
    }
}

static void test_expf() {
    double worst = 0;
    float wx = 0;
    for (int i = -87000; i <= 88000; ++i) {
        const float x = static_cast<float>(i) * 0.001f;
        const double ref = std::exp(static_cast<double>(x));
        const float got = q4_expf(x);
        const double ulp = std::fabs(static_cast<double>(got) - ref) / (std::nextafter(static_cast<float>(ref), INFINITY) - static_cast<float>(ref));
        if (ulp > worst) { worst = ulp; wx = x; }
    }
    Q4T_CHECK(worst <= 2.0, "q4_expf worst error %.2f ulp at x = %g", worst, wx);
    std::printf("q4_expf: worst error %.2f ulp over [-87, 88] (at %g)\n", worst, wx);
}

static void test_fwht() {
    q4t::Rng rng(7);
    std::vector<float> x(2048), y(2048), z(2048);
    for (auto& v : x) v = rng.gauss();
    cpu::fwht128(x.data(), y.data(), 2048);
    cpu::fwht128(y.data(), z.data(), 2048);
    double e = 0;
    for (int i = 0; i < 2048; ++i) e = std::max(e, static_cast<double>(std::fabs(z[i] - x[i])));
    Q4T_CHECK(e < 1e-5, "fwht128 twice is not the identity (max err %g)", e);
    std::printf("fwht128 involution: max err %.3g\n", e);
}

// codes 4, 5, 6, 8: the CPU reference here == Ling's CPU kernel (itself bit-identical to Ling's GPU kernel)
static void test_vs_ling_cpu() {
    q4t::Rng rng(11);
    const int K = 2048, rows = 16, nsb = K / 256;
    for (int code : {4, 5, 6, 8}) {
        const int sbb = sb_bytes(code);
        std::vector<uint8_t> W(static_cast<size_t>(rows) * nsb * sbb);
        for (auto& b : W) b = static_cast<uint8_t>(rng.next() >> 33);
        for (int r = 0; r < rows * nsb; ++r) {   // sane header: D fp16 in [0.01, 0.4]
            const uint16_t h = q4t::f32_to_f16_bits(0.01f + 0.39f * rng.uniform());
            W[static_cast<size_t>(r) * sbb] = h & 0xFF;
            W[static_cast<size_t>(r) * sbb + 1] = h >> 8;
        }
        std::vector<float> x(K), xT(K), ling(rows);
        for (auto& v : x) v = rng.gauss();
        strata::ling32::sk_transpose_x(x.data(), K, xT.data());
        strata::ling32::sk_rows_exact(W.data(), code, nsb, 0, rows, xT.data(), ling.data());
        size_t bad = 0;
        for (int r = 0; r < rows; ++r) {
            const float mine = cpu::dot_row(code, W.data() + static_cast<size_t>(r) * nsb * sbb, K, x.data());
            if (std::memcmp(&mine, &ling[r], 4) != 0) ++bad;
        }
        Q4T_CHECK(bad == 0, "code %d: %zu of %d rows differ from Ling's CPU kernel", code, bad, rows);
        std::printf("vs Ling CPU kernel, code %d: %zu of %d rows differ\n", code, bad, rows);
    }
}

static void test_q8_vs_float() {
    q4t::Rng rng(13);
    const int K = 2048, nsb = K / 256;
    for (int code = 1; code <= 8; ++code) {
        const int sbb = sb_bytes(code);
        std::vector<uint8_t> W(static_cast<size_t>(nsb) * sbb);
        for (auto& b : W) b = static_cast<uint8_t>(rng.next() >> 33);
        if (code == 1)
            for (int sb = 0; sb < nsb; ++sb)
                for (int i = 0; i < 52; ++i) W[static_cast<size_t>(sb) * sbb + 6 + i] = static_cast<uint8_t>((rng.next() >> 33) % 243);
        for (int sb = 0; sb < nsb; ++sb) {
            const uint16_t h = q4t::f32_to_f16_bits(0.05f + 0.1f * rng.uniform());
            W[static_cast<size_t>(sb) * sbb] = h & 0xFF;
            W[static_cast<size_t>(sb) * sbb + 1] = h >> 8;
        }
        std::vector<float> x(K), w(K);
        for (auto& v : x) v = rng.gauss();
        std::vector<cpu::Q8Block> xq(K / 64);
        cpu::quant_q8(x.data(), xq.data(), K);
        cpu::decode_row(code, W.data(), K, w.data());
        double ref = 0, mag = 0;
        for (int i = 0; i < K; ++i) { ref += static_cast<double>(w[i]) * x[i]; mag += std::fabs(static_cast<double>(w[i]) * x[i]); }
        const float f = cpu::dot_row(code, W.data(), K, x.data());
        const float q = cpu::dot_row_q8(code, W.data(), K, xq.data());
        const double ef = std::fabs(f - ref) / mag, eq = std::fabs(q - ref) / mag;
        Q4T_CHECK(ef < 1e-5 && eq < 2e-2, "code %d: float err %g, q8 err %g (of sum|wx|)", code, ef, eq);
        std::printf("dot code %d: float path rel err %.2e, Q8_1 path %.2e\n", code, ef, eq);
    }
}

static void test_file(const std::string& path) {
    strata::artifact::StrataFileReader rd;
    std::string err;
    if (!rd.open(path, err)) { std::printf("FAIL cannot open %s: %s\n", path.c_str(), err.c_str()); ++g_fail; return; }
    uint8_t tab[2048];
    Q4T_CHECK(rd.read_at(rd.header().sections[1].file_offset, tab, 2048, err), "read sq.e8p_tables: %s", err.c_str());
    uint8_t mine[2048];
    build_e8p_codebook(mine);
    Q4T_CHECK(std::memcmp(mine, tab, 2048) == 0, "the file's sq.e8p_tables differ from the built-in codebook");
    std::printf("file sq.e8p_tables == built-in codebook: %s\n", std::memcmp(mine, tab, 2048) == 0 ? "yes" : "NO");
    q4t::Sec5 s5;
    if (!q4t::load_sec5(rd, s5, err)) { std::printf("FAIL Section 5: %s\n", err.c_str()); ++g_fail; return; }
    const int K = static_cast<int>(s5.x.size());
    std::vector<float> xh(K);
    cpu::fwht128(s5.x.data(), xh.data(), K);   // K = 2560 = 20 x 128
    for (const auto& r : s5.recs) {
        if (!code_supported(r.code)) continue;
        const int sbb = sb_bytes(r.code);
        Q4T_CHECK(r.enc.size() == static_cast<size_t>(K / 256) * sbb, "code %d record size", r.code);
        std::vector<float> w(K);
        cpu::decode_row(r.code, r.enc.data(), K, w.data(), tab);
        int ulp1 = 0, bad = 0;
        double dot = 0, doth = 0, mag = 0, magh = 0;
        for (int i = 0; i < K; ++i) {
            const int d = (w[i] == 0.0f && f16_to_f32_is_zero(r.dec_f16[i])) ? 0 : std::abs(static_cast<int>(q4t::f32_to_f16_bits(w[i])) - static_cast<int>(r.dec_f16[i]));
            if (d > 1) ++bad; else if (d == 1) ++ulp1;
            dot += static_cast<double>(w[i]) * s5.x[i];
            doth += static_cast<double>(w[i]) * xh[i];
            mag += std::fabs(static_cast<double>(w[i]) * s5.x[i]);
            magh += std::fabs(static_cast<double>(w[i]) * xh[i]);
        }
        const double e1 = std::fabs(dot - r.dot_f32) / mag, e2 = std::fabs(doth - r.dot_fwht) / magh;
        const float f1 = cpu::dot_row(r.code, r.enc.data(), K, s5.x.data(), tab), f2 = cpu::dot_row(r.code, r.enc.data(), K, xh.data(), tab);
        const double e3 = std::fabs(f1 - r.dot_f32) / mag, e4 = std::fabs(f2 - r.dot_fwht) / magh;
        Q4T_CHECK(bad == 0 && e1 < 1e-5 && e2 < 1e-5 && e3 < 1e-5 && e4 < 1e-5, "Section 5 code %d: fp16 gap>1 %d, dot err %g %g, lane-order dot err %g %g", r.code, bad, e1, e2, e3, e4);
        std::printf("Section 5 code %d: decode fp16 mismatches %d (1-step %d), dot err %.2e / %.2e (fwht), lane-order dot err %.2e / %.2e\n", r.code, bad, ulp1, e1, e2, e3, e4);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: q4_codec_test <golden_codec.bin> [file.strata]\n"); return 2; }
    q4t::Golden g;
    if (!q4t::load_golden(argv[1], g)) { std::printf("FAIL cannot read %s\n", argv[1]); return 1; }
    test_e8p_table(g);
    test_golden_decode(g);
    test_expf();
    test_fwht();
    test_vs_ling_cpu();
    test_q8_vs_float();
    if (argc > 2) test_file(argv[2]);
    std::printf("q4_codec_test: %s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
