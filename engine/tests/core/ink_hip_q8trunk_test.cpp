// engine/tests/core/ink_hip_q8trunk_test.cpp - STRATA_INK_Q8_TRUNK / STRATA_INK_Q8_UNEMBED pure rules (ink-q8, no GPU, no HIP).
//  - switch parsing ("1" only), arch gate = the GFX11_FAST card rule (gfx1100..1103 discrete, never the two-GPU split, never gfx1151 / gfx1201)
//  - fp16 / bf16 conversions: every half round-trips, ties go to even, overflow -> inf, subnormals
//  - Q8_ROW quantiser (unembedding): round-trip error <= scale / 2 per weight on gaussian-like data with outliers, zero rows, exact on representable values, layout size
//  - Q8_G32 quantiser (trunk): round-trip error <= amax * 0.004425 per group (the fp16-rounded scale is included), zero groups
//  - the byte budget of the dense parts for the Inkling-2-Mini config (the figures the byte-budget model produces)
//  - the unembedding is converted only above 8 bit
//  - combo::resolve: both switches make the run not bit-exact and say so
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_hip_q8trunk.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ink_hip_combo.h"

using namespace strata::inkling2::q8t;
namespace p1 = strata::inkling2::port1;

namespace {
int failed = 0;
#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            ++failed;                                                                       \
        }                                                                                   \
    } while (0)

// deterministic data: sum of 4 uniforms (near gaussian), scaled, with a few outliers
struct Lcg {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    float next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return static_cast<float>((s >> 40) & 0xffffff) / 16777216.0f; }
    float gauss() { return (next() + next() + next() + next() - 2.0f) * 1.7320508f; }
};

void test_switches_and_gate() {
    CHECK(trunk_requested("1")); CHECK(!trunk_requested("0")); CHECK(!trunk_requested("")); CHECK(!trunk_requested(nullptr)); CHECK(!trunk_requested("11")); CHECK(!trunk_requested("true"));
    CHECK(unembed_requested("1")); CHECK(!unembed_requested("2")); CHECK(!unembed_requested(nullptr));
    CHECK(trunk_arch_ok("gfx1100", false, false)); CHECK(trunk_arch_ok("gfx1100:sramecc-:xnack-", false, false)); CHECK(trunk_arch_ok("gfx1101", false, false)); CHECK(trunk_arch_ok("gfx1102", false, false));
    CHECK(trunk_arch_ok("gfx1103", true, false));      // the 780M iGPU is allowed by the shared rule
    CHECK(!trunk_arch_ok("gfx1100", true, false));     // an integrated gfx1100 is not
    CHECK(!trunk_arch_ok("gfx1100", false, true));     // never with the two-GPU split
    CHECK(!trunk_arch_ok("gfx1151", true, false));     // Strix Halo has its own gate
    CHECK(!trunk_arch_ok("gfx1201", false, false));    // R9700 has its own Q8 trunk
    CHECK(!trunk_arch_ok("gfx1030", false, false)); CHECK(!trunk_arch_ok(nullptr, false, false));
}

void test_half() {
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint16_t hh = static_cast<uint16_t>(h);
        const uint32_t e = (hh >> 10) & 0x1f;
        if (e == 31 && (hh & 0x3ff) != 0) continue;   // NaN payloads are not preserved
        const float f = f16_to_f32(hh);
        CHECK(f32_to_f16_rne(f) == hh);
    }
    CHECK(f32_to_f16_rne(1.0f) == 0x3c00); CHECK(f32_to_f16_rne(-2.0f) == 0xc000); CHECK(f32_to_f16_rne(65504.0f) == 0x7bff); CHECK(f32_to_f16_rne(65520.0f) == 0x7c00);
    CHECK(f32_to_f16_rne(1e-9f) == 0);
    // tie: 1 + 2^-11 is exactly between 1 and 1 + 2^-10 -> even (1.0); 1 + 3 * 2^-11 is between 1+2^-10 and 1+2^-9 -> even (1 + 2^-9 = 0x3c02)
    CHECK(f32_to_f16_rne(1.0f + 1.0f / 2048.0f) == 0x3c00);
    CHECK(f32_to_f16_rne(1.0f + 3.0f / 2048.0f) == 0x3c02);
    // smallest subnormal and half of it (tie to even = 0)
    CHECK(f32_to_f16_rne(std::ldexp(1.0f, -24)) == 0x0001); CHECK(f32_to_f16_rne(std::ldexp(1.0f, -25)) == 0x0000); CHECK(f32_to_f16_rne(std::ldexp(1.5f, -25)) == 0x0001);
    CHECK(bf16_to_f32(f32_to_bf16_rne(1.0f)) == 1.0f); CHECK(bf16_to_f32(0x3f80) == 1.0f);
    // bf16 round trip of a bf16 value is exact
    Lcg g;
    for (int i = 0; i < 2000; ++i) { const float v = g.gauss(); const uint16_t b = f32_to_bf16_rne(v); CHECK(f32_to_bf16_rne(bf16_to_f32(b)) == b); }
}

void test_q8row() {
    Lcg g;
    const int cols = 2304;
    std::vector<float> w(cols);
    std::vector<int8_t> q(cols);
    double worst_ratio = 0.0, sq = 0.0, sq_ref = 0.0, sq_plain = 0.0, sq_ref_plain = 0.0;
    for (int row = 0; row < 64; ++row) {
        const float scale_w = 0.01f * (1 + row % 7);
        for (int k = 0; k < cols; ++k) w[k] = bf16_to_f32(f32_to_bf16_rne(g.gauss() * scale_w));
        if (row % 5 == 0) { w[row * 3 % cols] = 40.0f * scale_w; w[(row * 7 + 1) % cols] = -55.0f * scale_w; }   // outliers: they set the scale
        float s = 0.0f;
        q8row_quant_row(w.data(), cols, q.data(), &s);
        double amax = 0.0;
        for (int k = 0; k < cols; ++k) amax = std::fmax(amax, std::fabs(w[k]));
        CHECK(std::fabs(s - amax / 127.0) <= amax * 1e-6);
        for (int k = 0; k < cols; ++k) {
            CHECK(q[k] >= -127 && q[k] <= 127);
            const double err = std::fabs(static_cast<double>(w[k]) - q8row_dequant(q[k], s));
            CHECK(err <= q8row_err_bound(amax));
            worst_ratio = std::fmax(worst_ratio, err / (amax / 127.0));
            sq += err * err; sq_ref += static_cast<double>(w[k]) * w[k];
            if (row % 5 != 0) { sq_plain += err * err; sq_ref_plain += static_cast<double>(w[k]) * w[k]; }
        }
        // the largest weight maps to +-127
        int mx = 0; for (int k = 0; k < cols; ++k) mx = std::max(mx, std::abs(static_cast<int>(q[k])));
        CHECK(mx == 127);
    }
    CHECK(worst_ratio <= 0.5 + 1e-4);                       // never more than half a quantisation step
    const double rel_rms = std::sqrt(sq / sq_ref);
    const double rel_rms_plain = std::sqrt(sq_plain / sq_ref_plain);
    std::printf("q8row: worst error %.4f steps, relative rms error %.5f (rows without outliers %.5f)\n", worst_ratio, rel_rms, rel_rms_plain);
    CHECK(rel_rms < 0.06);                                  // rows with a 40-55 sigma outlier set a coarse scale: the loosest case
    CHECK(rel_rms_plain < 0.012);                           // plain gaussian rows: step = 3.5 sigma / 127, rms = step / sqrt(12)
    // zero row: scale 1, q 0 -> exact
    std::vector<float> z(cols, 0.0f); float zs = 0.0f; q8row_quant_row(z.data(), cols, q.data(), &zs);
    CHECK(zs == 1.0f); for (int k = 0; k < cols; ++k) CHECK(q[k] == 0);
    // values that are multiples of the scale are exact
    std::vector<float> m(64); for (int k = 0; k < 64; ++k) m[k] = static_cast<float>(k - 32) * 0.5f;   // amax 16 (k = 0): the end point maps to -127 and back to -16 exactly enough
    float ms = 0.0f; std::vector<int8_t> mq(64); q8row_quant_row(m.data(), 64, mq.data(), &ms);
    CHECK(mq[0] == -127); CHECK(std::fabs(q8row_dequant(mq[0], ms) + 16.0f) < 1e-4f);
    CHECK(q8row_bytes(201024, 2304) == 201024u * 4u + 201024u * 2304u);
}

void test_q8g32() {
    Lcg g;
    double worst = 0.0, worst_normal = 0.0;
    float v[32]; int8_t q[32]; uint16_t sc = 0;
    for (int trial = 0; trial < 20000; ++trial) {
        const float mag = std::ldexp(1.0f, (trial % 17) - 10);
        for (int i = 0; i < 32; ++i) v[i] = bf16_to_f32(f32_to_bf16_rne(g.gauss() * mag));
        if (trial % 9 == 0) v[trial % 32] *= 25.0f;
        double amax = 0.0; for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(v[i]));
        q8g32_quant_group(v, q, &sc);
        const float s = f16_to_f32(sc);
        for (int i = 0; i < 32; ++i) {
            CHECK(q[i] >= -127 && q[i] <= 127);
            const double err = std::fabs(static_cast<double>(v[i]) - static_cast<double>(q[i]) * s);
            CHECK(err <= q8g32_err_bound(amax));
            if (amax > 0) worst = std::fmax(worst, err / amax);
            if (amax >= 0.0078) worst_normal = std::fmax(worst_normal, err / amax);
        }
    }
    std::printf("q8g32: worst error %.6f of the group maximum (normal-scale bound %.6f); groups with amax >= 0.0078 only: worst %.6f\n", worst, q8g32_err_bound(1.0), worst_normal);
    CHECK(worst_normal <= 0.004426);                          // the nominal figure holds wherever the fp16 scale is a normal number
    CHECK(worst <= 0.0084);                                  // magnitudes down to 2^-10 in this test: subnormal scales cost up to this much of the group maximum

    // zero group: scale 1.0 (fp16 0x3c00), q all 0
    float z[32] = {0}; q8g32_quant_group(z, q, &sc); CHECK(sc == 0x3c00); for (int i = 0; i < 32; ++i) CHECK(q[i] == 0);
    // bytes per weight
    CHECK(kQ8G32BytesPerWeight == 1.0625);
}

void test_budget() {
    const DenseCfg c;
    const DenseBytes b = dense_bytes(c);
    // attention per visit: (2*3072 + 384 + 2*1024) * 2304 + 2304 * 3072 = 19,759,104 + 7,077,888 weights
    CHECK(b.attn_params_per_visit == 26836992.0);
    CHECK(std::fabs(b.attn_bf16_per_visit - 53673984.0) < 1.0);
    CHECK(std::fabs(b.attn_bf16_token - 53673984.0 * 48) < 1.0);              // 2.576 GB per token
    CHECK(std::fabs(b.attn_q8_token - 26836992.0 * 1.0625 * 48) < 1.0);       // 1.369 GB per token
    CHECK(std::fabs(b.attn_saved_token - (b.attn_bf16_token - b.attn_q8_token)) < 1e-3);
    CHECK(b.attn_saved_token > 1.20e9 && b.attn_saved_token < 1.21e9);
    // stored once per physical layer: 24 x 53.67 MB = 1288 MB = 1228.4 MiB (the 1229 MiB the third-party Q8 trunk note calls the BF16 trunk), Q8 copy 652 MiB
    CHECK(std::fabs(b.attn_bf16_per_visit * 24 / 1048576.0 - 1228.5) < 0.6);
    CHECK(std::fabs(b.attn_q8_per_visit * 24 / 1048576.0 - 652.6) < 0.6);
    CHECK(b.router_bf16_token > 28e6 && b.router_bf16_token < 29e6);
    CHECK(b.ctrl_bf16_token_max > 169e6 && b.ctrl_bf16_token_max < 171e6);
    CHECK(b.unembed_params == 201024.0 * 2304.0);
    // time model is plain division
    CHECK(std::fabs(ms_at(1.2e9, 650.0) - 1.846) < 0.001);
}

void test_unembed_rule() {
    CHECK(unembed_convertible(kFmtBF16)); CHECK(unembed_convertible(kFmtF16)); CHECK(unembed_convertible(kFmtF32));
    CHECK(!unembed_convertible(kFmtQ8Row));
    for (int f : {0, 1, 2, 3, 4, 5, 6, 8, 15, 16, 20}) CHECK(!unembed_convertible(f));    // block formats (S*, SF4, MX8, raw GGUF): never re-quantised
    CHECK(src_bytes_per_weight(kFmtBF16) == 2.0 && src_bytes_per_weight(kFmtF32) == 4.0 && src_bytes_per_weight(15) == 0.0);
    // after conversion the table is 0.5x (bf16) of its bytes + 4 per row
    const double before = 201024.0 * 2304.0 * 2.0, after = static_cast<double>(q8row_bytes(201024, 2304));
    CHECK(after < before * 0.501);
    const std::string l = unembed_line(false, 15, 201024, 2304, 0, 0);
    CHECK(l.find("LOSSY") != std::string::npos && l.find("left unchanged") != std::string::npos);
    const std::string l2 = unembed_line(true, kFmtBF16, 201024, 2304, 883, 442);
    CHECK(l2.find("-> Q8_ROW") != std::string::npos && l2.find("LOSSY") != std::string::npos);
    const std::string t = trunk_line(24, 24, 652, 1228);
    CHECK(t.find("LOSSY") != std::string::npos && t.find("24 of 24") != std::string::npos && t.find("STRATA_INK_Q8_TRUNK=1 (LOSSY") == 0);
}

void test_combo() {
    using namespace strata::inkling2::combo;
    Switches s;
    Resolved r0 = resolve(s);
    CHECK(r0.bit_exact);
    s.q8_trunk = true;
    Resolved r1 = resolve(s);
    CHECK(!r1.bit_exact);
    bool lossy_line = false; for (const auto& l : r1.lines) if (l.find("STRATA_INK_Q8_TRUNK") != std::string::npos && l.find("LOSSY") != std::string::npos) lossy_line = true;
    CHECK(lossy_line);
    Switches u; u.q8_unembed = true;
    CHECK(!resolve(u).bit_exact);
    Switches f; f.q8_trunk = true; f.fuse = p1::kFuseQkv | p1::kFuseAttn;
    const Resolved rf = resolve(f);
    CHECK(rf.fuse == (p1::kFuseQkv | p1::kFuseAttn));     // nothing is cleared: bit 1 simply is not reached on the Q8 visits
    bool bit1_line = false; for (const auto& l : rf.lines) if (l.find("bit 1") != std::string::npos && l.find("Q8_TRUNK") != std::string::npos) bit1_line = true;
    CHECK(bit1_line);
}
}  // namespace

int main() {
    test_switches_and_gate();
    test_half();
    test_q8row();
    test_q8g32();
    test_budget();
    test_unembed_rule();
    test_combo();
    if (failed) { std::fprintf(stderr, "ink_hip_q8trunk_test: %d FAILED\n", failed); return 1; }
    std::printf("ink_hip_q8trunk_test: all passed\n");
    return 0;
}
