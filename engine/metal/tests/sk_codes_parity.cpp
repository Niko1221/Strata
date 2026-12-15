// metal/tests/sk_codes_parity.cpp - sk_codes.metal (the S_K family, codes 1..8 of the .strata container) against an independent CPU decode.
// Random superblocks (small fp16 D, random sub-block scales, random payload; S1.5 bytes below 243), every code, 1 / 4 / 16 tokens, awkward
// row counts, K = 512 and 2048; the reference decodes weight by weight following ling32_squant_codecs_v11.py decode_sk_gpu and sums in double.
#include "mtl_rt.h"
#include "ref_quant.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "sk_e8p_tab.inc"

namespace {
int sbb(int c) { return c == 1 ? 58 : (c == 2 || c == 7) ? 70 : c == 3 ? 102 : c == 4 ? 134 : c == 5 ? 166 : c == 6 ? 198 : 262; }

// weight i (0..255) of a superblock, as the python decoder gives it
double weight(const uint8_t* blk, int code, int i) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const double D = ref::f16_to_f32(dh);
    const int g = i / 64;
    const double eff = D * (blk[2 + g] / 255.0);
    const uint8_t* pl = blk + 6;
    double q = 0;
    if (code == 8) q = (int8_t) pl[i];
    else if (code == 7) {
        const int grp = i / 8, j = i % 8;
        const int idx = pl[2 * grp], sg = pl[2 * grp + 1];
        const double m = kE8pTab[idx * 8 + j];
        q = ((sg >> j) & 1) ? -m : m;
    } else if (code == 1) {
        const int b = i / 5, d = i % 5;
        int v = pl[b];
        for (int k = 0; k < d; ++k) v /= 3;
        q = (v % 3) - 1;
    } else if (code == 2) {
        q = ((pl[i / 4] >> (2 * (i % 4))) & 3) - 1.5;
    } else if (code == 3) {
        const int lo = (pl[i / 4] >> (2 * (i % 4))) & 3, hi = (pl[64 + i / 8] >> (i % 8)) & 1;
        q = (lo | (hi << 2)) - 3.5;
    } else if (code == 4) {
        q = ((i & 1) ? (pl[i / 2] >> 4) : (pl[i / 2] & 15)) - 7.5;
    } else if (code == 5) {
        const int lo = (i & 1) ? (pl[i / 2] >> 4) : (pl[i / 2] & 15), hi = (pl[128 + i / 8] >> (i % 8)) & 1;
        q = (lo | (hi << 4)) - 15.5;
    } else {
        const int lo = (i & 1) ? (pl[i / 2] >> 4) : (pl[i / 2] & 15), hi = (pl[128 + i / 4] >> (2 * (i % 4))) & 3;
        q = (lo | (hi << 4)) - 31.5;
    }
    return q * eff;
}
}  // namespace

int main() {
    mtl::Context cx;
    const int lib = cx.compile({"sk_codes.metal"});
    std::printf("device %s\n", cx.device_name().c_str());
    int fails = 0, runs = 0;
    for (int code = 1; code <= 8; ++code) {
        for (int K : {512, 2048}) {
            for (int rows : {37, 128}) {
                for (int NT : {1, 4, 16}) {
                    const int N = NT == 1 ? 1 : NT == 4 ? 6 : 19;   // a ragged last token group
                    const int nsb = K / 256, SB = sbb(code);
                    mtl::Buffer W = cx.alloc((size_t) rows * nsb * SB), x = cx.alloc(4 * (size_t) N * K), y = cx.alloc(4 * (size_t) N * rows);
                    ref::Rng r(100 + code * 7 + K + rows + NT);
                    uint8_t* w = W.as<uint8_t>();
                    for (int rr = 0; rr < rows * nsb; ++rr) {
                        uint8_t* blk = w + (size_t) rr * SB;
                        const uint16_t dh = ref::f32_to_f16(0.002f + 0.004f * r.uni());
                        std::memcpy(blk, &dh, 2);
                        for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t) (1 + r.next() % 255);
                        for (int b = 6; b < SB; ++b) blk[b] = (uint8_t) (r.next() & 255);
                        if (code == 1) for (int b = 6; b < SB; ++b) blk[b] = (uint8_t) (r.next() % 243);
                    }
                    for (size_t i = 0; i < (size_t) N * K; ++i) x.as<float>()[i] = r.sym();
                    mtl::Pipeline p = cx.pipeline(lib, "sk_gemv_" + std::to_string(code) + "_" + std::to_string(NT));
                    struct A { int rows, K, N, stride, acc; } a{rows, K, N, rows, 0};
                    mtl::Dispatch d;
                    d.p = &p;
                    d.args = {mtl::Arg::B(W), mtl::Arg::B(x), mtl::Arg::B(y), mtl::Arg::V(a.rows), mtl::Arg::V(a.K), mtl::Arg::V(a.N), mtl::Arg::V(a.stride), mtl::Arg::V(a.acc)};
                    d.grid[0] = (rows + 3) / 4; d.grid[1] = (N + NT - 1) / NT; d.tg[0] = 128;
                    std::vector<mtl::Dispatch> ds{d};
                    cx.run(ds);
                    double num = 0, den = 0, mx = 0;
                    for (int t = 0; t < N; ++t)
                        for (int rr = 0; rr < rows; ++rr) {
                            double s = 0;
                            for (int sb = 0; sb < nsb; ++sb)
                                for (int i = 0; i < 256; ++i) s += weight(w + ((size_t) rr * nsb + sb) * SB, code, i) * (double) x.as<float>()[(size_t) t * K + sb * 256 + i];
                            const double e = y.as<float>()[(size_t) t * rows + rr] - s;
                            num += e * e; den += s * s; mx = std::fmax(mx, std::fabs(e));
                        }
                    const double rel = std::sqrt(num / den);
                    ++runs;
                    const bool ok = rel < 2e-6;
                    if (!ok) ++fails;
                    if (!ok || (K == 2048 && rows == 128 && NT == 16)) std::printf("code %d K %d rows %d NT %d: rel L2 %.2e max abs %.2e %s\n", code, K, rows, NT, rel, mx, ok ? "PASS" : "FAIL");
                }
            }
        }
    }
    std::printf("sk_codes_parity: %d runs, %d failures\n", runs, fails);
    return fails ? 1 : 0;
}
