// src/kernels/iq_vsx_parity.cpp - the POWER8 VSX multi-token IQ4_XS / IQ4_NL expert kernels (iq_vsx.cpp) against
// ggml-cpu's per-token vec_dot, the path native_expert.cpp otherwise takes on ppc64le.
//
//     iq_vsx_parity                       synthetic rows (ggml-quantized random weights) + exact integer block sums
//     iq_vsx_parity --gguf FILE LAYER      + real expert rows of a native pack's GGUF (layer with IQ4_XS/IQ4_NL)
//     iq_vsx_parity --dispatch             native_gu_rows / native_down_rows: which kernel they reach (bitwise)
//     iq_vsx_parity --bench [NE]           single-thread throughput, VSX kernels vs the ggml per-token loop
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-cpu.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;

namespace {

constexpr int H = 2560, FF = 640;   // n_embd, n_ff of the production model
constexpr int GU = 23, DN = 20;

// vsx vs ggml (abs), and both against a double-precision reference, normalised by the reference RMS
struct Err { double abs = 0, vsx64 = 0, ggml64 = 0, ss = 0; int n = 0;
    double rel() const { return abs / std::sqrt(ss / std::max(n, 1)); }
    double rvsx() const { return vsx64 / std::sqrt(ss / std::max(n, 1)); }
    double rggml() const { return ggml64 / std::sqrt(ss / std::max(n, 1)); } };
void acc(Err& e, float got, float ref, double ref64) {
    e.abs = std::max(e.abs, std::fabs((double) got - ref));
    e.vsx64 = std::max(e.vsx64, std::fabs((double) got - ref64));
    e.ggml64 = std::max(e.ggml64, std::fabs((double) ref - ref64));
    e.ss += ref64 * ref64;
    ++e.n;
}
float h2f(uint16_t h) { return ggml_fp16_to_fp32(h); }
// scalar double references straight from the format definitions (exact integer block sums, double accumulation)
double ref_iq4xs(const uint8_t* row, int n, const block_q8_K* y) {
    double sum = 0;
    for (int i = 0; i < n / 256; ++i) {
        const uint8_t* b = row + 136 * i;
        const uint16_t sh = (uint16_t) (b[2] | (b[3] << 8));
        long isum = 0;
        for (int Hh = 0; Hh < 8; ++Hh) {
            const int ls = (int) ((b[4 + (Hh >> 1)] >> (4 * (Hh & 1))) & 0xf) | (int) (((sh >> (2 * Hh)) & 3) << 4);
            long s = 0;
            for (int v = 0; v < 16; ++v) {
                s += (long) kvalues_iq4nl[b[8 + 16 * Hh + v] & 0xf] * y[i].qs[32 * Hh + v];
                s += (long) kvalues_iq4nl[b[8 + 16 * Hh + v] >> 4] * y[i].qs[32 * Hh + 16 + v];
            }
            isum += (ls - 32) * s;
        }
        sum += (double) h2f((uint16_t) (b[0] | (b[1] << 8))) * (double) y[i].d * (double) isum;
    }
    return sum;
}
double ref_iq4nl(const uint8_t* row, int n, const block_q8_0* y) {
    double sum = 0;
    for (int i = 0; i < n / 32; ++i) {
        const uint8_t* b = row + 18 * i;
        long isum = 0;
        for (int v = 0; v < 16; ++v) {
            isum += (long) kvalues_iq4nl[b[2 + v] & 0xf] * y[i].qs[v];
            isum += (long) kvalues_iq4nl[b[2 + v] >> 4] * y[i].qs[16 + v];
        }
        sum += (double) h2f((uint16_t) (b[0] | (b[1] << 8))) * (double) h2f(y[i].d) * (double) isum;
    }
    return sum;
}

std::vector<uint8_t> quantize(ggml_type ty, const std::vector<float>& w, int rows, int cols) {
    std::vector<uint8_t> q(ggml_row_size(ty, cols) * rows);
    ggml_quantize_chunk(ty, w.data(), q.data(), 0, rows, cols, nullptr);
    return q;
}

std::vector<float> randf(std::mt19937& rng, size_t n, float sd) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

// a synthetic native expert blob: IQ4_XS gate/up (FF rows of H), IQ4_NL down (H rows of FF)
std::vector<uint8_t> synthetic_blob(const cpu::NativeFmt& f, std::mt19937& rng) {
    std::vector<uint8_t> blob(f.bytes);
    auto g = quantize(GGML_TYPE_IQ4_XS, randf(rng, (size_t) FF * H, 1.f), FF, H);
    auto u = quantize(GGML_TYPE_IQ4_XS, randf(rng, (size_t) FF * H, 1.f), FF, H);
    auto d = quantize(GGML_TYPE_IQ4_NL, randf(rng, (size_t) H * FF, 1.f), H, FF);
    std::memcpy(blob.data(), g.data(), g.size());
    std::memcpy(blob.data() + f.up_off, u.data(), u.size());
    std::memcpy(blob.data() + f.down_off, d.data(), d.size());
    return blob;
}

struct Acts {
    std::vector<std::vector<uint8_t>> a, h;   // Q8_K of H values, Q8_0 of FF values, per token
    const void* ap[8]; const void* hp[8];
};
Acts make_acts(const cpu::NativeFmt& f, std::mt19937& rng, int nt, float sd) {
    Acts A;
    A.a.resize(nt); A.h.resize(nt);
    for (int t = 0; t < nt; ++t) {
        A.a[t].resize(f.act_bytes); A.h[t].resize(f.h_bytes);
        auto x = randf(rng, H, sd), hh = randf(rng, FF, sd);
        ggml_get_type_traits_cpu((ggml_type) f.gu_act)->from_float(x.data(), A.a[t].data(), H);
        ggml_get_type_traits_cpu((ggml_type) f.d_act)->from_float(hh.data(), A.h[t].data(), FF);
        A.ap[t] = A.a[t].data(); A.hp[t] = A.h[t].data();
    }
    return A;
}

// ggml's per-token loop, as native_expert.cpp's fallback does it
void ggml_gu(const cpu::NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu((ggml_type) f.gu_type)->vec_dot;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.gu_row;
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            dot(H, &g, 0, gr, 0, act[t], 0, 1);
            dot(H, &u, 0, ur, 0, act[t], 0, 1);
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}
void ggml_gu_dot(const cpu::NativeFmt& f, const uint8_t* rows, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu((ggml_type) f.gu_type)->vec_dot;
    for (int r = r0; r < r1; ++r)
        for (int t = 0; t < nt; ++t) dot(H, &out[t][r], 0, rows + (size_t) r * f.gu_row, 0, act[t], 0, 1);
}
void ggml_down(const cpu::NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu((ggml_type) f.d_type)->vec_dot;
    for (int r = r0; r < r1; ++r)
        for (int t = 0; t < nt; ++t) dot(FF, &out[t][r], 0, blob + f.down_off + (size_t) r * f.d_row, 0, hq[t], 0, 1);
}

struct Out {
    std::vector<std::vector<float>> v; float* p[8];
    Out(int nt, int n) : v(nt, std::vector<float>(n, 0.f)) { for (int t = 0; t < nt; ++t) p[t] = v[t].data(); }
};

// every kernel over several row ranges and nt = 1..8 against ggml; prints the max errors
int check_blob(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, const char* what, std::mt19937& rng, double tol) {
    int bad = 0;
    const int ranges[][2] = {{0, FF}, {0, 1}, {3, 17}, {FF - 1, FF}, {100, 101}, {17, 640}};
    const int dranges[][2] = {{0, H}, {0, 1}, {5, 37}, {H - 1, H}, {1000, 1001}};
    for (int nt = 1; nt <= 8; ++nt) {
        Acts A = make_acts(f, rng, nt, 1.f + 0.5f * nt);
        Err eg, ed, ex;
        for (auto& rr : ranges) {
            Out ref(nt, FF), got(nt, FF), rdot(nt, FF), gdot(nt, FF);
            ggml_gu(f, blob.data(), A.ap, nt, ref.p, rr[0], rr[1]);
            cpu::iq256_gu_rows(GU, blob.data(), f.gu_row, f.up_off, H, A.ap, nt, got.p, rr[0], rr[1]);
            for (int t = 0; t < nt; ++t)
                for (int r = rr[0]; r < rr[1]; ++r) {
                    const double g64 = ref_iq4xs(blob.data() + (size_t) r * f.gu_row, H, (const block_q8_K*) A.ap[t]);
                    const double u64 = ref_iq4xs(blob.data() + f.up_off + (size_t) r * f.gu_row, H, (const block_q8_K*) A.ap[t]);
                    acc(eg, got.v[t][r], ref.v[t][r], g64 / (1.0 + std::exp(-g64)) * u64);
                }
            ggml_gu_dot(f, blob.data() + f.up_off, A.ap, nt, rdot.p, rr[0], rr[1]);
            cpu::iq256_rows(GU, blob.data() + f.up_off, f.gu_row, H, A.ap, nt, gdot.p, rr[0], rr[1]);
            for (int t = 0; t < nt; ++t)
                for (int r = rr[0]; r < rr[1]; ++r)
                    acc(ex, gdot.v[t][r], rdot.v[t][r], ref_iq4xs(blob.data() + f.up_off + (size_t) r * f.gu_row, H, (const block_q8_K*) A.ap[t]));
        }
        for (auto& rr : dranges) {
            Out ref(nt, H), got(nt, H);
            ggml_down(f, blob.data(), A.hp, nt, ref.p, rr[0], rr[1]);
            cpu::iq4nl256_down_rows(blob.data() + f.down_off, f.d_row, FF, A.hp, nt, got.p, rr[0], rr[1]);
            for (int t = 0; t < nt; ++t)
                for (int r = rr[0]; r < rr[1]; ++r)
                    acc(ed, got.v[t][r], ref.v[t][r], ref_iq4nl(blob.data() + f.down_off + (size_t) r * f.d_row, FF, (const block_q8_0*) A.hp[t]));
        }
        // pass: vsx within tol of ggml (relative to the RMS of the reference) and no further from the double
        // reference than ggml itself is, up to the x2.5 that a max-over-thousands statistic of 1-ulp rounding
        // differences fluctuates by (different float addition order, same magnitude of error)
        // - or simply within 5e-6 of the reference RMS, where the SwiGLU product of two 2560-term float dots lives
        auto near = [](const Err& e) { return e.vsx64 <= 2.5 * e.ggml64 + 1e-12 || e.rvsx() < 5e-6; };
        const bool ok = eg.rel() < tol && ed.rel() < tol && ex.rel() < tol && near(eg) && near(ed) && near(ex);
        std::printf("%-10s nt=%d  gu: |vsx-ggml| %.2e (%.1e rms-rel) |vsx-f64| %.2e |ggml-f64| %.2e (%d) | rows23: %.2e (%.1e) %.2e %.2e | down20: %.2e (%.1e) %.2e %.2e (%d)  %s\n",
                    what, nt, eg.abs, eg.rel(), eg.vsx64, eg.ggml64, eg.n, ex.abs, ex.rel(), ex.vsx64, ex.ggml64,
                    ed.abs, ed.rel(), ed.vsx64, ed.ggml64, ed.n, ok ? "ok" : "FAIL");
        if (!ok) ++bad;
    }
    return bad;
}

// Exact integer block sums: one-block rows with every scale 1.0, so a dot product IS the integer sum.
int check_exact(std::mt19937& rng) {
    int bad = 0;
    std::uniform_int_distribution<int> byte(0, 255), q8(-8, 8), q8w(-127, 127);
    // IQ4_XS: 136 B block, d = 1.0 (0x3C00); Q8_K: d = 1.f, |qs| <= 8 keeps the sum under 2^24
    for (int it = 0; it < 4000; ++it) {
        const int nt = 1 + it % 8;
        alignas(16) uint8_t blk[136];
        for (auto& b : blk) b = (uint8_t) byte(rng);
        blk[0] = 0x00; blk[1] = 0x3C;
        std::vector<block_q8_K> y(nt);
        const void* ap[8];
        for (int t = 0; t < nt; ++t) {
            y[t].d = 1.f;
            for (auto& q : y[t].qs) q = (int8_t) q8(rng);
            for (auto& s : y[t].bsums) s = 0;
            ap[t] = &y[t];
        }
        Out got(nt, 1);
        cpu::iq256_rows(GU, blk, 136, 256, ap, nt, got.p, 0, 1);
        for (int t = 0; t < nt; ++t) {
            long ref = 0;
            const uint16_t sh = (uint16_t) (blk[2] | (blk[3] << 8));
            for (int Hh = 0; Hh < 8; ++Hh) {
                const int ls = (int) ((blk[4 + (Hh >> 1)] >> (4 * (Hh & 1))) & 0xf) | (int) (((sh >> (2 * Hh)) & 3) << 4);
                long s = 0;
                for (int v = 0; v < 16; ++v) {
                    s += (long) kvalues_iq4nl[blk[8 + 16 * Hh + v] & 0xf] * y[t].qs[32 * Hh + v];
                    s += (long) kvalues_iq4nl[blk[8 + 16 * Hh + v] >> 4] * y[t].qs[32 * Hh + 16 + v];
                }
                ref += (ls - 32) * s;
            }
            float gml = 0.f;
            ggml_get_type_traits_cpu(GGML_TYPE_IQ4_XS)->vec_dot(256, &gml, 0, blk, 0, &y[t], 0, 1);
            if (got.v[t][0] != (float) ref || gml != (float) ref) {
                if (bad < 5) std::printf("iq4_xs exact: it %d t %d: vsx %.1f ggml %.1f ref %ld\n", it, t, got.v[t][0], gml, ref);
                ++bad;
            }
        }
    }
    // IQ4_NL: 18 B block, d = 1.0; Q8_0 d = 1.0 (0x3C00), full-range qs
    for (int it = 0; it < 4000; ++it) {
        const int nt = 1 + it % 8;
        uint8_t blk[18];
        for (auto& b : blk) b = (uint8_t) byte(rng);
        blk[0] = 0x00; blk[1] = 0x3C;
        std::vector<block_q8_0> y(nt);
        const void* hp[8];
        for (int t = 0; t < nt; ++t) {
            y[t].d = 0x3C00;
            for (auto& q : y[t].qs) q = (int8_t) q8w(rng);
            hp[t] = &y[t];
        }
        Out got(nt, 1);
        cpu::iq4nl256_down_rows(blk, 18, 32, hp, nt, got.p, 0, 1);
        for (int t = 0; t < nt; ++t) {
            long ref = 0;
            for (int v = 0; v < 16; ++v) {
                ref += (long) kvalues_iq4nl[blk[2 + v] & 0xf] * y[t].qs[v];
                ref += (long) kvalues_iq4nl[blk[2 + v] >> 4] * y[t].qs[16 + v];
            }
            float gml = 0.f;
            ggml_get_type_traits_cpu(GGML_TYPE_IQ4_NL)->vec_dot(32, &gml, 0, blk, 0, &y[t], 0, 1);
            if (got.v[t][0] != (float) ref || gml != (float) ref) {
                if (bad < 5) std::printf("iq4_nl exact: it %d t %d: vsx %.1f ggml %.1f ref %ld\n", it, t, got.v[t][0], gml, ref);
                ++bad;
            }
        }
    }
    std::printf("exact integer block sums (4000 IQ4_XS blocks, 4000 IQ4_NL blocks, nt 1..8): %d mismatches\n", bad);
    return bad;
}

// real rows: native_experts.txt beside the pack gives absolute offsets of the three expert tensors in the GGUF
bool load_real(const char* gguf, const char* experts_txt, int layer, int e, const cpu::NativeFmt& f, std::vector<uint8_t>& blob) {
    FILE* fp = std::fopen(experts_txt, "r");
    if (!fp) { std::perror(experts_txt); return false; }
    char line[1024];
    long long gate = -1, up = -1, down = -1; int gu = 0, dn = 0;
    while (std::fgets(line, sizeof line, fp)) {
        if (line[0] == '#') continue;
        int l, a, b; long long off, bytes, g, u, d;
        if (std::sscanf(line, "%d %d %d %lld %lld %lld %lld %lld", &l, &a, &b, &off, &bytes, &g, &u, &d) == 8 && l == layer) {
            gate = g; up = u; down = d; gu = a; dn = b;
        }
    }
    std::fclose(fp);
    if (gate < 0 || gu != GU || dn != DN) { std::printf("layer %d: not an IQ4_XS/IQ4_NL layer in %s\n", layer, experts_txt); return false; }
    const int fd = ::open(gguf, O_RDONLY);
    if (fd < 0) { std::perror(gguf); return false; }
    blob.assign(f.bytes, 0);
    const size_t gub = f.up_off, db = f.bytes - f.down_off;
    bool ok = ::pread(fd, blob.data(), gub, gate + (long long) e * gub) == (ssize_t) gub &&
              ::pread(fd, blob.data() + f.up_off, gub, up + (long long) e * gub) == (ssize_t) gub &&
              ::pread(fd, blob.data() + f.down_off, db, down + (long long) e * db) == (ssize_t) db;
    ::close(fd);
    return ok;
}

int dispatch_check(const cpu::NativeFmt& f, std::mt19937& rng) {
    const auto blob = synthetic_blob(f, rng);
    int diff_vsx = 0, diff_ggml = 0;
    for (int nt = 1; nt <= 8; ++nt) {
        Acts A = make_acts(f, rng, nt, 2.f);
        Out nat(nt, FF), vsx(nt, FF), gml(nt, FF), natd(nt, H), vsxd(nt, H), gmld(nt, H);
        cpu::native_gu_rows(f, blob.data(), A.ap, nt, nat.p, 0, FF);
        cpu::iq256_gu_rows(GU, blob.data(), f.gu_row, f.up_off, H, A.ap, nt, vsx.p, 0, FF);
        ggml_gu(f, blob.data(), A.ap, nt, gml.p, 0, FF);
        cpu::native_down_rows(f, blob.data(), A.hp, nt, natd.p, 0, H);
        cpu::iq4nl256_down_rows(blob.data() + f.down_off, f.d_row, FF, A.hp, nt, vsxd.p, 0, H);
        ggml_down(f, blob.data(), A.hp, nt, gmld.p, 0, H);
        bool eq_vsx = true, eq_gml = true, eqd_vsx = true, eqd_gml = true;
        for (int t = 0; t < nt; ++t) {
            eq_vsx &= std::memcmp(nat.v[t].data(), vsx.v[t].data(), FF * 4) == 0;
            eq_gml &= std::memcmp(nat.v[t].data(), gml.v[t].data(), FF * 4) == 0;
            eqd_vsx &= std::memcmp(natd.v[t].data(), vsxd.v[t].data(), H * 4) == 0;
            eqd_gml &= std::memcmp(natd.v[t].data(), gmld.v[t].data(), H * 4) == 0;
        }
        std::printf("dispatch nt=%d: native_gu_rows == %s   native_down_rows == %s\n", nt,
                    eq_vsx && eq_gml ? "both" : eq_vsx ? "vsx kernel" : eq_gml ? "ggml loop" : "NEITHER",
                    eqd_vsx && eqd_gml ? "both" : eqd_vsx ? "vsx kernel" : eqd_gml ? "ggml loop" : "NEITHER");
        if (!eq_vsx && !eq_gml) ++diff_vsx;
        if (!eqd_vsx && !eqd_gml) ++diff_ggml;
    }
    return diff_vsx + diff_ggml;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void bench(const cpu::NativeFmt& f, std::mt19937& rng, int NE) {
    const auto one = synthetic_blob(f, rng);
    std::vector<uint8_t> all((size_t) NE * f.bytes);
    for (int e = 0; e < NE; ++e) std::memcpy(all.data() + (size_t) e * f.bytes, one.data(), f.bytes);
    const double gu_bytes = 2.0 * f.up_off, d_bytes = (double) (f.bytes - f.down_off);
    std::printf("bench: %d experts x %.2f MB (gate/up %.2f MB, down %.2f MB), single thread; cold = rotating over all experts, "
                "hot = one expert repeated\n", NE, f.bytes / 1e6, gu_bytes / 1e6, d_bytes / 1e6);
    std::printf("%-3s | %-28s | %-28s | %-28s | %-28s\n", "nt", "gate/up cold ms (ggml / vsx)", "gate/up GB/s (ggml / vsx) x",
                "down cold ms (ggml / vsx)", "down GB/s (ggml / vsx) x");
    const int nts[] = {1, 2, 3, 4, 6, 8};
    int rot = 0;
    for (int nt : nts) {
        Acts A = make_acts(f, rng, nt, 2.f);
        Out ff(nt, FF), out(nt, H);
        const int reps = std::max(8, 64 / nt);
        double tg[2] = {0, 0}, td[2] = {0, 0}, th[2] = {0, 0}, thd[2] = {0, 0};
        for (int rep = 0; rep < reps; ++rep) {
            for (int k = 0; k < 2; ++k) {   // alternate ggml / vsx so both see the same cache state
                const uint8_t* blob = all.data() + (size_t) (rot++ % NE) * f.bytes;
                double t0 = now();
                if (k == 0) ggml_gu(f, blob, A.ap, nt, ff.p, 0, FF);
                else cpu::iq256_gu_rows(GU, blob, f.gu_row, f.up_off, H, A.ap, nt, ff.p, 0, FF);
                tg[k] += now() - t0;
                blob = all.data() + (size_t) (rot++ % NE) * f.bytes;
                t0 = now();
                if (k == 0) ggml_down(f, blob, A.hp, nt, out.p, 0, H);
                else cpu::iq4nl256_down_rows(blob + f.down_off, f.d_row, FF, A.hp, nt, out.p, 0, H);
                td[k] += now() - t0;
            }
        }
        for (int k = 0; k < 2; ++k) {   // hot: the same expert, after a warm-up pass
            const uint8_t* blob = all.data();
            if (k == 0) ggml_gu(f, blob, A.ap, nt, ff.p, 0, FF); else cpu::iq256_gu_rows(GU, blob, f.gu_row, f.up_off, H, A.ap, nt, ff.p, 0, FF);
            double t0 = now();
            for (int rep = 0; rep < reps; ++rep) {
                if (k == 0) ggml_gu(f, blob, A.ap, nt, ff.p, 0, FF); else cpu::iq256_gu_rows(GU, blob, f.gu_row, f.up_off, H, A.ap, nt, ff.p, 0, FF);
            }
            th[k] = now() - t0;
            if (k == 0) ggml_down(f, blob, A.hp, nt, out.p, 0, H); else cpu::iq4nl256_down_rows(blob + f.down_off, f.d_row, FF, A.hp, nt, out.p, 0, H);
            t0 = now();
            for (int rep = 0; rep < reps; ++rep) {
                if (k == 0) ggml_down(f, blob, A.hp, nt, out.p, 0, H); else cpu::iq4nl256_down_rows(blob + f.down_off, f.d_row, FF, A.hp, nt, out.p, 0, H);
            }
            thd[k] = now() - t0;
        }
        const double mg0 = tg[0] / reps * 1e3, mg1 = tg[1] / reps * 1e3, md0 = td[0] / reps * 1e3, md1 = td[1] / reps * 1e3;
        std::printf("%-3d | %8.3f / %8.3f           | %6.2f / %6.2f  %5.2fx       | %8.3f / %8.3f           | %6.2f / %6.2f  %5.2fx\n", nt,
                    mg0, mg1, gu_bytes / (mg0 * 1e6), gu_bytes / (mg1 * 1e6), mg0 / mg1,
                    md0, md1, d_bytes / (md0 * 1e6), d_bytes / (md1 * 1e6), md0 / md1);
        const double hg0 = th[0] / reps * 1e3, hg1 = th[1] / reps * 1e3, hd0 = thd[0] / reps * 1e3, hd1 = thd[1] / reps * 1e3;
        std::printf("    hot: gate/up %8.3f / %8.3f ms  %6.2f / %6.2f GB/s %5.2fx   down %8.3f / %8.3f ms  %6.2f / %6.2f GB/s %5.2fx\n",
                    hg0, hg1, gu_bytes / (hg0 * 1e6), gu_bytes / (hg1 * 1e6), hg0 / hg1,
                    hd0, hd1, d_bytes / (hd0 * 1e6), d_bytes / (hd1 * 1e6), hd0 / hd1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    ggml_cpu_init();
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GU, DN, H, FF, f, err)) { std::printf("native_fmt: %s\n", err.c_str()); return 1; }
    std::printf("iq_vsx_parity: IQ4_XS gate/up (row %zu B, up_off %zu), IQ4_NL down (row %zu B), n_embd %d n_ff %d, "
                "iq256_supported(23)=%d\n", f.gu_row, f.up_off, f.d_row, H, FF, (int) cpu::iq256_supported(23));
    std::mt19937 rng(12345);
    const std::string mode = argc > 1 ? argv[1] : "";
    int failures = 0;
    if (mode == "--bench") {
        bench(f, rng, argc > 2 ? std::atoi(argv[2]) : 128);
        return 0;
    }
    if (mode == "--dispatch") {
        failures = dispatch_check(f, rng);
        std::printf("iq_vsx_parity --dispatch: %d failures\n", failures);
        return failures ? 1 : 0;
    }
    if (mode == "--gguf") {
        if (argc < 5) { std::printf("usage: --gguf FILE native_experts.txt LAYER [EXPERT...]\n"); return 2; }
        std::vector<int> experts;
        for (int i = 5; i < argc; ++i) experts.push_back(std::atoi(argv[i]));
        if (experts.empty()) experts = {0, 1, 255, 511};
        for (int e : experts) {
            std::vector<uint8_t> blob;
            if (!load_real(argv[2], argv[3], std::atoi(argv[4]), e, f, blob)) { ++failures; continue; }
            const std::string what = "L" + std::string(argv[4]) + "/e" + std::to_string(e);
            failures += check_blob(f, blob, what.c_str(), rng, 1e-5);
        }
        std::printf("iq_vsx_parity --gguf: %d failures\n", failures);
        return failures ? 1 : 0;
    }
    failures += check_exact(rng);
    for (int s = 0; s < 2; ++s) {
        const auto blob = synthetic_blob(f, rng);
        failures += check_blob(f, blob, s == 0 ? "synth-A" : "synth-B", rng, 1e-5);
    }
    std::printf("iq_vsx_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
