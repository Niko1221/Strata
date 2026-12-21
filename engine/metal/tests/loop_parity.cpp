// metal/tests/loop_parity.cpp - the looped adapter's Metal kernels (src/engine/msl/loop.metal) against a double-precision
// reference of the CUDA fork's formulas (loop_adapter.cu), on random rows; and the GDN value-head map (loop_vhead.h)
// against llama.cpp's _reorder_v_heads ([k, r, d] -> [r, k, d]).  No model.  Exit 0 = every check passed.
//
//   loop_parity
#include "mtl_rt.h"
#include "../src/engine/loop_vhead.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using strata::metal_engine::loop_vhead_tile;

namespace {
constexpr uint32_t N = 2560, HC = 4, HD = N * HC, RANK = 128, LR = 16, NT = 3;   // Flash-Next's widths, 3 rows
constexpr float EPS = 1e-6f;
constexpr double TOL = 1e-5;   // relative max error (FP32 sums of up to 20480 terms against double)
struct LoraArgs { uint32_t in_dim, out_dim, rank, x_stride, y_stride; };
struct HcArgs { uint32_t n_embd, hc, hc_dim, rank; float eps; };

int failures = 0;
std::string sci(double v) { char b[32]; std::snprintf(b, sizeof b, "%.2e", v); return b; }
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}
double rel(const float* got, const std::vector<double>& ref) {
    double e = 0, m = 0;
    for (size_t i = 0; i < ref.size(); ++i) { e = std::max(e, std::fabs(got[i] - ref[i])); m = std::max(m, std::fabs(ref[i])); }
    return m > 0 ? e / m : e;
}
std::vector<double> gnorm(const std::vector<float>& x, const std::vector<float>& w, std::vector<double>* rms) {
    std::vector<double> y(x.size());
    for (uint32_t t = 0; t < NT; ++t)
        for (uint32_t c = 0; c < HC; ++c) {
            const size_t b = ((size_t) t * HC + c) * N;
            double s = 0;
            for (uint32_t i = 0; i < N; ++i) s += (double) x[b + i] * x[b + i];
            const double ms = s / N + EPS;
            if (rms) (*rms)[t * HC + c] = std::sqrt(ms);
            for (uint32_t i = 0; i < N; ++i) y[b + i] = x[b + i] / std::sqrt(ms) * w[(size_t) c * N + i];
        }
    return y;
}
}  // namespace

int main() {
    // ---- the value-head map: llama.cpp's permutation of a [hk, R, d] block is [R, hk, d]
    {
        const int64_t hk = 16, hv = 48, R = hv / hk, dv = 2, rows = 5;
        std::vector<float> m((size_t) (7 + hv * dv) * rows), cols((size_t) rows * hv * dv);
        for (size_t i = 0; i < m.size(); ++i) m[i] = (float) i;
        for (size_t i = 0; i < cols.size(); ++i) cols[i] = (float) i;
        const std::vector<float> m0 = m, c0 = cols;
        bool ok = loop_vhead_tile(m, 7 + hv * dv, rows, true, 7, hk, hv, dv);
        bool ok2 = loop_vhead_tile(cols, rows, hv * dv, false, 0, hk, hv, dv);
        for (int64_t k = 0; k < hk; ++k)
            for (int64_t r = 0; r < R; ++r)
                for (int64_t d = 0; d < dv; ++d) {
                    const int64_t src = (k * R + r) * dv + d, dst = (r * hk + k) * dv + d;   // [k, r, d] -> [r, k, d]
                    for (int64_t c = 0; c < rows; ++c) ok = ok && m[(size_t) ((7 + dst) * rows + c)] == m0[(size_t) ((7 + src) * rows + c)];
                    for (int64_t c = 0; c < rows; ++c) ok2 = ok2 && cols[(size_t) (c * hv * dv + dst)] == c0[(size_t) (c * hv * dv + src)];
                }
        for (int64_t i = 0; i < 7 * rows; ++i) ok = ok && m[(size_t) i] == m0[(size_t) i];   // rows before row0 stay
        check(ok, "value-head rows follow llama.cpp's _reorder_v_heads (rows before the V block untouched)");
        check(ok2, "value-head input columns follow _reorder_v_heads");
        std::vector<float> bad(10);
        check(!loop_vhead_tile(bad, 10, 1, true, 0, hk, hv, 1), "a shape without hv heads is refused");
    }

    mtl::Context cx;
    const std::string here = __FILE__;
    const int lib = cx.compile({here.substr(0, here.rfind('/')) + "/../src/engine/msl/loop.metal"});
    if (lib < 0) { std::printf("FAIL loop.metal did not compile\n"); return 1; }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rnd = [&](size_t n, float s) { std::vector<float> v(n); for (float& x : v) x = s * nd(rng); return v; };
    auto up = [&](const std::vector<float>& v) { mtl::Buffer b = cx.alloc(v.size() * 4); std::memcpy(b.ptr, v.data(), v.size() * 4); return b; };
    auto run = [&](const char* fn, std::vector<mtl::Arg> args, uint32_t gx, uint32_t gy) {
        mtl::Pipeline p = cx.pipeline(lib, fn);
        mtl::Dispatch d;
        d.p = &p; d.args = std::move(args); d.grid[0] = gx; d.grid[1] = gy; d.tg[0] = 256;
        cx.run({d});
    };
    const std::vector<float> x = rnd((size_t) NT * HD, 1.0f), a = rnd((size_t) NT * HD, 0.5f), w = rnd(HD, 1.0f);

    // ---- grouped RMSNorm (every one of a threadgroup's 8 simdgroups must see the whole sum)
    {
        std::vector<double> rr(NT * HC);
        const std::vector<double> ref = gnorm(x, w, &rr);
        mtl::Buffer bx = up(x), bw = up(w), out = cx.alloc((size_t) NT * HD * 4), rms = cx.alloc(NT * HC * 4);
        HcArgs ha{N, HC, HD, 0, EPS};
        const uint32_t has = 1;
        run("loop_gnorm", {mtl::Arg::B(bx), mtl::Arg::B(bw), mtl::Arg::B(out), mtl::Arg::B(rms), mtl::Arg::V(ha), mtl::Arg::V(has)}, HC, NT);
        const double e = rel(out.as<float>(), ref), er = rel(rms.as<float>(), rr);
        check(e < TOL && er < TOL, "loop_gnorm: rel err " + sci(e) + ", rms " + sci(er));
    }
    // ---- LoRA: y += B (A x), strided rows
    {
        const uint32_t in = N, outd = 6144, ys = outd + 64;
        const std::vector<float> A = rnd((size_t) LR * in, 0.02f), B = rnd((size_t) outd * LR, 0.02f), y0 = rnd((size_t) NT * ys, 1.0f);
        std::vector<double> ref(y0.begin(), y0.end());
        for (uint32_t t = 0; t < NT; ++t) {
            double tmp[LR];
            for (uint32_t r = 0; r < LR; ++r) { tmp[r] = 0; for (uint32_t k = 0; k < in; ++k) tmp[r] += (double) x[(size_t) t * HD + k] * A[(size_t) r * in + k]; }
            for (uint32_t o = 0; o < outd; ++o) for (uint32_t r = 0; r < LR; ++r) ref[(size_t) t * ys + o] += tmp[r] * B[(size_t) o * LR + r];
        }
        mtl::Buffer bx = up(x), bA = up(A), bB = up(B), y = up(y0), tmp = cx.alloc(NT * RANK * 4);
        LoraArgs la{in, outd, LR, HD, ys};
        run("loop_lora_a", {mtl::Arg::B(bx), mtl::Arg::B(bA), mtl::Arg::B(tmp), mtl::Arg::V(la)}, LR, NT);
        run("loop_lora_b", {mtl::Arg::B(tmp), mtl::Arg::B(bB), mtl::Arg::B(y), mtl::Arg::V(la)}, (outd + 255) / 256, NT);
        const double e = rel(y.as<float>(), ref);
        check(e < TOL, "loop_lora_a + loop_lora_b: rel err " + sci(e) + " (columns past out_dim untouched: " +
                           std::string(y.as<float>()[outd] == y0[outd] ? "yes" : "NO") + ")");
        failures += y.as<float>()[outd] != y0[outd];
    }
    // ---- workspace entry: R = anchor + gs (ns * rms_a - anchor) + gm (B (A [ns, na]))
    {
        const std::vector<float> ws = rnd(HD, 1.0f), wa = rnd(HD, 1.0f), A = rnd((size_t) RANK * 2 * HD, 0.01f), B = rnd((size_t) HD * RANK, 0.01f),
                                 gs = rnd(HD, 0.3f), gm = rnd(HD, 0.3f);
        std::vector<double> rr(NT * HC);
        const std::vector<double> ns = gnorm(x, ws, nullptr), na = gnorm(a, wa, &rr);
        std::vector<double> ref((size_t) NT * HD);
        for (uint32_t t = 0; t < NT; ++t) {
            std::vector<double> tmp(RANK, 0);
            for (uint32_t r = 0; r < RANK; ++r)
                for (uint32_t k = 0; k < HD; ++k)
                    tmp[r] += ns[(size_t) t * HD + k] * A[(size_t) r * 2 * HD + k] + na[(size_t) t * HD + k] * A[(size_t) r * 2 * HD + HD + k];
            for (uint32_t j = 0; j < HD; ++j) {
                double d = 0;
                for (uint32_t r = 0; r < RANK; ++r) d += tmp[r] * B[(size_t) j * RANK + r];
                const size_t i = (size_t) t * HD + j;
                ref[i] = a[i] + gs[j] * (ns[i] * rr[t * HC + j / N] - a[i]) + gm[j] * d;
            }
        }
        mtl::Buffer bx = up(x), ba = up(a), bws = up(ws), bwa = up(wa), bA = up(A), bB = up(B), bgs = up(gs), bgm = up(gm),
                    ons = cx.alloc((size_t) NT * HD * 4), ona = cx.alloc((size_t) NT * HD * 4), rms = cx.alloc(NT * HC * 4),
                    tmp = cx.alloc(NT * RANK * 4), R = cx.alloc((size_t) NT * HD * 4);
        HcArgs ha{N, HC, HD, RANK, EPS};
        const uint32_t no = 0, yes = 1;
        run("loop_gnorm", {mtl::Arg::B(bx), mtl::Arg::B(bws), mtl::Arg::B(ons), mtl::Arg::B(rms), mtl::Arg::V(ha), mtl::Arg::V(no)}, HC, NT);
        run("loop_gnorm", {mtl::Arg::B(ba), mtl::Arg::B(bwa), mtl::Arg::B(ona), mtl::Arg::B(rms), mtl::Arg::V(ha), mtl::Arg::V(yes)}, HC, NT);
        run("loop_ws_a", {mtl::Arg::B(ons), mtl::Arg::B(ona), mtl::Arg::B(bA), mtl::Arg::B(tmp), mtl::Arg::V(ha)}, RANK, NT);
        run("loop_ws_comb", {mtl::Arg::B(ba), mtl::Arg::B(ons), mtl::Arg::B(rms), mtl::Arg::B(tmp), mtl::Arg::B(bB), mtl::Arg::B(bgs),
                             mtl::Arg::B(bgm), mtl::Arg::B(R), mtl::Arg::V(ha)}, HD / 256, NT);
        const double e = rel(R.as<float>(), ref);
        check(e < TOL, "workspace entry: rel err " + sci(e));
    }
    // ---- cross-pass mixer, in place: R = x + dk x + g (B (A norm(m_prev)))
    {
        const std::vector<float> wn = rnd(HD, 1.0f), A = rnd((size_t) RANK * HD, 0.01f), B = rnd((size_t) HD * RANK, 0.01f),
                                 g = rnd(HD, 0.3f), dk = rnd(HD, 0.3f);
        const std::vector<double> u = gnorm(a, wn, nullptr);
        std::vector<double> ref((size_t) NT * HD);
        for (uint32_t t = 0; t < NT; ++t) {
            std::vector<double> tmp(RANK, 0);
            for (uint32_t r = 0; r < RANK; ++r) for (uint32_t k = 0; k < HD; ++k) tmp[r] += u[(size_t) t * HD + k] * A[(size_t) r * HD + k];
            for (uint32_t j = 0; j < HD; ++j) {
                double d = 0;
                for (uint32_t r = 0; r < RANK; ++r) d += tmp[r] * B[(size_t) j * RANK + r];
                const size_t i = (size_t) t * HD + j;
                ref[i] = x[i] + dk[j] * x[i] + g[j] * d;
            }
        }
        mtl::Buffer ba = up(a), bwn = up(wn), bA = up(A), bB = up(B), bg = up(g), bdk = up(dk), R = up(x),
                    un = cx.alloc((size_t) NT * HD * 4), rms = cx.alloc(NT * HC * 4), tmp = cx.alloc(NT * RANK * 4);
        HcArgs ha{N, HC, HD, RANK, EPS};
        LoraArgs la{HD, 0, RANK, HD, 0};
        const uint32_t no = 0;
        run("loop_gnorm", {mtl::Arg::B(ba), mtl::Arg::B(bwn), mtl::Arg::B(un), mtl::Arg::B(rms), mtl::Arg::V(ha), mtl::Arg::V(no)}, HC, NT);
        run("loop_lora_a", {mtl::Arg::B(un), mtl::Arg::B(bA), mtl::Arg::B(tmp), mtl::Arg::V(la)}, RANK, NT);
        run("loop_mix_comb", {mtl::Arg::B(R), mtl::Arg::B(tmp), mtl::Arg::B(bB), mtl::Arg::B(bg), mtl::Arg::B(bdk), mtl::Arg::B(R),
                              mtl::Arg::V(ha)}, HD / 256, NT);
        const double e = rel(R.as<float>(), ref);
        check(e < TOL, "cross-pass mixer (in place): rel err " + sci(e));
    }
    // ---- delta_rms_match (Looped-Qwen4 v4): acc = B tmp, scaled per (token, stream) to a target RMS, then combined
    {
        const std::vector<float> B = rnd((size_t) HD * RANK, 0.01f), tmpv = rnd((size_t) NT * RANK, 1.0f), ns = rnd((size_t) NT * HD, 1.0f),
                                 g1 = rnd(HD, 0.01f), g2 = rnd(HD, 0.01f), rmsv = rnd(NT * HC, 1.0f);
        std::vector<float> rpos(rmsv);
        for (float& v : rpos) v = std::fabs(v) + 0.1f;   // the anchor's stream RMS (positive)
        std::vector<double> acc((size_t) NT * HD, 0);
        for (uint32_t t = 0; t < NT; ++t)
            for (uint32_t j = 0; j < HD; ++j)
                for (uint32_t r = 0; r < RANK; ++r) acc[(size_t) t * HD + j] += (double) tmpv[(size_t) t * RANK + r] * B[(size_t) j * RANK + r];
        auto rms_of = [&](const auto& v, uint32_t t, uint32_t c) {
            double s = 0;
            for (uint32_t i = 0; i < N; ++i) { const double q = v[(size_t) t * HD + c * N + i]; s += q * q; }
            return std::sqrt(s / N + EPS);
        };
        for (uint32_t mode = 0; mode < 2; ++mode) {
            std::vector<double> ref((size_t) NT * HD);
            const std::vector<float>& base = mode == 0 ? a : x;
            for (uint32_t t = 0; t < NT; ++t)
                for (uint32_t c = 0; c < HC; ++c) {
                    const double tgt = mode == 0 ? (double) rpos[t * HC + c] : rms_of(base, t, c);
                    const double sc = tgt / rms_of(acc, t, c);
                    for (uint32_t i = 0; i < N; ++i) {
                        const uint32_t j = c * N + i;
                        const size_t k = (size_t) t * HD + j;
                        const double d = acc[k] * sc, bv = base[k];
                        ref[k] = mode == 1 ? bv + g2[j] * bv + g1[j] * d : bv + g1[j] * (ns[k] * rpos[t * HC + c] - bv) + g2[j] * d;
                    }
                }
            mtl::Buffer bB = up(B), bt = up(tmpv), bacc = cx.alloc((size_t) NT * HD * 4), bbase = up(base), bns = up(ns), brms = up(rpos),
                        bg1 = up(g1), bg2 = up(g2), R = mode == 1 ? bbase : cx.alloc((size_t) NT * HD * 4);
            LoraArgs la{0, HD, RANK, 0, HD};
            HcArgs ha{N, HC, HD, 0, EPS};
            run("loop_proj_b", {mtl::Arg::B(bt), mtl::Arg::B(bB), mtl::Arg::B(bacc), mtl::Arg::V(la)}, HD / 256, NT);
            run("loop_rm_comb", {mtl::Arg::B(bbase), mtl::Arg::B(bns), mtl::Arg::B(brms), mtl::Arg::B(bacc), mtl::Arg::B(bg1), mtl::Arg::B(bg2),
                                 mtl::Arg::B(R), mtl::Arg::V(ha), mtl::Arg::V(mode)}, HC, NT);
            const double e = rel(R.as<float>(), ref);
            check(e < TOL, std::string(mode ? "delta_rms_match mixer (in place)" : "delta_rms_match entry") + ": rel err " + sci(e));
        }
    }
    // ---- --loop-pullback: R += c_s (R - m)
    {
        const float c[4] = {-0.380894f, -0.435584f, -0.400372f, -0.216942f};
        std::vector<double> ref((size_t) NT * HD);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] = x[i] + (double) c[(i % HD) / N] * ((double) x[i] - a[i]);
        mtl::Buffer R = up(x), m = up(a);
        HcArgs ha{N, HC, HD, 0, EPS};
        struct { float c[4]; } pc{{c[0], c[1], c[2], c[3]}};
        run("loop_pullback", {mtl::Arg::B(R), mtl::Arg::B(m), mtl::Arg::V(ha), mtl::Arg::V(pc)}, HD / 256, NT);
        const double e = rel(R.as<float>(), ref);
        check(e < TOL, "loop_pullback (B2+ preset): rel err " + sci(e));
        R = up(x);
        struct { float c[4]; } z{{0, 0, 0, 0}};
        run("loop_pullback", {mtl::Arg::B(R), mtl::Arg::B(m), mtl::Arg::V(ha), mtl::Arg::V(z)}, HD / 256, NT);
        check(std::memcmp(R.ptr, x.data(), x.size() * 4) == 0, "loop_pullback with c = 0 leaves R bit-identical");
    }
    std::printf("%s\n", failures ? "loop_parity: FAILED" : "loop_parity: all passed");
    return failures ? 1 : 0;
}
