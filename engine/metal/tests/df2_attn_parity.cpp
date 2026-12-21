// metal/tests/df2_attn_parity.cpp - the DFlash2 drafter's block attention (src/engine/msl/dflash2.metal df2_attn_part + df2_attn_merge)
// against a double-precision reference, for the two drafter shapes the engine takes: Flash-Next 32:8 (non-causal inside the block) and
// Qwen4 / RadixArk 16:2 (causal inside the block), on a short context and on one past the sliding window.  No model.  Exit 0 = passed.
//
//   df2_attn_parity
#include "mtl_rt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr int HD = 128, ROWS = 8, RING = 2064, MAXCH = 33;   // dflash2.inc DF2_RING / DF2_MAXCH, the block's 8 rows
constexpr double TOL = 1e-4;                                  // relative max error (FP32 softmax over up to 2056 keys)
struct AttnArgs { uint32_t ring, window, nh, nkv, causal; };

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}
}  // namespace

int main() {
    mtl::Context cx;
    const std::string here = __FILE__;
    const int lib = cx.compile({here.substr(0, here.rfind('/')) + "/../src/engine/msl/dflash2.metal"});
    if (lib < 0) { std::printf("FAIL dflash2.metal did not compile\n"); return 1; }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rnd = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = nd(rng); return v; };
    auto up = [&](const std::vector<float>& v) { mtl::Buffer b = cx.alloc(v.size() * 4); std::memcpy(b.ptr, v.data(), v.size() * 4); return b; };

    struct Case { int nh, nkv; bool causal; int s, window, floor; const char* name; };
    const Case cases[] = {
        {32, 8, false, 300, 2048, 0, "Flash-Next 32:8 non-causal, 300 context rows"},
        {16, 2, true, 300, 2048, 0, "Qwen4 16:2 causal, 300 context rows"},
        {16, 2, true, 2500, 2048, 0, "Qwen4 16:2 causal, past the window (2500 positions)"},
        {16, 2, false, 777, 2048, 100, "Qwen4 16:2 non-causal, lineage floor at 100"},
        {16, 2, true, 0, 2048, 0, "Qwen4 16:2 causal, no context (the block only)"},
    };
    for (const Case& c : cases) {
        const int kvd = c.nkv * HD, qd = c.nh * HD;
        const std::vector<float> q = rnd((size_t) ROWS * qd), kr = rnd((size_t) RING * kvd), vr = rnd((size_t) RING * kvd),
                                 kb = rnd((size_t) ROWS * kvd), vb = rnd((size_t) ROWS * kvd);
        // reference: row r, head h attends ring positions j in [lo, s) with j > s + r - window, and block keys b (b <= r when causal)
        const int lo = std::max(std::max(0, c.s - (c.window - 1)), c.floor);
        std::vector<double> ref((size_t) ROWS * qd);
        for (int r = 0; r < ROWS; ++r)
            for (int h = 0; h < c.nh; ++h) {
                const int kv = h / (c.nh / c.nkv);
                const float* qr = &q[((size_t) r * c.nh + h) * HD];
                std::vector<double> sc;
                std::vector<const float*> vs;
                auto add = [&](const float* k, const float* v) {
                    double d = 0;
                    for (int i = 0; i < HD; ++i) d += (double) qr[i] * k[i];
                    sc.push_back(d / std::sqrt((double) HD));
                    vs.push_back(v);
                };
                for (int j = lo; j < c.s; ++j)
                    if (j > c.s + r - c.window) add(&kr[((size_t) (j % RING) * c.nkv + kv) * HD], &vr[((size_t) (j % RING) * c.nkv + kv) * HD]);
                for (int b = 0; b < ROWS; ++b)
                    if (!c.causal || b <= r) add(&kb[((size_t) b * c.nkv + kv) * HD], &vb[((size_t) b * c.nkv + kv) * HD]);
                const double m = *std::max_element(sc.begin(), sc.end());
                double l = 0;
                for (double& x : sc) { x = std::exp(x - m); l += x; }
                for (int i = 0; i < HD; ++i) {
                    double o = 0;
                    for (size_t k = 0; k < sc.size(); ++k) o += sc[k] * vs[k][i];
                    ref[((size_t) r * c.nh + h) * HD + i] = o / l;
                }
            }
        const int32_t anchor[4] = {0, c.s, c.floor, 0};
        mtl::Buffer bq = up(q), bkr = up(kr), bvr = up(vr), bkb = up(kb), bvb = up(vb), ban = cx.alloc(16),
                    part = cx.alloc((size_t) 4 * MAXCH * (c.nh / 4) * 32 * 130), out = cx.alloc((size_t) 4 * ROWS * qd);
        std::memcpy(ban.ptr, anchor, 16);
        const AttnArgs aa{(uint32_t) RING, (uint32_t) c.window, (uint32_t) c.nh, (uint32_t) c.nkv, c.causal ? 1u : 0u};
        mtl::Pipeline pp = cx.pipeline(lib, "df2_attn_part"), pm = cx.pipeline(lib, "df2_attn_merge");
        mtl::Dispatch d1, d2;
        d1.p = &pp;
        d1.args = {mtl::Arg::B(bq), mtl::Arg::B(bkr), mtl::Arg::B(bvr), mtl::Arg::B(bkb), mtl::Arg::B(bvb), mtl::Arg::B(ban, 4), mtl::Arg::B(part),
                   mtl::Arg::V(aa)};
        d1.grid[0] = (uint32_t) c.nh / 4; d1.grid[1] = MAXCH; d1.tg[0] = 64;
        d2.p = &pm;
        d2.args = {mtl::Arg::B(part), mtl::Arg::B(ban, 4), mtl::Arg::B(out), mtl::Arg::V(aa)};
        d2.grid[0] = (uint32_t) c.nh / 4 * 32; d2.tg[0] = 128;
        cx.run({d1});
        cx.run({d2});
        double e = 0, mx = 0;
        const float* got = out.as<float>();
        for (size_t i = 0; i < ref.size(); ++i) { e = std::max(e, std::fabs(got[i] - ref[i])); mx = std::max(mx, std::fabs(ref[i])); }
        char msg[256];
        std::snprintf(msg, sizeof msg, "%s: rel err %.2e", c.name, mx > 0 ? e / mx : e);
        check(mx > 0 ? e / mx < TOL : e < TOL, msg);
    }
    std::printf("%s\n", failures ? "df2_attn_parity: FAILED" : "df2_attn_parity: all passed");
    return failures ? 1 : 0;
}
