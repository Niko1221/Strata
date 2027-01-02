// metal/tests/qsa_select_bench.cpp - the QSA index selection at a long context: the scores and the top-k cells of
// T query rows over every block of a context of `pos` cells, as the prompt chain (qsa_score_mm + qsa_topk) and the decode window
// (qsa_score / qsa_score_t + qsa_topk2) run them.  Each variant against the original, bitwise (scores and selected cells), then
// the GPU time of each (median of --reps).
//   qsa_select_bench [--pos P] [--T 2048] [--reps 5]
// prompt: qsa_topk vs the split selection (qsa_topk_part_p + qsa_topk_merge_p).  decode (T = 1..4): qsa_score vs qsa_score_t;
// qsa_topk2 vs the split selection (qsa_topk_part + qsa_topk_merge).  Exit 1 on any difference.
#include "mtl_rt.h"
#include "ref_quant.h"
#include "engine/geo.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int QB = strata_metal::geo::BUD, IH = 4, ID = 128;
struct QsaArgs { uint32_t pos0, pos_base, max_cells, n_tok; float eps; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    uint32_t pos = 917504 - 2048;
    int T = 2048, reps = 5;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--pos") pos = (uint32_t) std::atoll(argv[i + 1]);
        else if (k == "--T") T = std::atoi(argv[i + 1]);
        else if (k == "--reps") reps = std::atoi(argv[i + 1]);
    }
    mtl::Context cx;
    const std::string pre = strata_metal::geo::prelude() + "#define NO_GGML_COMMON 1\n";
    const int lp = cx.compile({"qsa.metal", "qsa_prompt.metal"}, pre), ld = cx.compile({"qsa.metal", "qsa2.metal"}, pre);
    const uint32_t MAXC = pos + (uint32_t) T + 64, MB = MAXC / 4 + 2;
    std::printf("device %s, pos %u, T %d, %u blocks, QBUDGET %d\n", cx.device_name().c_str(), pos, T, (pos + T) / 4 + 1, QB);
    mtl::Buffer qidx = cx.alloc(4 * (size_t) T * IH * ID), pooled = cx.alloc(2 * (size_t) MB * ID), dead = cx.alloc(4 * ID),
                sa = cx.alloc(4 * (size_t) T * MB), sb = cx.alloc(4 * (size_t) T * MB), ia = cx.alloc(4 * (size_t) T * QB),
                ib = cx.alloc(4 * (size_t) T * QB);
    ref::Rng r(7);
    for (size_t i = 0; i < (size_t) T * IH * ID; ++i) qidx.as<float>()[i] = r.sym();
    for (size_t i = 0; i < (size_t) MB * ID; ++i) pooled.as<uint16_t>()[i] = ref::f32_to_f16(r.sym() * (0.5f + r.uni()));
    for (int i = 0; i < ID; ++i) dead.as<float>()[i] = r.sym();
    auto D = [&](const mtl::Pipeline& p, std::vector<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t tg) {
        mtl::Dispatch d; d.p = &p; d.args = std::move(args); d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = 1; d.tg[0] = tg; return d;
    };
    auto timeit = [&](const std::vector<mtl::Dispatch>& ds) {
        cx.run(ds);
        std::vector<double> t;
        for (int i = 0; i < reps; ++i) t.push_back(cx.run(ds));
        return median(t) * 1e3;
    };
    auto same = [](const mtl::Buffer& a, const mtl::Buffer& b, size_t n) { return std::memcmp(a.ptr, b.ptr, n) == 0; };
    int fails = 0;
    // ---- prompt: qsa_score_mm + qsa_topk
    {
        QsaArgs a{pos, 0, MAXC, (uint32_t) T, 1e-6f};
        const uint32_t gb = (pos + T) / 4 / 64 + 1, gt = ((uint32_t) T + 15) / 16;
        mtl::Pipeline s0 = cx.pipeline(lp, "qsa_score_mm"), k0 = cx.pipeline(lp, "qsa_topk");
        const auto d0 = D(s0, {mtl::Arg::B(qidx), mtl::Arg::B(pooled), mtl::Arg::B(dead), mtl::Arg::B(sa), mtl::Arg::V(a)}, gb, gt, 128);
        cx.run({d0});
        const auto t0 = D(k0, {mtl::Arg::B(sa), mtl::Arg::B(ia), mtl::Arg::V(a)}, (uint32_t) T, 1, 1024);
        cx.run({t0});
        // the split selection (qsa_topk_part_p + qsa_topk_merge_p) against qsa_topk
        const int SLOT = (QB + 3) / 4 + 8, SMAX = (int) ((MB + 4095) / 4096);
        struct { uint32_t nsplit, stride; } sp{(uint32_t) std::max(1u, ((pos + T) / 4 + 1 + 4095) / 4096), (uint32_t) (SMAX * SLOT)};
        mtl::Buffer cand = cx.alloc(4 * (size_t) T * SMAX * SLOT), cnt = cx.alloc(4 * (size_t) T * SMAX);
        mtl::Pipeline kp = cx.pipeline(lp, "qsa_topk_part_p"), km = cx.pipeline(lp, "qsa_topk_merge_p");
        std::memset(ib.ptr, 0xff, 4 * (size_t) T * QB);
        const auto p1 = D(kp, {mtl::Arg::B(sa), mtl::Arg::B(cand), mtl::Arg::B(cnt), mtl::Arg::V(a), mtl::Arg::V(sp)}, sp.nsplit, (uint32_t) T, 1024);
        auto p2 = D(km, {mtl::Arg::B(sa), mtl::Arg::B(cand), mtl::Arg::B(cnt), mtl::Arg::B(ib), mtl::Arg::V(a), mtl::Arg::V(sp)}, (uint32_t) T, 1, 1024);
        p2.barrier = true;
        cx.run({p1, p2});
        const bool oks = same(ia, ib, 4 * (size_t) T * QB);
        fails += !oks;
        std::printf("prompt  T %d: top-k split (%u slices) %s; qsa_score_mm %.2f ms; qsa_topk %.2f ms -> split %.2f ms\n", T, sp.nsplit,
                    oks ? "BITWISE" : "DIFFER", timeit({d0}), timeit({t0}), timeit({p1, p2}));
    }
    // ---- decode: T = 1..4 rows at the end of the context
    for (int nt = 1; nt <= 4; ++nt) {
        QsaArgs a{pos + (uint32_t) T - (uint32_t) nt, 0, MAXC, (uint32_t) nt, 1e-6f};
        const uint32_t gx = (a.pos0 + nt) / 4 / 8 + 1;
        mtl::Pipeline s0 = cx.pipeline(ld, "qsa_score"), s1 = cx.pipeline(ld, "qsa_score_t"),
                      k0 = cx.pipeline(ld, "qsa_topk2");
        const auto d0 = D(s0, {mtl::Arg::B(qidx), mtl::Arg::B(pooled), mtl::Arg::B(dead), mtl::Arg::B(sa), mtl::Arg::V(a)}, gx, (uint32_t) nt, 256);
        const auto d1 = D(s1, {mtl::Arg::B(qidx), mtl::Arg::B(pooled), mtl::Arg::B(dead), mtl::Arg::B(sb), mtl::Arg::V(a)}, gx, 1, 256);
        cx.run({d0}); cx.run({d1});
        bool ok = true;
        for (int t = 0; t < nt && ok; ++t) {
            const size_t nb = (a.pos0 + t + 1) / 4 + 1;
            ok = std::memcmp(sa.as<float>() + (size_t) t * MB, sb.as<float>() + (size_t) t * MB, 4 * nb) == 0;
        }
        fails += !ok;
        const auto t0 = D(k0, {mtl::Arg::B(sa), mtl::Arg::B(ia), mtl::Arg::V(a)}, (uint32_t) nt, 1, 1024);
        cx.run({t0});
        // the split selection (qsa_topk_part + qsa_topk_merge) against qsa_topk2
        mtl::Pipeline kp = cx.pipeline(ld, "qsa_topk_part"), km = cx.pipeline(ld, "qsa_topk_merge");
        const int SPLIT = 32, SLOT = (QB + 3) / 4 + 8;
        mtl::Buffer cand = cx.alloc(4 * (size_t) nt * SPLIT * SLOT), cnt = cx.alloc(4 * (size_t) nt * SPLIT);
        std::memset(ib.ptr, 0xff, 4 * (size_t) nt * QB);
        const auto p1 = D(kp, {mtl::Arg::B(sa), mtl::Arg::B(cand), mtl::Arg::B(cnt), mtl::Arg::V(a)}, SPLIT, (uint32_t) nt, 1024);
        auto p2 = D(km, {mtl::Arg::B(sa), mtl::Arg::B(cand), mtl::Arg::B(cnt), mtl::Arg::B(ib), mtl::Arg::V(a)}, (uint32_t) nt, 1, 1024);
        p2.barrier = true;
        cx.run({p1, p2});
        const bool oks = same(ia, ib, 4 * (size_t) nt * QB);
        fails += !oks;
        std::printf("decode  T %d: qsa_score %.3f ms -> qsa_score_t %.3f ms (%s); qsa_topk2 %.3f ms -> split %.3f ms (%s)\n", nt,
                    timeit({d0}), timeit({d1}), ok ? "BITWISE" : "DIFFER", timeit({t0}), timeit({p1, p2}), oks ? "BITWISE" : "DIFFER");
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
