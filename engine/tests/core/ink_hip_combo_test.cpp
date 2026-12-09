// engine/tests/core/ink_hip_combo_test.cpp - the combination rules of the Inkling switches (ink-all, no GPU, no HIP).
//  - which attention a decode visit runs for every combination of GQA_SHARED, DEC_FUSE bit 4, DEC_SPLITS, visit kind, batch rows, exact-rows, tickets
//  - DEC_FUSE bit 4 and GQA_SHARED never on the same visit; bit 4 stays on the sliding-window visits; switches off = the stock choice
//  - the verify-window predicate (2..16 rows, global visits) is disjoint from the one-token predicate
//  - resolve(): every DEC_FUSE bit survives, bit-exact flag, one line per rule, nothing for an all-off start
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_hip_combo.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace strata::inkling2::combo;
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

bool has(const Resolved& r, const char* needle) {
    for (const auto& l : r.lines) if (l.find(needle) != std::string::npos) return true;
    return false;
}

void test_decode_paths() {
    const int Bs[] = {1, 2, 3, 4, 5, 8, 12, 16, 64};
    const int splits[] = {4, 8, 16, 32};
    long n = 0, gqa_n = 0, fused_n = 0;
    for (unsigned fuse = 0; fuse <= p1::kFuseAll; ++fuse)
        for (int gqa = 0; gqa < 2; ++gqa)
            for (int geom = 0; geom < 2; ++geom)
                for (int ds : splits)
                    for (int swa = 0; swa < 2; ++swa)
                        for (int B : Bs)
                            for (int ex = 0; ex < 2; ++ex)
                                for (int tk = 0; tk < 2; ++tk) {
                                    ++n;
                                    const DecAttn pth = decode_attn_path(gqa, geom, fuse, ds, swa, B, ex, tk, 128);
                                    const bool g = gqa_decode_visit(gqa, swa, B, ex, geom);
                                    CHECK((pth == DecAttn::GqaShared) == g);                          // GqaShared exactly where the predicate says
                                    const bool f4 = fuse_attn_decode(fuse, g, ds, swa, B, tk, 128);
                                    CHECK(!(g && f4));                                                 // bit 4 and GQA_SHARED never on one visit
                                    if (pth == DecAttn::FusedSplit) { CHECK(!g); CHECK((fuse & p1::kFuseAttn) != 0); ++fused_n; }
                                    if (g) { ++gqa_n; CHECK(gqa && !swa && B == 1 && !ex && geom); }
                                    // sliding-window visits: GQA_SHARED changes nothing
                                    if (swa) CHECK(pth == decode_attn_path(false, geom, fuse, ds, swa, B, ex, tk, 128));
                                    // GQA_SHARED off: bit 4 off -> the stock choice (4 splits, or the DEC_SPLITS kernels on a global visit)
                                    if (!gqa && (fuse & p1::kFuseAttn) == 0 && (B <= 4 || ex))
                                        CHECK(pth == ((ds > 4 && !swa) ? DecAttn::SplitDyn : DecAttn::Split4));
                                    // bit 4 + DEC_SPLITS>4: the DEC_SPLITS kernels win on global visits
                                    if (!g && (fuse & p1::kFuseAttn) != 0 && ds > 4 && !swa && (B <= 4 || ex)) CHECK(pth == DecAttn::SplitDyn);
                                    // a batch of 5+ rows without exact rows never takes the 4-split family
                                    if (!g && B > 4 && !ex) CHECK(pth == DecAttn::Other);
                                    // global visit, one token, GQA on, supported geometry: GQA_SHARED whatever DEC_FUSE says
                                    if (gqa && geom && !swa && B == 1 && !ex) CHECK(pth == DecAttn::GqaShared);
                                    // bit 4 on a supported sliding-window visit is taken (the saving of bit 4 is mostly there)
                                    if ((fuse & p1::kFuseAttn) != 0 && swa && (B <= 4 || ex) && tk) CHECK(pth == DecAttn::FusedSplit);
                                }
    CHECK(n == 64L * 2 * 2 * 4 * 2 * 9 * 2 * 2);
    CHECK(gqa_n > 0 && fused_n > 0);
}

void test_verify_predicate() {
    for (int gqa = 0; gqa < 2; ++gqa)
        for (int swa = 0; swa < 2; ++swa)
            for (int ex = 0; ex < 2; ++ex)
                for (int geom = 0; geom < 2; ++geom)
                    for (int B = 1; B <= 20; ++B) {
                        const bool v = gqa_verify_visit(gqa, swa, B, ex, geom);
                        const bool d = gqa_decode_visit(gqa, swa, B, ex, geom);
                        CHECK(!(v && d));                                           // one row -> decode kernel, 2..16 rows -> verify kernel
                        CHECK(v == (gqa && !swa && !ex && geom && B >= 2 && B <= 16));
                    }
    CHECK(gqa_verify_visit(true, false, 2, false, true));
    CHECK(gqa_verify_visit(true, false, 16, false, true));
    CHECK(!gqa_verify_visit(true, false, 17, false, true));
    CHECK(!gqa_verify_visit(true, false, 1, false, true));
}

void test_resolve() {
    // all off: nothing changes, bit exact, no lines except the summary line
    {
        Switches s; const Resolved r = resolve(s);
        CHECK(r.fuse == 0 && r.bit_exact && r.lines.size() == 1);
    }
    // every DEC_FUSE value alone: unchanged and bit exact
    for (unsigned f = 0; f <= p1::kFuseAll; ++f) {
        Switches s; s.fuse = f; const Resolved r = resolve(s);
        CHECK(r.fuse == f && r.bit_exact);
    }
    // GQA_SHARED never clears a bit (bit 4 is excluded per visit, not globally); the rule line is there when bit 4 is on
    for (unsigned f = 0; f <= p1::kFuseAll; ++f) {
        Switches s; s.fuse = f; s.gqa = true; const Resolved r = resolve(s);
        CHECK(r.fuse == f && !r.bit_exact);
        CHECK(has(r, "bit 4 is not used there") == ((f & p1::kFuseAttn) != 0));
    }
    // every lossy / reordering switch flips bit_exact; ROUTE_TRACE, DF2_KV_COST and DEC_FUSE do not
    { Switches s; s.ecap = 2; CHECK(!resolve(s).bit_exact); }
    { Switches s; s.ecap = 0; CHECK(!resolve(s).bit_exact); }
    { Switches s; s.dec_splits = 8; CHECK(!resolve(s).bit_exact); }
    { Switches s; s.trace = true; s.kv_cost = 0.5; s.fuse = 63; CHECK(resolve(s).bit_exact); }
    // rule lines
    { Switches s; s.gqa = true; s.dec_splits = 16; CHECK(has(resolve(s), "wins over STRATA_INK_DEC_SPLITS")); }
    { Switches s; s.fuse = 4; s.dec_splits = 16; CHECK(has(resolve(s), "DEC_SPLITS>4 wins over STRATA_INK_DEC_FUSE bit 4")); }
    { Switches s; s.trace = true; s.fuse = 8; CHECK(has(resolve(s), "after the fused router")); }
    { Switches s; s.trace = true; s.fuse = 1; CHECK(!has(resolve(s), "after the fused router")); }
    { Switches s; s.ecap = 1; s.fuse = 31; CHECK(has(resolve(s), "no overlap")); }
    // idempotent: resolving the resolved set changes nothing
    for (unsigned f = 0; f <= p1::kFuseAll; ++f)
        {
            Switches s; s.fuse = f; const Resolved r = resolve(s);
            Switches s2 = s; s2.fuse = r.fuse; CHECK(resolve(s2).fuse == r.fuse);
        }
    // the best-guess arm of spec 1204 (fuse 63 + GQA): bit 2, 4 stay, exact flag false
    { Switches s; s.fuse = 63; s.gqa = true; const Resolved r = resolve(s); CHECK(r.fuse == 63 && !r.bit_exact); }
}

// ink-fast: STRATA_INK_FAST_<NAME> sub-switches and the STRATA_INK_GFX11_FAST bundle on the combination lines
void test_fast() {
    // nothing on: no fast line, exact stays yes
    { Switches s; const Resolved r = resolve(s); CHECK(r.bit_exact && !has(r, "STRATA_INK_FAST_")); }
    // every switch alone: its own line with its class; only FLUSH keeps the result exact
    for (int i = 0; i < 5; ++i) {
        Switches s; s.fast = p1::kFastBitOf[i];
        const Resolved r = resolve(s);
        const std::string tag = std::string("STRATA_INK_FAST_") + p1::kFastNameOf[i] + " = " + p1::fast_class_name(p1::kFastClassOf[i]);
        CHECK(has(r, tag.c_str()));
        CHECK(r.bit_exact == (p1::kFastBitOf[i] == p1::kFastFlush));
        CHECK(!has(r, "is the five STRATA_INK_FAST_* bits together"));          // only the bundle says this
        int n_fast = 0; for (const auto& l : r.lines) if (l.find("combination: STRATA_INK_FAST_") != std::string::npos) ++n_fast;
        CHECK(n_fast == 1);
        CHECK(r.lines.back().find("combination: bit-exact against the stock build = ") == 0);   // the engine line the box scripts grep, still last
        CHECK(r.lines.back().find(r.bit_exact ? "= yes" : "= NO") != std::string::npos);
    }
    // the bundle: five lines (one per bit), the rule line that it refuses GQA / ECAP, not exact
    {
        Switches s; s.fast = p1::kFastAll; s.fast_bundle = true;
        const Resolved r = resolve(s);
        int n_fast = 0; for (const auto& l : r.lines) if (l.find("combination: STRATA_INK_FAST_") != std::string::npos) ++n_fast;
        CHECK(n_fast == 5);
        CHECK(has(r, "is the five STRATA_INK_FAST_* bits together (31)"));
        CHECK(has(r, "GQA_SHARED and STRATA_INK_VERIFY_ECAP are refused"));
        CHECK(!r.bit_exact);
        // the same five bits written one by one: the same five lines and the same exactness, without the bundle rule line
        Switches t; t.fast = p1::kFastAll;
        const Resolved q = resolve(t);
        int n2 = 0; for (const auto& l : q.lines) if (l.find("combination: STRATA_INK_FAST_") != std::string::npos) ++n2;
        CHECK(n2 == 5 && !q.bit_exact && !has(q, "is the five STRATA_INK_FAST_* bits together"));
        for (int i = 0; i < 5; ++i) {
            const std::string tag = std::string("combination: STRATA_INK_FAST_") + p1::kFastNameOf[i];
            bool a = false, b = false;
            for (const auto& l : r.lines) if (l.find(tag) == 0) a = true;
            for (const auto& l : q.lines) if (l.find(tag) == 0) b = true;
            CHECK(a && b);
        }
    }
    // the fast bits never change the fuse set and never clear a DEC_FUSE bit
    for (unsigned f = 0; f <= p1::kFuseAll; ++f)
        for (unsigned fb = 0; fb <= p1::kFastAll; ++fb) {
            Switches s; s.fuse = f; s.fast = fb; CHECK(resolve(s).fuse == f);
        }
    // exact DEC_FUSE + FLUSH stays exact; any other fast bit makes the result inexact; GQA etc. are independent of the fast bits
    { Switches s; s.fuse = 31; s.fast = p1::kFastFlush; CHECK(resolve(s).bit_exact); }
    { Switches s; s.fuse = 31; s.fast = p1::kFastFlush | p1::kFastChunk; CHECK(!resolve(s).bit_exact); }
    { Switches s; s.gqa = true; s.fast = p1::kFastLoopCtrl; const Resolved r = resolve(s); CHECK(!r.bit_exact && has(r, "STRATA_INK_FAST_LOOPCTRL")); }
    // rule lines for the overlaps
    { Switches s; s.fast = p1::kFastAttnSwa; s.dec_splits = 16; CHECK(has(resolve(s), "acts on prefill batches of >= 64 rows only")); }
    { Switches s; s.fast = p1::kFastLoopCtrl; s.fuse = 8; CHECK(has(resolve(s), "both can be on")); }
    { Switches s; s.fast = p1::kFastLoopCtrl; CHECK(!has(resolve(s), "both can be on")); }
    // every bit has a description
    for (int i = 0; i < 5; ++i) CHECK(std::string(fast_bit_what(p1::kFastBitOf[i])).size() > 20);
    CHECK(std::string(fast_bit_what(3u)).empty());
}
}  // namespace

int main() {
    CHECK(p1::kFuseAll == 63u);
    test_decode_paths();
    test_verify_predicate();
    test_resolve();
    test_fast();
    if (failed != 0) { std::fprintf(stderr, "ink_hip_combo_test: %d failure(s)\n", failed); return 1; }
    std::printf("ink_hip_combo_test ok\n");
    return 0;
}
