// tests/core/native_mtp_tail_test.cpp - which blocks are an in-file MTP tail that native dense must skip (ModelGeometry::in_mtp_tail).
// GPU-free by construction: a pure predicate over the compiled shape.  A build with q4_lite's tail (n_layers = 40, n_mtp_layers = 1) serves the
// trunk blk.0..39 as native dense but leaves blk.40 to NativeHead (--native-head/--mtp), so reading a 41-block file never looks blk.40 up in the
// canonical table; every build without a compiled tail (n_mtp_layers == 0) serves all its blocks unchanged.
#include "strata/core/geometry.hpp"

#include <cstdio>
#include <string>

using strata::core::ModelGeometry;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

ModelGeometry q4_lite() { ModelGeometry g; g.n_layers = 40; g.n_mtp_layers = 1; return g; }   // the published full-41 file's compiled shape
ModelGeometry trunk_only() { ModelGeometry g; g.n_layers = 48; g.n_mtp_layers = 0; return g; }  // a no-tail build (Flash-Next / split packs)
}  // namespace

int main() {
    const ModelGeometry q4 = q4_lite();
    std::printf("1. an in-file MTP tail (q4_lite: n_layers = 40, n_mtp_layers = 1): only blk.40 is the drafter's\n");
    check(!q4.in_mtp_tail(0) && !q4.in_mtp_tail(39), "trunk blocks 0..39 are served as native dense (not tail)");
    check(q4.in_mtp_tail(40), "blk.40 is the in-file MTP block: skipped by native dense, left to NativeHead");
    check(!q4.in_mtp_tail(41), "a layer past the single-tail range is not a real q4_lite block (not tail)");
    check(q4.n_layers + q4.n_mtp_layers == 41, "the compiled shape describes exactly the published file's 40 trunk + 1 MTP blocks");

    std::printf("2. an edge: the whole model is one tail block\n");
    { ModelGeometry g; g.n_layers = 0; g.n_mtp_layers = 3; check(g.in_mtp_tail(0) && g.in_mtp_tail(1) && !g.in_mtp_tail(3), "every block below n_layers + n_mtp is tail, the first past it is not"); }

    std::printf("3. no compiled tail (n_mtp_layers == 0): every block served as native dense\n");
    const ModelGeometry t = trunk_only();
    check(!t.in_mtp_tail(0) && !t.in_mtp_tail(47) && !t.in_mtp_tail(99), "no-tail build never treats a layer as tail (backward compatible)");

    std::printf(g_fail ? "native_mtp_tail_test: %d FAILED\n" : "native_mtp_tail_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
