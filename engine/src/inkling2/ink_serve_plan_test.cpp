// engine/src/inkling2/ink_serve_plan_test.cpp - Unit test for pre-admission serve capacity & draft checks (#12366).
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_serve_plan.h"
#include <cstdio>

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (false)
}  // namespace

int main() {
    ink2::ServeCapabilities facts{"cuda-ls", 4, false, true, false, false, false};
    CHECK(ink2::resolve_serve_plan(facts, 4, false).decode_rows == 4);
    CHECK(!ink2::resolve_serve_plan(facts, 5, false));
    facts.slots = 2;
    CHECK(!ink2::resolve_serve_plan(facts, 4, false));
    facts.slots = 4;
    CHECK(!ink2::resolve_serve_plan(facts, 0, false));
    CHECK(!ink2::resolve_serve_plan(facts, 1, true));
    facts.dspark = true;
    CHECK(ink2::resolve_serve_plan(facts, 1, true));
    CHECK(!ink2::resolve_serve_plan(facts, 4, true));
    CHECK(ink2::resolve_serve_plan(facts, 4, false));
    facts.backend = "hip-ep2";
    facts.batched_dspark = true;
    CHECK(ink2::resolve_serve_plan(facts, 4, true));
    facts.backend = "unknown";
    CHECK(!ink2::resolve_serve_plan(facts, 1, false));
    if (failed) { std::fprintf(stderr, "ink_serve_plan_test: %d failed\n", failed); return 1; }
    std::printf("ink_serve_plan_test: ok\n");
    return 0;
}
