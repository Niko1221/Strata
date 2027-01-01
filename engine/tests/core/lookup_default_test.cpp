// (asserts stay on in a Release build: the test is its own check)
#undef NDEBUG
#include "strata/core/lookup_default.hpp"
#include "strata/kernels/kv_stream.hpp"
#include <cassert>
#include <iostream>

using strata::core::LookupDefaultIn;
using strata::core::default_lookup_max_t;

int main() {
    LookupDefaultIn cuda;   // the 8-row CUDA serve on one card, the case the owner decided
    cuda.narrow_window = cuda.serve = cuda.suffix_draft = cuda.spec_at_least_2 = true;
    assert(default_lookup_max_t(cuda) == 12);

    LookupDefaultIn metal = cuda;   // Metal also has 8-row windows, but no 12-row window: the option stays off
    metal.metal_build = true;
    assert(default_lookup_max_t(metal) == 0);

    LookupDefaultIn wide = cuda;    // A4: wide (16/64/128-row) builds also get 12-row lookup by default
    wide.narrow_window = false;
    assert(default_lookup_max_t(wide) == 12);

    LookupDefaultIn excluded = wide;   // RX 7000 / Strix Halo excluded
    excluded.exclude_wide_lookup = true;
    assert(default_lookup_max_t(excluded) == 0);

    // every other condition turns it off on its own
    bool LookupDefaultIn::*off_when_true[] = {&LookupDefaultIn::env_off, &LookupDefaultIn::exclude_wide_lookup,
                                              &LookupDefaultIn::multi_gpu, &LookupDefaultIn::layer_split,
                                              &LookupDefaultIn::batch, &LookupDefaultIn::dflash2, &LookupDefaultIn::lookup_chain};
    for (auto m : off_when_true) {
        LookupDefaultIn x = cuda;
        x.*m = true;
        assert(default_lookup_max_t(x) == 0);
    }
    bool LookupDefaultIn::*off_when_false[] = {&LookupDefaultIn::serve, &LookupDefaultIn::suffix_draft,
                                               &LookupDefaultIn::spec_at_least_2};
    for (auto m : off_when_false) {
        LookupDefaultIn x = cuda;
        x.*m = false;
        assert(default_lookup_max_t(x) == 0);
    }
    // TP2 is active even when the layer split is empty. Both the default and
    // an explicit wide lookup must fit in the one group recorded by TP2.
    using strata::core::tp2_lookup_cap;
    assert(tp2_lookup_cap(true, default_lookup_max_t(cuda), 8) == 8);
    assert(tp2_lookup_cap(true, 9, 8) == 8);
    assert(tp2_lookup_cap(true, 8, 8) == 8);
    assert(tp2_lookup_cap(true, 0, 8) == 0);
    assert(tp2_lookup_cap(true, 12, 16) == 12);
    assert(tp2_lookup_cap(false, 12, 8) == 12);

    // DFlash2's rows bound a given --lookup-max-t; every other drafter keeps what was asked for
    assert(strata::core::dflash2_lookup_cap(true, 12, 8) == 8);
    assert(strata::core::dflash2_lookup_cap(true, 16, 8) == 8);
    assert(strata::core::dflash2_lookup_cap(true, 8, 8) == 8);
    assert(strata::core::dflash2_lookup_cap(true, 0, 8) == 0);
    assert(strata::core::dflash2_lookup_cap(false, 12, 8) == 12);

    // A3: streamed KV verify chunk sizing fits resident cell budget without overflow
    assert(strata::kernels::kv_stream_max_rows_per_chunk(1024, 2056, 4) == 1);   // 4096 cells
    assert(strata::kernels::kv_stream_max_rows_per_chunk(2048, 2056, 4) == 3);   // 8192 cells
    assert(strata::kernels::kv_stream_max_rows_per_chunk(4096, 2056, 4) == 7);   // 16384 cells
    assert(strata::kernels::kv_stream_max_rows_per_chunk(8192, 2056, 4) == 15);  // 32768 cells
    assert(strata::kernels::kv_stream_max_rows_per_chunk(16384, 2056, 4) == 31); // 65536 cells
#ifdef STRATA_Q4_LITE
    // E9: wide lossless suffix-copy verify up to 24-32 tokens on wide builds, clamping to 12 when experts spill
    {
        LookupDefaultIn w16 = wide; w16.max_verify_long_t = 16;
        assert(default_lookup_max_t(w16) == 16);
        LookupDefaultIn w24 = wide; w24.max_verify_long_t = 24;
        assert(default_lookup_max_t(w24) == 24);
        LookupDefaultIn w32 = wide; w32.max_verify_long_t = 64;
        assert(default_lookup_max_t(w32) == 32);
        w32.experts_spilling = true;
        assert(default_lookup_max_t(w32) == 12);
    }
#endif
    std::cout << "lookup_default_test: ok\n";
    return 0;
}
