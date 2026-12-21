// tests/program/dynamic_prefill_chunk_test.cpp - rules for STRATA_DYNAMIC_PREFILL_CHUNK (dynamic_prefill_chunk.hpp).
#include "../../src/program/dynamic_prefill_chunk.hpp"

#include <cstdio>

namespace dpc = strata::program::dynamic_prefill_chunk;

static int fails = 0;
#define CHECK(x)                                                              \
    do {                                                                      \
        if (!(x)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);          \
            ++fails;                                                          \
        }                                                                     \
    } while (0)

int main() {
    // Default off: only exact "1" enables.
    CHECK(!dpc::parse_enabled(nullptr));
    CHECK(!dpc::parse_enabled(""));
    CHECK(!dpc::parse_enabled("0"));
    CHECK(!dpc::parse_enabled("2"));
    CHECK(!dpc::parse_enabled("10"));
    CHECK(!dpc::parse_enabled("true"));
    CHECK(dpc::parse_enabled("1"));

    // Idle decode (dec_active=false) -> 0 (uses upgraded 4096 scratch naturally).
    CHECK(dpc::resolve_chunk(true, 2048, 4096, false, false, 8192) == 0);
    // Active decode without layer-major eligibility -> steps back to base_chunk (2048).
    CHECK(dpc::resolve_chunk(true, 2048, 4096, true, false, 8192) == 2048);
    // Layer-major eligible -> always 0 so force_chunk_ never disables run_layer_major().
    CHECK(dpc::resolve_chunk(true, 2048, 4096, true, true, 16384) == 0);
    CHECK(dpc::resolve_chunk(true, 2048, 4096, false, true, 16384) == 0);
    // Guard rails: disabled, non-upgraded, zero/negative chunk or prompt length -> 0.
    CHECK(dpc::resolve_chunk(false, 2048, 4096, true, false, 8192) == 0);
    CHECK(dpc::resolve_chunk(true, 2048, 2048, true, false, 8192) == 0);
    CHECK(dpc::resolve_chunk(true, 4096, 4096, true, false, 8192) == 0);
    CHECK(dpc::resolve_chunk(true, 0, 4096, true, false, 8192) == 0);
    CHECK(dpc::resolve_chunk(true, 2048, 4096, true, false, 0) == 0);
    CHECK(dpc::resolve_chunk(true, 2048, 4096, true, false, -1) == 0);

    if (fails) {
        std::printf("dynamic_prefill_chunk_test: %d failed\n", fails);
        return 1;
    }
    std::printf("dynamic_prefill_chunk_test: 17 checks passed\n");
    return 0;
}
