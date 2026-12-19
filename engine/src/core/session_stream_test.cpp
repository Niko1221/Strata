// CPU-only tests for the session streaming staging (include/strata/core/session_stream.hpp).
// Built with -DSTRATA_BUILD_CONVERSATION_TESTS=ON; no CUDA, no model — the allocator and the
// join hooks are injected and a fake OS counts the calls (the segment-pool test's pattern).
#include "strata/core/session_stream.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

// the fake OS: aligned allocation, every call counted; fail_at makes the Nth alloc fail
int alloc_calls = 0, dealloc_calls = 0, park_joins = 0, ckpt_joins = 0, fail_at = -1;

bool fake_alloc(void** p, uint64_t n) {
    ++alloc_calls;
    if (fail_at == alloc_calls) return false;
    *p = std::aligned_alloc(4096, (n + 4095) / 4096 * 4096);
    return *p != nullptr;
}
void fake_dealloc(void* p) { ++dealloc_calls; std::free(p); }
void fake_join_park() { ++park_joins; }
void fake_join_ckpt() { ++ckpt_joins; }
const SessionStreamHooks HOOKS{fake_alloc, fake_dealloc, fake_join_park, fake_join_ckpt};
} // namespace

int main() {
    // ---- the knob (STRATA_SESSION_STREAM) --------------------------------------------
    set_env("STRATA_SESSION_STREAM", nullptr);
    check(session_stream_config_from_env().enabled, "unset: streaming on (the default)");
    set_env("STRATA_SESSION_STREAM", "");
    check(session_stream_config_from_env().enabled, "empty: streaming on (the default)");
    set_env("STRATA_SESSION_STREAM", "0");
    check(!session_stream_config_from_env().enabled, "\"0\" disables (the escape hatch)");
    set_env("STRATA_SESSION_STREAM", "off");
    check(!session_stream_config_from_env().enabled, "\"off\" disables");
    set_env("STRATA_SESSION_STREAM", "OFF");
    check(!session_stream_config_from_env().enabled, "\"OFF\" disables (case-insensitive)");
    set_env("STRATA_SESSION_STREAM", "1");
    check(session_stream_config_from_env().enabled, "\"1\" keeps it on");
    set_env("STRATA_SESSION_STREAM", "on");
    check(session_stream_config_from_env().enabled, "\"on\" keeps it on");
    set_env("STRATA_SESSION_STREAM", "maybe");
    check(session_stream_config_from_env().enabled, "an unparseable value keeps the default (on)");
    set_env("STRATA_SESSION_STREAM", nullptr);
    const SessionStreamConfig cfg = session_stream_config_from_env();
    check(cfg.piece_bytes == (16ull << 20) && cfg.pieces == 2, "the ring is 2 x 16 MiB by default");

    // ---- allocate / geometry ----------------------------------------------------------
    SessionStreamStaging st;
    std::string error;
    alloc_calls = dealloc_calls = 0;
    check(st.allocate(1ull << 20, 2, HOOKS, error), "allocate: two 1 MiB pieces");
    check(error.empty(), "allocate: no error on success");
    check(alloc_calls == 2, "allocate: one call per piece");
    check(st.buffer(0) != nullptr && st.buffer(1) != nullptr && st.buffer(0) != st.buffer(1),
          "the pieces are distinct");
    check(st.piece_bytes() == (1ull << 20) && st.pieces() == 2 && st.allocated(),
          "the geometry reports back");
    check(st.buffer(2) == nullptr && st.buffer(-1) == nullptr, "an out-of-range index hands nothing");

    // ---- ownership (the busy piece is never handed out) --------------------------------
    st.mark(0, true);
    check(st.busy(0) && !st.busy(1), "mark sets exactly that piece");
    check(st.buffer(0) == nullptr, "a marked piece is never handed out");
    st.mark(0, false);
    check(st.buffer(0) != nullptr, "unmarking hands it out again");

    // ---- join before staging ------------------------------------------------------------
    park_joins = ckpt_joins = 0;
    st.join_async();
    check(park_joins == 1 && ckpt_joins == 1, "join_async calls both hooks once");
    st.join_async();
    check(park_joins == 2 && ckpt_joins == 2, "joining again is safe (the joins no-op when idle)");

    // ---- a failed piece cleans up --------------------------------------------------------
    SessionStreamStaging st2;
    fail_at = 2;   // the second piece fails
    alloc_calls = dealloc_calls = 0;
    check(!st2.allocate(1ull << 20, 2, HOOKS, error), "a failed piece fails the allocation");
    check(!error.empty(), "the failure carries a reason");
    check(dealloc_calls == 1, "the piece already taken went back");
    check(!st2.allocated() && st2.pieces() == 0, "failed staging holds nothing");
    fail_at = -1;
    check(st2.allocate(4096, 1, HOOKS, error), "staging re-allocates after a failure");
    check(st2.pieces() == 1 && st2.buffer(0) != nullptr, "one piece works");

    // ---- bad geometry and a missing allocator -------------------------------------------
    SessionStreamStaging st_bad;
    check(!st_bad.allocate(0, 2, HOOKS, error), "a zero piece size is refused");
    check(!st_bad.allocate(1 << 20, 3, HOOKS, error), "three pieces are refused (the ring is two)");
    const SessionStreamHooks NOALLOC{nullptr, nullptr, nullptr, nullptr};
    check(!st_bad.allocate(1 << 20, 2, NOALLOC, error), "staging without an allocator is refused");

    // ---- release --------------------------------------------------------------------------
    SessionStreamStaging st3;
    check(st3.allocate(1ull << 20, 2, HOOKS, error), "staging for release");
    dealloc_calls = 0;
    st3.release();
    check(dealloc_calls == 2 && !st3.allocated(), "release frees every piece");
    check(st3.buffer(0) == nullptr && st3.pieces() == 0, "released buffers hand nothing");

    // ---- the default ring is really 2 x 16 MiB (the keeper window's permanent line item) --
    SessionStreamStaging big;
    alloc_calls = 0;
    check(big.allocate(cfg.piece_bytes, cfg.pieces, HOOKS, error), "the default ring allocates");
    check(big.piece_bytes() == (16ull << 20) && big.pieces() == 2 && big.allocated(), "2 x 16 MiB");
    big.release();

    std::printf("session_stream_test: %d checks passed\n", checks);
    return 0;
}