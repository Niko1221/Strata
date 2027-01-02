// CPU-only tests for the streaming restore's abort-to-watermark primitives (spec
// 2026-12-18-session-streaming-design.md §2): the mark (capture at the switch's own boundary
// before the first pool write; abort returns every carve's trust to the captured watermark), and
// the restore lifecycle the M3 watermark rides on (capture -> the layer writes dirty the carves ->
// an abort returns them -> a successful restore's M3 mark keeps the file's boundary eligible).
// No device: the mark is host bookkeeping on SessionState.  The link set is session_restore_mark.cpp
// (the mark, device-free by charter, its own TU so the staging test stays free of the shared-KV
// pool's link dependencies) + shared_kv_pool.cpp (the abort's shared_kv_truncate); the
// arena's CUDA entry points are stubbed below — with a null binding they are never reached, and a
// stub says so loudly if the day ever comes that one is.
#include "strata/core/session.hpp"
#include "strata/core/session_stream.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

using namespace strata::core;

// ---- the link stubs (see the header comment): shared_kv_pool.o's CUDA entry points -------------
// (0248 view ruling, WATERMARK family: in the device flavors this test links strata_engine, which supplies
// every entry point for real and injects the hip_compat shim - local stubs would collide with that shim, so
// they exist only for a CPU registration, where the link set has no engine library.  Never reached either way.)
namespace {
[[noreturn]] void stub_hit(const char* what) {
    std::fprintf(stderr, "FATAL: the CPU abort test reached a CUDA entry point (%s)\n", what);
    std::abort();
}
}  // namespace
#if !defined(STRATA_USE_HIP) && !defined(STRATA_USE_CUDA)
extern "C" {
cudaError_t cudaGetDevice(int* d) { stub_hit("cudaGetDevice"); }
cudaError_t cudaSetDevice(int) { stub_hit("cudaSetDevice"); }
cudaError_t cudaFree(void*) { stub_hit("cudaFree"); }
cudaError_t cudaFreeHost(void*) { stub_hit("cudaFreeHost"); }
const char* cudaGetErrorString(cudaError_t) { stub_hit("cudaGetErrorString"); }
cudaError_t cudaGetLastError() { stub_hit("cudaGetLastError"); }
cudaError_t cudaHostAlloc(void**, size_t, unsigned) { stub_hit("cudaHostAlloc"); }
cudaError_t cudaMalloc(void**, size_t) { stub_hit("cudaMalloc"); }
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { stub_hit("cudaMemcpy"); }
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) {
    stub_hit("cudaMemcpyAsync");
}
cudaError_t cudaMemset(void*, int, size_t) { stub_hit("cudaMemset"); }
}
#endif

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

const int64_t kClean = std::numeric_limits<int64_t>::max();

// ---- the mark: capture at the switch's boundary, abort returns the trust to it ----------------
void mark_tests() {
    SessionState a{}, b{};
    a.kv_first_dirty = kClean;
    b.kv_first_dirty = kClean;
    const std::vector<SessionState*> sessions{&a, &b};

    // capture at the switch's own boundary: both carves clean, no binding to truncate
    const SessionRestoreMark m = session_restore_mark_capture(sessions);
    check(m.kv_first_dirty.size() == 2, "mark: one snapshot per carve");
    check(m.kv_first_dirty[0] == kClean && m.kv_first_dirty[1] == kClean,
          "mark: the fresh state snapshots clean");
    check(!m.has_shared_kv, "mark: no binding, nothing to truncate");

    // the partial restore: layer writes bump the watermark (M9), a failed transfer drops it to 0
    a.mark_kv_dirty(1000);
    b.mark_kv_dirty(0);
    check(!a.kv_append_ok(64, 1024) && !b.kv_append_ok(64, 1024),
          "the partial restore dirties both carves");

    // abort: the trust returns to the captured boundary — append eligibility as before the restore
    std::string err;
    check(session_restore_mark_abort(m, sessions, err), "abort: the mark restores");
    check(a.kv_first_dirty == kClean && b.kv_first_dirty == kClean,
          "abort: both carves return to the captured watermark");
    check(a.kv_append_ok(64, (int64_t) 1 << 20) && b.kv_append_ok(64, 1024),
          "abort: append eligibility is the pre-restore eligibility");
    check(err.empty(), "abort: no error on the clean path");

    // the mark carries dirty boundaries: abort restores THOSE, each carve its own
    a.kv_first_dirty = 500;
    b.kv_first_dirty = 300;
    const SessionRestoreMark m2 = session_restore_mark_capture(sessions);
    a.mark_kv_dirty(0);
    b.mark_kv_dirty(0);
    check(session_restore_mark_abort(m2, sessions, err), "abort: a dirty boundary restores");
    check(a.kv_first_dirty == 500 && b.kv_first_dirty == 300,
          "abort: each carve returns to its own captured value");

    // the FATAL class: the abort itself cannot run — a mark that does not describe the carves
    SessionRestoreMark short_mark = m2;
    short_mark.kv_first_dirty.pop_back();
    std::string err2;
    check(!session_restore_mark_abort(short_mark, sessions, err2),
          "abort: a mismatched mark refuses (the FATAL class)");
    check(!err2.empty(), "abort: the refusal says why");
    const std::vector<SessionState*> bad{&a, nullptr};
    check(!session_restore_mark_abort(m2, bad, err2), "abort: a null carve refuses");

    // the abort is idempotent: running it twice lands on the same boundary
    check(session_restore_mark_abort(m2, sessions, err) && session_restore_mark_abort(m2, sessions, err),
          "abort: idempotent");
}

// ---- the restore lifecycle: capture -> layer marks -> abort -> M3 ------------------------------
// The streaming handler's shape, watermark-wise: the mark is captured after the switch's own
// eviction and before the first pool write; every completed layer's conversation_kv_restore marks
// the carve up to `upto` (M9) and a failed transfer drops it to 0; an abort returns the carves to
// the mark (the pools' partial bytes stay untrusted by the watermark); a SUCCESSFUL restore ends
// with M3 — every carve trusted up to the restored whole cells, so the next save stays an append.
void lifecycle_tests() {
    SessionState s{};
    s.kv_first_dirty = kClean;
    const std::vector<SessionState*> sessions{&s};
    const int64_t page = 64, restored = 1000, whole = session_whole_cells(restored, page);

    const SessionRestoreMark m = session_restore_mark_capture(sessions);
    // the layer writes land: M9 marks each to upto; the failing one drops the carve to 0
    s.mark_kv_dirty(restored);
    check(!s.kv_append_ok(page, restored + 24), "the layer writes dirty below the next boundary");
    // an abort mid-stream: the trust returns, the conversation continues as a cold prefill
    std::string err;
    check(session_restore_mark_abort(m, sessions, err), "lifecycle: the abort restores");
    check(s.kv_first_dirty == kClean, "lifecycle: the carve returns to the switch's boundary");
    check(s.kv_append_ok(page, (int64_t) 1 << 20), "lifecycle: any boundary appends again");
    // the restore succeeds this time: M3 marks the whole-cell boundary of the restored count
    s.mark_kv_dirty(restored);
    s.mark_kv_dirty(whole);   // the handler's M3: the file's own rows, trusted to the whole cells
    check(s.kv_append_ok(page, restored), "lifecycle: M3 keeps the file's boundary append-eligible");
    check(!s.kv_append_ok(page, whole + page), "lifecycle: a write below the restored rows still refuses");
    check(s.kv_first_dirty == whole, "lifecycle: M3 lands on the whole cells");
}
}  // namespace

int main() {
    mark_tests();
    lifecycle_tests();
    std::printf("session_stream_abort_test: %d checks passed\n", checks);
    return 0;
}
