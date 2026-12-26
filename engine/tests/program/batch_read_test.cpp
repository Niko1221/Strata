// batch_read.hpp: the pieces of a --batch prompt read, where the concurrent read runs (synthetic: no model, no GPU).
#include "strata/program/batch_read.hpp"
#include "strata/program/prefill_plan.hpp"

#include <cstdio>
#include <cstring>
#include <iterator>

using strata::program::batch_read_piece;
using strata::program::busy_piece_cap;
using strata::program::BusyReadPiece;
using strata::program::concurrent_read_off;
using strata::program::ConcurrentReadSetup;
using strata::program::piped_decode_budget_ms;
using strata::program::piped_read_lead_in;
using strata::program::piped_read_piece;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // no --batch, or the pipelined groups: one run
    CHECK(batch_read_piece(false, false, false, false, 2048, 8) == 0);
    CHECK(batch_read_piece(true, true, true, false, 2048, 8) == 0);
    // one GPU: a chunk per piece, whether or not a slot decodes (the yield point is the chunk boundary)
    CHECK(batch_read_piece(true, false, false, false, 2048, 8) == 2048);
    CHECK(batch_read_piece(true, false, false, true, 2048, 8) == 2048);
    // layer split with slots decoding: a chunk per piece as before
    CHECK(batch_read_piece(true, false, true, true, 2048, 8) == 2048);
    // layer split, nobody decoding: pieces of 8 chunks - the BYIELD of a shorter request can be taken (it was one run)
    CHECK(batch_read_piece(true, false, true, false, 2048, 8) == 8 * 2048);
    CHECK(batch_read_piece(true, false, true, false, 1024, 4) == 4096);
    // STRATA_BATCH_YIELD_CHUNKS=0 keeps the old single run
    CHECK(batch_read_piece(true, false, true, false, 2048, 0) == 0);
    // a degenerate chunk never gives a zero piece
    CHECK(batch_read_piece(true, false, false, false, 0, 8) == 1);
    // a piece is always a multiple of the chunk
    for (int64_t c : {256, 1000, 2048, 4096})
        for (int64_t k : {1, 3, 8, 16}) CHECK(batch_read_piece(true, false, true, false, c, k) % c == 0);
    // concurrent_read_off (STRATA_PIPED_CONCURRENT): runs with nothing set; each setting alone keeps it off, named
    CHECK(concurrent_read_off({}) == nullptr);
    bool ConcurrentReadSetup::*const each[] = {
        &ConcurrentReadSetup::prefill_help, &ConcurrentReadSetup::split_mtp_batch, &ConcurrentReadSetup::fs_slots,
        &ConcurrentReadSetup::pcie_dma,     &ConcurrentReadSetup::helper_caches,   &ConcurrentReadSetup::staged_source,
        &ConcurrentReadSetup::other_source};
    const char* named[std::size(each)] = {};
    auto same = [](const char* a, const char* b) { return a != nullptr && b != nullptr && std::strcmp(a, b) == 0; };
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        s.*each[i] = true;
        named[i] = concurrent_read_off(s);
        CHECK(named[i] != nullptr);
        for (size_t j = 0; j < i; ++j) CHECK(!same(named[i], named[j]));   // a reason of its own
    }
    CHECK(same(named[0], "STRATA_PREFILL_HELP"));
    CHECK(same(named[3], "--pcie-mode dma"));
    // with several, the first in the struct's order is named
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        for (size_t j = i; j < std::size(each); ++j) s.*each[j] = true;
        CHECK(same(concurrent_read_off(s), named[i]));
    }
    // piped_read_piece (#1906): off -> one run; whole chunks, at least one, at most 32
    CHECK(piped_read_piece(0, 8192) == 0);
    CHECK(piped_read_piece(-5, 8192) == 0);
    CHECK(piped_read_piece(32768, 8192) == 32768);
    CHECK(piped_read_piece(20000, 8192) == 16384);      // rounded down to whole chunks
    CHECK(piped_read_piece(4096, 8192) == 8192);        // never below one chunk
    CHECK(piped_read_piece(1 << 30, 8192) == 32 * 8192);
    CHECK(piped_read_piece(5000, 0) == 32);             // chunk 0 guarded as 1 (and the cap applies)
    for (int64_t c : {1024, 2048, 6144, 8192})
        for (int64_t p : {1, 1000, 9000, 50000, 300000}) CHECK(piped_read_piece(p, c) % c == 0);   // the header's rule
    // piped_decode_budget_ms: share x piece, capped, floored; negatives are 0
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 400.0, 0.0) == 400.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.35, 3000.0, 0.0) == 700.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.0, 400.0, 150.0) == 150.0);
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 0.0, 0.0) == 4000.0);   // no cap
    CHECK(piped_decode_budget_ms(-5.0, -1.0, 400.0, -3.0) == 0.0);
    // piped_read_lead_in: on, beside decoding slots, within 1000 ms + the budget of the previous piecewise read's end
    CHECK(piped_read_lead_in(true, true, 0.0, 400.0));
    CHECK(piped_read_lead_in(true, true, 1400.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, 1401.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, -1.0, 400.0));
    CHECK(!piped_read_lead_in(false, true, 0.0, 400.0));
    CHECK(!piped_read_lead_in(true, false, 0.0, 400.0));
    // busy_piece_cap (STRATA_BATCH_ITL_TARGET_MS): off -> the chunk; target x rate, floored, aligned, at most the chunk
    CHECK(busy_piece_cap(16384, 0.0, 18000.0, 512, 256) == 16384);    // no target: unchanged
    CHECK(busy_piece_cap(16384, 100.0, 0.0, 512, 256) == 16384);      // no rate: unchanged
    CHECK(busy_piece_cap(16384, 100.0, 18000.0, 512, 256) == 1792);   // 1800 rounded down to 256
    CHECK(busy_piece_cap(8192, 100.0, 18000.0, 512, 256) == 1792);
    CHECK(busy_piece_cap(16384, 10.0, 18000.0, 512, 256) == 512);     // the floor
    CHECK(busy_piece_cap(16384, 10.0, 18000.0, 4096, 256) == 4096);   // a stream floor above 512
    CHECK(busy_piece_cap(2048, 10.0, 18000.0, 4096, 256) == 2048);    // never above the chunk, even past the floor
    CHECK(busy_piece_cap(16384, 5000.0, 18000.0, 512, 256) == 16384); // a long target: the chunk
    CHECK(busy_piece_cap(0, 100.0, 18000.0, 512, 256) == 1);          // a degenerate chunk stays 1
    CHECK(busy_piece_cap(16384, -1.0, 18000.0, 512, 256) == 16384);
    for (double t : {20.0, 50.0, 100.0, 250.0})
        for (int64_t c : {4096, 8192, 16384}) {
            const int64_t x = busy_piece_cap(c, t, 18000.0, 512, 256);
            CHECK(x >= 512 && x <= c && (x == c || x % 256 == 0));
        }
    {
        auto cap = [](int64_t c) { return busy_piece_cap(c, 100.0, 10240.0, 512, 256); };
        int loans = 0;
        auto relend = [&](int64_t remaining) {
            ++loans;
            CHECK(remaining == 9216);
            return strata::program::prefill_plan::balanced_chunk(remaining, 6144, 3072);
        };
        BusyReadPiece read{cap(6144), true};
        int64_t q = 137;
        const int64_t end = q + 2 * 1024 + 9216;
        for (int writers : {2, 1, 0, 0, 0}) {
            const int64_t pc = read.next(writers > 0, end - q, cap, relend);
            CHECK(pc == (writers ? 1024 : 3072));
            CHECK(loans == (writers ? 0 : 1));
            q += pc;
        }
        CHECK(q == end);
        CHECK(read.next(true, 4096, cap, relend) == 1024);
        CHECK(read.next(false, 4096, cap, relend) == 3072);
        BusyReadPiece short_tail{1024, true}, uncapped{2048, false};
        CHECK(short_tail.next(false, 1024, cap, relend) == 1024);
        CHECK(uncapped.next(false, 4096, cap, relend) == 2048);
        CHECK(loans == 1);
        BusyReadPiece failed{1024, true};
        CHECK(failed.next(false, 4096, cap, [](int64_t n) {
            return strata::program::prefill_plan::balanced_chunk(n, 0, 0);
        }) == 0);
    }
    if (fails == 0) std::printf("batch_read_test: ok\n");
    return fails == 0 ? 0 : 1;
}
