// src/core/expert_tap_test.cpp - the expert tap's file (strata/core/expert_tap.hpp): its layout, what one window publishes, the
// running counts, and what is ignored.  No GPU and no model: the ids a window would log are made up here.  Exit 0 = every check passed.
#include "strata/core/expert_tap.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#include <vector>

using namespace strata::core;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

// The file as a reader sees it: read through the file system, not through the writer's mapping.
static std::vector<uint8_t> slurp(const std::string& path) {
    std::vector<uint8_t> v;
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        uint8_t buf[4096];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) v.insert(v.end(), buf, buf + n);
        std::fclose(f);
    }
    return v;
}

int main() {
    const int NL = 3, NE = 16, TOPK = 2, ROWS = 4;   // small on purpose; the engine's are 40 x 256, top 8, 8 rows
    const char* tmp = std::getenv("TMPDIR");
    const std::string path = std::string(tmp != nullptr && tmp[0] != 0 ? tmp : "/tmp") + "/strata_expert_tap_test." + std::to_string((long) ::getpid());
    const size_t n_ids = (size_t) NL * ROWS * TOPK, ids_at = 64, cnt_at = 64 + 4 * n_ids;

    ExpertTap tap;
    check(!tap.on(), "a new tap is off");
    check(!tap.open("", NL, NE, TOPK, ROWS), "an empty path does not open");
    check(!tap.open((path + ".no-such-dir/x").c_str(), NL, NE, TOPK, ROWS) && !tap.on(), "a path that cannot be created leaves the tap off");
    check(!tap.open(path.c_str(), NL, 0, TOPK, ROWS), "a size of 0 does not open");
    check(!tap.open(path.c_str(), 1, NE, 1, 1), "an odd number of ids does not open (the counts would not be 8-aligned)");
    std::remove(path.c_str());
    check(tap.open(path.c_str(), NL, NE, TOPK, ROWS) && tap.on(), "the file opens");
    check(tap.bytes() == 64 + 4 * n_ids + 8 * (size_t) NL * NE && tap.bytes() == ExpertTap::file_bytes(NL, NE, TOPK, ROWS),
          "size: 64-byte header + int32 ids + uint64 counts");
    check(tap.n_ids() == n_ids, "one window's log is layers x max_rows x topk ids");

    auto head = [&](const std::vector<uint8_t>& f) { ExpertTapHead h{}; if (f.size() >= sizeof h) std::memcpy(&h, f.data(), sizeof h); return h; };
    auto id = [&](const std::vector<uint8_t>& f, int l, int r, int k) { int32_t v; std::memcpy(&v, f.data() + ids_at + 4 * ((size_t) (l * ROWS + r) * TOPK + k), 4); return v; };
    auto cnt = [&](const std::vector<uint8_t>& f, int l, int e) { uint64_t v; std::memcpy(&v, f.data() + cnt_at + 8 * ((size_t) l * NE + e), 8); return v; };

    {   // before any window
        const std::vector<uint8_t> f = slurp(path);
        const ExpertTapHead h = head(f);
        check(f.size() == tap.bytes(), "the file on disk has the mapped size");
        check(std::memcmp(h.magic, "STXTAP1\0", 8) == 0 && h.version == 1, "magic STXTAP1 and version 1");
        check(h.n_layers == NL && h.n_experts == NE && h.topk == TOPK && h.max_rows == ROWS, "the header carries the four sizes");
        check(h.seq == 2 && h.windows == 0 && h.rows == 0 && h.last_rows == 0 && h.last_pos == -1, "no window yet: seq 2 (a new file is laid out under seq 1), counters 0, last_pos -1");
        bool none = true, zero = true;
        for (int l = 0; l < NL; ++l) {
            for (int r = 0; r < ROWS; ++r) for (int k = 0; k < TOPK; ++k) none = none && id(f, l, r, k) == -1;
            for (int e = 0; e < NE; ++e) zero = zero && cnt(f, l, e) == 0;
        }
        check(none, "no window yet: every id is -1");
        check(zero, "no window yet: every count is 0");
    }

    // a window's log as the engine keeps it: layer l, row r, slot k -> expert (l + 2 r + k) % NE; stale 99s in the rows a window does not use
    std::vector<int32_t> log(n_ids, 99);
    auto fill = [&](int rows) {
        for (int l = 0; l < NL; ++l) for (int r = 0; r < rows; ++r) for (int k = 0; k < TOPK; ++k)
            log[(size_t) (l * ROWS + r) * TOPK + k] = (l + 2 * r + k) % NE;
    };

    fill(3);
    tap.publish(log.data(), 3, 1000);
    {
        const std::vector<uint8_t> f = slurp(path);
        const ExpertTapHead h = head(f);
        check(h.seq == 4 && h.windows == 1 && h.rows == 3 && h.last_rows == 3 && h.last_pos == 1000, "one 3-row window: seq 4 (even), windows 1, rows 3, last_pos 1000");
        bool same = true, cut = true;
        uint64_t total = 0;
        for (int l = 0; l < NL; ++l) {
            for (int r = 0; r < 3; ++r) for (int k = 0; k < TOPK; ++k) same = same && id(f, l, r, k) == (l + 2 * r + k) % NE;
            for (int k = 0; k < TOPK; ++k) cut = cut && id(f, l, 3, k) == -1;
            for (int e = 0; e < NE; ++e) total += cnt(f, l, e);
        }
        check(same, "the window's ids are published row by row, layer by layer");
        check(cut, "rows the window did not use are -1, not the stale ids of the log");
        check(total == (uint64_t) NL * 3 * TOPK, "counts: layers x rows x topk routed in all");
        check(cnt(f, 0, 0) == 1 && cnt(f, 0, 1) == 1 && cnt(f, 0, 2) == 1 && cnt(f, 0, 5) == 1 && cnt(f, 0, 6) == 0, "counts: layer 0 routed experts 0,1 2,3 4,5 once each");
        check(cnt(f, 2, 2) == 1 && cnt(f, 2, 7) == 1 && cnt(f, 2, 0) == 0, "counts: a layer counts under its own row of the table");
    }

    fill(1);
    tap.publish(log.data(), 1, 1003);
    {
        const std::vector<uint8_t> f = slurp(path);
        const ExpertTapHead h = head(f);
        check(h.seq == 6 && h.windows == 2 && h.rows == 4 && h.last_rows == 1 && h.last_pos == 1003, "a second, 1-row window: seq 6, windows 2, rows 4, last_pos 1003");
        check(id(f, 1, 0, 0) == 1 && id(f, 1, 0, 1) == 2 && id(f, 1, 1, 0) == -1 && id(f, 1, 2, 1) == -1, "last_ids holds the last window only");
        check(cnt(f, 0, 0) == 2 && cnt(f, 0, 1) == 2 && cnt(f, 0, 2) == 1, "counts run on across windows");
    }

    {   // ids outside [0, n_experts) are shown but not counted; windows of no rows or too many are ignored
        std::vector<int32_t> bad(n_ids, 0);
        bad[0] = -5; bad[1] = NE;
        tap.publish(bad.data(), 1, 1004);
        std::vector<uint8_t> f = slurp(path);
        check(id(f, 0, 0, 0) == -5 && id(f, 0, 0, 1) == NE, "an id out of range is published as it is");
        check(cnt(f, 0, 0) == 2 && head(f).windows == 3, "and is not counted (no write outside the table)");
        uint64_t total = 0;
        for (int l = 0; l < NL; ++l) for (int e = 0; e < NE; ++e) total += cnt(f, l, e);
        check(total == (uint64_t) NL * 4 * TOPK + (uint64_t) (NL - 1) * TOPK, "the other layers of that window are counted");
        tap.publish(bad.data(), 0, 1), tap.publish(bad.data(), ROWS + 1, 1), tap.publish(nullptr, 1, 1);
        f = slurp(path);
        check(head(f).windows == 3 && head(f).seq == 8 && head(f).last_pos == 1004, "a window of 0 rows, of more than max_rows, or with no log changes nothing");
    }

    tap.close();
    check(!tap.on(), "close turns the tap off");
    tap.publish(log.data(), 1, 1);   // must not touch the unmapped file
    check(head(slurp(path)).windows == 3, "publish after close writes nothing");
    check(tap.open(path.c_str(), NL, NE, TOPK, ROWS) && head(slurp(path)).windows == 0, "opening again starts a fresh file (the counts reset with the engine)");
    {   // a reader that kept the file across the restart: seq went on from 8 (odd 9 while laid out), nothing of the old run is left
        const std::vector<uint8_t> f = slurp(path);
        uint64_t total = 0;
        for (int l = 0; l < NL; ++l) for (int e = 0; e < NE; ++e) total += cnt(f, l, e);
        bool none = true;
        for (size_t i = 0; i < n_ids; ++i) { int32_t v; std::memcpy(&v, f.data() + ids_at + 4 * i, 4); none = none && v == -1; }
        check(head(f).seq == 10 && total == 0 && none && head(f).last_pos == -1, "opening an existing tap file continues its seq (8 -> 10) and clears ids and counts");
    }
    tap.close();
    check(tap.open(path.c_str(), NL + 1, NE, TOPK, ROWS) && slurp(path).size() == ExpertTap::file_bytes(NL + 1, NE, TOPK, ROWS) && head(slurp(path)).n_layers == NL + 1 && head(slurp(path)).seq == 12,
          "opening with other sizes resizes the file and carries the new sizes");
    {   // the file's blocks exist once it is open: a sparse file would fault at a store through the mapping on a full volume
        struct stat st{};
        check(::stat(path.c_str(), &st) == 0 && (uint64_t) st.st_blocks * 512 >= (uint64_t) st.st_size, "the file's blocks are allocated, not a hole");
    }
    tap.close();
    std::remove(path.c_str());

    std::printf(failures ? "expert_tap_test: %d FAILED\n" : "expert_tap_test: all passed\n", failures);
    return failures ? 1 : 0;
}
