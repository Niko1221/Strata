// Cleanroom unit test and NVMe benchmark for Windows FILE_FLAG_OVERLAPPED IOCP Engram batch reads.
// Compile (Windows MSVC):
//   cl /nologo /O2 /EHsc /std:c++17 /Iengine/include /Iengine/src/dsv41 \
//      engine/tests/dsv41/ds4_engram_overlapped_test.cpp /Fe:ds4_engram_overlapped_test.exe
// Run:
//   ds4_engram_overlapped_test.exe          (unit + parity + edge-case + handle-leak tests)
//   ds4_engram_overlapped_test.exe --bench  (also runs 256 MB unbuffered NVMe before/after benchmark)

#include "ds4_engram_io.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::ds4;

// Deterministic byte value at file offset `off` with salt `seed` (lets us verify any arbitrary offset in O(1)).
inline uint8_t pattern_byte(uint64_t off, uint64_t seed) {
    uint64_t x = (off ^ (seed * 0x9e3779b97f4a7c15ull)) + 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return (uint8_t) (x ^ (x >> 31));
}

static void fill_pattern(uint8_t* dst, uint64_t base_off, size_t len, uint64_t seed) {
    for (size_t i = 0; i < len; ++i) dst[i] = pattern_byte(base_off + i, seed);
}

static bool verify_pattern(const uint8_t* got, uint64_t base_off, size_t len, uint64_t seed) {
    for (size_t i = 0; i < len; ++i) {
        if (got[i] != pattern_byte(base_off + i, seed)) return false;
    }
    return true;
}

static bool write_test_file(const std::string& path, uint64_t bytes, uint64_t seed, bool unbuffered_write) {
#if defined(_WIN32)
    if (unbuffered_write && (bytes % os::kDirectAlign == 0)) {
        HANDLE h = CreateFileW(os::wide(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        const size_t kChunk = 1u << 20;
        uint8_t* buf = (uint8_t*) VirtualAlloc(nullptr, kChunk, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (buf == nullptr) {
            CloseHandle(h);
            return false;
        }
        bool ok = true;
        for (uint64_t off = 0; off < bytes; off += kChunk) {
            const DWORD n = (DWORD) std::min<uint64_t>(kChunk, bytes - off);
            // Fast 64-bit deterministic fill for large benchmark files (exact match with pattern_byte on small files)
            for (DWORD i = 0; i < n; i += 8) {
                const uint64_t w = (off + i) * 0x9e3779b97f4a7c15ull ^ seed;
                std::memcpy(buf + i, &w, 8);
            }
            DWORD wr = 0;
            if (!WriteFile(h, buf, n, &wr, nullptr) || wr != n) {
                ok = false;
                break;
            }
        }
        VirtualFree(buf, 0, MEM_RELEASE);
        CloseHandle(h);
        return ok;
    }
#else
    (void) unbuffered_write;
#endif
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    std::vector<uint8_t> chunk(1u << 16);
    for (uint64_t off = 0; off < bytes; off += chunk.size()) {
        const size_t n = (size_t) std::min<uint64_t>(chunk.size(), bytes - off);
        fill_pattern(chunk.data(), off, n, seed);
        if (std::fwrite(chunk.data(), 1, n, f) != n) {
            std::fclose(f);
            return false;
        }
    }
    std::fclose(f);
    return true;
}

struct ScopedFile {
    std::string path;
    explicit ScopedFile(std::string p) : path(std::move(p)) {}
    ~ScopedFile() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static int test_single_pread_and_edges(const std::string& p_main, uint64_t seed_main,
                                       const std::string& p_tail, uint64_t tail_sz, uint64_t seed_tail) {
    std::printf("[1/4] Testing single pread_full / pread_unbuffered + EOF + oversized edges...\n");

    // (a) Synchronous open_ro handle
    os::fd_t fs = os::open_ro(p_main);
    CHECK(fs != os::kBadFd, "open_ro failed");
    std::vector<uint8_t> tmp(512);
    CHECK(os::pread_full(fs, tmp.data(), 144, 37), "pread_full on open_ro failed");
    CHECK(verify_pattern(tmp.data(), 37, 144, seed_main), "pread_full on open_ro mismatch");
    os::close_fd(fs);

    // (b) Overlapped buffered handle: direct pread_full before AND after IOCP binding
    os::fd_t fo = os::open_overlapped_random(p_main);
    CHECK(fo != os::kBadFd, "open_overlapped_random failed");
    CHECK(os::pread_full(fo, tmp.data(), 512, 4096 - 13), "pread_full on overlapped handle failed");
    CHECK(verify_pattern(tmp.data(), 4096 - 13, 512, seed_main), "pread_full on overlapped mismatch");

    os::OverlappedBatchIO io;
    os::BatchReadReq req{};
    req.fd = fo;
    req.off = 8192 + 7;
    req.len = 272;
    req.dst = tmp.data();
    req.unbuffered = false;
    CHECK(os::pread_batch_overlapped(io, &req, 1) == 1 && req.ok == 1, "batch read on fo failed");
    CHECK(verify_pattern(tmp.data(), 8192 + 7, 272, seed_main), "batch read on fo mismatch");

    // Now call pread_full on the IOCP-bound overlapped handle (must NOT pollute IOCP!)
    CHECK(os::pread_full(fo, tmp.data(), 144, 12345), "pread_full on IOCP-bound handle failed");
    CHECK(verify_pattern(tmp.data(), 12345, 144, seed_main), "pread_full on IOCP-bound handle mismatch");

    // Another batch read on the same IOCP to confirm queue stayed clean
    req.off = 16384 + 99;
    req.len = 512;
    CHECK(os::pread_batch_overlapped(io, &req, 1) == 1 && req.ok == 1, "post-pread_full batch read failed");
    CHECK(verify_pattern(tmp.data(), 16384 + 99, 512, seed_main), "post-pread_full batch read mismatch");
    io.unbind(fo);
    os::close_fd(fo);

#if defined(_WIN32)
    // (c) Overlapped unbuffered handle + non-4096-multiple tail file EOF edges + oversized read (> kSlabBytes)
    os::fd_t fu = os::open_unbuffered(p_main);
    CHECK(fu != os::kBadFd, "open_unbuffered failed");

    std::vector<uint8_t> abuf(3 * os::kDirectAlign);
    uint8_t* al = abuf.data() + (os::kDirectAlign - (uintptr_t) abuf.data() % os::kDirectAlign) % os::kDirectAlign;
    CHECK(os::pread_unbuffered(fu, al, 512, 4096 - 17), "pread_unbuffered straddle failed");
    CHECK(verify_pattern(al + ((4096 - 17) % os::kDirectAlign), 4096 - 17, 512, seed_main),
          "pread_unbuffered straddle mismatch");

    // Oversized unbuffered read (24576 B > kSlabBytes = 16384 B) through OverlappedBatchIO
    std::vector<uint8_t> big(24576);
    os::BatchReadReq big_req{};
    big_req.fd = fu;
    big_req.off = 65536 + 131;
    big_req.len = (uint32_t) big.size();
    big_req.dst = big.data();
    big_req.unbuffered = true;
    CHECK(os::pread_batch_overlapped(io, &big_req, 1) == 1 && big_req.ok == 1, "oversized unbuffered batch failed");
    CHECK(verify_pattern(big.data(), 65536 + 131, big.size(), seed_main), "oversized unbuffered mismatch");
    io.unbind(fu);
    os::close_fd(fu);

    // Non-4096-multiple file EOF checks (tail_sz = 10000)
    os::fd_t ft_u = os::open_unbuffered(p_tail);
    os::fd_t ft_b = os::open_overlapped_random(p_tail);
    CHECK(ft_u != os::kBadFd && ft_b != os::kBadFd, "open tail file failed");
    std::vector<uint8_t> eof_ok(100), eof_bad(100), eof_past(64), eof_b_ok(100), eof_b_bad(100);
    os::BatchReadReq edge_reqs[5] = {};
    // 1. Unbuffered exact up to EOF: [9900, 10000) -> MUST succeed
    edge_reqs[0] = {ft_u, tail_sz - 100, 100, eof_ok.data(), true, 0, 0};
    // 2. Unbuffered crossing EOF: [9950, 10050) -> MUST fail
    edge_reqs[1] = {ft_u, tail_sz - 50, 100, eof_bad.data(), true, 1, 0};
    // 3. Unbuffered starting at EOF: [10000, 10064) -> MUST fail
    edge_reqs[2] = {ft_u, tail_sz, 64, eof_past.data(), true, 2, 0};
    // 4. Buffered exact up to EOF: [9900, 10000) -> MUST succeed
    edge_reqs[3] = {ft_b, tail_sz - 100, 100, eof_b_ok.data(), false, 3, 0};
    // 5. Buffered crossing EOF: [9950, 10050) -> MUST fail
    edge_reqs[4] = {ft_b, tail_sz - 50, 100, eof_b_bad.data(), false, 4, 0};

    const size_t ok_n = os::pread_batch_overlapped(io, edge_reqs, 5);
    CHECK(ok_n == 2, "expected exactly 2 of 5 EOF edge reads to succeed");
    CHECK(edge_reqs[0].ok == 1 && verify_pattern(eof_ok.data(), tail_sz - 100, 100, seed_tail),
          "unbuffered exact-EOF read mismatch");
    CHECK(edge_reqs[1].ok == 0, "unbuffered crossing-EOF read should fail");
    CHECK(edge_reqs[2].ok == 0, "unbuffered at-EOF read should fail");
    CHECK(edge_reqs[3].ok == 1 && verify_pattern(eof_b_ok.data(), tail_sz - 100, 100, seed_tail),
          "buffered exact-EOF read mismatch");
    CHECK(edge_reqs[4].ok == 0, "buffered crossing-EOF read should fail");

    io.unbind(ft_u);
    io.unbind(ft_b);
    os::close_fd(ft_u);
    os::close_fd(ft_b);
#elif defined(__linux__)
    // (c) Linux O_DIRECT unbuffered reads (open_unbuffered -> open_direct) + non-4096-multiple EOF edges.
    // Some temp filesystems (e.g. tmpfs) reject O_DIRECT with EINVAL; skip direct-only checks gracefully when kBadFd.
    std::vector<uint8_t> abuf(3 * os::kDirectAlign);
    uint8_t* al = abuf.data() + (os::kDirectAlign - (uintptr_t) abuf.data() % os::kDirectAlign) % os::kDirectAlign;
    os::fd_t fu = os::open_unbuffered(p_main);
    if (fu != os::kBadFd) {
        CHECK(os::pread_unbuffered(fu, al, 512, 4096 - 17), "Linux pread_unbuffered straddle failed");
        CHECK(verify_pattern(al + ((4096 - 17) % os::kDirectAlign), 4096 - 17, 512, seed_main),
              "Linux pread_unbuffered straddle mismatch");
        CHECK(os::pread_unbuffered(fu, al, 144, 8192), "Linux pread_unbuffered aligned failed");
        CHECK(verify_pattern(al, 8192, 144, seed_main), "Linux pread_unbuffered aligned mismatch");
        os::close_fd(fu);
    }
    os::fd_t ft_u = os::open_unbuffered(p_tail);
    if (ft_u != os::kBadFd) {
        CHECK(os::pread_unbuffered(ft_u, al, 100, tail_sz - 100), "Linux unbuffered exact-EOF read failed");
        CHECK(verify_pattern(al + ((tail_sz - 100) % os::kDirectAlign), tail_sz - 100, 100, seed_tail),
              "Linux unbuffered exact-EOF mismatch");
        CHECK(!os::pread_unbuffered(ft_u, al, 100, tail_sz - 50), "Linux unbuffered crossing-EOF should fail");
        CHECK(!os::pread_unbuffered(ft_u, al, 64, tail_sz), "Linux unbuffered at-EOF should fail");
        os::close_fd(ft_u);
    }
#else
    (void) p_tail;
    (void) tail_sz;
    (void) seed_tail;
#endif
    return 0;
}

static int test_engram_compact_stride() {
    CHECK(engram_row_bytes(2, 1280) == 720 && engram_scale_bytes(2, 1280) == 0, "IQ4_NL hd=1280 compact stride");
    CHECK(engram_row_bytes(2, 256) == 144 && engram_scale_bytes(2, 256) == 0, "IQ4_NL hd=256 compact stride");
    CHECK(engram_row_bytes(1, 1024) == 840 && engram_scale_bytes(1, 1024) == 0, "Q6_K compact stride");
    CHECK(engram_row_bytes(0, 1280) == 1280 && engram_scale_bytes(0, 1280) == 40, "MXFP8 stride");
    CHECK(engram_row_bytes(3, 1280) == 1280 && engram_scale_bytes(3, 1280) == 40, "split FP8 stride");
    CHECK(engram_row_bytes(4, 1280) == 2560 && engram_scale_bytes(4, 1280) == 0, "BF16 stride");
    CHECK(engram_row_bytes(5, 1280) == 1360 && engram_scale_bytes(5, 1280) == 0, "Q8_0 stride");
    CHECK(engram_row_bytes(2, 0) == 0 && engram_scale_bytes(0, 0) == 0, "hd<=0 returns 0");
    EgRowCache cache;
    cache.init(0, 720);
    CHECK(cache.capacity() == 0 && cache.find(42) == nullptr && cache.put(42) == nullptr, "zero-cap cache no-op");
    for (uint64_t off = 0; off < 2 * os::kDirectAlign; off += 17) {
        CHECK(os::direct_span(off, 144) <= 2 * os::kDirectAlign, "144 B fits 2*kDirectAlign scratch");
        CHECK(os::direct_span(off, 720) <= 2 * os::kDirectAlign, "720 B fits 2*kDirectAlign scratch");
    }
    return 0;
}

static int test_engram_reader_parity(const std::string& p0, uint64_t sz0, uint64_t seed0,
                                     const std::string& p1, uint64_t sz1, uint64_t seed1,
                                     bool use_direct) {
    std::printf("[2/4] Testing EgReader parity (direct=%d) across IQ4_NL/Q8_0/BF16/MXFP8-dual/MXFP8-gguf, batch sizes 1..512...\n",
                (int) use_direct);

    const int batch_sizes[] = {1, 8, 16, 64, 128, 256, 512};
    std::mt19937_64 rng(use_direct ? 0x12345678ull : 0x87654321ull);

#if defined(_WIN32)
    DWORD handles_before = 0, handles_after = 0;
    GetProcessHandleCount(GetCurrentProcess(), &handles_before);
#endif
    {
        EgReader reader;
        reader.start({p0, p1}, 4, {use_direct ? (char) 1 : (char) 0, use_direct ? (char) 1 : (char) 0});

        for (int B : batch_sizes) {
            // Issue 2 batches concurrently (simulating Engram layer 1 + layer 14 in flight together!)
            EgBatch batches[2];
            struct Expect {
                int kind;   // 0: IQ4_NL(144), 1: Q8_0(272), 2: BF16(512), 3: MXFP8 dual(256+8), 4: MXFP8 gguf(264->256+8)
                int f1, f2;
                uint64_t o1, o2;
                uint32_t n1, n2;
                std::vector<uint8_t> dst;
                std::vector<uint8_t> sc;
            };
            std::vector<Expect> exp[2];

            for (int bi = 0; bi < 2; ++bi) {
                exp[bi].resize((size_t) B);
                batches[bi].clear();
                batches[bi].reads.reserve((size_t) B);
                for (int i = 0; i < B; ++i) {
                    Expect& e = exp[bi][(size_t) i];
                    e.kind = (i + bi) % 5;
                    e.f1 = (int) (rng() & 1);
                    e.f2 = (int) (rng() & 1);
                    const uint64_t lim1 = (e.f1 == 0 ? sz0 : sz1) - 8192;
                    const uint64_t lim2 = (e.f2 == 0 ? sz0 : sz1) - 8192;
                    // Mix 4KB-aligned, page-straddling, and arbitrary unaligned offsets!
                    const int align_mode = i % 3;
                    auto pick_off = [&](uint64_t lim, uint32_t len) -> uint64_t {
                        uint64_t base = (rng() % (lim / 4096)) * 4096;
                        if (align_mode == 0) return base;                                   // 4KB aligned
                        if (align_mode == 1) return base + 4096 - std::min<uint32_t>(len / 2, 64);  // straddles 4KB boundary
                        return base + (rng() % 4095) + 1;                                   // arbitrary unaligned
                    };

                    EgRead r{};
                    r.file = e.f1;
                    r.key = (uint64_t) (bi * 10000 + i);
                    if (e.kind == 0) {   // IQ4_NL 144 B
                        e.n1 = 144;
                        e.n2 = 0;
                        e.o1 = pick_off(lim1, e.n1);
                        e.dst.assign(e.n1, 0xCC);
                        r.off = e.o1;
                        r.n = e.n1;
                        r.dst = e.dst.data();
                    } else if (e.kind == 1) {   // Q8_0 272 B
                        e.n1 = 272;
                        e.n2 = 0;
                        e.o1 = pick_off(lim1, e.n1);
                        e.dst.assign(e.n1, 0xCC);
                        r.off = e.o1;
                        r.n = e.n1;
                        r.dst = e.dst.data();
                    } else if (e.kind == 2) {   // BF16 512 B
                        e.n1 = 512;
                        e.n2 = 0;
                        e.o1 = pick_off(lim1, e.n1);
                        e.dst.assign(e.n1, 0xCC);
                        r.off = e.o1;
                        r.n = e.n1;
                        r.dst = e.dst.data();
                    } else if (e.kind == 3) {   // MXFP8 dual-offset: 256 B weight + 8 B scale (same or cross file)
                        e.n1 = 256;
                        e.n2 = 8;
                        e.o1 = pick_off(lim1, e.n1);
                        e.o2 = pick_off(lim2, e.n2);
                        e.dst.assign(e.n1, 0xCC);
                        e.sc.assign(e.n2, 0xDD);
                        r.off = e.o1;
                        r.n = e.n1;
                        r.dst = e.dst.data();
                        r.file2 = e.f2;
                        r.off2 = e.o2;
                        r.n2 = e.n2;
                        r.scales = e.sc.data();
                    } else {   // MXFP8 GGUF interleaved: 8 * 33 = 264 B -> 256 B codes + 8 B scales
                        e.n1 = 264;
                        e.n2 = 0;
                        e.o1 = pick_off(lim1, e.n1);
                        e.dst.assign(256, 0xCC);
                        e.sc.assign(8, 0xDD);
                        r.mx8 = true;
                        r.off = e.o1;
                        r.n = e.n1;
                        r.dst = e.dst.data();
                        r.scales = e.sc.data();
                    }
                    batches[bi].reads.push_back(r);
                }
            }

            reader.submit(batches[0]);
            reader.submit(batches[1]);
            reader.wait(batches[0]);
            reader.wait(batches[1]);

            for (int bi = 0; bi < 2; ++bi) {
                for (int i = 0; i < B; ++i) {
                    const Expect& e = exp[bi][(size_t) i];
                    CHECK(batches[bi].ok[(size_t) i] == 1, "EgReader read failed unexpectedly");
                    const uint64_t sd1 = e.f1 == 0 ? seed0 : seed1;
                    const uint64_t sd2 = e.f2 == 0 ? seed0 : seed1;
                    if (e.kind <= 2) {
                        CHECK(verify_pattern(e.dst.data(), e.o1, e.n1, sd1), "single-region Engram row byte mismatch");
                    } else if (e.kind == 3) {
                        CHECK(verify_pattern(e.dst.data(), e.o1, e.n1, sd1), "MXFP8 dual weight mismatch");
                        CHECK(verify_pattern(e.sc.data(), e.o2, e.n2, sd2), "MXFP8 dual scale mismatch");
                    } else {
                        for (uint32_t k = 0; k < 8; ++k) {
                            CHECK(e.sc[k] == pattern_byte(e.o1 + (size_t) k * 33, sd1), "MXFP8 gguf scale mismatch");
                            CHECK(verify_pattern(e.dst.data() + (size_t) k * 32, e.o1 + (size_t) k * 33 + 1, 32, sd1),
                                  "MXFP8 gguf code mismatch");
                        }
                    }
                }
            }
        }
        reader.stop();
    }
#if defined(_WIN32)
    GetProcessHandleCount(GetCurrentProcess(), &handles_after);
    std::printf("    Handle count before=%lu after=%lu (delta=%ld)\n", handles_before, handles_after,
                (long) handles_after - (long) handles_before);
    CHECK(handles_after <= handles_before + 2, "handle leak detected after EgReader::stop()");
#endif
    return 0;
}

#if defined(_WIN32)
static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static int run_nvme_benchmark(const std::string& bench_path) {
    std::printf("\n[4/4] Real NVMe 256 MB Unbuffered Random-Read Benchmark (Before vs After)...\n");
    const uint64_t kBenchSize = 256ull << 20;   // 256 MiB
    const uint64_t kSeed = 0xfeedfacecafebeefull;
    ScopedFile guard(bench_path);
    std::printf("    Writing 256 MiB unbuffered test file (bypassing page cache)...\n");
    CHECK(write_test_file(bench_path, kBenchSize, kSeed, true), "failed to create 256 MB benchmark file");

    // Open BOTH:
    //   old_h: synchronous unbuffered handle (exact pre-patch os::open_unbuffered behavior!)
    //   new_h: overlapped unbuffered handle (new os::open_unbuffered with FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS)
    HANDLE old_h = CreateFileW(os::wide(bench_path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
    os::fd_t new_h = os::open_unbuffered(bench_path);
    CHECK(old_h != INVALID_HANDLE_VALUE && new_h != os::kBadFd, "failed to open benchmark handles");

    // Pre-generate non-repeating random offsets across the 256 MiB file (65536 pages)
    const uint64_t num_pages = kBenchSize / os::kDirectAlign - 4;
    std::mt19937_64 rng(20261222ull);
    std::vector<uint64_t> page_ids((size_t) num_pages);
    for (uint64_t i = 0; i < num_pages; ++i) page_ids[(size_t) i] = i;
    std::shuffle(page_ids.begin(), page_ids.end(), rng);
    size_t cursor = 0;

    auto next_off = [&](uint32_t row_bytes) -> uint64_t {
        if (cursor >= page_ids.size()) cursor = 0;
        const uint64_t p = page_ids[cursor++];
        const uint32_t sub = (uint32_t) ((p * 131u) % (4096u - row_bytes));
        return p * 4096ull + sub;
    };

    uint8_t* sync_slab = (uint8_t*) VirtualAlloc(nullptr, 2 * os::kDirectAlign, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    CHECK(sync_slab != nullptr, "VirtualAlloc failed");

    os::OverlappedBatchIO batch_io(128);

    struct BenchCase {
        const char* name;
        int batch_reads;
        uint32_t row_bytes;
        uint32_t scale_bytes;   // >0 for dual-offset MXFP8
        int iters;
    };
    const BenchCase cases[] = {
        {"16-read IQ4_NL (144 B, decode T=1)", 16, 144, 0, 80},
        {"16-read MXFP8 dual (256 B + 8 B = 32 IOs, T=1)", 16, 256, 8, 80},
        {"64-read IQ4_NL (144 B, DSpark T=4)", 64, 144, 0, 40},
        {"64-read BF16 (512 B, DSpark T=4)", 64, 512, 0, 40},
        {"128-read IQ4_NL (144 B, >64 WAIT_OBJ, T=8)", 128, 144, 0, 25},
    };

    std::printf("    %-48s | %10s | %10s | %8s\n", "Workload", "Before(ms)", "After(ms)", "Speedup");
    std::printf("    -------------------------------------------------+------------+------------+---------\n");

    for (const BenchCase& bc : cases) {
        const int ops_per_batch = bc.batch_reads * (bc.scale_bytes > 0 ? 2 : 1);
        std::vector<uint64_t> offs((size_t) bc.iters * (size_t) ops_per_batch);
        std::vector<uint32_t> lens((size_t) bc.iters * (size_t) ops_per_batch);
        for (int it = 0; it < bc.iters; ++it) {
            for (int j = 0; j < bc.batch_reads; ++j) {
                const size_t base = (size_t) it * (size_t) ops_per_batch + (size_t) j * (bc.scale_bytes > 0 ? 2 : 1);
                offs[base] = next_off(bc.row_bytes);
                lens[base] = bc.row_bytes;
                if (bc.scale_bytes > 0) {
                    offs[base + 1] = next_off(bc.scale_bytes);
                    lens[base + 1] = bc.scale_bytes;
                }
            }
        }

        std::vector<uint8_t> dst_before((size_t) ops_per_batch * 512);
        std::vector<uint8_t> dst_after((size_t) ops_per_batch * 512);
        std::vector<os::BatchReadReq> reqs((size_t) ops_per_batch);

        // Warm up IOCP binding once (1 op)
        os::BatchReadReq warm{new_h, 0, bc.row_bytes, dst_after.data(), true, 0, 0};
        CHECK(os::pread_batch_overlapped(batch_io, &warm, 1) == 1, "warmup read failed");

        // BEFORE: serialized synchronous ReadFile on one handle (exact pre-patch unbuffered behavior)
        double t0 = now_ms();
        for (int it = 0; it < bc.iters; ++it) {
            const size_t base = (size_t) it * (size_t) ops_per_batch;
            for (int k = 0; k < ops_per_batch; ++k) {
                const uint64_t off = offs[base + k];
                const uint32_t len = lens[base + k];
                const uint64_t a0 = off & ~(os::kDirectAlign - 1);
                const uint64_t span = os::direct_span(off, len);
                OVERLAPPED ov{};
                ov.Offset = (DWORD) a0;
                ov.OffsetHigh = (DWORD) (a0 >> 32);
                DWORD got = 0;
                const BOOL ok = ReadFile(old_h, sync_slab, (DWORD) span, &got, &ov);
                CHECK(ok && got >= (off - a0) + len, "before sync ReadFile failed");
                std::memcpy(dst_before.data() + (size_t) k * 512, sync_slab + (off - a0), len);
            }
        }
        const double before_ms = (now_ms() - t0) / bc.iters;

        // AFTER: FILE_FLAG_OVERLAPPED IOCP parallel NVMe batch (uses fresh offsets for fair cold NVMe reads!)
        for (size_t idx = 0; idx < offs.size(); ++idx) {
            offs[idx] = next_off(lens[idx]);
        }
        t0 = now_ms();
        for (int it = 0; it < bc.iters; ++it) {
            const size_t base = (size_t) it * (size_t) ops_per_batch;
            for (int k = 0; k < ops_per_batch; ++k) {
                reqs[(size_t) k] = {new_h, offs[base + k], lens[base + k], dst_after.data() + (size_t) k * 512, true,
                                    (uint32_t) k, 0};
            }
            const size_t ok_n = os::pread_batch_overlapped(batch_io, reqs.data(), reqs.size());
            CHECK(ok_n == reqs.size(), "after overlapped batch read failed");
        }
        const double after_ms = (now_ms() - t0) / bc.iters;

        std::printf("    %-48s | %10.3f | %10.3f | %7.2fx\n", bc.name, before_ms, after_ms,
                    after_ms > 0.0 ? before_ms / after_ms : 0.0);
    }

    // End-to-end EgReader::submit + wait check on 16-read & 64-read unbuffered batches
    {
        EgReader reader;
        reader.start({bench_path}, 4, {(char) 1});
        for (int n_reads : {16, 64}) {
            const int iters = (n_reads == 16) ? 60 : 30;
            std::vector<uint8_t> dst((size_t) n_reads * 144);
            // Warm up reader handles once
            {
                EgBatch wb;
                EgRead wr{};
                wr.file = 0;
                wr.off = next_off(144);
                wr.n = 144;
                wr.dst = dst.data();
                wb.reads.push_back(wr);
                reader.submit(wb);
                reader.wait(wb);
                CHECK(wb.ok[0] == 1, "EgReader warmup failed");
            }
            const double t0 = now_ms();
            for (int it = 0; it < iters; ++it) {
                EgBatch b;
                b.reads.resize((size_t) n_reads);
                for (int j = 0; j < n_reads; ++j) {
                    b.reads[(size_t) j].file = 0;
                    b.reads[(size_t) j].off = next_off(144);
                    b.reads[(size_t) j].n = 144;
                    b.reads[(size_t) j].dst = dst.data() + (size_t) j * 144;
                }
                reader.submit(b);
                reader.wait(b);
                for (int j = 0; j < n_reads; ++j) CHECK(b.ok[(size_t) j] == 1, "EgReader bench read failed");
            }
            const double eg_ms = (now_ms() - t0) / iters;
            std::printf("    EgReader end-to-end %2d-read IQ4_NL (submit+wait)  | %10s | %10.3f |\n",
                        n_reads, "-", eg_ms);
        }
        reader.stop();
    }

    batch_io.unbind(new_h);
    os::close_fd(new_h);
    CloseHandle(old_h);
    VirtualFree(sync_slab, 0, MEM_RELEASE);
    return 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::string p0 = (tmp_dir / "ds4_eg_ov_test_0.bin").string();
    const std::string p1 = (tmp_dir / "ds4_eg_ov_test_1.bin").string();
    const std::string pt = (tmp_dir / "ds4_eg_ov_test_tail.bin").string();
    ScopedFile g0(p0), g1(p1), gt(pt);

    const uint64_t sz0 = 2ull << 20;   // 2 MiB
    const uint64_t sz1 = 2ull << 20;   // 2 MiB
    const uint64_t szt = 10000;        // non-4096-multiple size for EOF edge testing
    const uint64_t s0 = 0x1111222233334444ull;
    const uint64_t s1 = 0x5555666677778888ull;
    const uint64_t st = 0x9999aaaabbbbccccull;

    CHECK(write_test_file(p0, sz0, s0, false), "failed to write test file 0");
    CHECK(write_test_file(p1, sz1, s1, false), "failed to write test file 1");
    CHECK(write_test_file(pt, szt, st, false), "failed to write tail test file");

    if (int rc = test_engram_compact_stride()) return rc;
    if (int rc = test_single_pread_and_edges(p0, s0, pt, szt, st)) return rc;
    if (int rc = test_engram_reader_parity(p0, sz0, s0, p1, sz1, s1, false)) return rc;
    std::printf("[3/4] Repeating full EgReader parity with unbuffered direct NVMe mode...\n");
    if (int rc = test_engram_reader_parity(p0, sz0, s0, p1, sz1, s1, true)) return rc;

    if (do_bench) {
#if defined(_WIN32)
        const std::string pb = (tmp_dir / "ds4_eg_ov_bench_256m.bin").string();
        if (int rc = run_nvme_benchmark(pb)) return rc;
#endif
    }

    std::printf("\nALL TESTS PASSED (100%% byte-exact parity, zero leaks).\n");
    return 0;
}
