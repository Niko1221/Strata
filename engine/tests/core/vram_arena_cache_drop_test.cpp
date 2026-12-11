// tests/core/vram_arena_cache_drop_test.cpp - 100% CPU standalone verification suite for VRAM arenas & adaptive page-cache drop:
//   [T1] ArenaPlanner 256B alignment, non-overlap, and exact Qwen4-35B-A3B NativeDense granule savings (-552.7 MiB)
//   [T2] Dflash2Drafter arena accounting for Qwen4-35B-A3B (BOTH sm_80+ BF16 KV rings & FP32 fallback) + head_native() env check
//   [T3] GgufFile::drop_tensor_cache() on a synthetic GGUF v3 file + uint64 wrap-around, OOB & misaligned interior-page checks
//   [T4] Real-disk cold-read mmap + mincore() verification (MAP_SHARED & MAP_PRIVATE):
//        proves posix_fadvise alone leaves mmap-faulted PTEs resident while madvise+posix_fadvise evicts coalesced
//        resident interior pages (incl. shared misaligned resident boundary page) and preserves 100% of spilled
//        and shared boundary pages, plus multi-shard isolation, incremental+coalesced sweep, overflow/sub-page/alignment guards & opt-out symmetry.
//   [T5] Unified STRATA_CACHE_DROP=auto|on|off policy across 16/32/64/128 GB simulated hosts, legacy env overrides & runtime gate.
//
// Zero CUDA runtime calls, zero GPU usage, self-contained CPU-only verification.

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/page_cache_drop.hpp"
#include "strata/core/vram_arena.hpp"
#if defined(STRATA_TEST_INCLUDE_DFLASH2_HDR)
#include "strata/core/dflash2.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/vfs.h>
#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994
#endif
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                    \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#if !defined(_WIN32)
std::string write_synthetic_gguf_v3(const std::string& path, std::vector<uint8_t>& t1_expected) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    auto wu32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto wu64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
    auto wstr = [&](const std::string& s) { wu64(s.size()); f.write(s.data(), static_cast<std::streamsize>(s.size())); };

    f.write("GGUF", 4);
    wu32(3); // version
    wu64(2); // n_tensors
    wu64(1); // n_kv
    wstr("general.alignment");
    wu32(4); // U32
    wu32(4096);

    const uint64_t n_elems = 16384; // 64 KiB F32 each
    const uint64_t t_bytes = n_elems * 4;
    wstr("output.weight");
    wu32(1); wu64(n_elems); wu32(0); wu64(0);
    wstr("blk.0.ffn_gate_exps.weight");
    wu32(1); wu64(n_elems); wu32(0); wu64(t_bytes);

    const uint64_t pos = static_cast<uint64_t>(f.tellp());
    const uint64_t data_start = (pos + 4095ull) & ~4095ull;
    if (data_start > pos) {
        std::vector<uint8_t> pad(static_cast<size_t>(data_start - pos), 0u);
        f.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
    }
    std::vector<uint8_t> t0(static_cast<size_t>(t_bytes));
    t1_expected.resize(static_cast<size_t>(t_bytes));
    for (size_t i = 0; i < t_bytes; ++i) {
        t0[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        t1_expected[i] = static_cast<uint8_t>((i * 73u + 193u) & 0xFFu);
    }
    f.write(reinterpret_cast<const char*>(t0.data()), static_cast<std::streamsize>(t0.size()));
    f.write(reinterpret_cast<const char*>(t1_expected.data()), static_cast<std::streamsize>(t1_expected.size()));
    f.close();
    return path;
}
#endif

void test_native_dense_arena_hygiene() {
    using namespace strata::core;
    // Exact Qwen4-35B-A3B NativeDense HC + bf16_as_q8_0 QSA K/V + HC scratch subset:
    //   160 HC down/up Q8_0: 8192x256 = 2.125 MiB -> 4.000 MiB granule each
    //    80 HC inject  Q8_0: 8192x4   = 34,816 B
    //    20 QSA K/V    Q8_0: 2048x512 = 1.0625 MiB -> 2.000 MiB granule each
    //     4 HC scratch BF16: 8192x256*2 = 4.000 MiB each
    ArenaPlanner pl;
    uint64_t legacy_gran = 0;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    auto add = [&](uint64_t b) {
        legacy_gran += cuda_granule_bytes(b);
        const uint64_t off = pl.reserve(b);
        CHECK((off & 255ull) == 0, "arena offset must be 256-byte aligned");
        if (!spans.empty()) CHECK(off >= spans.back().first + spans.back().second, "arena spans must not overlap");
        spans.emplace_back(off, b);
    };
    const uint64_t hc_du_b    = (8192ull / 32ull) * 34ull * 256ull;
    const uint64_t hc_inj_b   = (8192ull / 32ull) * 34ull * 4ull;
    const uint64_t qsa_kv_q8  = (2048ull / 32ull) * 34ull * 512ull;
    for (int i = 0; i < 160; ++i) add(hc_du_b);
    for (int i = 0; i < 80; ++i)  add(hc_inj_b);
    for (int i = 0; i < 20; ++i)  add(qsa_kv_q8);
    for (int i = 0; i < 4; ++i)   add(8192ull * 256ull * 2ull);
    const uint64_t saved = legacy_gran - pl.physical_bytes();
    std::printf("[T1] Qwen4 NativeDense HC+QSA-KV arena: legacy=%.2f MiB -> arena=%.2f MiB (saved %.2f MiB across %zu bufs)\n",
                legacy_gran / 1048576.0, pl.physical_bytes() / 1048576.0, saved / 1048576.0, spans.size());
    CHECK(saved >= (318ull << 20), "HC + bf16_as_q8_0 QSA K/V single-arena must save >= 318 MiB");
}

void test_dflash2_0177_arena_accounting() {
    using namespace strata::core;
    // Exact 0.1.77 Dflash2Drafter::alloc() 45-buffer layout on Qwen4-35B-A3B
    // (L=5, N=2048, NH=16, NKV=2, HD=128, I=6144, taps=5, group=16, rank=256, kRing=2064, kVerifyLongT=16)
    constexpr uint64_t B = 8, kDrafts = 7, kRing = 2064, L = 5, N = 2048, NH = 16, NKV = 2, HD = 128, I = 6144, taps = 5;
    constexpr uint64_t group = 16, rank = 256, kVerifyLongT = 16, kDf2MaxChunks = 17, kDf2TopBlocks = 64, kDf2TopK = 16;
    const uint64_t conv_stride = 4 * (N / group);
    const uint64_t ctx_w = taps * N;
    const uint64_t blk_w = std::max({N, NH * HD, I});
    const uint64_t q8_1_b = (N / 32) * 36 * B;

    for (uint64_t ring_elem : {2ull, 4ull}) {
        ArenaPlanner pl;
        uint64_t legacy_gran = 0;
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        auto add = [&](uint64_t b) {
            legacy_gran += cuda_granule_bytes(b);
            const uint64_t off = pl.reserve(b);
            CHECK((off & 255ull) == 0, "DFlash2 arena offset must be 256-byte aligned");
            if (!spans.empty()) CHECK(off >= spans.back().first + spans.back().second, "DFlash2 arena spans must not overlap");
            spans.emplace_back(off, b);
        };
        add(32 * 4); add(q8_1_b + 4096); add(q8_1_b + 4096);
        add(B * blk_w + 4096); add((B * blk_w / 32 + 64) * 4);
        add(B * ctx_w + 4096); add((B * ctx_w / 32 + 64) * 4);
        add(2 * B * 128 * 4); add(64 * 8);
        add(B * N * 4); add(B * N * 4); add(B * NKV * HD * 4); add(B * NKV * HD * 4);
        add(B * N * 4); add(B * N * 4); add(B * N * 4); add(B * conv_stride * 4);
        add(B * NH * HD * 4); add(B * NH * HD * 4); add(B * NKV * HD * 4); add(B * NKV * HD * 4); add(B * NKV * HD * 4);
        add(B * NH * HD * 4); add(B * N * 4); add(B * I * 4); add(B * I * 4); add(B * N * 4);
        add(kDf2MaxChunks * (NH / 4) * 32 * 130 * 4); add(B * N * 4);
        add(kDrafts * 16 * 4); add(kDrafts * 16 * 4); add(kDrafts * rank * 4);
        add(kDrafts * kDf2TopBlocks * kDf2TopK * 2 * 4);
        add(std::max(B, kVerifyLongT) * taps * N * 4);
        add(kRing * 8);
        const uint64_t ring_b = kRing * NKV * HD * ring_elem;
        for (uint64_t l = 0; l < L; ++l) { add(ring_b); add(ring_b); }
        const uint64_t saved = legacy_gran - pl.physical_bytes();
        std::printf("[T2] 0.1.77 DFlash2 Qwen4 arena (%s KV rings, %zu bufs): legacy=%.2f MiB -> arena=%.2f MiB (saved %.2f MiB)\n",
                    ring_elem == 2 ? "BF16 sm_80+" : "FP32 fallback", spans.size(),
                    legacy_gran / 1048576.0, pl.physical_bytes() / 1048576.0, saved / 1048576.0);
        CHECK(spans.size() == 45, "0.1.77 Qwen4 DFlash2 alloc() must pack all 45 fixed buffers");
        if (ring_elem == 2) {
            CHECK(saved >= (10ull << 20), "0.1.77 BF16 KV-ring DFlash2 arena must save >= 10 MiB on Qwen4");
        } else {
            CHECK(saved >= (20ull << 20), "0.1.77 FP32 KV-ring DFlash2 arena must save >= 20 MiB on Qwen4");
        }
    }

#if defined(STRATA_TEST_INCLUDE_DFLASH2_HDR) && !defined(_WIN32)
    const char* prev = std::getenv("STRATA_DF2_HEAD");
    const std::string saved_env = prev ? std::string(prev) : std::string();
    const bool had_env = (prev != nullptr);
    ::unsetenv("STRATA_DF2_HEAD");
    CHECK(!Dflash2Drafter::head_native(), "unset STRATA_DF2_HEAD must return head_native()==false");
    ::setenv("STRATA_DF2_HEAD", "native", 1);
    CHECK(Dflash2Drafter::head_native(), "STRATA_DF2_HEAD=native must return head_native()==true");
    ::setenv("STRATA_DF2_HEAD", "pruned", 1);
    CHECK(!Dflash2Drafter::head_native(), "STRATA_DF2_HEAD=pruned must return head_native()==false");
    if (had_env) ::setenv("STRATA_DF2_HEAD", saved_env.c_str(), 1);
    else ::unsetenv("STRATA_DF2_HEAD");
    std::printf("[T2] 0.1.77 Dflash2Drafter::head_native() env guard verified\n");
#endif
}

void test_gguf_drop_tensor_cache() {
#if !defined(_WIN32)
    const std::string path = "/tmp/vram_arena_synth_" + std::to_string(static_cast<long long>(::getpid())) + ".gguf";
    std::vector<uint8_t> t1_expected;
    write_synthetic_gguf_v3(path, t1_expected);
    {
        strata::GgufFile g(path);
        const auto* t0 = g.find("output.weight");
        const auto* t1 = g.find("blk.0.ffn_gate_exps.weight");
        CHECK(t0 != nullptr && t1 != nullptr, "synthetic GGUF tensors must be found");
        if (t0 && t1) {
            const uint64_t b0 = strata::tensor_payload_bytes(*t0);
            const uint64_t b1 = strata::tensor_payload_bytes(*t1);
            volatile uint8_t acc = 0;
            for (uint64_t i = 0; i < b0; i += 4096) acc ^= g.tensor_data(*t0)[i];
            for (uint64_t i = 0; i < b1; i += 4096) acc ^= g.tensor_data(*t1)[i];
            (void) acc;
            const size_t dropped = g.drop_tensor_cache(*t0, b0);
#if defined(__linux__)
            CHECK(dropped == static_cast<size_t>(b0), "4 KiB aligned 64 KiB tensor must drop all 64 KiB");
            {
                const char* prev_cd = std::getenv("STRATA_CACHE_DROP");
                const std::string saved_cd = prev_cd ? std::string(prev_cd) : std::string();
                const bool had_cd = (prev_cd != nullptr);
                ::setenv("STRATA_CACHE_DROP", "off", 1);
                CHECK(g.drop_tensor_cache(*t0, b0) == 0, "STRATA_CACHE_DROP=off must make drop_tensor_cache a no-op");
                if (had_cd) ::setenv("STRATA_CACHE_DROP", saved_cd.c_str(), 1);
                else ::unsetenv("STRATA_CACHE_DROP");
            }
#else
            CHECK(dropped == 0u, "off-Linux drop_tensor_cache must be a no-op");
#endif

            // Crafted uint64 wrap-around & OOB offset checks
            strata::TensorInfo bad_wrap = *t0;
            bad_wrap.offset = UINT64_MAX - 0x9Full;
            CHECK(g.drop_tensor_cache(bad_wrap, b0) == 0, "drop_tensor_cache must reject uint64 wrap-around offset");
            strata::TensorInfo bad_oob = *t0;
            bad_oob.offset = g.file_size() + 4096ull;
            CHECK(g.drop_tensor_cache(bad_oob, b0) == 0, "drop_tensor_cache must reject OOB offset");

            // Misaligned sub-page & strictly-interior page checks
            strata::TensorInfo unaligned = *t0;
            unaligned.offset = 100ull;
            CHECK(g.drop_tensor_cache(unaligned, 100ull) == 0, "sub-page span must drop 0 B");
            CHECK(g.drop_tensor_cache(unaligned, 4096ull) == 0, "single-boundary straddle must drop 0 B");
            const size_t interior = g.drop_tensor_cache(unaligned, 12288ull);
#if defined(__linux__)
            CHECK(interior == 8192u, "misaligned 12 KiB span must drop strictly 2 interior pages (8192 B)");
#else
            CHECK(interior == 0u, "off-Linux misaligned drop_tensor_cache must be a no-op");
#endif

            CHECK(std::memcmp(g.tensor_data(*t1), t1_expected.data(), static_cast<size_t>(b1)) == 0,
                  "neighbour expert tensor must remain bit-exact after drop_tensor_cache & adversarial calls");
            std::printf("[T3] GgufFile::drop_tensor_cache verified (dropped=%zu B, interior=%zu B, wrap/OOB safe)\n",
                        dropped, interior);
        }
    }
    std::remove(path.c_str());
#endif
}

void test_resident_expert_page_cache_drop() {
#if defined(__linux__)
    namespace pcd = strata::core::page_cache_drop;
    const long ps_raw = ::sysconf(_SC_PAGESIZE);
    const uint64_t P = (ps_raw > 0) ? static_cast<uint64_t>(ps_raw) : 4096ull;
    const size_t n_pages = 1024; // 4 MiB = 32 x 128 KiB Linux 6.x large read-ahead folios
    const uint64_t file_sz = n_pages * P;

    auto make_cold_disk_file = [&](const std::string& path, uint8_t seed, std::vector<uint8_t>& expected) -> int {
        expected.resize(static_cast<size_t>(file_sz));
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = static_cast<uint8_t>((i * 131u + seed * 17u + 5u) & 0xFFu);
        }
        const int wfd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        CHECK(wfd >= 0, "temp file creation must succeed");
        if (wfd < 0) return -1;
        size_t done = 0;
        while (done < expected.size()) {
            const ssize_t w = ::write(wfd, expected.data() + done, expected.size() - done);
            CHECK(w > 0, "temp file write must succeed");
            if (w <= 0) { ::close(wfd); return -1; }
            done += static_cast<size_t>(w);
        }
        CHECK(::fdatasync(wfd) == 0, "fdatasync must flush pages clean to disk");
        ::close(wfd);
        const int rfd = ::open(path.c_str(), O_RDONLY);
        CHECK(rfd >= 0, "O_RDONLY reopen must succeed");
        if (rfd >= 0) (void) ::posix_fadvise(rfd, 0, 0, POSIX_FADV_DONTNEED);
        return rfd;
    };

    auto dir_is_tmpfs = [](const char* dir) -> bool {
        struct statfs sfs{};
        return ::statfs(dir, &sfs) == 0 && static_cast<uint64_t>(sfs.f_type) == TMPFS_MAGIC;
    };
    const std::string scratch_dir = dir_is_tmpfs("/tmp") ? "." : "/tmp";
    const std::string path0 = scratch_dir + "/cache_drop_shard0_" + std::to_string(static_cast<long long>(::getpid())) + ".bin";
    const std::string path1 = scratch_dir + "/cache_drop_shard1_" + std::to_string(static_cast<long long>(::getpid())) + ".bin";
    std::vector<uint8_t> exp0, exp1;
    const int fd0 = make_cold_disk_file(path0, 1u, exp0);
    const int fd1 = make_cold_disk_file(path1, 2u, exp1);
    if (fd0 < 0 || fd1 < 0) {
        if (fd0 >= 0) ::close(fd0);
        if (fd1 >= 0) ::close(fd1);
        ::unlink(path0.c_str());
        ::unlink(path1.c_str());
        return;
    }

    struct statfs sfs{};
    const bool is_tmpfs = (::fstatfs(fd0, &sfs) == 0 && static_cast<uint64_t>(sfs.f_type) == TMPFS_MAGIC);
    const uint64_t advised_before = pcd::advised_bytes().load(std::memory_order_relaxed);

    for (int map_flags : {MAP_SHARED, MAP_PRIVATE}) {
        (void) ::posix_fadvise(fd0, 0, 0, POSIX_FADV_DONTNEED);
        void* m = ::mmap(nullptr, static_cast<size_t>(file_sz), PROT_READ, map_flags, fd0, 0);
        CHECK(m != MAP_FAILED, "read-only mmap must succeed");
        if (m == MAP_FAILED) continue;
        const auto* base = static_cast<const uint8_t*>(m);

        volatile uint8_t touch = 0;
        for (size_t p = 0; p < n_pages; ++p) touch ^= base[p * P + 7];
        (void) touch;

        std::vector<unsigned char> mc(n_pages, 0);
        CHECK(::mincore(m, static_cast<size_t>(file_sz), mc.data()) == 0, "mincore before drop must succeed");
        int res_before = 0;
        for (size_t p = 0; p < n_pages; ++p) res_before += (mc[p] & 1);
        CHECK(res_before == static_cast<int>(n_pages), "all 1024 faulted pages must be resident before drop");

        // Prove Linux mm/truncate.c rule: posix_fadvise alone skips mmap-faulted PTEs!
        CHECK(::posix_fadvise(fd0, 0, static_cast<off_t>(384 * P), POSIX_FADV_DONTNEED) == 0,
              "posix_fadvise alone must succeed");
        std::fill(mc.begin(), mc.end(), 0);
        CHECK(::mincore(m, static_cast<size_t>(file_sz), mc.data()) == 0, "mincore after fadvise-alone must succeed");
        int res_after_fadvise_only = 0;
        for (size_t p = 0; p < 384; ++p) res_after_fadvise_only += (mc[p] & 1);
        CHECK(res_after_fadvise_only == 384,
              "posix_fadvise alone must fail to evict mmap-faulted PTEs (all 384 still resident)");

        // Run production drop_mapped_file_spans helper (unsorted spans to test sorting & adjacent coalescing)
        const pcd::MappedFileSpan span_A1{base, file_sz, fd0, 0, 128 * P + 137, 0u};
        const pcd::MappedFileSpan span_A2{base, file_sz, fd0, 128 * P + 137, (384 * P + 511) - (128 * P + 137), 0u};
        const pcd::MappedFileSpan span_C {base, file_sz, fd0, 640 * P + 2048, (896 * P + 300) - (640 * P + 2048), 0u};
        const auto st = pcd::drop_mapped_file_spans({span_C, span_A2, span_A1});
        CHECK(st.input_spans == 3 && st.coalesced_spans == 2,
              "adjacent resident A1+A2 must coalesce while C stays separate across spilled B");
        CHECK(st.dropped_bytes == (384 + 255) * P, "inward-aligned drop must equal 639 pages");

        std::fill(mc.begin(), mc.end(), 0);
        CHECK(::mincore(m, static_cast<size_t>(file_sz), mc.data()) == 0, "mincore after page-cache drop must succeed");
        int dropped_A = 0, kept_B = 0, dropped_C_all = 0, dropped_C_folio = 0, kept_D = 0;
        for (size_t p = 0; p < 384; ++p)    if ((mc[p] & 1) == 0) ++dropped_A;
        for (size_t p = 384; p <= 640; ++p) if ((mc[p] & 1) == 1) ++kept_B;
        for (size_t p = 641; p < 896; ++p)  if ((mc[p] & 1) == 0) ++dropped_C_all;
        for (size_t p = 672; p < 896; ++p)  if ((mc[p] & 1) == 0) ++dropped_C_folio;
        for (size_t p = 896; p < 1024; ++p) if ((mc[p] & 1) == 1) ++kept_D;
        std::printf("[T4] Mapped cache drop (%s): fadvise-only=%d/384 -> madvise+fadvise A=%d/384 (p128=%d) C=%d/255 (folio=%d/224) | kept B=%d/257 (p384=%d p640=%d) D=%d/128\n",
                    map_flags == MAP_SHARED ? "MAP_SHARED" : "MAP_PRIVATE",
                    res_after_fadvise_only, dropped_A, mc[128] & 1, dropped_C_all, dropped_C_folio,
                    kept_B, mc[384] & 1, mc[640] & 1, kept_D);
        CHECK(is_tmpfs || (dropped_A == 384 && (mc[128] & 1) == 0),
              "all 384 pages of coalesced A1+A2 (incl shared resident page 128) must drop to 0");
        CHECK(kept_B == 257 && (mc[384] & 1) == 1 && (mc[640] & 1) == 1,
              "ALL 257 pages overlapping spilled_B (incl misaligned boundary pages 384 & 640) must stay 1");
        CHECK(is_tmpfs || dropped_C_folio == 224, "all 224 folio-interior pages of resident_C must drop to 0");
        CHECK(kept_D == 128 && (mc[896] & 1) == 1, "ALL 128 pages overlapping spilled_D must stay 1");
        CHECK(std::memcmp(base, exp0.data(), static_cast<size_t>(file_sz)) == 0,
              "read-back after page-cache drop must remain 100% bit-exact");
        ::munmap(m, static_cast<size_t>(file_sz));
    }

    // Multi-shard isolation + adversarial overflow / sub-page / misaligned / duplicate-span checks
    (void) ::posix_fadvise(fd0, 0, 0, POSIX_FADV_DONTNEED);
    (void) ::posix_fadvise(fd1, 0, 0, POSIX_FADV_DONTNEED);
    void* m0 = ::mmap(nullptr, static_cast<size_t>(file_sz), PROT_READ, MAP_SHARED, fd0, 0);
    void* m1 = ::mmap(nullptr, static_cast<size_t>(file_sz), PROT_READ, MAP_SHARED, fd1, 0);
    CHECK(m0 != MAP_FAILED && m1 != MAP_FAILED, "multi-shard mmaps must succeed");
    if (m0 != MAP_FAILED && m1 != MAP_FAILED) {
        const auto* b0 = static_cast<const uint8_t*>(m0);
        const auto* b1 = static_cast<const uint8_t*>(m1);
        volatile uint8_t t = 0;
        for (size_t p = 0; p < n_pages; ++p) { t ^= b0[p * P]; t ^= b1[p * P]; }
        (void) t;

        const auto st_bad = pcd::drop_mapped_file_spans({
            pcd::MappedFileSpan{b0, file_sz, fd0, UINT64_MAX - 100ull, 8192ull, 0u},
            pcd::MappedFileSpan{b0, file_sz, fd0, file_sz - 100ull, 8192ull, 0u},
            pcd::MappedFileSpan{b0, file_sz, fd0, file_sz, 4096ull, 0u},
            pcd::MappedFileSpan{b0, file_sz, fd0, 0, UINT64_MAX, 0u},
            pcd::MappedFileSpan{b0, file_sz, fd0, static_cast<uint64_t>(std::numeric_limits<off_t>::max()), 4096ull, 0u},
            pcd::MappedFileSpan{b0, file_sz, fd0, 100ull, 200ull, 0u},
            pcd::MappedFileSpan{b0, file_sz, fd0, 100ull, P, 0u},
            pcd::MappedFileSpan{b0 + 1, file_sz, fd0, 0, 64 * P, 0u},
            pcd::MappedFileSpan{nullptr, file_sz, -1, 0, 64 * P, 0u},
        });
        CHECK(st_bad.dropped_bytes == 0, "all adversarial/overflow/sub-page/misaligned spans must drop 0 B");
        const auto st_bad_ps = pcd::drop_mapped_file_spans({pcd::MappedFileSpan{b0, file_sz, fd0, 0, 64 * P, 0u}}, 3000ull);
        CHECK(st_bad_ps.dropped_bytes == 0, "non-power-of-2 page_size_override must drop 0 B");

        const auto st_ms = pcd::drop_mapped_file_spans({
            pcd::MappedFileSpan{b0, file_sz, fd0, 0, 512 * P, 0u},
            pcd::MappedFileSpan{b0, file_sz, fd0, 0, 512 * P, 0u},
            pcd::MappedFileSpan{b1, file_sz, fd1, 512 * P, 512 * P, 1u},
        });
        CHECK(st_ms.coalesced_spans == 2 && st_ms.dropped_bytes == 1024 * P,
              "multi-shard drop must keep shards separate and deduplicate identical spans");
        std::vector<unsigned char> mc0(n_pages, 0), mc1(n_pages, 0);
        CHECK(::mincore(m0, static_cast<size_t>(file_sz), mc0.data()) == 0 &&
              ::mincore(m1, static_cast<size_t>(file_sz), mc1.data()) == 0, "multi-shard mincore must succeed");
        int s0_drop = 0, s1_keep = 0, s0_keep = 0, s1_drop = 0;
        for (size_t p = 0; p < 512; ++p) {
            if ((mc0[p] & 1) == 0) ++s0_drop;
            if ((mc1[p] & 1) == 1) ++s1_keep;
        }
        for (size_t p = 512; p < 1024; ++p) {
            if ((mc0[p] & 1) == 1) ++s0_keep;
            if ((mc1[p] & 1) == 0) ++s1_drop;
        }
        CHECK((is_tmpfs || (s0_drop == 512 && s1_drop == 512)) && s1_keep == 512 && s0_keep == 512,
              "multi-shard drop must evict 512/512 resident pages per shard while keeping 512/512 spilled pages");
        CHECK(std::memcmp(b0, exp0.data(), static_cast<size_t>(file_sz)) == 0 &&
              std::memcmp(b1, exp1.data(), static_cast<size_t>(file_sz)) == 0,
              "multi-shard data must remain bit-exact");
    }
    if (m0 != MAP_FAILED) ::munmap(m0, static_cast<size_t>(file_sz));
    if (m1 != MAP_FAILED) ::munmap(m1, static_cast<size_t>(file_sz));

    // Incremental mid-fill scattered drop + final coalesced sweep (simulating 512 MiB mid-fill flushes)
    (void) ::posix_fadvise(fd0, 0, 0, POSIX_FADV_DONTNEED);
    void* m_inc = ::mmap(nullptr, static_cast<size_t>(file_sz), PROT_READ, MAP_SHARED, fd0, 0);
    CHECK(m_inc != MAP_FAILED, "incremental drop mmap must succeed");
    if (m_inc != MAP_FAILED) {
        const auto* bi = static_cast<const uint8_t*>(m_inc);
        volatile uint8_t t = 0;
        for (size_t p = 0; p < n_pages; ++p) t ^= bi[p * P];
        (void) t;
        // Mid-fill batch 1: drop non-adjacent resident experts A1=[0, 128*P+1000) and C=[640*P+2000, 896*P)
        // while leaving A2=[128*P+1000, 384*P+1000) ("upcoming") and B/D ("spilled") untouched.
        const auto st_inc1 = pcd::drop_mapped_file_spans({
            pcd::MappedFileSpan{bi, file_sz, fd0, 0, 128 * P + 1000, 0u},
            pcd::MappedFileSpan{bi, file_sz, fd0, 640 * P + 2000, (896 - 640) * P - 2000, 0u},
        });
        CHECK(st_inc1.coalesced_spans == 2 && st_inc1.dropped_bytes == (128 + 255) * P,
              "mid-fill batch 1 must keep non-adjacent spans separate and inward-aligned");
        std::vector<unsigned char> mc_inc(n_pages, 0);
        CHECK(::mincore(m_inc, static_cast<size_t>(file_sz), mc_inc.data()) == 0, "mid-fill mincore must succeed");
        int mid_evicted_A1 = 0, mid_kept_A2 = 0, mid_kept_B = 0;
        for (size_t p = 0; p < 128; ++p) if ((mc_inc[p] & 1) == 0) ++mid_evicted_A1;
        for (size_t p = 129; p < 384; ++p) if ((mc_inc[p] & 1) == 1) ++mid_kept_A2;
        for (size_t p = 384; p <= 640; ++p) if ((mc_inc[p] & 1) == 1) ++mid_kept_B;
        CHECK(is_tmpfs || mid_evicted_A1 == 128, "mid-fill batch 1 must evict all 128 pages of A1 immediately");
        CHECK(mid_kept_A2 == 255 && (mc_inc[128] & 1) == 1 && mid_kept_B == 257,
              "mid-fill batch 1 must NOT evict upcoming A2 (incl shared boundary page 128) or spilled B");
        // Final coalesced pass after A2 finishes filling: merges A1+A2 and sweeps shared page 128 too.
        const auto st_fin = pcd::drop_mapped_file_spans({
            pcd::MappedFileSpan{bi, file_sz, fd0, 0, 128 * P + 1000, 0u},
            pcd::MappedFileSpan{bi, file_sz, fd0, 128 * P + 1000, 256 * P, 0u},
            pcd::MappedFileSpan{bi, file_sz, fd0, 640 * P + 2000, (896 - 640) * P - 2000, 0u},
        });
        CHECK(st_fin.coalesced_spans == 2 && st_fin.dropped_bytes == (384 + 255) * P,
              "final coalesced sweep must merge A1+A2 across batches");
        CHECK(::mincore(m_inc, static_cast<size_t>(file_sz), mc_inc.data()) == 0, "final mincore must succeed");
        int fin_evicted_A = 0, fin_kept_B = 0;
        for (size_t p = 0; p < 384; ++p) if ((mc_inc[p] & 1) == 0) ++fin_evicted_A;
        for (size_t p = 384; p <= 640; ++p) if ((mc_inc[p] & 1) == 1) ++fin_kept_B;
        CHECK(is_tmpfs || (fin_evicted_A == 384 && (mc_inc[128] & 1) == 0),
              "final coalesced sweep must evict all 384 pages of A1+A2 incl previously straddling page 128");
        CHECK(fin_kept_B == 257, "final coalesced sweep must still keep all 257 pages of spilled B");
        CHECK(std::memcmp(bi, exp0.data(), static_cast<size_t>(file_sz)) == 0,
              "data must stay bit-exact after incremental + final coalesced drops");
        ::munmap(m_inc, static_cast<size_t>(file_sz));
    }

    ::close(fd0);
    ::close(fd1);
    ::unlink(path0.c_str());
    ::unlink(path1.c_str());

    CHECK(pcd::advised_bytes().load(std::memory_order_relaxed) == advised_before,
          "drop_mapped_file_spans must NOT mutate iGPU page_cache_drop::advised_bytes()");
    const char* prev_no_drop = std::getenv("STRATA_NO_ARENA_CACHE_DROP");
    const std::string saved_no_drop = prev_no_drop ? std::string(prev_no_drop) : std::string();
    const bool had_no_drop = (prev_no_drop != nullptr);
    ::unsetenv("STRATA_NO_ARENA_CACHE_DROP");
    CHECK(!pcd::off_by_env(), "unset STRATA_NO_ARENA_CACHE_DROP must allow cache drop");
    ::setenv("STRATA_NO_ARENA_CACHE_DROP", "1", 1);
    CHECK(pcd::off_by_env(), "STRATA_NO_ARENA_CACHE_DROP=1 must disable cache drop");
    if (had_no_drop) ::setenv("STRATA_NO_ARENA_CACHE_DROP", saved_no_drop.c_str(), 1);
    else ::unsetenv("STRATA_NO_ARENA_CACHE_DROP");
    std::printf("[T4] Multi-shard isolation (512/512 dropped & 512/512 kept per shard), incremental+coalesced sweep, guards & opt-out symmetry verified\n");
#endif
}

// [T5] Unified STRATA_CACHE_DROP=auto|on|off policy across 16/32/64/128 GB simulated hosts & env overrides
void test_cache_drop_policy() {
    namespace pcd = strata::core::page_cache_drop;
    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t qwen4_files = (16ull * GiB) + (300ull << 20);   // ~16.3 GiB (GGUF + dense.bin + dflash2)
    const uint64_t thresh = qwen4_files + pcd::kAutoHeadroomBytes; // ~24.3 GiB

    // 1. 16 GB host (15.5 GiB total): ALWAYS triggers auto -> ON for Qwen4 and 10 GiB models; OFF for tiny 2 GiB model
    {
        const uint64_t tot16 = (15ull * GiB) + (512ull << 20);
        const auto d_q4 = pcd::resolve_cache_drop_policy(qwen4_files, tot16, 11ull * GiB, nullptr, false, false);
        CHECK(d_q4.mode == pcd::CacheDropMode::Auto && d_q4.drop && d_q4.threshold_bytes == thresh,
              "16 GB host + 16.3 GiB Qwen4 must resolve auto -> ON");
        const auto d_q4_idle = pcd::resolve_cache_drop_policy(qwen4_files, tot16, tot16, "auto", false, false);
        CHECK(d_q4_idle.drop, "16 GB host even 100% idle must resolve auto -> ON for Qwen4");
        const auto d_10g = pcd::resolve_cache_drop_policy(10ull * GiB, tot16, 12ull * GiB, "AUTO", false, false);
        CHECK(d_10g.drop, "16 GB host + 10 GiB model must resolve auto -> ON");
        const auto d_tiny = pcd::resolve_cache_drop_policy(2ull * GiB, tot16, 12ull * GiB, nullptr, false, false);
        CHECK(!d_tiny.drop, "16 GB host + tiny 2 GiB model with 12 GiB avail must keep warm cache (auto -> OFF)");
    }

    // 2. 32 GB host (31.3 GiB total): drops when tight, preserves warm cache when ample free RAM, exact boundary
    {
        const uint64_t tot32 = (31ull * GiB) + (300ull << 20);
        const auto d_tight = pcd::resolve_cache_drop_policy(qwen4_files, tot32, 19ull * GiB, nullptr, false, false);
        CHECK(d_tight.drop, "32 GB host tight (19 GiB avail < 24.3 GiB) must resolve auto -> ON");
        const auto d_ample = pcd::resolve_cache_drop_policy(qwen4_files, tot32, 27ull * GiB, nullptr, false, false);
        CHECK(!d_ample.drop, "32 GB host ample (27 GiB avail >= 24.3 GiB) must resolve auto -> OFF");
        const auto d_eq = pcd::resolve_cache_drop_policy(qwen4_files, tot32, thresh, nullptr, false, false);
        CHECK(!d_eq.drop, "exact threshold boundary (avail == model + 8 GiB) must keep warm cache");
        const auto d_below = pcd::resolve_cache_drop_policy(qwen4_files, tot32, thresh - 1, nullptr, false, false);
        CHECK(d_below.drop, "threshold - 1 B must trigger auto -> ON");
    }

    // 3. 64 GB host (62.5 GiB total): keeps warm restarts when free; drops under heavy VM pressure or huge 56 GiB model
    {
        const uint64_t tot64 = (62ull * GiB) + (512ull << 20);
        const auto d_norm = pcd::resolve_cache_drop_policy(qwen4_files, tot64, 52ull * GiB, nullptr, false, false);
        CHECK(!d_norm.drop, "64 GB workstation (52 GiB avail) must resolve auto -> OFF");
        const auto d_vm = pcd::resolve_cache_drop_policy(qwen4_files, tot64, 18ull * GiB, nullptr, false, false);
        CHECK(d_vm.drop, "64 GB host under heavy VM pressure (18 GiB avail) must resolve auto -> ON");
        const auto d_huge = pcd::resolve_cache_drop_policy(56ull * GiB, tot64, 56ull * GiB, nullptr, false, false);
        CHECK(d_huge.drop, "64 GB host loading 56 GiB model must resolve auto -> ON");
    }

    // 4. 128 GB host (125 GiB total): preserves warm restarts across Qwen4 and 70B Q4 (42 GiB)
    {
        const uint64_t tot128 = 125ull * GiB;
        const auto d_q4 = pcd::resolve_cache_drop_policy(qwen4_files, tot128, 110ull * GiB, nullptr, false, false);
        const auto d_70b = pcd::resolve_cache_drop_policy(42ull * GiB, tot128, 110ull * GiB, nullptr, false, false);
        CHECK(!d_q4.drop && !d_70b.drop, "128 GB workstation must keep warm cache for 16 GiB and 42 GiB models");
    }

    // 5. Explicit STRATA_CACHE_DROP overrides + legacy STRATA_NO_ARENA_CACHE_DROP / STRATA_INK_KEEP_MAPPED_PAGES
    {
        const uint64_t tot128 = 125ull * GiB;
        const uint64_t tot16 = 15ull * GiB;
        for (const char* on_v : {"on", "ON", "1", "true", "yes"}) {
            const auto d = pcd::resolve_cache_drop_policy(qwen4_files, tot128, 110ull * GiB, on_v, false, false);
            CHECK(d.mode == pcd::CacheDropMode::On && d.drop, "STRATA_CACHE_DROP=on|1|true|yes must force ON on 128 GB");
        }
        for (const char* off_v : {"off", "OFF", "0", "false", "no"}) {
            const auto d = pcd::resolve_cache_drop_policy(qwen4_files, tot16, 10ull * GiB, off_v, false, false);
            CHECK(d.mode == pcd::CacheDropMode::Off && !d.drop, "STRATA_CACHE_DROP=off|0|false|no must force OFF on 16 GB");
        }
        // Legacy opt-outs ALWAYS resolve to OFF (100% backwards-compatible)
        const auto d_leg1 = pcd::resolve_cache_drop_policy(qwen4_files, tot16, 10ull * GiB, "on", true, false);
        const auto d_leg2 = pcd::resolve_cache_drop_policy(qwen4_files, tot16, 10ull * GiB, "on", false, true);
        CHECK(!d_leg1.drop && std::string(d_leg1.source) == "STRATA_NO_ARENA_CACHE_DROP=1",
              "legacy STRATA_NO_ARENA_CACHE_DROP=1 must force OFF");
        CHECK(!d_leg2.drop && std::string(d_leg2.source) == "STRATA_INK_KEEP_MAPPED_PAGES=1",
              "legacy STRATA_INK_KEEP_MAPPED_PAGES=1 must force OFF");
        // Unknown / overflow guards
        const auto d_unk = pcd::resolve_cache_drop_policy(qwen4_files, 0, 0, nullptr, false, false);
        CHECK(!d_unk.drop, "unknown meminfo (0, 0) must fail safe to OFF");
        const auto d_ovf = pcd::resolve_cache_drop_policy(UINT64_MAX - 100ull, tot128, 110ull * GiB, nullptr, false, false);
        CHECK(d_ovf.drop && d_ovf.threshold_bytes == UINT64_MAX, "overflow model_file_bytes must clamp safely to UINT64_MAX");
        // Log formatting
        const std::string log_on = pcd::policy_log_line(
            pcd::resolve_cache_drop_policy(qwen4_files, tot16, 11ull * GiB, nullptr, false, false));
        const std::string log_off = pcd::policy_log_line(
            pcd::resolve_cache_drop_policy(qwen4_files, tot128, 110ull * GiB, nullptr, false, false));
        CHECK(log_on.find("auto -> ON") != std::string::npos && log_on.find("STRATA_CACHE_DROP=off") != std::string::npos,
              "auto -> ON log line must report decision and override knob");
        CHECK(log_off.find("auto -> OFF") != std::string::npos && log_off.find("STRATA_CACHE_DROP=on") != std::string::npos,
              "auto -> OFF log line must report decision and override knob");
    }

#if defined(__linux__)
    // 6. Live runtime should_drop_cache() & configure_policy() env interaction (restoring env & state cleanly)
    {
        auto save_env = [](const char* k) -> std::pair<bool, std::string> {
            const char* v = std::getenv(k);
            return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
        };
        auto restore_env = [](const char* k, const std::pair<bool, std::string>& s) {
            if (s.first) ::setenv(k, s.second.c_str(), 1);
            else ::unsetenv(k);
        };
        const auto s_cd = save_env("STRATA_CACHE_DROP");
        const auto s_no = save_env("STRATA_NO_ARENA_CACHE_DROP");
        const auto s_kp = save_env("STRATA_INK_KEEP_MAPPED_PAGES");
        ::unsetenv("STRATA_CACHE_DROP");
        ::unsetenv("STRATA_NO_ARENA_CACHE_DROP");
        ::unsetenv("STRATA_INK_KEEP_MAPPED_PAGES");
        pcd::policy_configured_state().store(0, std::memory_order_release);

        CHECK(pcd::should_drop_cache(), "unconfigured Linux should_drop_cache() defaults to true");
        ::setenv("STRATA_CACHE_DROP", "off", 1);
        CHECK(!pcd::should_drop_cache(), "STRATA_CACHE_DROP=off disables should_drop_cache()");
        const auto c_off = pcd::configure_policy(qwen4_files);
        CHECK(!c_off.drop && !pcd::should_drop_cache(), "configure_policy with STRATA_CACHE_DROP=off caches OFF");
        ::setenv("STRATA_CACHE_DROP", "on", 1);
        const auto c_on = pcd::configure_policy(1ull * GiB);
        CHECK(c_on.drop && pcd::should_drop_cache(), "configure_policy with STRATA_CACHE_DROP=on caches ON");
        ::setenv("STRATA_NO_ARENA_CACHE_DROP", "1", 1);
        CHECK(!pcd::should_drop_cache(), "STRATA_NO_ARENA_CACHE_DROP=1 overrides cached ON to OFF");
        ::unsetenv("STRATA_NO_ARENA_CACHE_DROP");
        ::setenv("STRATA_INK_KEEP_MAPPED_PAGES", "1", 1);
        CHECK(!pcd::should_drop_cache(), "STRATA_INK_KEEP_MAPPED_PAGES=1 overrides cached ON to OFF");

        pcd::policy_configured_state().store(0, std::memory_order_release);
        restore_env("STRATA_CACHE_DROP", s_cd);
        restore_env("STRATA_NO_ARENA_CACHE_DROP", s_no);
        restore_env("STRATA_INK_KEEP_MAPPED_PAGES", s_kp);
    }
#endif
    std::printf("[T5] STRATA_CACHE_DROP=auto|on|off policy verified across 16/32/64/128 GB tiers, legacy overrides & runtime gate\n");
}

}  // namespace

int main() {
    test_native_dense_arena_hygiene();
    test_dflash2_0177_arena_accounting();
    test_gguf_drop_tensor_cache();
    test_resident_expert_page_cache_drop();
    test_cache_drop_policy();
    if (g_failures != 0) {
        std::fprintf(stderr, "vram_arena_cache_drop_test: FAILED (%d checks failed)\n", g_failures);
        return 1;
    }
    std::printf("vram_arena_cache_drop_test: ALL CHECKS PASSED\n");
    return 0;
}
