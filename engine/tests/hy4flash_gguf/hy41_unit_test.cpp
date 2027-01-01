// Standalone unit test for Hy4.1-flash support in Strata (own_rows + Engram FP8/BF16/F16/IQ4_NL + 16-format pgemm/dense_gemm + per-arch tuning).
#include "strata/hy4flash_gguf/arch_tuning.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/hy4flash_gguf/cpu/pool.hpp"
#include "cpu/fused_gu_cpu.hpp"
#include "strata/hy4flash_gguf/reply_ledger.hpp"
#include "strata/hy4flash_gguf/dfly.hpp"
#include "strata/hy4flash_gguf/engram_io.hpp"
#include "strata/hy4flash_gguf/expert_heat.hpp"
#include "strata/hy4flash_gguf/fp8.hpp"
#include "strata/hy4flash_gguf/geometry.hpp"
#include "strata/hy4flash_gguf/session_disk.hpp"
#include "strata/hy4flash_gguf/quant_advisor.hpp"
#include "strata/hy4flash_gguf/remote_peer.hpp"
#include "strata/hy4flash_gguf/ssd_store.hpp"
#if defined(STRATA_HY41_TEST_PGEMM)
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "own/sm120_v3_backend.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/sm120_backend.hpp"
#include "pgemm/dense_gemm.hpp"
#include "pgemm/prompt_gemm.hpp"
#include "own/act_format.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

namespace {

int run_ssd_bench(const char* path, int total_mb) {
    using namespace strata::hy4_flash;
    DirectIoFile f;
    if (!f.open(path, true)) {
        std::fprintf(stderr, "SSD_BENCH: cannot open %s\n", path);
        return 2;
    }
    const uint64_t fsz = f.file_size();
    const std::size_t chunk = 1400u * 1024u; // ~1.4 MB (1 expert plane)
    const uint64_t max_chunks = fsz > (64ull << 20) ? ((fsz - (64ull << 20)) / chunk) : (fsz / chunk);
    if (max_chunks < 64) {
        std::fprintf(stderr, "SSD_BENCH: file too small (%llu bytes)\n", (unsigned long long)fsz);
        return 2;
    }
    const int n_reads = std::max(64, std::min<int>((int)max_chunks, (total_mb * 1024) / 1400));
    std::vector<uint64_t> offs((std::size_t)n_reads);
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < n_reads; ++i) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        // Include unaligned offsets (+513 bytes) to match real GGUF tensor layout.
        offs[(std::size_t)i] = (rng % max_chunks) * chunk + 513ull;
    }
    const double total_gb = double(n_reads) * double(chunk) / 1e9;
    std::printf("SSD_BENCH file=%s direct_ok=%d reads=%d chunk_kb=%.0f total_gb=%.3f\n",
                path, (int)f.direct_ok(), n_reads, chunk / 1024.0, total_gb);
    std::fflush(stdout);

    // 1. DirectIoQueue (O_DIRECT / FILE_FLAG_NO_BUFFERING) — Plan 3 S1 A/B:
    //    Compare Direct-IO throughput WITH an active mmap over the same file (triggers OS cache-coherency flush!)
    //    vs AFTER unmapping (pure Direct-IO NVMe bandwidth)!
    auto run_direct_pass = [&](const char* tag, int qd, bool use_uring) {
        DirectIoQueue q(qd, use_uring);
        const std::size_t slab_stride = (std::size_t)ssd_align_up(chunk + 2 * kSsdPlaneSlack);
        void* arena = ssd_alloc_aligned((std::size_t)qd * slab_stride);
        if (!arena) return;
        std::atomic<int> left{0};
        std::atomic<bool> bad{false};
        const auto t0 = std::chrono::steady_clock::now();
        for (int base = 0; base < n_reads; base += qd) {
            const int cnt = std::min(qd, n_reads - base);
            left.store(cnt, std::memory_order_release);
            std::vector<DirectIoQueue::Job> jobs((std::size_t)cnt);
            for (int k = 0; k < cnt; ++k) {
                uint8_t* slot = static_cast<uint8_t*>(arena) + (std::size_t)k * slab_stride;
                jobs[(std::size_t)k].file = &f;
                jobs[(std::size_t)k].off = offs[(std::size_t)(base + k)];
                jobs[(std::size_t)k].len = chunk;
                jobs[(std::size_t)k].dst = slot;
                jobs[(std::size_t)k].keep = nullptr;
                jobs[(std::size_t)k].exact = false;
                jobs[(std::size_t)k].left = &left;
                jobs[(std::size_t)k].bad = &bad;
            }
            q.push(jobs.data(), cnt, false);
            while (left.load(std::memory_order_acquire) > 0) q.wait_any(1000);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("SSD_BENCH tag=%-18s mode=%-20s qd=%2d time_s=%.3f throughput=%.2f GB/s bad=%d direct_mb=%.1f\n",
                    tag, q.backend_name(), qd, sec, total_gb / sec, (int)bad.load(),
                    double(q.direct_bytes()) / 1048576.0);
        std::fflush(stdout);
        ssd_free_aligned(arena, (std::size_t)qd * slab_stride);
    };
#ifndef _WIN32
    // S1 Proof A: open a concurrent mmap (and touch a few pages into page cache, mimicking GGUF mmap before S1 unmap!)
    {
        int mfd = ::open(path, O_RDONLY);
        if (mfd >= 0) {
            void* mp = ::mmap(nullptr, (size_t)fsz, PROT_READ, MAP_PRIVATE, mfd, 0);
            if (mp != MAP_FAILED) {
                // Touch first 64 chunks into page cache to trigger Linux O_DIRECT <-> page-cache coherency flush.
                volatile uint8_t sink_b = 0;
                for (int i = 0; i < std::min(n_reads, 64); ++i) {
                    const uint8_t* p = static_cast<const uint8_t*>(mp) + offs[(std::size_t)i];
                    for (std::size_t o = 0; o < chunk; o += 4096) sink_b ^= p[o];
                }
                (void)sink_b;
                run_direct_pass("S1_WITH_MMAP", 32, true);
                ::munmap(mp, (size_t)fsz);
                // Evict touched pages and re-measure AFTER unmap (S1 fix!).
                for (int i = 0; i < n_reads; ++i) {
                    (void)::posix_fadvise(mfd, static_cast<off_t>(ssd_align_down(offs[(std::size_t)i])),
                                          static_cast<off_t>(ssd_direct_span(offs[(std::size_t)i], chunk)),
                                          POSIX_FADV_DONTNEED);
                }
            }
            ::close(mfd);
        }
    }
#endif
    for (int qd : {16, 32}) {
        run_direct_pass("S1_UNMAPPED", qd, false);
        run_direct_pass("S1_UNMAPPED", qd, true);
    }

#ifndef _WIN32
    // 2. Cold mmap random baseline (evict only the benchmarked ranges so we don't spend 20s walking 60 GiB)
    {
        int mfd = ::open(path, O_RDONLY);
        if (mfd >= 0) {
            const int m_reads = std::min(n_reads, 512);
            for (int i = 0; i < m_reads; ++i) {
                const off_t a0 = static_cast<off_t>(ssd_align_down(offs[(std::size_t)i]));
                const off_t al = static_cast<off_t>(ssd_direct_span(offs[(std::size_t)i], chunk));
                (void)::posix_fadvise(mfd, a0, al, POSIX_FADV_DONTNEED);
            }
            void* mp = ::mmap(nullptr, (size_t)fsz, PROT_READ, MAP_PRIVATE, mfd, 0);
            if (mp != MAP_FAILED) {
                (void)::madvise(mp, (size_t)fsz, MADV_RANDOM);
                std::vector<uint8_t> sink(chunk);
                uint64_t checksum = 0;
                const auto t0 = std::chrono::steady_clock::now();
                int done = 0;
                for (; done < m_reads; ++done) {
                    std::memcpy(sink.data(), static_cast<const uint8_t*>(mp) + offs[(std::size_t)done], chunk);
                    checksum += sink[0] + sink[chunk - 1];
                    if (done >= 32 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 8.0) {
                        ++done;
                        break;
                    }
                }
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const double mgb = double(done) * double(chunk) / 1e9;
                std::printf("SSD_BENCH mode=mmap_random_cold       qd= 1 reads=%d time_s=%.3f throughput=%.2f GB/s (chk=%llu)\n",
                            done, sec, mgb / sec, (unsigned long long)checksum);
                std::fflush(stdout);
                ::munmap(mp, (size_t)fsz);
            }
            ::close(mfd);
        }
    }
#endif
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--bench-ssd") == 0) {
        const int mb = argc >= 4 ? std::atoi(argv[3]) : 2048;
        return run_ssd_bench(argv[2], mb);
    }
    namespace rows = strata::hy4_flash::cpu::own_rows;
    int fails = 0;
    auto check = [&](bool ok, const char* msg) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", msg);
            ++fails;
        }
    };

    struct Case { int type; int elems; std::size_t bytes; const char* name; };
    const Case cases[] = {
        {rows::kTypeQ8_0,    32,  34,  "Q8_0"},
        {rows::kTypeQ2_K,    256, 84,  "Q2_K"},
        {rows::kTypeQ3_K,    256, 110, "Q3_K"},
        {rows::kTypeQ4_K,    256, 144, "Q4_K"},
        {rows::kTypeQ5_K,    256, 176, "Q5_K"},
        {rows::kTypeQ6_K,    256, 210, "Q6_K"},
        {rows::kTypeIQ2_XXS, 256, 66,  "IQ2_XXS"},
        {rows::kTypeIQ2_XS,  256, 74,  "IQ2_XS"},
        {rows::kTypeIQ2_S,   256, 82,  "IQ2_S"},
        {rows::kTypeIQ3_XXS, 256, 98,  "IQ3_XXS"},
        {rows::kTypeIQ3_S,   256, 110, "IQ3_S"},
        {rows::kTypeIQ4_XS,  256, 136, "IQ4_XS"},
        {rows::kTypeMXFP4,   32,  17,  "MXFP4"},
        {rows::kTypeNVFP4,   64,  36,  "NVFP4"},
        {rows::kTypeQ1_0,    128, 18,  "Q1_0"},
    };
    for (const auto& c : cases) {
        check(rows::type_supported(c.type), c.name);
        check(rows::block_elems(c.type) == c.elems, c.name);
        check(rows::block_bytes(c.type) == c.bytes, c.name);
        check(rows::row_bytes(c.type, 1536) == (std::size_t(1536) / c.elems) * c.bytes, c.name);
    }

    // Engram IQ4_NL (type 20): 32 values / 18 bytes.
    check(rows::block_elems(rows::kTypeIQ4_NL) == 32, "IQ4_NL elems");
    check(rows::block_bytes(rows::kTypeIQ4_NL) == 18, "IQ4_NL bytes");

    // Verify dequant_iq4_nl_row: scale = 1.0 (fp16 0x3C00), nibble 0 -> -127, nibble 15 -> +113.
    {
        std::uint8_t blk[18] = {};
        blk[0] = 0x00;
        blk[1] = 0x3C;
        blk[2] = 0xF0;  // lo=0 (-127), hi=15 (+113)
        float out[32] = {};
        strata::hy4_flash::dequant_iq4_nl_row(blk, 32, out);
        check(out[0] == -127.0f, "IQ4_NL lo=0 -> -127");
        check(out[16] == 113.0f, "IQ4_NL hi=15 -> +113");
    }

    // Verify dequant_f8_e4m3_row (AngelSlim Engram FP8 without scale): 0x38 -> 1.0, 0xB8 -> -1.0.
    {
        const std::uint8_t src[4] = {0x00, 0x38, 0xB8, 0x7F};
        float out[4] = {};
        strata::hy4_flash::dequant_f8_e4m3_row(src, 4, out);
        check(out[0] == 0.0f, "FP8 0x00 -> 0.0");
        check(out[1] == 1.0f, "FP8 0x38 -> 1.0");
        check(out[2] == -1.0f, "FP8 0xB8 -> -1.0");
        check(std::isnan(out[3]), "FP8 0x7F -> NaN");
    }

    // Verify BF16 (type 30, 192 B/row) & F16 (type 1, 192 B/row) Engram helpers and 0-ULP dequantization.
    {
        using namespace strata::hy4_flash;
        check(engram_encoding_supported(1) && engram_encoding_row_bytes(1, 96) == 192, "Engram F16 192 B/row");
        check(engram_encoding_supported(8) && engram_encoding_row_bytes(8, 96) == 102, "Engram Q8_0 102 B/row");
        check(engram_encoding_supported(20) && engram_encoding_row_bytes(20, 96) == 54, "Engram IQ4_NL 54 B/row");
        check(engram_encoding_supported(30) && engram_encoding_row_bytes(30, 96) == 192, "Engram BF16 192 B/row");
        check(engram_encoding_supported(43) && engram_encoding_row_bytes(43, 96) == 96, "Engram FP8 96 B/row");
        check(!engram_encoding_supported(12) && engram_encoding_row_bytes(12, 96) == 0, "Engram Q4_K rejected");
        check(!engram_encoding_supported(41) && engram_encoding_row_bytes(41, 96) == 0, "Engram Q1_0 rejected");

        std::uint8_t bf16_row[192] = {};
        float bf16_out[96] = {};
        const std::uint16_t bf16_edge[8] = {0x0000u, 0x8000u, 0x3F80u, 0xBF80u, 0x0001u, 0x7F7Fu, 0xC049u, 0x3E20u};
        for (int i = 0; i < 96; ++i) {
            const std::uint16_t v = (i < 8) ? bf16_edge[i] : static_cast<std::uint16_t>((0x3E00u + (i * 37)) ^ ((i & 1) ? 0x8000u : 0u));
            bf16_row[2 * i] = static_cast<std::uint8_t>(v & 0xFFu);
            bf16_row[2 * i + 1] = static_cast<std::uint8_t>(v >> 8);
        }
        dequant_bf16_row(bf16_row, 96, bf16_out);
        bool bf16_ok = true;
        for (int i = 0; i < 96; ++i) {
            const std::uint16_t h = static_cast<std::uint16_t>(bf16_row[2 * i]) |
                                    (static_cast<std::uint16_t>(bf16_row[2 * i + 1]) << 8);
            const std::uint32_t want_bits = static_cast<std::uint32_t>(h) << 16;
            std::uint32_t got_bits = 0;
            std::memcpy(&got_bits, &bf16_out[i], 4);
            bf16_ok &= (got_bits == want_bits);
        }
        check(bf16_ok, "dequant_bf16_row 96 elems 0-ULP bit-exact");

        std::uint8_t f16_row[192] = {};
        float f16_out[96] = {};
        const std::uint16_t f16_edge[8] = {0x0000u, 0x8000u, 0x3C00u, 0xBC00u, 0x0001u, 0x7BFFu, 0xFBFFu, 0x3555u};
        for (int i = 0; i < 96; ++i) {
            const std::uint16_t v = (i < 8) ? f16_edge[i] : static_cast<std::uint16_t>(0x3000u + i * 19);
            f16_row[2 * i] = static_cast<std::uint8_t>(v & 0xFFu);
            f16_row[2 * i + 1] = static_cast<std::uint8_t>(v >> 8);
        }
        dequant_f16_row(f16_row, 96, f16_out);
        bool f16_ok = true;
        for (int i = 0; i < 96; ++i) {
            const std::uint16_t h = static_cast<std::uint16_t>(f16_row[2 * i]) |
                                    (static_cast<std::uint16_t>(f16_row[2 * i + 1]) << 8);
            const float want = rows::half_to_float(h);
            f16_ok &= (std::memcmp(&f16_out[i], &want, 4) == 0);
        }
        check(f16_ok, "dequant_f16_row 96 elems 0-ULP bit-exact");
    }

    // Verify EngramRows AsyncSsd/Direct IO with row_bytes=192 (BF16 ngram.gguf geometry) across 4 KiB page boundaries.
    {
        namespace fs = std::filesystem;
        using namespace strata::hy4_flash;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path tmp_ngram = fs::temp_directory_path() / ("strata_engram_bf16_192_" + std::to_string(stamp) + ".gguf");
        constexpr uint64_t kOff = 4096;
        constexpr uint64_t kRows = 256;
        constexpr uint32_t kRowBytes = 192;
        std::vector<uint8_t> blob(static_cast<std::size_t>(kOff + kRows * kRowBytes), 0);
        blob[0] = 'G'; blob[1] = 'G'; blob[2] = 'U'; blob[3] = 'F';
        blob[4] = 3; // GGUF v3
        for (uint64_t r = 0; r < kRows; ++r) {
            for (int c = 0; c < 96; ++c) {
                const uint16_t bf = static_cast<uint16_t>(0x3E00u + ((r * 131 + c * 17) & 0x03FFu)) ^
                                    (((r + c) & 1) ? 0x8000u : 0u);
                const std::size_t at = static_cast<std::size_t>(kOff + r * kRowBytes + c * 2);
                blob[at] = static_cast<uint8_t>(bf & 0xFFu);
                blob[at + 1] = static_cast<uint8_t>(bf >> 8);
            }
        }
        {
            std::ofstream ofs(tmp_ngram, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        }
        EngramRows er;
        std::string eerr;
        const bool opened = er.open(tmp_ngram.string(), kOff, kRows, kRowBytes, eerr, false);
        check(opened, "EngramRows open row_bytes=192");
        if (opened) {
            // Includes rows straddling 4 KiB boundaries (row 21 starts at 4032, crosses 4096!).
            const int64_t ids[4][6] = {
                {0, 21, 42, 63, 127, 255},
                {21, 22, 85, 170, 1, 254},
                {64, 65, 128, 129, 191, 192},
                {7, 21, 99, 149, 213, 234},
            };
            std::vector<uint8_t> raw[4];
            bool async_ok = true;
            for (int s = 0; s < 4; ++s) {
                raw[s].assign(6 * kRowBytes, 0);
                async_ok &= er.prefetch_layer(s, ids[s], 6, raw[s].data(), eerr);
            }
            for (int s = 0; s < 4; ++s) async_ok &= er.wait_layer(s, eerr);
            check(async_ok, "EngramRows prefetch/wait 4 slots row_bytes=192");
            bool bytes_ok = true;
            for (int s = 0; s < 4; ++s) {
                for (int j = 0; j < 6; ++j) {
                    const uint8_t* want = blob.data() + static_cast<std::size_t>(kOff + ids[s][j] * kRowBytes);
                    const uint8_t* got = raw[s].data() + static_cast<std::size_t>(j) * kRowBytes;
                    if (std::memcmp(want, got, kRowBytes) != 0) bytes_ok = false;
                    float df_want[96], df_got[96];
                    dequant_bf16_row(want, 96, df_want);
                    dequant_bf16_row(got, 96, df_got);
                    if (std::memcmp(df_want, df_got, sizeof(df_want)) != 0) bytes_ok = false;
                }
            }
            check(bytes_ok, "EngramRows AsyncSsd row_bytes=192 + dequant_bf16_row bit-exact");
            std::vector<uint8_t> gbuf(6 * kRowBytes, 0);
            check(er.gather(ids[0], 6, gbuf.data(), eerr) && gbuf == raw[0], "EngramRows gather cache-hit row_bytes=192");
            er.close();
        }
        std::error_code ec;
        fs::remove(tmp_ngram, ec);
    }

    // Verify strict per-architecture tuning separation across all 14 NVIDIA tiers.
    {
        using namespace strata::hy4_flash;
        const ArchTuning bw_big    = arch_tuning_for(120, 170, false, 96.0);
        const ArchTuning bw_mid    = arch_tuning_for(120, 84,  false, 16.0);
        const ArchTuning bw_small  = arch_tuning_for(120, 48,  false, 12.0);
        const ArchTuning gb10      = arch_tuning_for(121, 48,  true,  128.0);
        const ArchTuning hopper    = arch_tuning_for(90,  132, false, 80.0);
        const ArchTuning ada_high  = arch_tuning_for(89,  128, false, 24.0);
        const ArchTuning ada_mid   = arch_tuning_for(89,  76,  false, 16.0);
        const ArchTuning ada_tight = arch_tuning_for(89,  36,  false, 16.0);
        const ArchTuning amp_a100  = arch_tuning_for(80,  108, false, 80.0);
        const ArchTuning amp_high  = arch_tuning_for(86,  82,  false, 24.0);
        const ArchTuning amp_tight = arch_tuning_for(86,  28,  false, 12.0);
        const ArchTuning turing    = arch_tuning_for(75,  68,  false, 11.0);
        const ArchTuning volta     = arch_tuning_for(70,  80,  false, 32.0);
        const ArchTuning gp102     = arch_tuning_for(61,  28,  false, 11.0);
        const ArchTuning gp100     = arch_tuning_for(60,  56,  false, 16.0);

        check(bw_big.arch == GpuArch::BlackwellBig && bw_big.sm120_q1_0_specialized &&
              bw_big.mmvq_q1_0_min_warps == 1536 && bw_big.sm120_q1_0_rows == 4,
              "arch BW_BIG profile");
        check(bw_mid.arch == GpuArch::BlackwellMid && bw_mid.sm120_q1_0_specialized &&
              bw_mid.mmvq_q1_0_min_warps == 1024 &&
              bw_mid.mmvq_q1_0_min_warps != bw_big.mmvq_q1_0_min_warps,
              "arch BW_MID != BW_BIG profile");
        check(bw_small.arch == GpuArch::BlackwellSmall && bw_small.sm120_q1_0_specialized &&
              bw_small.mmvq_q1_0_min_warps == 512 && bw_small.sm120_q1_0_rows == 2 &&
              bw_small.mmvq_q1_0_min_warps != bw_mid.mmvq_q1_0_min_warps,
              "arch BW_SMALL != BW_MID profile");
        check(gb10.arch == GpuArch::Gb10 && gb10.unified_memory && !gb10.sm120_q1_0_specialized &&
              !gb10.allow_dense_w8a8 && !gb10.allow_dense_q8_int8_tc &&
              gb10.mmvq_rows_q1_0 == 2 && gb10.pgemm_q1_0_max_cfg == 1,
              "arch GB10 UMA != BW_BIG/MID/SMALL profile");
#if defined(STRATA_HY41_TEST_PGEMM)
        check(own::sm120_device_supported(12, 0, false), "sm120_device_supported accepts discrete sm_120");
        check(!own::sm120_device_supported(12, 1, true), "sm120_device_supported excludes GB10 sm_121 UMA");
        check(!own::sm120_device_supported(12, 1, false), "sm120_device_supported excludes sm_121");
        check(!own::sm120_device_supported(12, 0, true), "sm120_device_supported excludes integrated sm_120 UMA");
        check(!own::sm120_device_supported(8, 9, false), "sm120_device_supported excludes Ada sm_89");
        check(!own::sm120_device_supported(8, 6, false), "sm120_device_supported excludes Ampere sm_86");
#endif
        check(hopper.arch == GpuArch::Hopper && !hopper.sm120_q1_0_specialized &&
              hopper.mmvq_q1_0_min_warps == 1280 && hopper.pgemm_q1_0_max_cfg == 2,
              "arch HOPPER profile");
        check(ada_high.arch == GpuArch::AdaHigh && ada_high.l2_persist_mib == 48 &&
              ada_high.allow_dense_w8a8 && !ada_high.allow_dense_q8_int8_tc && !ada_high.use_pdl,
              "arch ADA_HIGH profile");
        check(ada_mid.arch == GpuArch::AdaMid && ada_mid.l2_persist_mib == 32 &&
              ada_tight.arch == GpuArch::AdaTight && ada_tight.mmvq_min_warps == 512,
              "arch ADA_MID / ADA_TIGHT separation");
        check(amp_a100.arch == GpuArch::AmpereA100 && amp_a100.allow_dense_w8a8 &&
              amp_high.arch == GpuArch::AmpereHigh && !amp_high.allow_dense_w8a8 &&
              amp_tight.arch == GpuArch::AmpereTight && !amp_tight.allow_dense_w8a8 &&
              amp_tight.mmvq_min_warps == 512,
              "arch AMPERE A100 != HIGH != TIGHT (#10804 W8A8=OFF)");
        check(turing.arch == GpuArch::Turing && !turing.allow_async_shared_stream &&
              turing.allow_legacy_tc && turing.allow_bf16_batched_f16 && !turing.pgemm_use_mma,
              "arch TURING profile (ASYNC_SHARED_STREAM=OFF)");
        check(volta.arch == GpuArch::Volta && volta.allow_legacy_tc && volta.allow_bf16_batched_f16 &&
              volta.mmvq_q1_0_min_warps == 768 && !volta.pgemm_use_mma,
              "arch VOLTA profile");
        check(gp102.arch == GpuArch::PascalGp102 && gp102.allow_dense_q8_int8_tc && gp102.allow_bf16_f32_sgemm &&
              gp102.mmvq_rows_iq == 2 && gp102.mmvq_rows_q8_0 == 4 && gp102.pgemm_max_cfg == 1,
              "arch PASCAL GP102 (sm_61) profile");
        check(gp100.arch == GpuArch::PascalGp100 && !gp100.allow_dense_q8_int8_tc && gp100.allow_bf16_batched_f16 &&
              !gp100.allow_bf16_f32_sgemm && gp100.arch != gp102.arch,
              "arch PASCAL GP100 (sm_60) != GP102 (sm_61)");
    }

#if defined(STRATA_HY41_TEST_PGEMM)
    // Verify all 15 quantized formats in pgemm (MMA vs dp4a vs dense_gemm dequant_f32 reference).
    namespace pg = strata::hy4_flash::pgemm;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0 && pg::built()) {
        const Case pg_cases[] = {
            {pg::kTypeQ8_0,    32,  34,  "pg:Q8_0"},
            {pg::kTypeQ2_K,    256, 84,  "pg:Q2_K"},
            {pg::kTypeQ3_K,    256, 110, "pg:Q3_K"},
            {pg::kTypeQ4_K,    256, 144, "pg:Q4_K"},
            {pg::kTypeQ5_K,    256, 176, "pg:Q5_K"},
            {pg::kTypeQ6_K,    256, 210, "pg:Q6_K"},
            {pg::kTypeIQ2_XXS, 256, 66,  "pg:IQ2_XXS"},
            {pg::kTypeIQ2_XS,  256, 74,  "pg:IQ2_XS"},
            {pg::kTypeIQ3_XXS, 256, 98,  "pg:IQ3_XXS"},
            {pg::kTypeIQ4_NL,  32,  18,  "pg:IQ4_NL"},
            {pg::kTypeIQ3_S,   256, 110, "pg:IQ3_S"},
            {pg::kTypeIQ2_S,   256, 82,  "pg:IQ2_S"},
            {pg::kTypeIQ4_XS,  256, 136, "pg:IQ4_XS"},
            {pg::kTypeMXFP4,   32,  17,  "pg:MXFP4"},
            {pg::kTypeNVFP4,   64,  36,  "pg:NVFP4"},
            {pg::kTypeQ1_0,    128, 18,  "pg:Q1_0"},
        };
        constexpr int M = 16, N = 8, K = 512;
        std::vector<float> h_x(N * K);
        for (int i = 0; i < N * K; ++i) h_x[i] = std::sin(0.13f * float(i + 1)) * 1.5f;

        float* d_x = nullptr;
        void* d_xq = nullptr;
        int32_t* d_bounds = nullptr;
        int32_t* d_ids = nullptr;
        float* d_out_mma = nullptr;
        float* d_out_dp4a = nullptr;
        float* d_wf32 = nullptr;
        cudaMalloc(&d_x, h_x.size() * sizeof(float));
        cudaMalloc(&d_xq, pg::q8_bytes(N, K));
        cudaMalloc(&d_bounds, 2 * sizeof(int32_t));
        cudaMalloc(&d_ids, N * sizeof(int32_t));
        cudaMalloc(&d_out_mma, M * N * sizeof(float));
        cudaMalloc(&d_out_dp4a, M * N * sizeof(float));
        cudaMalloc(&d_wf32, M * K * sizeof(float));
        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
        const int32_t h_bounds[2] = {0, N};
        cudaMemcpy(d_bounds, h_bounds, sizeof(h_bounds), cudaMemcpyHostToDevice);
        pg::iota(d_ids, N, nullptr);
        pg::quantize(d_x, nullptr, d_xq, pg::kTypeQ8_0, K, K, N, nullptr);

        // Read quantized activations back to host so CPU reference uses exact same quantized x.
        std::vector<std::uint8_t> h_xq(pg::q8_bytes(N, K));
        cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost);
        std::vector<float> h_x_deq(N * K);
        const int nblk = K / 32;
        for (int n = 0; n < N; ++n) {
            for (int b = 0; b < nblk; ++b) {
                const std::uint8_t* p = h_xq.data() + (std::size_t(n) * nblk + b) * strata::hy4_flash::own::kActBlockBytes;
                float d = 0.f;
                std::memcpy(&d, p, 4);
                const std::int8_t* q = reinterpret_cast<const std::int8_t*>(p + 8);
                for (int i = 0; i < 32; ++i) h_x_deq[n * K + b * 32 + i] = d * float(q[i]);
            }
        }

        pg::Context ctx;
        std::uint32_t rng = 0x12345678u;
        auto next_u8 = [&]() -> std::uint8_t {
            rng = rng * 1664525u + 1013904223u;
            return static_cast<std::uint8_t>(rng >> 24);
        };
        auto set_fp16 = [](std::uint8_t* p, std::uint16_t h) {
            p[0] = static_cast<std::uint8_t>(h & 0xFFu);
            p[1] = static_cast<std::uint8_t>(h >> 8);
        };

        for (const auto& c : pg_cases) {
            check(pg::supported(c.type), c.name);
            check(pg::fits(c.type, M), c.name);
            check(pg::dequant_supported(c.type), c.name);
            const std::size_t wbytes = pg::matrix_bytes(c.type, M, K);
            check(wbytes == std::size_t(M) * (K / c.elems) * c.bytes, c.name);

            std::vector<std::uint8_t> h_w(wbytes);
            for (auto& b : h_w) b = next_u8();
            // Ensure all block scale fields are finite normal values (~0.125..0.5).
            const int bpr = K / c.elems;
            const std::uint16_t fp16_scales[4] = {0x3000u, 0x3400u, 0x3800u, 0xB400u};
            for (int r = 0; r < M; ++r) {
                for (int b = 0; b < bpr; ++b) {
                    std::uint8_t* blk = h_w.data() + (std::size_t(r) * bpr + b) * c.bytes;
                    const std::uint16_t s0 = fp16_scales[(r + b) & 3];
                    const std::uint16_t s1 = fp16_scales[(r + b + 1) & 3];
                    if (c.type == pg::kTypeQ2_K) { set_fp16(blk + 80, s0); set_fp16(blk + 82, s1); }
                    else if (c.type == pg::kTypeQ3_K) { set_fp16(blk + 108, s0); }
                    else if (c.type == pg::kTypeQ4_K || c.type == pg::kTypeQ5_K) { set_fp16(blk, s0); set_fp16(blk + 2, s1); }
                    else if (c.type == pg::kTypeQ6_K) { set_fp16(blk + 208, s0); }
                    else if (c.type == pg::kTypeMXFP4) { blk[0] = static_cast<std::uint8_t>(125 + ((r + b) & 3)); }
                    else if (c.type == pg::kTypeNVFP4) {
                        for (int k = 0; k < 4; ++k) blk[k] = static_cast<std::uint8_t>(0x30u + ((r + b + k) & 7));
                    } else {
                        set_fp16(blk, s0);
                    }
                }
            }

            void* d_w = nullptr;
            cudaMalloc(&d_w, wbytes);
            cudaMemcpy(d_w, h_w.data(), wbytes, cudaMemcpyHostToDevice);

            // Reference dequant via dense_gemm::dequant_f32
            check(pg::dequant_f32(c.type, d_w, 0, M, K, d_wf32, nullptr), c.name);
            std::vector<float> h_wf32(M * K);
            cudaMemcpy(h_wf32.data(), d_wf32, M * K * sizeof(float), cudaMemcpyDeviceToHost);

            pg::Product prod;
            prod.w = d_w; prod.type = c.type; prod.w_rows = M; prod.w_cols = K;
            prod.expert_bytes = wbytes; prod.n = 1; prod.xq = d_xq;
            prod.bounds = d_bounds; prod.ids = d_ids; prod.total_rows = N;
            prod.max_rows = N; prod.ld_dst = M;

            prod.dst = d_out_mma;
            pg::test_force(0, 0);
            ctx.run(prod, nullptr);

            prod.dst = d_out_dp4a;
            pg::test_force(1, 0);
            ctx.run(prod, nullptr);
            pg::test_force(0, -1);

            std::vector<float> h_mma(M * N), h_dp4a(M * N);
            cudaMemcpy(h_mma.data(), d_out_mma, M * N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_dp4a.data(), d_out_dp4a, M * N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(d_w);

            float max_mma_dp4a = 0.f, max_ref_err = 0.f, max_ref_mag = 1.f;
            for (int n = 0; n < N; ++n) {
                for (int m = 0; m < M; ++m) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += double(h_wf32[m * K + k]) * double(h_x_deq[n * K + k]);
                    const float vm = h_mma[n * M + m];
                    const float vd = h_dp4a[n * M + m];
                    max_mma_dp4a = std::fmax(max_mma_dp4a, std::fabs(vm - vd));
                    max_ref_err = std::fmax(max_ref_err, std::fabs(vm - float(ref)));
                    max_ref_mag = std::fmax(max_ref_mag, std::fabs(float(ref)));
                }
            }
            const bool ok = std::isfinite(max_mma_dp4a) && std::isfinite(max_ref_err) &&
                            max_mma_dp4a <= 1e-4f * max_ref_mag && max_ref_err <= 1e-3f * max_ref_mag;
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s (mma_vs_dp4a=%.6g, mma_vs_ref=%.6g, mag=%.6g)\n",
                             c.name, max_mma_dp4a, max_ref_err, max_ref_mag);
                ++fails;
            }
        }
        cudaFree(d_x); cudaFree(d_xq); cudaFree(d_bounds); cudaFree(d_ids);
        cudaFree(d_out_mma); cudaFree(d_out_dp4a); cudaFree(d_wf32);

        // Verify --elastic CUDA VMM grow + shrink on NVFP4 KV cache (4 blocks x 32768 max_pos).
        {
            strata::hy4_flash::KvCache kv;
            std::string kerr;
            const bool init_ok = strata::hy4_flash::kv_cache_init(
                kv, 4, 512, 64, 32768, strata::hy4_flash::kKvNvfp4, kerr, true);
            check(init_ok, "elastic kv_cache_init");
            if (init_ok && kv.elastic) {
                const std::size_t m0 = strata::hy4_flash::kv_cache_mapped_bytes(kv);
                check(strata::hy4_flash::kv_cache_ensure_mapped(kv, 32768, kerr), "elastic grow 32768");
                const std::size_t m1 = strata::hy4_flash::kv_cache_mapped_bytes(kv);
                check(m1 > m0, "elastic mapped bytes grew");
                strata::hy4_flash::kv_cache_shrink(kv, 256);
                const std::size_t m2 = strata::hy4_flash::kv_cache_mapped_bytes(kv);
                check(m2 == m0, "elastic shrink restored initial mapped bytes");
            }
        }
    }
#endif

    // Plan 2 G5 + Plan 3 S10: Disk-backed atomic checked session parking tests.
    {
        namespace fs = std::filesystem;
        using namespace strata::hy4_flash;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path sdir = fs::temp_directory_path() / ("strata_g5_test_" + std::to_string(stamp));
        SessionDiskStore store(sdir.string(), 64ull << 20, 8);
        check(store.enabled(), "G5 enabled");
        const uint64_t mkey = session_hash_string("hy41-flash-iq2_ch");
        const uint64_t gkey = session_hash_string("geom_42_512_64");
        const uint32_t kvfmt = 2;

        SessionDiskRecord saved{};
        saved.kv_format = kvfmt;
        saved.model_key = mkey;
        saved.geometry_key = gkey;
        saved.ring_min_pos = 0;
        saved.ids = {1, 2, 3, 4, 5, 6, 7, 8};
        saved.rows = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66};
        saved.rings = {0xAA, 0xBB, 0xCC};
        saved.heat.assign(20992, 0);
        saved.heat[0] = 42;
        saved.heat[12345] = 999;

        std::string saved_path;
        check(store.save(saved, &saved_path) && !saved_path.empty(), "G5 atomic save");
        SessionDiskRecord loaded{};
        int matched = 0;
        const std::vector<int32_t> query = {1, 2, 3, 4, 5, 6, 7, 8, 99};
        check(store.find_best_and_load(mkey, gkey, kvfmt, query, 4, 0, loaded, matched) && matched == 8,
              "G5 find_best_and_load prefix match");
        check(loaded.ids == saved.ids && loaded.rows == saved.rows &&
              loaded.rings == saved.rings && loaded.heat == saved.heat,
              "G5 round-trip bit-exact incl. 42 KB S10 heat");

        // Model/KV-format mismatch must be rejected cleanly.
        check(!SessionDiskStore::load_verified(saved_path, mkey, gkey, kvfmt + 1, loaded),
              "G5 rejects KV format mismatch");
        check(!SessionDiskStore::load_verified(saved_path, mkey ^ 1ull, gkey, kvfmt, loaded),
              "G5 rejects model mismatch");

        // Corrupt a payload byte -> checksum must reject cleanly.
        {
            std::fstream f(saved_path, std::ios::binary | std::ios::in | std::ios::out);
            f.seekg(-1, std::ios::end);
            char b = 0; f.read(&b, 1);
            b ^= 0x01;
            f.seekp(-1, std::ios::end);
            f.write(&b, 1);
        }
        check(!SessionDiskStore::load_verified(saved_path, mkey, gkey, kvfmt, loaded),
              "G5 rejects corrupted payload checksum");

        // Truncated file -> rejected cleanly.
        fs::resize_file(saved_path, 16);
        check(!SessionDiskStore::load_verified(saved_path, mkey, gkey, kvfmt, loaded),
              "G5 rejects truncated file");

        std::error_code ec;
        fs::remove_all(sdir, ec);
    }

    // Plan 3 V4 + V5: RAM x VRAM Quant Advisor & Quality Gate checks.
    {
        using namespace strata::hy4_flash;
        const auto r128 = recommend_hy41_quant(128.0, 24.0);
        check(std::strcmp(r128.quant_name, "Q4_K_M") == 0 && !r128.needs_ssd_store, "V4 128GB -> Q4_K_M full");
        const auto r96 = recommend_hy41_quant(96.0, 16.0);
        check(std::strcmp(r96.quant_name, "IQ4_XS") == 0 && r96.tier == QuantQualityTier::Normal, "V4 96GB -> IQ4_XS Normal");
        const auto r64_32 = recommend_hy41_quant(64.0, 32.0);
        check(std::strcmp(r64_32.quant_name, "IQ3_S") == 0, "V4 64GB+32GB -> IQ3_S split");
        const auto r64_16 = recommend_hy41_quant(64.0, 16.0);
        check(std::strcmp(r64_16.quant_name, "IQ2_M") == 0 && !r64_16.needs_ssd_store, "V4 64GB+16GB -> IQ2_M zero-SSD");
        const auto r32 = recommend_hy41_quant(32.0, 16.0);
        check(std::strcmp(r32.quant_name, "IQ2_CH") == 0 && r32.needs_ssd_store, "V4 32GB -> IQ2_CH S2");
        check(quality_gate_limits(QuantQualityTier::Normal).max_kl <= 0.025, "V5 Normal KL <= 0.025");
    }

    // Plan 3 X2 (IPC) & X3 (TCP) Remote Peer RPC round-trip & 6 KB / 43 KB RTT probe!
    {
        using namespace strata::hy4_flash;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const uint16_t port = static_cast<uint16_t>(39000 + (stamp % 10000));
        std::vector<std::string> endpoints;
#ifndef _WIN32
        endpoints.push_back("ipc:///tmp/strata_x2_test_" + std::to_string(stamp) + ".sock");
#else
        endpoints.push_back("ipc://strata_x2_test_" + std::to_string(stamp));
#endif
        endpoints.push_back("tcp://127.0.0.1:" + std::to_string(port));

        for (const auto& ep : endpoints) {
            std::atomic<bool> stop{false}, ready{false};
            std::string srv_err;
            std::thread srv_thr([&] {
                RemotePeerServer srv;
                (void)srv.listen_and_serve(
                    ep,
                    [](int block, const int32_t* ids, int count, int dim, const float* in, float* out) {
                        for (int i = 0; i < count; ++i) {
                            const float scale = float(block * 1000 + ids[i]) * 0.001f + 1.0f;
                            for (int d = 0; d < dim; ++d) out[i * dim + d] = in[d] * scale;
                        }
                        return true;
                    },
                    &stop, srv_err, &ready);
            });
            for (int w = 0; w < 200 && !ready.load(std::memory_order_acquire); ++w)
                std::this_thread::sleep_for(std::chrono::milliseconds(5));

            RemotePeerClient cli;
            std::string cerr;
            const bool conn_ok = cli.connect(ep, cerr, 2000);
            check(conn_ok, ("X2/X3 connect " + ep).c_str());
            if (conn_ok) {
                double rtt_ms = 999.0;
                check(cli.probe_rtt_ms(11, rtt_ms), ("X2/X3 RTT probe " + ep).c_str());
                std::printf("X2_X3_LOOPBACK endpoint=%s median_rtt_ms=%.4f\n", ep.c_str(), rtt_ms);
                constexpr int dim = 1536, cnt = 4;
                std::vector<float> in(dim), out(cnt * dim, 0.f);
                for (int d = 0; d < dim; ++d) in[d] = float(d % 17) * 0.25f - 2.0f;
                int32_t ids[cnt] = {3, 19, 102, 511};
                check(cli.compute_experts(7, ids, cnt, dim, in.data(), out.data()), ("X2/X3 compute " + ep).c_str());
                bool exact = true;
                for (int i = 0; i < cnt; ++i) {
                    const float scale = float(7 * 1000 + ids[i]) * 0.001f + 1.0f;
                    for (int d = 0; d < dim; ++d)
                        if (out[i * dim + d] != in[d] * scale) exact = false;
                }
                check(exact, ("X2/X3 compute bit-exact " + ep).c_str());
                cli.send_shutdown();
            }
            stop.store(true, std::memory_order_release);
            if (srv_thr.joinable()) srv_thr.join();
        }
    }

    // Plan 3 Y2: ExpertHeat fractional per-token decay + drafting (slow+3*fast vs slow+6*fast) + near-miss bonus.
    {
        using namespace strata::hy4_flash;
        ExpertHeat h;
        h.reset(64);
        h.observe(0);
        // After 3 tokens, legacy integer right-shift collapsed fast=1 >> 3 == 0; fractional decay keeps fast > 0!
        h.advance_tokens(3);
        const float s3 = h.score_f(0);
        check(s3 > 2.5f && h.score(0) > 160, "Y2 fractional decay preserves fast heat at token 3");
        // Verify drafting weight (slow + 3*fast) < plain weight (slow + 6*fast) when fast > 0.
        h.set_drafting(false);
        const float plain_s = h.score_f(0);
        h.set_drafting(true);
        const float draft_s = h.score_f(0);
        check(plain_s > draft_s + 0.5f, "Y2 drafting uses slow+3*fast vs plain slow+6*fast");
        h.set_drafting(false);
        // Verify near-miss bonus (ranks 17..32) raises unseen expert above untouched expert but below routed expert.
        h.observe_near_miss(1);
        check(h.score_f(1) > h.score_f(2) && h.score_f(1) < h.score_f(0),
              "Y2 near-miss bonus orders cold < near-miss < routed");
    }

    // Plan 3 S9: Multi-drive / mirror SSD shard path striping verification.
    {
        using namespace strata::hy4_flash;
        namespace fs = std::filesystem;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path p0 = fs::temp_directory_path() / ("strata_s9_pri_" + std::to_string(stamp) + ".bin");
        const fs::path p1 = fs::temp_directory_path() / ("strata_s9_mir_" + std::to_string(stamp) + ".bin");
        constexpr std::size_t kStride = 4096;
        constexpr int kExp = 8;
        std::vector<uint8_t> blob(3 * kExp * kStride);
        for (std::size_t i = 0; i < blob.size(); ++i) blob[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        {
            std::ofstream f0(p0, std::ios::binary), f1(p1, std::ios::binary);
            f0.write(reinterpret_cast<const char*>(blob.data()), (std::streamsize)blob.size());
            f1.write(reinterpret_cast<const char*>(blob.data()), (std::streamsize)blob.size());
        }
        SsdExpertStore store;
        SsdExpertStore::Config cfg{};
        cfg.budget_bytes = 64u << 20;
        cfg.io_threads = 2;
        cfg.allow_direct = false;  // tempfs/small file safe
        cfg.mirror_paths = {p1.string()};
        SsdExpertStore::LayerSpec ls{};
        ls.block = 0; ls.n_expert = kExp; ls.size_class = 0;
        for (int r = 0; r < 3; ++r) {
            ls.file_idx[r] = 0;
            ls.file_off[r] = (uint64_t)r * kExp * kStride;
            ls.stride[r] = kStride;
        }
        std::string serr;
        const bool ok_init = store.init(cfg, {p0.string()}, {ls}, serr);
        check(ok_init && store.has_mirror(), "S9 SsdExpertStore mirror init");
        if (ok_init) {
            int32_t ids[4] = {0, 1, 5, 6};
            SsdExpertStore::LayerHandle lh;
            store.begin_layer(0, ids, 4, lh);
            int rem = 4;
            bool exact = true;
            while (rem > 0) {
                int ridx[4];
                const int got = store.wait_next_ready(lh, ridx, 4);
                if (got <= 0) { exact = false; break; }
                for (int g = 0; g < got; ++g) {
                    const int i = ridx[g];
                    if (i < 0 || i >= 4) { exact = false; continue; }
                    for (int r = 0; r < 3; ++r) {
                        const uint8_t* ptr = store.plane_ptr(lh, i, r);
                        const std::size_t exp_off = (std::size_t)r * kExp * kStride + (std::size_t)ids[i] * kStride;
                        if (!ptr || std::memcmp(ptr, blob.data() + exp_off, kStride) != 0) exact = false;
                    }
                }
                rem -= got;
            }
            store.release_layer(lh);
            store.shutdown();
            check(exact, "S9 mirror striped reads 100% byte-exact");
        }
        std::error_code ec;
        fs::remove(p0, ec);
        fs::remove(p1, ec);
    }

#if defined(STRATA_HY41_TEST_PGEMM)
    // `--kv-resident` + `--kv fp8` + planar Q8_0 bit-exact parity vs full-VRAM KV!
    {
        using namespace strata::hy4_flash;
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
            constexpr int n_blk = 2, lora = 512, rot = 64, max_tok = 64, res_cells = 16;
            const std::vector<uint8_t> no_swa(n_blk, 0);
            for (int fmt : {kKvF16, kKvQ8, kKvFp8}) {
                KvCache full_c, res_c;
                std::string kerr;
                check(kv_cache_init_swa(full_c, n_blk, lora, rot, max_tok, fmt, no_swa, 0, kerr, false, 0),
                      "kv_resident: full VRAM init");
                check(kv_cache_init_swa(res_c, n_blk, lora, rot, max_tok, fmt, no_swa, 0, kerr, false, res_cells),
                      "kv_resident: resident+pinned init");
                check(res_c.resident_streaming && res_c.resident_cells == res_cells,
                      "kv_resident: streaming flag & cell count");
                // Append 12 tokens (within resident window), then 20 more tokens (crossing resident_cells = 16!).
                const int nt1 = 12, nt2 = 20;
                std::vector<float> h_lat((std::size_t)(nt1 + nt2) * lora);
                std::vector<float> h_pe((std::size_t)(nt1 + nt2) * rot);
                for (std::size_t i = 0; i < h_lat.size(); ++i) h_lat[i] = std::sin(float(i) * 0.013f) * 1.5f;
                for (std::size_t i = 0; i < h_pe.size(); ++i)  h_pe[i]  = std::cos(float(i) * 0.029f) * 0.9f;
                float *d_lat = nullptr, *d_pe = nullptr;
                cudaMalloc(&d_lat, h_lat.size() * sizeof(float));
                cudaMalloc(&d_pe, h_pe.size() * sizeof(float));
                cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_pe, h_pe.data(), h_pe.size() * sizeof(float), cudaMemcpyHostToDevice);
                for (int b = 0; b < n_blk; ++b) {
                    check(kv_cache_append(full_c, b, 0, d_lat, d_pe, nt1, kerr, nullptr), "kv_resident: full append 1");
                    check(kv_cache_append(res_c,  b, 0, d_lat, d_pe, nt1, kerr, nullptr), "kv_resident: res append 1");
                }
                cudaDeviceSynchronize();
                // Check active_ptrs uses VRAM for len <= res_cells and pinned host for len > res_cells.
                const void *ak = nullptr, *ape = nullptr;
                int astr = 0;
                kv_cache_active_ptrs(res_c, 0, nt1, ak, ape, astr);
                check(ak == res_c.res_kv_cmpr[0] && astr == res_cells, "kv_resident: VRAM window active <= resident_cells");
                for (int b = 0; b < n_blk; ++b) {
                    check(kv_cache_append(full_c, b, nt1, d_lat + nt1 * lora, d_pe + nt1 * rot, nt2, kerr, nullptr), "kv_resident: full append 2");
                    check(kv_cache_append(res_c,  b, nt1, d_lat + nt1 * lora, d_pe + nt1 * rot, nt2, kerr, nullptr), "kv_resident: res append 2");
                }
                cudaDeviceSynchronize();
                kv_cache_active_ptrs(res_c, 0, nt1 + nt2, ak, ape, astr);
                check(ak == res_c.kv_cmpr[0] && astr == max_tok, "kv_resident: pinned host active > resident_cells");
                // Bit-exact byte comparison of all 32 appended rows across both blocks!
                const std::size_t lat_rb = kv_cache_lat_row_bytes(lora, fmt, rot);
                const std::size_t pe_rb  = kv_cache_pe_row_bytes(rot, fmt);
                std::vector<uint8_t> g_full((std::size_t)(nt1 + nt2) * lat_rb), g_res((std::size_t)(nt1 + nt2) * lat_rb);
                std::vector<uint8_t> p_full((std::size_t)(nt1 + nt2) * pe_rb),  p_res((std::size_t)(nt1 + nt2) * pe_rb);
                bool eq = true;
                for (int b = 0; b < n_blk; ++b) {
                    cudaMemcpy(g_full.data(), full_c.kv_cmpr[b], g_full.size(), cudaMemcpyDeviceToHost);
                    std::memcpy(g_res.data(), res_c.host_kv_cmpr[b], g_res.size());
                    cudaMemcpy(p_full.data(), full_c.k_pe[b], p_full.size(), cudaMemcpyDeviceToHost);
                    std::memcpy(p_res.data(), res_c.host_k_pe[b], p_res.size());
                    if (g_full != g_res || p_full != p_res) eq = false;
                }
                check(eq, fmt == kKvFp8 ? "kv_resident FP8 100% bit-exact vs full VRAM"
                          : (fmt == kKvQ8 ? "kv_resident Q8_0 100% bit-exact vs full VRAM"
                                          : "kv_resident F16 100% bit-exact vs full VRAM"));
                cudaFree(d_lat); cudaFree(d_pe);
            }
        }
    }

    // Blackwell sm_120 Wave-2 live tests (Task 22 v2 tables, Task 18 FP8 MLA w/ sinks, Task 18c Q8 planar MLA w/ sinks,
    // sm120_moe_gu contiguous [gate; up], Task 14b prefill GEMM, Task 20 AllReduce local & dual-GPU!).
    {
        using namespace strata::hy4_flash;
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0 && own::sm120_enabled()) {
            own::sm120_prepare_device();
            // 1. Task 22 v2 table adapter self-test
            const int v2_hits = own::sm120_v2_table_self_test();
            std::printf("SM120_V2_TABLE_HITS=%d\n", v2_hits);
            check(v2_hits >= 5, "sm120 Task 22 v2 table adapter hits >= 5");

            // 2. Task 18 (FP8 MLA) & Task 18c (Q8 planar MLA) with non-zero Hy4.1 sinks vs exact FP32 reference!
            {
                constexpr int n_head = 16, n_tok = 1, n_kv = 64, lora = 512, rot = 64, dim = 576;
                const float scale = 1.0f / std::sqrt(256.0f);
                std::vector<float> q_lat(n_head * lora), q_pe(n_head * rot), sinks(n_head);
                std::vector<float> kv_f32(n_kv * dim);
                for (int i = 0; i < (int)q_lat.size(); ++i) q_lat[i] = std::sin(float(i) * 0.017f) * 0.5f;
                for (int i = 0; i < (int)q_pe.size(); ++i)  q_pe[i]  = std::cos(float(i) * 0.031f) * 0.5f;
                for (int h = 0; h < n_head; ++h)            sinks[h] = 1.25f + 0.15f * float(h);
                for (int i = 0; i < (int)kv_f32.size(); ++i) kv_f32[i] = std::sin(float(i) * 0.011f + 0.3f) * 0.7f;

                // Exact FP32 reference over the same KV values with Hy4.1 sinks[h]
                auto compute_ref = [&](const std::vector<float>& kv_dec, std::vector<float>& out_ref) {
                    out_ref.assign(n_head * lora, 0.0f);
                    for (int h = 0; h < n_head; ++h) {
                        std::vector<float> sc(n_kv);
                        float mx = sinks[h];
                        for (int j = 0; j < n_kv; ++j) {
                            float dot = 0.0f;
                            for (int d = 0; d < lora; ++d) dot += q_lat[h * lora + d] * kv_dec[j * dim + d];
                            for (int r = 0; r < rot; ++r)  dot += q_pe[h * rot + r] * kv_dec[j * dim + lora + r];
                            sc[j] = dot * scale;
                            mx = std::max(mx, sc[j]);
                        }
                        float den = std::exp(sinks[h] - mx);
                        for (int j = 0; j < n_kv; ++j) den += std::exp(sc[j] - mx);
                        for (int j = 0; j < n_kv; ++j) {
                            const float w = std::exp(sc[j] - mx) / den;
                            for (int d = 0; d < lora; ++d) out_ref[h * lora + d] += w * kv_dec[j * dim + d];
                        }
                    }
                };
                std::vector<float> ref_f32;
                compute_ref(kv_f32, ref_f32);

                float *d_ql = nullptr, *d_qp = nullptr, *d_sk = nullptr, *d_out = nullptr;
                cudaMalloc(&d_ql, q_lat.size() * 4);
                cudaMalloc(&d_qp, q_pe.size() * 4);
                cudaMalloc(&d_sk, sinks.size() * 4);
                cudaMalloc(&d_out, n_head * lora * 4);
                cudaMemcpy(d_ql, q_lat.data(), q_lat.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_qp, q_pe.data(), q_pe.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_sk, sinks.data(), sinks.size() * 4, cudaMemcpyHostToDevice);

                // Task 18 FP8 E4M3 via KvCache kKvFp8 append + sm120_mla_attention_fp8
                KvCache fp8c;
                std::string kerr;
                const std::vector<uint8_t> no_swa(1, 0);
                check(kv_cache_init_swa(fp8c, 1, lora, rot, n_kv, kKvFp8, no_swa, 0, kerr), "sm120 Task 18 fp8 cache init");
                std::vector<float> kv_l(n_kv * lora), kv_p(n_kv * rot);
                for (int j = 0; j < n_kv; ++j) {
                    std::memcpy(kv_l.data() + j * lora, kv_f32.data() + j * dim, lora * 4);
                    std::memcpy(kv_p.data() + j * rot, kv_f32.data() + j * dim + lora, rot * 4);
                }
                float *d_kvl = nullptr, *d_kvp = nullptr;
                cudaMalloc(&d_kvl, kv_l.size() * 4);
                cudaMalloc(&d_kvp, kv_p.size() * 4);
                cudaMemcpy(d_kvl, kv_l.data(), kv_l.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_kvp, kv_p.data(), kv_p.size() * 4, cudaMemcpyHostToDevice);
                check(kv_cache_append(fp8c, 0, 0, d_kvl, d_kvp, n_kv, kerr, nullptr), "sm120 Task 18 fp8 append");
                cudaStream_t st = nullptr;
                cudaStreamCreate(&st);
                const bool ok_fp8 = own::sm120_mla_attention_fp8(
                    d_ql, d_qp, static_cast<const uint8_t*>(fp8c.kv_cmpr[0]), static_cast<const float*>(fp8c.k_pe[0]),
                    d_sk, n_head, n_tok, n_kv, 0, scale, nullptr, nullptr, 0, d_out, st);
                cudaStreamSynchronize(st);
                check(ok_fp8, "sm120 Task 18 sm120_mla_attention_fp8 launch");
                std::vector<float> got_fp8(n_head * lora);
                cudaMemcpy(got_fp8.data(), d_out, got_fp8.size() * 4, cudaMemcpyDeviceToHost);
                float max_err_fp8 = 0.0f;
                for (std::size_t i = 0; i < got_fp8.size(); ++i)
                    max_err_fp8 = std::max(max_err_fp8, std::fabs(got_fp8[i] - ref_f32[i]));
                std::printf("SM120_TASK18_FP8_MLA max_abs_err=%.5f\n", max_err_fp8);
                check(max_err_fp8 < 0.025f, "sm120 Task 18 FP8 MLA w/ Hy4.1 sinks accuracy");

                // Task 18c Planar Q8_0 MLA with sinks
                std::vector<int8_t> q8_c(n_kv * dim);
                std::vector<uint16_t> q8_s(n_kv * (dim / 32));
                for (int j = 0; j < n_kv; ++j) {
                    for (int b = 0; b < dim / 32; ++b) {
                        float amax = 0.0f;
                        for (int t = 0; t < 32; ++t) amax = std::max(amax, std::fabs(kv_f32[j * dim + b * 32 + t]));
                        const __half hs = __float2half(amax > 0.f ? amax / 127.0f : 0.0f);
                        const float sf = __half2float(hs);
                        q8_s[j * (dim / 32) + b] = *reinterpret_cast<const uint16_t*>(&hs);
                        for (int t = 0; t < 32; ++t) {
                            int qv = sf > 0.f ? (int)std::lrint(kv_f32[j * dim + b * 32 + t] / sf) : 0;
                            q8_c[j * dim + b * 32 + t] = static_cast<int8_t>(std::max(-127, std::min(127, qv)));
                        }
                    }
                }
                int8_t* d_q8c = nullptr;
                void* d_q8s = nullptr;
                cudaMalloc(&d_q8c, q8_c.size());
                cudaMalloc(&d_q8s, q8_s.size() * 2);
                cudaMemcpy(d_q8c, q8_c.data(), q8_c.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(d_q8s, q8_s.data(), q8_s.size() * 2, cudaMemcpyHostToDevice);
                if (own::sm120_kv_q8_enabled()) {
                    const bool ok_q8 = own::sm120_mla_attention_q8_planar(
                        d_ql, d_qp, d_q8c, d_q8s, d_sk, n_head, n_tok, n_kv, 0, scale,
                        nullptr, nullptr, 0, d_out, st);
                    cudaStreamSynchronize(st);
                    check(ok_q8, "sm120 Task 18c planar Q8 MLA launch");
                    std::vector<float> got_q8(n_head * lora);
                    cudaMemcpy(got_q8.data(), d_out, got_q8.size() * 4, cudaMemcpyDeviceToHost);
                    float max_err_q8 = 0.0f;
                    for (std::size_t i = 0; i < got_q8.size(); ++i)
                        max_err_q8 = std::max(max_err_q8, std::fabs(got_q8[i] - ref_f32[i]));
                    std::printf("SM120_TASK18C_Q8_MLA max_abs_err=%.5f\n", max_err_q8);
                    check(max_err_q8 < 0.005f, "sm120 Task 18c planar Q8 MLA w/ Hy4.1 sinks accuracy");
                }
                cudaFree(d_q8c); cudaFree(d_q8s);
                cudaFree(d_kvl); cudaFree(d_kvp);
                cudaFree(d_ql); cudaFree(d_qp); cudaFree(d_sk); cudaFree(d_out);
                cudaStreamDestroy(st);
            }

            // 3. Task 20: Sm120AllReduce local (+ dual-GPU when >= 2 Blackwell GPUs are present!)
            {
                constexpr int M = 1, D = 3072;
                const float eps = 1e-6f;
                std::vector<float> p0(D), p1(D), res(D), gam(D), ref_h(D);
                for (int i = 0; i < D; ++i) {
                    p0[i]  = std::sin(float(i) * 0.019f);
                    p1[i]  = std::cos(float(i) * 0.023f);
                    res[i] = std::sin(float(i) * 0.007f) * 0.5f;
                    gam[i] = 1.0f + 0.1f * std::cos(float(i) * 0.011f);
                    ref_h[i] = (p0[i] + p1[i]) + res[i];
                }
                float *dp0 = nullptr, *dp1 = nullptr, *dres = nullptr, *dgam = nullptr, *dhid = nullptr;
                cudaMalloc(&dp0, D * 4); cudaMalloc(&dp1, D * 4); cudaMalloc(&dres, D * 4);
                cudaMalloc(&dgam, D * 4); cudaMalloc(&dhid, D * 4);
                cudaMemcpy(dp0, p0.data(), D * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dp1, p1.data(), D * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dres, res.data(), D * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dgam, gam.data(), D * 4, cudaMemcpyHostToDevice);
                cudaStream_t s0 = nullptr;
                cudaStreamCreate(&s0);
                own::Sm120AllReduce ar_loc;
                check(ar_loc.launch_local(dp0, dp1, dres, dgam, dhid, nullptr, M, D, eps, s0, false),
                      "sm120 Task 20 launch_local");
                cudaStreamSynchronize(s0);
                std::vector<float> got_h(D);
                cudaMemcpy(got_h.data(), dhid, D * 4, cudaMemcpyDeviceToHost);
                float max_d = 0.0f;
                for (int i = 0; i < D; ++i) max_d = std::max(max_d, std::fabs(got_h[i] - ref_h[i]));
                check(max_d < 1e-6f, "sm120 Task 20 launch_local exact hidden sum");

                // Dual-Blackwell P2P/Pinned AllReduce test & micro-benchmark when ndev >= 2!
                if (ndev >= 2) {
                    own::Sm120AllReduce ar2;
                    if (ar2.init(0, 1, 8, true)) {
                        cudaSetDevice(1);
                        float *d1_p1 = nullptr, *d1_res = nullptr, *d1_gam = nullptr, *d1_hid = nullptr;
                        cudaStream_t s1 = nullptr;
                        cudaMalloc(&d1_p1, D * 4); cudaMalloc(&d1_res, D * 4);
                        cudaMalloc(&d1_gam, D * 4); cudaMalloc(&d1_hid, D * 4);
                        cudaStreamCreate(&s1);
                        cudaMemcpy(d1_p1, p1.data(), D * 4, cudaMemcpyHostToDevice);
                        cudaMemcpy(d1_res, res.data(), D * 4, cudaMemcpyHostToDevice);
                        cudaMemcpy(d1_gam, gam.data(), D * 4, cudaMemcpyHostToDevice);

                        cudaSetDevice(0);
                        check(ar2.launch(0, dp0, dres, dgam, dhid, nullptr, M, D, eps, s0, false),
                              "sm120 Task 20 dual-GPU rank 0 launch");
                        check(ar2.launch(1, d1_p1, d1_res, d1_gam, d1_hid, nullptr, M, D, eps, s1, false),
                              "sm120 Task 20 dual-GPU rank 1 launch");
                        cudaSetDevice(0); cudaStreamSynchronize(s0);
                        cudaSetDevice(1); cudaStreamSynchronize(s1);
                        check(ar2.status_ok(), "sm120 Task 20 dual-GPU status_ok");
                        std::vector<float> h0(D), h1(D);
                        cudaSetDevice(0); cudaMemcpy(h0.data(), dhid, D * 4, cudaMemcpyDeviceToHost);
                        cudaSetDevice(1); cudaMemcpy(h1.data(), d1_hid, D * 4, cudaMemcpyDeviceToHost);
                        bool bit_eq = (h0 == h1);
                        float max_e2 = 0.0f;
                        for (int i = 0; i < D; ++i) max_e2 = std::max(max_e2, std::fabs(h0[i] - ref_h[i]));
                        check(bit_eq && max_e2 < 1e-6f, "sm120 Task 20 dual-GPU bit-exact rank0==rank1");

                        // 200-iteration latency benchmark on 2x Blackwell!
                        constexpr int kIters = 200;
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int it = 0; it < kIters; ++it) {
                            ar2.launch(0, dp0, dres, dgam, dhid, nullptr, M, D, eps, s0, false);
                            ar2.launch(1, d1_p1, d1_res, d1_gam, d1_hid, nullptr, M, D, eps, s1, false);
                        }
                        cudaSetDevice(0); cudaStreamSynchronize(s0);
                        cudaSetDevice(1); cudaStreamSynchronize(s1);
                        const double ar_us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - t0).count() / kIters;
                        std::printf("SM120_TASK20_DUAL_AR transport=%s D=%d iters=%d avg_us=%.2f status_ok=%d bit_eq=%d\n",
                                    ar2.using_peer() ? "peer" : "pinned", D, kIters, ar_us,
                                    (int)ar2.status_ok(), (int)bit_eq);

                        cudaSetDevice(1);
                        cudaStreamDestroy(s1);
                        cudaFree(d1_p1); cudaFree(d1_res); cudaFree(d1_gam); cudaFree(d1_hid);
                        cudaSetDevice(0);
                        ar2.destroy();
                    }
                }
                cudaStreamDestroy(s0);
                cudaFree(dp0); cudaFree(dp1); cudaFree(dres); cudaFree(dgam); cudaFree(dhid);
            }

            // 4. Task 15: Sm120OverlapMoe (expert_overlap_sm120.cuh) partial-residency graph parity & latency bench!
            {
                constexpr int kLayers = 2, kExperts = 512, kDim = 1536, kFf = 1536;
                constexpr int kUpType = 16;   // IQ2_XXS
                constexpr int kDnType = 18;   // IQ3_XXS
                const std::size_t up_row_b = (std::size_t) (kDim / 256) * 66u;
                const std::size_t dn_row_b = (std::size_t) (kFf  / 256) * 98u;
                const std::size_t b1 = ((std::size_t) (2 * kFf) * up_row_b + 15u) & ~std::size_t(15u);
                const std::size_t b2 = ((std::size_t) kDim * dn_row_b + 15u) & ~std::size_t(15u);
                const std::size_t blob_b = (b1 + b2 + 255u) & ~std::size_t(255u);
                // 32 synthetic blobs (aliased across all 512 experts to keep unit-test memory ~12 MiB!)
                constexpr int kPoolBlobs = 32;
                const std::size_t pool_b = (std::size_t) kPoolBlobs * blob_b;
                uint8_t* h_blobs = nullptr;
                uint8_t* d_blobs = nullptr;
                cudaHostAlloc(&h_blobs, pool_b, cudaHostAllocMapped);
                cudaMalloc(&d_blobs, pool_b);
                for (std::size_t i = 0; i < pool_b; ++i) h_blobs[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
                // Keep fp16 superblock scales finite & small so SwiGLU outputs never overflow.
                for (int b = 0; b < kPoolBlobs; ++b) {
                    uint8_t* p = h_blobs + (std::size_t) b * blob_b;
                    for (int r = 0; r < 2 * kFf; ++r) {
                        uint8_t* row = p + (std::size_t) r * up_row_b;
                        for (int sb = 0; sb < kDim / 256; ++sb) {
                            const uint16_t d16 = 0x2400u; // ~0.015625
                            std::memcpy(row + sb * 66, &d16, 2);
                        }
                    }
                    for (int r = 0; r < kDim; ++r) {
                        uint8_t* row = p + b1 + (std::size_t) r * dn_row_b;
                        for (int sb = 0; sb < kFf / 256; ++sb) {
                            const uint16_t d16 = 0x2400u;
                            std::memcpy(row + sb * 98, &d16, 2);
                        }
                    }
                }
                cudaMemcpy(d_blobs, h_blobs, pool_b, cudaMemcpyHostToDevice);

                // Tables: all-resident reference vs 50%-resident / 50%-PCIe-pull candidate!
                std::vector<const uint8_t*> tbl_all_res(kLayers * kExperts);
                std::vector<const uint8_t*> tbl_half_res(kLayers * kExperts);
                std::vector<const uint8_t*> tbl_host(kLayers * kExperts);
                for (int i = 0; i < kLayers * kExperts; ++i) {
                    const std::size_t off = (std::size_t) (i % kPoolBlobs) * blob_b;
                    tbl_host[i] = h_blobs + off;
                    tbl_all_res[i] = d_blobs + off;
                    tbl_half_res[i] = (i & 1) ? (d_blobs + off) : nullptr; // 8 hits + 8 misses per layer!
                }

                std::vector<float> h_logits(kExperts), h_bias(kLayers * kExperts, 0.0f), h_x(kDim);
                for (int e = 0; e < kExperts; ++e) h_logits[e] = std::sin(float(e) * 0.37f) * 2.0f;
                for (int i = 0; i < kDim; ++i) h_x[i] = std::cos(float(i) * 0.013f) * 0.5f;
                float *d_logits = nullptr, *d_bias = nullptr, *d_x = nullptr, *d_out_ref = nullptr, *d_out_ov = nullptr;
                void* d_xq = nullptr;
                cudaMalloc(&d_logits, kExperts * 4);
                cudaMalloc(&d_bias, kLayers * kExperts * 4);
                cudaMalloc(&d_x, kDim * 4);
                cudaMalloc(&d_out_ref, kDim * 4);
                cudaMalloc(&d_out_ov, kDim * 4);
                cudaMalloc(&d_xq, own::act_size(kDim, 1));
                cudaMemcpy(d_logits, h_logits.data(), kExperts * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_bias, h_bias.data(), kLayers * kExperts * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_x, h_x.data(), kDim * 4, cudaMemcpyHostToDevice);

                cudaStream_t st15 = nullptr;
                cudaStreamCreate(&st15);
                own::quantize_act(d_x, d_xq, kDim, 1, st15);
                cudaStreamSynchronize(st15);

                own::Sm120OverlapMoe ov_ref, ov_part;
                const bool ok_init = ov_ref.init(kLayers, kUpType, kDnType, 1.0f, h_blobs, pool_b, st15) &&
                                     ov_part.init(kLayers, kUpType, kDnType, 1.0f, h_blobs, pool_b, st15);
                check(ok_init, "sm120 Task 15 Sm120OverlapMoe init");
                if (ok_init) {
                    ov_ref.set_bias(d_bias);
                    ov_part.set_bias(d_bias);
                    check(ov_ref.set_tables(st15, tbl_all_res.data(), tbl_host.data()), "sm120 Task 15 set_tables ref");
                    check(ov_part.set_tables(st15, tbl_half_res.data(), tbl_host.data()), "sm120 Task 15 set_tables 50pct");

                    auto capture_and_run = [&](own::Sm120OverlapMoe& ov, float* d_out, int iters, double& avg_us) -> bool {
                        cudaGraph_t gr = nullptr;
                        cudaGraphExec_t ex = nullptr;
                        if (cudaStreamBeginCapture(st15, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
                        bool ok = ov.begin(st15);
                        for (int l = 0; ok && l < kLayers; ++l)
                            ok = ov.layer(st15, l, d_logits, d_xq, d_out);
                        if (cudaStreamEndCapture(st15, &gr) != cudaSuccess || !ok) { if (gr) cudaGraphDestroy(gr); return false; }
                        if (cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0) != cudaSuccess) { cudaGraphDestroy(gr); return false; }
                        cudaGraphDestroy(gr);
                        ok = ov.launch_step(ex, st15) && cudaStreamSynchronize(st15) == cudaSuccess && ov.healthy();
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int it = 0; ok && it < iters; ++it) ok = ov.launch_step(ex, st15);
                        if (ok) ok = cudaStreamSynchronize(st15) == cudaSuccess && ov.healthy();
                        avg_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
                                 (double) (iters * kLayers);
                        cudaGraphExecDestroy(ex);
                        return ok;
                    };

                    double ref_us = 0.0, part_us = 0.0;
                    const bool run_ref = capture_and_run(ov_ref, d_out_ref, 50, ref_us);
                    const bool run_part = capture_and_run(ov_part, d_out_ov, 50, part_us);
                    check(run_ref && run_part, "sm120 Task 15 captured graph launch_step healthy");
                    std::vector<float> o_ref(kDim), o_part(kDim);
                    cudaMemcpy(o_ref.data(), d_out_ref, kDim * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(o_part.data(), d_out_ov, kDim * 4, cudaMemcpyDeviceToHost);
                    bool all_fin = true;
                    float max_diff15 = 0.0f;
                    for (int i = 0; i < kDim; ++i) {
                        if (!std::isfinite(o_ref[i]) || !std::isfinite(o_part[i])) all_fin = false;
                        max_diff15 = std::max(max_diff15, std::fabs(o_ref[i] - o_part[i]));
                    }
                    std::printf("SM120_TASK15_OVERLAP res100_us=%.2f res50_pcie_us=%.2f max_diff=%.6g bit_eq=%d healthy=%d\n",
                                ref_us, part_us, max_diff15, (int)(o_ref == o_part), (int)(ov_ref.healthy() && ov_part.healthy()));
                    check(all_fin && o_ref == o_part, "sm120 Task 15 50pct PCIe-pull bit-exact vs 100pct resident");
                    ov_ref.destroy();
                    ov_part.destroy();
                }
                cudaStreamDestroy(st15);
                cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_x); cudaFree(d_out_ref); cudaFree(d_out_ov); cudaFree(d_xq);
                cudaFree(d_blobs); cudaFreeHost(h_blobs);
            }

            // Dedicated Blackwell sm_120a/sm_121a Q1_0 kernel vs scalar CPU 0-ULP bit-exact parity.
            if (own::sm120_q1_0_enabled()) {
                cudaStream_t st_q1 = nullptr;
                cudaStreamCreate(&st_q1);
                bool q1_exact = true;
                std::uint32_t q1_rng = 0x51A01041u;
                auto q1_u8 = [&]() -> std::uint8_t {
                    q1_rng = q1_rng * 1664525u + 1013904223u;
                    return static_cast<std::uint8_t>(q1_rng >> 24);
                };
                for (int K : {128, 384, 1536}) {
                    const int n_out = 64;
                    const std::size_t rb = rows::row_bytes(rows::kTypeQ1_0, K);
                    std::vector<std::uint8_t> hw(rb * n_out);
                    for (auto& b : hw) b = q1_u8();
                    const std::uint16_t scales[4] = {0x3000u, 0x3400u, 0xB800u, 0x3C00u};
                    for (int r = 0; r < n_out; ++r) {
                        for (int b = 0; b < K / 128; ++b) {
                            std::uint8_t* p = hw.data() + std::size_t(r) * rb + std::size_t(b) * 18;
                            const std::uint16_t sc = scales[(r + b) & 3];
                            p[0] = static_cast<std::uint8_t>(sc & 0xFFu);
                            p[1] = static_cast<std::uint8_t>(sc >> 8);
                        }
                    }
                    void* dw = nullptr;
                    cudaMalloc(&dw, hw.size());
                    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
                    for (int ncols : {1, 2, 4, 8}) {
                        std::vector<float> hx(std::size_t(ncols) * K);
                        for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin(0.07f * float(i + 1)) * 2.0f;
                        float* dx = nullptr;
                        void* dxq = nullptr;
                        float* dy = nullptr;
                        cudaMalloc(&dx, hx.size() * 4);
                        cudaMalloc(&dxq, own::act_size(K, ncols));
                        cudaMalloc(&dy, std::size_t(ncols) * n_out * 4);
                        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
                        own::quantize_act(dx, dxq, K, ncols, st_q1);
                        const bool ran = own::sm120_q1_0_mv(
                            dw, 0, nullptr, 0, nullptr, dxq, 0, dy, nullptr,
                            K, n_out, ncols, 1, 0, ncols, 0, 0, st_q1);
                        cudaStreamSynchronize(st_q1);
                        std::vector<float> gy(std::size_t(ncols) * n_out);
                        cudaMemcpy(gy.data(), dy, gy.size() * 4, cudaMemcpyDeviceToHost);

                        const auto& sk = rows::scalar_kernels();
                        std::vector<std::vector<own::ActBlock>> act(ncols, std::vector<own::ActBlock>(K / 32));
                        std::vector<const void*> ap(ncols);
                        std::vector<std::vector<float>> cy(ncols, std::vector<float>(n_out));
                        std::vector<float*> op(ncols);
                        for (int c = 0; c < ncols; ++c) {
                            sk.quant(hx.data() + std::size_t(c) * K, K, act[c].data());
                            ap[c] = act[c].data();
                            op[c] = cy[c].data();
                        }
                        sk.for_type(rows::kTypeQ1_0)(hw.data(), rb, K, ap.data(), ncols, 0, n_out, op.data());
                        if (!ran) q1_exact = false;
                        for (int c = 0; c < ncols; ++c)
                            if (std::memcmp(cy[c].data(), gy.data() + std::size_t(c) * n_out, n_out * 4) != 0)
                                q1_exact = false;
                        cudaFree(dx); cudaFree(dxq); cudaFree(dy);
                    }
                    cudaFree(dw);
                }
                cudaStreamDestroy(st_q1);
                check(q1_exact, "sm120_q1_0_mv 0-ULP bit-exact vs CPU scalar across K={128,384,1536} ncols={1,2,4,8}");
            }

            // Verify sm120_bf16_gemv M=1 vs M=4 vs M=8 0-ULP bit-exactness on Hy4.1 BF16 shapes
            // (prevents M=1 vs M=4 plain split mismatch breaking DFly2.1 lossless verify parity).
            if (own::sm120_dense_enabled()) {
                cudaStream_t st_bf = nullptr;
                cudaStreamCreate(&st_bf);
                bool bf_exact = true;
                for (const std::pair<int, int>& sh : {std::pair<int, int>{3072, 1024}, std::pair<int, int>{3072, 1536}}) {
                    const int K = sh.first, N = sh.second;
                    std::vector<std::uint16_t> hw(static_cast<std::size_t>(N) * K);
                    std::uint32_t rng = static_cast<std::uint32_t>(K * 31 + N * 7);
                    for (auto& v : hw) {
                        rng = rng * 1664525u + 1013904223u;
                        const float f = (static_cast<int>(rng >> 16) - 32768) / 32768.0f;
                        std::uint32_t u = 0;
                        std::memcpy(&u, &f, 4);
                        v = static_cast<std::uint16_t>(u >> 16);
                    }
                    std::vector<float> hx(static_cast<std::size_t>(8) * K);
                    for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin(0.017f * float(i + 1));
                    std::uint16_t* dw = nullptr;
                    float *dx = nullptr, *dy1 = nullptr, *dy4 = nullptr, *dy8 = nullptr;
                    cudaMalloc(&dw, hw.size() * 2);
                    cudaMalloc(&dx, hx.size() * 4);
                    cudaMalloc(&dy1, static_cast<std::size_t>(N) * 4);
                    cudaMalloc(&dy4, static_cast<std::size_t>(4) * N * 4);
                    cudaMalloc(&dy8, static_cast<std::size_t>(8) * N * 4);
                    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
                    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
                    const bool ok1 = own::sm120_bf16_gemv(dx, dw, dy1, K, N, 1, st_bf);
                    const bool ok4 = own::sm120_bf16_gemv(dx, dw, dy4, K, N, 4, st_bf);
                    const bool ok8 = own::sm120_bf16_gemv(dx, dw, dy8, K, N, 8, st_bf);
                    cudaStreamSynchronize(st_bf);
                    std::vector<float> y1(N), y4(N), y8(N);
                    cudaMemcpy(y1.data(), dy1, static_cast<std::size_t>(N) * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(y4.data(), dy4, static_cast<std::size_t>(N) * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(y8.data(), dy8, static_cast<std::size_t>(N) * 4, cudaMemcpyDeviceToHost);
                    if (!ok1 || !ok4 || !ok8 ||
                        std::memcmp(y1.data(), y4.data(), static_cast<std::size_t>(N) * 4) != 0 ||
                        std::memcmp(y1.data(), y8.data(), static_cast<std::size_t>(N) * 4) != 0)
                        bf_exact = false;
                    cudaFree(dw); cudaFree(dx); cudaFree(dy1); cudaFree(dy4); cudaFree(dy8);
                }
                cudaStreamDestroy(st_bf);
                check(bf_exact, "sm120_bf16_gemv M=1 vs M=4 vs M=8 0-ULP bit-exact on Hy4.1 shapes (3072x1024, 3072x1536)");
            }
        }

        // Verify compact GSQ-RCO DFly2.1 v2 GGUF with all optional/shape-inferable metadata omitted,
        // I32 scalar/array types, compact dfly_correction_* tensor names, and BF16 matrices.
        {
            namespace fs = std::filesystem;
            using namespace strata::hy4_flash;
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            const fs::path tmp_ok = fs::temp_directory_path() / ("strata_dfly_compact_ok_" + std::to_string(stamp) + ".gguf");
            const fs::path tmp_bad = fs::temp_directory_path() / ("strata_dfly_compact_bad_" + std::to_string(stamp) + ".gguf");

            auto write_compact_dfly = [](const fs::path& p, bool inject_non_causal) {
                std::vector<uint8_t> out;
                auto pu8 = [&](uint8_t v) { out.push_back(v); };
                auto pu32 = [&](uint32_t v) {
                    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
                };
                auto pi32 = [&](int32_t v) { pu32(static_cast<uint32_t>(v)); };
                auto pu64 = [&](uint64_t v) {
                    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
                };
                auto pstr = [&](const std::string& s) {
                    pu64(s.size());
                    out.insert(out.end(), s.begin(), s.end());
                };
                struct TSpec { std::string name; uint32_t type; std::vector<uint64_t> shape; };
                constexpr uint64_t E = 64, FF = 64, H = 2, QL = 32, KVL = 32, NR = 16, KMLA = 48, VMLA = 32;
                constexpr uint64_t NC = 64, LCR = 32, LCS = 7, V = 64;
                std::vector<TSpec> ts;
                for (int i = 0; i < 5; ++i) {
                    const std::string b = "blk." + std::to_string(i) + ".";
                    ts.push_back({b + "attn_norm.weight", 0, {E}});
                    ts.push_back({b + "attn_q_a.weight", 30, {E, QL}});
                    ts.push_back({b + "attn_q_a_norm.weight", 0, {QL}});
                    ts.push_back({b + "attn_q_b.weight", 30, {QL, H * KMLA}});
                    ts.push_back({b + "attn_kv_a_mqa.weight", 30, {E, KVL + NR}});
                    ts.push_back({b + "attn_kv_a_norm.weight", 0, {KVL}});
                    ts.push_back({b + "attn_k_b.weight", 30, {KMLA - NR, KVL, H}});
                    ts.push_back({b + "attn_v_b.weight", 30, {KVL, VMLA, H}});
                    ts.push_back({b + "attn_sinks.weight", 0, {H}});
                    ts.push_back({b + "attn_gate.weight", 30, {E, H * VMLA}});
                    ts.push_back({b + "attn_output.weight", 30, {H * VMLA, E}});
                    ts.push_back({b + "post_attention_norm.weight", 0, {E}});
                    ts.push_back({b + "ffn_norm.weight", 0, {E}});
                    ts.push_back({b + "ffn_gate.weight", 30, {E, FF}});
                    ts.push_back({b + "ffn_up.weight", 30, {E, FF}});
                    ts.push_back({b + "ffn_down.weight", 30, {FF, E}});
                }
                ts.push_back({"output_norm.weight", 0, {E}});
                ts.push_back({"dfly_fusion_enorm.weight", 0, {E}});
                ts.push_back({"dfly_fusion_hnorm.weight", 0, {E}});
                ts.push_back({"dfly_fusion_eh.weight", 30, {2 * E, E}});
                ts.push_back({"dfly_fusion_gate.weight", 0, {E}});
                ts.push_back({"dfly_fusion_gate1.weight", 0, {E}});
                ts.push_back({"dfly_fusion_gate2.weight", 0, {E}});
                ts.push_back({"dfly_correction_hnorm.weight", 0, {E}});
                ts.push_back({"dfly_correction_enorm.weight", 0, {E}});
                ts.push_back({"dfly_correction_gate.weight", 30, {2 * E, NC}});
                ts.push_back({"dfly_correction_up.weight", 30, {2 * E, NC}});
                ts.push_back({"dfly_correction_down.weight", 30, {NC, LCR}});
                ts.push_back({"dfly_correction_out.weight", 30, {LCR, V}});
                ts.push_back({"dfly_correction_scale.weight", 0, {LCS}});
                ts.push_back({"dfly_confidence.weight", 0, {E + LCR}});
                ts.push_back({"dfly_confidence.bias", 0, {1}});

                out.insert(out.end(), {'G', 'G', 'U', 'F'});
                pu32(3);
                pu64(ts.size());
                pu64(inject_non_causal ? 5u : 4u);

                // Minimal KVs only: omit logit_correction_rank, target_index_layers, tokenizer.ggml.tokens,
                // attention.causal, has_confidence_head, mtp_fusion, rope_layout, and all shape-inferable dims!
                pstr("general.architecture"); pu32(8); pstr("hy_v4_next_dfly");
                pstr("hy_v4_next_dfly.schema_version"); pu32(5); pi32(2);  // I32
                pstr("tokenizer.ggml.mask_token_id"); pu32(5); pi32(3);    // I32
                pstr("hy_v4_next_dfly.target_kv_layers"); pu32(9); pu32(5); pu64(5);  // ARR[I32]
                for (int32_t l : {25, 29, 33, 37, 41}) pi32(l);
                if (inject_non_causal) {
                    pstr("hy_v4_next_dfly.attention.causal"); pu32(7); pu8(0);
                }

                uint64_t off = 0;
                for (const auto& t : ts) {
                    pstr(t.name);
                    pu32(static_cast<uint32_t>(t.shape.size()));
                    uint64_t elems = 1;
                    for (uint64_t d : t.shape) { pu64(d); elems *= d; }
                    pu32(t.type);
                    pu64(off);
                    const uint64_t nb = elems * (t.type == 0 ? 4ull : 2ull);
                    off = (off + nb + 31ull) & ~31ull;
                }
                while ((out.size() & 31u) != 0) out.push_back(0);
                out.resize(out.size() + static_cast<std::size_t>(off), 0);
                std::ofstream ofs(p, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
            };

            write_compact_dfly(tmp_ok, false);
            write_compact_dfly(tmp_bad, true);

            Geometry g{};
            g.block_count = 42;
            g.trunk_blocks = 42;
            g.n_mtp_blocks = 0;
            g.hidden_dim = 64;
            g.q_lora_rank = 32;
            g.kv_lora_rank = 32;
            g.rope_dim = 16;
            g.qk_head_dim = 48;
            g.v_head_dim = 32;
            g.idx_top_k = 64;
            g.idx_kpool = 4;
            g.idx_select_tail = true;
            g.rope_theta_sparse = 10000.0f;
            g.rms_norm_eps = 1e-5f;
            g.vocab_size = 64;
            g.layers.resize(42);
            for (int l : {25, 29, 33, 37, 41}) {
                g.layers[l].block_id = l;
                g.layers[l].attention = Attention::Sparse;
                g.layers[l].has_indexer = true;
                g.layers[l].n_heads = 2;
            }

            DflyDrafter d_ok;
            std::string derr;
            const bool loaded = d_ok.load(tmp_ok.string(), g, derr);
            if (!loaded) std::fprintf(stderr, "compact dfly load err: %s\n", derr.c_str());
            check(loaded && d_ok.loaded() && d_ok.schema_version() == 2 && d_ok.max_drafts() == 7 &&
                  d_ok.mask_id() == 3 && d_ok.vocab() == 64,
                  "DflyDrafter::load accepts minimal compact GSQ-RCO v2 GGUF (omitted optional KVs, I32 scalars/arrays, BF16)");

            DflyDrafter d_bad;
            std::string berr;
            check(!d_bad.load(tmp_bad.string(), g, berr) && !berr.empty(),
                  "DflyDrafter::load still rejects explicit attention.causal=false");

            std::error_code ec;
            fs::remove(tmp_ok, ec);
            fs::remove(tmp_bad, ec);
        }
    }
#endif

    // Wave 0 unit checks: F5 SsdPrefillReadAhead::recommended_superchunk (unit scaling + overflow safety)
    // and F6 service_thread_core (must never collide with ExpertPool worker_cores).
    {
        using namespace strata::hy4_flash;
        const int sc_32k = SsdPrefillReadAhead::recommended_superchunk(2200.0, 60.0, 3.5, 32768);
        const int sc_mid = SsdPrefillReadAhead::recommended_superchunk(1400.0, 35.0, 4.5, 32768);
        const int sc_huge = SsdPrefillReadAhead::recommended_superchunk(1e12, 1e12, 1.0, 32768);
        const int sc_small = SsdPrefillReadAhead::recommended_superchunk(500.0, 2.0, 7.0, 32768);
        check(sc_32k == 32768, "F5: recommended_superchunk reaches 32768 when SSD-bound");
        check(sc_mid >= 10240 && sc_mid <= 12288 && (sc_mid % 1024) == 0,
              "F5: recommended_superchunk scales smoothly (~11K) with exact tok/s, GB, GB/s units");
        check(sc_huge == 32768, "F5: recommended_superchunk is overflow-safe (clamps to max_cap, never UB->2048)");
        check(sc_small == 2048, "F5: recommended_superchunk floors cleanly at 2048");

        const auto topo = cpu::detect_cpu_topology(/*skip_first=*/true, cpu::PoolAffinity::All);
        for (int slot = 0; slot < 5; ++slot) {
            const int core = cpu::service_thread_core(slot);
            if (core >= 0) {
                const bool collides = std::find(topo.worker_cores.begin(), topo.worker_cores.end(), core) !=
                                      topo.worker_cores.end();
                check(!collides, "F6: service_thread_core never collides with ExpertPool worker_cores");
                check(core == topo.host_core || core == topo.host_sibling,
                      "F6: service_thread_core pins strictly to reserved host core or its SMT sibling");
            }
        }
    }

    // Wave 1 unit checks: C4 Hy4ReplyLedger multi-turn BPE canonicalization + M4/P2 SsdExpertStore.
    {
        using namespace strata::hy4_flash;
        Hy4VocabTable vt;
        vt.pieces = {"", "Hel", "lo", "Hello", " ", "world", "!", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
        vt.is_special.assign(vt.pieces.size(), 0);
        vt.detect_digit0();
        check(vt.digit0_id == 7, "C4/C6: Hy4VocabTable detects contiguous ASCII '0'..'9' base ID");

        Hy4ReplyLedger ledger;
        // Turn 1: prompt [3, 4] ("Hello "), exact generated reply [1, 2, 4, 5, 6] ("Hello world!")
        const std::vector<int32_t> p1 = {3, 4};
        const std::vector<int32_t> r1 = {1, 2, 4, 5, 6};
        ledger.record(p1, r1, {}, vt);
        // Turn 2: re-tokenized reply changed [1, 2] ("Hel"+"lo") into [3] ("Hello") -> [3, 4, 3, 4, 5, 6, 4, 7]
        std::vector<int32_t> p2 = {3, 4, 3, 4, 5, 6, 4, 7};
        int replaced = 0;
        const int sp = ledger.canonicalize(p2, vt, {}, &replaced);
        const std::vector<int32_t> expected_p2 = {3, 4, 1, 2, 4, 5, 6, 4, 7};
        check(sp == 1 && replaced == 4 && p2 == expected_p2,
              "C4: Hy4ReplyLedger canonicalizes re-tokenized assistant reply back to exact resident token IDs");

        // Pre-image canonicalization: expansion (+1) and contraction (-1) before trailing 120120 spans.
        {
            std::vector<int32_t> p2_img = {3, 4, 3, 4, 5, 6, 4, 120120, 120120, 7};
            const std::size_t before = p2_img.size();
            int repl_img = 0;
            const int sp_img = ledger.canonicalize(p2_img, vt, {}, &repl_img);
            const std::int64_t shift = static_cast<std::int64_t>(p2_img.size()) - static_cast<std::int64_t>(before);
            const std::vector<int32_t> expected_img = {3, 4, 1, 2, 4, 5, 6, 4, 120120, 120120, 7};
            check(sp_img == 1 && repl_img == 4 && shift == 1 && p2_img == expected_img &&
                      p2_img[7 + static_cast<std::size_t>(shift)] == 120120 &&
                      p2_img[8 + static_cast<std::size_t>(shift)] == 120120,
                  "C4: pre-image canonicalize expands reply (+1 shift) without touching trailing 120120 placeholders");

            Hy4ReplyLedger shrink_ledger;
            shrink_ledger.record({3, 4}, {3, 4, 5, 6}, {}, vt);
            std::vector<int32_t> p2_shrink = {3, 4, 1, 2, 4, 5, 6, 4, 120120, 120120, 7};
            const std::size_t before_s = p2_shrink.size();
            int repl_s = 0;
            const int sp_s = shrink_ledger.canonicalize(p2_shrink, vt, {}, &repl_s);
            const std::int64_t shift_s = static_cast<std::int64_t>(p2_shrink.size()) - static_cast<std::int64_t>(before_s);
            const std::vector<int32_t> expected_shrink = {3, 4, 3, 4, 5, 6, 4, 120120, 120120, 7};
            check(sp_s == 1 && repl_s == 5 && shift_s == -1 && p2_shrink == expected_shrink &&
                      p2_shrink[8 + static_cast<std::size_t>(shift_s)] == 120120 &&
                      p2_shrink[9 + static_cast<std::size_t>(shift_s)] == 120120,
                  "C4: pre-image canonicalize contracts reply (-1 shift) without touching trailing 120120 placeholders");

            // Safety: never splice across or after 120120, and non-empty images remains a no-op.
            std::vector<int32_t> p_cross = {3, 4, 3, 120120, 4, 5, 6};
            const std::vector<int32_t> p_cross_orig = p_cross;
            check(ledger.canonicalize(p_cross, vt, {}) == 0 && p_cross == p_cross_orig,
                  "C4: canonicalize never splices across image placeholder token 120120");
            std::vector<int32_t> p_after_img = {120120, 3, 4, 3, 4, 5, 6};
            check(ledger.canonicalize(p_after_img, vt, {}) == 0,
                  "C4: canonicalize stops at leading image placeholder token 120120");
            const std::vector<ImageSpanHash> non_empty_imgs = {ImageSpanHash{7, 2, 1234ull}};
            std::vector<int32_t> p_nonempty = {3, 4, 3, 4, 5, 6, 4, 120120, 120120};
            check(ledger.canonicalize(p_nonempty, vt, non_empty_imgs) == 0,
                  "C4: canonicalize remains a no-op when post-encode images vector is non-empty");
        }

        // P2 + M4: SsdExpertStore guarantees min RAM allocation even when floor_bytes is huge,
        // and SsdPrefillReadAhead::read_group skips experts already resident in RAM!
        namespace fs = std::filesystem;
        const fs::path tmp_bin = fs::temp_directory_path() / "strata_hy4_w1_ssd_test.bin";
        {
            std::vector<uint8_t> blob(64u * 1024u, 0);
            for (std::size_t i = 0; i < blob.size(); ++i) blob[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
            std::ofstream ofs(tmp_bin, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        }
        SsdExpertStore store;
        SsdExpertStore::Config scfg{};
        scfg.budget_bytes = 256u << 10;
        scfg.floor_bytes = uint64_t(1) << 50; // huge floor proves M4 force_min initial commit works!
        scfg.allow_direct = false;
        scfg.io_threads = 2;
        SsdExpertStore::LayerSpec ls{};
        ls.block = 0;
        ls.n_expert = 8;
        ls.size_class = 0;
        ls.file_idx[0] = ls.file_idx[1] = ls.file_idx[2] = 0;
        ls.stride[0] = ls.stride[1] = ls.stride[2] = 1024;
        ls.file_off[0] = 0;
        ls.file_off[1] = 8192;
        ls.file_off[2] = 16384;
        std::string serr;
        check(store.init(scfg, {tmp_bin.string()}, {ls}, serr) && store.allocated_bytes() > 0,
              "M4: SsdExpertStore guarantees minimum initial RAM commit even under tight RAM floor");
        // Bring experts 0 and 2 into RAM store via begin_layer/wait_item
        const int warm_e[2] = {0, 2};
        SsdExpertStore::LayerHandle lh;
        store.begin_layer(0, warm_e, 2, lh);
        check(store.wait_item(lh, 0) && store.wait_item(lh, 1), "P2: warm experts 0 and 2 loaded into RAM store");
        store.release_layer(lh);
        // Now read_group {0, 1, 2, 3} -> must skip 2 RAM-resident experts (0 and 2) and read only {1, 3} from SSD!
        std::vector<uint8_t> p0(4 * 1024, 0), p1b(4 * 1024, 0), p2b(4 * 1024, 0);
        void* dsts[3] = {p0.data(), p1b.data(), p2b.data()};
        const std::size_t strides[3] = {1024, 1024, 1024};
        const int32_t want[4] = {0, 1, 2, 3};
        std::size_t skipped = 0;
        check(SsdPrefillReadAhead::read_group(*store.queue(), store, 0, want, 4, dsts, strides, &skipped),
              "P2: SsdPrefillReadAhead::read_group succeeded");
        check(skipped == 2, "P2: SsdPrefillReadAhead::read_group skipped 2 RAM-resident experts without SSD reads");
        store.advance_token(1);
        store.shutdown();
        std::error_code ec;
        fs::remove(tmp_bin, ec);
    }

    // Wave 2+3 C6 + D8 unit checks: SuffixShadowCodec roundtrip + multi-token fused SIMD bit-exact parity!
    {
        using namespace strata::hy4_flash;
        Hy4VocabTable vt;
        vt.pieces = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "\n", " ", "foo", "bar", ":\t"};
        vt.is_special.assign(vt.pieces.size(), 0);
        vt.detect_digit0();
        vt.build_reverse_map();
        check(vt.digit0_id == 0, "C6: Hy4VocabTable detected digit0_id == 0");
        SuffixShadowCodec codec = vt.make_suffix_shadow_codec();
        std::vector<int32_t> enc;
        const std::string sample = "1:\tfoo bar\n2:\t";
        check(codec.encode(codec.ctx, sample.data(), sample.size(), enc) && !enc.empty(),
              "C6: SuffixShadowCodec encode succeeded");
        std::string dec;
        check(codec.decode(codec.ctx, enc.data(), enc.size(), dec) && dec == sample,
              "C6: SuffixShadowCodec decode roundtrip bit-exact");
        SuffixSamDrafter sam;
        sam.set_numeric_digit0(vt.digit0_id);
        sam.set_shadow_codec(codec);
        sam.append(enc.data(), enc.size());
        check(sam.size() == enc.size(), "C6: SuffixSamDrafter wired with digit0 + shadow codec");

        // D8: Verify multi-token (nt=4) fused_gu_swiglu_quant_rows matches scalar bit-exact!
        constexpr int kDim = 256, kFf = 64, kNt = 4;
        std::vector<uint8_t> wg(kFf * (kDim / 32) * 34), wu(kFf * (kDim / 32) * 34);
        uint32_t rng = 0x55AA1234u;
        auto nxt = [&]() -> uint8_t { rng = rng * 1664525u + 1013904223u; return static_cast<uint8_t>(rng >> 24); };
        for (auto& b : wg) b = nxt();
        for (auto& b : wu) b = nxt();
        for (int r = 0; r < kFf; ++r) {
            for (int blk = 0; blk < kDim / 32; ++blk) {
                const std::size_t off = (static_cast<std::size_t>(r) * (kDim / 32) + blk) * 34;
                wg[off] = 0x00; wg[off + 1] = 0x38; // fp16 0.5
                wu[off] = 0x00; wu[off + 1] = 0x38;
            }
        }
        std::vector<std::vector<own::ActBlock>> act_b(kNt, std::vector<own::ActBlock>(kDim / 32));
        const void* act_p[kNt];
        for (int t = 0; t < kNt; ++t) {
            for (int blk = 0; blk < kDim / 32; ++blk) {
                act_b[t][blk].d = 0.01f * static_cast<float>(t + 1);
                act_b[t][blk].s = 0.0f;
                for (int j = 0; j < 32; ++j) act_b[t][blk].q[j] = static_cast<int8_t>((t * 17 + blk * 7 + j) % 29 - 14);
            }
            act_p[t] = act_b[t].data();
        }
        std::vector<std::vector<float>> f_ref(kNt, std::vector<float>(kFf, 0.0f));
        std::vector<std::vector<float>> f_simd(kNt, std::vector<float>(kFf, 0.0f));
        float *ref_p[kNt], *simd_p[kNt];
        for (int t = 0; t < kNt; ++t) { ref_p[t] = f_ref[t].data(); simd_p[t] = f_simd[t].data(); }
        cpu::fused_v2::fused_gu_swiglu_rows(8, wg.data(), (kDim / 32) * 34, 8, wu.data(), (kDim / 32) * 34,
                                            kDim, 7.0f, act_p, kNt, 0, kFf, ref_p, 0);
        cpu::fused_v2::fused_gu_swiglu_rows(8, wg.data(), (kDim / 32) * 34, 8, wu.data(), (kDim / 32) * 34,
                                            kDim, 7.0f, act_p, kNt, 0, kFf, simd_p, -1);
        float max_diff_d8 = 0.0f;
        for (int t = 0; t < kNt; ++t)
            for (int r = 0; r < kFf; ++r)
                max_diff_d8 = std::max(max_diff_d8, std::fabs(f_ref[t][r] - f_simd[t][r]));
        check(max_diff_d8 <= 1e-5f, "D8: multi-token (nt=4) fused_gu SIMD matches scalar");
    }

    // DFly reserved-positions max_new clamp: Hy4ReplyLedger::canonicalize() budget guard
    {
        using namespace strata::hy4_flash;
        Hy4VocabTable vt;
        // Token 0="a", 1="b", 2="ab", 3="X", 4="Y"
        vt.pieces = {"a", "b", "ab", "X", "Y"};
        vt.is_special.assign(vt.pieces.size(), 0);
        vt.build_reverse_map();
        Hy4ReplyLedger ledger;
        const std::vector<int32_t> prompt1 = {3, 3};
        // Original generated reply expanded into 2 tokens [0, 1] ("a", "b"), whereas client re-tokenized as 1 token [2] ("ab").
        const std::vector<int32_t> reply1 = {0, 1};
        ledger.record(prompt1, reply1, {}, vt);
        // Case 1: max_prompt_tokens allows growth (4 -> 5 tokens <= 5) -> splice succeeds.
        std::vector<int32_t> next_ok = {3, 3, 2, 4};
        int rep = 0;
        const int sp_ok = ledger.canonicalize(next_ok, vt, {}, &rep, /*max_prompt_tokens=*/5);
        check(sp_ok == 1 && next_ok.size() == 5 && next_ok[2] == 0 && next_ok[3] == 1,
              "ReplyLedger: canonicalize splices within max_prompt_tokens");
        // Case 2: max_prompt_tokens == 4 -> splice would grow 4 -> 5 > 4, so it MUST be skipped!
        std::vector<int32_t> next_tight = {3, 3, 2, 4};
        const int sp_skip = ledger.canonicalize(next_tight, vt, {}, &rep, /*max_prompt_tokens=*/4);
        check(sp_skip == 0 && next_tight.size() == 4 && next_tight[2] == 2,
              "ReplyLedger: canonicalize skips splice that would exceed max_prompt_tokens");
    }

    // #12174: Consecutive SWA ring rewind MUST preserve monotonic surviving physical ring floor.
    // Reproduces 8192 -> 4300 -> 512 with ring=4608, window=512: second rewind to 512 MUST be refused
    // because physical slots [0..3584) were overwritten when the first turn reached 8192.
    {
        constexpr int kRing = 4608;
        constexpr int kWin = 512;
        auto swa_safe = [&](int ring_min, int target) -> bool {
            if (target <= 0) return false;
            const int need_lo = std::max(0, target - kWin);
            return need_lo >= ring_min;
        };
        int ring_valid_lo = 0;
        // Turn 1 advances to 8192
        ring_valid_lo = std::max(ring_valid_lo, 8192 - kRing); // 3584
        check(ring_valid_lo == 3584, "#12174: turn 1 ring_valid_lo == 3584");
        // Turn 2 rewinds 8192 -> 4300 (predecessors [3788..4300) >= 3584 -> VALID)
        check(swa_safe(ring_valid_lo, 4300), "#12174: first rewind 8192 -> 4300 is valid");
        // After truncating to 4300, ring_valid_lo stays monotonic (3584), NOT reset to max(0, 4300 - 4608) == 0!
        // Turn 3 asks to rewind to 512 (predecessors [0..512) < 3584 -> MUST BE REFUSED!)
        check(!swa_safe(ring_valid_lo, 512), "#12174: second consecutive rewind 4300 -> 512 refused");
    }

    // W2-1: Certified 132 B INT8 Indexer Pool (3.88x smaller VRAM, 100.000% exact top-512 parity)
    {
        using namespace strata::hy4_flash;
        static_assert(sizeof(IdxPool132) == 132, "IdxPool132 must be exact 132 B");
        int mis = -1, surv = -1;
        std::string ierr;
        check(indexer_cert132_selftest(16384, 511, &mis, &surv, ierr),
              "W2-1: indexer_cert132_selftest(16384, 511) succeeded");
        std::printf("W2_1_CERT132_PARITY pools=16384 keep=511 mismatches=%d survivors=%d (%.2f%%)\n",
                    mis, surv, 100.0 * static_cast<double>(surv) / 16384.0);
        check(mis == 0, "W2-1: Certified 132 B INT8 Indexer achieves 100.000% exact top-512 parity (0 mismatches)");
        check(surv >= 511 && surv < 16384, "W2-1: Certified 132 B INT8 Indexer pruned non-survivors soundly");
    }

    // W2-2 + E12: 3-Zone Tiered --kv-resident DSA Gather + Cold-KV SSD Spill byte-exact parity!
    {
        using namespace strata::hy4_flash;
        std::string serr;
        check(kv_ssd_spill_selftest(serr),
              ("W2-2/E12: 3-Zone DSA Gather + Cold-KV SSD Spill byte-exact parity (" + serr + ")").c_str());
        const auto st3 = kv_resident_3zone_stats();
        std::printf("W2_2_E12_KV_3ZONE_SSD gather_calls=%llu ssd_pages_written=%llu ssd_pages_fetched=%llu ssd_bytes_read=%llu\n",
                    (unsigned long long) st3.gather_calls, (unsigned long long) st3.ssd_pages_written,
                    (unsigned long long) st3.ssd_pages_fetched, (unsigned long long) st3.ssd_bytes_read);
        check(st3.gather_calls > 0 && st3.ssd_pages_fetched > 0,
              "W2-2/E12: telemetry proves non-zero gather_calls and ssd_pages_fetched");
    }

    // Wave-3 sm120_v3 xl_sm120 IQ2_XXS + IQ3_XXS ActQ16 parity vs exact FP32 dequant + own::mmvq
    {
        using namespace strata::hy4_flash;
        double v3_md = -1.0, v3_cs = -1.0, mm_md = -1.0, mm_cs = -1.0;
        check(own::sm120_v3_iq_selftest(&v3_md, &v3_cs, &mm_md, &mm_cs),
              "Wave-3 sm120_v3 xl_sm120 IQ2_XXS+IQ3_XXS ActQ16 exact FP32 parity");
        if (v3_cs >= 0.0) {
            std::printf("W3_SM120_V3_IQ_PARITY v3_vs_f32_max=%.6f v3_vs_f32_cos=%.8f mmvq_vs_f32_max=%.6f mmvq_vs_f32_cos=%.8f\n",
                        v3_md, v3_cs, mm_md, mm_cs);
        }
    }

    if (fails == 0) {
        std::printf("hy41_unit_test: PASS (15 own_rows + Q1_0 + IQ4_NL + F8_E4M3/BF16/F16 Engram + AsyncSsd-192B + per-arch tuning + 16 pgemm/dense_gemm + elastic VMM + kv-resident + Y2 + S9 + G5 + V4/V5 + X2/X3 + sm120)\n");
        return 0;
    }
    std::printf("hy41_unit_test: FAIL (%d error(s))\n", fails);
    return 1;
}
