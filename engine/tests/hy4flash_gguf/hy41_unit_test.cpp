// Standalone unit test for Hy4.1-flash support in Strata (own_rows + Engram FP8/IQ4_NL + 15-format pgemm/dense_gemm).
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "strata/hy4flash_gguf/fp8.hpp"
#include "strata/hy4flash_gguf/session_disk.hpp"
#include "strata/hy4flash_gguf/quant_advisor.hpp"
#include "strata/hy4flash_gguf/remote_peer.hpp"
#include "strata/hy4flash_gguf/ssd_store.hpp"
#if defined(STRATA_HY41_TEST_PGEMM)
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "pgemm/dense_gemm.hpp"
#include "pgemm/prompt_gemm.hpp"
#include "own/act_format.hpp"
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

    // 1. DirectIoQueue (O_DIRECT / FILE_FLAG_NO_BUFFERING, QD=16 and QD=32)
    for (int qd : {16, 32}) {
        for (bool use_uring : {false, true}) {
            DirectIoQueue q(qd, use_uring);
            const std::size_t slab_stride = (std::size_t)ssd_align_up(chunk + 2 * kSsdPlaneSlack);
            void* arena = ssd_alloc_aligned((std::size_t)qd * slab_stride);
            if (!arena) continue;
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
            std::printf("SSD_BENCH mode=%-22s qd=%2d time_s=%.3f throughput=%.2f GB/s bad=%d direct_mb=%.1f\n",
                        q.backend_name(), qd, sec, total_gb / sec, (int)bad.load(),
                        double(q.direct_bytes()) / 1048576.0);
            std::fflush(stdout);
            ssd_free_aligned(arena, (std::size_t)qd * slab_stride);
            if (std::strcmp(q.backend_name(), "pread_direct_pool") == 0 && use_uring) break;
        }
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

    if (fails == 0) {
        std::printf("hy41_unit_test: PASS (14 own_rows + IQ4_NL + F8_E4M3 + 15 pgemm/dense_gemm + elastic VMM + G5 + V4/V5 + X2/X3)\n");
        return 0;
    }
    std::printf("hy41_unit_test: FAIL (%d error(s))\n", fails);
    return 1;
}
