// l32sy_probe.cpp - memory-limit and copy probe of a SYCL / Level Zero GPU (tier-store planning for Ling on Intel).
//   icpx -fsycl -O2 l32sy_probe.cpp -o l32sy_probe && ./l32sy_probe [max_host_gib] [max_dev_gib]
// Prints: device memory figures, the largest single malloc_device / malloc_host that succeeds (up to the caps), copy bandwidth from pinned and pageable memory,
// the "async copy from a pageable buffer that is reused before it runs" hazard, and kernel read bandwidth of malloc_host memory (zero copy).
#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using clk = std::chrono::steady_clock;
static double now() { return std::chrono::duration<double>(clk::now().time_since_epoch()).count(); }
static const double GiB = 1073741824.0;

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const size_t max_host = static_cast<size_t>((argc > 1 ? std::atof(argv[1]) : 8.0) * GiB);
    const bool allocs_only = std::getenv("L32SY_PROBE_ALLOCS_ONLY") != nullptr;
    const size_t max_dev = static_cast<size_t>((argc > 2 ? std::atof(argv[2]) : 8.0) * GiB);
    sycl::device dev{sycl::gpu_selector_v};
    sycl::context ctx{dev};
    sycl::queue q{ctx, dev, sycl::property_list{sycl::property::queue::in_order()}};
    std::printf("device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    std::printf("global_mem_size %.2f GiB, max_mem_alloc_size %.2f GiB\n", dev.get_info<sycl::info::device::global_mem_size>() / GiB, dev.get_info<sycl::info::device::max_mem_alloc_size>() / GiB);
    if (dev.has(sycl::aspect::ext_intel_free_memory)) std::printf("free memory %.2f GiB\n", dev.get_info<sycl::ext::intel::info::device::free_memory>() / GiB);
    for (const char* e : {"UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "SYCL_PI_LEVEL_ZERO_ENABLE_RELAXED_ALLOCATION_LIMITS", "NEOReadDebugKeys", "AllowUnrestrictedSize"})
        if (const char* v = std::getenv(e)) std::printf("env %s=%s\n", e, v);

    // ---- largest single allocations
    std::printf("-- malloc_device (single allocation)\n");
    for (double g : {1.0, 2.0, 3.0, 3.9, 4.0, 4.1, 6.0, 8.0, 10.0, 12.0, 16.0}) {
        const size_t n = static_cast<size_t>(g * GiB);
        if (n > max_dev) break;
        void* p = nullptr;
        std::printf("  %.1f GiB: allocating...\n", g);
        try { p = sycl::malloc_device(n, dev, ctx); } catch (const sycl::exception& ex) { std::printf("  %.1f GiB: exception %s\n", g, ex.what()); }
        if (!p) { std::printf("  %.1f GiB: FAIL\n", g); continue; }
        std::printf("  %.1f GiB: allocated, touching with a kernel...\n", g);
        // touch the first and the last bytes through a kernel (a >4 GiB buffer needs stateless addressing)
        unsigned char* b = static_cast<unsigned char*>(p);
        try {
            q.memset(b, 0x11, 64);
            q.memset(b + n - 64, 0x22, 64);
            q.parallel_for(sycl::range<1>(2), [=](sycl::id<1> i) { if (i[0] == 0) b[n - 1] = static_cast<unsigned char>(b[0] + 1); else b[1] = static_cast<unsigned char>(b[n - 2] + 1); });
            q.wait_and_throw();
            unsigned char h[2];
            q.memcpy(h, b + n - 1, 1).wait();
            q.memcpy(h + 1, b + 1, 1).wait();
            std::printf("  %.1f GiB: ok (kernel touch last byte -> 0x%02x, first+1 -> 0x%02x, want 0x12 0x23)\n", g, h[0], h[1]);
        } catch (const sycl::exception& ex) { std::printf("  %.1f GiB: allocated, kernel/copy failed: %s\n", g, ex.what()); }
        sycl::free(p, ctx);
    }
    std::printf("-- total device memory in many small allocations\n");
    {
        std::vector<void*> v;
        size_t tot = 0;
        const size_t piece = 512ull << 20;
        while (tot < max_dev) {
            void* p = nullptr;
            try { p = sycl::malloc_device(piece, dev, ctx); } catch (...) {}
            if (!p) break;
            v.push_back(p);
            tot += piece;
        }
        std::printf("  %zu x 512 MiB = %.2f GiB (cap %.1f GiB)\n", v.size(), tot / GiB, max_dev / GiB);
        for (void* p : v) sycl::free(p, ctx);
    }
    std::printf("-- malloc_host (single allocation)\n");
    for (double g : {0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0}) {
        const size_t n = static_cast<size_t>(g * GiB);
        if (n > max_host) break;
        void* p = nullptr;
        const double t0 = now();
        try { p = sycl::malloc_host(n, ctx); } catch (const sycl::exception& ex) { std::printf("  %.1f GiB: exception %s\n", g, ex.what()); }
        if (!p) { std::printf("  %.1f GiB: FAIL\n", g); continue; }
        const double t1 = now();
        std::memset(p, 0x5a, n);
        const double t2 = now();
        std::printf("  %.1f GiB: ok (alloc %.2f s, first touch %.2f s)\n", g, t1 - t0, t2 - t1);
        sycl::free(p, ctx);
    }

    if (allocs_only) return 0;
    // ---- copy bandwidth
    const size_t N = 512ull << 20;
    void* dbuf = sycl::malloc_device(N, dev, ctx);
    void* hpin = sycl::malloc_host(N, ctx);
    void* hpage = std::aligned_alloc(4096, N);
    std::memset(hpin, 1, N);
    std::memset(hpage, 2, N);
    auto bw = [&](const char* what, void* dst, const void* src) {
        q.memcpy(dst, src, N).wait();   // warm up
        const double t0 = now();
        for (int i = 0; i < 4; ++i) q.memcpy(dst, src, N);
        q.wait();
        std::printf("  %-34s %.1f GB/s\n", what, 4.0 * N / 1e9 / (now() - t0));
    };
    std::printf("-- copy bandwidth (512 MiB x 4)\n");
    bw("H2D pinned (malloc_host)", dbuf, hpin);
    bw("H2D pageable (aligned_alloc)", dbuf, hpage);
    bw("D2H pinned", hpin, dbuf);
    bw("D2H pageable", hpage, dbuf);

    // ---- hazard: an async copy from a pageable buffer that is reused before the copy runs
    std::printf("-- async copy from pageable memory, source reused right after the enqueue\n");
    {
        const size_t S = 4ull << 20;
        unsigned char* src = static_cast<unsigned char*>(std::aligned_alloc(4096, S));
        unsigned char* dst = static_cast<unsigned char*>(dbuf);
        unsigned char* spin_flag = sycl::malloc_device<unsigned char>(1, q);
        int bad_runs = 0;
        const int runs = 20;
        {
            const double ts = now();
            q.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
                unsigned long x = 1;
                for (long i = 0; i < 60000000; ++i) x = x * 6364136223846793005ull + 1442695040888963407ull;
                spin_flag[0] = static_cast<unsigned char>(x);
            });
            q.wait();
            std::printf("  (the busy kernel takes %.0f ms)\n", (now() - ts) * 1e3);
        }
        for (int r = 0; r < runs; ++r) {
            std::memset(src, 0xAA, S);
            // keep the queue busy so the copy runs late
            q.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
                unsigned long x = 1;
                for (long i = 0; i < 60000000; ++i) x = x * 6364136223846793005ull + 1442695040888963407ull;
                spin_flag[0] = static_cast<unsigned char>(x);
            });
            q.memcpy(dst, src, S);
            std::memset(src, 0x55, S);   // the caller reuses its buffer
            q.wait();
            std::vector<unsigned char> h(S);
            q.memcpy(h.data(), dst, S).wait();
            size_t aa = 0, five = 0;
            for (size_t i = 0; i < S; i += 4096) { aa += h[i] == 0xAA; five += h[i] == 0x55; }
            if (five) ++bad_runs;
            if (r < 3 || five) std::printf("  run %d: pages with the OLD data 0xAA %zu, with the REUSED data 0x55 %zu of %zu\n", r, aa, five, S / 4096);
        }
        std::printf("  hazard: %d of %d runs delivered the reused (wrong) bytes\n", bad_runs, runs);
        std::free(src);
        sycl::free(spin_flag, ctx);
    }

    // ---- kernel reads of host memory (zero copy)
    std::printf("-- kernel read of malloc_host memory (sum of 512 MiB)\n");
    {
        const size_t words = N / 8;
        unsigned long* hp = static_cast<unsigned long*>(hpin);
        for (size_t i = 0; i < words; ++i) hp[i] = i;
        unsigned long* out = sycl::malloc_device<unsigned long>(1, q);
        q.memset(out, 0, 8).wait();
        const size_t groups = 4096, wg = 256;
        double best = 0;
        unsigned long got = 0;
        for (int it = 0; it < 4; ++it) {
            q.memset(out, 0, 8).wait();
            const double t0 = now();
            q.parallel_for(sycl::nd_range<1>(groups * wg, wg), [=](sycl::nd_item<1> ni) {
                unsigned long s = 0;
                for (size_t i = ni.get_global_id(0); i < words; i += groups * wg) s += hp[i];
                sycl::atomic_ref<unsigned long, sycl::memory_order::relaxed, sycl::memory_scope::device> a(out[0]);
                a.fetch_add(s);
            });
            q.wait();
            const double dt = now() - t0;
            if (N / 1e9 / dt > best) best = N / 1e9 / dt;
            q.memcpy(&got, out, 8).wait();
        }
        const unsigned long want = static_cast<unsigned long>(words) * (words - 1) / 2;
        std::printf("  host-memory kernel read %.1f GB/s, sum %s\n", best, got == want ? "correct" : "WRONG");
        sycl::free(out, ctx);
    }
    sycl::free(dbuf, ctx);
    sycl::free(hpin, ctx);
    std::free(hpage);
    return 0;
}
