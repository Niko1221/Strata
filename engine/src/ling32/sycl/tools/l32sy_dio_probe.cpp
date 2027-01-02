// l32sy_dio_probe.cpp - O_DIRECT reads into Level Zero host (pinned) memory.   icpx -fsycl l32sy_dio_probe.cpp -o l32sy_dio_probe && ./l32sy_dio_probe FILE
#include <sycl/sycl.hpp>

#include <chrono>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

static void try_read(const char* what, int fd, void* buf, size_t n, off_t off) {
    errno = 0;
    const ssize_t got = pread(fd, buf, n, off);
    std::printf("  %-40s buf %p (%% 4096 = %zu, %% 65536 = %zu) len %zu off %lld -> %zd %s\n", what, buf, (size_t)((uintptr_t)buf % 4096), (size_t)((uintptr_t)buf % 65536), n, (long long)off, got, got < 0 ? std::strerror(errno) : "ok");
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 2;
    sycl::device dev{sycl::gpu_selector_v};
    sycl::context ctx{dev};
    const int fd = open(argv[1], O_RDONLY | O_DIRECT);
    std::printf("open O_DIRECT: fd %d %s\n", fd, fd < 0 ? std::strerror(errno) : "ok");
    if (fd < 0) return 1;
    for (size_t n : {size_t(4096), size_t(65536), size_t(1u << 20), size_t(8u << 20)}) {
        void* h0 = sycl::malloc_host(n + 4096, ctx);
        void* h1 = sycl::aligned_alloc_host(65536, n, ctx);
        void* d0 = sycl::malloc_device(n, dev, ctx);
        void* s0 = sycl::malloc_shared(n, dev, ctx);
        void* p0 = nullptr;
        if (posix_memalign(&p0, 65536, n)) p0 = nullptr;
        try_read("posix_memalign 64K", fd, p0, n, 0);
        try_read("malloc_host", fd, h0, n, 0);
        try_read("malloc_host +4096 aligned", fd, (char*)(((uintptr_t)h0 + 4095) & ~uintptr_t(4095)), n, 0);
        try_read("aligned_alloc_host 64K", fd, h1, n, 0);
        try_read("malloc_shared", fd, s0, n, 0);
        try_read("malloc_device (expected to fail)", fd, d0, n, 0);
        std::free(p0);
        sycl::free(h0, ctx); sycl::free(h1, ctx); sycl::free(d0, ctx); sycl::free(s0, ctx);
    }
    // ordinary memory imported for device copies (zeDriverImportExternalPointer): read speed of the copy, and does a kernel read it?
#if __has_include(<sycl/ext/oneapi/experimental/prepare_for_device_copy.hpp>)
    {
        sycl::queue q{ctx, dev, sycl::property_list{sycl::property::queue::in_order()}};
        const size_t N = 256ull << 20;
        void* pg = nullptr;
        if (posix_memalign(&pg, 65536, N)) return 1;
        std::memset(pg, 7, N);
        void* dv = sycl::malloc_device(N, dev, ctx);
        auto bw = [&](const char* what) {
            q.memcpy(dv, pg, N).wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 4; ++i) q.memcpy(dv, pg, N);
            q.wait();
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  H2D from ordinary memory %-22s %.1f GB/s\n", what, 4.0 * N / 1e9 / dt);
        };
        bw("(not imported)");
        try {
            sycl::ext::oneapi::experimental::prepare_for_device_copy(pg, N, q);
            std::printf("prepare_for_device_copy: ok\n");
            bw("(imported)");
            // O_DIRECT into the imported range
            try_read("imported posix_memalign O_DIRECT", fd, pg, 1 << 20, 0);
            sycl::ext::oneapi::experimental::release_from_device_copy(pg, q);
        } catch (const std::exception& ex) { std::printf("prepare_for_device_copy: %s\n", ex.what()); }
        sycl::free(dv, ctx);
        std::free(pg);
    }
#else
    std::printf("no prepare_for_device_copy header in this oneAPI\n");
#endif
    // a buffered read of the same memory
    const int fb = open(argv[1], O_RDONLY);
    void* h1 = sycl::aligned_alloc_host(65536, 1 << 20, ctx);
    std::printf("buffered:\n");
    try_read("aligned_alloc_host 64K (buffered)", fb, h1, 1 << 20, 0);
    return 0;
}
