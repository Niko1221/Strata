// tests/core/uma_mem_test.cpp - the unified-memory credit: what a shared pool may be planned against
// (no GPU needed).  The failure it guards is the Jetson AGX Thor one (#4559): the engine reads its 23 GB pack,
// the kernel keeps it in the page cache, `cudaMemGetInfo` reports 2.5 GiB free of a 122 GiB pool, and four
// batch slots at a 32 K context are refused - on a machine with 97 GiB the kernel would hand right back.
#include "strata/core/uma_mem.hpp"

#include <cstdio>

using strata::core::uma_mem::credit_reclaimable;
using strata::core::uma_mem::mem_available_bytes;
using strata::core::uma_mem::kUnlimited;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static constexpr uint64_t GiB = 1ull << 30;

int main() {
    // 1. the Thor reading: a warm page cache, and the kernel's own estimate of what it can give back.
    {
        const auto c = credit_reclaimable(3ull * GiB / 1, 122ull * GiB, 97ull * GiB);
        std::printf("uma_mem_test: driver 3.0 GiB of 122 GiB, MemAvailable 97 GiB -> %.1f GiB (credited %d)\n",
                    (double) c.free_bytes / GiB, (int) c.credited);
        CHECK(c.credited);
        CHECK(c.free_bytes == 97ull * GiB);
    }
// 2. the credit never lowers anything, and an answer that is not bigger changes nothing.  (A discrete card never
//    reaches this call - the caller asks the device whether it is integrated first; what is checked here is that the
//    arithmetic cannot invent memory beyond the pool and cannot take the driver's figure away.)
    {
        const auto c = credit_reclaimable(24ull * GiB, 24ull * GiB, 22ull * GiB);
        CHECK(!c.credited);
        CHECK(c.free_bytes == 24ull * GiB);
        const auto d = credit_reclaimable(20ull * GiB, 122ull * GiB, 20ull * GiB);
        CHECK(!d.credited);
        CHECK(d.free_bytes == 20ull * GiB);
    }
    // 3. never above the pool: the kernel's estimate includes memory the pool cannot hold.
    {
        const auto c = credit_reclaimable(1ull * GiB, 122ull * GiB, 200ull * GiB);
        CHECK(c.credited);
        CHECK(c.free_bytes == 122ull * GiB);
    }
    // 4. a container's ceiling wins over the machine's: the cgroup's room bounds the credit.
    {
        const auto c = credit_reclaimable(2ull * GiB, 122ull * GiB, 97ull * GiB, 20ull * GiB);
        CHECK(c.credited);
        CHECK(c.free_bytes == 20ull * GiB);
        // ... and a ceiling tighter than the driver's own answer changes nothing
        const auto d = credit_reclaimable(10ull * GiB, 122ull * GiB, 97ull * GiB, 6ull * GiB);
        CHECK(!d.credited);
        CHECK(d.free_bytes == 10ull * GiB);
    }
    // 5. nothing read (no /proc/meminfo, or a kernel that does not report it): keep the driver's answer.
    {
        const auto c = credit_reclaimable(5ull * GiB, 122ull * GiB, 0);
        CHECK(!c.credited);
        CHECK(c.free_bytes == 5ull * GiB);
    }
    // 6. the host read itself, on the machine running the test.
    if (const uint64_t a = mem_available_bytes()) {
        std::printf("uma_mem_test: this machine reports %llu MiB available\n", (unsigned long long) (a / (1024 * 1024)));
        CHECK(a > 0);
    }

    if (fails) { std::printf("uma_mem_test: %d FAILED\n", fails); return 1; }
    std::printf("uma_mem_test: OK\n");
    return 0;
}
