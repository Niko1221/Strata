#include "strata/core/conversation_memory.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace strata::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// #5697: evict_for_ram over a fake machine.  Four parked conversations of `entry` bytes; an eviction gives back `ratio` of
// its bytes to the reading (0: the C library keeps it).  The park needs `need` bytes above `floor`.
struct FakeRam {
    uint64_t avail;
    std::vector<size_t> parked;
    double ratio;
    std::optional<uint64_t> last;
    bool admit(uint64_t need, uint64_t floor) { last = avail; return conversation_memory_admit(last, need, floor); }
    size_t evict() {
        if (parked.empty()) return 0;
        const size_t b = parked.front();
        parked.erase(parked.begin());
        avail += (uint64_t) (b * ratio);
        return b;
    }
};
void evict_for_ram_cases() {
    constexpr uint64_t MiB = uint64_t(1) << 20, GiB = MiB << 10;
    const uint64_t floor = 2 * GiB, need = 3 * GiB;
    auto run = [&](FakeRam& m, size_t max) {
        return evict_for_ram([&] { return m.admit(need, floor); }, [&] { return m.last; }, [&] { return m.evict(); }, max);
    };
    {   // the memory comes back: evict until it fits, no further
        FakeRam m{4 * GiB, {GiB, GiB, GiB, GiB}, 1.0, {}};
        const EvictForRam r = run(m, 4);
        check(r.fits && r.evicted == 1 && !r.no_progress && m.parked.size() == 3, "memory that comes back: one eviction, it fits");
    }
    {   // #5697: the memory stays in the heap: one eviction shows nothing, the gate stops, three stay parked
        FakeRam m{4 * GiB, {GiB, GiB, GiB, GiB}, 0.0, {}};
        const EvictForRam r = run(m, 4);
        check(!r.fits && r.evicted == 1 && r.no_progress && m.parked.size() == 3,
              "memory that does not come back: one eviction, then the gate stops; three stay parked");
        // the loop it replaces (generate.cpp before #5697's fix) went on to the slot bound and emptied the cache
        FakeRam old{4 * GiB, {GiB, GiB, GiB, GiB}, 0.0, {}};
        bool fits = old.admit(need, floor);
        size_t evicted = 0;
        while (!fits && evicted < 4 && old.evict() > 0) { ++evicted; fits = old.admit(need, floor); }
        check(!fits && evicted == 4 && old.parked.empty(), "(the old loop: four evictions, an empty cache, refused anyway)");
    }
    {   // half comes back: progress, it goes on until it fits
        FakeRam m{4 * GiB, {GiB, GiB, GiB, GiB}, 0.6, {}};
        const EvictForRam r = run(m, 4);
        check(r.fits && r.evicted == 2 && m.parked.size() == 2, "most of it comes back: two evictions, it fits");
    }
    {   // already fits: nothing is evicted
        FakeRam m{8 * GiB, {GiB, GiB}, 0.0, {}};
        const EvictForRam r = run(m, 4);
        check(r.fits && r.evicted == 0 && m.parked.size() == 2, "a park that fits evicts nothing");
    }
    {   // small entries: a gain of 64 MiB or more counts as progress even under half (the reading moves in coarse steps)
        FakeRam m{4 * GiB + 700 * MiB, {200 * MiB, 200 * MiB, 200 * MiB, 200 * MiB}, 0.4, {}};
        const EvictForRam r = run(m, 4);
        check(r.evicted == 4 && !r.no_progress && !r.fits, "80 MiB back per 200 MiB entry is progress: all four go, still short");
    }
    {   // the slot bound and an empty cache end the loop as before
        FakeRam m{3 * GiB, {GiB, GiB}, 1.0, {}};
        const EvictForRam r = run(m, 1);
        check(!r.fits && r.evicted == 1 && m.parked.size() == 1, "max_evictions bounds the loop");
        FakeRam e{4 * GiB, {}, 1.0, {}};
        check(!run(e, 4).fits && e.parked.empty(), "nothing parked: refused, nothing to evict");
    }
    {   // #2253: short by more than every parked conversation holds: nothing is evicted, the four stay parked
        auto run2253 = [&](FakeRam& m) {
            return evict_for_ram([&] { return m.admit(need, floor); }, [&] { return m.last; }, [&] { return m.evict(); }, 4,
                                 need + floor, (uint64_t) 4 * GiB);
        };
        FakeRam m{512 * MiB, {GiB, GiB, GiB, GiB}, 1.0, {}};   // short by 4.5 GiB, 4 GiB parked
        const EvictForRam r = run2253(m);
        check(!r.fits && r.evicted == 0 && r.cannot_help && r.short_by == need + floor - 512 * MiB && m.parked.size() == 4,
              "#2253: a shortfall beyond what is parked evicts nothing");
        // the same machine through the loop without the check (base): all four go, refused anyway
        FakeRam old{512 * MiB, {GiB, GiB, GiB, GiB}, 1.0, {}};
        const EvictForRam o = run(old, 4);
        check(!o.fits && o.evicted == 4 && old.parked.empty() && !o.cannot_help, "(without the check: four evictions, an empty cache, refused)");
        // short by exactly what is parked: the evictions can make it, so they run
        FakeRam e{1 * GiB, {GiB, GiB, GiB, GiB}, 1.0, {}};
        const EvictForRam x = run2253(e);
        check(x.fits && x.evicted == 4 && !x.cannot_help, "#2253: short by exactly what is parked: all four go and it fits");
        // already fits: the check never runs
        FakeRam f{8 * GiB, {GiB}, 0.0, {}};
        check(run2253(f).fits && f.parked.size() == 1, "#2253: a park that fits evicts nothing and is not refused");
        // an unknown reading: no figure to compare, the old rule (evict, refuse) stands
        FakeRam u{512 * MiB, {GiB}, 1.0, {}};
        const EvictForRam ur = evict_for_ram([&] { u.last.reset(); return false; }, [&] { return u.last; }, [&] { return u.evict(); }, 4,
                                             need + floor, (uint64_t) 1 * GiB);
        check(!ur.cannot_help && ur.evicted == 1, "#2253: an unknown reading is not taken for a shortfall");
    }
    {   // #9664: make_room's victims are still with the SSD writer; their memory is back once each is written
        size_t settles = 0;
        // `writing`: the writer's images, given back one per settle() in order (false once none is left)
        auto run9664 = [&](FakeRam& m, std::vector<uint64_t> writing) {
            uint64_t evictable = 0, settling = 0;
            for (size_t b : m.parked) evictable += b;
            for (uint64_t b : writing) settling += b;
            return evict_for_ram([&] { return m.admit(need, floor); }, [&] { return m.last; }, [&] { return m.evict(); }, 4,
                                 need + floor, evictable, settling, [&, writing]() mutable {
                                     if (writing.empty()) return false;
                                     ++settles;
                                     m.avail += writing.front();
                                     writing.erase(writing.begin());
                                     return true;
                                 });
        };
        FakeRam m{4 * GiB, {}, 1.0, {}};   // short by 1 GiB, nothing parked, 1 GiB and 512 MiB being written
        const EvictForRam r = run9664(m, {GiB, 512 * MiB});
        check(r.fits && r.evicted == 0 && !r.cannot_help && settles == 1,
              "#9664: a shortfall the writer's bytes cover waits for the writer and fits");
        check(settles == 1, "#9664: it admits once the first image is back, without waiting for the second");
        settles = 0;
        FakeRam s{4 * GiB, {}, 1.0, {}};   // short by 1 GiB, 512 MiB being written: waiting cannot make it
        const EvictForRam x = run9664(s, {512 * MiB});
        check(!x.fits && x.cannot_help && x.short_by == GiB && settles == 0,
              "#9664: a shortfall beyond the writer's bytes is refused at once, without waiting");
        settles = 0;
        FakeRam e{4 * GiB, {GiB, GiB}, 1.0, {}};   // what is parked covers it: the eviction loop runs as before
        const EvictForRam y = run9664(e, {GiB});
        check(y.fits && y.evicted == 1 && settles == 0, "#9664: a shortfall the parked ones cover evicts as before");
        settles = 0;
        // short by 1.5 GiB, 1 GiB parked, 512 MiB being written: the writer's bytes first, then one eviction for the rest
        FakeRam w{3 * GiB + 512 * MiB, {GiB}, 1.0, {}};
        const EvictForRam z = run9664(w, {512 * MiB});
        check(z.fits && z.evicted == 1 && !z.cannot_help && settles == 1 && w.parked.empty(),
              "#9664: the writer and the parked ones together cover it: wait, then evict, and it fits");
        settles = 0;
        // short by 1.5 GiB, 1 GiB parked, 2 x 1 GiB being written: the writer alone makes it, the parked one stays
        FakeRam k{3 * GiB + 512 * MiB, {GiB}, 1.0, {}};
        const EvictForRam q = run9664(k, {GiB, GiB});
        check(q.fits && q.evicted == 0 && settles == 2 && k.parked.size() == 1,
              "#9664: what the writer gives back is used before any parked conversation is evicted");
    }
    {   // an unknown reading never fits and never counts as no-progress
        FakeRam m{4 * GiB, {GiB}, 1.0, {}};
        const EvictForRam r = evict_for_ram([&] { m.last.reset(); return false; }, [&] { return m.last; }, [&] { return m.evict(); }, 4);
        check(!r.fits && r.evicted == 1 && !r.no_progress, "an unknown reading: refused (the old rule), not taken for no progress");
    }
}
}

int main() {
    {
        // #10939 (Q4-73): partial trim by measured shortfall + single sample retry on SSD spill restore
        struct Pool {
            size_t idle;
            std::vector<size_t> requests;
            size_t idle_bytes() const { return idle; }
            size_t shrink(size_t n) {
                check(n > 0 && n <= idle, "restore stays within idle bytes");
                requests.push_back(n);
                idle -= n;
                return n;
            }
        };
        auto trial = [](std::vector<std::optional<uint64_t>> readings, size_t idle, bool expected,
                        std::vector<size_t> requests, const char* label, uint64_t need = 100) {
            Pool p{idle, {}};
            size_t i = 0;
            const bool ok = conversation_spill_admit(p, need, 50, [&] {
                check(i < readings.size(), "bounded spill samples");
                return readings[i++];
            });
            check(ok == expected && i == readings.size() && p.requests == requests, label);
        };
        trial({151}, 128, true, {}, "restore with spare memory");
        trial({150}, 128, true, {}, "exact floor");
        trial({149, 150}, 128, true, {1}, "one byte short");
        trial({40, 130, 160}, 128, true, {110, 18}, "limited by remaining idle bytes");
        trial({40, 130, 160}, 256, true, {110, 20}, "remeasure remaining deficit");
        trial({149, 149}, 128, false, {1}, "no gain");
        trial({140, 120}, 128, false, {10}, "external pressure");
        trial({149}, 0, false, {}, "empty pool");
        trial({std::nullopt, 150}, 128, true, {}, "retry before touching the pool");
        trial({std::nullopt, 140, 150}, 128, true, {10}, "use the retry to size the shrink");
        trial({149, std::nullopt, 150}, 128, true, {1}, "retry after shrink");
        trial({std::nullopt, 140, std::nullopt, 150}, 128, true, {10}, "one retry per reading");
        trial({std::nullopt, std::nullopt}, 128, false, {}, "unknown memory");
        trial({149, std::nullopt, std::nullopt}, 128, false, {1}, "lost reading after shrink");
        trial({149, std::nullopt, 149}, 128, false, {1}, "retry still shows no gain");
        trial({0, 1, 2, 3}, 512, false, {150, 149, 148}, "bounded retries");
        trial({0, 32}, 32, false, {32}, "pool exhausted");
        trial({UINT64_MAX}, 128, false, {}, "required bytes overflow", UINT64_MAX);
    }
    evict_for_ram_cases();
    for (const char* text : {"", "MemFree: 100 kB\n", "MemAvailable: -1 kB\n",
                            "MemAvailable: +1 kB\n", "MemAvailable: 1 MB\n",
                            "MemAvailable: 1\n", "MemAvailable: 1x kB\n",
                            "MemAvailable: 18446744073709551615 kB\n",
                            "MemAvailable: 18446744073709551616 kB\n",
                            "MemAvailable: 1 kB trailing\n",
                            "MemAvailable: 1 kB\nMemAvailable: 2 kB\n"}) {
        std::istringstream input(text);
        check(!conversation_mem_available(input), "missing/malformed telemetry is unknown");
    }
    std::istringstream normal("MemTotal: 999999 kB\nMemAvailable:    12345 kB\nSwapFree: 777 kB\n");
    check(conversation_mem_available(normal) == 12345ULL * 1024, "only MemAvailable is counted");
    std::istringstream zero("MemAvailable: 0 kB");
    check(conversation_mem_available(zero) == 0, "zero available memory is known");
    std::istringstream broken("MemAvailable: 123 kB\n");
    broken.setstate(std::ios::badbit);
    check(!conversation_mem_available(broken), "I/O failure declines admission");
    // CMA pages per zone (Kexec HandOver's scratch on Ubuntu's 7.0 kernels: meminfo's CmaTotal 0, the zones 17.4 GiB on a 121 GiB PC)
    std::istringstream kho("Node 0, zone    DMA32\n  pages free     681679\n        managed  684277\n        cma      209408\n"
                           "    nr_free_cma  209408\nNode 0, zone   Normal\n  pages free     30367181\n        cma      4357632\n"
                           "    nr_free_cma  4243026\n");
    check(cma_pages_from_zoneinfo(kho) == 209408ULL + 4357632ULL, "every zone's cma pages are summed (nr_free_cma is not)");
    std::istringstream no_cma("Node 0, zone   Normal\n  pages free     30367181\n        managed  31152435\n");
    check(cma_pages_from_zoneinfo(no_cma) == 0, "no cma line (a kernel without CMA): 0");
    std::istringstream bad_cma("        cma      12x\n");
    check(cma_pages_from_zoneinfo(bad_cma) == 0, "a malformed cma line: 0");
    check(cma_total_bytes("/no/such/zoneinfo", "/no/such/meminfo") == 0, "no files (not Linux): 0");
    check(!conversation_memory_admit({}, 0, 0), "unknown fails closed even with zero floor");
    check(conversation_memory_admit(100, 40, 60), "exact allocation plus floor fits");
    check(!conversation_memory_admit(99, 40, 60), "one byte below required memory rejected");
    check(!conversation_memory_admit(59, 0, 60), "floor subtraction cannot underflow");
    check(conversation_memory_admit(60, 0, 60), "post-capture floor check");
    check(!conversation_memory_admit(100, std::numeric_limits<uint64_t>::max(), 1), "allocation arithmetic cannot overflow");
    check(conversation_memory_admit(std::numeric_limits<uint64_t>::max(),
                                   std::numeric_limits<uint64_t>::max(), 0), "maximal exact bound");
    check(!conversation_memory_admit(std::numeric_limits<uint64_t>::max(),
                                    std::numeric_limits<uint64_t>::max(), 1), "maximal sum overflow rejected");
    // #3493: the budget used when --conversation-cache-mib is not given
    const auto GiB = [](uint64_t n) { return n << 30; };
    check(auto_conversation_cache_mib({}, 2560) == 0, "unknown telemetry: no cache");
    check(auto_conversation_cache_mib(GiB(2), 2560) == 0, "below the parking floor: off");
    check(auto_conversation_cache_mib(GiB(4), 2560) == 0, "4 GiB free: 40% of 1.5 GiB is under 1 GiB: off");
    check(auto_conversation_cache_mib(GiB(8), 2560) == 2048, "8 GiB free: 40% of 5.5 GiB, in steps of 256");
    check(auto_conversation_cache_mib(GiB(20), 2560) == 7168, "20 GiB free: 40% of 17.5 GiB");
    check(auto_conversation_cache_mib(GiB(40), 2560) == 8192, "capped at 8 GiB");
    check(auto_conversation_cache_mib(GiB(1000), 0) == 8192, "a big server: still the cap");
    check(auto_conversation_cache_mib(GiB(40), 1000000) == 0, "a floor above the RAM: off, no underflow");
    // Test the real provider without assuming any particular amount of free RAM.
    const auto available = available_host_bytes();
    check(!available || conversation_memory_admit(available, 0, 0), "provider returns bytes or unknown");
#if defined(_WIN32)
    // Unknown must fail closed in production, but must not let a broken Windows provider pass this test.
    // Compare with total physical memory, not a second available reading: other processes can allocate
    // between calls. No pressure allocation or fixed free-memory assumption is needed.
    MEMORYSTATUSEX physical{};
    physical.dwLength = sizeof physical;
    check(GlobalMemoryStatusEx(&physical) != 0, "Windows physical-memory API is available");
    check(available.has_value() && *available <= physical.ullTotalPhys,
          "Windows provider returns a known, physically bounded sample");
#endif
#if defined(__linux__)
    {
        namespace fs = std::filesystem;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path tmp = fs::temp_directory_path() / ("strata-conv-mem-cg-" + std::to_string(stamp));
        const fs::path sys_cg = tmp / "sys_cg";
        const fs::path colab_cg = tmp / "colab_cg";
        fs::create_directories(sys_cg);
        fs::create_directories(colab_cg);
        std::ofstream(tmp / "meminfo") << "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n";
        std::ofstream(tmp / "cgroup") << "0::/../../jupyter-children\n";
        std::ofstream(colab_cg / "memory.max") << std::to_string(GiB(48)) << "\n";
        std::ofstream(colab_cg / "memory.current") << std::to_string(GiB(16)) << "\n";
        std::ofstream(colab_cg / "memory.stat")
            << "inactive_file " << std::to_string(GiB(4)) << "\nfile_dirty 0\nfile_writeback 0\n";
        MemoryProbePaths paths;
        paths.meminfo = (tmp / "meminfo").string();
        paths.self_cgroup = (tmp / "cgroup").string();
        paths.cgroup_root = sys_cg.string();
        paths.zfs_arcstats = (tmp / "no_arcstats").string();
        paths.self_status = (tmp / "no_status").string();
        check(!sample_host_memory(paths, 0).has_value() ||
                  sample_host_memory(paths, 0)->source == MemorySource::meminfo,
              "Colab escaping cgroup without mountinfo falls back to meminfo");
        std::ofstream(tmp / "mountinfo")
            << "1069 1068 0:27 / " << sys_cg.generic_string() << " ro - cgroup2 cgroup rw\n"
            << "1080 1074 0:27 /../../jupyter-children " << colab_cg.generic_string() << " ro - cgroup2 cgroup2 rw\n";
        const auto reading = sample_host_memory(paths, 0);
        check(reading.has_value() && reading->source == MemorySource::cgroup && reading->limit == GiB(48),
              "Colab escaping cgroup resolves limit via cgroup2 mountinfo");
        std::error_code ignored;
        fs::remove_all(tmp, ignored);
    }
#endif
    std::printf("conversation_memory_test: %d checks passed\n", checks);
}
