#include "resources.hpp"

#include <cstdio>
#include <cstdlib>

namespace Q = strata::qwen38;
namespace R = Q::resource_detail;

static void require(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", why); std::exit(1); }
}

template<class F> static void rejected(F check, const char* why) {
    try { check(); } catch (const Q::ResourceError&) { return; }
    require(false, why);
}

int main(int argc, char** argv) {
    using Q::GiB;
    R::require_memory({3 * GiB, 4 * GiB});
    rejected([] { R::require_memory({3 * GiB - 1, 4 * GiB}); }, "low physical memory");
    rejected([] { R::require_memory({6 * GiB, 4 * GiB - 1}); }, "low commit");
    R::require_disk(10 * GiB, 5 * GiB);
    rejected([] { R::require_disk(10 * GiB - 1, 7 * GiB); }, "low model volume");
    rejected([] { R::require_disk(11 * GiB, 5 * GiB - 1); }, "low system volume");

    // An existing executable stands in for a model file, with no weight reads.
    require(argc > 0, "test executable path");
    const auto file = std::filesystem::canonical(std::filesystem::u8path(argv[0]));
    const auto volume = R::model_volume(argv[0]);
#ifdef _WIN32
    require(volume == file.parent_path(), "model directory selected");
#else
    require(volume == file, "bind-mounted file path preserved");
    std::istringstream info(
        "MemTotal: 8388608 kB\nMemFree: 1024 kB\nMemAvailable: 4194304 kB\n"
        "CommitLimit: 6291456 kB\nCommitted_AS: 2097152 kB\n");
    uint64_t total = 0;
    const auto host = R::linux_memory(info, total);
    require(total == 8 * GiB && host.available == 4 * GiB && host.commit == 4 * GiB, "Linux counters");
    R::require_memory(R::bounded_memory(host, 4 * GiB));
    rejected([&] { R::require_memory(R::bounded_memory(host, 4 * GiB - 1)); }, "cgroup headroom");
    rejected([&] {
        std::istringstream missing("MemTotal: 8388608 kB\n");
        (void)R::linux_memory(missing, total);
    }, "missing commit counters");
    rejected([&] {
        std::istringstream over(
            "MemTotal: 8388608 kB\nMemAvailable: 6291456 kB\n"
            "CommitLimit: 1048576 kB\nCommitted_AS: 2097152 kB\n");
        R::require_memory(R::linux_memory(over, total));
    }, "commit counter underflow");
#endif
    require(R::system_volume().is_absolute(), "OS volume path");
    std::puts("PASS Q38 resource floors and volume resolution");
}
