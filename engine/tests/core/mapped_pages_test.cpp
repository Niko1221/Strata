// strata/core/mapped_pages.hpp: releasing a copied-out range of a read-only file mapping drops it from the process's resident set, keeps the
// neighbouring pages, and the data reads back unchanged afterwards. Linux checks RSS; Windows checks the actual range in the working set.
#include "strata/core/mapped_pages.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <psapi.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

#ifndef _WIN32
long rss_kb() {
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, "VmRSS:", 6) == 0) { std::sscanf(line + 6, "%ld", &v); break; }
    std::fclose(f);
    return v;
}
#endif
}  // namespace

int main() {
    using strata::core::mapped_page_size;
    using strata::core::release_mapped_pages;
    using strata::core::release_readonly_mapped_pages;
    const size_t page = mapped_page_size();
    CHECK(page > 0);
    // pure range rules need no file
    char probe[16384];
    CHECK(release_mapped_pages(nullptr, 100) == 0);
    CHECK(release_mapped_pages(probe, 0) == 0);
    CHECK(release_mapped_pages(probe + 1, 100) == 0);   // inside one page: nothing whole to release
    CHECK(release_readonly_mapped_pages(nullptr, 100) == 0);
    CHECK(release_readonly_mapped_pages(probe, 0) == 0);
    CHECK(release_readonly_mapped_pages(probe + 1, 100) == 0);

#ifdef _WIN32
    {
        const size_t total = 8 * page;
        const std::string win_path = "mapped_pages_win_test.bin";
        {
            std::vector<unsigned char> buf(total);
            for (size_t i = 0; i < total; ++i) buf[i] = static_cast<unsigned char>((i * 2654435761u) >> 24);
            std::FILE* f = std::fopen(win_path.c_str(), "wb");
            CHECK(f != nullptr);
            if (f) {
                CHECK(std::fwrite(buf.data(), 1, total, f) == total);
                std::fclose(f);
            }
        }
        HANDLE hf = CreateFileA(win_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL, nullptr);
        CHECK(hf != INVALID_HANDLE_VALUE);
        if (hf != INVALID_HANDLE_VALUE) {
            HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
            CHECK(hm != nullptr);
            if (hm != nullptr) {
                void* view = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
                CHECK(view != nullptr);
                if (view != nullptr) {
                    const unsigned char* d = static_cast<const unsigned char*>(view);
                    volatile unsigned sum = 0;
                    for (size_t i = 0; i < total; i += page) sum = sum + d[i];
                    (void) sum;

                    const size_t off = page > 100 ? 100 : 1;
                    CHECK(release_readonly_mapped_pages(d + 1, page - 1) == 0);
                    CHECK(release_readonly_mapped_pages(d + 1, page) == 0);
                    CHECK(release_readonly_mapped_pages(d + page + off, 6 * page) == 5 * page);
                    PSAPI_WORKING_SET_EX_INFORMATION pages[8]{};
                    for (size_t i = 0; i < 8; ++i) pages[i].VirtualAddress = const_cast<unsigned char*>(d + i * page);
                    CHECK(K32QueryWorkingSetEx(GetCurrentProcess(), pages, sizeof(pages)) != 0);
                    for (size_t i = 0; i < 8; ++i) {
                        CHECK((bool) pages[i].VirtualAttributes.Valid == (i < 2 || i == 7));
                    }

                    bool same = true;
                    for (size_t i = 0; i < total; ++i) {
                        if (d[i] != static_cast<unsigned char>((i * 2654435761u) >> 24)) {
                            same = false;
                            break;
                        }
                    }
                    CHECK(same);
                    UnmapViewOfFile(view);
                }
                CloseHandle(hm);
            }
            CloseHandle(hf);
        }
        std::remove(win_path.c_str());

    }
#else
    const size_t kSize = 64u << 20;
    const std::string path = "mapped_pages_test.bin";
    {
        std::vector<unsigned char> buf(kSize);
        for (size_t i = 0; i < kSize; ++i) buf[i] = static_cast<unsigned char>((i * 2654435761u) >> 24);
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f != nullptr);
        if (!f) return 1;
        std::fwrite(buf.data(), 1, kSize, f);
        std::fclose(f);
    }
    int fd = ::open(path.c_str(), O_RDONLY);
    CHECK(fd >= 0);
    void* m = mmap(nullptr, kSize, PROT_READ, MAP_PRIVATE, fd, 0);
    CHECK(m != MAP_FAILED);
    const unsigned char* d = static_cast<const unsigned char*>(m);

    volatile unsigned sum = 0;   // volatile: an optimised build must really touch every page
    for (size_t i = 0; i < kSize; i += page) sum = sum + d[i];
    const long touched = rss_kb();
    const size_t got = release_mapped_pages(d + page + 100, kSize - 2 * page);   // unaligned both ends: rounded inward
    CHECK(got >= kSize - 3 * page && got <= kSize);
    const long after = rss_kb();
    if (touched > 0 && after > 0) {
        std::printf("RSS touched %ld kB, after release %ld kB\n", touched, after);
        CHECK(touched - after > static_cast<long>(kSize / 1024) * 8 / 10);   // at least 80% of the 64 MB came back
    }
    // the data is unchanged when read again (the pages fault back in from the page cache)
    bool same = true;
    for (size_t i = 0; i < kSize; i += 4097) if (d[i] != static_cast<unsigned char>((i * 2654435761u) >> 24)) { same = false; break; }
    CHECK(same);
    munmap(m, kSize);
    ::close(fd);
    std::remove(path.c_str());

#endif
    if (failed) { std::fprintf(stderr, "%d check(s) failed\n", failed); return 1; }
    std::puts("mapped_pages_test: ok");
    return 0;
}
