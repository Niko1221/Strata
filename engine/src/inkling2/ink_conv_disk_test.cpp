// Host-only test of the disk layer of the conversation cache (ink_conv_disk.h): round trip, longest prefix, restart, foreign identity, damage, cap and LRU, pictures.
#include "ink_conv_disk.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#if defined(__APPLE__) || defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/vfs.h>
#endif
#endif

namespace {
int failed = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); ++failed; } } while (0)
namespace fs = std::filesystem;

std::vector<int32_t> seq(int a, int n) { std::vector<int32_t> v; for (int i = 0; i < n; ++i) v.push_back(a + i); return v; }
std::vector<uint8_t> blob(size_t n, uint8_t seed) { std::vector<uint8_t> v(n); for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(seed + i * 7); return v; }
ink2::PicSpan pic(int start, int rows, uint8_t d) { ink2::PicSpan s; s.start = start; s.rows = rows; s.digest.fill(d); return s; }
void damage(const fs::path& p, size_t at) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(static_cast<std::streamoff>(at)); char c = 0; f.seekg(static_cast<std::streamoff>(at)); f.read(&c, 1); c = static_cast<char>(c ^ 0x5A); f.seekp(static_cast<std::streamoff>(at)); f.write(&c, 1);
}
fs::path only_file(const fs::path& d) { for (const auto& e : fs::directory_iterator(d)) if (e.path().extension() == ".inc") return e.path(); return {}; }
}

int main() {
    const fs::path root = fs::temp_directory_path() / ("ink_conv_disk_test_" + std::to_string(std::rand()));
    fs::remove_all(root);
    std::string err;
    const std::string ID = "model=abc;build=0.1.73;kv=fp8;win=1024";
    std::vector<uint8_t> out; int n = 0; std::string note;

    // round trip, and a restart (a second object on the same folder) finds it
    {
        ink2::ConvDisk d;
        CHECK(d.open(root.string(), 1u << 20, ID, err));
        CHECK(d.save(seq(1, 100), {}, blob(5000, 1).data(), 5000, err));
        CHECK(d.count() == 1);
    }
    {
        ink2::ConvDisk d;
        CHECK(d.open(root.string(), 1u << 20, ID, err));
        CHECK(d.count() == 1);
        auto ids = seq(1, 100); for (int i = 0; i < 7; ++i) ids.push_back(900 + i);
        CHECK(d.load_best(ids, {}, out, n, note));
        CHECK(n == 100 && out == blob(5000, 1));
        CHECK(!d.load_best(seq(1, 100), {}, out, n, note));            // not shorter than the prompt: nothing to resume
        CHECK(!d.load_best(seq(2, 120), {}, out, n, note));            // another conversation
    }
    // the longest prefix wins (the shorter turn of the chat was removed when the longer was written: one file)
    {
        ink2::ConvDisk d;
        CHECK(d.open(root.string(), 1u << 20, ID, err));
        CHECK(d.save(seq(1, 200), {}, blob(3000, 2).data(), 3000, err));
        auto ids = seq(1, 300);
        CHECK(d.load_best(ids, {}, out, n, note) && n == 200 && out == blob(3000, 2));
    }
    // a foreign identity (another engine build) is refused and the file is removed
    {
        ink2::ConvDisk d;
        CHECK(d.open(root.string(), 1u << 20, "model=abc;build=0.1.74;kv=fp8;win=1024", err));
        CHECK(d.count() == 0 && d.dropped() == 1);
        CHECK(only_file(root).empty());
    }
    // damage: a flipped payload byte, then a cut file
    {
        ink2::ConvDisk d;
        CHECK(d.open(root.string(), 1u << 20, ID, err));
        CHECK(d.save(seq(1, 50), {}, blob(4000, 3).data(), 4000, err));
        const fs::path p = only_file(root);
        damage(p, static_cast<size_t>(fs::file_size(p)) - 10);
        CHECK(!d.load_best(seq(1, 60), {}, out, n, note));
        CHECK(!note.empty() && d.count() == 0 && only_file(root).empty());
        CHECK(d.save(seq(1, 50), {}, blob(4000, 3).data(), 4000, err));
        const fs::path q = only_file(root);
        fs::resize_file(q, fs::file_size(q) - 100);
        ink2::ConvDisk d2;
        CHECK(d2.open(root.string(), 1u << 20, ID, err));
        CHECK(d2.count() == 0 && only_file(root).empty());
    }
    // pictures: the same ids with another picture are not a match
    {
        ink2::ConvDisk d;
        CHECK(d.open(root.string(), 1u << 20, ID, err));
        CHECK(d.save(seq(1, 40), {pic(10, 6, 0xAA)}, blob(1000, 4).data(), 1000, err));
        auto ids = seq(1, 60);
        CHECK(d.load_best(ids, {pic(10, 6, 0xAA)}, out, n, note) && n == 40);
        CHECK(!d.load_best(ids, {pic(10, 6, 0xBB)}, out, n, note));
        CHECK(!d.load_best(ids, {}, out, n, note));
    }
    // cap and LRU: three files of about 4 KiB under a 10 KiB cap; the one used last survives
    {
        fs::remove_all(root);
        ink2::ConvDisk d;
        CHECK(d.open(root.string(), 10000, ID, err));
        CHECK(d.save(seq(100, 30), {}, blob(3500, 5).data(), 3500, err));
        CHECK(d.save(seq(200, 30), {}, blob(3500, 6).data(), 3500, err));
        auto a = seq(100, 40);
        CHECK(d.load_best(a, {}, out, n, note));                       // uses the first: it is now the newest
        CHECK(d.save(seq(300, 30), {}, blob(3500, 7).data(), 3500, err));
        CHECK(d.count() == 2 && d.total_bytes() <= 10000 && d.evicted() == 1);
        CHECK(d.load_best(seq(100, 40), {}, out, n, note));            // kept
        CHECK(!d.load_best(seq(200, 40), {}, out, n, note));           // the least recently used went
        CHECK(d.load_best(seq(300, 40), {}, out, n, note));
        CHECK(!d.save(seq(400, 30), {}, blob(20000, 8).data(), 20000, err) && !err.empty());   // larger than the cap: refused, nothing written
        CHECK(d.count() == 2);
    }
    // has(): the exact conversation; min_prefix: shorter ones are not read
    {
        fs::remove_all(root);
        ink2::ConvDisk d;
        CHECK(d.open(root.string(), 1u << 20, ID, err));
        CHECK(d.save(seq(1, 100), {}, blob(600, 9).data(), 600, err));
        CHECK(d.has(seq(1, 100), {}) && !d.has(seq(1, 99), {}) && !d.has(seq(2, 100), {}));
        CHECK(!d.has(seq(1, 100), {pic(5, 4, 0x11)}));
        CHECK(!d.load_best(seq(1, 150), {}, out, n, note, 100));       // 100 is not longer than the 100 the caller already has
        CHECK(d.load_best(seq(1, 150), {}, out, n, note, 99) && n == 100);
    }
    // files that are not ours stay, a leftover temporary file goes
    {
        std::ofstream(root / "notes.txt") << "mine";
        std::ofstream(root / "conv-0000000000000001.inc.tmp") << "half";
        ink2::ConvDisk d;
        CHECK(d.open(root.string(), 1u << 20, ID, err));
        CHECK(fs::exists(root / "notes.txt") && !fs::exists(root / "conv-0000000000000001.inc.tmp"));
    }
    // files near the cap (a 128K conversation is about 2.4 GB against an 8 GB cap): room is made BEFORE the write, the chat's earlier turns go first, the folder never holds more than the cap
    {
        const fs::path r2 = root / "near";
        auto folder_bytes = [&]() { uint64_t t = 0; for (const auto& e : fs::directory_iterator(r2)) if (e.is_regular_file()) t += e.file_size(); return t; };
        const uint64_t CAP = 100000;
        ink2::ConvDisk d;
        CHECK(d.open(r2.string(), CAP, ID, err));
        // two files of 60 KB do not fit together: the older one goes, the newer is written, the total stays under the cap
        CHECK(d.save(seq(1, 100), {}, blob(60000, 1).data(), 60000, err));
        CHECK(d.save(seq(500, 100), {}, blob(60000, 2).data(), 60000, err));
        CHECK(d.count() == 1 && d.total_bytes() <= CAP && folder_bytes() <= CAP);
        CHECK(!d.has(seq(1, 100), {}) && d.has(seq(500, 100), {}));
        // the same conversation written again with a file that alone is nearly the cap: replaced, not evicted by itself
        CHECK(d.save(seq(500, 100), {}, blob(95000, 3).data(), 95000, err));
        CHECK(d.count() == 1 && folder_bytes() <= CAP);
        // larger than the cap: refused, the stored file stays
        CHECK(!d.save(seq(900, 100), {}, blob(CAP, 4).data(), CAP, err) && d.count() == 1 && d.has(seq(500, 100), {}));
        CHECK(!fs::exists(r2 / "conv-0000000000000000.inc.tmp"));
        for (const auto& e : fs::directory_iterator(r2)) CHECK(e.path().extension() != ".tmp");
    }
    {
        const fs::path r3 = root / "supersede";
        const uint64_t CAP = 100000;
        ink2::ConvDisk d;
        CHECK(d.open(r3.string(), CAP, ID, err));
        CHECK(d.save(seq(1, 100), {}, blob(30000, 1).data(), 30000, err));            // turn 1
        CHECK(d.save(seq(1, 150), {}, blob(40000, 2).data(), 40000, err));            // turn 2 (turn 1 is a prefix of it): turn 1's file goes at once, there is room for both
        CHECK(d.count() == 1 && d.superseded() == 1);
        CHECK(!d.has(seq(1, 100), {}) && d.has(seq(1, 150), {}));
        CHECK(d.covered(seq(1, 100), {}) && d.covered(seq(1, 150), {}));              // turn 1 needs no new file: turn 2 serves a request that continues it
        CHECK(!d.covered(seq(1, 200), {}));                                           // a longer turn is not covered
        CHECK(!d.covered(seq(1, 100), {pic(10, 4, 7)}));                              // the same tokens with a picture in them are another conversation
        CHECK(d.save(seq(1, 200), {}, blob(45000, 3).data(), 45000, err));            // turn 3
        CHECK(d.count() == 1 && d.superseded() == 2 && d.has(seq(1, 200), {}) && !d.has(seq(1, 150), {}));
        // a different chat does not supersede: its files are only evicted by use
        CHECK(d.save(seq(700, 100), {}, blob(30000, 4).data(), 30000, err));
        CHECK(d.count() == 2 && d.total_bytes() <= CAP && d.has(seq(700, 100), {}) && d.has(seq(1, 200), {}));
        // a restart sees the same: one file per chat
        ink2::ConvDisk d2;
        CHECK(d2.open(r3.string(), CAP, ID, err) && d2.count() == 2);
        auto ids = seq(1, 200); ids.push_back(999);
        CHECK(d2.load_best(ids, {}, out, n, note) && n == 200 && out == blob(45000, 3));
        CHECK(d.written_bytes() > 0);
    }
    // #12666: large unaligned multi-MiB payload exercising O_DIRECT + <4 KiB tail + O_DIRECT read + decoupled 3-phase save
    {
        const fs::path r4 = root / "direct_large";
        const size_t kBigLen = (5u << 20) + 137u;
        const std::vector<uint8_t> big = blob(kBigLen, 0x2A);
        ink2::ConvDisk d;
        CHECK(d.open(r4.string(), 32u << 20, ID, err));
        auto plan = d.prepare_save(seq(10, 320), {pic(5, 8, 0x77)}, big.size(), err);
        CHECK(plan.ok);
        CHECK(ink2::ConvDisk::write_planned_unlocked(plan, seq(10, 320), {pic(5, 8, 0x77)}, big.data(), big.size(), err));
        d.commit_save(plan, seq(10, 320), {pic(5, 8, 0x77)});
        CHECK(d.count() == 1);
        auto ids = seq(10, 320); ids.push_back(9999);
        CHECK(d.load_best(ids, {pic(5, 8, 0x77)}, out, n, note) && n == 320 && out == big);
        const fs::path fp = only_file(r4);
        damage(fp, static_cast<size_t>(fs::file_size(fp)) - 1);
        CHECK(!d.load_best(ids, {pic(5, 8, 0x77)}, out, n, note) && d.count() == 0);
    }
#if defined(__APPLE__) || defined(__linux__)
    // #11859: page-cache residency: save() and load_best() avoid keeping multi-MiB conversation files in OS page cache
    {
#if defined(__linux__)
        using MincoreByte = unsigned char;
#else
        using MincoreByte = char;
#endif
        auto resident_pages = [](const fs::path& p, size_t& total_pages) -> size_t {
            total_pages = 0;
            const int fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) return 0;
            struct stat st {};
            if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return 0; }
            const long ps = ::sysconf(_SC_PAGESIZE);
            if (ps <= 0) { ::close(fd); return 0; }
            const size_t sz = static_cast<size_t>(st.st_size);
            const size_t pages = (sz + static_cast<size_t>(ps) - 1) / static_cast<size_t>(ps);
            void* addr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
            if (addr == MAP_FAILED) { ::close(fd); return 0; }
            std::vector<MincoreByte> vec(pages, 0);
            size_t res = 0;
            if (::mincore(addr, sz, vec.data()) == 0) {
                total_pages = pages;
                for (size_t i = 0; i < pages; ++i)
                    if ((static_cast<unsigned char>(vec[i]) & 1u) != 0) ++res;
            }
            ::munmap(addr, sz);
            ::close(fd);
            return res;
        };
        const fs::path r5 = root / "cache";
        std::error_code ec;
        fs::create_directories(r5, ec);
        constexpr size_t kBigBytes = 16u << 20;
        const std::vector<uint8_t> big = blob(kBigBytes, 11);

        const fs::path ctrl = r5 / "ctrl.bin";
        FILE* cf = std::fopen(ctrl.string().c_str(), "wb");
        CHECK(cf != nullptr);
        if (cf) {
            CHECK(std::fwrite(big.data(), 1, big.size(), cf) == big.size());
            CHECK(std::fclose(cf) == 0);
        }
        size_t ctrl_pages = 0;
        const size_t ctrl_res = resident_pages(ctrl, ctrl_pages);

        ink2::ConvDisk d;
        CHECK(d.open(r5.string(), 32u << 20, ID, err));
        CHECK(d.save(seq(1, 128), {}, big.data(), big.size(), err));
        const fs::path inc = only_file(r5);
        CHECK(!inc.empty());
        size_t save_pages = 0;
        const size_t save_res = resident_pages(inc, save_pages);

        CHECK(d.load_best(seq(1, 140), {}, out, n, note));
        CHECK(n == 128 && out == big);
        size_t load_pages = 0;
        const size_t load_res = resident_pages(inc, load_pages);

        std::printf("mincore pages: buffered=%zu/%zu conv_save=%zu/%zu conv_load=%zu/%zu\n",
                    ctrl_res, ctrl_pages, save_res, save_pages, load_res, load_pages);
        bool is_tmpfs = false;
#if defined(__linux__)
        struct statfs sfs {};
        is_tmpfs = (::statfs(r5.c_str(), &sfs) == 0 && static_cast<unsigned long>(sfs.f_type) == 0x01021994ul);
#endif
        if (!is_tmpfs && ctrl_pages > 0 && save_pages > 0 && load_pages > 0 && ctrl_res * 2 > ctrl_pages) {
            CHECK(save_res * 16 < save_pages);
            CHECK(load_res * 16 < load_pages);
        }
    }
#endif
    fs::remove_all(root);
    if (failed) { std::fprintf(stderr, "ink_conv_disk_test: %d failed\n", failed); return 1; }
    std::printf("ink_conv_disk_test: ok\n");
    return 0;
}
