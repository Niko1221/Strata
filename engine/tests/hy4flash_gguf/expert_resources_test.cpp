#include "strata/hy4flash_gguf/host_memory.hpp"
#include "strata/hy4flash_gguf/cpu/expert_layout.hpp"
#include "strata/hy4flash_gguf/ssd_store.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct TempDirectory {
    fs::path path;

    explicit TempDirectory(const fs::path& base = fs::temp_directory_path()) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = base / ("strata-hy4-expert-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }

    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};
void test_host_memory() {
    using namespace strata::hy4_flash;
    constexpr uint64_t GiB = 1ull << 30;
    HostMemory m;
#if defined(__linux__)
    TempDirectory t;
    auto put = [&](const fs::path& rel, const std::string& text) {
        fs::create_directories((t.path / rel).parent_path());
        std::ofstream(t.path / rel) << text;
    };
    put("meminfo", "MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n");   // 100 GiB available
    const std::string mi = (t.path / "meminfo").string(), cg = (t.path / "cgroup").string(),
                      root = (t.path / "fs").string();
    auto probe = [&](const std::string& self) {
        put("cgroup", self);
        m.commit = 0;
        const bool ok = host_available_memory(m, mi, cg, root);
        require(m.commit == ~0ull, "Linux memory probe retained a commit limit");
        return ok;
    };
    // no cgroup line at all: MemAvailable alone (before #633: "cannot determine")
    require(probe("") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "no cgroup: MemAvailable alone");
    // v2, a 48 GiB limit with 16 GiB charged, 4 GiB of it clean cache
    put("fs/cgroup.controllers", "memory\n");
    put("fs/box/memory.max", std::to_string(48 * GiB) + "\n");
    put("fs/box/memory.current", std::to_string(16 * GiB) + "\n");
    put("fs/box/memory.stat", "inactive_file " + std::to_string(4 * GiB) + "\nfile_dirty 0\nfile_writeback 0\n");
    require(probe("0::/box\n") && m.available == 36 * GiB - 48 * GiB / 64 && m.cgroup_limit == 48 * GiB, "v2 limit");
    // 149: with "file" (active + inactive cache) the active part counts too: 12 GiB of cache, 4 GiB anonymous
    put("fs/box/memory.stat", "file " + std::to_string(12 * GiB) + "\ninactive_file " + std::to_string(4 * GiB) +
                              "\nfile_dirty 0\nfile_writeback 0\n");
    require(probe("0::/box\n") && m.available == 44 * GiB - 48 * GiB / 64 && m.cgroup_limit == 48 * GiB,
            "v2 limit, the active page cache credited");
    put("fs/box/memory.stat", "inactive_file " + std::to_string(4 * GiB) + "\nfile_dirty 0\nfile_writeback 0\n");
    put("fs/box/memory.max", "max\n");
    require(probe("0::/box\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "v2 max");
    put("fs/box/memory.max", "48G\n");
    require(!probe("0::/box\n"), "v2 malformed limit accepted");
    fs::remove(t.path / "fs/box/memory.max");
    require(!probe("0::/box\n"), "v2 group without memory.max accepted");
    // v1: the memory controller's group (a hybrid line list), a 32 GiB limit with 10 GiB used
    put("fs/memory/docker/abc/memory.limit_in_bytes", std::to_string(32 * GiB) + "\n");
    put("fs/memory/docker/abc/memory.usage_in_bytes", std::to_string(10 * GiB) + "\n");
    put("fs/memory/memory.limit_in_bytes", "9223372036854771712\n");   // the root: unlimited
    put("fs/memory/memory.usage_in_bytes", std::to_string(50 * GiB) + "\n");
    require(probe("12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n1:name=systemd:/docker/abc\n") &&
            m.available == 22 * GiB && m.cgroup_limit == 32 * GiB, "v1 limit");
    put("mountinfo", "41 1 0:9 /containers/team " + root + "/memory rw - cgroup memory rw,memory\n");
    put("fs/memory/docker/abc/memory.stat", "total_inactive_file " + std::to_string(4 * GiB) +
                                            "\ntotal_dirty 0\ntotal_writeback 0\n");
    require(probe("4:memory:/containers/team/docker/abc\n") && m.cgroup_limit == 32 * GiB &&
            m.available == 26 * GiB - 32 * GiB / 64, "v1 subtree mount with reclaimable file cache");
    put("fs/memory/docker/abc/memory.limit_in_bytes", "9223372036854771712\n");
    require(probe("4:memory:/docker/abc\n") && m.available == 100 * GiB && m.cgroup_limit == ~0ull, "v1 unlimited");
    // a v1 group not visible here (another namespace): MemAvailable alone
    require(probe("4:memory:/elsewhere\n") && m.available == 100 * GiB, "v1 group not mounted");
#else
    require(host_available_memory(m) && m.available > 0 && m.cgroup_limit == ~0ull, "this PC's RAM");
#if defined(_WIN32)
    require(m.commit != ~0ull, "Windows memory probe did not report commit capacity");
#else
    require(m.commit == ~0ull, "a platform without commit accounting imposed a limit");
#endif
    (void) GiB;
#endif
}

}

void dense_prefix_layout() {
    namespace cpu = strata::hy4_flash::cpu;
    constexpr int width = 1536, layers = 42, experts = 512;
    constexpr uint64_t gate = width * (width / 256) * 144;
    constexpr uint64_t down_q6 = width * (width / 256) * 210;
    TempDirectory dir;
    std::ostringstream rows;
    uint64_t total = 0;
    for (int i = 0; i < layers; ++i) {
        const uint64_t blob = 2 * gate + (i % 2 ? down_q6 : gate);
        rows << i << " 12 " << (i % 2 ? 14 : 12) << ' ' << total << ' ' << blob << ' '
             << total << ' ' << total + experts * gate << ' ' << total + 2 * experts * gate << '\n';
        total += experts * blob;
    }
    std::ofstream(dir.path / "native_experts.txt") << "# strata native experts v4 (n_expert " +
               std::to_string(experts) + ", total " + std::to_string(total) + ")\n" + rows.str();

    std::string err;
    const bool ok = cpu::expert_layout_load(dir.path.string(), layers, experts, err, 1, width, width, 10.f);
    require(ok, "load dense-prefix expert layout: " + err);
    const auto& layout = cpu::expert_layout();
    require(layout.native && layout.block_base == 1 && layout.n_layers == layers && layout.n_expert == experts &&
          layout.n_embd == width && layout.n_ff == width, "dense-prefix pack geometry");
    uint64_t offset = 0;
    for (int i = 0; i < layers; ++i) {
        const auto& fmt = layout.fmt.at(i);
        const uint64_t blob = 2 * gate + (i % 2 ? down_q6 : gate);
        require(layout.block_of(i) == i + 1 && fmt.n_embd == width && fmt.n_ff == width &&
              fmt.d_type == (i % 2 ? 14 : 12) && fmt.swiglu_clamp == 10.f &&
              fmt.h_bytes > cpu::kNativeHBytes && fmt.h_bytes <= cpu::kNativeHBytesMax &&
              fmt.act_bytes <= cpu::kNativeActBytes && layout.bytes.at(i) == blob &&
              layout.offset.at(i) == offset, "dense-prefix expert ordinal " + std::to_string(i));
        offset += experts * blob;
    }
    require(!strata::kernels::cpu::expert_layout_load(dir.path.string(), layers, experts, err), "default geometry rejects the wide pack");
}

void test_ssd_direct_store() {
    using namespace strata::hy4_flash;
    TempDirectory dir;
    const fs::path fpath = dir.path / "synthetic_experts.bin";
    // Build a 12 MiB deterministic binary file with unaligned tensor starts (offset 333, etc.).
    const std::size_t file_sz = 12u << 20;
    std::vector<uint8_t> golden(file_sz);
    for (std::size_t i = 0; i < file_sz; ++i) golden[i] = static_cast<uint8_t>((i * 131u + (i >> 8) * 17u) & 0xFFu);
    {
        std::ofstream ofs(fpath, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(golden.data()), static_cast<std::streamsize>(golden.size()));
    }

    // 1. S1 DirectIoQueue unaligned reads + cancellation + demand promotion.
    {
        DirectIoFile f;
        require(f.open(fpath.string(), true), "S1 DirectIoFile::open");
        DirectIoQueue q(8, true);
        const uint64_t test_offs[4] = {1, 4095, 65536 + 17, 4000000 + 333};
        const uint64_t test_lens[4] = {12345, 77777, 131072 + 19, 250000};
        std::vector<std::vector<uint8_t>> outs(4);
        std::atomic<int> left{4};
        std::atomic<bool> bad{false};
        DirectIoQueue::Job jobs[4];
        for (int i = 0; i < 4; ++i) {
            outs[i].assign((std::size_t)test_lens[i], 0);
            jobs[i].file = &f;
            jobs[i].off = test_offs[i];
            jobs[i].len = test_lens[i];
            jobs[i].dst = outs[i].data();
            jobs[i].exact = true;
            jobs[i].left = &left;
            jobs[i].bad = &bad;
        }
        q.push(jobs, 4, false);
        while (left.load(std::memory_order_acquire) > 0) q.wait_any(1000);
        require(!bad.load(), "S1 DirectIoQueue exact unaligned reads succeeded");
        for (int i = 0; i < 4; ++i) {
            require(std::memcmp(outs[i].data(), golden.data() + test_offs[i], (std::size_t)test_lens[i]) == 0,
                    "S1 unaligned direct read byte-exact mismatch");
        }
        // Cancellation check on low-priority prefetch job.
        std::atomic<int> cleft{1};
        std::atomic<bool> cbad{false}, ccancel{true};
        std::vector<uint8_t> tmp(8192, 0xCC);
        DirectIoQueue::Job cj{};
        cj.file = &f; cj.off = 4096; cj.len = 8192; cj.dst = tmp.data(); cj.exact = true;
        cj.left = &cleft; cj.bad = &cbad; cj.cancel = &ccancel;
        q.push(&cj, 1, true);
        while (cleft.load(std::memory_order_acquire) > 0) q.wait_any(1000);
        require(cbad.load() && tmp[0] == 0xCC, "S1 cancelled prefetch job skipped without touching buffer");
    }

    // 2. S2-SSD + S3: Multi-size-class SsdExpertStore (RAM hits + SSD misses + eviction + VRAM->RAM put-back).
    {
        SsdExpertStore store;
        SsdExpertStore::Config cfg{};
        cfg.budget_bytes = 6u << 20;   // tight budget to force 32-sample eviction
        cfg.floor_bytes = 0;           // deterministic unit test
        cfg.io_threads = 4;
        std::vector<SsdExpertStore::LayerSpec> layers;
        // Class 0: block 0 (32 experts, plane sizes 30000 / 30000 / 40000, unaligned start 333)
        SsdExpertStore::LayerSpec l0{};
        l0.block = 0; l0.n_expert = 32; l0.size_class = 0;
        l0.file_idx[0] = l0.file_idx[1] = l0.file_idx[2] = 0;
        l0.stride[0] = 30000; l0.stride[1] = 30000; l0.stride[2] = 40000;
        l0.file_off[0] = 333;
        l0.file_off[1] = 333 + 32 * 30000;
        l0.file_off[2] = 333 + 32 * 60000;
        layers.push_back(l0);
        // Class 1: block 1 (16 experts, larger plane sizes 50000 / 50000 / 60000, unaligned start 4000777)
        SsdExpertStore::LayerSpec l1{};
        l1.block = 1; l1.n_expert = 16; l1.size_class = 1;
        l1.file_idx[0] = l1.file_idx[1] = l1.file_idx[2] = 0;
        l1.stride[0] = 50000; l1.stride[1] = 50000; l1.stride[2] = 60000;
        l1.file_off[0] = 4000777;
        l1.file_off[1] = 4000777 + 16 * 50000;
        l1.file_off[2] = 4000777 + 16 * 100000;
        layers.push_back(l1);

        std::string serr;
        require(store.init(cfg, {fpath.string()}, layers, serr), "S2 init: " + serr);
        const int req1[4] = {0, 3, 7, 15};
        SsdExpertStore::LayerHandle h1;
        store.begin_layer(0, req1, 4, h1);
        int pending = 0;
        for (int i = 0; i < 4; ++i) if (!h1.ready_now[i]) ++pending;
        require(pending == 4, "S3 cold misses start pending");
        uint64_t wait_us = 0;
        int ready_buf[8];
        while (pending > 0) {
            const int got = store.wait_next_ready(h1, ready_buf, 8, &wait_us);
            require(got > 0, "S3 wait_next_ready progress");
            pending -= got;
        }
        for (int i = 0; i < 4; ++i) {
            for (int r = 0; r < 3; ++r) {
                const uint8_t* p = store.plane_ptr(h1, i, r);
                require(p != nullptr && std::memcmp(p, golden.data() + l0.file_off[r] + req1[i] * l0.stride[r], l0.stride[r]) == 0,
                        "S2/S3 read plane byte-exact");
            }
        }
        store.release_layer(h1);

        // Second request: {0, 3} are RAM hits (ready_now == 1), {20, 21} are SSD misses!
        const int req2[4] = {0, 3, 20, 21};
        SsdExpertStore::LayerHandle h2;
        store.begin_layer(0, req2, 4, h2);
        require(h2.ready_now[0] == 1 && h2.ready_now[1] == 1, "S3 RAM hits ready immediately");
        require(h2.ready_now[2] == 0 && h2.ready_now[3] == 0, "S3 new experts streamed from SSD");
        require(store.wait_item(h2, 2) && store.wait_item(h2, 3), "S3 wait_item completes");
        store.release_layer(h2);

        // S2 Rule 3: VRAM -> RAM put-back for expert 31 (never read from SSD yet)
        uint8_t* dst_p[3] = {};
        require(store.put_begin(0, 31, dst_p), "S2 put_begin");
        for (int r = 0; r < 3; ++r) std::memcpy(dst_p[r], golden.data() + l0.file_off[r] + 31 * l0.stride[r], l0.stride[r]);
        store.put_done(0, 31, true);
        require(store.find_ready(0, 31) >= 0, "S2 put-back immediately visible as RAM hit");

        // S2 exclusive drop_expert
        store.drop_expert(0, 31);
        require(store.find_ready(0, 31) < 0, "S2 drop_expert enforces exclusive single-copy invariant");

        // S4 SsdPrefillReadAhead formula + live double-buffered layer-order read
        const int sc_35 = SsdPrefillReadAhead::recommended_superchunk(1200.0, 35.8, 3.5);
        const int sc_70 = SsdPrefillReadAhead::recommended_superchunk(1200.0, 35.8, 7.0);
        const int sc_14 = SsdPrefillReadAhead::recommended_superchunk(1200.0, 35.8, 14.0);
        require(sc_35 >= 12288 && sc_70 >= 6144 && sc_70 < sc_35 && sc_14 >= 3072 && sc_14 < sc_70,
                "S4 superchunk sizing matches drive speed formula");

        SsdPrefillReadAhead ra;
        require(ra.init(4u << 20), "S4 init");
        const DirectIoFile* fs3[3] = {store.file_at(0), store.file_at(0), store.file_at(0)};
        const std::size_t pbs[3] = {32 * 30000, 32 * 30000, 32 * 40000};
        require(ra.start_layer(*store.queue(), 0, 0, fs3, l0.file_off, pbs), "S4 start_layer");
        const uint8_t* out3[3] = {};
        require(ra.wait_layer(*store.queue(), 0, out3), "S4 wait_layer");
        for (int r = 0; r < 3; ++r) {
            require(std::memcmp(out3[r], golden.data() + l0.file_off[r], pbs[r]) == 0,
                    "S4 layer-order Direct-IO read-ahead byte-exact");
        }
    }
    std::printf("expert_resources_test: S1+S2+S3+S4 Direct-IO SSD store PASS\n");
}

int main() { test_host_memory(); dense_prefix_layout(); test_ssd_direct_store(); }
