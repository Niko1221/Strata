// Unit tests for asymmetric NUMA placement planning and opt-in RAM-resident Engram storage (zero GPU required).
#include "ds4_engram_io.hpp"
#include "ds4_os.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg);                   \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) ::unsetenv(k);
    else ::setenv(k, v, 1);
#endif
}

void test_plan_asymmetric_numa() {
    using strata::ds4::os::NumaNodeMem;
    using strata::ds4::os::NumaPlanSlice;
    using strata::ds4::os::plan_asymmetric_numa;

    const size_t align2m = (size_t) 2u << 20;
    const size_t align1g = (size_t) 1u << 30;
    const uint64_t GiB = 1ull << 30;

    // 1. Empty input
    CHECK(plan_asymmetric_numa({}, 64ull << 20, align2m).empty(), "empty nodes -> empty plan");
    CHECK(plan_asymmetric_numa({{0, 64 * GiB, 64 * GiB, 64 * GiB, 0}}, 0, align2m).empty(), "zero len -> empty plan");

    // 2. Single node -> single MPOL_BIND slice
    {
        std::vector<NumaNodeMem> n = {{0, 128 * GiB, 100 * GiB, 120 * GiB, 0}};
        auto p = plan_asymmetric_numa(n, 16 * GiB, align2m);
        CHECK(p.size() == 1, "single node produces 1 slice");
        CHECK(p[0].off == 0 && p[0].len == 16 * GiB && p[0].mode == 2 && p[0].n_nodes == 1, "single node MPOL_BIND");
        CHECK(p[0].mask[0] == 1ul, "single node mask bit 0");
    }

    // 3. Symmetric 2-node (within 5%) -> single MPOL_INTERLEAVE slice
    {
        std::vector<NumaNodeMem> n = {
            {0, 128 * GiB, 100 * GiB, 120 * GiB, 0},
            {1, 128 * GiB, 102 * GiB, 122 * GiB, 0},
        };
        auto p = plan_asymmetric_numa(n, 100 * GiB, align2m);
        CHECK(p.size() == 1, "symmetric 2-node produces 1 slice");
        CHECK(p[0].mode == 3 && p[0].n_nodes == 2 && p[0].mask[0] == 3ul && p[0].len == 100 * GiB,
              "symmetric 2-node MPOL_INTERLEAVE");
    }

    // 4. Asymmetric 2-node (128 GiB vs 192 GiB, allocating 160 GiB -> 64 GiB BIND node 1 + 96 GiB INTERLEAVE 0,1)
    {
        std::vector<NumaNodeMem> n = {
            {0, 128 * GiB, 120 * GiB, 128 * GiB, 0},
            {1, 192 * GiB, 180 * GiB, 192 * GiB, 0},
        };
        auto p = plan_asymmetric_numa(n, 160 * GiB, align2m);
        CHECK(p.size() == 2, "asymmetric 2-node produces 2 slices");
        CHECK(p[0].off == 0 && p[0].len == 64 * GiB && p[0].mode == 2 && p[0].mask[0] == 2ul,
              "slice 0 binds excess 64 GiB to node 1");
        CHECK(p[1].off == 64 * GiB && p[1].len == 96 * GiB && p[1].mode == 3 && p[1].mask[0] == 3ul,
              "slice 1 interleaves remaining 96 GiB across nodes 0,1");
    }

    // 5. Asymmetric 2-node where allocation <= excess -> single MPOL_BIND on larger node
    {
        std::vector<NumaNodeMem> n = {
            {0, 128 * GiB, 120 * GiB, 128 * GiB, 0},
            {1, 192 * GiB, 180 * GiB, 192 * GiB, 0},
        };
        auto p = plan_asymmetric_numa(n, 32 * GiB, align2m);
        CHECK(p.size() == 1 && p[0].mode == 2 && p[0].mask[0] == 2ul && p[0].len == 32 * GiB,
              "small alloc fits completely in node 1 excess");
    }

    // 6. Asymmetric 3-node water-fill (64, 128, 192 GiB; alloc 256 GiB)
    //    Step 1: 64 GiB BIND node 2 -> caps become (64, 128, 128)
    //    Step 2: 2 * 64 = 128 GiB INTERLEAVE nodes {1,2} -> caps become (64, 64, 64)
    //    Step 3: 64 GiB INTERLEAVE nodes {0,1,2}
    {
        std::vector<NumaNodeMem> n = {
            {0, 64 * GiB, 64 * GiB, 64 * GiB, 0},
            {1, 128 * GiB, 128 * GiB, 128 * GiB, 0},
            {2, 192 * GiB, 192 * GiB, 192 * GiB, 0},
        };
        auto p = plan_asymmetric_numa(n, 256 * GiB, align2m);
        CHECK(p.size() == 3, "3-node staircase produces 3 slices");
        CHECK(p[0].off == 0 && p[0].len == 64 * GiB && p[0].mode == 2 && p[0].mask[0] == 4ul, "3-node slice 0");
        CHECK(p[1].off == 64 * GiB && p[1].len == 128 * GiB && p[1].mode == 3 && p[1].mask[0] == 6ul, "3-node slice 1");
        CHECK(p[2].off == 192 * GiB && p[2].len == 64 * GiB && p[2].mode == 3 && p[2].mask[0] == 7ul, "3-node slice 2");
    }

    // 7. Asymmetric 1 GiB HugeTLB mode uses free_huge1g counts and 1 GiB alignment
    {
        std::vector<NumaNodeMem> n = {
            {0, 128 * GiB, 128 * GiB, 128 * GiB, 40},
            {1, 128 * GiB, 128 * GiB, 128 * GiB, 60},
        };
        auto p = plan_asymmetric_numa(n, 80 * GiB, align1g, true);
        CHECK(p.size() == 2, "huge1g asymmetric produces 2 slices");
        CHECK(p[0].off == 0 && p[0].len == 20 * GiB && p[0].mode == 2 && p[0].mask[0] == 2ul, "huge1g slice 0");
        CHECK(p[1].off == 20 * GiB && p[1].len == 60 * GiB && p[1].mode == 3 && p[1].mask[0] == 3ul, "huge1g slice 1");
    }
}

void test_live_numa_node_mem() {
    const auto nodes = strata::ds4::os::numa_node_mem();
#if defined(__linux__)
    CHECK(!nodes.empty(), "Linux should discover at least 1 online NUMA node");
    for (const auto& m : nodes) {
        CHECK(m.node >= 0 && m.node < 256, "valid NUMA node id");
        if (m.total_bytes > 0) {
            CHECK(m.avail_bytes <= m.total_bytes, "avail_bytes clamped <= total_bytes");
        }
    }
#else
    (void) nodes;
#endif
}

void test_engram_ram_store_and_gather() {
#if defined(_WIN32)
    return;
#else
    using namespace strata::ds4;

    const std::string tmp = "/tmp/ds4_engram_numa_test_" + std::to_string((long long) ::getpid()) + ".bin";
    const int hd = 128;
    const int n_rows = 64;
    const uint32_t w_row_fp8 = (uint32_t) hd;           // fmt 3: 128 B codes
    const uint32_t s_row_fp8 = (uint32_t) (hd / 32);    // fmt 3: 4 B scales
    const uint32_t w_row_mx8 = (uint32_t) (hd / 32 * 33);  // fmt 0: 4 * 33 = 132 B

    const uint64_t off_fp8_w = 0;
    const uint64_t len_fp8_w = (uint64_t) n_rows * w_row_fp8;
    const uint64_t off_fp8_s = (len_fp8_w + 4095ull) & ~4095ull;
    const uint64_t len_fp8_s = (uint64_t) n_rows * s_row_fp8;
    const uint64_t off_mx8_w = (off_fp8_s + len_fp8_s + 4095ull) & ~4095ull;
    const uint64_t len_mx8_w = (uint64_t) n_rows * w_row_mx8;
    const uint64_t total_sz = off_mx8_w + len_mx8_w;

    std::vector<uint8_t> blob((size_t) total_sz, 0u);
    for (int r = 0; r < n_rows; ++r) {
        for (uint32_t j = 0; j < w_row_fp8; ++j)
            blob[(size_t) (off_fp8_w + (uint64_t) r * w_row_fp8 + j)] = (uint8_t) ((r * 37 + j * 13 + 5) & 0xff);
        for (uint32_t j = 0; j < s_row_fp8; ++j)
            blob[(size_t) (off_fp8_s + (uint64_t) r * s_row_fp8 + j)] = (uint8_t) ((r * 11 + j * 7 + 1) & 0xff);
        for (uint32_t b = 0; b < (uint32_t) (hd / 32); ++b) {
            const size_t base = (size_t) (off_mx8_w + (uint64_t) r * w_row_mx8 + b * 33);
            blob[base] = (uint8_t) ((r * 19 + b * 5 + 3) & 0xff);   // scale byte
            for (uint32_t k = 0; k < 32; ++k)
                blob[base + 1 + k] = (uint8_t) ((r * 29 + b * 17 + k) & 0xff);
        }
    }
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(blob.data()), (std::streamsize) blob.size());
        CHECK(ofs.good(), "wrote test Engram fixture file");
    }

    // Exercise DS4_ENGRAM_RAM=2 (anon + balanced NUMA + graceful 1G HugeTLB fallback)
    set_env_var("DS4_ENGRAM_NUMA_BALANCED", "1");
    set_env_var("DS4_ENGRAM_HUGE1G", "1");
    set_env_var("DS4_ENGRAM_HUGE1G_MIN_MB", "0");

    EgRamStore store;
    bool locked_ok = false;
    std::string lock_warn, err;
    int numa_nodes = 0;
    bool thp = false;
    bool huge1g = false;
    const uint8_t* w_fp8 = store.load_anon_range(tmp, 0, off_fp8_w, len_fp8_w, 4, false, locked_ok, lock_warn, err,
                                                 &numa_nodes, &thp, &huge1g);
    const uint8_t* s_fp8 = store.load_anon_range(tmp, 0, off_fp8_s, len_fp8_s, 4, false, locked_ok, lock_warn, err);
    const uint8_t* w_mx8 = store.load_anon_range(tmp, 0, off_mx8_w, len_mx8_w, 4, false, locked_ok, lock_warn, err);
    CHECK(w_fp8 != nullptr && s_fp8 != nullptr && w_mx8 != nullptr, "load_anon_range succeeded");
    CHECK(store.range_count() == 3 && store.total_bytes() == len_fp8_w + len_fp8_s + len_mx8_w, "store byte accounting");
    CHECK(std::memcmp(w_fp8, blob.data() + off_fp8_w, (size_t) len_fp8_w) == 0, "FP8 weights bit-exact");
    CHECK(std::memcmp(s_fp8, blob.data() + off_fp8_s, (size_t) len_fp8_s) == 0, "FP8 scales bit-exact");
    CHECK(std::memcmp(w_mx8, blob.data() + off_mx8_w, (size_t) len_mx8_w) == 0, "MXFP8 weights bit-exact");

    // Verify EgReader::submit_ram() both inline and multi-threaded (T=80, cols=4 -> 320 > 256)
    EgRamLayer lay_fp8{};
    lay_fp8.w_ptr = w_fp8;
    lay_fp8.w_bytes = len_fp8_w;
    lay_fp8.s_ptr = s_fp8;
    lay_fp8.s_bytes = len_fp8_s;
    lay_fp8.n_rows = n_rows;
    lay_fp8.w_row_bytes = w_row_fp8;
    lay_fp8.s_row_bytes = s_row_fp8;
    lay_fp8.fmt = 3;

    EgRamLayer lay_mx8{};
    lay_mx8.w_ptr = w_mx8;
    lay_mx8.w_bytes = len_mx8_w;
    lay_mx8.n_rows = n_rows;
    lay_mx8.w_row_bytes = w_row_mx8;
    lay_mx8.fmt = 0;

    EgReader reader;
    reader.start({tmp}, 4);
    for (int test_case = 0; test_case < 2; ++test_case) {
        const bool is_mx8 = (test_case == 1);
        const int T = 80;
        const int cols = 4;
        const size_t eg_rb = (size_t) hd;
        const size_t sc_b = (size_t) (hd / 32);
        const size_t per = (size_t) cols * (eg_rb + sc_b);
        std::vector<uint8_t> dst((size_t) T * per, 0xaa);

        EgBatch b;
        b.clear();
        b.ram_layer = is_mx8 ? &lay_mx8 : &lay_fp8;
        b.ram_dst = dst.data();
        b.ram_per = per;
        b.ram_eg_rb = eg_rb;
        b.ram_cols = cols;
        b.ram_hd = hd;
        b.ram_ids.resize((size_t) T * cols);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < cols; ++c) {
                const int idx = t * cols + c;
                b.ram_ids[(size_t) idx] = (idx == 7) ? 9999 : ((t * 5 + c * 3) % n_rows);
            }
        }
        reader.submit_ram(b);
        reader.wait(b);

        for (int t = 0; t < T; ++t) {
            const uint8_t* rd0 = dst.data() + (size_t) t * per;
            const uint8_t* sd0 = rd0 + (size_t) cols * eg_rb;
            for (int c = 0; c < cols; ++c) {
                const int64_t id = b.ram_ids[(size_t) (t * cols + c)];
                std::vector<uint8_t> exp_r(eg_rb, 0), exp_s(sc_b, 0);
                eg_ram_copy_row(*b.ram_layer, id, exp_r.data(), exp_s.data(), eg_rb, hd);
                CHECK(std::memcmp(rd0 + (size_t) c * eg_rb, exp_r.data(), eg_rb) == 0, "gathered codes match");
                CHECK(std::memcmp(sd0 + (size_t) c * sc_b, exp_s.data(), sc_b) == 0, "gathered scales match");
                if (id >= n_rows) {
                    bool all_zero = true;
                    for (uint8_t v : exp_r) all_zero = all_zero && (v == 0);
                    for (uint8_t v : exp_s) all_zero = all_zero && (v == 0);
                    CHECK(all_zero, "OOB row id zero-fills cleanly");
                }
            }
        }
    }
    reader.stop();

    // Exercise DS4_ENGRAM_RAM=1 / 3 MAP_SHARED + prefault
    EgRamStore store_mmap;
    const uint8_t* mm = store_mmap.map_range(tmp, 0, off_fp8_w, len_fp8_w, err);
    CHECK(mm != nullptr && std::memcmp(mm, blob.data() + off_fp8_w, (size_t) len_fp8_w) == 0, "map_range bit-exact");
    bool pf_locked = false;
    double pf_sec = 0.0, pf_gibps = 0.0;
    int pf_numa = 0;
    CHECK(store_mmap.prefault_and_lock(2, false, pf_locked, lock_warn, &pf_sec, &pf_gibps, &pf_numa),
          "prefault_and_lock succeeded");
    store_mmap.clear();
    store.clear();

    set_env_var("DS4_ENGRAM_HUGE1G", nullptr);
    set_env_var("DS4_ENGRAM_HUGE1G_MIN_MB", nullptr);
    set_env_var("DS4_ENGRAM_NUMA_BALANCED", nullptr);
    std::remove(tmp.c_str());
#endif
}

}  // namespace

int main() {
    test_plan_asymmetric_numa();
    test_live_numa_node_mem();
    test_engram_ram_store_and_gather();
    if (g_fail == 0) {
        std::printf("ALL ds4_engram_numa_test CHECKS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_engram_numa_test FAILED (%d error(s))\n", g_fail);
    return 1;
}
