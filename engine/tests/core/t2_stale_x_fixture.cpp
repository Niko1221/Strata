// CUDA-only, no model files. Exercises doorbell_res_ptr, doorbell_publish_res, fetch_blobs, and
// expert_pool_dispatch_multi directly for a repeated loop pass under STRATA_ADAPT_FETCH.
// Assertions stay live in Release.
#include "strata/core/doorbell_res.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {
using namespace strata::core;
using namespace strata::kernels;
using namespace strata::kernels::cpu;
constexpr int width = (int) kCompiledGeometry.n_expert_used;
static_assert(width >= 8, "fixture expects at least 8 routed experts per token");
constexpr int cap = 4 * width, ne = width + 6, victim = 0, incoming = width, extra_id = width + 3, skip_rank = 7;
using Route = std::array<int32_t, cap>;
using Res = std::array<int32_t, ne>;
size_t g_blob = BLOB;

void init_native_q2_layout() {
    NativeFmt nf;
    std::string err;
    if (!native_fmt(42, 42, H, FF, nf, err)) throw std::runtime_error(err);
#ifdef _WIN32
    const long long pid = (long long) _getpid();
#else
    const long long pid = (long long) getpid();
#endif
    const auto dir = std::filesystem::temp_directory_path() /
                     ("t2_stale_x_" + std::to_string(pid) + "_" +
                      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!std::filesystem::create_directory(dir)) throw std::runtime_error("fixture directory already exists");
    struct DirCleanup {
        std::filesystem::path p;
        ~DirCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{dir};
    {
        std::ofstream out(dir / "native_experts.txt");
        out << "# strata native experts v3 (n_expert " << ne << ")\n";
        out << "0 42 42 0 " << nf.bytes << "\n";
    }
    const bool loaded = expert_layout_load(dir.string(), 1, ne, err);
    if (!loaded) throw std::runtime_error(err);
    if (!expert_layout().native) throw std::runtime_error("native Q2_0 layout missing");
    g_blob = (size_t) expert_layout().blob_bytes(0);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
#define REQUIRE(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

template<class T> struct Buffer {
    T* dev = nullptr;
    T* host = nullptr;
    Buffer(size_t count, bool mapped = false) {
        if (mapped) {
            check(cudaHostAlloc((void**) &host, count * sizeof(T), cudaHostAllocMapped));
            check(cudaHostGetDevicePointer((void**) &dev, host, 0));
            std::memset(host, 0, count * sizeof(T));
        } else check(cudaMalloc((void**) &dev, count * sizeof(T)));
    }
    ~Buffer() {
        if (host) cudaFreeHost(host);
        else cudaFree(dev);
    }
    void upload(const T* p, size_t n) { check(cudaMemcpy(dev, p, n * sizeof(T), cudaMemcpyHostToDevice)); }
};

struct Source final : ExpertSource {
    // Distinct byte pattern in the incoming blob so cache landing is verified by memcmp.
    Buffer<uint8_t> data{2 * g_blob, true};
    Source() { std::memset(data.host + g_blob, 0x55, std::min<size_t>(g_blob, 4096)); }
    const uint8_t* blob(int64_t, int64_t e) override { return data.host + (e == incoming ? g_blob : 0); }
    bool pinned(int64_t, int64_t) const override { return true; }
    const uint8_t* device_alias(int64_t, int64_t e) const override { return data.dev + (e == incoming ? g_blob : 0); }
};

struct Fixture {
    ExpertPool pool{2, false};
    Source src;
    Buffer<float> x{4 * H}, published{4 * H, true};
    Buffer<int32_t> ids{cap}, seen{cap, true}, res{ne}, counts{3, true};
    Buffer<uint32_t> seq{1, true};
    Buffer<unsigned long long> ptr2{cap, true}, dst2{cap, true};
    Buffer<uint8_t> cache{width * g_blob}, staging{g_blob};
    std::vector<float> out = std::vector<float>(cap * H);
    std::vector<uint8_t> landed = std::vector<uint8_t>(g_blob);

    void ring(int T, const Route& route, const float* values, const int32_t* table) {
        const uint32_t before = *seq.host;
        ids.upload(route.data(), T * width);
        x.upload(values, T * H);
        doorbell_publish_res(x.dev, ids.dev, table, ne, T * H, T * width, published.dev, seen.dev, seq.dev, nullptr);
        check(cudaDeviceSynchronize());
        REQUIRE(*seq.host == before + 1);
        REQUIRE(!std::memcmp(seen.host, route.data(), T * width * sizeof(int32_t)));
    }

    void run(int T, bool safeguard, bool loop, int pass, bool active, bool sync, bool extra, int min_rank) {
        Res host;
        host.fill(-1);
        for (int i = 0; i < width; ++i) host[i] = i;
        Res snapshot = host;
        res.upload(snapshot.data(), ne);
        Route first{}, route{};
        std::vector<float> old(T * H), fresh(T * H);
        for (int i = 0; i < T * H; ++i) {
            old[i] = -1.f - i / 32768.f;
            fresh[i] = 2.f + i / 16384.f;
        }
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < width; ++j) {
                first[t * width + j] = j < 3 ? incoming + j : j;
                route[t * width + j] = j;
            }
            // Rank skip_rank in every row except the last, which controls window-wide minr.
            const int rank = min_rank && t + 1 < T ? skip_rank : min_rank;
            std::swap(route[t * width], route[t * width + rank]);
            if (extra) route[t * width + 1] = extra_id;
        }
        int32_t start[cap + 1]{}, start2[cap + 1]{}, dst[cap]{}, tok[cap]{};
        unsigned long long ptr[cap]{};
        GpuPlanSink plan;
        plan.cap = cap;
        plan.pcie_mode = 2;
        plan.staging_cap = 1;
        plan.counts = counts.host;
        plan.ptr = ptr;
        plan.ptr2 = ptr2.host;
        plan.dst2 = dst2.host;
        plan.start = start;
        plan.start2 = start2;
        plan.dst = dst;
        plan.tok = tok;
        ExpertDispatch d;
        d.plan = &plan;
        d.src = &src;
        d.pool = &pool;
        d.n_expert = ne;
        d.host_res = d.res_mut = host.data();
        d.dres_check = snapshot.data();
        d.cache_base = cache.dev;
        d.cache_blob = g_blob;
        d.pcie_num = 115;
        d.fetch_admit = active ? 2 : 0;
        d.usage.assign(ne, 0.f);
        d.usage[incoming] = 20.f;
        auto dispatch = [&] {
            d.layers = 0;
            expert_pool_dispatch_multi(d, published.host, seen.host, T, width, out.data());
            REQUIRE(!d.failed);
        };
        const bool evict = loop && pass > 0 && active;
        if (evict) {
            check(cudaMemset(cache.dev, 0, g_blob));
            ring(T, first, fresh.data(), res.dev);
            plan.conditional_x[0] = true;
            dispatch();
            REQUIRE(counts.host[0] == width - 3 && counts.host[2] == 1 && plan.cpu_jobs == 2);
            REQUIRE(d.fetch_admitted == 1 && host[victim] == -1 && host[incoming] == 0);
            REQUIRE(dst2.host[0] == (unsigned long long) cache.dev);
            fetch_blobs(ptr2.dev, counts.dev + 2, staging.dev, g_blob, 1, nullptr, dst2.dev);
            check(cudaMemcpy(landed.data(), cache.dev, g_blob, cudaMemcpyDeviceToHost));
            REQUIRE(!std::memcmp(landed.data(), src.blob(0, incoming), g_blob));
            if (sync) {
                snapshot = host;
                res.upload(snapshot.data(), ne);
            }
        }
        // A real intervening miss overwrites the shared activation buffer.
        ring(T, first, old.data(), res.dev);
        REQUIRE(!std::memcmp(published.host, old.data(), T * H * sizeof(float)));
        const auto* table = safeguard ? doorbell_res_ptr(res.dev, loop, pass, active) : res.dev;
        REQUIRE(table == (evict && safeguard ? nullptr : res.dev));
        ring(T, route, fresh.data(), table);
        const bool expect_fresh = sync || extra || (evict && safeguard);
        REQUIRE(!std::memcmp(published.host, expect_fresh ? fresh.data() : old.data(), T * H * sizeof(float)));
        plan.conditional_x[evict] = table != nullptr;
        dispatch();
        const int misses = (evict && min_rank < skip_rank ? 1 : 0) + (extra ? 1 : 0);
        REQUIRE(counts.host[0] == width - misses - (min_rank == skip_rank) && plan.cpu_jobs == misses);
        REQUIRE(counts.host[2] == 0);
        REQUIRE(d.tail_experts == (min_rank == skip_rank ? 1 : 0));
        REQUIRE(d.stale_x == (misses && !expect_fresh));
    }
};
}  // namespace

int main() {
    try {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
            std::puts("t2_stale_x_fixture: no CUDA device, skipped");
            return 0;
        }
#ifdef _WIN32
        _putenv_s("STRATA_PCIE_MIN1", "0");
#else
        setenv("STRATA_PCIE_MIN1", "0", 1);
#endif
        set_tail_skip_rank(skip_rank);
        init_native_q2_layout();
        Fixture f;
        int failures = 0;
        for (int T = 1; T <= 4; ++T) {
            auto test = [&](const char* name, auto body) {
                try {
                    body();
                    std::printf("PASS T=%d %s\n", T, name);
                } catch (const std::exception& ex) {
                    ++failures;
                    std::printf("FAIL T=%d %s: %s\n", T, name, ex.what());
                }
            };
            test("stale Pass 2", [&] { f.run(T, false, true, 1, true, false, false, 0); });
            test("protected Pass 2", [&] { f.run(T, true, true, 1, true, false, false, 0); });
            test("synced table", [&] { f.run(T, false, true, 1, true, true, false, 0); });
            test("additional miss", [&] { for (bool on : {false, true}) f.run(T, on, true, 1, true, false, true, 0); });
            test("Pass 1 hits", [&] { for (bool on : {false, true}) f.run(T, on, true, 0, true, false, false, 0); });
            test("non-loop hits", [&] { for (bool on : {false, true}) f.run(T, on, false, 1, true, false, false, 0); });
            test("admission off", [&] { for (bool on : {false, true}) f.run(T, on, true, 1, false, false, false, 0); });
            test("window minr 7/6", [&] {
                for (bool on : {false, true})
                    for (int rank : {skip_rank, skip_rank - 1}) f.run(T, on, true, 1, true, false, false, rank);
            });
        }
        std::printf("%s 32 checks, %d failures\n", failures ? "FAIL" : "PASS", failures);
        return failures ? 1 : 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FAIL fixture setup: %s\n", ex.what());
        return 1;
    }
}
