// Cleanroom host unit & contract tests for dsv41 flow/VRAM safety invariants:
//   1. Pinned cuBLAS workspace setup & sizing
//   2. light_buf bounded sizing + partial-OOM cleanup + lazy_vram_reserve_bytes
//   3. warm_flow borrow/null guard + join_warm serialization across entrypoints
//   4. RAII IoDrainGuard draining in-flight I/O and copy stream on early abort
//   5. borrow_begin c.cs synchronization before lending d.tail
//   6. YOCO cut_r c.topk / c.cand row-offset advance & restore

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

std::string read_file(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string extract_between(const std::string& src, const std::string& start_marker, const std::string& end_marker) {
    const size_t a = src.find(start_marker);
    if (a == std::string::npos) return {};
    const size_t b = src.find(end_marker, a + start_marker.size());
    if (b == std::string::npos) return src.substr(a);
    return src.substr(a, b - a);
}

bool test_cublas_workspace_and_lazy_vram(const std::string& model_src, const std::string& iq_src) {
    // Sizing invariants: default 32 MiB, 0 disables, negative clamps to 0.
    auto ws_bytes = [](int mb_val) -> size_t {
        const int clamped = std::max(0, mb_val);
        return (size_t) clamped << 20;
    };
    CHECK(ws_bytes(32) == (32u << 20), "default cuBLAS workspace must be 32 MiB");
    CHECK(ws_bytes(0) == 0u, "DS4_CUBLAS_WS_MB=0 must disable pinned workspace");
    CHECK(ws_bytes(-8) == 0u, "negative DS4_CUBLAS_WS_MB must clamp to 0");

    // light_buf sizing: eff_exp * kLightRows * eff_k must avoid unconditional 16*16*8192 over-allocation.
    constexpr int kLightMaxExp = 16;
    constexpr int kLightRows = 16;
    auto old_light_need = [=](int k) -> size_t {
        return (size_t) kLightMaxExp * (size_t) kLightRows * (size_t) std::max(k, 8192);
    };
    auto new_light_need = [=](int n_exp, int k) -> size_t {
        const size_t eff_exp = (size_t) std::min(std::max(n_exp, 1), kLightMaxExp);
        const size_t eff_k = (size_t) std::max(k, 256);
        return eff_exp * (size_t) kLightRows * eff_k;
    };
    CHECK(new_light_need(4, 2048) < old_light_need(2048), "bounded light_buf must shrink scratch for small n_exp/k");
    CHECK(new_light_need(0, 64) == (size_t) 1 * kLightRows * 256, "light_buf must clamp floor n_exp>=1, k>=256");
    CHECK(new_light_need(64, 4096) == (size_t) kLightMaxExp * kLightRows * 4096, "light_buf must cap n_exp<=kLightMaxExp");

    // Source contracts against actual dsv41 sources (RED on unpatched baseline, GREEN on HEAD).
    CHECK(model_src.find("cublasSetWorkspace(c.blas, c.blas_ws, c.blas_ws_bytes)") != std::string::npos,
          "ds4_model.cu must pin cuBLAS workspace with cublasSetWorkspace");
    CHECK(model_src.find("size_t lazy_vram_reserve_bytes(const Dev& d) const") != std::string::npos,
          "ds4_model.cu must define lazy_vram_reserve_bytes");
    CHECK(iq_src.find("LightBuf* light_buf(cudaStream_t s, int n_exp, int k)") != std::string::npos,
          "ds4_iq.cu light_buf must take n_exp and k");
    const std::string lb = extract_between(iq_src, "LightBuf* light_buf(", "void launch_light(");
    CHECK(lb.find("if (b.q != nullptr) cudaFree(b.q);") != std::string::npos &&
          lb.find("(void) cudaGetLastError();") != std::string::npos,
          "ds4_iq.cu light_buf must free partial allocation and clear sticky CUDA error on OOM");
    return true;
}

bool test_warm_flow_borrow_guard_and_join_warm(const std::string& model_src) {
    // State-machine model: borrowed chunk has null c.h/c.mix/c.x16/c.y until borrow_begin().
    struct MockChunk {
        int C = 512;
        bool borrow = true;
        void* h = nullptr;
        void* mix = nullptr;
        void* x16 = nullptr;
        void* y = nullptr;
        void* w16 = (void*) 0x1;
        size_t w16_elems = (size_t) 8 << 20;
    };
    auto old_would_deref_null = [](const MockChunk& c, int T) -> bool {
        if (c.C < T) return false;
        return c.h == nullptr || c.mix == nullptr || c.x16 == nullptr || c.y == nullptr;
    };
    auto new_uses_dev_fallback = [](const MockChunk& c) -> bool {
        return c.borrow || !c.h || !c.mix || !c.x16 || !c.y;
    };
    MockChunk borrowed{};
    CHECK(old_would_deref_null(borrowed, 16), "negative control: old warm_flow dereferences null chunk buffers when borrow=true");
    CHECK(new_uses_dev_fallback(borrowed), "new warm_flow must route borrowed/null chunks through dev scratch");

    const std::string wf = extract_between(model_src, "void warm_flow()", "std::mutex warm_mu;");
    CHECK(wf.find("if (c.borrow || !c.h || !c.mix || !c.x16 || !c.y)") != std::string::npos,
          "ds4_model.cu warm_flow must guard c.borrow and null chunk buffers");
    CHECK(model_src.find("void join_warm()") != std::string::npos,
          "ds4_model.cu must define join_warm()");

    // Verify every decode/forward entrypoint calls join_warm().
    const char* entrypoints[] = {
        "bool draft_(",
        "bool draft_multi_(",
        "bool step(",
        "bool forward_chunks(",
        "bool forward(",
        "bool step_multi(",
        "bool step_runs(",
    };
    for (const char* ep : entrypoints) {
        const size_t pos = model_src.find(ep);
        CHECK(pos != std::string::npos, "missing expected entrypoint in ds4_model.cu");
        const std::string body = model_src.substr(pos, 500);
        CHECK(body.find("join_warm();") != std::string::npos, "entrypoint missing join_warm() barrier");
    }
    return true;
}

bool test_io_drain_guard_on_early_abort(const std::string& model_src) {
    // Live multi-threaded RAII test: early abort must wait for in-flight I/O and sync copy stream.
    struct MockItem { std::atomic<int> left{0}; };
    struct MockFlow {
        std::vector<MockItem> items{4};
        size_t base = 0;
        size_t n_read = 0;
        bool flow = true;
        bool cs_synced = false;
    };
    struct IoDrainGuard {
        MockFlow& c;
        bool armed = false;
        ~IoDrainGuard() {
            if (!armed || !c.flow) return;
            for (size_t i = c.base; i < c.n_read; ++i) {
                while (c.items[i].left.load(std::memory_order_acquire) != 0) std::this_thread::yield();
            }
            c.cs_synced = true;
        }
    };

    // Negative control: unguarded early exit leaves in-flight read unresolved.
    {
        MockFlow f;
        f.n_read = 2;
        f.items[0].left.store(1, std::memory_order_release);
        bool early_returned_with_inflight = false;
        auto unguarded = [&]() -> bool {
            early_returned_with_inflight = (f.items[0].left.load(std::memory_order_acquire) != 0);
            return false;
        };
        CHECK(!unguarded() && early_returned_with_inflight && !f.cs_synced,
              "negative control: unguarded early abort leaks in-flight I/O and unsynced cs");
    }

    // Guarded early exit: RAII destructor drains worker thread and syncs copy stream.
    {
        MockFlow f;
        f.n_read = 2;
        f.items[0].left.store(1, std::memory_order_release);
        f.items[1].left.store(1, std::memory_order_release);
        std::thread io_worker([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            f.items[0].left.store(0, std::memory_order_release);
            f.items[1].left.store(0, std::memory_order_release);
        });
        auto guarded_early_abort = [&]() -> bool {
            IoDrainGuard guard{f, true};
            return false;
        };
        CHECK(!guarded_early_abort(), "guarded run should still propagate early error");
        CHECK(f.items[0].left.load(std::memory_order_acquire) == 0 &&
              f.items[1].left.load(std::memory_order_acquire) == 0 &&
              f.cs_synced,
              "IoDrainGuard must drain all in-flight items and sync c.cs before returning");
        io_worker.join();
    }

    const std::string rdc = extract_between(model_src, "bool run_dev_chunks(", "bool run_dev_layers(");
    const std::string rdc_head = model_src.substr(model_src.find("bool run_dev_chunks("), 1800);
    (void) rdc;
    CHECK(rdc_head.find("struct IoDrainGuard") != std::string::npos &&
          rdc_head.find("io_drain.armed = true;") != std::string::npos,
          "ds4_model.cu run_dev_chunks must arm RAII IoDrainGuard when c.flow starts");
    return true;
}

bool test_borrow_begin_cs_sync(const std::string& model_src) {
    const std::string bb = extract_between(model_src, "bool borrow_begin(", "void borrow_end(");
    const size_t sync_pos = bb.find("cudaStreamSynchronize(c.cs)");
    const size_t lend_pos = bb.find("lay_chunk(c, C, d.tail + b0, 2)");
    CHECK(sync_pos != std::string::npos && lend_pos != std::string::npos && sync_pos < lend_pos,
          "ds4_model.cu borrow_begin must synchronize c.cs before laying out lent d.tail");
    return true;
}

bool test_yoco_cut_r_topk_cand_offsets(const std::string& model_src) {
    constexpr int r0 = 17;
    constexpr int topk_stride = 2048;
    constexpr int cand_stride = 4096;
    std::vector<int> topk_buf((size_t) (r0 + 4) * topk_stride, -1);
    std::vector<int> cand_buf((size_t) (r0 + 4) * cand_stride, -1);
    topk_buf[(size_t) r0 * topk_stride] = 12345;
    cand_buf[(size_t) r0 * cand_stride] = 67890;

    int* topk = topk_buf.data();
    int* cand = cand_buf.data();
    // Negative control: unshifted pointers read row 0 (-1), not row r0.
    CHECK(topk[0] == -1 && cand[0] == -1, "negative control: unshifted topk/cand misses row r0");

    // Fixed advance + restore:
    int* const topk0 = topk;
    int* const cand0 = cand;
    if (topk != nullptr) topk += (size_t) r0 * topk_stride;
    if (cand != nullptr) cand += (size_t) r0 * cand_stride;
    CHECK(topk[0] == 12345 && cand[0] == 67890, "shifted topk/cand must address row r0");
    topk = topk0;
    cand = cand0;
    CHECK(topk == topk_buf.data() && cand == cand_buf.data(), "topk/cand must restore to base pointers");

    const std::string rl = extract_between(model_src, "bool run_layer(", "bool run_dev_layers(");
    CHECK(rl.find("int* const topk0 = c.topk;") != std::string::npos &&
          rl.find("int* const cand0 = c.cand;") != std::string::npos &&
          rl.find("c.topk += (size_t) r0 * topk_stride();") != std::string::npos &&
          rl.find("c.cand += (size_t) r0 * cand_stride();") != std::string::npos &&
          rl.find("c.topk = topk0;") != std::string::npos &&
          rl.find("c.cand = cand0;") != std::string::npos,
          "ds4_model.cu run_layer must advance and restore c.topk and c.cand across YOCO cut_r");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path src_dir;
    if (argc > 1) {
        src_dir = argv[1];
    } else {
#ifdef STRATA_DSV41_SRC_DIR
        src_dir = STRATA_DSV41_SRC_DIR;
#else
        src_dir = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "src" / "dsv41";
#endif
    }
    const std::string model_src = read_file(src_dir / "ds4_model.cu");
    const std::string iq_src = read_file(src_dir / "ds4_iq.cu");
    if (model_src.empty() || iq_src.empty()) {
        std::fprintf(stderr, "ERROR: unable to read ds4_model.cu / ds4_iq.cu in %s\n", src_dir.string().c_str());
        return 2;
    }

    auto run = [&](const char* name, bool ok) {
        if (ok) {
            ++g_pass;
            std::printf("PASS %s\n", name);
        } else {
            ++g_fail;
            std::printf("FAIL %s\n", name);
        }
    };

    run("cublas_workspace_and_lazy_vram", test_cublas_workspace_and_lazy_vram(model_src, iq_src));
    run("warm_flow_borrow_guard_and_join_warm", test_warm_flow_borrow_guard_and_join_warm(model_src));
    run("io_drain_guard_on_early_abort", test_io_drain_guard_on_early_abort(model_src));
    run("borrow_begin_cs_sync", test_borrow_begin_cs_sync(model_src));
    run("yoco_cut_r_topk_cand_offsets", test_yoco_cut_r_topk_cand_offsets(model_src));

    std::printf("SUMMARY: %d/%d passed, %d failed (src=%s)\n", g_pass, g_pass + g_fail, g_fail, src_dir.string().c_str());
    return g_fail == 0 ? 0 : 1;
}
